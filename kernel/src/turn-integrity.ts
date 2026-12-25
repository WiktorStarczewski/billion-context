import type { CoreMessage } from "./types.js";

function isAssistantAct(msg: CoreMessage): boolean {
  return (
    msg.role === "assistant" &&
    (msg.contentType === "text" || msg.contentType === "tool-call")
  );
}

/**
 * Atomic turn groups for compression integrity (#684).
 *
 * A turn is a reasoning run, the assistant text/tool-call burst that follows
 * it, and every tool-result paired (by toolCallId) to the burst's calls.
 * Strict-echo thinking providers (DeepSeek: "The `reasoning_content` in the
 * thinking mode must be passed back to the API") reject a rebuilt request
 * whose assistant tool-call turn survives without its reasoning, and every
 * OpenAI-wire provider rejects a result whose call is gone. Turns are
 * therefore atomic for folding: all members fold together, or none do.
 *
 * Grouping is adjacency-based, mirroring {@link adjustBoundariesForReasoningPairs}:
 * a reasoning run pairs with the assistant burst immediately following it.
 * Bursts without a preceding reasoning run still group with their sibling
 * calls and results. Messages belonging to no turn (user messages, system,
 * orphan reasoning, summaries) get no group — they carry no pairing
 * constraint. Groups are disjoint.
 *
 * @returns disjoint member-id arrays; a message appears in at most one group.
 */
export function computeTurnGroups(messages: CoreMessage[]): string[][] {
  const resultIdByCallId = new Map<string, string>();
  for (const msg of messages) {
    if (
      msg.contentType === "tool-result" &&
      typeof msg.toolCallId === "string" &&
      msg.id
    ) {
      if (!resultIdByCallId.has(msg.toolCallId))
        resultIdByCallId.set(msg.toolCallId, msg.id);
    }
  }

  const grouped = new Set<string>();
  const groups: string[][] = [];
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i]!;
    if (!msg.id || grouped.has(msg.id)) continue;
    if (!(msg.contentType === "reasoning" || isAssistantAct(msg))) continue;

    let reasoningStart = i;
    if (msg.contentType === "reasoning") {
      while (
        reasoningStart > 0 &&
        messages[reasoningStart - 1]!.contentType === "reasoning"
      ) {
        reasoningStart--;
      }
    } else {
      let s = i;
      while (s > 0 && isAssistantAct(messages[s - 1]!)) s--;
      reasoningStart = s;
      while (
        reasoningStart > 0 &&
        messages[reasoningStart - 1]!.contentType === "reasoning"
      ) {
        reasoningStart--;
      }
    }
    const burstStart = (() => {
      let s = reasoningStart;
      while (s < messages.length && messages[s]!.contentType === "reasoning")
        s++;
      return s;
    })();
    if (
      burstStart >= messages.length ||
      !isAssistantAct(messages[burstStart]!)
    ) {
      // Orphan reasoning run (no companion burst): no pairing constraint.
      continue;
    }
    let burstEnd = burstStart;
    while (
      burstEnd + 1 < messages.length &&
      isAssistantAct(messages[burstEnd + 1]!)
    ) {
      burstEnd++;
    }

    const members = new Set<string>();
    for (let k = reasoningStart; k <= burstEnd; k++) {
      const m = messages[k]!;
      if (!m.id) continue;
      members.add(m.id);
      if (
        m.role === "assistant" &&
        m.contentType === "tool-call" &&
        typeof m.toolCallId === "string"
      ) {
        const rid = resultIdByCallId.get(m.toolCallId);
        if (rid) members.add(rid);
      }
    }
    for (const id of members) grouped.add(id);
    groups.push([...members]);
  }
  return groups;
}

/** Which folded ids the rebuild cannot keep folded, and how many turns and
 *  call/result pairs that covers. */
export interface IntegrityWithdrawals {
  withdrawn: Set<string>;
  splitTurnCount: number;
  splitPairCount: number;
}

/** Precomputed per-MESSAGE inputs of {@link computeIntegrityWithdrawals} (#5337
 *  option A): everything that depends only on `messages`, not on `foldedIds`,
 *  is an O(n) pass repeated for every screened unit — hoisting it to one
 *  build-per-turn cuts the dominant term of the O(n²) recommend screening.
 *  Build via {@link buildIntegrityPre}; omit the parameter to compute inline
 *  (single-call paths keep the legacy behavior). */
export interface IntegrityPre {
  reasoningIds: Set<string>;
  callIds: Set<string>;
  /** Tool-call message ids carrying a thought signature (Gemini signs only
   *  the first functionCall of a parallel burst; folding it while leaving an
   *  unsigned sibling visible triggers HTTP 400). */
  signedCallIds: Set<string>;
  /** The tool-call messages themselves (id present) — the fixed-point pair
   *  loop iterates these instead of re-scanning ALL messages per pass. */
  callMessages: CoreMessage[];
  callIdByMessageId: Map<string, string>;
  resultIdByCallId: Map<string, string>;
  groups: string[][];
}

export function hasThoughtSignature(msg: CoreMessage): boolean {
  const m = msg as CoreMessage & {
    googleThoughtSignature?: string;
    thinkingSignature?: string;
  };
  return (
    (typeof m.googleThoughtSignature === "string" &&
      m.googleThoughtSignature.length > 0) ||
    (typeof m.thinkingSignature === "string" &&
      m.thinkingSignature.length > 0)
  );
}

/**
 * View-time safety net for signed parallel tool-call bursts (Gemini validates
 * thoughtSignature on the first functionCall part of a model turn). Given the
 * set of message indices a view pass plans to drop, un-drop any consecutive
 * assistant run (plus its paired tool results) where a signed part would be
 * dropped directly or indirectly (all paired results dropped) while a
 * non-reasoning assistant part (text or tool-call) of the same run survives.
 *
 * Call-to-result pairing uses directional order matching #3046: a call at
 * index `i` pairs only with tool-results strictly after `i` and before the
 * next call with the same toolCallId.
 */
export function withdrawSignedParallelCallDrops(
  messages: CoreMessage[],
  dropped: Set<number>,
): void {
  if (dropped.size === 0) return;

  const callsById = new Map<string, number[]>();
  const resultsById = new Map<string, number[]>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    if (typeof m.toolCallId !== "string") continue;
    if (m.role === "assistant" && m.contentType === "tool-call") {
      const list = callsById.get(m.toolCallId);
      if (list) list.push(i);
      else callsById.set(m.toolCallId, [i]);
    } else if (m.contentType === "tool-result") {
      const list = resultsById.get(m.toolCallId);
      if (list) list.push(i);
      else resultsById.set(m.toolCallId, [i]);
    }
  }

  const pairedResultsByCallIdx = new Map<number, number[]>();
  for (const [callId, callIdxs] of callsById) {
    const resIdxs = resultsById.get(callId);
    if (!resIdxs) continue;
    let p = 0;
    for (let c = 0; c < callIdxs.length; c++) {
      const start = callIdxs[c]!;
      const nextCall =
        c + 1 < callIdxs.length ? callIdxs[c + 1]! : messages.length;
      while (p < resIdxs.length && resIdxs[p]! <= start) p++;
      const paired: number[] = [];
      while (p < resIdxs.length && resIdxs[p]! < nextCall) {
        paired.push(resIdxs[p]!);
        p++;
      }
      if (paired.length > 0) pairedResultsByCallIdx.set(start, paired);
    }
  }

  for (let i = 0; i < messages.length; ) {
    if (messages[i]!.role !== "assistant") {
      i++;
      continue;
    }
    let runEnd = i;
    while (runEnd + 1 < messages.length && messages[runEnd + 1]!.role === "assistant") {
      runEnd++;
    }

    let anySignedDropped = false;
    let anySurvives = false;
    for (let p = i; p <= runEnd; p++) {
      const m = messages[p]!;
      const paired =
        m.contentType === "tool-call"
          ? pairedResultsByCallIdx.get(p)
          : undefined;
      const effDropped =
        dropped.has(p) ||
        (paired !== undefined &&
          paired.length > 0 &&
          paired.every((r) => dropped.has(r)));
      if (effDropped && hasThoughtSignature(m)) {
        anySignedDropped = true;
      }
      if (
        (m.contentType === "tool-call" && !effDropped) ||
        (m.contentType === "text" && !dropped.has(p))
      ) {
        anySurvives = true;
      }
    }

    if (anySignedDropped && anySurvives) {
      for (let p = i; p <= runEnd; p++) {
        dropped.delete(p);
        if (messages[p]!.contentType === "tool-call") {
          const paired = pairedResultsByCallIdx.get(p);
          if (paired) {
            for (const r of paired) dropped.delete(r);
          }
        }
      }
    }

    i = runEnd + 1;
  }
}

/** One-pass build of {@link IntegrityPre} for a message array. */
export function buildIntegrityPre(messages: CoreMessage[]): IntegrityPre {
  const reasoningIds = new Set<string>();
  const callIds = new Set<string>();
  const signedCallIds = new Set<string>();
  const callMessages: CoreMessage[] = [];
  const callIdByMessageId = new Map<string, string>();
  const resultIdByCallId = new Map<string, string>();
  for (const m of messages) {
    if (!m.id) continue;
    if (m.contentType === "reasoning") reasoningIds.add(m.id);
    if (m.role === "assistant" && m.contentType === "tool-call") {
      callIds.add(m.id);
      if (hasThoughtSignature(m)) signedCallIds.add(m.id);
      callMessages.push(m);
      if (typeof m.toolCallId === "string") {
        callIdByMessageId.set(m.id, m.toolCallId);
      }
    }
    if (m.contentType === "tool-result" && typeof m.toolCallId === "string") {
      if (!resultIdByCallId.has(m.toolCallId)) {
        resultIdByCallId.set(m.toolCallId, m.id);
      }
    }
  }
  return {
    reasoningIds,
    callIds,
    signedCallIds,
    callMessages,
    callIdByMessageId,
    resultIdByCallId,
    groups: computeTurnGroups(messages),
  };
}

/**
 * Fold-integrity gate (#684): given the ids a fold removes from the visible
 * stream, return the ids that must stay visible instead.
 *
 *   - INV1 — a kept assistant tool-call must keep its reasoning run, so a turn
 *     whose reasoning folds while a call of the same turn stays visible is
 *     withdrawn wholesale (all members stay visible).
 *   - INV2 — a tool-call and its tool-result are one exchange: a pair the fold
 *     would split is withdrawn together.
 *
 * The two invariants feed each other. Withdrawing a call for INV2 leaves a turn
 * whose reasoning still folds while its call now stays visible — exactly the
 * INV1 split — and withdrawing a turn for INV1 can strand a result whose call
 * survived outside the turn. One pass in a fixed order misses both, so the gate
 * repeats until nothing changes; a turn or pair is acted on once and reported
 * once.
 *
 * The reverse direction stays allowed (#564): reasoning and text may stay
 * visible while the call and its result fold, since that leaves a valid stream.
 *
 * Coverage is not "kept". An id in `invisibleIds` is already hidden by an
 * active block: it neither counts as folding nor as kept-visible. A covered
 * tool-call therefore cannot strand its turn's reasoning — without this, a
 * #564 reverse split (call+result inside an existing block, reasoning+text
 * visible) withdraws the stranded pair wholesale FOREVER: they leave no gap a
 * range can span, so every later fold reclaims only everything else and the
 * residue grows monotonically until nothing left is big enough to fold
 * (billion-context#5531). Omit the parameter for the legacy model where
 * everything not folded reads as visible.
 */
export function computeIntegrityWithdrawals(
  messages: CoreMessage[],
  foldedIds: ReadonlySet<string>,
  pre?: IntegrityPre,
  invisibleIds?: ReadonlySet<string>,
): IntegrityWithdrawals {
  const remaining = new Set(foldedIds);
  const withdrawn = new Set<string>();
  const handledTurns = new Set<number>();
  const handledPairs = new Set<string>();

  const built = pre ?? buildIntegrityPre(messages);
  const reasoningIds = built.reasoningIds;
  const callIds = built.callIds;
  const signedCallIds = built.signedCallIds;
  const callIdByMessageId = built.callIdByMessageId;
  const resultIdByCallId = built.resultIdByCallId;
  const groups = built.groups;
  let changed = true;
  while (changed) {
    changed = false;

    for (let g = 0; g < groups.length; g++) {
      if (handledTurns.has(g)) continue;
      const group = groups[g]!;
      const foldHasReasoning = group.some(
        (id) => remaining.has(id) && reasoningIds.has(id),
      );
      const foldHasSignedCall = group.some(
        (id) => remaining.has(id) && signedCallIds.has(id),
      );
      if (!foldHasReasoning && !foldHasSignedCall) continue;
      const keptHasCall = group.some(
        (id) =>
          !remaining.has(id) &&
          callIds.has(id) &&
          !invisibleIds?.has(id),
      );
      if (!keptHasCall) continue;
      handledTurns.add(g);
      for (const id of group) {
        remaining.delete(id);
        withdrawn.add(id);
      }
      changed = true;
    }

    for (const m of built.callMessages) {
      const callId = callIdByMessageId.get(m.id);
      if (callId === undefined || handledPairs.has(callId)) continue;
      const resultId = resultIdByCallId.get(callId);
      if (resultId === undefined) continue;
      if (remaining.has(m.id) === remaining.has(resultId)) continue;
      handledPairs.add(callId);
      remaining.delete(m.id);
      remaining.delete(resultId);
      withdrawn.add(m.id);
      withdrawn.add(resultId);
      changed = true;
    }
  }

  return {
    withdrawn,
    splitTurnCount: handledTurns.size,
    splitPairCount: handledPairs.size,
  };
}
