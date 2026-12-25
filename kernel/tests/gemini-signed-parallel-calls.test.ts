import { test } from "node:test";
import assert from "node:assert/strict";
import { createCore } from "../src/compress.js";
import { createInitialState } from "../src/state.js";
import { defaultConfig } from "../src/config.js";
import { googleToCore, coreToGoogle, type GoogleRequestBody } from "../src/wire/google.js";
import { computeIntegrityWithdrawals } from "../src/turn-integrity.js";
import { prune } from "../src/prune.js";
import { hideAbsorbedMessages } from "../src/absorb.js";
import { syncBlocks } from "../src/sync.js";
import type { CompressionBlock, CoreMessage } from "../src/types.js";
import type { BiliMessage } from "../src/wire/bili-message.js";

function makeParallelGoogleBody(trailingUserCount = 2): GoogleRequestBody {
  return {
    contents: [
      { role: "user", parts: [{ text: "start task " + "a".repeat(400) }] },
      { role: "model", parts: [{ text: "checking files " + "b".repeat(400) }] },
      { role: "user", parts: [{ text: "please read five files " + "c".repeat(400) }] },
      {
        role: "model",
        parts: [
          { functionCall: { name: "read_file", args: { path: "f0.ts" }, id: "c0" }, thoughtSignature: "sig-abc" },
          { functionCall: { name: "read_file", args: { path: "f1.ts" }, id: "c1" } },
          { functionCall: { name: "read_file", args: { path: "f2.ts" }, id: "c2" } },
          { functionCall: { name: "read_file", args: { path: "f3.ts" }, id: "c3" } },
          { functionCall: { name: "read_file", args: { path: "f4.ts" }, id: "c4" } },
        ],
      },
      {
        role: "user",
        parts: [0, 1, 2, 3, 4].map((i) => ({
          functionResponse: { name: "read_file", id: `c${i}`, response: { output: `content-${i} ` + "r".repeat(300) } },
        })),
      },
      ...Array.from({ length: trailingUserCount }, (_, k) => ({
        role: k % 2 === 0 ? "model" : "user",
        parts: [{ text: `tail-${k} ` + "z".repeat(100) }],
      })),
    ],
  };
}

test("gemini parallel functionCall: folding signed call while unsigned sibling stays visible is withdrawn", () => {
  const { msgs } = googleToCore(makeParallelGoogleBody());
  const calls = msgs.filter((m) => m.contentType === "tool-call");
  assert.equal(calls.length, 5);
  assert.equal(calls[0]!.googleThoughtSignature, "sig-abc");
  assert.equal(calls[4]!.googleThoughtSignature, undefined);

  // Fold calls 0..3 and leave call 4 visible (simulating protected-zone exclusion).
  const folded = new Set(calls.slice(0, 4).map((c) => c.id));
  const res = computeIntegrityWithdrawals(msgs, folded);
  assert.equal(res.splitTurnCount, 1);
  for (const c of calls) {
    assert.ok(res.withdrawn.has(c.id), `expected call ${c.toolCallId} to be withdrawn`);
  }
});

test("gemini parallel functionCall: applyCompression never leaves model turn starting with unsigned functionCall", () => {
  const core = createCore();
  const body = makeParallelGoogleBody(1);
  const { msgs } = googleToCore(body);
  const config = defaultConfig(150000, {
    preserveRecentMessages: 1,
    preserveRecentTokens: 1,
    compress: { minCompressRange: 1, minSummaryLength: 1 },
  });

  const turn = core.processTurn({
    messages: msgs,
    state: createInitialState(),
    config,
    tokenCount: (t) => Math.ceil(t.length / 4),
  });

  // Target from message 1 through the 4th functionCall (excluding the 5th call in the burst).
  const callRefs = turn.messages
    .filter((m) => m.contentType === "tool-call")
    .map((m) => turn.state.messageRefs.byRaw[m.id]!);
  assert.equal(callRefs.length, 5);

  const compressed = core.applyCompression({
    ranges: [{ startRef: "m00001", endRef: callRefs[3]!, summary: "summarized earlier reads and context" }],
    messages: turn.messages,
    state: turn.state,
    config,
  });

  const rebuiltTurn = core.processTurn({
    messages: msgs,
    state: compressed.state,
    config,
    tokenCount: (t) => Math.ceil(t.length / 4),
  });
  const rebuilt = coreToGoogle(rebuiltTurn.messages as BiliMessage[]);
  for (const c of rebuilt) {
    if (c.role !== "model") continue;
    const fcParts = c.parts.filter((p) => p.functionCall !== undefined);
    if (fcParts.length === 0) continue;
    assert.equal(
      fcParts[0]!.thoughtSignature,
      "sig-abc",
      "first surviving functionCall in model turn must retain thoughtSignature",
    );
    assert.equal(fcParts.length, 5, "all five parallel functionCall parts must stay together");
  }
});

test("gemini parallel functionCall: folding entire signed burst together remains allowed", () => {
  const { msgs } = googleToCore(makeParallelGoogleBody(4));
  const burstIds = msgs
    .filter((m) => m.contentType === "tool-call" || m.contentType === "tool-result")
    .map((m) => m.id);
  assert.equal(burstIds.length, 10);

  const res = computeIntegrityWithdrawals(msgs, new Set(burstIds));
  assert.equal(res.withdrawn.size, 0);
  assert.equal(res.splitTurnCount, 0);
  assert.equal(res.splitPairCount, 0);
});

function makeBlock(
  overrides: Partial<CompressionBlock> & { blockId: string },
): CompressionBlock {
  return {
    runId: "r1",
    tier: 1,
    summary: "old summary",
    directMessageIds: [],
    effectiveMessageIds: [],
    directBlockIds: [],
    createdAt: 0,
    survivedCount: 0,
    generation: "young",
    active: true,
    ...overrides,
  };
}

test("prune: keeps signed parallel functionCall burst intact when block covers only signed first call", () => {
  const { msgs } = googleToCore(makeParallelGoogleBody(2));
  const calls = msgs.filter((m) => m.contentType === "tool-call");
  const state = createInitialState();
  state.blocks.push(
    makeBlock({ blockId: "b1", effectiveMessageIds: [calls[0]!.id] }),
  );

  const out = prune(msgs, state, { injectSummaries: false });
  const rebuilt = coreToGoogle(out as BiliMessage[]);
  const toolTurn = rebuilt.find(
    (c) => c.role === "model" && c.parts.some((p) => p.functionCall !== undefined),
  );
  assert.ok(toolTurn, "expected parallel tool turn to survive");
  const fcParts = toolTurn!.parts.filter((p) => p.functionCall !== undefined);
  assert.equal(fcParts.length, 5);
  assert.equal(fcParts[0]!.thoughtSignature, "sig-abc");
});

test("prune: keeps signed parallel functionCall burst intact when block covers only signed call's tool-result", () => {
  const { msgs } = googleToCore(makeParallelGoogleBody(2));
  const calls = msgs.filter((m) => m.contentType === "tool-call");
  const firstResult = msgs.find(
    (m) => m.contentType === "tool-result" && m.toolCallId === calls[0]!.toolCallId,
  )!;
  const state = createInitialState();
  state.blocks.push(
    makeBlock({ blockId: "b1", effectiveMessageIds: [firstResult.id] }),
  );

  const out = prune(msgs, state, { injectSummaries: false });
  const rebuilt = coreToGoogle(out as BiliMessage[]);
  const toolTurn = rebuilt.find(
    (c) => c.role === "model" && c.parts.some((p) => p.functionCall !== undefined),
  );
  assert.ok(toolTurn, "expected parallel tool turn to survive");
  const fcParts = toolTurn!.parts.filter((p) => p.functionCall !== undefined);
  assert.equal(fcParts.length, 5);
  assert.equal(fcParts[0]!.thoughtSignature, "sig-abc");
});

test("hideAbsorbedMessages: keeps signed parallel functionCall burst intact when signed first call+result is absorbed", () => {
  const { msgs } = googleToCore(makeParallelGoogleBody(2));
  const calls = msgs.filter((m) => m.contentType === "tool-call");
  const firstResult = msgs.find(
    (m) => m.contentType === "tool-result" && m.toolCallId === calls[0]!.toolCallId,
  )!;
  const state = createInitialState();
  state.absorbed = [
    {
      ref: "m00004",
      callMessageId: calls[0]!.id,
      resultMessageId: firstResult.id,
      toolName: "read_file",
      summary: "absorbed",
      absorbedAt: 1,
    },
  ];

  const out = hideAbsorbedMessages(msgs, state);
  const rebuilt = coreToGoogle(out as BiliMessage[]);
  const toolTurn = rebuilt.find(
    (c) => c.role === "model" && c.parts.some((p) => p.functionCall !== undefined),
  );
  assert.ok(toolTurn, "expected parallel tool turn to survive");
  const fcParts = toolTurn!.parts.filter((p) => p.functionCall !== undefined);
  assert.equal(fcParts.length, 5);
  assert.equal(fcParts[0]!.thoughtSignature, "sig-abc");
});

test("syncBlocks: does not resurrect inactive 10-message block on 1/10 collision or freshFold, resurrects at >= 50%", () => {
  const ids = Array.from({ length: 10 }, (_, i) => `h_${String(i).padStart(16, "0")}`);
  const msg = (id: string): CoreMessage => ({ id, role: "user", contentType: "text", text: id });
  const state = createInitialState();
  state.blocks.push(
    makeBlock({ blockId: "b1", active: false, effectiveMessageIds: ids }),
  );

  // 1/10 collision must not resurrect.
  const collision = syncBlocks([msg(ids[0]!)], state);
  assert.equal(collision.state.blocks[0]!.active, false);

  // freshFold (visible compress call) must not resurrect an already-inactive block.
  const compressCall: CoreMessage = {
    id: "cc-1",
    role: "assistant",
    contentType: "tool-call",
    toolName: "compress",
    toolCallId: "call-compress-1",
    text: "{}",
  };
  const withFreshFold = syncBlocks([compressCall, msg("other")], state);
  assert.equal(withFreshFold.state.blocks[0]!.active, false);

  // 5/10 (>= 50%) return restores activity.
  const majority = syncBlocks(ids.slice(0, 5).map(msg), state);
  assert.equal(majority.state.blocks[0]!.active, true);
});
