import { test } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import { defaultConfig } from "acp-kernel";
import { googleToCore } from "acp-kernel/wire";
import { startServer } from "../src/server.ts";
import type { ProxyOptions } from "../src/config.ts";
import { listSessions, preCompactionArchiveOf, REF_FLOOR_RAW_ID } from "../src/session.ts";
import { SessionStore, _setStoreForTest } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";

process.env.NODE_ENV = "test";

test("#1001 google-wire: post-/compact hash collision with pre-compaction block cannot strip new thoughtSignature", async () => {
  const WINDOW = 10_000;
  const SID = "gemini-compact-collision-e2e";
  const SUMMARY_TEXT =
    "PREFLIGHT SUMMARY of early history including update_steps call before native compaction. " +
    "Decisions recorded: keep parallel function calls atomic so thought signatures survive.";
  const USAGE = {
    promptTokenCount: 1000,
    cachedContentTokenCount: 0,
    candidatesTokenCount: 50,
    thoughtsTokenCount: 0,
    totalTokenCount: 1050,
  };

  const sharedArgs = { steps: [{ title: "Implement pass", status: "in_progress" }] };
  const makeUpdateCall = (id: string, sig: string) => ({
    functionCall: { name: "update_steps", args: sharedArgs, id },
    thoughtSignature: sig,
  });
  const makeReadCall = (id: string, idx: number) => ({
    functionCall: { name: "read_file", args: { path: `file_${idx}.ts` }, id },
  });
  const textTurn = (i: number, tag: string) => ({
    role: i % 2 === 0 ? "user" : "model",
    parts: [{ text: `${tag}_${i}_` + "x".repeat(3000) }],
  });

  // Turn 1: enough history (>20 refs, >WINDOW estimate) so preflight folds the
  // early segment including the update_steps call (thoughtSignature: sig-old).
  const turn1Contents: Array<{ role: string; parts: Array<Record<string, unknown>> }> = [
    textTurn(0, "OLD"),
    {
      role: "model",
      parts: [makeUpdateCall("old_u0", "sig-old"), makeReadCall("old_r1", 1)],
    },
    {
      role: "user",
      parts: [
        { functionResponse: { name: "update_steps", id: "old_u0", response: { output: "OK" } } },
        { functionResponse: { name: "read_file", id: "old_r1", response: { output: "OLD_FILE_DATA_" + "y".repeat(600) } } },
      ],
    },
    ...Array.from({ length: 20 }, (_, i) => textTurn(i + 2, "OLD_TAIL")),
  ];

  const forwards: Array<Record<string, unknown>> = [];
  const upstream = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      const summaryRequest = /TASK: The conversation segment below/.test(raw);
      if (!summaryRequest) {
        forwards.push(JSON.parse(raw) as Record<string, unknown>);
      }
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          candidates: [
            {
              content: { role: "model", parts: [{ text: summaryRequest ? SUMMARY_TEXT : "ok" }] },
              finishReason: "STOP",
              index: 0,
            },
          ],
          usageMetadata: USAGE,
          modelVersion: "gemini-test",
        }),
      );
    });
  });
  upstream.listen(0, "127.0.0.1");
  await once(upstream, "listening");
  const upstreamPort = (upstream.address() as { port: number }).port;

  _setStoreForTest(new SessionStore({ enabled: false }));
  setRegistryForTest({});
  const proxy = await startServer({
    port: 0,
    host: "127.0.0.1",
    upstream: "http://127.0.0.1",
    routes: { [`http://127.0.0.1:${upstreamPort}`]: { models: { "gemini-test": { context: WINDOW } } } } as ProxyOptions["routes"],
    modelContextLimit: WINDOW,
    kernelConfig: defaultConfig(WINDOW, {
      preserveRecentMessages: 2,
      preserveRecentTokens: 1000,
      compress: { minCompressRange: 100, maxSummaryLength: 20000, minSummaryLength: 50 },
    }),
    compress: { injectTool: true, injectNudge: true },
    promptCache: { routing: "auto" },
    sessionHeader: "x-acp-session",
    log: false,
    debug: false,
    passthrough: false,
    passthroughSource: null,
    autoUpdate: false,
    autoRestartOnUpdate: false,
    updateTag: "latest",
    advisoryCheck: true,
    releaseNotesCheck: true,
    compat: { roles: {} },
    streamErrorShape: "protocol",
    mitm: { enabled: false, domains: [] },
  } as ProxyOptions);
  await once(proxy, "listening");
  const proxyPort = (proxy.address() as { port: number }).port;
  const url = `http://127.0.0.1:${proxyPort}/bili/http://127.0.0.1:${upstreamPort}/v1beta/models/gemini-test:generateContent`;
  const post = (contents: Array<{ role: string; parts: Array<Record<string, unknown>> }>) =>
    fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", "x-acp-session": SID },
      body: JSON.stringify({
        contents,
        systemInstruction: { parts: [{ text: "test system" }] },
        generationConfig: { maxOutputTokens: 2048 },
      }),
    }).then(async (r) => ({ status: r.status, body: await r.text() }));

  try {
    const r1 = await post(turn1Contents);
    assert.equal(r1.status, 200);
    const sess1 = listSessions().find((s) => s.id === SID)!;
    const preBlocks = sess1.state.blocks.filter((b) => b.active).map((b) => b.blockId);
    assert.ok(preBlocks.length >= 1, "turn 1 preflight created an active block");

    // Turn 2: native /compact replaced old history with <CONTEXT_SUMMARY>, kept
    // 2 known tail messages (so knownIncoming > 0 and ratios < 0.5), and sent
    // a new parallel call burst whose first call hashes identically to old_u0
    // (same update_steps args, new thoughtSignature: sig-new).
    const keptTail = turn1Contents.slice(-2);
    const turn2Contents: Array<{ role: string; parts: Array<Record<string, unknown>> }> = [
      { role: "user", parts: [{ text: "<CONTEXT_SUMMARY>Prior work summary.</CONTEXT_SUMMARY>" }] },
      {
        role: "model",
        parts: [
          makeUpdateCall("new_u0", "sig-new"),
          ...Array.from({ length: 5 }, (_, i) => makeReadCall(`new_r${i + 1}`, i + 10)),
        ],
      },
      {
        role: "user",
        parts: [
          { functionResponse: { name: "update_steps", id: "new_u0", response: { output: "denied" } } },
          ...Array.from({ length: 5 }, (_, i) => ({
            functionResponse: { name: "read_file", id: `new_r${i + 1}`, response: { output: `denied-${i}` } },
          })),
        ],
      },
      ...keptTail,
    ];

    const r2 = await post(turn2Contents);
    assert.equal(r2.status, 200);

    const sess2 = listSessions().find((s) => s.id === SID)!;
    const archive = preCompactionArchiveOf(sess2);
    for (const bid of preBlocks) {
      assert.ok(archive[bid] !== undefined, `pre-compaction block ${bid} must be archived on #1001`);
    }

    const fwd2 = forwards[forwards.length - 1]!;
    const outContents = fwd2.contents as Array<{ role: string; parts: Array<Record<string, unknown>> }>;
    const toolTurn = outContents.find(
      (c) => c.role === "model" && c.parts.some((p) => p.functionCall !== undefined),
    );
    assert.ok(toolTurn, "new parallel tool-call turn must survive compaction rewrite");
    const fcParts = toolTurn!.parts.filter((p) => p.functionCall !== undefined);
    const firstFc = fcParts[0]!.functionCall as { name?: string };
    assert.equal(firstFc.name, "update_steps", "first functionCall must remain update_steps");
    assert.equal(fcParts[0]!.thoughtSignature, "sig-new", "new thoughtSignature must be preserved");
    assert.equal(fcParts.length, 6, "all six parallel functionCall parts must stay intact");
  } finally {
    proxy.close();
    proxy.closeIdleConnections?.();
    await once(proxy, "close");
    upstream.close();
    upstream.closeIdleConnections?.();
    await once(upstream, "close");
  }
});

async function runIncrementalCompactScenario(opts: {
  sid: string;
  compactSummaryText: string;
  expectImmediateRebase: boolean;
}): Promise<void> {
  const WINDOW = 10_000;
  const SUMMARY_TEXT =
    "PREFLIGHT SUMMARY of early history including read_file call before native compaction. " +
    "Decisions recorded: keep parallel function calls atomic so thought signatures survive.";
  const USAGE = {
    promptTokenCount: 1000,
    cachedContentTokenCount: 0,
    candidatesTokenCount: 50,
    thoughtsTokenCount: 0,
    totalTokenCount: 1050,
  };

  const sharedReadArgs = { Path: "/repo/UndergridSector4Scene.cs", StartLine: 355, EndLine: 390 };
  const makeReadCall = (id: string, args: Record<string, unknown>, sig?: string) => ({
    functionCall: { name: "read_file", args, id },
    ...(sig ? { thoughtSignature: sig } : {}),
  });
  const textTurn = (i: number, tag: string) => ({
    role: i % 2 === 0 ? "user" : "model",
    parts: [{ text: `${tag}_${i}_` + "x".repeat(3000) }],
  });

  const turn1Contents: Array<{ role: string; parts: Array<Record<string, unknown>> }> = [
    textTurn(0, "OLD"),
    textTurn(1, "OLD"),
    textTurn(2, "OLD"),
    {
      role: "model",
      parts: [
        makeReadCall("old_r0", sharedReadArgs, "sig-old"),
        makeReadCall("old_r1", { Path: "/repo/Other.cs", StartLine: 1, EndLine: 40 }),
      ],
    },
    {
      role: "user",
      parts: [
        { functionResponse: { name: "read_file", id: "old_r0", response: { output: "OLD_SCENE_" + "y".repeat(4000) } } },
        { functionResponse: { name: "read_file", id: "old_r1", response: { output: "OLD_OTHER_" + "y".repeat(4000) } } },
      ],
    },
    ...Array.from({ length: 20 }, (_, i) => textTurn(i + 3, "OLD_TAIL")),
  ];

  const collidingCoreId = googleToCore({ contents: turn1Contents }).msgs.find(
    (m) => m.contentType === "tool-call" && m.toolCallId === "old_r0",
  )!.id;

  const forwards: Array<Record<string, unknown>> = [];
  const upstream = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8");
      const summaryRequest = /TASK: The conversation segment below/.test(raw);
      if (!summaryRequest) forwards.push(JSON.parse(raw) as Record<string, unknown>);
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          candidates: [
            {
              content: { role: "model", parts: [{ text: summaryRequest ? SUMMARY_TEXT : "ok" }] },
              finishReason: "STOP",
              index: 0,
            },
          ],
          usageMetadata: USAGE,
          modelVersion: "gemini-test",
        }),
      );
    });
  });
  upstream.listen(0, "127.0.0.1");
  await once(upstream, "listening");
  const upstreamPort = (upstream.address() as { port: number }).port;

  _setStoreForTest(new SessionStore({ enabled: false }));
  setRegistryForTest({});
  const proxy = await startServer({
    port: 0,
    host: "127.0.0.1",
    upstream: "http://127.0.0.1",
    routes: { [`http://127.0.0.1:${upstreamPort}`]: { models: { "gemini-test": { context: WINDOW } } } } as ProxyOptions["routes"],
    modelContextLimit: WINDOW,
    kernelConfig: defaultConfig(WINDOW, {
      preserveRecentMessages: 2,
      preserveRecentTokens: 1000,
      compress: { minCompressRange: 100, maxSummaryLength: 20000, minSummaryLength: 50 },
    }),
    compress: { injectTool: true, injectNudge: true },
    promptCache: { routing: "auto" },
    sessionHeader: "x-acp-session",
    log: false,
    debug: false,
    passthrough: false,
    passthroughSource: null,
    autoUpdate: false,
    autoRestartOnUpdate: false,
    updateTag: "latest",
    advisoryCheck: true,
    releaseNotesCheck: true,
    compat: { roles: {} },
    streamErrorShape: "protocol",
    mitm: { enabled: false, domains: [] },
  } as ProxyOptions);
  await once(proxy, "listening");
  const proxyPort = (proxy.address() as { port: number }).port;
  const url = `http://127.0.0.1:${proxyPort}/bili/http://127.0.0.1:${upstreamPort}/v1beta/models/gemini-test:generateContent`;
  const post = (contents: Array<{ role: string; parts: Array<Record<string, unknown>> }>) =>
    fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", "x-acp-session": opts.sid },
      body: JSON.stringify({
        contents,
        systemInstruction: { parts: [{ text: "test system" }] },
        generationConfig: { maxOutputTokens: 2048 },
      }),
    }).then(async (r) => ({ status: r.status, body: await r.text() }));

  try {
    const r1 = await post(turn1Contents);
    assert.equal(r1.status, 200);
    const sess1 = listSessions().find((s) => s.id === opts.sid)!;
    assert.ok(
      sess1.state.blocks.some((b) => b.active && b.effectiveMessageIds.includes(collidingCoreId)),
      "pre-compact active block must cover colliding read_file call",
    );
    const preFloorCandidates = Object.values(sess1.state.messageRefs.byRaw)
      .filter((r) => /^m\d+$/.test(r))
      .map((r) => Number(r.slice(1)));
    const highestPreRef = Math.max(...preFloorCandidates);

    // Post-compact Turn 1: 2 messages (0 old IDs).
    const postCompact: Array<{ role: string; parts: Array<Record<string, unknown>> }> = [
      { role: "user", parts: [{ text: opts.compactSummaryText }] },
      { role: "model", parts: [{ text: "Resuming from summary." }] },
    ];
    assert.equal((await post(postCompact)).status, 200);
    const sessAfterCompact = listSessions().find((s) => s.id === opts.sid)!;
    if (opts.expectImmediateRebase) {
      assert.equal(sessAfterCompact.state.blocks.length, 0, "native compaction must rebase blocks immediately");
      const floorRef = sessAfterCompact.state.messageRefs.byRaw[REF_FLOOR_RAW_ID];
      assert.ok(floorRef, "ref floor must be preserved after rebase");
      assert.ok(Number(floorRef!.slice(1)) >= highestPreRef, "ref floor must stay >= highest pre-compact ref");
    }

    // Grow post-compact history 2 -> 4 -> 6 -> 8 -> 12 so #1001 stays blind.
    for (const targetLen of [4, 6, 8, 12]) {
      while (postCompact.length < targetLen) {
        const idx = postCompact.length;
        postCompact.push({
          role: idx % 2 === 0 ? "user" : "model",
          parts: [{ text: `post_compact_msg_${idx}` }],
        });
      }
      assert.equal((await post(postCompact)).status, 200);
    }

    // Colliding 3-way parallel read_file burst: call 0 matches pre-compact old_r0.
    postCompact.push(
      {
        role: "model",
        parts: [
          makeReadCall("new_r0", sharedReadArgs, "sig-new"),
          makeReadCall("new_r1", { Path: "/repo/NewA.cs", StartLine: 1, EndLine: 50 }),
          makeReadCall("new_r2", { Path: "/repo/NewB.cs", StartLine: 1, EndLine: 50 }),
        ],
      },
      {
        role: "user",
        parts: [
          { functionResponse: { name: "read_file", id: "new_r0", response: { output: "NEW_SCENE_DATA" } } },
          { functionResponse: { name: "read_file", id: "new_r1", response: { output: "NEW_A_DATA" } } },
          { functionResponse: { name: "read_file", id: "new_r2", response: { output: "NEW_B_DATA" } } },
        ],
      },
    );
    assert.equal((await post(postCompact)).status, 200);

    const sessFinal = listSessions().find((s) => s.id === opts.sid)!;
    if (!opts.expectImmediateRebase) {
      assert.ok(
        sessFinal.state.blocks.every((b) => !b.active),
        "dead pre-compact block must not resurrect on 1/N hash collision",
      );
    }

    const fwd = forwards[forwards.length - 1]!;
    const outContents = fwd.contents as Array<{ role: string; parts: Array<Record<string, unknown>> }>;
    const toolTurn = outContents.find(
      (c) => c.role === "model" && c.parts.some((p) => p.functionCall !== undefined),
    );
    assert.ok(toolTurn, "new 3-way parallel read_file turn must survive");
    const fcParts = toolTurn!.parts.filter((p) => p.functionCall !== undefined);
    assert.equal(fcParts.length, 3, "all three parallel read_file calls must survive");
    assert.equal(fcParts[0]!.thoughtSignature, "sig-new", "first functionCall must retain sig-new");
  } finally {
    proxy.close();
    proxy.closeIdleConnections?.();
    await once(proxy, "close");
    upstream.close();
    upstream.closeIdleConnections?.();
    await once(upstream, "close");
  }
}

test("google-wire: <CONTEXT_SUMMARY> 2-msg /compact rebases immediately and preserves colliding 3-way read_file", async () => {
  await runIncrementalCompactScenario({
    sid: "gemini-ctx-summary-compact-e2e",
    compactSummaryText:
      "<CONTEXT_SUMMARY>\nThe following is a summary of the conversation history that has been truncated to fit within the context window.\n</CONTEXT_SUMMARY>",
    expectImmediateRebase: true,
  });
});

test("google-wire: unframed 2-msg /compact growing 2->12 does not resurrect dead block on colliding 3-way read_file", async () => {
  await runIncrementalCompactScenario({
    sid: "gemini-unframed-compact-e2e",
    compactSummaryText: "Starting fresh after manual trim with no marker tag.",
    expectImmediateRebase: false,
  });
});
