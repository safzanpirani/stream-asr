import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";
import { setTimeout as sleep } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import {
  AsrEngine,
  EngineAbortedError,
  EngineBusyError,
  EngineTimeoutError,
  EngineUnhealthyError,
  normalizeStreamText,
  validateStreamParams,
} from "../server/engine.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_WORKER = path.join(__dirname, "fake-worker.mjs");

function makeConfig(overrides = {}) {
  return {
    modelPath: "/dev/null",
    modelId: "parakeet-unified-en-0.6b",
    backend: "vulkan",
    nThreads: 2,
    defaults: {
      leftMs: 4000,
      chunkMs: 160,
      rightMs: 80,
      finalMode: "hybrid",
      hybridMaxMs: 5000,
    },
    maxSessionSeconds: 300,
    idleTimeoutMs: 5000,
    queueWaitTimeoutMs: 5000,
    maxLeaseMs: 10000,
    finalizeTimeoutMs: 5000,
    inferenceCallTimeoutMs: 500,
    abortGraceMs: 200,
    initTimeoutMs: 5000,
    maxQueueDepth: 8,
    maxAggregateBufferedBytes: 16 * 1024 * 1024,
    maxRestarts: 2,
    restartWindowMs: 60000,
    ...overrides,
  };
}

function defaultParams(extra = {}) {
  return validateStreamParams(extra, makeConfig().defaults);
}

test("Finding #10: normalizeStreamText preserves joining space and handles outer whitespace", () => {
  const a = normalizeStreamText({ full: " Hello world ", committed: " Hello", tentative: " world " });
  assert.deepEqual(a, { text: "Hello world", committed: "Hello", tentative: " world" });
  assert.equal(a.committed + a.tentative, a.text);

  const b = normalizeStreamText({ full: "Hello world", committed: "Hello ", tentative: "world" });
  assert.deepEqual(b, { text: "Hello world", committed: "Hello ", tentative: "world" });
  assert.equal(b.committed + b.tentative, b.text);

  const c = normalizeStreamText({ full: "   ", committed: "  ", tentative: " " });
  assert.deepEqual(c, { text: "", committed: "", tentative: "" });
});

test("Finding #10: partial diff emits on stable-prefix change, retraction to empty, and keeps separator", async () => {
  const engine = new AsrEngine(makeConfig(), { workerPath: FAKE_WORKER });
  await engine.init();
  try {
    const partials = [];
    const terminal = await new Promise((resolve) => {
      const utt = engine.createUtterance(
        defaultParams({ final_mode: "stream", vocabulary: ["__PARTIAL_SCENARIO__"] }),
        {
          onPartial: (ev) => {
            partials.push(ev);
            if (partials.length === 1) {
              utt.pushSamples(new Float32Array(320));
            } else if (partials.length === 2) {
              utt.pushSamples(new Float32Array(320));
            } else if (partials.length === 3) {
              utt.end();
            }
          },
          onFinal: (ev) => resolve({ kind: "final", ev }),
          onError: (code, msg) => resolve({ kind: "error", code, msg }),
        }
      );
      utt.pushSamples(new Float32Array(320));
    });

    assert.equal(terminal.kind, "final");
    assert.equal(partials.length, 3);
    // 1. Joining space preserved
    assert.equal(partials[0].text, "Hello world");
    assert.equal(partials[0].committed, "Hello");
    assert.equal(partials[0].tentative, " world");
    assert.equal(partials[0].committed + partials[0].tentative, partials[0].text);
    // 2. Stable-prefix advancement emitted even though full text is unchanged
    assert.equal(partials[1].text, "Hello world");
    assert.equal(partials[1].committed, "Hello world");
    assert.equal(partials[1].tentative, "");
    // 3. Retraction to empty emitted
    assert.equal(partials[2].text, "");
    assert.equal(partials[2].committed, "");
    assert.equal(partials[2].tentative, "");
  } finally {
    await engine.dispose();
  }
});

test("Finding #4: hung feed() triggers hard deadline, kills stuck worker, releases lease, and recovers", async () => {
  const engine = new AsrEngine(makeConfig({ inferenceCallTimeoutMs: 150, maxRestarts: 2 }), {
    workerPath: FAKE_WORKER,
  });
  await engine.init();
  try {
    assert.equal(engine.healthy, true);

    const errEv = await new Promise((resolve) => {
      const utt = engine.createUtterance(
        defaultParams({ final_mode: "stream", vocabulary: ["__HANG_FEED__"] }),
        {
          onFinal: (ev) => resolve({ kind: "final", ev }),
          onCancelled: () => resolve({ kind: "cancelled" }),
          onError: (code, message) => resolve({ kind: "error", code, message }),
        }
      );
      utt.pushSamples(new Float32Array(640));
    });

    assert.equal(errEv.kind, "error");
    assert.equal(errEv.code, "inference_timeout");
    // Immediately after timeout, engine is recovering (unhealthy) and lease is released.
    assert.equal(engine.busy, false);

    // Wait for automatic worker recovery and verify subsequent inference works!
    const res = await engine.runOffline(new Float32Array(1600));
    assert.equal(res.text, "offline:1600");
    assert.equal(engine.healthy, true);
  } finally {
    await engine.dispose();
  }
});

test("Finding #4: cooperative abort cancels offline run without killing worker", async () => {
  const engine = new AsrEngine(makeConfig({ inferenceCallTimeoutMs: 5000 }), {
    workerPath: FAKE_WORKER,
  });
  await engine.init();
  try {
    const pidBefore = engine._worker.pid;
    const ac = new AbortController();
    const p = engine.runOffline(new Float32Array(1600), {
      vocabulary: ["__SLOW_OFFLINE__"],
      signal: ac.signal,
    });
    setTimeout(() => ac.abort(), 50);
    await assert.rejects(() => p, EngineAbortedError);
    assert.equal(engine.busy, false);
    assert.equal(engine.healthy, true);
    // Worker stayed alive (same PID)!
    assert.equal(engine._worker.pid, pidBefore);

    // Next call succeeds immediately.
    const next = await engine.runOffline(new Float32Array(800));
    assert.equal(next.text, "offline:800");
  } finally {
    await engine.dispose();
  }
});

test("Finding #4: session recreation failure fails closed and marks engine wedged when recovery exhausted", async () => {
  const engine = new AsrEngine(makeConfig({ maxRestarts: 0 }), {
    workerPath: FAKE_WORKER,
  });
  await engine.init();
  try {
    await assert.rejects(
      () => engine.runOffline(new Float32Array(1600), { vocabulary: ["__FAIL_RECREATE__"] }),
      EngineUnhealthyError
    );
    assert.equal(engine.healthy, false);
    assert.equal(engine.state, "wedged");

    // Subsequent calls fail closed immediately.
    await assert.rejects(() => engine.runOffline(new Float32Array(1600)), EngineUnhealthyError);
    assert.throws(
      () => engine.createUtterance(defaultParams(), {}),
      EngineUnhealthyError
    );
  } finally {
    await engine.dispose();
  }
});

test("Finding #6: queued cancel emits immediately without waiting FIFO turn; cancel during finalize emits exactly one event", async () => {
  const engine = new AsrEngine(makeConfig({ inferenceCallTimeoutMs: 3000 }), {
    workerPath: FAKE_WORKER,
  });
  await engine.init();
  try {
    // 1. Occupy lease with a slow offline run (~2000ms).
    const ac1 = new AbortController();
    const holder = engine.runOffline(new Float32Array(1600), {
      vocabulary: ["__SLOW_OFFLINE__"],
      signal: ac1.signal,
    });

    // 2. Queue an utterance behind it, then cancel immediately.
    const events2 = [];
    const t0 = performance.now();
    const utt2 = engine.createUtterance(defaultParams({ final_mode: "stream" }), {
      onPartial: (ev) => events2.push({ kind: "partial", ev }),
      onFinal: (ev) => events2.push({ kind: "final", ev }),
      onCancelled: () => events2.push({ kind: "cancelled", at: performance.now() - t0 }),
      onError: (code, msg) => events2.push({ kind: "error", code, msg }),
    });
    assert.equal(utt2.queued, true);
    assert.equal(engine.queueDepth, 1);

    utt2.cancel();
    // Must emit cancelled synchronously and remove from queue immediately!
    assert.equal(events2.length, 1);
    assert.equal(events2[0].kind, "cancelled");
    assert.ok(events2[0].at < 50, `expected immediate cancel, took ${events2[0].at}ms`);
    assert.equal(engine.queueDepth, 0);

    // Release holder.
    ac1.abort();
    await assert.rejects(() => holder, EngineAbortedError);

    // 3. Cancel during slow finalize -> emits cancelled immediately, and NO second terminal event when finalize returns!
    const events3 = [];
    const utt3 = engine.createUtterance(
      defaultParams({ final_mode: "stream", vocabulary: ["__SLOW_FINALIZE__"] }),
      {
        onFinal: (ev) => events3.push({ kind: "final", ev }),
        onCancelled: () => events3.push({ kind: "cancelled" }),
        onError: (code, msg) => events3.push({ kind: "error", code, msg }),
      }
    );
    utt3.pushSamples(new Float32Array(640));
    await new Promise((r) => setTimeout(r, 40));
    utt3.end();
    await new Promise((r) => setTimeout(r, 40));
    utt3.cancel();
    assert.deepEqual(events3, [{ kind: "cancelled" }]);

    // Wait past the 400ms slow finalize duration and confirm no duplicate event arrived.
    await new Promise((r) => setTimeout(r, 500));
    assert.deepEqual(events3, [{ kind: "cancelled" }]);
    assert.equal(engine.busy, false);

    // 4. Length error emits ONLY ONE error event, never followed by cancelled!
    const events4 = [];
    const utt4 = engine.createUtterance(defaultParams({ final_mode: "stream" }), {
      onFinal: () => events4.push("final"),
      onCancelled: () => events4.push("cancelled"),
      onError: (code) => events4.push(`error:${code}`),
    });
    // Push > 300s of samples (300 * 16000 + 1)
    utt4.pushSamples(new Float32Array(300 * 16000 + 1));
    await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual(events4, ["error:session_too_long"]);
    assert.equal(engine.bufferedBytes, 0);
  } finally {
    await engine.dispose();
  }
});

test("Finding #5: queue depth cap and aggregate byte budget reject excess before buffering", async () => {
  const engine = new AsrEngine(
    makeConfig({ maxQueueDepth: 1, maxAggregateBufferedBytes: 4096 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    // Occupy lease with utterance 1.
    const utt1 = engine.createUtterance(defaultParams({ final_mode: "stream" }), {});
    assert.equal(utt1.queued, false);

    // Queue utterance 2 (fills maxQueueDepth = 1).
    const utt2 = engine.createUtterance(defaultParams({ final_mode: "stream" }), {});
    assert.equal(utt2.queued, true);

    // Utterance 3 must be rejected synchronously before buffering!
    assert.throws(() => engine.createUtterance(defaultParams(), {}), EngineBusyError);
    await assert.rejects(() => engine.runOffline(new Float32Array(160)), EngineBusyError);

    // Pushing more than maxAggregateBufferedBytes (4096 bytes = 1024 float32 samples) rejects utt2 with server_busy.
    const err2 = [];
    utt2.onError = (code) => err2.push(code);
    const accepted = utt2.pushSamples(new Float32Array(2000));
    assert.equal(accepted, false);
    assert.deepEqual(err2, ["server_busy"]);

    utt1.cancel();
    await new Promise((r) => setTimeout(r, 50));
    assert.equal(engine.bufferedBytes, 0);
    assert.equal(engine.busy, false);
  } finally {
    await engine.dispose();
  }
});

test("Finding #2 & #4: hung finalize() hits finalize deadline, kills stuck worker, releases lease, and recovers", async () => {
  const engine = new AsrEngine(
    makeConfig({ inferenceCallTimeoutMs: 5000, finalizeTimeoutMs: 150, maxRestarts: 2 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    const events = [];
    await new Promise((resolve) => {
      const utt = engine.createUtterance(
        defaultParams({ final_mode: "stream", vocabulary: ["__HANG_FINALIZE__"] }),
        {
          onFinal: (ev) => {
            events.push({ kind: "final", ev });
            resolve();
          },
          onCancelled: () => {
            events.push({ kind: "cancelled" });
            resolve();
          },
          onError: (code, message) => {
            events.push({ kind: "error", code, message });
            resolve();
          },
        }
      );
      utt.pushSamples(new Float32Array(640));
      setTimeout(() => utt.end(), 30);
    });

    assert.equal(events.length, 1);
    assert.equal(events[0].kind, "error");
    assert.equal(events[0].code, "finalize_timeout");

    // Engine recovers and serves the next call cleanly.
    const next = await engine.runOffline(new Float32Array(1600));
    assert.equal(next.text, "offline:1600");
    assert.equal(engine.healthy, true);
  } finally {
    await engine.dispose();
  }
});

test("Finding #2: separate wall-clock deadlines for queue wait and max lease", async () => {
  const engine = new AsrEngine(
    makeConfig({
      idleTimeoutMs: 5000,
      queueWaitTimeoutMs: 120,
      maxLeaseMs: 220,
      inferenceCallTimeoutMs: 5000,
    }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    const events1 = [];
    const utt1 = engine.createUtterance(defaultParams({ final_mode: "stream" }), {
      onError: (code) => events1.push(code),
      onCancelled: () => events1.push("cancelled"),
    });
    // Trickle valid samples every 40ms to keep idle alive — must still hit maxLeaseMs (220ms)!
    const trickle = setInterval(() => {
      utt1.pushSamples(new Float32Array(160));
    }, 40);

    // Queue a second utterance behind utt1 — must hit queueWaitTimeoutMs (120ms)!
    const events2 = [];
    engine.createUtterance(defaultParams({ final_mode: "stream" }), {
      onError: (code) => events2.push(code),
      onCancelled: () => events2.push("cancelled"),
    });

    await new Promise((r) => setTimeout(r, 360));
    clearInterval(trickle);

    assert.deepEqual(events2, ["queue_timeout"]);
    assert.deepEqual(events1, ["lease_timeout"]);
    assert.equal(engine.busy, false);
    assert.equal(engine.queueDepth, 0);
  } finally {
    await engine.dispose();
  }
});

test("Review-2 #2: watchdog abort of offline run reports EngineTimeoutError (not aborted) and late success cannot override deadline", async () => {
  const engine = new AsrEngine(
    makeConfig({ inferenceCallTimeoutMs: 80, abortGraceMs: 400 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    const pidBefore = engine._worker.pid;

    // 1. Offline run hits watchdog -> sends cooperative abort -> worker replies aborted -> MUST reject with EngineTimeoutError!
    await assert.rejects(
      () => engine.runOffline(new Float32Array(1600), { vocabulary: ["__SLOW_OFFLINE__"] }),
      (err) => {
        assert.ok(err instanceof EngineTimeoutError, `expected EngineTimeoutError, got ${err?.name}: ${err?.message}`);
        assert.equal(err.status, 504);
        return true;
      }
    );
    // Worker cooperatively aborted cleanly so it stayed alive.
    assert.equal(engine.healthy, true);
    assert.equal(engine._worker.pid, pidBefore);

    // 2. Offline run hits watchdog at 80ms, worker returns late success at 160ms (inside 400ms abortGraceMs)
    //    -> latched EngineTimeoutError MUST win over late success!
    await assert.rejects(
      () => engine.runOffline(new Float32Array(1600), { vocabulary: ["__LATE_SUCCESS_OFFLINE__"] }),
      (err) => {
        assert.ok(err instanceof EngineTimeoutError, `expected EngineTimeoutError, got ${err?.name}: ${err?.message}`);
        assert.equal(err.status, 504);
        return true;
      }
    );
    assert.equal(engine.healthy, true);
    assert.equal(engine.busy, false);
  } finally {
    await engine.dispose();
  }
});

test("Review-2 #3: real worker rejects overlapping commands; supervisor drains/kills before dispose without overwriting pending call", async () => {
  const { createWorkerRuntime } = await import("../server/worker.mjs");
  const replies = [];
  let releaseRun;
  const fakeModel = {
    backend: "FakeBackend",
    arch: "parakeet",
    variant: "test",
    device: { description: "Fake GPU", kind: "vulkan", name: "Fake" },
    capabilities: { supportsStreaming: true },
    supports: () => true,
    dispose: () => {},
    createSession: () => ({
      run: async (samples) => {
        if (samples.length === 1600) {
          await new Promise((r) => {
            releaseRun = r;
          });
        }
        return { text: "ok", words: [] };
      },
      stream: async () => ({
        feed: async () => ({ resultChanged: false }),
        finalize: async () => {},
        reset: () => {},
        text: { full: "", committed: "", tentative: "" },
        revision: 1,
      }),
      dispose: () => {},
    }),
  };

  let exited = null;
  const runtime = createWorkerRuntime({
    loadModel: async () => fakeModel,
    send: (m) => replies.push(m),
    exit: (code) => {
      exited = code;
    },
  });

  await runtime.onMessage({ id: 1, type: "init", config: makeConfig() });
  assert.equal(replies.length, 1);
  assert.equal(replies[0].ok, true);

  // Start a blocking offline run (id=2), then send overlapping stream_begin (id=3) and dispose (id=4).
  const pRun = runtime.onMessage({ id: 2, type: "run_offline", samples: new Float32Array(1600), opts: {} });
  await runtime.onMessage({ id: 3, type: "stream_begin", opts: {} });
  await runtime.onMessage({ id: 4, type: "dispose" });

  assert.equal(exited, null, "overlapping dispose must not exit while command is in flight");
  const r3 = replies.find((r) => r.id === 3);
  const r4 = replies.find((r) => r.id === 4);
  assert.equal(r3?.ok, false);
  assert.equal(r3?.error?.code, "worker_busy");
  assert.equal(r4?.ok, false);
  assert.equal(r4?.error?.code, "worker_busy");

  releaseRun();
  await pRun;
  const r2 = replies.find((r) => r.id === 2);
  assert.equal(r2?.ok, true);

  // Supervisor dispose while a hung feed is in flight kills/drains cleanly without overwriting pending call.
  const engine = new AsrEngine(makeConfig({ inferenceCallTimeoutMs: 5000, abortGraceMs: 100 }), {
    workerPath: FAKE_WORKER,
  });
  await engine.init();
  const utt = engine.createUtterance(defaultParams({ final_mode: "stream", vocabulary: ["__HANG_FEED__"] }), {});
  utt.pushSamples(new Float32Array(640));
  await new Promise((r) => setTimeout(r, 50));
  assert.ok(engine._pendingCall !== null, "expected hung feed to be in flight");
  await engine.dispose();
  assert.equal(engine.state, "disposed");
  assert.equal(engine._pendingCall, null);
});

test("Review-2 #3: failed spawn settles cleanly, IPC failure uses one path, and death-wait timeout fails closed (never spawns 2nd GPU worker)", async () => {
  const { EventEmitter } = await import("node:events");

  // 1. Failed spawn (error event with pid === undefined, no exit event) must settle init() and dispose() promptly.
  const engineBadSpawn = new AsrEngine(makeConfig(), {
    forkFn: () => {
      const fakeChild = new EventEmitter();
      fakeChild.pid = undefined;
      fakeChild.connected = false;
      fakeChild.kill = () => {};
      queueMicrotask(() => fakeChild.emit("error", Object.assign(new Error("spawn ENOENT"), { code: "ENOENT" })));
      return fakeChild;
    },
  });
  await assert.rejects(() => engineBadSpawn.init(), EngineUnhealthyError);
  assert.equal(engineBadSpawn.state, "wedged");
  await engineBadSpawn.dispose();

  // 2. Unkillable worker (ignores SIGKILL / never emits exit): recovery death-wait times out and FAILS CLOSED
  //    without ever calling forkFn a second time!
  let spawnCount = 0;
  let wedgedReason = null;
  const engineUnkillable = new AsrEngine(
    makeConfig({ inferenceCallTimeoutMs: 80, deathWaitTimeoutMs: 120, maxRestarts: 3 }),
    {
      onWedged: (r) => {
        wedgedReason = r;
      },
      forkFn: () => {
        spawnCount++;
        const fakeChild = new EventEmitter();
        fakeChild.pid = 99999;
        fakeChild.connected = true;
        fakeChild.kill = () => {
          // Intentionally never emits 'exit' to simulate unkillable D-state GPU process.
        };
        fakeChild.send = (msg, cb) => {
          cb?.(null);
          if (msg.type === "init") {
            queueMicrotask(() =>
              fakeChild.emit("message", {
                id: msg.id,
                ok: true,
                result: {
                  loadMs: 1,
                  prewarmMs: 1,
                  backend: "FakeBackend",
                  device: "Fake GPU",
                  deviceKind: "vulkan",
                  arch: "parakeet",
                  variant: "test",
                  supportsStreaming: true,
                  supportsVocabulary: true,
                },
              })
            );
          }
          // All other commands hang forever.
        };
        return fakeChild;
      },
    }
  );
  await engineUnkillable.init();
  assert.equal(spawnCount, 1);

  await assert.rejects(
    () => engineUnkillable.runOffline(new Float32Array(1600)),
    EngineTimeoutError
  );

  // Wait past deathWaitTimeoutMs (120ms) for recovery to fail closed.
  await new Promise((r) => setTimeout(r, 250));
  assert.equal(spawnCount, 1, "MUST NEVER spawn a second GPU worker when previous worker did not exit");
  assert.equal(engineUnkillable.state, "wedged");
  assert.match(wedgedReason || "", /did not exit/i);
  await engineUnkillable.dispose();
});

test("Review-2 #4: waiters are not promoted during recovery and keep their queue deadline", async () => {
  // Use slow init (450ms) so recovery lasts longer than Job 2's queueWaitTimeoutMs (120ms),
  // while Job 3 with a longer queueWaitTimeoutMs (2000ms) waits until the replacement worker is ready.
  const engine = new AsrEngine(
    makeConfig({
      inferenceCallTimeoutMs: 100,
      queueWaitTimeoutMs: 2000,
      maxRestarts: 2,
    }),
    {
      workerPath: FAKE_WORKER,
      workerEnv: { FAKE_INIT_DELAY_MS: "350" },
    }
  );
  await engine.init();
  try {
    // Job 1 hangs feed -> triggers recovery at ~100ms.
    const j1Done = new Promise((resolve) => {
      const utt1 = engine.createUtterance(
        defaultParams({ final_mode: "stream", vocabulary: ["__HANG_FEED__"] }),
        { onError: (code) => resolve(code) }
      );
      utt1.pushSamples(new Float32Array(640));
    });

    // Job 2 queues with short queueWaitTimeoutMs=160ms -> must time out in queue during recovery!
    const j2Promise = engine.runOffline(new Float32Array(800), { queueWaitTimeoutMs: 160 });
    // Job 3 queues with longer queueWaitTimeoutMs=2000ms -> must NOT run until replacement worker is ready, then succeed!
    const j3Promise = engine.runOffline(new Float32Array(1600), { queueWaitTimeoutMs: 2000 });

    const j1Code = await j1Done;
    assert.equal(j1Code, "inference_timeout");
    assert.equal(engine.state, "recovering");
    // While recovering, lease must NOT have been handed out to queued waiters!
    assert.equal(engine.busy, false);

    await assert.rejects(
      () => j2Promise,
      (err) => {
        assert.ok(err instanceof EngineTimeoutError);
        assert.equal(err.code, "queue_timeout");
        return true;
      }
    );

    const j3Res = await j3Promise;
    assert.equal(j3Res.text, "offline:1600");
    assert.equal(engine.healthy, true);
    assert.equal(engine.busy, false);
  } finally {
    await engine.dispose();
  }
});

test("Review-2 #4: worker death between feeds immediately fails bound stream and releases lease", async () => {
  const engine = new AsrEngine(
    makeConfig({ idleTimeoutMs: 5000, inferenceCallTimeoutMs: 5000, maxRestarts: 2 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    const gen1 = engine.workerGen;
    const events = [];
    const done = new Promise((resolve) => {
      const utt = engine.createUtterance(
        defaultParams({ final_mode: "stream", vocabulary: ["__CRASH_AFTER_FEED__"] }),
        {
          onPartial: (ev) => events.push({ kind: "partial", text: ev.text }),
          onFinal: (ev) => {
            events.push({ kind: "final", ev });
            resolve();
          },
          onError: (code, msg) => {
            events.push({ kind: "error", code, msg });
            resolve();
          },
        }
      );
      // Push one chunk, then stay idle (do NOT send more audio or end). Worker crashes 30ms after feed #1.
      utt.pushSamples(new Float32Array(640));
    });

    await done;
    assert.equal(events.length, 2);
    assert.equal(events[0].kind, "partial");
    assert.equal(events[1].kind, "error");
    assert.equal(events[1].code, "engine_unhealthy");

    // Lease released and engine recovers on a new worker generation.
    const next = await engine.runOffline(new Float32Array(800));
    assert.equal(next.text, "offline:800");
    assert.ok(engine.workerGen > gen1);
    assert.equal(engine.busy, false);
  } finally {
    await engine.dispose();
  }
});

test("Review-2 #4: WS cancel during hung stream call triggers short cancelGraceMs (not long watchdog) and releases lease", async () => {
  const engine = new AsrEngine(
    makeConfig({
      inferenceCallTimeoutMs: 10000, // Long watchdog (10s)
      cancelGraceMs: 120, // Short cancel grace (120ms)
      maxRestarts: 2,
    }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    const events = [];
    const utt = engine.createUtterance(
      defaultParams({ final_mode: "stream", vocabulary: ["__HANG_FEED__"] }),
      {
        onCancelled: () => events.push("cancelled"),
        onError: (code) => events.push(`error:${code}`),
        onFinal: () => events.push("final"),
      }
    );
    utt.pushSamples(new Float32Array(640));
    await new Promise((r) => setTimeout(r, 50));

    const t0 = performance.now();
    utt.cancel();
    assert.deepEqual(events, ["cancelled"]);

    // Wait for short cancelGraceMs kill + lease release (must happen far before the 10s watchdog!).
    const next = await engine.runOffline(new Float32Array(800));
    const elapsed = performance.now() - t0;
    assert.equal(next.text, "offline:800");
    assert.ok(elapsed < 2000, `expected prompt recovery via cancelGraceMs, took ${Math.round(elapsed)}ms`);
    assert.deepEqual(events, ["cancelled"]);
  } finally {
    await engine.dispose();
  }
});

test("Review-2 #5: ByteBudget stays charged through in-flight stream_feed IPC and reserves before concatFloat32", async () => {
  // 1. Charge stays held during slow stream_feed IPC (even if cancel fires mid-IPC), released only when IPC settles.
  const engine = new AsrEngine(
    makeConfig({ cancelGraceMs: 500, maxAggregateBufferedBytes: 64 * 1024 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    const utt = engine.createUtterance(
      defaultParams({ final_mode: "stream", vocabulary: ["__SLOW_FEED__"] }),
      {}
    );
    // 1000 float32 samples coalesced into one fixed 160 ms block (2560 samples = 10240 bytes).
    utt.pushSamples(new Float32Array(1000));
    // Wait 50ms so stream_feed IPC is actively in flight (takes 200ms).
    await sleep(50);
    assert.equal(engine.bufferedBytes, 10240, "in-flight stream_feed block must remain charged in ByteBudget");

    // Even if cancelled mid-IPC, charge stays held until IPC settles!
    utt.cancel();
    assert.equal(engine.bufferedBytes, 10240, "cancel must not release in-flight IPC bytes before IPC settles");
    await new Promise((r) => setTimeout(r, 250));
    assert.equal(engine.bufferedBytes, 0, "bytes released once IPC settles");
  } finally {
    await engine.dispose();
  }

  // 2. Offline finalization concatFloat32 reserves before allocating (tight budget rejects cleanly with server_busy).
  const tightEngine = new AsrEngine(
    // Each chunk of 250 samples = 1000 bytes; offline mode retains both pending (1000) + allChunks (1000).
    // Two chunks = 2000 bytes in allChunks; concatFloat32 needs another 2000 bytes simultaneously (4000 > 3500)!
    makeConfig({ maxAggregateBufferedBytes: 3500 }),
    { workerPath: FAKE_WORKER }
  );
  await tightEngine.init();
  try {
    // Feed two 250-sample (1000-byte) chunks sequentially so pendingChunks drains after each partial,
    // leaving 2000 bytes in allChunks. On end(), concatFloat32 needs +2000 bytes -> 4000 > 3500 -> server_busy!
    const events2 = [];
    const done2 = new Promise((resolve) => {
      let partials = 0;
      const utt2 = tightEngine.createUtterance(defaultParams({ final_mode: "offline" }), {
        onPartial: () => {
          partials++;
          if (partials === 1) {
            // Now pendingChunks=0, allChunks=1200. Next chunk needs 2400 -> total 3600? Wait: 250 samples = 1000 bytes!
            utt2.pushSamples(new Float32Array(250));
          } else if (partials === 2) {
            // Now pendingChunks=0, allChunks=2000 bytes (2 chunks). concatFloat32 needs +2000 = 4000 > 3500!
            utt2.end();
          }
        },
        onError: (code) => {
          events2.push(`error:${code}`);
          resolve();
        },
        onFinal: () => {
          events2.push("final");
          resolve();
        },
      });
      // Chunk 1: 250 samples = 1000 bytes (pending 1000 + allChunks 1000 = 2000 <= 3500).
      // After partial 1: pending 0, allChunks 1000.
      // Chunk 2: 250 samples = 1000 bytes (pending 1000 + allChunks 1000 -> total 3000 <= 3500).
      // After partial 2: pending 0, allChunks 2000.
      // On end(): concatFloat32 needs +2000 -> 4000 > 3500 -> MUST fail with server_busy!
      utt2.pushSamples(new Float32Array(250));
    });
    await done2;
    assert.deepEqual(events2, ["error:server_busy"]);
    assert.equal(tightEngine.bufferedBytes, 0);
  } finally {
    await tightEngine.dispose();
  }
});

test("Review-3 #1a: stream_begin completing during cancel grace is reset in finally without killing worker", async () => {
  const engine = new AsrEngine(
    makeConfig({ cancelGraceMs: 400, inferenceCallTimeoutMs: 5000 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    const pidBefore = engine._worker.pid;
    const genBefore = engine.workerGen;

    const events1 = [];
    const utt1 = engine.createUtterance(
      defaultParams({ final_mode: "stream", vocabulary: ["__SLOW_BEGIN__"] }),
      {
        onCancelled: () => events1.push("cancelled"),
        onError: (code) => events1.push(`error:${code}`),
        onFinal: () => events1.push("final"),
      }
    );
    // Cancel while stream_begin (120ms) is still in flight; it completes inside cancelGraceMs (400ms).
    await sleep(30);
    utt1.cancel();
    assert.deepEqual(events1, ["cancelled"]);

    // Next utterance asserts activeStream was cleaned up via stream_reset on the SAME worker PID.
    const events2 = [];
    const done2 = new Promise((resolve) => {
      const utt2 = engine.createUtterance(
        defaultParams({ final_mode: "stream", vocabulary: ["__ASSERT_NO_LEAKED_STREAM__"] }),
        {
          onFinal: (ev) => {
            events2.push({ kind: "final", ev });
            resolve();
          },
          onError: (code, message) => {
            events2.push({ kind: "error", code, message });
            resolve();
          },
        }
      );
      utt2.pushSamples(new Float32Array(640));
      utt2.end();
    });
    await done2;

    assert.equal(events2.length, 1);
    assert.equal(events2[0].kind, "final", `expected clean final, got ${JSON.stringify(events2[0])}`);
    assert.equal(engine._worker.pid, pidBefore, "worker should stay alive when stream_begin finishes inside cancelGraceMs");
    assert.equal(engine.workerGen, genBefore);
    assert.equal(engine.healthy, true);
    assert.deepEqual(events1, ["cancelled"]);
  } finally {
    await engine.dispose();
  }
});

test("Review-3 #1b: cancel during slow stream_reset in end() and in finally respects cancelGraceMs (does not hold lease 2s)", async () => {
  const engine = new AsrEngine(
    makeConfig({ cancelGraceMs: 120, inferenceCallTimeoutMs: 5000, maxRestarts: 0 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    // 1. Cancel during end()'s stream_reset (cleanup: false, 0 samples triggers stream_reset).
    const utt1 = engine.createUtterance(
      defaultParams({ final_mode: "stream", vocabulary: ["__SLOW_RESET__"] }),
      {}
    );
    await sleep(40);
    utt1.end();
    await sleep(30);

    const t0 = performance.now();
    utt1.cancel();
    const res1 = await engine.runOffline(new Float32Array(800));
    const dt1 = performance.now() - t0;
    assert.equal(res1.text, "offline:800");
    assert.ok(dt1 < 1200, `expected cancel during end() reset to settle well under 2s, took ${Math.round(dt1)}ms`);
    assert.equal(engine.healthy, true);

    // 2. Cancel on active stream triggers cleanup stream_reset in finally capped at cancelGraceMs (not 2s).
    const utt2 = engine.createUtterance(
      defaultParams({ final_mode: "stream", vocabulary: ["__SLOW_RESET__"] }),
      {}
    );
    await sleep(40);

    const t1 = performance.now();
    utt2.cancel();
    const res2 = await engine.runOffline(new Float32Array(800));
    const dt2 = performance.now() - t1;
    assert.equal(res2.text, "offline:800");
    assert.ok(dt2 < 1200, `expected cleanup reset to settle well under 2s, took ${Math.round(dt2)}ms`);
    assert.equal(engine.healthy, true);
  } finally {
    await engine.dispose();
  }
});

test("Review-3 #1c: large 2s frame splits into 160ms blocks so cancel finishes inside cancelGraceMs without killing worker", async () => {
  const engine = new AsrEngine(
    makeConfig({ cancelGraceMs: 220, inferenceCallTimeoutMs: 5000, blockSamples: 2560 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    const pidBefore = engine._worker.pid;
    const utt = engine.createUtterance(
      defaultParams({ final_mode: "stream", vocabulary: ["__PROPORTIONAL_FEED__"] }),
      {}
    );
    // 2 seconds (32,000 samples) would take ~500ms unsplit (> 220ms cancelGraceMs),
    // but split into 2560-sample (160ms) blocks each feed takes ~40ms.
    utt.pushSamples(new Float32Array(32000));
    await sleep(50);

    const t0 = performance.now();
    utt.cancel();
    const res = await engine.runOffline(new Float32Array(800), {
      vocabulary: ["__ASSERT_NO_LEAKED_STREAM__"],
    });
    const dt = performance.now() - t0;
    assert.equal(res.text, "offline:800");
    assert.equal(engine._worker.pid, pidBefore, "bounded 160ms feed block must cancel without killing worker");
    assert.ok(dt < 500, `expected fast cancel cleanup, took ${Math.round(dt)}ms`);
    assert.equal(engine.bufferedBytes, 0);
  } finally {
    await engine.dispose();
  }
});

test("Review-3 #1d: repeated client cancel kills never trip wedged breaker, while real timeouts still do", async () => {
  const engine = new AsrEngine(
    makeConfig({ maxRestarts: 1, cancelGraceMs: 80, inferenceCallTimeoutMs: 140 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    // 3 consecutive cancel kills (> maxRestarts=1) must NOT trip the permanent wedged breaker.
    for (let i = 0; i < 3; i++) {
      const utt = engine.createUtterance(
        defaultParams({ final_mode: "stream", vocabulary: ["__HANG_FEED__"] }),
        {}
      );
      utt.pushSamples(new Float32Array(640));
      await sleep(35);
      utt.cancel();
      const ok = await engine.runOffline(new Float32Array(800));
      assert.equal(ok.text, "offline:800", `cancel-kill iteration ${i + 1} should recover`);
      assert.equal(engine.healthy, true);
    }
    assert.equal(engine._restartTimestamps.length, 0, "client cancels must never record breaker restarts");

    // Real timeout #1 consumes the single allowed restart and recovers.
    const err1 = await new Promise((resolve) => {
      const utt = engine.createUtterance(
        defaultParams({ final_mode: "stream", vocabulary: ["__HANG_FEED__"] }),
        { onError: (code) => resolve(code) }
      );
      utt.pushSamples(new Float32Array(640));
    });
    assert.equal(err1, "inference_timeout");
    const afterFirst = await engine.runOffline(new Float32Array(800));
    assert.equal(afterFirst.text, "offline:800");
    assert.equal(engine._restartTimestamps.length, 1);

    // Real timeout #2 exceeds maxRestarts=1 and trips the permanent wedged breaker.
    const err2 = await new Promise((resolve) => {
      const utt = engine.createUtterance(
        defaultParams({ final_mode: "stream", vocabulary: ["__HANG_FEED__"] }),
        { onError: (code) => resolve(code) }
      );
      utt.pushSamples(new Float32Array(640));
    });
    assert.equal(err2, "inference_timeout");
    assert.equal(engine.state, "wedged");
    assert.equal(engine.healthy, false);
  } finally {
    await engine.dispose();
  }
});

test("Review-3 #4: tiny frames coalesce into fixed 160ms blocks and drop refs before releasing ByteBudget", async () => {
  const engine = new AsrEngine(
    makeConfig({ maxAggregateBufferedBytes: 128 * 1024, blockSamples: 2560 }),
    { workerPath: FAKE_WORKER }
  );
  await engine.init();
  try {
    // Hold lease so queued utterance buffers its pushed samples without draining yet.
    const ac = new AbortController();
    const holder = engine.runOffline(new Float32Array(1600), {
      vocabulary: ["__SLOW_OFFLINE__"],
      signal: ac.signal,
    });

    const utt = engine.createUtterance(defaultParams({ final_mode: "offline" }), {});
    assert.equal(utt.queued, true);

    // Push 100 tiny 10-sample frames (1000 samples total <= 2560 block size).
    for (let i = 0; i < 100; i++) {
      assert.equal(utt.pushSamples(new Float32Array(10)), true);
    }
    assert.equal(utt.pendingBlocks.length, 1, "100 tiny frames must coalesce into 1 pending block");
    assert.equal(utt.offlineBlocks.length, 1, "100 tiny frames must coalesce into 1 offline block");
    assert.equal(engine.bufferedBytes, 2 * 2560 * 4, "exactly 2 fixed 160ms blocks charged");

    // Push 2000 more samples (total 3000 > 2560 -> spills into block #2).
    assert.equal(utt.pushSamples(new Float32Array(2000)), true);
    assert.equal(utt.pendingBlocks.length, 2);
    assert.equal(utt.offlineBlocks.length, 2);
    assert.equal(engine.bufferedBytes, 4 * 2560 * 4);

    // Cancel drops all block refs and releases full budget.
    utt.cancel();
    assert.equal(utt.pendingBlocks.length, 0);
    assert.equal(utt.offlineBlocks, null);
    assert.equal(engine.bufferedBytes, 0);

    ac.abort();
    await assert.rejects(() => holder, EngineAbortedError);
  } finally {
    await engine.dispose();
  }
});

test("Review-3 #6: absolute deadlines reject late worker replies and expired queue waiters before timers fire", async () => {
  const { EventEmitter } = await import("node:events");

  function spinMs(ms) {
    const until = performance.now() + ms;
    while (performance.now() < until) {
      // Busy-wait synchronously within the same event-loop turn so timers cannot fire first.
    }
  }

  let spinOnType = null;
  const engine = new AsrEngine(
    makeConfig({
      inferenceCallTimeoutMs: 25,
      finalizeTimeoutMs: 25,
      queueWaitTimeoutMs: 5000,
      cancelGraceMs: 0,
      maxRestarts: 0,
    }),
    {
      forkFn: () => {
        const fakeChild = new EventEmitter();
        fakeChild.pid = 42424;
        fakeChild.connected = true;
        fakeChild.kill = () => {
          fakeChild.connected = false;
          queueMicrotask(() => fakeChild.emit("exit", null, "SIGKILL"));
        };
        fakeChild.send = (msg, cb) => {
          cb?.(null);
          queueMicrotask(() => {
            if (msg.type === "init") {
              fakeChild.emit("message", {
                id: msg.id,
                ok: true,
                result: {
                  loadMs: 1,
                  prewarmMs: 1,
                  backend: "FakeBackend",
                  device: "Fake GPU",
                  deviceKind: "vulkan",
                  arch: "parakeet",
                  variant: "test",
                  supportsStreaming: true,
                  supportsVocabulary: true,
                },
              });
              return;
            }
            if (msg.type === spinOnType) {
              // Advance monotonic clock past deadline BEFORE Node timers phase runs, then deliver ok:true reply.
              spinMs(35);
            }
            if (msg.type === "run_offline") {
              fakeChild.emit("message", { id: msg.id, ok: true, result: { text: "late-offline", words: [], durationMs: 35 } });
            } else if (msg.type === "stream_begin" || msg.type === "stream_reset") {
              fakeChild.emit("message", { id: msg.id, ok: true, result: {} });
            } else if (msg.type === "stream_feed") {
              fakeChild.emit("message", {
                id: msg.id,
                ok: true,
                result: { text: { full: "hi", committed: "hi", tentative: "" }, revision: 1, resultChanged: true },
              });
            } else if (msg.type === "stream_finalize") {
              fakeChild.emit("message", { id: msg.id, ok: true, result: { text: "late-final" } });
            } else if (msg.type === "dispose") {
              fakeChild.emit("message", { id: msg.id, ok: true, result: {} });
              fakeChild.connected = false;
              fakeChild.emit("exit", 0, null);
            }
          });
        };
        return fakeChild;
      },
    }
  );

  await engine.init();
  try {
    const genBefore = engine.workerGen;

    // 1. run_offline reply arrives after callDeadlineAt before callTimer fires -> MUST reject as EngineTimeoutError!
    spinOnType = "run_offline";
    await assert.rejects(
      () => engine.runOffline(new Float32Array(1600)),
      (err) => {
        assert.ok(err instanceof EngineTimeoutError, `expected EngineTimeoutError, got ${err}`);
        assert.equal(err.code, "inference_timeout");
        return true;
      }
    );
    assert.equal(engine.healthy, true, "replied worker must stay alive");
    assert.equal(engine.workerGen, genBefore);

    // 2. stream_finalize reply arrives after _finalizeDeadlineAt before _finalizeTimer fires -> MUST emit finalize_timeout!
    engine.config.inferenceCallTimeoutMs = 5000;
    spinOnType = "stream_finalize";
    const uttEvents = [];
    const uttDone = new Promise((resolve) => {
      const utt = engine.createUtterance(defaultParams({ final_mode: "stream" }), {
        onPartial: () => {
          utt.end();
        },
        onFinal: (ev) => {
          uttEvents.push({ kind: "final", ev });
          resolve();
        },
        onError: (code) => {
          uttEvents.push({ kind: "error", code });
          resolve();
        },
      });
      utt.pushSamples(new Float32Array(640));
    });
    await uttDone;
    assert.deepEqual(uttEvents, [{ kind: "error", code: "finalize_timeout" }]);
    assert.equal(engine.healthy, true, "healthy worker that already replied must not be killed by cleanup()");
    await sleep(10);
    assert.equal(engine.workerGen, genBefore);
    assert.equal(engine.busy, false);

    // 3. Expired queue waiter is rejected inside _dispatchNextWaiter BEFORE its timer fires; next waiter wins lease.
    spinOnType = null;
    const holder = engine.acquireLease();
    assert.equal(holder.queued, false);
    const expiredWaiter = engine.acquireLease({ queueWaitTimeoutMs: 25 });
    const freshWaiter = engine.acquireLease({ queueWaitTimeoutMs: 5000 });
    assert.equal(expiredWaiter.queued, true);
    assert.equal(freshWaiter.queued, true);

    // Spin synchronously past expiredWaiter's 25ms deadline, then releaseLease in the same tick before timers run.
    spinMs(35);
    engine.releaseLease();

    await assert.rejects(
      () => expiredWaiter.promise,
      (err) => {
        assert.ok(err instanceof EngineTimeoutError);
        assert.equal(err.code, "queue_timeout");
        return true;
      }
    );
    const grantedGen = await freshWaiter.promise;
    assert.equal(grantedGen, genBefore);
    engine.releaseLease();
    assert.equal(engine.busy, false);
    assert.equal(engine.queueDepth, 0);
  } finally {
    await engine.dispose();
  }
});
