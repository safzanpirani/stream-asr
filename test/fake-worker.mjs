// Configurable fake inference worker for deterministic unit/integration tests.
// Behavior is controlled via FAKE_WORKER_MODE env var or vocabulary directives.
let feedCount = 0;
let activeStream = false;
let streamText = "";
let activeAbort = null;
let brokenSession = false;
let inFlight = null;

const mode = process.env.FAKE_WORKER_MODE || "normal";
const initDelayMs = Number.parseInt(process.env.FAKE_INIT_DELAY_MS || "0", 10);
const feedDelayMs = Number.parseInt(process.env.FAKE_FEED_DELAY_MS || "0", 10);
const finalizeDelayMs = Number.parseInt(process.env.FAKE_FINALIZE_DELAY_MS || "0", 10);
const offlineDelayMs = Number.parseInt(process.env.FAKE_OFFLINE_DELAY_MS || "0", 10);

function send(msg) {
  if (typeof process.send === "function" && process.connected) {
    process.send(msg);
  }
}

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(Object.assign(new Error("aborted"), { aborted: true, code: "aborted" }));
      return;
    }
    const t = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(t);
      reject(Object.assign(new Error("aborted"), { aborted: true, code: "aborted" }));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

process.on("message", async (msg) => {
  if (!msg || typeof msg !== "object") return;
  if (msg.type === "abort") {
    if (activeAbort && (msg.targetId === undefined || activeAbort.id === msg.targetId)) {
      activeAbort.controller.abort();
    }
    return;
  }

  const { id, type } = msg;
  if (inFlight !== null) {
    send({
      id,
      ok: false,
      error: {
        message: `overlapping command '${type}' while '${inFlight.type}' is in flight`,
        code: "worker_busy",
        aborted: false,
        fatal: false,
      },
    });
    return;
  }

  inFlight = { id, type };
  try {
    if (type === "init") {
      if (initDelayMs > 0) {
        await sleep(initDelayMs);
      }
      if (mode === "init_fail") {
        throw new Error("simulated init failure");
      }
      send({
        id,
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

    if (brokenSession) {
      send({
        id,
        ok: false,
        error: { message: "session broken", code: "engine_unhealthy", fatal: true },
      });
      return;
    }

    if (type === "run_offline") {
      const controller = new AbortController();
      activeAbort = { id, controller };
      try {
        const vocab = msg.opts?.vocabulary || [];
        if (vocab.includes("__ASSERT_NO_LEAKED_STREAM__") && activeStream) {
          send({
            id,
            ok: false,
            error: {
              message: "leaked activeStream from previous utterance",
              code: "leaked_stream",
              fatal: false,
            },
          });
          return;
        }
        if (vocab.includes("__FAIL_RECREATE__") || mode === "fail_recreate") {
          brokenSession = true;
          send({
            id,
            ok: false,
            error: { message: "session recreation failed", code: "session_recreation_failed", fatal: true },
          });
          return;
        }
        if (vocab.includes("__HANG_OFFLINE__")) {
          // Ignores abort completely to test hard deadline escalation
          await new Promise(() => {});
        }
        if (vocab.includes("__LATE_SUCCESS_OFFLINE__")) {
          // Ignores abort and returns ok:true after 160ms (after watchdog fires, inside abortGraceMs)
          await sleep(160);
          send({
            id,
            ok: true,
            result: {
              text: "late-success-should-not-win",
              words: [],
              durationMs: 160,
            },
          });
          return;
        }
        const delay = vocab.includes("__SLOW_OFFLINE__") ? 2000 : offlineDelayMs;
        if (delay > 0) {
          await sleep(delay, controller.signal);
        }
        const sec = (msg.samples?.length || 0) / 16000;
        send({
          id,
          ok: true,
          result: {
            text: `offline:${msg.samples?.length || 0}`,
            words: [{ text: "offline", t0Ms: 0, t1Ms: Math.round(sec * 1000) }],
            durationMs: 1,
          },
        });
      } catch (err) {
        send({
          id,
          ok: false,
          error: {
            message: err.message,
            code: err.code || "inference_error",
            aborted: Boolean(err.aborted),
            fatal: false,
          },
        });
      } finally {
        if (activeAbort?.id === id) activeAbort = null;
      }
      return;
    }

    if (type === "stream_begin") {
      const vocab = msg.opts?.vocabulary || [];
      if (vocab.includes("__ASSERT_NO_LEAKED_STREAM__") && activeStream) {
        send({
          id,
          ok: false,
          error: {
            message: "leaked activeStream from previous utterance",
            code: "leaked_stream",
            fatal: false,
          },
        });
        return;
      }
      if (vocab.includes("__SLOW_BEGIN__")) {
        await sleep(120);
      }
      activeStream = true;
      feedCount = 0;
      streamText = "";
      process._testVocab = vocab;
      send({ id, ok: true, result: {} });
      return;
    }

    if (type === "stream_feed") {
      feedCount++;
      const vocab = process._testVocab || [];
      if (vocab.includes("__HANG_FEED__") || mode === "hang_feed") {
        // Never replies -> tests supervisor hard deadline / cancel grace & worker kill
        await new Promise(() => {});
      }
      if (vocab.includes("__FAIL_RECREATE_FEED__")) {
        brokenSession = true;
        send({
          id,
          ok: false,
          error: { message: "session recreation failed", code: "session_recreation_failed", fatal: true },
        });
        return;
      }
      const delay = vocab.includes("__PROPORTIONAL_FEED__")
        ? Math.max(10, Math.round(((msg.samples?.length || 0) / 2560) * 40))
        : vocab.includes("__SLOW_FEED__")
          ? 200
          : feedDelayMs;
      if (delay > 0) await sleep(delay);

      if (vocab.includes("__PARTIAL_SCENARIO__")) {
        let st;
        if (feedCount === 1) {
          st = { full: " Hello world ", committed: " Hello", tentative: " world " };
        } else if (feedCount === 2) {
          st = { full: "Hello world", committed: "Hello world", tentative: "" };
        } else {
          st = { full: "", committed: "", tentative: "" };
        }
        streamText = st.full.trim();
        send({
          id,
          ok: true,
          result: { text: st, revision: feedCount * 2, resultChanged: true },
        });
        return;
      }

      streamText = `chunk-${feedCount}`;
      send({
        id,
        ok: true,
        result: {
          text: { full: streamText, committed: streamText, tentative: "" },
          revision: feedCount,
          resultChanged: true,
        },
      });
      if (vocab.includes("__CRASH_AFTER_FEED__") && feedCount === 1) {
        setTimeout(() => process.exit(1), 30);
      }
      return;
    }

    if (type === "stream_finalize") {
      const vocab = process._testVocab || [];
      if (vocab.includes("__HANG_FINALIZE__")) {
        // Never replies
        await new Promise(() => {});
      }
      const delay = vocab.includes("__SLOW_FINALIZE__") ? 400 : finalizeDelayMs;
      if (delay > 0) await sleep(delay);
      activeStream = false;
      send({ id, ok: true, result: { text: streamText || "final-ok" } });
      return;
    }

    if (type === "stream_reset") {
      const vocab = process._testVocab || [];
      if (vocab.includes("__SLOW_RESET__")) {
        await sleep(2000);
      }
      activeStream = false;
      send({ id, ok: true, result: {} });
      return;
    }

    if (type === "dispose") {
      send({ id, ok: true, result: {} });
      process.exit(0);
    }
  } catch (err) {
    send({
      id,
      ok: false,
      error: { message: err?.message || String(err), code: "inference_error", fatal: false },
    });
  } finally {
    inFlight = null;
  }
});
