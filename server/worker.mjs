import { pathToFileURL } from "node:url";
import { TranscribeModel } from "transcribe-cpp";
import { TARGET_SAMPLE_RATE } from "./audio.mjs";

function isAbortError(err, controller) {
  if (controller?.signal?.aborted) return true;
  if (!err) return false;
  if (err.name === "AbortError") return true;
  if (typeof err.code === "string" && err.code.toUpperCase().includes("ABORT")) return true;
  if (typeof err.message === "string" && /abort/i.test(err.message)) return true;
  return false;
}

/**
 * Creates the single-in-flight worker command handler.
 * Exported so unit tests can exercise worker concurrency/dispose invariants directly.
 */
export function createWorkerRuntime({
  loadModel = (modelPath, opts) => TranscribeModel.load(modelPath, opts),
  send = (msg) => {
    if (typeof process.send === "function" && process.connected) {
      process.send(msg);
    }
  },
  exit = (code) => process.exit(code),
} = {}) {
  let model = null;
  let session = null;
  let activeStream = null;
  let config = null;
  let fatalError = null;
  let activeAbort = null;
  let inFlight = null; // { id, type } — enforces strictly one command in flight at a time

  function recreateSession() {
    if (!model) {
      fatalError = "model is not loaded";
      return false;
    }
    try {
      activeStream?.reset();
    } catch {
      // ignore
    }
    activeStream = null;

    try {
      session?.dispose();
    } catch {
      // ignore
    }
    session = null;

    try {
      const next = model.createSession({ nThreads: config.nThreads });
      if (!next) {
        throw new Error("createSession returned null");
      }
      session = next;
      return true;
    } catch (err) {
      fatalError = `session recreation failed: ${err?.message || String(err)}`;
      session = null;
      return false;
    }
  }

  async function handleInit(cfg) {
    config = cfg;
    fatalError = null;
    const t0 = performance.now();
    model = await loadModel(config.modelPath, {
      backend: config.backend,
    });
    const deviceInfo = model.device;
    const capabilities = model.capabilities;
    const supportsVocabulary = model.supports("vocabulary");

    if (config.backend === "vulkan" && deviceInfo.kind !== "vulkan") {
      throw new Error(`Requested vulkan backend, but model loaded on ${deviceInfo.kind} (${deviceInfo.name})`);
    }

    session = model.createSession({ nThreads: config.nThreads });
    const loadMs = performance.now() - t0;

    // Prewarm short + long offline graphs and default streaming graph so the first dictation or batch request has zero shader-compile stall.
    const pw0 = performance.now();
    await session.run(new Float32Array(TARGET_SAMPLE_RATE * 3));
    await session.run(new Float32Array(TARGET_SAMPLE_RATE * 8));
    const pwStream = await session.stream({
      commitPolicy: "stable_prefix",
      family: {
        kind: "parakeet_buffered",
        leftMs: config.defaults.leftMs,
        chunkMs: config.defaults.chunkMs,
        rightMs: config.defaults.rightMs,
      },
    });
    await pwStream.feed(new Float32Array(Math.round(TARGET_SAMPLE_RATE * 4.5)));
    await pwStream.finalize();
    pwStream.reset();
    const prewarmMs = performance.now() - pw0;

    return {
      loadMs: Math.round(loadMs),
      prewarmMs: Math.round(prewarmMs),
      backend: model.backend,
      device: deviceInfo.description,
      deviceKind: deviceInfo.kind,
      arch: model.arch,
      variant: model.variant,
      supportsStreaming: Boolean(capabilities.supportsStreaming),
      supportsVocabulary: Boolean(supportsVocabulary),
    };
  }

  function ensureSession() {
    if (fatalError || !session) {
      const err = new Error(fatalError || "worker session unavailable");
      err.fatal = true;
      err.code = "engine_unhealthy";
      throw err;
    }
  }

  async function handleRunOffline(id, samples, opts = {}) {
    ensureSession();
    if (!samples || samples.length === 0) {
      return { text: "", words: [], durationMs: 0 };
    }
    const pcm = samples instanceof Float32Array ? samples : new Float32Array(samples);
    const controller = new AbortController();
    activeAbort = { id, controller };
    const t0 = performance.now();
    try {
      const runOpts = {
        timestamps: opts.timestamps || "none",
        signal: controller.signal,
      };
      if (opts.vocabulary && opts.vocabulary.length > 0) {
        runOpts.vocabulary = opts.vocabulary;
      }
      const result = await session.run(pcm, runOpts);
      if (controller.signal.aborted || result.aborted) {
        const err = new Error("offline transcription aborted");
        err.aborted = true;
        err.code = "aborted";
        throw err;
      }
      return {
        text: (result.text || "").trim(),
        words: result.words || [],
        durationMs: performance.now() - t0,
      };
    } catch (err) {
      if (isAbortError(err, controller)) {
        const abortErr = new Error("offline transcription aborted");
        abortErr.aborted = true;
        abortErr.code = "aborted";
        throw abortErr;
      }
      const ok = recreateSession();
      if (!ok) {
        err.fatal = true;
        err.code = "session_recreation_failed";
      }
      throw err;
    } finally {
      if (activeAbort && activeAbort.id === id) {
        activeAbort = null;
      }
    }
  }

  async function handleStreamBegin(streamOpts) {
    ensureSession();
    if (activeStream) {
      try {
        activeStream.reset();
      } catch {
        // ignore
      }
      activeStream = null;
    }
    try {
      activeStream = await session.stream(streamOpts);
      return {};
    } catch (err) {
      activeStream = null;
      const ok = recreateSession();
      if (!ok) {
        err.fatal = true;
        err.code = "session_recreation_failed";
      }
      throw err;
    }
  }

  async function handleStreamFeed(samples) {
    ensureSession();
    if (!activeStream) {
      throw new Error("no active stream");
    }
    const pcm = samples instanceof Float32Array ? samples : new Float32Array(samples);
    try {
      const update = await activeStream.feed(pcm);
      const st = activeStream.text;
      return {
        text: {
          full: st.full ?? "",
          committed: st.committed ?? "",
          tentative: st.tentative ?? "",
        },
        revision: activeStream.revision,
        resultChanged: Boolean(update?.resultChanged),
      };
    } catch (err) {
      try {
        activeStream?.reset();
      } catch {
        // ignore
      }
      activeStream = null;
      const ok = recreateSession();
      if (!ok) {
        err.fatal = true;
        err.code = "session_recreation_failed";
      }
      throw err;
    }
  }

  async function handleStreamFinalize() {
    ensureSession();
    if (!activeStream) {
      throw new Error("no active stream");
    }
    try {
      await activeStream.finalize();
      const full = (activeStream.text.full ?? "").trim();
      activeStream.reset();
      activeStream = null;
      return { text: full };
    } catch (err) {
      try {
        activeStream?.reset();
      } catch {
        // ignore
      }
      activeStream = null;
      const ok = recreateSession();
      if (!ok) {
        err.fatal = true;
        err.code = "session_recreation_failed";
      }
      throw err;
    }
  }

  async function handleStreamReset() {
    if (activeStream) {
      try {
        activeStream.reset();
      } catch {
        const ok = recreateSession();
        if (!ok) {
          const err = new Error(fatalError || "session recreation failed");
          err.fatal = true;
          err.code = "session_recreation_failed";
          throw err;
        }
      } finally {
        activeStream = null;
      }
    }
    return {};
  }

  function handleDispose() {
    try {
      activeAbort?.controller.abort();
    } catch {
      // ignore
    }
    try {
      activeStream?.reset();
    } catch {
      // ignore
    }
    try {
      session?.dispose();
    } catch {
      // ignore
    }
    try {
      model?.dispose();
    } catch {
      // ignore
    }
    activeStream = null;
    session = null;
    model = null;
    return {};
  }

  async function onMessage(msg) {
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
          message: `worker already executing '${inFlight.type}' (id=${inFlight.id}); overlapping command '${type}' rejected`,
          code: "worker_busy",
          aborted: false,
          fatal: false,
        },
      });
      return;
    }

    inFlight = { id, type };
    try {
      let result;
      switch (type) {
        case "init":
          result = await handleInit(msg.config);
          break;
        case "run_offline":
          result = await handleRunOffline(id, msg.samples, msg.opts);
          break;
        case "stream_begin":
          result = await handleStreamBegin(msg.opts);
          break;
        case "stream_feed":
          result = await handleStreamFeed(msg.samples);
          break;
        case "stream_finalize":
          result = await handleStreamFinalize();
          break;
        case "stream_reset":
          result = await handleStreamReset();
          break;
        case "dispose":
          result = handleDispose();
          send({ id, ok: true, result });
          exit(0);
          return;
        default:
          throw new Error(`Unknown worker command: ${type}`);
      }
      send({ id, ok: true, result });
    } catch (err) {
      send({
        id,
        ok: false,
        error: {
          message: err?.message || String(err),
          code: err?.code || "inference_error",
          aborted: Boolean(err?.aborted),
          fatal: Boolean(err?.fatal || fatalError),
        },
      });
    } finally {
      inFlight = null;
    }
  }

  function onDisconnect() {
    if (inFlight !== null) {
      // Do not race native execution with dispose(); exit immediately so the OS reclaims GPU VRAM.
      exit(1);
      return;
    }
    handleDispose();
    exit(0);
  }

  return { onMessage, onDisconnect };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const runtime = createWorkerRuntime();
  process.on("message", (msg) => {
    runtime.onMessage(msg);
  });
  process.on("disconnect", () => {
    runtime.onDisconnect();
  });
}
