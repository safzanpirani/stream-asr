import { fork } from "node:child_process";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { TARGET_SAMPLE_RATE } from "./audio.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_WORKER_PATH = path.join(__dirname, "worker.mjs");

export const ALLOWED_CHUNK_MS = new Set([80, 160, 560, 1040]);
export const ALLOWED_RIGHT_MS = new Set([0, 80, 160, 240, 320, 560, 1040]);
export const ALLOWED_FINAL_MODES = new Set(["hybrid", "stream", "offline"]);
export const MAX_VOCABULARY_ITEMS = 512;
export const MAX_VOCABULARY_BYTES = 16 * 1024;
export const DEFAULT_BLOCK_SAMPLES = 2560; // 160 ms at 16 kHz (10,240 bytes Float32)

export class ValidationError extends Error {
  constructor(code, message) {
    super(message);
    this.name = "ValidationError";
    this.code = code;
    this.status = 400;
  }
}

export class EngineBusyError extends Error {
  constructor(message = "Server queue is full", code = "server_busy") {
    super(message);
    this.name = "EngineBusyError";
    this.code = code;
    this.status = 503;
  }
}

export class EngineUnhealthyError extends Error {
  constructor(message = "Inference engine is unavailable", code = "engine_unhealthy") {
    super(message);
    this.name = "EngineUnhealthyError";
    this.code = code;
    this.status = 503;
  }
}

export class EngineTimeoutError extends Error {
  constructor(message = "Inference timed out", code = "inference_timeout") {
    super(message);
    this.name = "EngineTimeoutError";
    this.code = code;
    this.status = 504;
  }
}

export class EngineAbortedError extends Error {
  constructor(message = "Request aborted", code = "aborted") {
    super(message);
    this.name = "EngineAbortedError";
    this.code = code;
    this.status = 499;
    this.aborted = true;
  }
}

/**
 * Global byte budget across active uploads, decoded audio, and queued/in-flight PCM chunks.
 */
export class ByteBudget {
  constructor(maxBytes) {
    this.maxBytes = Math.max(1, maxBytes);
    this.used = 0;
  }

  tryReserve(bytes) {
    if (bytes <= 0) return true;
    if (this.used + bytes > this.maxBytes) return false;
    this.used += bytes;
    return true;
  }

  release(bytes) {
    if (bytes <= 0) return;
    this.used = Math.max(0, this.used - bytes);
  }
}

/**
 * Normalize a transcribe.cpp StreamText snapshot while preserving the joining whitespace
 * separator between `committed` and `tentative` (trimming outer whitespace only).
 */
export function normalizeStreamText(st) {
  let committed = typeof st?.committed === "string" ? st.committed : "";
  let tentative = typeof st?.tentative === "string" ? st.tentative : "";
  const fullRaw = typeof st?.full === "string" ? st.full : committed + tentative;

  committed = committed.replace(/^\s+/, "");
  if (committed.length === 0) {
    tentative = tentative.replace(/^\s+/, "");
  }

  tentative = tentative.replace(/\s+$/, "");
  if (tentative.length === 0) {
    committed = committed.replace(/\s+$/, "");
  }

  const joined = committed + tentative;
  const fullTrimmed = fullRaw.trim();
  const text = fullTrimmed === joined ? joined : fullTrimmed;
  return { text, committed, tentative };
}

export function loadConfigFromEnv() {
  const modelPath =
    process.env.STREAM_ASR_MODEL ||
    path.join(os.homedir(), "models", "parakeet-unified-en-0.6b", "parakeet-unified-en-0.6b-Q8_0.gguf");
  const backend = process.env.STREAM_ASR_BACKEND || "vulkan";
  const nThreads = Number.parseInt(process.env.STREAM_ASR_THREADS || "4", 10);
  const leftMs = Number.parseInt(process.env.STREAM_ASR_LEFT_MS || "4000", 10);
  const chunkMs = Number.parseInt(process.env.STREAM_ASR_CHUNK_MS || "160", 10);
  const rightMs = Number.parseInt(process.env.STREAM_ASR_RIGHT_MS || "80", 10);
  const finalMode = process.env.STREAM_ASR_FINAL_MODE || "hybrid";
  const hybridMaxMs = Number.parseInt(process.env.STREAM_ASR_HYBRID_MAX_MS || "5000", 10);
  const maxSessionSeconds = Number.parseInt(process.env.STREAM_ASR_MAX_SESSION_SECONDS || "300", 10);

  const idleTimeoutMs = Number.parseInt(process.env.STREAM_ASR_IDLE_TIMEOUT_MS || "60000", 10);
  const queueWaitTimeoutMs = Number.parseInt(process.env.STREAM_ASR_QUEUE_WAIT_TIMEOUT_MS || "60000", 10);
  const maxLeaseMs = Number.parseInt(process.env.STREAM_ASR_MAX_LEASE_MS || "360000", 10);
  const finalizeTimeoutMs = Number.parseInt(process.env.STREAM_ASR_FINALIZE_TIMEOUT_MS || "30000", 10);
  const inferenceCallTimeoutMs = Number.parseInt(process.env.STREAM_ASR_INFERENCE_CALL_TIMEOUT_MS || "25000", 10);
  const abortGraceMs = Number.parseInt(process.env.STREAM_ASR_ABORT_GRACE_MS || "3000", 10);
  const cancelGraceMs = Number.parseInt(process.env.STREAM_ASR_CANCEL_GRACE_MS || "500", 10);
  const deathWaitTimeoutMs = Number.parseInt(process.env.STREAM_ASR_DEATH_WAIT_TIMEOUT_MS || "10000", 10);
  const initTimeoutMs = Number.parseInt(process.env.STREAM_ASR_INIT_TIMEOUT_MS || "120000", 10);

  const maxQueueDepth = Number.parseInt(process.env.STREAM_ASR_MAX_QUEUE_DEPTH || "8", 10);
  const maxAggregateBufferedBytes =
    Number.parseInt(process.env.STREAM_ASR_MAX_BUFFERED_MB || "128", 10) * 1024 * 1024;
  const blockSamples = Number.parseInt(process.env.STREAM_ASR_BLOCK_SAMPLES || String(DEFAULT_BLOCK_SAMPLES), 10);
  const maxRestarts = Number.parseInt(process.env.STREAM_ASR_MAX_WORKER_RESTARTS || "3", 10);
  const restartWindowMs = Number.parseInt(process.env.STREAM_ASR_RESTART_WINDOW_MS || "120000", 10);

  return {
    modelPath,
    modelId: "parakeet-unified-en-0.6b",
    backend,
    nThreads,
    defaults: {
      leftMs,
      chunkMs,
      rightMs,
      finalMode,
      hybridMaxMs,
    },
    maxSessionSeconds,
    idleTimeoutMs,
    queueWaitTimeoutMs,
    maxLeaseMs,
    finalizeTimeoutMs,
    inferenceCallTimeoutMs,
    abortGraceMs,
    cancelGraceMs,
    deathWaitTimeoutMs,
    initTimeoutMs,
    maxQueueDepth,
    maxAggregateBufferedBytes,
    blockSamples,
    maxRestarts,
    restartWindowMs,
  };
}

export function normalizeVocabulary(
  rawVocabulary,
  rawHotwords,
  { maxItems = MAX_VOCABULARY_ITEMS, maxBytes = MAX_VOCABULARY_BYTES } = {}
) {
  const out = [];
  const seen = new Set();
  let totalBytes = 0;
  let inspected = 0;
  const maxRawEntries = maxItems * 4;
  for (const list of [rawVocabulary, rawHotwords]) {
    if (!list) continue;
    if (!Array.isArray(list)) {
      throw new ValidationError("invalid_vocabulary", "vocabulary/hotwords must be an array of strings");
    }
    if (list.length > maxRawEntries) {
      throw new ValidationError("invalid_vocabulary", `vocabulary/hotwords exceeds maximum of ${maxItems} items`);
    }
    for (const item of list) {
      inspected++;
      if (inspected > maxRawEntries) {
        throw new ValidationError("invalid_vocabulary", `vocabulary/hotwords exceeds maximum of ${maxItems} items`);
      }
      if (typeof item !== "string") {
        throw new ValidationError("invalid_vocabulary", "vocabulary/hotwords entries must be strings");
      }
      const trimmed = item.trim();
      if (trimmed && !seen.has(trimmed)) {
        if (out.length >= maxItems) {
          throw new ValidationError("invalid_vocabulary", `vocabulary/hotwords exceeds maximum of ${maxItems} items`);
        }
        const termBytes = Buffer.byteLength(trimmed, "utf8");
        if (totalBytes + termBytes > maxBytes) {
          throw new ValidationError("invalid_vocabulary", `vocabulary/hotwords exceeds maximum of ${maxBytes} bytes`);
        }
        totalBytes += termBytes;
        seen.add(trimmed);
        out.push(trimmed);
      }
    }
  }
  return out.length > 0 ? out : undefined;
}

export function validateStreamParams(raw, defaults) {
  const leftMs = raw.left_ms ?? defaults.leftMs;
  const chunkMs = raw.chunk_ms ?? defaults.chunkMs;
  const rightMs = raw.right_ms ?? defaults.rightMs;
  const finalMode = raw.final_mode ?? defaults.finalMode;
  const sampleRate = raw.sample_rate ?? TARGET_SAMPLE_RATE;
  const channels = raw.channels ?? 1;
  const encoding = raw.encoding ?? "pcm_s16le";

  if (!Number.isInteger(leftMs) || leftMs < 800 || leftMs > 5600 || leftMs % 80 !== 0) {
    throw new ValidationError("invalid_geometry", "left_ms must be a multiple of 80 between 800 and 5600");
  }
  if (!ALLOWED_CHUNK_MS.has(chunkMs)) {
    throw new ValidationError("invalid_geometry", `chunk_ms must be one of ${[...ALLOWED_CHUNK_MS].join(", ")}`);
  }
  if (!ALLOWED_RIGHT_MS.has(rightMs)) {
    throw new ValidationError("invalid_geometry", `right_ms must be one of ${[...ALLOWED_RIGHT_MS].join(", ")}`);
  }
  if (!ALLOWED_FINAL_MODES.has(finalMode)) {
    throw new ValidationError("invalid_final_mode", `final_mode must be one of ${[...ALLOWED_FINAL_MODES].join(", ")}`);
  }
  if (!Number.isInteger(sampleRate) || sampleRate < 8000 || sampleRate > 96000) {
    throw new ValidationError("invalid_audio_format", "sample_rate must be an integer between 8000 and 96000");
  }
  if (!Number.isInteger(channels) || channels < 1 || channels > 2) {
    throw new ValidationError("invalid_audio_format", "channels must be 1 or 2");
  }
  if (encoding !== "pcm_s16le") {
    throw new ValidationError("invalid_audio_format", "encoding must be 'pcm_s16le'");
  }

  const vocabulary = normalizeVocabulary(raw.vocabulary, raw.hotwords);
  return { leftMs, chunkMs, rightMs, finalMode, sampleRate, channels, encoding, vocabulary };
}

/**
 * Supervises one isolated inference child process owning the resident Parakeet model + Session,
 * with a strict bounded FIFO lease queue, worker generation binding, hard call deadlines,
 * latched abort/timeout reasons, single-in-flight command serialization, fail-closed death-wait,
 * and automatic recovery on wedged native calls.
 */
export class AsrEngine {
  constructor(
    config,
    { workerPath = DEFAULT_WORKER_PATH, workerEnv = null, onWedged = null, log = null, forkFn = fork } = {}
  ) {
    this.config = {
      idleTimeoutMs: 60000,
      queueWaitTimeoutMs: 60000,
      maxLeaseMs: 360000,
      finalizeTimeoutMs: 30000,
      inferenceCallTimeoutMs: 25000,
      abortGraceMs: 3000,
      cancelGraceMs: 500,
      deathWaitTimeoutMs: 10000,
      initTimeoutMs: 120000,
      maxQueueDepth: 8,
      maxAggregateBufferedBytes: 128 * 1024 * 1024,
      blockSamples: DEFAULT_BLOCK_SAMPLES,
      maxRestarts: 3,
      restartWindowMs: 120000,
      ...config,
    };
    this._workerPath = workerPath;
    this._workerEnv = workerEnv;
    this._onWedged = onWedged;
    this._log = log;
    this._forkFn = forkFn;

    this.state = "idle"; // idle | starting | ready | recovering | wedged | disposed
    this.lastError = null;

    this.model = null;
    this.deviceInfo = null;
    this.capabilities = null;
    this.supportsVocabulary = false;

    this.byteBudget = new ByteBudget(this.config.maxAggregateBufferedBytes);

    this._nextWorkerGen = 1;
    this._workerEntry = null;
    this._lastWorkerEntry = null;
    this._lastWorkerExitPromise = Promise.resolve();
    this._lastWorkerExited = true;
    this._generationDeathListeners = new Map(); // gen -> Set<fn(reason)>

    this._nextReqId = 1;
    this._pendingCall = null;
    this._recoveryPromise = null;
    this._restartTimestamps = [];

    this._leaseHeld = false;
    this._waiters = [];
    this._disposed = false;
  }

  get _worker() {
    return this._workerEntry?.child ?? null;
  }

  get workerGen() {
    return this._workerEntry?.gen ?? 0;
  }

  get healthy() {
    return (
      this.state === "ready" &&
      !this._disposed &&
      this._workerEntry !== null &&
      !this._workerEntry.failed
    );
  }

  get busy() {
    return this._leaseHeld;
  }

  get queueDepth() {
    return this._waiters.length;
  }

  get bufferedBytes() {
    return this.byteBudget.used;
  }

  _canGrantLease() {
    return this.healthy && !this._leaseHeld;
  }

  canAcceptWork({ freeingQueuedSlot = false } = {}) {
    if (this._disposed) return false;
    if (this.state === "wedged" || this.state === "idle") return false;
    if (this._canGrantLease()) return true;
    const effectiveQueue = Math.max(0, this._waiters.length - (freeingQueuedSlot ? 1 : 0));
    return effectiveQueue < this.config.maxQueueDepth;
  }

  _onGenerationDeath(gen, fn) {
    if (!this._workerEntry || this._workerEntry.gen !== gen || this._workerEntry.failed) {
      queueMicrotask(() => {
        try {
          fn(this.lastError || "inference worker generation is no longer active");
        } catch {
          // ignore
        }
      });
      return () => {};
    }
    let set = this._generationDeathListeners.get(gen);
    if (!set) {
      set = new Set();
      this._generationDeathListeners.set(gen, set);
    }
    set.add(fn);
    return () => {
      const current = this._generationDeathListeners.get(gen);
      if (!current) return;
      current.delete(fn);
      if (current.size === 0) {
        this._generationDeathListeners.delete(gen);
      }
    };
  }

  async init() {
    this.state = "starting";
    this.lastError = null;
    try {
      const info = await this._spawnAndInitWorker();
      if (this._disposed) {
        throw new EngineUnhealthyError("engine is shutting down");
      }
      this.state = "ready";
      this._dispatchNextWaiter();
      return info;
    } catch (err) {
      if (!this._disposed) {
        this.state = "wedged";
        this.lastError = err?.message || String(err);
      }
      throw err;
    }
  }

  async _waitForPreviousWorkerExit() {
    if (this._lastWorkerExited) return;
    const timeoutMs = this.config.deathWaitTimeoutMs;
    const exited = await new Promise((resolve) => {
      let done = false;
      const finish = (val) => {
        if (done) return;
        done = true;
        if (timer) clearTimeout(timer);
        resolve(val);
      };
      const timer = timeoutMs > 0 ? setTimeout(() => finish(false), timeoutMs) : null;
      this._lastWorkerExitPromise.then(() => finish(true));
    });
    if (!exited && !this._lastWorkerExited) {
      throw new EngineUnhealthyError(
        `Previous inference worker did not exit within ${timeoutMs}ms; refusing to start a second GPU worker`
      );
    }
  }

  /**
   * Single unified failure path per worker generation. Handles exit, error, disconnect,
   * IPC send failure, fatal worker errors, and deadline kills idempotently.
   */
  _handleWorkerFailure(entry, reason, { exited = false, countTowardBreaker = true } = {}) {
    if (!entry) return;
    if (exited && !entry.exited) {
      entry.exited = true;
      if (this._lastWorkerEntry === entry) {
        this._lastWorkerExited = true;
      }
      entry.resolveExit();
    }

    if (entry.failed) return;
    entry.failed = true;

    const isCurrent = this._workerEntry === entry;
    if (isCurrent) {
      this._workerEntry = null;
    }

    if (this._pendingCall && this._pendingCall.gen === entry.gen) {
      const pending = this._pendingCall;
      this._pendingCall = null;
      pending.rejectInternal(new EngineUnhealthyError(reason));
    }

    const listeners = this._generationDeathListeners.get(entry.gen);
    if (listeners) {
      this._generationDeathListeners.delete(entry.gen);
      // Defer by one microtask so any rejected in-flight call error (e.g. inference_timeout)
      // settles the utterance with its exact error code before the generic death fallback runs.
      const snapshot = [...listeners];
      queueMicrotask(() => {
        for (const fn of snapshot) {
          try {
            fn(reason);
          } catch {
            // ignore
          }
        }
      });
    }

    if (!entry.exited && entry.child.pid !== undefined) {
      try {
        entry.child.kill("SIGKILL");
      } catch {
        // ignore
      }
    }

    if (isCurrent && !this._disposed && this.state === "ready") {
      this._startRecovery(reason, { countTowardBreaker });
    }
  }

  async _spawnAndInitWorker() {
    await this._waitForPreviousWorkerExit();
    if (this._disposed) {
      throw new EngineUnhealthyError("engine is shutting down");
    }

    let child;
    try {
      child = this._forkFn(this._workerPath, [], {
        serialization: "advanced",
        stdio: ["ignore", "inherit", "inherit", "ipc"],
        env: this._workerEnv ? { ...process.env, ...this._workerEnv } : process.env,
      });
    } catch (err) {
      throw new EngineUnhealthyError(`Failed to spawn inference worker: ${err?.message || String(err)}`);
    }

    let resolveExit;
    const exitPromise = new Promise((resolve) => {
      resolveExit = resolve;
    });

    const entry = {
      gen: this._nextWorkerGen++,
      child,
      exited: false,
      failed: false,
      exitPromise,
      resolveExit,
    };

    this._workerEntry = entry;
    this._lastWorkerEntry = entry;
    this._lastWorkerExitPromise = exitPromise;
    this._lastWorkerExited = false;

    child.on("message", (msg) => {
      if (this._workerEntry !== entry || entry.failed) return;
      const pending = this._pendingCall;
      if (!pending || pending.gen !== entry.gen || msg?.id !== pending.id) return;
      this._pendingCall = null;
      pending.resolveMessage(msg);
    });

    child.once("exit", (code, signal) => {
      this._handleWorkerFailure(
        entry,
        `inference worker exited unexpectedly (code=${code}, signal=${signal})`,
        { exited: true }
      );
    });

    child.once("error", (err) => {
      // If spawn itself failed (pid === undefined), Node never emits 'exit'; settle exitPromise now.
      const spawnFailed = child.pid === undefined;
      this._handleWorkerFailure(entry, `worker error: ${err?.message || String(err)}`, {
        exited: spawnFailed,
      });
    });

    child.once("disconnect", () => {
      this._handleWorkerFailure(entry, "inference worker IPC disconnected", { exited: false });
    });

    let info;
    try {
      info = await this._callWorkerRaw(
        { type: "init", config: this.config },
        { timeoutMs: this.config.initTimeoutMs, allowDuringStartup: true, expectedGen: entry.gen }
      );
    } catch (err) {
      this._handleWorkerFailure(entry, `worker init failed: ${err?.message || String(err)}`, { exited: false });
      throw err;
    }

    if (this._disposed || entry.failed || this._workerEntry !== entry) {
      this._handleWorkerFailure(entry, "engine disposed during worker init", { exited: false });
      throw new EngineUnhealthyError("engine is shutting down");
    }

    this.model = { backend: info.backend, arch: info.arch, variant: info.variant };
    this.deviceInfo = { description: info.device, kind: info.deviceKind };
    this.capabilities = { supportsStreaming: info.supportsStreaming };
    this.supportsVocabulary = Boolean(info.supportsVocabulary);
    return info;
  }

  _failAllQueuedWaiters(err) {
    const waiters = this._waiters.splice(0);
    for (const w of waiters) {
      w.reject(err);
    }
  }

  _markWedged(reason) {
    this.state = "wedged";
    this.lastError = reason;
    this._failAllQueuedWaiters(new EngineUnhealthyError(`Inference engine wedged: ${reason}`));
    this._onWedged?.(reason);
  }

  _startRecovery(reason, { countTowardBreaker = true } = {}) {
    if (this._disposed) return Promise.resolve(false);
    if (this._recoveryPromise) return this._recoveryPromise;

    this.lastError = reason;
    this._log?.("ERROR", "engine entering recovery", { reason, countTowardBreaker });

    if (this._workerEntry) {
      this._handleWorkerFailure(this._workerEntry, reason, { exited: false, countTowardBreaker });
    }

    const now = Date.now();
    this._restartTimestamps = this._restartTimestamps.filter((t) => now - t < this.config.restartWindowMs);

    if (countTowardBreaker) {
      if (this.config.maxRestarts <= 0 || this._restartTimestamps.length >= this.config.maxRestarts) {
        this._log?.("ERROR", "engine wedged (restart limit reached)", {
          reason,
          restarts: this._restartTimestamps.length,
          maxRestarts: this.config.maxRestarts,
        });
        this._markWedged(reason);
        return Promise.resolve(false);
      }
      this._restartTimestamps.push(now);
    }

    this.state = "recovering";

    this._recoveryPromise = (async () => {
      try {
        await this._spawnAndInitWorker();
        if (this._disposed) return false;
        this.state = "ready";
        this.lastError = null;
        this._log?.("INFO", "engine recovered", {
          restarts: this._restartTimestamps.length,
          gen: this.workerGen,
        });
        // Promote the next queued waiter only now that a usable replacement worker is ready.
        this._dispatchNextWaiter();
        return true;
      } catch (err) {
        if (this._disposed) return false;
        const failReason = `recovery failed: ${err?.message || String(err)}`;
        this._log?.("ERROR", "engine recovery failed; marked wedged", { error: failReason });
        this._markWedged(failReason);
        return false;
      } finally {
        this._recoveryPromise = null;
      }
    })();

    return this._recoveryPromise;
  }

  _callWorkerRaw(
    msg,
    {
      timeoutMs = this.config.inferenceCallTimeoutMs,
      signal = null,
      immediateAbortSignal = null,
      cancelGraceMs = null,
      allowDuringStartup = false,
      expectedGen = null,
      onReplyOk = null,
      checkDeadline = null,
      countTowardBreaker = true,
    } = {}
  ) {
    if (!allowDuringStartup && !this.healthy) {
      return Promise.reject(new EngineUnhealthyError(this.lastError || `Inference engine state is '${this.state}'`));
    }
    const entry = this._workerEntry;
    if (!entry || entry.failed || !entry.child.connected) {
      return Promise.reject(new EngineUnhealthyError("Inference worker is not connected"));
    }
    if (expectedGen !== null && entry.gen !== expectedGen) {
      return Promise.reject(new EngineUnhealthyError("Inference worker generation changed"));
    }
    if (this._pendingCall !== null) {
      return Promise.reject(
        new Error(`Worker already has command '${this._pendingCall.type}' in flight`)
      );
    }

    const id = this._nextReqId++;
    const canCooperativeAbort = msg.type === "run_offline";
    const abortGrace = canCooperativeAbort ? this.config.abortGraceMs : (cancelGraceMs ?? 0);
    const callDeadlineAt = timeoutMs > 0 ? performance.now() + timeoutMs : 0;

    return new Promise((resolve, reject) => {
      let settled = false;
      let latchedError = null;
      let graceStarted = false;
      let graceTimer = null;
      let callTimer = null;
      let pendingRecord = null;

      const cleanup = () => {
        if (callTimer) {
          clearTimeout(callTimer);
          callTimer = null;
        }
        if (graceTimer) {
          clearTimeout(graceTimer);
          graceTimer = null;
        }
        if (signal && onAbort) {
          signal.removeEventListener("abort", onAbort);
        }
        if (immediateAbortSignal && onImmediateAbort) {
          immediateAbortSignal.removeEventListener("abort", onImmediateAbort);
        }
      };

      const finish = (err, val) => {
        if (settled) return;
        settled = true;
        cleanup();
        if (this._pendingCall && this._pendingCall.id === id) {
          this._pendingCall = null;
        }
        if (pendingRecord?.onSettled) {
          const cb = pendingRecord.onSettled;
          pendingRecord.onSettled = null;
          cb();
        }
        if (err) reject(err);
        else resolve(val);
      };

      const escalateKill = (err, reason, { countTowardBreaker: ctb = countTowardBreaker } = {}) => {
        if (settled) return;
        finish(err);
        this._handleWorkerFailure(entry, reason, { exited: false, countTowardBreaker: ctb });
      };

      const latchAndGraceOrKill = (err, reason, graceMs, { countTowardBreaker: ctb = countTowardBreaker } = {}) => {
        if (settled) return;
        if (!latchedError) {
          latchedError = err;
        }
        if (callTimer) {
          clearTimeout(callTimer);
          callTimer = null;
        }
        if (graceMs <= 0) {
          escalateKill(latchedError, reason, { countTowardBreaker: ctb });
          return;
        }
        if (graceStarted) return;
        graceStarted = true;
        if (canCooperativeAbort) {
          try {
            if (entry.child.connected) {
              entry.child.send({ type: "abort", targetId: id });
            }
          } catch {
            // Escalation timer will handle kill if IPC failed.
          }
        }
        graceTimer = setTimeout(() => {
          escalateKill(latchedError, reason, { countTowardBreaker: ctb });
        }, graceMs);
      };

      const onAbort = () => {
        if (settled) return;
        const abortErr = new EngineAbortedError();
        // Client cancellations must never count toward the permanent `wedged` breaker.
        if (canCooperativeAbort) {
          latchAndGraceOrKill(abortErr, `offline run ignored abort after ${abortGrace}ms`, abortGrace, {
            countTowardBreaker: false,
          });
        } else {
          latchAndGraceOrKill(abortErr, `${msg.type} did not finish within ${abortGrace}ms cancel grace`, abortGrace, {
            countTowardBreaker: false,
          });
        }
      };

      const onImmediateAbort = () => {
        if (settled) return;
        latchAndGraceOrKill(
          new EngineTimeoutError(`${msg.type} exceeded utterance deadline`),
          `${msg.type} aborted by utterance deadline`,
          0,
          { countTowardBreaker }
        );
      };

      if (immediateAbortSignal?.aborted) {
        finish(new EngineTimeoutError(`${msg.type} exceeded utterance deadline`));
        return;
      }
      const preDeadlineErr = checkDeadline?.();
      if (preDeadlineErr) {
        finish(preDeadlineErr);
        return;
      }
      if (signal?.aborted) {
        finish(new EngineAbortedError());
        return;
      }

      if (immediateAbortSignal) {
        immediateAbortSignal.addEventListener("abort", onImmediateAbort, { once: true });
      }
      if (signal) {
        signal.addEventListener("abort", onAbort, { once: true });
      }

      if (timeoutMs > 0) {
        callTimer = setTimeout(() => {
          const err = new EngineTimeoutError(`${msg.type} exceeded ${timeoutMs}ms deadline`);
          const reason = `${msg.type} hung past ${timeoutMs}ms deadline`;
          if (canCooperativeAbort) {
            latchAndGraceOrKill(err, `${reason} and ignored abort`, this.config.abortGraceMs, {
              countTowardBreaker,
            });
          } else {
            latchAndGraceOrKill(err, reason, 0, { countTowardBreaker });
          }
        }, timeoutMs);
      }

      pendingRecord = {
        id,
        gen: entry.gen,
        type: msg.type,
        onSettled: null,
        resolveMessage: (reply) => {
          cleanup();
          if (reply.ok) {
            // Notify caller before latched/deadline rejection so completed-but-cancelled
            // state transitions (e.g. stream_begin opening native activeStream) are cleaned up.
            onReplyOk?.();
          }
          if (!reply.ok && reply.error?.fatal && !allowDuringStartup) {
            // Trigger generation failure & recovery even if a caller error was latched.
            this._handleWorkerFailure(entry, reply.error.message || "fatal worker error", { exited: false });
          }
          // Check absolute deadlines directly rather than relying on timer callback order.
          if (!latchedError) {
            const deadlineErr = checkDeadline?.();
            if (deadlineErr) {
              latchedError = deadlineErr;
            } else if (callDeadlineAt > 0 && performance.now() >= callDeadlineAt) {
              latchedError = new EngineTimeoutError(`${msg.type} exceeded ${timeoutMs}ms deadline`);
            }
          }
          // Latched timeout or abort reason always wins over a late success or worker abort reply.
          if (latchedError) {
            finish(latchedError);
            return;
          }
          if (reply.ok) {
            finish(null, reply.result);
            return;
          }
          const e = reply.error || {};
          if (e.aborted) {
            finish(new EngineAbortedError(e.message || "Request aborted"));
            return;
          }
          const err = e.fatal
            ? new EngineUnhealthyError(e.message || "Worker session failed", e.code || "engine_unhealthy")
            : Object.assign(new Error(e.message || "Inference error"), { code: e.code || "inference_error" });
          finish(err);
        },
        rejectInternal: (err) => {
          finish(latchedError || err);
        },
      };

      this._pendingCall = pendingRecord;

      try {
        entry.child.send({ ...msg, id }, (sendErr) => {
          if (sendErr) {
            this._handleWorkerFailure(entry, `Failed to send IPC to worker: ${sendErr.message}`, { exited: false });
          }
        });
      } catch (err) {
        this._handleWorkerFailure(entry, `Failed to send IPC to worker: ${err.message}`, { exited: false });
      }
    });
  }

  /**
   * Acquire the single GPU lease in strict FIFO order.
   * Grants immediately ONLY when a healthy worker exists and no lease is held.
   * Otherwise queues the waiter with its queueWaitTimeoutMs timer intact until a ready
   * worker is available (never promoting waiters during recovery).
   */
  acquireLease({ signal = null, queueWaitTimeoutMs = this.config.queueWaitTimeoutMs } = {}) {
    if (this._disposed || this.state === "wedged" || this.state === "idle") {
      throw new EngineUnhealthyError(this.lastError || `Inference engine is unavailable (${this.state})`);
    }
    if (signal?.aborted) {
      throw new EngineAbortedError();
    }

    if (this._canGrantLease()) {
      const gen = this._workerEntry.gen;
      this._leaseHeld = true;
      return { queued: false, workerGen: gen, promise: Promise.resolve(gen), cancelWait: () => false, isWaiting: () => false };
    }

    if (this._waiters.length >= this.config.maxQueueDepth) {
      throw new EngineBusyError(`Server queue is full (max ${this.config.maxQueueDepth} queued jobs)`);
    }

    let settled = false;
    let waiter = null;
    let timer = null;

    const cleanup = () => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      if (signal && onAbort) {
        signal.removeEventListener("abort", onAbort);
      }
    };

    const removeWaiter = () => {
      const idx = this._waiters.indexOf(waiter);
      if (idx >= 0) {
        this._waiters.splice(idx, 1);
        return true;
      }
      return false;
    };

    let resolveFn;
    let rejectFn;
    const promise = new Promise((resolve, reject) => {
      resolveFn = resolve;
      rejectFn = reject;
    });

    const cancelWait = (err = new EngineAbortedError()) => {
      if (settled) return false;
      settled = true;
      cleanup();
      removeWaiter();
      rejectFn(err);
      return true;
    };

    const deadlineAt = queueWaitTimeoutMs > 0 ? performance.now() + queueWaitTimeoutMs : 0;

    const onAbort = () => {
      cancelWait(new EngineAbortedError());
    };

    waiter = {
      resolve: (gen) => {
        if (settled) return false;
        if (deadlineAt > 0 && performance.now() >= deadlineAt) {
          settled = true;
          cleanup();
          rejectFn(new EngineTimeoutError("Timed out waiting in server queue", "queue_timeout"));
          return false;
        }
        settled = true;
        cleanup();
        resolveFn(gen);
        return true;
      },
      reject: (err) => {
        if (settled) return;
        settled = true;
        cleanup();
        rejectFn(err);
      },
    };

    this._waiters.push(waiter);

    if (signal) {
      signal.addEventListener("abort", onAbort, { once: true });
    }
    if (queueWaitTimeoutMs > 0) {
      timer = setTimeout(() => {
        cancelWait(new EngineTimeoutError("Timed out waiting in server queue", "queue_timeout"));
      }, queueWaitTimeoutMs);
      timer.unref?.();
    }

    return { queued: true, workerGen: 0, promise, cancelWait, isWaiting: () => !settled };
  }

  _dispatchNextWaiter() {
    if (!this._canGrantLease()) return;
    while (this._waiters.length > 0) {
      const next = this._waiters.shift();
      if (next.resolve(this._workerEntry.gen)) {
        this._leaseHeld = true;
        return;
      }
    }
  }

  releaseLease() {
    this._leaseHeld = false;
    this._dispatchNextWaiter();
  }

  async runOffline(
    samples,
    { vocabulary, timestamps = "none", signal = null, queueWaitTimeoutMs = this.config.queueWaitTimeoutMs } = {}
  ) {
    const lease = this.acquireLease({ signal, queueWaitTimeoutMs });
    const workerGen = await lease.promise;
    try {
      if (signal?.aborted) throw new EngineAbortedError();
      if (!samples || samples.length === 0) {
        return { text: "", words: [], durationMs: 0 };
      }
      return await this._callWorkerRaw(
        {
          type: "run_offline",
          samples,
          opts: { vocabulary, timestamps },
        },
        {
          timeoutMs: this.config.inferenceCallTimeoutMs,
          signal,
          expectedGen: workerGen,
        }
      );
    } finally {
      this.releaseLease();
    }
  }

  /**
   * Create a per-utterance streaming handle. Throws synchronously if the engine is wedged
   * or the queue is full (before buffering any audio).
   */
  createUtterance(params, callbacks) {
    return new StreamingUtterance(this, params, callbacks);
  }

  async dispose() {
    if (this._disposed) {
      await this._lastWorkerExitPromise.catch(() => {});
      return;
    }
    this._disposed = true;
    this.state = "disposed";
    this._failAllQueuedWaiters(new EngineUnhealthyError("engine is shutting down"));

    // Terminate any active streams bound to any worker generation.
    for (const [gen, listeners] of this._generationDeathListeners.entries()) {
      this._generationDeathListeners.delete(gen);
      for (const fn of [...listeners]) {
        try {
          fn("engine is shutting down");
        } catch {
          // ignore
        }
      }
    }

    const entry = this._workerEntry;
    if (entry && !entry.exited) {
      // Drain an in-flight call briefly (aborting offline runs) or kill it before sending dispose;
      // never overwrite _pendingCall or send an overlapping worker command.
      if (this._pendingCall && this._pendingCall.gen === entry.gen) {
        const pending = this._pendingCall;
        if (pending.type === "run_offline" && entry.child.connected) {
          try {
            entry.child.send({ type: "abort", targetId: pending.id });
          } catch {
            // ignore
          }
        }
        const drainMs = Math.min(this.config.abortGraceMs, 1000);
        await new Promise((resolve) => {
          if (!this._pendingCall || this._pendingCall.id !== pending.id) {
            resolve();
            return;
          }
          const t = setTimeout(resolve, drainMs);
          pending.onSettled = () => {
            clearTimeout(t);
            resolve();
          };
        });
      }

      if (this._pendingCall || !entry.child.connected || entry.failed) {
        this._handleWorkerFailure(entry, "engine disposing with active call", { exited: false });
      } else {
        try {
          await this._callWorkerRaw(
            { type: "dispose" },
            { timeoutMs: 2000, allowDuringStartup: true, expectedGen: entry.gen }
          );
        } catch {
          this._handleWorkerFailure(entry, "worker dispose failed", { exited: false });
        }
      }
    }

    await new Promise((resolve) => {
      if (this._lastWorkerExited) {
        resolve();
        return;
      }
      const t = setTimeout(resolve, Math.min(this.config.deathWaitTimeoutMs, 5000));
      this._lastWorkerExitPromise.then(() => {
        clearTimeout(t);
        resolve();
      });
    });
    this._workerEntry = null;
  }
}

class StreamingUtterance {
  constructor(engine, params, { id = null, onPartial, onFinal, onCancelled, onError } = {}) {
    this.id = id;
    this.engine = engine;
    this.params = params;
    this.onPartial = onPartial;
    this.onFinal = onFinal;
    this.onCancelled = onCancelled;
    this.onError = onError;

    this.maxSamples = engine.config.maxSessionSeconds * TARGET_SAMPLE_RATE;
    this.hybridMaxSamples = Math.round((engine.config.defaults.hybridMaxMs / 1000) * TARGET_SAMPLE_RATE);

    // Fixed-size coalescing blocks (default 160 ms = 2560 samples = 10,240 bytes Float32) bound both
    // per-message V8 object overhead and per-feed GPU work so cancels finish inside cancelGraceMs.
    const configuredBlock = Math.max(256, engine.config.blockSamples || DEFAULT_BLOCK_SAMPLES);
    const maxAffordableBlock = Math.max(256, Math.floor(engine.byteBudget.maxBytes / 16));
    this._blockSamples = Math.min(configuredBlock, maxAffordableBlock);
    this._blockBytes = this._blockSamples * 4;

    this.pendingBlocks = [];
    this.offlineBlocks = params.finalMode === "stream" ? null : [];
    this._pendingBytes = 0;
    this._allChunksBytes = 0;
    this._queuedBytes = 0;
    this._inFlightBytes = 0;

    this.totalSamples = 0;
    this.fedSamples = 0;

    this.endRequested = false;
    this.endReceivedAt = 0;
    this.cancelled = false;
    this.finished = false;
    this._terminated = false;
    this._hasLease = false;
    this._workerGen = 0;
    this._unregisterDeath = null;
    this._idleDeadlineAt = 0;
    this._leaseDeadlineAt = 0;
    this._finalizeDeadlineAt = 0;

    this._prevSnapshot = { text: "", committed: "", tentative: "" };

    this._idleTimer = null;
    this._leaseTimer = null;
    this._finalizeTimer = null;
    this._abortController = new AbortController();
    this._deadlineAbortController = new AbortController();
    this._wake = null;

    // Acquire lease synchronously so queue-full / wedged errors fail before buffering.
    const lease = engine.acquireLease({ queueWaitTimeoutMs: engine.config.queueWaitTimeoutMs });
    this.queued = lease.queued;
    this._cancelQueueWait = lease.cancelWait;
    this._isQueueWaiting = lease.isWaiting;

    this._armIdleTimer();
    if (!this.queued) {
      this._onLeaseAcquired(lease.workerGen);
    }

    this._run(lease.promise);
  }

  get inQueue() {
    return Boolean(this._isQueueWaiting?.());
  }

  _reserveQueued(bytes) {
    if (bytes <= 0) return true;
    if (!this.engine.byteBudget.tryReserve(bytes)) return false;
    this._queuedBytes += bytes;
    return true;
  }

  _releaseQueued(bytes) {
    if (bytes <= 0) return;
    const n = Math.min(bytes, this._queuedBytes);
    this._queuedBytes -= n;
    this.engine.byteBudget.release(n);
  }

  _releaseAllQueuedBytes() {
    if (this._queuedBytes > 0) {
      this.engine.byteBudget.release(this._queuedBytes);
      this._queuedBytes = 0;
    }
    this._pendingBytes = 0;
    this._allChunksBytes = 0;
  }

  _reserveInFlight(bytes) {
    if (bytes <= 0) return true;
    if (!this.engine.byteBudget.tryReserve(bytes)) return false;
    this._inFlightBytes += bytes;
    return true;
  }

  _releaseInFlight(bytes) {
    if (bytes <= 0) return;
    const n = Math.min(bytes, this._inFlightBytes);
    this._inFlightBytes -= n;
    this.engine.byteBudget.release(n);
  }

  _clearTimer(name) {
    if (this[name]) {
      clearTimeout(this[name]);
      this[name] = null;
    }
  }

  _clearAllTimers() {
    this._clearTimer("_idleTimer");
    this._clearTimer("_leaseTimer");
    this._clearTimer("_finalizeTimer");
    this._idleDeadlineAt = 0;
    this._leaseDeadlineAt = 0;
    this._finalizeDeadlineAt = 0;
  }

  _armIdleTimer() {
    this._clearTimer("_idleTimer");
    const ms = this.engine.config.idleTimeoutMs;
    if (this._terminated || this.endRequested || ms <= 0) {
      this._idleDeadlineAt = 0;
      return;
    }
    this._idleDeadlineAt = performance.now() + ms;
    this._idleTimer = setTimeout(() => {
      this._terminate("error", {
        code: "idle_timeout",
        message: "Utterance timed out waiting for audio or end",
      });
    }, ms);
    this._idleTimer.unref?.();
  }

  _armLeaseTimer() {
    this._clearTimer("_leaseTimer");
    const ms = this.engine.config.maxLeaseMs;
    if (this._terminated || ms <= 0) {
      this._leaseDeadlineAt = 0;
      return;
    }
    this._leaseDeadlineAt = performance.now() + ms;
    this._leaseTimer = setTimeout(() => {
      this._terminate("error", {
        code: "lease_timeout",
        message: `Utterance exceeded maximum lease duration (${Math.round(ms / 1000)}s)`,
      });
      try {
        this._deadlineAbortController.abort();
      } catch {
        // ignore
      }
    }, ms);
    this._leaseTimer.unref?.();
  }

  _armFinalizeTimer() {
    if (this._finalizeTimer) return;
    const ms = this.engine.config.finalizeTimeoutMs;
    if (this._terminated || ms <= 0) {
      this._finalizeDeadlineAt = 0;
      return;
    }
    this._finalizeDeadlineAt = performance.now() + ms;
    this._finalizeTimer = setTimeout(() => {
      this._terminate("error", {
        code: "finalize_timeout",
        message: `Utterance timed out while finalizing (${Math.round(ms / 1000)}s)`,
      });
      try {
        this._deadlineAbortController.abort();
      } catch {
        // ignore
      }
    }, ms);
    this._finalizeTimer.unref?.();
  }

  _checkExpiredIdle() {
    if (this._terminated || this.endRequested) return false;
    if (this._idleDeadlineAt > 0 && performance.now() >= this._idleDeadlineAt) {
      this._terminate("error", {
        code: "idle_timeout",
        message: "Utterance timed out waiting for audio or end",
      });
      return true;
    }
    return false;
  }

  _checkExpiredDeadline({ abortInFlight = false } = {}) {
    if (this._terminated) return null;
    const now = performance.now();
    if (this._leaseDeadlineAt > 0 && now >= this._leaseDeadlineAt) {
      const ms = this.engine.config.maxLeaseMs;
      const msg = `Utterance exceeded maximum lease duration (${Math.round(ms / 1000)}s)`;
      this._terminate("error", { code: "lease_timeout", message: msg });
      if (abortInFlight) {
        try {
          this._deadlineAbortController.abort();
        } catch {
          // ignore
        }
      }
      return new EngineTimeoutError(msg, "lease_timeout");
    }
    if (this._finalizeDeadlineAt > 0 && now >= this._finalizeDeadlineAt) {
      const ms = this.engine.config.finalizeTimeoutMs;
      const msg = `Utterance timed out while finalizing (${Math.round(ms / 1000)}s)`;
      this._terminate("error", { code: "finalize_timeout", message: msg });
      if (abortInFlight) {
        try {
          this._deadlineAbortController.abort();
        } catch {
          // ignore
        }
      }
      return new EngineTimeoutError(msg, "finalize_timeout");
    }
    return null;
  }

  _onLeaseAcquired(workerGen) {
    if (this._hasLease || this._terminated) return;
    this._hasLease = true;
    this._workerGen = workerGen;
    this._unregisterDeath = this.engine._onGenerationDeath(workerGen, (reason) => {
      this._terminate("error", {
        code: "engine_unhealthy",
        message: reason || "Inference worker died during utterance",
      });
    });
    this._armLeaseTimer();
    if (this.endRequested) {
      this._armFinalizeTimer();
    }
  }

  _remainingCallTimeoutMs() {
    // Lease and finalize deadlines are enforced directly via _leaseDeadlineAt / _finalizeDeadlineAt
    // and _deadlineAbortController (0ms grace), so per-call watchdog stays purely inferenceCallTimeoutMs.
    return this.engine.config.inferenceCallTimeoutMs;
  }

  _notify() {
    if (this._wake) {
      const fn = this._wake;
      this._wake = null;
      fn();
    }
  }

  _waitForEvent() {
    return new Promise((resolve) => {
      this._wake = resolve;
    });
  }

  /**
   * Single terminal state transition. Guarantees AT MOST ONE terminal event (`final`,
   * `cancelled`, or `error`), emitted immediately upon cancellation, timeout, error, or completion.
   * Drops queued block references BEFORE releasing their ByteBudget charge; in-flight IPC blocks
   * stay charged until IPC settles.
   */
  _terminate(kind, payload) {
    if (this._terminated) return false;
    this._terminated = true;
    this.finished = true;
    if (kind === "cancelled") {
      this.cancelled = true;
    }

    this._clearAllTimers();
    this.pendingBlocks = [];
    this.offlineBlocks = null;
    this._releaseAllQueuedBytes();

    try {
      this._abortController.abort();
    } catch {
      // ignore
    }

    if (this._cancelQueueWait) {
      const fn = this._cancelQueueWait;
      this._cancelQueueWait = null;
      fn(new EngineAbortedError());
    }

    this._notify();

    if (kind === "final") {
      this.onFinal?.(payload);
    } else if (kind === "cancelled") {
      this.onCancelled?.();
    } else if (kind === "error") {
      this.onError?.(payload.code, payload.message);
    }
    return true;
  }

  _countNewBlocksNeeded(blocks, addSamples) {
    if (addSamples <= 0) return 0;
    const tail = blocks.length > 0 ? blocks[blocks.length - 1] : null;
    const freeInTail = tail ? tail.data.length - tail.len : 0;
    if (addSamples <= freeInTail) return 0;
    return Math.ceil((addSamples - freeInTail) / this._blockSamples);
  }

  _appendSamplesToBlocks(blocks, samples, trackField) {
    let off = 0;
    while (off < samples.length) {
      let tail = blocks.length > 0 ? blocks[blocks.length - 1] : null;
      if (!tail || tail.len >= tail.data.length) {
        tail = { data: new Float32Array(this._blockSamples), len: 0, bytes: this._blockBytes };
        blocks.push(tail);
        this[trackField] += tail.bytes;
      }
      const space = tail.data.length - tail.len;
      const take = Math.min(space, samples.length - off);
      tail.data.set(samples.subarray(off, off + take), tail.len);
      tail.len += take;
      off += take;
    }
  }

  /**
   * Check maxSessionSeconds and reserve exact fixed-size block bytes in ByteBudget
   * BEFORE decoding or allocating block buffers.
   */
  _admitSamples(sampleCount) {
    if (this.totalSamples + sampleCount > this.maxSamples) {
      this._terminate("error", {
        code: "session_too_long",
        message: `Utterance exceeded ${this.engine.config.maxSessionSeconds}s limit`,
      });
      return null;
    }

    const nextTotal = this.totalSamples + sampleCount;
    const retainForOffline =
      this.offlineBlocks !== null &&
      !(this.params.finalMode === "hybrid" && nextTotal > this.hybridMaxSamples);

    const droppingOffline = this.offlineBlocks !== null && !retainForOffline;
    if (droppingOffline) {
      const dropBytes = this._allChunksBytes;
      // Drop references BEFORE releasing ByteBudget charge.
      this.offlineBlocks = null;
      this._allChunksBytes = 0;
      this._releaseQueued(dropBytes);
    }

    const newPendingBlocks = this._countNewBlocksNeeded(this.pendingBlocks, sampleCount);
    const newOfflineBlocks = retainForOffline ? this._countNewBlocksNeeded(this.offlineBlocks, sampleCount) : 0;
    const neededBytes = (newPendingBlocks + newOfflineBlocks) * this._blockBytes;

    if (!this._reserveQueued(neededBytes)) {
      this._terminate("error", {
        code: "server_busy",
        message: "Server aggregate audio buffer limit exceeded",
      });
      return null;
    }

    return { retainForOffline, reservedBytes: neededBytes };
  }

  _reconcileQueuedBudget() {
    const expected = this._pendingBytes + this._allChunksBytes;
    if (this._queuedBytes > expected) {
      this._releaseQueued(this._queuedBytes - expected);
    }
  }

  /**
   * Reserve ByteBudget and check utterance length BEFORE decoding raw PCM16LE bytes,
   * then decode in bounded slices directly into coalesced fixed-size blocks.
   */
  pushPcm(buf, pcmDecoder) {
    if (this._terminated || this.endRequested || !buf || buf.length === 0 || !pcmDecoder) {
      return false;
    }
    if (this._checkExpiredIdle() || this._checkExpiredDeadline({ abortInFlight: true })) {
      return false;
    }

    const estSamples = pcmDecoder.estimatePushOutputSamples(buf.length);
    if (estSamples === 0) {
      // Only carries up to (2*channels - 1) <= 3 trailing bytes; zero sample allocations.
      pcmDecoder.decodeSliced(buf, () => {});
      return false;
    }

    const admission = this._admitSamples(estSamples);
    if (!admission) return false;

    let actualSamples = 0;
    try {
      pcmDecoder.decodeSliced(buf, (slice) => {
        if (slice.length === 0) return;
        actualSamples += slice.length;
        this._appendSamplesToBlocks(this.pendingBlocks, slice, "_pendingBytes");
        if (admission.retainForOffline && this.offlineBlocks !== null) {
          this._appendSamplesToBlocks(this.offlineBlocks, slice, "_allChunksBytes");
        }
      });
    } finally {
      this._reconcileQueuedBudget();
    }

    if (actualSamples === 0) return false;
    this.totalSamples += actualSamples;
    this._armIdleTimer();
    this._notify();
    return true;
  }

  /**
   * Reserve ByteBudget and check utterance length BEFORE flushing trailing resampler samples on `end`.
   */
  flushPcm(pcmDecoder) {
    if (this._terminated || this.endRequested || !pcmDecoder) {
      return false;
    }
    if (this._checkExpiredIdle() || this._checkExpiredDeadline({ abortInFlight: true })) {
      return false;
    }

    const estSamples = pcmDecoder.estimateFlushOutputSamples();
    if (estSamples === 0) {
      pcmDecoder.flush();
      return false;
    }

    const admission = this._admitSamples(estSamples);
    if (!admission) {
      pcmDecoder.reset();
      return false;
    }

    let tail = null;
    try {
      tail = pcmDecoder.flush();
      if (tail.length > 0) {
        this._appendSamplesToBlocks(this.pendingBlocks, tail, "_pendingBytes");
        if (admission.retainForOffline && this.offlineBlocks !== null) {
          this._appendSamplesToBlocks(this.offlineBlocks, tail, "_allChunksBytes");
        }
      }
    } finally {
      this._reconcileQueuedBudget();
    }

    if (!tail || tail.length === 0) return false;
    this.totalSamples += tail.length;
    this._armIdleTimer();
    this._notify();
    return true;
  }

  /**
   * Push decoded 16 kHz mono Float32 samples into coalesced fixed-size blocks.
   * Returns true iff audio was accepted (used to refresh idle timeout only on accepted audio).
   */
  pushSamples(samples) {
    if (this._terminated || this.endRequested || !samples || samples.length === 0) {
      return false;
    }
    if (this._checkExpiredIdle() || this._checkExpiredDeadline({ abortInFlight: true })) {
      return false;
    }

    const admission = this._admitSamples(samples.length);
    if (!admission) return false;

    try {
      this._appendSamplesToBlocks(this.pendingBlocks, samples, "_pendingBytes");
      if (admission.retainForOffline && this.offlineBlocks !== null) {
        this._appendSamplesToBlocks(this.offlineBlocks, samples, "_allChunksBytes");
      }
    } finally {
      this._reconcileQueuedBudget();
    }

    this.totalSamples += samples.length;
    this._armIdleTimer();
    this._notify();
    return true;
  }

  end() {
    if (this._terminated || this.endRequested) return;
    if (this._checkExpiredIdle() || this._checkExpiredDeadline({ abortInFlight: true })) return;
    this.endRequested = true;
    this.endReceivedAt = performance.now();
    this._clearTimer("_idleTimer");
    this._idleDeadlineAt = 0;
    if (this._hasLease) {
      this._armFinalizeTimer();
    }
    this._notify();
  }

  cancel() {
    return this._terminate("cancelled");
  }

  _dropPendingBlocks() {
    const dropBytes = this._pendingBytes;
    // Drop references BEFORE releasing ByteBudget charge.
    this.pendingBlocks = [];
    this._pendingBytes = 0;
    if (dropBytes > 0) {
      this._releaseQueued(dropBytes);
    }
  }

  async _runOfflineFromOfflineBlocks(vocab, workerGen) {
    let blocks = this.offlineBlocks;
    const queuedBytes = this._allChunksBytes;
    this.offlineBlocks = null;
    this._allChunksBytes = 0;

    if (!blocks || blocks.length === 0) {
      if (queuedBytes > 0) this._releaseQueued(queuedBytes);
      return { text: "", words: [], durationMs: 0 };
    }

    let totalSamples = 0;
    for (const b of blocks) totalSamples += b.len;
    const fullBytes = totalSamples * 4;

    let fullPcm = null;
    let inFlightCharge = 0;
    if (blocks.length === 1) {
      const only = blocks[0];
      fullPcm = only.len === only.data.length ? only.data : only.data.subarray(0, only.len);
      blocks = null;
      // Backing ArrayBuffer size is `queuedBytes` (only.bytes); move full charge to in-flight.
      this._queuedBytes = Math.max(0, this._queuedBytes - queuedBytes);
      this._inFlightBytes += queuedBytes;
      inFlightCharge = queuedBytes;
    } else {
      // Reserve for concatenated output BEFORE allocating fullPcm.
      if (!this._reserveInFlight(fullBytes)) {
        blocks = null;
        this._releaseQueued(queuedBytes);
        this._terminate("error", {
          code: "server_busy",
          message: "Server aggregate audio buffer limit exceeded",
        });
        return null;
      }
      inFlightCharge = fullBytes;
      fullPcm = new Float32Array(totalSamples);
      let off = 0;
      for (const b of blocks) {
        fullPcm.set(b.len === b.data.length ? b.data : b.data.subarray(0, b.len), off);
        off += b.len;
      }
      // Drop source block references BEFORE releasing their queued ByteBudget charge.
      blocks = null;
      this._releaseQueued(queuedBytes);
    }

    try {
      return await this.engine._callWorkerRaw(
        {
          type: "run_offline",
          samples: fullPcm,
          opts: { vocabulary: vocab, timestamps: "none" },
        },
        {
          timeoutMs: this._remainingCallTimeoutMs(),
          signal: this._abortController.signal,
          immediateAbortSignal: this._deadlineAbortController.signal,
          expectedGen: workerGen,
          checkDeadline: () => this._checkExpiredDeadline(),
        }
      );
    } finally {
      fullPcm = null;
      this._releaseInFlight(inFlightCharge);
    }
  }

  async _run(leasePromise) {
    let acquiredLease = !this.queued;
    let workerGen = this._workerGen;
    let streamOpened = false;

    try {
      if (this.queued) {
        try {
          workerGen = await leasePromise;
          acquiredLease = true;
          this._cancelQueueWait = null;
        } catch (err) {
          this._cancelQueueWait = null;
          if (!this._terminated) {
            const code = err?.code || "queue_timeout";
            this._terminate("error", { code, message: err?.message || String(err) });
          }
          return;
        }
      } else {
        // Yield one microtask so synchronous post-create cancel (e.g. wsSend ready backpressure)
        // releases the lease without sending a wasted stream_begin + stream_reset to the worker.
        await Promise.resolve();
      }

      if (this._terminated) {
        return;
      }

      this._onLeaseAcquired(workerGen);
      if (this._terminated || this._checkExpiredIdle() || this._checkExpiredDeadline()) return;

      const vocab = this.params.vocabulary;
      const useOfflineShortcut =
        this.endRequested &&
        this.totalSamples > 0 &&
        (this.params.finalMode === "offline" ||
          (this.params.finalMode === "hybrid" &&
            this.offlineBlocks !== null &&
            this.totalSamples <= this.hybridMaxSamples));

      if (useOfflineShortcut) {
        const finStart = performance.now();
        this._dropPendingBlocks();
        const res = await this._runOfflineFromOfflineBlocks(vocab, workerGen);
        if (!res || this._terminated || this._checkExpiredDeadline()) return;
        const finalizeMs = Math.round(performance.now() - finStart);
        this._terminate("final", {
          text: res.text,
          audio_ms: Math.round((this.totalSamples / TARGET_SAMPLE_RATE) * 1000),
          finalize_ms: finalizeMs,
          final_mode: "offline",
        });
        return;
      }

      if (this.endRequested && this.totalSamples === 0) {
        this._terminate("final", { text: "", audio_ms: 0, finalize_ms: 0, final_mode: "empty" });
        return;
      }

      const streamOpts = {
        commitPolicy: "stable_prefix",
        family: {
          kind: "parakeet_buffered",
          leftMs: this.params.leftMs,
          chunkMs: this.params.chunkMs,
          rightMs: this.params.rightMs,
        },
      };
      if (vocab) streamOpts.vocabulary = vocab;

      await this.engine._callWorkerRaw(
        { type: "stream_begin", opts: streamOpts },
        {
          timeoutMs: this._remainingCallTimeoutMs(),
          signal: this._abortController.signal,
          immediateAbortSignal: this._deadlineAbortController.signal,
          cancelGraceMs: this.engine.config.cancelGraceMs,
          expectedGen: workerGen,
          // Track native stream opening even if cancel/deadline latched during grace,
          // so finally resets native activeStream before releasing the lease.
          onReplyOk: () => {
            streamOpened = true;
          },
          checkDeadline: () => this._checkExpiredDeadline(),
        }
      );

      while (!this._terminated) {
        if (this._checkExpiredDeadline()) break;

        if (this.pendingBlocks.length > 0) {
          const willFinalizeOffline =
            this.endRequested &&
            this.offlineBlocks !== null &&
            (this.params.finalMode === "offline" ||
              (this.params.finalMode === "hybrid" && this.totalSamples <= this.hybridMaxSamples));

          if (willFinalizeOffline) {
            this._dropPendingBlocks();
            break;
          }

          // Feed strictly one fixed-size block (<= 160 ms) per IPC call so work per feed
          // stays far below cancelGraceMs and cancellations finish cleanly without killing the worker.
          let block = this.pendingBlocks.shift();
          const blockBytes = block.bytes;
          const sampleCount = block.len;
          this._pendingBytes = Math.max(0, this._pendingBytes - blockBytes);
          this._queuedBytes = Math.max(0, this._queuedBytes - blockBytes);
          this._inFlightBytes += blockBytes;

          let batch = block.len === block.data.length ? block.data : block.data.subarray(0, block.len);
          block = null;

          let update;
          try {
            update = await this.engine._callWorkerRaw(
              { type: "stream_feed", samples: batch },
              {
                timeoutMs: this._remainingCallTimeoutMs(),
                signal: this._abortController.signal,
                immediateAbortSignal: this._deadlineAbortController.signal,
                cancelGraceMs: this.engine.config.cancelGraceMs,
                expectedGen: workerGen,
                checkDeadline: () => this._checkExpiredDeadline(),
              }
            );
          } finally {
            batch = null;
            this._releaseInFlight(blockBytes);
          }
          this.fedSamples += sampleCount;

          if (this._terminated || this._checkExpiredDeadline()) break;
          if (!this.endRequested) {
            const snap = normalizeStreamText(update.text);
            const prev = this._prevSnapshot;
            if (
              snap.text !== prev.text ||
              snap.committed !== prev.committed ||
              snap.tentative !== prev.tentative
            ) {
              this._prevSnapshot = snap;
              this.onPartial?.({
                text: snap.text,
                committed: snap.committed,
                tentative: snap.tentative,
                revision: update.revision,
                audio_ms: Math.round((this.fedSamples / TARGET_SAMPLE_RATE) * 1000),
              });
            }
          }
          continue;
        }

        if (this.endRequested) break;
        await this._waitForEvent();
      }

      if (this._terminated || this._checkExpiredDeadline()) {
        return;
      }

      const finStart = performance.now();
      const audioMs = Math.round((this.totalSamples / TARGET_SAMPLE_RATE) * 1000);

      if (this.totalSamples === 0) {
        await this._resetWorkerStream(workerGen, { cleanup: false, onReplyOk: () => { streamOpened = false; } });
        streamOpened = false;
        if (this._terminated || this._checkExpiredDeadline()) return;
        this._terminate("final", { text: "", audio_ms: 0, finalize_ms: 0, final_mode: "empty" });
        return;
      }

      const runOfflineFinal =
        this.offlineBlocks !== null &&
        (this.params.finalMode === "offline" ||
          (this.params.finalMode === "hybrid" && this.totalSamples <= this.hybridMaxSamples));

      let finalText = "";
      let usedMode = "stream";
      if (runOfflineFinal) {
        await this._resetWorkerStream(workerGen, { cleanup: false, onReplyOk: () => { streamOpened = false; } });
        streamOpened = false;
        if (this._terminated || this._checkExpiredDeadline()) return;
        const res = await this._runOfflineFromOfflineBlocks(vocab, workerGen);
        if (!res || this._terminated || this._checkExpiredDeadline()) return;
        finalText = res.text;
        usedMode = "offline";
      } else {
        const res = await this.engine._callWorkerRaw(
          { type: "stream_finalize" },
          {
            timeoutMs: this._remainingCallTimeoutMs(),
            signal: this._abortController.signal,
            immediateAbortSignal: this._deadlineAbortController.signal,
            cancelGraceMs: this.engine.config.cancelGraceMs,
            expectedGen: workerGen,
            onReplyOk: () => {
              streamOpened = false;
            },
            checkDeadline: () => this._checkExpiredDeadline(),
          }
        );
        streamOpened = false;
        if (this._terminated || this._checkExpiredDeadline()) return;
        finalText = res.text;
        usedMode = "stream";
      }

      const finalizeMs = Math.round(performance.now() - finStart);
      this._terminate("final", {
        text: finalText,
        audio_ms: audioMs,
        finalize_ms: finalizeMs,
        final_mode: usedMode,
      });
    } catch (err) {
      if (!this._terminated) {
        const code = err?.code || "inference_error";
        this._terminate("error", { code, message: err?.message || String(err) });
      }
    } finally {
      if (this._unregisterDeath) {
        this._unregisterDeath();
        this._unregisterDeath = null;
      }
      if (streamOpened && this.engine.healthy && this.engine.workerGen === workerGen) {
        await this._resetWorkerStream(workerGen, { cleanup: true }).catch(() => {});
      }
      this.pendingBlocks = [];
      this.offlineBlocks = null;
      this._releaseAllQueuedBytes();
      if (this._inFlightBytes > 0) {
        this._releaseInFlight(this._inFlightBytes);
      }
      this._clearAllTimers();
      if (acquiredLease) {
        this.engine.releaseLease();
      }
    }
  }

  async _resetWorkerStream(workerGen, { cleanup = false, onReplyOk = null } = {}) {
    if (!this.engine.healthy || this.engine.workerGen !== workerGen) return;
    if (cleanup) {
      // Already terminated (cancel/error): bound reset wait by cancelGraceMs instead of holding lease 2s.
      const grace = this.engine.config.cancelGraceMs > 0 ? Math.min(2000, this.engine.config.cancelGraceMs) : 500;
      await this.engine._callWorkerRaw(
        { type: "stream_reset" },
        {
          timeoutMs: grace,
          expectedGen: workerGen,
          onReplyOk,
          countTowardBreaker: !this.cancelled,
        }
      );
      return;
    }
    await this.engine._callWorkerRaw(
      { type: "stream_reset" },
      {
        timeoutMs: Math.min(2000, this._remainingCallTimeoutMs()),
        signal: this._abortController.signal,
        immediateAbortSignal: this._deadlineAbortController.signal,
        cancelGraceMs: this.engine.config.cancelGraceMs,
        expectedGen: workerGen,
        onReplyOk,
        checkDeadline: () => this._checkExpiredDeadline(),
      }
    );
  }
}
