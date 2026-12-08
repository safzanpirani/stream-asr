import crypto from "node:crypto";
import http from "node:http";
import { pathToFileURL } from "node:url";
import { WebSocketServer, WebSocket } from "ws";
import {
  AudioAbortedError,
  AudioBusyError,
  AudioDecodeError,
  ConcurrencyLimiter,
  DEFAULT_MAX_CONCURRENT_DECODERS,
  DEFAULT_MAX_DECODED_SECONDS,
  PcmStreamDecoder,
  decodeAudioBuffer,
} from "./audio.mjs";
import {
  AsrEngine,
  EngineAbortedError,
  EngineBusyError,
  EngineTimeoutError,
  EngineUnhealthyError,
  MAX_VOCABULARY_BYTES,
  MAX_VOCABULARY_ITEMS,
  ValidationError,
  loadConfigFromEnv,
  normalizeVocabulary,
  validateStreamParams,
} from "./engine.mjs";

export const PROTOCOL_VERSION = 2;
export const MAX_MULTIPART_PARTS = 32;
export const MAX_MULTIPART_HEADER_BYTES = 16 * 1024;
export const MAX_MULTIPART_FIELD_BYTES = 64 * 1024;
export const MAX_MULTIPART_BOUNDARY_BYTES = 128;
const FIXED_ORIGIN = "http://stream-asr.local";

function defaultLog(level, msg, extra) {
  const ts = new Date().toISOString();
  if (extra) {
    console.log(`${ts} ${level} ${msg} ${JSON.stringify(extra)}`);
  } else {
    console.log(`${ts} ${level} ${msg}`);
  }
}

/**
 * Parse an HTTP/WS request target against a fixed origin (never trusting client Host header).
 * Returns null for malformed or non-origin-form targets.
 */
export function parseRequestTarget(rawUrl) {
  if (typeof rawUrl !== "string" || rawUrl.length === 0) return null;
  if (!rawUrl.startsWith("/") || rawUrl.startsWith("//")) return null;
  if (/[\r\n\0]/.test(rawUrl)) return null;
  try {
    const parsed = new URL(rawUrl, FIXED_ORIGIN);
    if (parsed.origin !== FIXED_ORIGIN) return null;
    return parsed;
  } catch {
    return null;
  }
}

function isBoundaryTrailer(body, after) {
  return (
    (after + 2 <= body.length && body[after] === 0x2d && body[after + 1] === 0x2d) ||
    (after + 2 <= body.length && body[after] === 0x0d && body[after + 1] === 0x0a) ||
    (after + 1 <= body.length && body[after] === 0x0a)
  );
}

/**
 * Zero-copy, single-pass multipart/form-data parser operating directly on the upload Buffer via subarray().
 * Avoids hidden copies (`Response.formData()`) and prevents LF-only quadratic re-scans with explicit caps
 * on part count, header bytes, and non-file field bytes.
 */
export function parseMultipartFormData(
  body,
  contentType,
  {
    maxParts = MAX_MULTIPART_PARTS,
    maxHeaderBytes = MAX_MULTIPART_HEADER_BYTES,
    maxFieldBytes = MAX_MULTIPART_FIELD_BYTES,
  } = {}
) {
  const m = /;\s*boundary=(?:"([^"]+)"|([^;\s]+))/i.exec(contentType || "");
  if (!m) {
    throw new Error("Missing multipart boundary in Content-Type");
  }
  const boundary = m[1] || m[2];
  if (!boundary) {
    throw new Error("Empty multipart boundary");
  }
  if (Buffer.byteLength(boundary, "utf8") > MAX_MULTIPART_BOUNDARY_BYTES) {
    throw new Error(`Multipart boundary exceeds maximum length (${MAX_MULTIPART_BOUNDARY_BYTES} bytes)`);
  }

  const delim = Buffer.from(`--${boundary}`);

  // Single-pass search for the opening boundary (at start of body or after a preamble newline).
  let pos = -1;
  let openSearch = 0;
  while (openSearch <= body.length - delim.length) {
    const idx = body.indexOf(delim, openSearch);
    if (idx < 0) break;
    const atLineStart = idx === 0 || body[idx - 1] === 0x0a;
    if (atLineStart && isBoundaryTrailer(body, idx + delim.length)) {
      pos = idx;
      break;
    }
    openSearch = idx + 1;
  }
  if (pos < 0) {
    throw new Error("Multipart boundary not found in body");
  }

  const fields = new Map();
  let file = null;
  let partCount = 0;

  while (pos >= 0) {
    pos += delim.length;
    if (pos + 2 <= body.length && body[pos] === 0x2d && body[pos + 1] === 0x2d) {
      // Closing `--boundary--`
      break;
    }

    if (pos + 2 <= body.length && body[pos] === 0x0d && body[pos + 1] === 0x0a) {
      pos += 2;
    } else if (pos + 1 <= body.length && body[pos] === 0x0a) {
      pos += 1;
    } else {
      throw new Error("Malformed multipart boundary delimiter");
    }

    partCount++;
    if (partCount > maxParts) {
      throw new Error(`Too many multipart parts (max ${maxParts})`);
    }

    // Bounded single-pass scan for header terminator (\r\n\r\n or \n\n) within maxHeaderBytes.
    const headerSearchEnd = Math.min(body.length, pos + maxHeaderBytes + 4);
    let sepIdx = -1;
    let sepLen = 0;
    let scan = pos;
    while (scan < headerSearchEnd) {
      const nl = body.indexOf(0x0a, scan);
      if (nl < 0 || nl >= headerSearchEnd) break;
      if (nl >= pos + 3 && body[nl - 1] === 0x0d && body[nl - 2] === 0x0a && body[nl - 3] === 0x0d) {
        sepIdx = nl - 3;
        sepLen = 4;
        break;
      }
      if (nl >= pos + 1 && body[nl - 1] === 0x0a) {
        sepIdx = nl - 1;
        sepLen = 2;
        break;
      }
      scan = nl + 1;
    }
    if (sepIdx < 0 || sepIdx - pos > maxHeaderBytes) {
      throw new Error(`Malformed multipart part headers or header exceeds ${maxHeaderBytes} bytes`);
    }

    const headerText = body.subarray(pos, sepIdx).toString("utf8");
    const partStart = sepIdx + sepLen;

    // Single-pass scan for next `\r\n--boundary` or `\n--boundary` (no CRLF->LF full-buffer re-scan).
    let searchFrom = partStart;
    let partEnd = -1;
    let nextDelimStart = -1;
    while (searchFrom <= body.length - delim.length) {
      const idx = body.indexOf(delim, searchFrom);
      if (idx < 0) break;
      if (idx >= partStart + 2 && body[idx - 2] === 0x0d && body[idx - 1] === 0x0a) {
        if (isBoundaryTrailer(body, idx + delim.length)) {
          partEnd = idx - 2;
          nextDelimStart = idx;
          break;
        }
      } else if (idx >= partStart + 1 && body[idx - 1] === 0x0a) {
        if (isBoundaryTrailer(body, idx + delim.length)) {
          partEnd = idx - 1;
          nextDelimStart = idx;
          break;
        }
      }
      searchFrom = idx + 1;
    }
    if (partEnd < 0) {
      throw new Error("Unterminated multipart part");
    }

    const partData = body.subarray(partStart, partEnd);

    let dispLine = "";
    for (const line of headerText.split(/\r?\n/)) {
      if (/^content-disposition\s*:/i.test(line)) {
        dispLine = line;
        break;
      }
    }
    const nameMatch = /\bname="([^"]*)"/i.exec(dispLine);
    if (nameMatch) {
      const name = nameMatch[1];
      const hasFilename = /\bfilename="[^"]*"/i.test(dispLine);
      if (name === "file" && hasFilename) {
        file = partData;
      } else if (name === "file" && !file && partData.length > 0 && /\bcontent-type\s*:/i.test(headerText)) {
        file = partData;
      } else {
        if (partData.length > maxFieldBytes) {
          throw new Error(`Multipart field '${name}' exceeds maximum size (${maxFieldBytes} bytes)`);
        }
        fields.set(name, partData.toString("utf8"));
      }
    }

    pos = nextDelimStart;
  }

  return { fields, file };
}

function sendJson(res, status, obj, extraHeaders = null) {
  if (res.writableEnded || res.destroyed) return;
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": Buffer.byteLength(body),
    ...(extraHeaders || {}),
  });
  res.end(body);
}

function sendJsonAndClose(req, res, status, obj, extraHeaders = null) {
  if (res.writableEnded || res.destroyed) return;
  try {
    req.pause();
  } catch {
    // ignore
  }
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": Buffer.byteLength(body),
    connection: "close",
    ...(extraHeaders || {}),
  });
  res.end(body, () => {
    // Allow TCP flush before closing the upload stream so clients reliably receive 413/503.
    setImmediate(() => {
      try {
        req.socket?.end();
      } catch {
        // ignore
      }
    });
  });
}

function readBody(req, { maxBytes, contentLength = null, byteBudget, timeoutMs, signal }) {
  return new Promise((resolve, reject) => {
    let fixedBuf = null;
    let fixedOffset = 0;
    const chunks = [];
    let total = 0;
    let reserved = 0;
    let settled = false;

    const cleanup = () => {
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      req.off("data", onData);
      req.off("end", onEnd);
      req.off("error", onError);
      if (signal) signal.removeEventListener("abort", onAbort);
    };

    const fail = (err, pauseReq = false) => {
      if (settled) return;
      settled = true;
      cleanup();
      fixedBuf = null;
      chunks.length = 0;
      if (reserved > 0) {
        byteBudget.release(reserved);
        reserved = 0;
      }
      if (pauseReq) {
        try {
          req.pause();
        } catch {
          // ignore
        }
      }
      reject(err);
    };

    const onAbort = () => {
      fail(new EngineAbortedError("Client disconnected during upload"), true);
    };

    // Pre-reserve and pre-allocate a single buffer when Content-Length is known (zero Buffer.concat copy).
    if (contentLength !== null && contentLength > 0) {
      if (!byteBudget.tryReserve(contentLength)) {
        reject(
          Object.assign(new Error("Server upload buffer limit exceeded"), { status: 503, closeConnection: true })
        );
        return;
      }
      reserved = contentLength;
      fixedBuf = Buffer.allocUnsafe(contentLength);
    }

    const onData = (chunk) => {
      if (settled) return;
      total += chunk.length;
      if (total > maxBytes) {
        fail(Object.assign(new Error("request body too large"), { status: 413, closeConnection: true }), true);
        return;
      }
      if (fixedBuf !== null) {
        if (total > fixedBuf.length) {
          fail(Object.assign(new Error("Request body exceeded Content-Length"), { status: 400, closeConnection: true }), true);
          return;
        }
        chunk.copy(fixedBuf, fixedOffset);
        fixedOffset += chunk.length;
        return;
      }
      if (!byteBudget.tryReserve(chunk.length)) {
        fail(
          Object.assign(new Error("Server upload buffer limit exceeded"), { status: 503, closeConnection: true }),
          true
        );
        return;
      }
      reserved += chunk.length;
      chunks.push(chunk);
    };

    const onEnd = () => {
      if (settled) return;
      settled = true;
      cleanup();
      if (fixedBuf !== null) {
        const body = fixedOffset === fixedBuf.length ? fixedBuf : fixedBuf.subarray(0, fixedOffset);
        resolve({ body, reservedBytes: reserved });
        return;
      }
      if (chunks.length === 0) {
        resolve({ body: Buffer.alloc(0), reservedBytes: 0 });
        return;
      }
      if (chunks.length === 1) {
        const single = chunks[0];
        chunks.length = 0;
        resolve({ body: single, reservedBytes: reserved });
        return;
      }
      // Reserve for Buffer.concat copy BEFORE allocating, then drop chunks and release their charge.
      if (!byteBudget.tryReserve(total)) {
        chunks.length = 0;
        byteBudget.release(reserved);
        reserved = 0;
        reject(
          Object.assign(new Error("Server upload buffer limit exceeded"), { status: 503, closeConnection: true })
        );
        return;
      }
      const body = Buffer.concat(chunks, total);
      chunks.length = 0;
      byteBudget.release(reserved);
      reserved = total;
      resolve({ body, reservedBytes: reserved });
    };

    const onError = (err) => {
      fail(Object.assign(new Error(err?.message || "Upload read error"), { status: 400 }), false);
    };

    let timer = null;
    if (timeoutMs > 0) {
      timer = setTimeout(() => {
        fail(Object.assign(new Error("Upload timed out"), { status: 408, closeConnection: true }), true);
      }, timeoutMs);
      timer.unref?.();
    }

    if (signal) {
      if (signal.aborted) {
        onAbort();
        return;
      }
      signal.addEventListener("abort", onAbort, { once: true });
    }

    req.on("data", onData);
    req.on("end", onEnd);
    req.on("error", onError);
  });
}

export function parseVocabularyField(raw) {
  if (typeof raw !== "string" || !raw.trim()) return undefined;
  const trimmed = raw.trim();
  const maxRawBytes = MAX_VOCABULARY_BYTES * 2;
  if (Buffer.byteLength(trimmed, "utf8") > maxRawBytes) {
    throw new ValidationError(
      "invalid_vocabulary",
      `vocabulary/hotwords exceeds maximum of ${MAX_VOCABULARY_BYTES} bytes`
    );
  }
  if (trimmed.startsWith("[")) {
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) {
        const terms = parsed.map((v) => String(v));
        return normalizeVocabulary(terms, undefined, {
          maxItems: MAX_VOCABULARY_ITEMS,
          maxBytes: MAX_VOCABULARY_BYTES,
        });
      }
    } catch (err) {
      if (err instanceof ValidationError) throw err;
      // Fall through to comma-separated parsing.
    }
  }
  const terms = trimmed.split(",");
  return normalizeVocabulary(terms, undefined, {
    maxItems: MAX_VOCABULARY_ITEMS,
    maxBytes: MAX_VOCABULARY_BYTES,
  });
}

export function createServerApp(options = {}) {
  const log = options.log ?? defaultLog;
  const config = options.config ?? loadConfigFromEnv();
  const engine =
    options.engine ??
    new AsrEngine(config, {
      workerPath: options.workerPath,
      workerEnv: options.workerEnv,
      log,
    });

  const maxHttpBodyBytes =
    options.maxHttpBodyBytes ??
    Number.parseInt(process.env.STREAM_ASR_MAX_UPLOAD_MB || "100", 10) * 1024 * 1024;
  const maxConcurrentHttpUploads =
    options.maxConcurrentHttpUploads ??
    Number.parseInt(process.env.STREAM_ASR_MAX_CONCURRENT_UPLOADS || "4", 10);
  const httpUploadTimeoutMs =
    options.httpUploadTimeoutMs ??
    Number.parseInt(process.env.STREAM_ASR_HTTP_UPLOAD_TIMEOUT_MS || "30000", 10);
  const maxWsConnections =
    options.maxWsConnections ??
    Number.parseInt(process.env.STREAM_ASR_MAX_WS_CONNECTIONS || "16", 10);
  const maxWsBufferedAmount =
    options.maxWsBufferedAmount ??
    Number.parseInt(process.env.STREAM_ASR_MAX_WS_BUFFERED_BYTES || String(1024 * 1024), 10);
  const maxDecodedSeconds =
    options.maxDecodedSeconds ?? DEFAULT_MAX_DECODED_SECONDS;
  const decoderLimiter =
    options.decoderLimiter ??
    new ConcurrencyLimiter(
      options.maxConcurrentDecoders ?? DEFAULT_MAX_CONCURRENT_DECODERS
    );

  const uploadLimiter = new ConcurrencyLimiter(maxConcurrentHttpUploads);
  let activeWsConnections = 0;
  let nextConnSeq = 0;

  async function handleHttpTranscription(req, res) {
    const contentType = req.headers["content-type"] || "";
    if (!contentType.toLowerCase().includes("multipart/form-data")) {
      sendJsonAndClose(req, res, 400, {
        error: { message: "Expected multipart/form-data", type: "invalid_request_error" },
      });
      return;
    }

    // Reject oversize Content-Length up front before reading or reserving slots.
    let parsedContentLength = null;
    const rawContentLength = req.headers["content-length"];
    if (rawContentLength !== undefined) {
      const cl = Number(rawContentLength);
      if (!Number.isInteger(cl) || cl < 0) {
        sendJsonAndClose(req, res, 400, {
          error: { message: "Invalid Content-Length header", type: "invalid_request_error" },
        });
        return;
      }
      if (cl > maxHttpBodyBytes) {
        sendJsonAndClose(req, res, 413, {
          error: { message: "request body too large", type: "invalid_request_error" },
        });
        return;
      }
      if (engine.bufferedBytes + cl > engine.byteBudget.maxBytes) {
        sendJsonAndClose(
          req,
          res,
          503,
          { error: { message: "Server buffer limit exceeded; retry later", type: "server_busy" } },
          { "retry-after": "1" }
        );
        return;
      }
      parsedContentLength = cl;
    }

    // Reject before buffering if engine is unhealthy or queue is already full.
    if (!engine.healthy) {
      sendJsonAndClose(
        req,
        res,
        503,
        { error: { message: engine.lastError || `Inference engine is ${engine.state}`, type: "server_error" } },
        { "retry-after": "2" }
      );
      return;
    }
    if (!engine.canAcceptWork()) {
      sendJsonAndClose(
        req,
        res,
        503,
        { error: { message: "Server queue is full; retry later", type: "server_busy" } },
        { "retry-after": "1" }
      );
      return;
    }

    if (!uploadLimiter.tryAcquire()) {
      sendJsonAndClose(
        req,
        res,
        503,
        { error: { message: "Too many concurrent uploads; retry later", type: "server_busy" } },
        { "retry-after": "1" }
      );
      return;
    }

    const abortController = new AbortController();
    const onDisconnect = () => {
      if (!res.writableEnded) {
        abortController.abort();
      }
    };
    res.once("close", onDisconnect);
    req.once("aborted", onDisconnect);

    let reservedBodyBytes = 0;
    let reservedDecodedBytes = 0;
    let body = null;
    let parsedForm = null;
    let fileBuf = null;
    let decoded = null;

    try {
      try {
        const readRes = await readBody(req, {
          maxBytes: maxHttpBodyBytes,
          contentLength: parsedContentLength,
          byteBudget: engine.byteBudget,
          timeoutMs: httpUploadTimeoutMs,
          signal: abortController.signal,
        });
        body = readRes.body;
        reservedBodyBytes = readRes.reservedBytes;
      } catch (err) {
        if (abortController.signal.aborted || res.writableEnded || res.destroyed) return;
        const status = err.status || 400;
        if (err.closeConnection || status === 413 || status === 408 || status === 503) {
          sendJsonAndClose(req, res, status, {
            error: { message: err.message, type: status === 503 ? "server_busy" : "invalid_request_error" },
          });
        } else {
          sendJson(res, status, { error: { message: err.message, type: "invalid_request_error" } });
        }
        return;
      }

      if (abortController.signal.aborted) return;

      try {
        parsedForm = parseMultipartFormData(body, contentType);
      } catch (err) {
        sendJson(res, 400, {
          error: { message: `Invalid multipart body: ${err.message}`, type: "invalid_request_error" },
        });
        return;
      }

      fileBuf = parsedForm.file;
      if (!fileBuf) {
        sendJson(res, 400, {
          error: { message: "Missing required multipart field 'file'", type: "invalid_request_error" },
        });
        return;
      }

      const responseFormat = parsedForm.fields.get("response_format") || "json";
      let vocabulary;
      try {
        vocabulary = parseVocabularyField(
          parsedForm.fields.get("vocabulary") || parsedForm.fields.get("hotwords")
        );
      } catch (err) {
        sendJson(res, 400, {
          error: { message: err.message, type: "invalid_request_error" },
        });
        return;
      }
      parsedForm = null;

      if (abortController.signal.aborted) return;

      try {
        // Decoder reserves output Float32Array in engine.byteBudget BEFORE allocating.
        decoded = await decodeAudioBuffer(fileBuf, {
          maxDurationSec: maxDecodedSeconds,
          signal: abortController.signal,
          limiter: decoderLimiter,
          byteBudget: engine.byteBudget,
        });
        reservedDecodedBytes = decoded.reservedBytes || 0;
      } catch (err) {
        if (abortController.signal.aborted || err instanceof AudioAbortedError) return;
        if (err instanceof AudioBusyError) {
          sendJson(res, 503, { error: { message: err.message, type: "server_busy" } }, { "retry-after": "1" });
          return;
        }
        const status = err instanceof AudioDecodeError ? 400 : 500;
        sendJson(res, status, { error: { message: err.message, type: "invalid_request_error" } });
        return;
      } finally {
        // Drop raw upload body references now that decode has completed (or failed) and release upload budget.
        body = null;
        fileBuf = null;
        if (reservedBodyBytes > 0) {
          engine.byteBudget.release(reservedBodyBytes);
          reservedBodyBytes = 0;
        }
      }

      if (abortController.signal.aborted) return;

      const timestamps = responseFormat === "verbose_json" ? "word" : "none";
      const started = performance.now();
      let result;
      try {
        // Hold reservedDecodedBytes through runOffline IPC completion (released in finally below).
        result = await engine.runOffline(decoded.samples, {
          vocabulary,
          timestamps,
          signal: abortController.signal,
        });
      } catch (err) {
        if (abortController.signal.aborted || res.writableEnded || res.destroyed) return;
        if (err instanceof EngineTimeoutError) {
          sendJson(res, 504, { error: { message: err.message, type: err.code } });
          return;
        }
        if (err instanceof EngineBusyError || err instanceof EngineUnhealthyError) {
          sendJson(res, 503, { error: { message: err.message, type: err.code } }, { "retry-after": "1" });
          return;
        }
        if (err instanceof EngineAbortedError) {
          sendJson(res, 503, { error: { message: err.message, type: err.code } });
          return;
        }
        log("ERROR", "HTTP transcription failed", { error: err.message });
        sendJson(res, 500, { error: { message: err.message, type: "server_error" } });
        return;
      }

      if (abortController.signal.aborted || res.writableEnded || res.destroyed) return;

      const elapsedMs = Math.round(performance.now() - started);
      log("INFO", "http transcription", {
        audio_s: Number(decoded.durationSec.toFixed(2)),
        ms: elapsedMs,
        chars: result.text.length,
        format: responseFormat,
      });

      if (responseFormat === "text") {
        res.writeHead(200, {
          "content-type": "text/plain; charset=utf-8",
          "content-length": Buffer.byteLength(result.text),
        });
        res.end(result.text);
        return;
      }

      if (responseFormat === "verbose_json") {
        sendJson(res, 200, {
          task: "transcribe",
          language: "en",
          duration: Number(decoded.durationSec.toFixed(3)),
          text: result.text,
          words: result.words.map((w) => ({
            word: w.text,
            start: Number((w.t0Ms / 1000).toFixed(3)),
            end: Number((w.t1Ms / 1000).toFixed(3)),
          })),
        });
        return;
      }

      sendJson(res, 200, { text: result.text });
    } finally {
      res.off("close", onDisconnect);
      req.off("aborted", onDisconnect);
      // Drop buffer references before releasing ByteBudget charges.
      parsedForm = null;
      fileBuf = null;
      body = null;
      decoded = null;
      if (reservedBodyBytes > 0) engine.byteBudget.release(reservedBodyBytes);
      if (reservedDecodedBytes > 0) engine.byteBudget.release(reservedDecodedBytes);
      uploadLimiter.release();
    }
  }

  const server = http.createServer(async (req, res) => {
    try {
      const url = parseRequestTarget(req.url);
      if (!url) {
        sendJsonAndClose(req, res, 400, {
          error: { message: "Invalid request target", type: "invalid_request_error" },
        });
        return;
      }

      if (req.method === "GET" && url.pathname === "/health") {
        const ok = engine.healthy;
        const payload = {
          ok,
          protocol_version: PROTOCOL_VERSION,
          state: engine.state,
          model: config.modelId,
          backend: engine.model?.backend || config.backend,
          device: engine.deviceInfo?.description || "unknown",
          supports_streaming: Boolean(engine.capabilities?.supportsStreaming),
          supports_vocabulary: engine.supportsVocabulary,
          active_connections: activeWsConnections,
          active_uploads: uploadLimiter.active,
          active_decoders: decoderLimiter.active,
          buffered_bytes: engine.bufferedBytes,
          busy: engine.busy,
          queue_depth: engine.queueDepth,
          defaults: {
            left_ms: config.defaults.leftMs,
            chunk_ms: config.defaults.chunkMs,
            right_ms: config.defaults.rightMs,
            final_mode: config.defaults.finalMode,
            hybrid_max_ms: config.defaults.hybridMaxMs,
          },
        };
        if (!ok && engine.lastError) {
          payload.error = engine.lastError;
        }
        sendJson(res, ok ? 200 : 503, payload);
        return;
      }

      if (req.method === "GET" && url.pathname === "/v1/models") {
        sendJson(res, 200, {
          object: "list",
          data: [
            {
              id: config.modelId,
              object: "model",
              owned_by: "nvidia",
            },
          ],
        });
        return;
      }

      if (req.method === "POST" && url.pathname === "/v1/audio/transcriptions") {
        await handleHttpTranscription(req, res);
        return;
      }

      sendJson(res, 404, { error: { message: "Not found", type: "invalid_request_error" } });
    } catch (err) {
      log("ERROR", "unhandled HTTP error", { error: err?.stack || String(err) });
      if (!res.headersSent && !res.writableEnded) {
        sendJson(res, 500, { error: { message: "Internal server error", type: "server_error" } });
      }
    }
  });

  const wss = new WebSocketServer({ noServer: true, maxPayload: 16 * 1024 * 1024 });

  server.on("upgrade", (req, socket, head) => {
    try {
      const url = parseRequestTarget(req.url);
      if (!url) {
        socket.write("HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        socket.destroy();
        return;
      }
      if (url.pathname !== "/v1/stream" && url.pathname !== "/") {
        socket.write("HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        socket.destroy();
        return;
      }
      if (activeWsConnections >= maxWsConnections) {
        socket.write("HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        socket.destroy();
        return;
      }
      wss.handleUpgrade(req, socket, head, (ws) => {
        wss.emit("connection", ws, req);
      });
    } catch (err) {
      log("WARN", "upgrade failed", { error: err?.message || String(err) });
      try {
        socket.write("HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
        socket.destroy();
      } catch {
        // ignore
      }
    }
  });

  wss.on("connection", (ws, req) => {
    activeWsConnections++;
    const connId = `${++nextConnSeq}-${crypto.randomBytes(4).toString("hex")}`;
    let nextUtteranceSeq = 0;
    const remote = req.socket.remoteAddress || "unknown";
    log("INFO", "ws connected", { connId, remote, active: activeWsConnections });

    let utterance = null;
    let pcmDecoder = null;
    let closed = false;
    let inputStopped = false;
    let requireExplicitStart = false;

    const cleanup = () => {
      const active = utterance;
      utterance = null;
      pcmDecoder = null;
      if (active && !active.finished) {
        active.cancel();
      }
    };

    const stopAndClose = (code, reason) => {
      inputStopped = true;
      cleanup();
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        try {
          ws.close(code, reason);
        } catch {
          try {
            ws.terminate();
          } catch {
            // ignore
          }
        }
      }
    };

    const wsSend = (obj, { droppable = false } = {}) => {
      if (closed || inputStopped || ws.readyState !== WebSocket.OPEN) return false;
      const payload = JSON.stringify(obj);
      const payloadBytes = Buffer.byteLength(payload);
      if (ws.bufferedAmount + payloadBytes > maxWsBufferedAmount) {
        if (droppable) return false;
        log("WARN", "ws outgoing buffer exceeded; closing slow client", {
          connId,
          bufferedAmount: ws.bufferedAmount,
          payloadBytes,
          limit: maxWsBufferedAmount,
        });
        stopAndClose(1008, "send buffer exceeded");
        return false;
      }
      try {
        ws.send(payload);
        return true;
      } catch (err) {
        log("WARN", "ws send failed; closing connection", { connId, error: err?.message || String(err) });
        stopAndClose(1011, "send failed");
        return false;
      }
    };

    const startUtterance = (rawOpts) => {
      // Validate parameters and admission BEFORE cancelling an active utterance so a malformed
      // or rejected `start` (e.g. server_busy / engine_unhealthy) leaves the active utterance untouched.
      const nextParams = validateStreamParams(rawOpts || {}, config.defaults);

      if (engine._disposed || engine.state === "wedged" || engine.state === "idle") {
        throw new EngineUnhealthyError(engine.lastError || `Inference engine is unavailable (${engine.state})`);
      }
      const freeingQueuedSlot = Boolean(utterance && !utterance.finished && utterance.inQueue);
      if (!engine.canAcceptWork({ freeingQueuedSlot })) {
        throw new EngineBusyError(`Server queue is full (max ${engine.config.maxQueueDepth} queued jobs)`);
      }

      if (utterance && !utterance.finished) {
        const prev = utterance;
        utterance = null;
        pcmDecoder = null;
        prev.cancel(); // Synchronously emits scoped `cancelled` before `ready` for the new utterance.
        if (inputStopped) return false;
      }

      const utteranceId = `${connId}-${++nextUtteranceSeq}`;
      const decoder = new PcmStreamDecoder(nextParams.channels, nextParams.sampleRate);

      let utt = null;
      utt = engine.createUtterance(nextParams, {
        id: utteranceId,
        onPartial: (ev) => {
          if (utterance !== utt || inputStopped) return;
          wsSend({ type: "partial", utterance_id: utteranceId, ...ev }, { droppable: true });
        },
        onFinal: (ev) => {
          if (utterance === utt) {
            utterance = null;
            pcmDecoder = null;
          }
          log("INFO", "ws final", {
            connId,
            utteranceId,
            audio_ms: ev.audio_ms,
            finalize_ms: ev.finalize_ms,
            mode: ev.final_mode,
            chars: ev.text.length,
          });
          wsSend({ type: "final", utterance_id: utteranceId, ...ev });
        },
        onCancelled: () => {
          if (utterance === utt) {
            utterance = null;
            pcmDecoder = null;
          }
          wsSend({ type: "cancelled", utterance_id: utteranceId });
        },
        onError: (code, message) => {
          if (utterance === utt) {
            utterance = null;
            pcmDecoder = null;
          }
          // After a terminal error, leftover audio must never implicitly start a new utterance.
          requireExplicitStart = true;
          log("ERROR", "ws utterance error", { connId, utteranceId, code, message });
          wsSend({ type: "error", utterance_id: utteranceId, terminal: true, code, message });
        },
      });

      utterance = utt;
      pcmDecoder = decoder;
      requireExplicitStart = false;

      return wsSend({
        type: "ready",
        protocol_version: PROTOCOL_VERSION,
        utterance_id: utteranceId,
        model: config.modelId,
        backend: engine.model?.backend || config.backend,
        sample_rate: nextParams.sampleRate,
        left_ms: nextParams.leftMs,
        chunk_ms: nextParams.chunkMs,
        right_ms: nextParams.rightMs,
        final_mode: nextParams.finalMode,
        queued: utt.queued,
      });
    };

    ws.on("message", (data, isBinary) => {
      if (closed || inputStopped) return;
      try {
        if (isBinary) {
          if (!utterance || utterance.finished) {
            if (requireExplicitStart) {
              // Drop leftover audio after a terminal error until the client sends a fresh `start`.
              return;
            }
            let started = false;
            try {
              started = startUtterance({});
            } catch (err) {
              requireExplicitStart = true;
              const code =
                err instanceof ValidationError || err instanceof EngineBusyError || err instanceof EngineUnhealthyError
                  ? err.code
                  : "start_error";
              wsSend({ type: "error", terminal: false, code, message: err.message });
              return;
            }
            if (!started) return;
          }

          if (inputStopped || !utterance || !pcmDecoder || utterance.endRequested || utterance.finished) {
            return;
          }
          const buf = Buffer.isBuffer(data) ? data : Buffer.from(data);
          if (buf.length === 0) return;
          // Reserve ByteBudget and check maxSessionSeconds BEFORE decoding PCM into Float32 blocks.
          utterance.pushPcm(buf, pcmDecoder);
          return;
        }

        let msg;
        try {
          msg = JSON.parse(data.toString("utf8"));
        } catch {
          wsSend({
            type: "error",
            terminal: false,
            code: "invalid_json",
            message: "Control messages must be valid JSON",
          });
          return;
        }

        if (!msg || typeof msg.type !== "string") {
          wsSend({
            type: "error",
            terminal: false,
            code: "invalid_message",
            message: "Control message must include a string 'type'",
          });
          return;
        }

        switch (msg.type) {
          case "start":
            try {
              startUtterance(msg);
            } catch (err) {
              if (!utterance || utterance.finished) {
                requireExplicitStart = true;
              }
              const code =
                err instanceof ValidationError || err instanceof EngineBusyError || err instanceof EngineUnhealthyError
                  ? err.code
                  : "start_error";
              wsSend({ type: "error", terminal: false, code, message: err.message });
            }
            break;
          case "end":
            if (msg.utterance_id !== undefined && (typeof msg.utterance_id !== "string" || msg.utterance_id.length === 0)) {
              wsSend({
                type: "error",
                terminal: false,
                code: "invalid_message",
                message: "utterance_id must be a non-empty string",
              });
              break;
            }
            // Duplicate, late, idle, or mismatched `end` is a harmless no-op (never fabricates unscoped `final`).
            if (!utterance || utterance.finished || utterance.endRequested) {
              break;
            }
            if (msg.utterance_id !== undefined && msg.utterance_id !== utterance.id) {
              break;
            }
            if (pcmDecoder && utterance && !utterance.finished) {
              utterance.flushPcm(pcmDecoder);
            }
            if (utterance && !utterance.finished) {
              utterance.end();
            }
            break;
          case "cancel":
            if (msg.utterance_id !== undefined && (typeof msg.utterance_id !== "string" || msg.utterance_id.length === 0)) {
              wsSend({
                type: "error",
                terminal: false,
                code: "invalid_message",
                message: "utterance_id must be a non-empty string",
              });
              break;
            }
            // Late, idle, or mismatched `cancel` is a harmless no-op (every `cancelled` is scoped to a real utterance).
            if (!utterance || utterance.finished) {
              break;
            }
            if (msg.utterance_id !== undefined && msg.utterance_id !== utterance.id) {
              break;
            }
            {
              const active = utterance;
              utterance = null;
              pcmDecoder = null;
              active.cancel();
            }
            break;
          case "ping":
            wsSend({ type: "pong" }, { droppable: true });
            break;
          default:
            wsSend({
              type: "error",
              terminal: false,
              code: "unknown_type",
              message: `Unknown message type '${msg.type}'`,
            });
        }
      } catch (err) {
        log("ERROR", "ws message handler error; closing connection", {
          connId,
          error: err?.stack || String(err),
        });
        stopAndClose(1011, "internal error");
      }
    });

    ws.on("close", () => {
      if (closed) return;
      closed = true;
      inputStopped = true;
      activeWsConnections = Math.max(0, activeWsConnections - 1);
      cleanup();
      log("INFO", "ws closed", { connId, active: activeWsConnections });
    });

    ws.on("error", (err) => {
      log("WARN", "ws error", { connId, error: err.message });
      stopAndClose(1011, "socket error");
    });
  });

  async function close() {
    for (const client of wss.clients) {
      try {
        client.close(1001, "server shutting down");
      } catch {
        // ignore
      }
    }
    server.closeIdleConnections?.();
    await new Promise((resolve) => {
      server.close(() => resolve());
      server.closeAllConnections?.();
    });
    await engine.dispose();
  }

  return { server, wss, engine, config, close };
}

async function main() {
  const host = process.env.STREAM_ASR_HOST || "127.0.0.1";
  const port = Number.parseInt(process.env.STREAM_ASR_PORT || "8096", 10);

  const app = createServerApp();
  defaultLog("INFO", "loading model", { modelPath: app.config.modelPath, backend: app.config.backend });
  const info = await app.engine.init();
  defaultLog("INFO", "model ready", info);

  await new Promise((resolve, reject) => {
    app.server.once("error", reject);
    app.server.listen(port, host, () => resolve());
  });
  defaultLog("INFO", "listening", {
    http: `http://${host}:${port}`,
    ws: `ws://${host}:${port}/v1/stream`,
    protocol_version: PROTOCOL_VERSION,
    defaults: app.config.defaults,
  });

  let shuttingDown = false;
  const shutdown = (sig) => {
    if (shuttingDown) return;
    shuttingDown = true;
    defaultLog("INFO", "shutting down", { signal: sig });
    const forceTimer = setTimeout(() => process.exit(0), 5000);
    forceTimer.unref();
    app
      .close()
      .then(() => process.exit(0))
      .catch(() => process.exit(1));
  };

  process.on("SIGTERM", () => shutdown("SIGTERM"));
  process.on("SIGINT", () => shutdown("SIGINT"));
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((err) => {
    defaultLog("ERROR", "startup failed", { error: err?.stack || String(err) });
    process.exit(1);
  });
}
