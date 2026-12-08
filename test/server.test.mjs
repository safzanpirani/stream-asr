import assert from "node:assert/strict";
import http from "node:http";
import net from "node:net";
import path from "node:path";
import test from "node:test";
import { setTimeout as sleep } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { WebSocket } from "ws";
import { createServerApp, parseRequestTarget } from "../server/index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FAKE_WORKER = path.join(__dirname, "fake-worker.mjs");

function makeTestConfig(overrides = {}) {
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
    inferenceCallTimeoutMs: 2000,
    abortGraceMs: 200,
    initTimeoutMs: 5000,
    maxQueueDepth: 8,
    maxAggregateBufferedBytes: 16 * 1024 * 1024,
    maxRestarts: 2,
    restartWindowMs: 60000,
    ...overrides,
  };
}

function makeWav(sampleCount = 1600, sampleRate = 16000) {
  const dataSize = sampleCount * 2;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataSize, 40);
  return buf;
}

async function startTestApp(opts = {}) {
  const { config: configOverrides, ...restOpts } = opts;
  const app = createServerApp({
    workerPath: FAKE_WORKER,
    log: () => {},
    ...restOpts,
    config: makeTestConfig(configOverrides),
  });
  await app.engine.init();
  await new Promise((resolve) => app.server.listen(0, "127.0.0.1", resolve));
  const { port } = app.server.address();
  return {
    app,
    port,
    httpUrl: `http://127.0.0.1:${port}`,
    wsUrl: `ws://127.0.0.1:${port}/v1/stream`,
  };
}

function rawTcpRequest(port, rawHttp) {
  return new Promise((resolve, reject) => {
    const sock = net.createConnection({ host: "127.0.0.1", port }, () => {
      sock.write(rawHttp);
    });
    const chunks = [];
    sock.on("data", (c) => chunks.push(c));
    sock.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    sock.on("close", () => resolve(Buffer.concat(chunks).toString("utf8")));
    sock.on("error", reject);
  });
}

function connectWs(url) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket(url);
    const messages = [];
    const waiters = [];
    ws.on("message", (d) => {
      const msg = JSON.parse(d.toString("utf8"));
      if (waiters.length > 0) {
        waiters.shift()(msg);
      } else {
        messages.push(msg);
      }
    });
    const nextMsg = (timeoutMs = 3000) => {
      if (messages.length > 0) return Promise.resolve(messages.shift());
      return new Promise((res, rej) => {
        const t = setTimeout(() => rej(new Error("timed out waiting for ws message")), timeoutMs);
        waiters.push((m) => {
          clearTimeout(t);
          res(m);
        });
      });
    };
    ws.once("open", () => resolve({ ws, nextMsg, messages }));
    ws.once("error", reject);
  });
}

test("Finding #1: bad Host headers and bad request targets never crash HTTP or WS upgrade", async () => {
  assert.equal(parseRequestTarget("/health")?.pathname, "/health");
  assert.equal(parseRequestTarget("//evil.com/health"), null);
  assert.equal(parseRequestTarget("http://evil.com/health"), null);
  assert.equal(parseRequestTarget("bad-target"), null);

  const { app, port, httpUrl } = await startTestApp();
  try {
    // Malformed Host header on HTTP request -> succeeds cleanly because fixed origin is used!
    const badHostHttp = await rawTcpRequest(
      port,
      "GET /health HTTP/1.1\r\nHost: bad host:99999\r\nConnection: close\r\n\r\n"
    );
    assert.match(badHostHttp, /^HTTP\/1\.1 200 OK/);

    // Protocol-relative target on HTTP -> 400 Bad Request
    const badTargetHttp = await rawTcpRequest(
      port,
      "GET //evil.com/health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
    );
    assert.match(badTargetHttp, /^HTTP\/1\.1 400 Bad Request/);

    // Malformed Host header on WebSocket upgrade -> upgrades cleanly (101) without throwing!
    const key = Buffer.from("0123456789abcdef").toString("base64");
    const badHostUpgrade = await new Promise((resolve, reject) => {
      const sock = net.createConnection({ host: "127.0.0.1", port }, () => {
        sock.write(
          `GET /v1/stream HTTP/1.1\r\nHost: [invalid host\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`
        );
      });
      sock.once("data", (chunk) => {
        const resp = chunk.toString("utf8");
        sock.destroy();
        resolve(resp);
      });
      sock.once("error", reject);
    });
    assert.match(badHostUpgrade, /^HTTP\/1\.1 101 Switching Protocols/);

    // Bad target on WebSocket upgrade -> 400 Bad Request, server stays alive
    const badTargetUpgrade = await rawTcpRequest(
      port,
      `GET //evil.com/v1/stream HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${key}\r\nSec-WebSocket-Version: 13\r\n\r\n`
    );
    assert.match(badTargetUpgrade, /^HTTP\/1\.1 400 Bad Request/);

    // Server is still alive and healthy.
    const health = await fetch(`${httpUrl}/health`);
    assert.equal(health.status, 200);
  } finally {
    await app.close();
  }
});

test("Finding #2 & #6: sub-sample binary frames do not refresh idle; start-restart does not clear next utterance timer", async () => {
  const { app, wsUrl } = await startTestApp({
    config: { idleTimeoutMs: 180, maxLeaseMs: 5000 },
  });
  try {
    // 1. Send 1-byte binary frames every 40ms (never completing a 2-byte sample -> 0 accepted samples)
    //    Wait: 1 byte + 1 byte = 2 bytes = 1 sample! To send 0-sample frames, send 0-byte frames,
    //    OR send 1 byte once and then 0-byte frames, OR 2-channel 1-byte frames!
    //    Wait: let's test BOTH 0-byte frames AND a 1-byte frame followed by 0-byte frames (no full sample ever!).
    const c1 = await connectWs(wsUrl);
    c1.ws.send(JSON.stringify({ type: "start", channels: 2, sample_rate: 16000 }));
    const ready1 = await c1.nextMsg();
    assert.equal(ready1.type, "ready");

    // Stereo PCM16 frame is 4 bytes. Sending a single 1-byte frame + repeated 0-byte frames yields 0 full samples!
    c1.ws.send(Buffer.alloc(1));
    const pingJunk = setInterval(() => {
      if (c1.ws.readyState === WebSocket.OPEN) {
        c1.ws.send(Buffer.alloc(0));
      }
    }, 40);

    const err1 = await c1.nextMsg(1000);
    clearInterval(pingJunk);
    assert.equal(err1.type, "error");
    assert.equal(err1.code, "idle_timeout");

    // Wait 100ms to confirm NO second terminal event (like cancelled) follows idle_timeout!
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(c1.messages.length, 0);

    // 2. Restart with a second `start` while first utterance is active:
    //    first gets `cancelled` immediately, second gets `ready`, and second STILL times out at 180ms!
    c1.ws.send(JSON.stringify({ type: "start" }));
    const rA = await c1.nextMsg();
    assert.equal(rA.type, "ready");
    c1.ws.send(Buffer.alloc(640)); // accepted audio

    c1.ws.send(JSON.stringify({ type: "start" }));
    const m1 = await c1.nextMsg();
    const m2 = await c1.nextMsg();
    assert.equal(m1.type, "cancelled");
    assert.equal(m2.type, "ready");

    // Second utterance sends no audio -> MUST hit idle_timeout (stale cancelled must NOT have cleared its timer!)
    const err2 = await c1.nextMsg(1000);
    assert.equal(err2.type, "error");
    assert.equal(err2.code, "idle_timeout");
    c1.ws.close();
  } finally {
    await app.close();
  }
});

test("Finding #9: oversize Content-Length and chunked streaming uploads both reliably receive HTTP 413", async () => {
  const { app, port } = await startTestApp({
    maxHttpBodyBytes: 1024,
  });
  try {
    // 1. Oversize with explicit Content-Length -> rejected up front with 413 + Connection: close
    const res1 = await new Promise((resolve, reject) => {
      const req = http.request(
        {
          host: "127.0.0.1",
          port,
          method: "POST",
          path: "/v1/audio/transcriptions",
          headers: {
            "content-type": "multipart/form-data; boundary=----abc",
            "content-length": "5000",
          },
        },
        (res) => {
          const chunks = [];
          res.on("data", (c) => chunks.push(c));
          res.on("end", () => resolve({ status: res.statusCode, headers: res.headers, body: Buffer.concat(chunks).toString("utf8") }));
        }
      );
      req.on("error", (err) => {
        // Ignore EPIPE/ECONNRESET if server closed after flushing 413, only reject if no response arrived.
        reject(err);
      });
      req.write(Buffer.alloc(2000, 65));
      req.end();
    });
    assert.equal(res1.status, 413);
    assert.equal(res1.headers.connection, "close");
    assert.match(JSON.parse(res1.body).error.message, /too large/i);

    // 2. Oversize chunked upload (no Content-Length) -> flushed 413 + Connection: close (not dropped socket!)
    const res2 = await new Promise((resolve, reject) => {
      let gotResponse = false;
      const req = http.request(
        {
          host: "127.0.0.1",
          port,
          method: "POST",
          path: "/v1/audio/transcriptions",
          headers: {
            "content-type": "multipart/form-data; boundary=----abc",
            "transfer-encoding": "chunked",
          },
        },
        (res) => {
          gotResponse = true;
          const chunks = [];
          res.on("data", (c) => chunks.push(c));
          res.on("end", () =>
            resolve({
              status: res.statusCode,
              headers: res.headers,
              body: Buffer.concat(chunks).toString("utf8"),
            })
          );
        }
      );
      req.on("error", (err) => {
        if (!gotResponse) reject(err);
      });
      req.write(Buffer.alloc(600, 65));
      setTimeout(() => {
        if (!req.destroyed) req.write(Buffer.alloc(1000, 66));
      }, 20);
    });
    assert.equal(res2.status, 413);
    assert.equal(res2.headers.connection, "close");
    assert.match(JSON.parse(res2.body).error.message, /too large/i);
  } finally {
    await app.close();
  }
});

test("Finding #5: disconnected HTTP client aborts in-flight GPU offline work; concurrent upload & WS caps reject excess", async () => {
  const { app, port, httpUrl, wsUrl } = await startTestApp({
    maxConcurrentHttpUploads: 1,
    maxWsConnections: 1,
  });
  try {
    // 1. Start a slow HTTP transcription (__SLOW_OFFLINE__ takes 2000ms), then abort the HTTP client after 80ms.
    const wav = makeWav(1600);
    const fd = new FormData();
    fd.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav");
    fd.append("vocabulary", "__SLOW_OFFLINE__");

    const ac = new AbortController();
    const slowFetch = fetch(`${httpUrl}/v1/audio/transcriptions`, {
      method: "POST",
      body: fd,
      signal: ac.signal,
    }).catch((err) => err);

    await new Promise((r) => setTimeout(r, 80));
    assert.equal(app.engine.busy, true);
    ac.abort();
    await slowFetch;

    // Wait briefly and verify GPU lease was released promptly (far before 2000ms)!
    await new Promise((r) => setTimeout(r, 150));
    assert.equal(app.engine.busy, false);
    assert.equal(app.engine.bufferedBytes, 0);

    // 2. Concurrent HTTP upload cap (maxConcurrentHttpUploads = 1):
    //    Hold one slow streaming upload open, verify second upload gets 503 immediately.
    const stallReq = http.request({
      host: "127.0.0.1",
      port,
      method: "POST",
      path: "/v1/audio/transcriptions",
      headers: {
        "content-type": "multipart/form-data; boundary=----stall",
        "transfer-encoding": "chunked",
      },
    });
    stallReq.on("error", () => {});
    stallReq.write("------stall\r\n");
    await new Promise((r) => setTimeout(r, 40));

    const excessFd = new FormData();
    excessFd.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav");
    const excessRes = await fetch(`${httpUrl}/v1/audio/transcriptions`, {
      method: "POST",
      body: excessFd,
    });
    assert.equal(excessRes.status, 503);
    stallReq.destroy();
    await new Promise((r) => setTimeout(r, 40));

    // 3. Max WS connections cap (maxWsConnections = 1):
    const ws1 = await connectWs(wsUrl);
    await assert.rejects(() => connectWs(wsUrl), /503/);
    ws1.ws.close();
    await new Promise((r) => setTimeout(r, 40));
  } finally {
    await app.close();
  }
});

test("Finding #4: /health returns 503 when engine is wedged and fails closed", async () => {
  const { app, httpUrl } = await startTestApp({
    config: { maxRestarts: 0 },
  });
  try {
    const h1 = await fetch(`${httpUrl}/health`);
    assert.equal(h1.status, 200);
    assert.equal((await h1.json()).ok, true);

    // Trigger session recreation failure -> engine fails closed and enters wedged state.
    const wav = makeWav(1600);
    const fd = new FormData();
    fd.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav");
    fd.append("vocabulary", "__FAIL_RECREATE__");
    const rFail = await fetch(`${httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fd });
    assert.equal(rFail.status, 503);

    const h2 = await fetch(`${httpUrl}/health`);
    assert.equal(h2.status, 503);
    const body2 = await h2.json();
    assert.equal(body2.ok, false);
    assert.equal(body2.state, "wedged");
  } finally {
    await app.close();
  }
});

test("Finding #7 (end-to-end WS): 48 kHz audio streams without stretching and flushes on end", async () => {
  const { app, wsUrl } = await startTestApp();
  try {
    const c = await connectWs(wsUrl);
    // Use offline final mode so fake worker returns `offline:<exact_16khz_sample_count>`!
    c.ws.send(JSON.stringify({ type: "start", sample_rate: 48000, channels: 1, final_mode: "offline" }));
    const ready = await c.nextMsg();
    assert.equal(ready.type, "ready");
    assert.equal(ready.sample_rate, 48000);

    // Send 0.25s of 48 kHz PCM16 (12000 samples = 24000 bytes) in 100 tiny 240-byte frames (120 samples each).
    // At 16 kHz this MUST be exactly 4000 samples (250 ms), NOT stretched.
    const pcm = Buffer.alloc(24000);
    for (let off = 0; off < pcm.length; off += 240) {
      c.ws.send(pcm.subarray(off, off + 240));
    }
    c.ws.send(JSON.stringify({ type: "end" }));

    let msg;
    while (true) {
      msg = await c.nextMsg();
      if (msg.type === "final") break;
    }
    assert.equal(msg.text, "offline:4000");
    assert.equal(msg.audio_ms, 250);
    c.ws.close();
  } finally {
    await app.close();
  }
});

test("Finding #5: HTTP upload exceeding aggregate byte budget is rejected before buffering", async () => {
  const { app, httpUrl } = await startTestApp({
    config: { maxAggregateBufferedBytes: 512 },
    maxHttpBodyBytes: 1024 * 1024,
  });
  try {
    const wav = makeWav(1600); // > 3200 bytes > 512 byte aggregate budget
    const fd = new FormData();
    fd.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav");
    const res = await fetch(`${httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fd });
    assert.equal(res.status, 503);
    assert.equal(app.engine.bufferedBytes, 0);
  } finally {
    await app.close();
  }
});

test("Review-2 #1: implicit-start ready backpressure closes only that WS connection without crashing server", async () => {
  // maxWsBufferedAmount = 32 is smaller than the `ready` JSON payload (~220 bytes),
  // so `bufferedAmount (0) + payloadBytes > 32` trips immediately on the first binary frame!
  const { app, httpUrl, wsUrl } = await startTestApp({
    maxWsBufferedAmount: 32,
  });
  try {
    const c1 = await connectWs(wsUrl);
    const closedEv = new Promise((resolve) => {
      c1.ws.once("close", (code, reason) => resolve({ code, reason: reason.toString("utf8") }));
    });

    // Send binary audio triggering implicit start -> ready exceeds maxWsBufferedAmount.
    // Previously this called cleanup() (utterance = null) and crashed the parent dereferencing utterance!
    c1.ws.send(Buffer.alloc(640));
    // Also send a second binary frame immediately to verify inputStopped ignores further frames cleanly.
    c1.ws.send(Buffer.alloc(640));

    const closeInfo = await closedEv;
    assert.equal(closeInfo.code, 1008);
    assert.equal(c1.messages.length, 0);

    // Server stayed alive, healthy, and released the lease!
    const h = await fetch(`${httpUrl}/health`);
    assert.equal(h.status, 200);
    const hBody = await h.json();
    assert.equal(hBody.ok, true);
    assert.equal(hBody.busy, false);
    assert.equal(hBody.buffered_bytes, 0);
  } finally {
    await app.close();
  }
});

test("Review-2 #2: HTTP offline watchdog abort returns 504 to connected client (never hangs) and late success cannot override", async () => {
  const { app, httpUrl } = await startTestApp({
    config: { inferenceCallTimeoutMs: 80, abortGraceMs: 400 },
  });
  try {
    const wav = makeWav(1600);

    // 1. Watchdog triggers cooperative abort on slow offline run -> connected HTTP client MUST get 504!
    const fd1 = new FormData();
    fd1.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav");
    fd1.append("vocabulary", "__SLOW_OFFLINE__");
    const r1 = await fetch(`${httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fd1 });
    assert.equal(r1.status, 504);

    // 2. Watchdog triggers on late-success offline run -> connected HTTP client MUST STILL get 504!
    const fd2 = new FormData();
    fd2.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav");
    fd2.append("vocabulary", "__LATE_SUCCESS_OFFLINE__");
    const r2 = await fetch(`${httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fd2 });
    assert.equal(r2.status, 504);

    // 3. Subsequent normal HTTP transcription still succeeds on the live worker.
    const fd3 = new FormData();
    fd3.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav");
    const r3 = await fetch(`${httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fd3 });
    assert.equal(r3.status, 200);
    assert.equal((await r3.json()).text, "offline:1600");
    assert.equal(app.engine.bufferedBytes, 0);
  } finally {
    await app.close();
  }
});

test("Review-2 #5: zero-copy multipart parser and HTTP upload+decode ByteBudget enforcement", async () => {
  const { parseMultipartFormData } = await import("../server/index.mjs");
  const wav = makeWav(1600); // 3244 bytes raw WAV; decodes to 1600 float32 = 6400 bytes

  // 1. Verify parseMultipartFormData extracts file via zero-copy subarray (same backing ArrayBuffer).
  const boundary = "----testbound123";
  const body = Buffer.concat([
    Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n`),
    Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n`),
    wav,
    Buffer.from(`\r\n--${boundary}--\r\n`),
  ]);
  const parsed = parseMultipartFormData(body, `multipart/form-data; boundary=${boundary}`);
  assert.equal(parsed.fields.get("response_format"), "json");
  assert.ok(parsed.file);
  assert.equal(parsed.file.buffer, body.buffer, "multipart file slice must be zero-copy subarray of upload buffer");
  assert.equal(parsed.file.length, wav.length);

  // 2. Budget fits upload (~3.5 KB) alone, but NOT simultaneous upload (~3.5 KB) + decoded Float32 (6.4 KB) -> 503 before allocating!
  const { app, httpUrl } = await startTestApp({
    config: { maxAggregateBufferedBytes: 7000 },
    maxHttpBodyBytes: 1024 * 1024,
  });
  try {
    const fd = new FormData();
    fd.append("file", new Blob([wav], { type: "audio/wav" }), "clip.wav");
    const res = await fetch(`${httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fd });
    assert.equal(res.status, 503);
    assert.equal(app.engine.bufferedBytes, 0);
  } finally {
    await app.close();
  }
});

test("Review-2 #6: Protocol v2 versioning, utterance_id scoping, harmless duplicate/late end, error distinction, and no implicit start after terminal error", async () => {
  const { app, httpUrl, wsUrl } = await startTestApp({
    config: { idleTimeoutMs: 160, maxLeaseMs: 5000 },
  });
  try {
    const health = await (await fetch(`${httpUrl}/health`)).json();
    assert.equal(health.protocol_version, 2);

    const c = await connectWs(wsUrl);

    // 1. Late / idle `end` and `cancel` before any utterance starts MUST be harmless no-ops (no fabricated unscoped final/cancelled).
    c.ws.send(JSON.stringify({ type: "end" }));
    c.ws.send(JSON.stringify({ type: "cancel" }));
    c.ws.send(JSON.stringify({ type: "ping" }));
    const pong0 = await c.nextMsg();
    assert.deepEqual(pong0, { type: "pong" });

    // 2. Start utterance U1 -> verify protocol_version === 2 and utterance_id present on ready, partial, final.
    c.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const ready1 = await c.nextMsg();
    assert.equal(ready1.type, "ready");
    assert.equal(ready1.protocol_version, 2);
    assert.equal(typeof ready1.utterance_id, "string");
    assert.ok(ready1.utterance_id.length > 0);
    const u1 = ready1.utterance_id;

    // 3. Validation errors while U1 is active carry terminal: false and NO utterance_id, and do NOT terminate U1!
    c.ws.send("{bad json");
    const errJson = await c.nextMsg();
    assert.equal(errJson.type, "error");
    assert.equal(errJson.terminal, false);
    assert.equal(errJson.code, "invalid_json");
    assert.equal("utterance_id" in errJson, false);

    c.ws.send(JSON.stringify({ type: "start", chunk_ms: 999 }));
    const errGeom = await c.nextMsg();
    assert.equal(errGeom.type, "error");
    assert.equal(errGeom.terminal, false);
    assert.equal(errGeom.code, "invalid_geometry");
    assert.equal("utterance_id" in errGeom, false);

    // U1 is still alive: send audio -> scoped partial; send end twice -> only ONE scoped final!
    c.ws.send(Buffer.alloc(640));
    const partial1 = await c.nextMsg();
    assert.equal(partial1.type, "partial");
    assert.equal(partial1.utterance_id, u1);

    c.ws.send(JSON.stringify({ type: "end", utterance_id: u1 }));
    c.ws.send(JSON.stringify({ type: "end", utterance_id: u1 }));
    c.ws.send(JSON.stringify({ type: "end" }));
    const final1 = await c.nextMsg();
    assert.equal(final1.type, "final");
    assert.equal(final1.utterance_id, u1);

    // Send another late `end` after final + ping -> ONLY pong arrives (no fabricated final).
    c.ws.send(JSON.stringify({ type: "end" }));
    c.ws.send(JSON.stringify({ type: "ping" }));
    const pong1 = await c.nextMsg();
    assert.deepEqual(pong1, { type: "pong" });

    // 4. Start utterance U2 and let it hit terminal error (idle_timeout).
    c.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const ready2 = await c.nextMsg();
    assert.equal(ready2.type, "ready");
    const u2 = ready2.utterance_id;
    assert.notEqual(u2, u1);

    const errTerm = await c.nextMsg(1000);
    assert.equal(errTerm.type, "error");
    assert.equal(errTerm.terminal, true);
    assert.equal(errTerm.utterance_id, u2);
    assert.equal(errTerm.code, "idle_timeout");

    // 5. Leftover binary audio after terminal error MUST NEVER implicitly start a new utterance!
    c.ws.send(Buffer.alloc(640));
    c.ws.send(Buffer.alloc(640));
    c.ws.send(JSON.stringify({ type: "ping" }));
    const pong2 = await c.nextMsg();
    assert.deepEqual(pong2, { type: "pong" });
    // Wait briefly for U2's async stream_reset cleanup in finally, then confirm no utterance holds the lease.
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(app.engine.busy, false);
    assert.equal(app.engine.queueDepth, 0);

    // 6. Fresh explicit `start` recovers the connection and starts U3; stale `end`/`cancel` with U2's id is ignored.
    c.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const ready3 = await c.nextMsg();
    assert.equal(ready3.type, "ready");
    const u3 = ready3.utterance_id;
    assert.notEqual(u3, u2);

    // Mismatched utterance_id on cancel/end does NOT cancel U3.
    c.ws.send(JSON.stringify({ type: "cancel", utterance_id: u2 }));
    c.ws.send(JSON.stringify({ type: "end", utterance_id: u2 }));
    c.ws.send(Buffer.alloc(640));
    const partial3 = await c.nextMsg();
    assert.equal(partial3.type, "partial");
    assert.equal(partial3.utterance_id, u3);

    // Matching cancel emits scoped `cancelled`.
    c.ws.send(JSON.stringify({ type: "cancel", utterance_id: u3 }));
    const cancel3 = await c.nextMsg();
    assert.deepEqual(cancel3, { type: "cancelled", utterance_id: u3 });

    c.ws.close();
  } finally {
    await app.close();
  }
});

test("Review-3 #2: utterance_id is strictly monotonic per connection and scoped vs unscoped end/cancel behave as documented", async () => {
  const { app, wsUrl } = await startTestApp();
  try {
    const c1 = await connectWs(wsUrl);
    const ids = [];
    for (let i = 1; i <= 6; i++) {
      c1.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
      const ready = await c1.nextMsg();
      assert.equal(ready.type, "ready");
      ids.push(ready.utterance_id);
      if (i % 2 === 1) {
        c1.ws.send(JSON.stringify({ type: "end", utterance_id: ready.utterance_id }));
        const fin = await c1.nextMsg();
        assert.equal(fin.type, "final");
        assert.equal(fin.utterance_id, ready.utterance_id);
      } else {
        c1.ws.send(JSON.stringify({ type: "cancel", utterance_id: ready.utterance_id }));
        const can = await c1.nextMsg();
        assert.equal(can.type, "cancelled");
        assert.equal(can.utterance_id, ready.utterance_id);
      }
    }

    // Parse `<connSeq>-<hex>-<uttSeq>` and verify strictly monotonic per-connection counter 1..6.
    const parsed = ids.map((id) => {
      const m = /^(\d+)-([0-9a-f]+)-(\d+)$/.exec(id);
      assert.ok(m, `expected monotonic utterance_id format, got ${id}`);
      return { connSeq: Number(m[1]), rand: m[2], uttSeq: Number(m[3]) };
    });
    for (let i = 0; i < parsed.length; i++) {
      assert.equal(parsed[i].connSeq, parsed[0].connSeq);
      assert.equal(parsed[i].rand, parsed[0].rand);
      assert.equal(parsed[i].uttSeq, i + 1);
    }

    // Second connection gets strictly higher connSeq and starts its own monotonic counter at 1.
    const c2 = await connectWs(wsUrl);
    c2.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const r2 = await c2.nextMsg();
    const m2 = /^(\d+)-([0-9a-f]+)-(\d+)$/.exec(r2.utterance_id);
    assert.ok(m2);
    assert.ok(Number(m2[1]) > parsed[0].connSeq);
    assert.equal(Number(m2[3]), 1);

    // Scoped cancel with old id is ignored, while unscoped cancel targets the currently active utterance.
    c2.ws.send(JSON.stringify({ type: "cancel", utterance_id: ids[0] }));
    c2.ws.send(JSON.stringify({ type: "end", utterance_id: ids[0] }));
    c2.ws.send(Buffer.alloc(640));
    const p2 = await c2.nextMsg();
    assert.equal(p2.type, "partial");
    assert.equal(p2.utterance_id, r2.utterance_id);

    c2.ws.send(JSON.stringify({ type: "cancel" }));
    const can2 = await c2.nextMsg();
    assert.deepEqual(can2, { type: "cancelled", utterance_id: r2.utterance_id });

    c1.ws.close();
    c2.ws.close();
  } finally {
    await app.close();
  }
});

test("Review-3 #3: replacement start checks admission before cancelling (leased & promoted), queued start reuses slot, failed idle start requires explicit start, cancel after end emits cancelled", async () => {
  const { app, wsUrl } = await startTestApp({
    config: { maxQueueDepth: 1 },
  });
  try {
    const c1 = await connectWs(wsUrl);
    const c2 = await connectWs(wsUrl);
    const c3 = await connectWs(wsUrl);

    // 1. C1 holds lease (U1), C2 is queued (U2, fills maxQueueDepth=1).
    c1.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const r1 = await c1.nextMsg();
    assert.equal(r1.type, "ready");
    assert.equal(r1.queued, false);

    c2.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const r2 = await c2.nextMsg();
    assert.equal(r2.type, "ready");
    assert.equal(r2.queued, true);

    // Replacement start on leased C1 fails admission with server_busy (terminal:false) and leaves U1 running!
    c1.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const busy1 = await c1.nextMsg();
    assert.equal(busy1.type, "error");
    assert.equal(busy1.terminal, false);
    assert.equal(busy1.code, "server_busy");
    assert.equal("utterance_id" in busy1, false);

    // Verify U1 is still active and finishes cleanly.
    c1.ws.send(Buffer.alloc(640));
    const p1 = await c1.nextMsg();
    assert.equal(p1.type, "partial");
    assert.equal(p1.utterance_id, r1.utterance_id);
    c1.ws.send(JSON.stringify({ type: "end", utterance_id: r1.utterance_id }));
    const f1 = await c1.nextMsg();
    assert.equal(f1.type, "final");
    assert.equal(f1.utterance_id, r1.utterance_id);

    // 2. Now U2 (originally queued!) has been promoted to hold the lease; wait for it to receive a partial.
    c2.ws.send(Buffer.alloc(640));
    const p2 = await c2.nextMsg();
    assert.equal(p2.type, "partial");
    assert.equal(p2.utterance_id, r2.utterance_id);

    // C3 fills the single queue slot behind promoted U2.
    c3.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const r3 = await c3.nextMsg();
    assert.equal(r3.type, "ready");
    assert.equal(r3.queued, true);

    // Replacement start on promoted C2 MUST still reject with server_busy without cancelling U2!
    c2.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const busy2 = await c2.nextMsg();
    assert.equal(busy2.type, "error");
    assert.equal(busy2.terminal, false);
    assert.equal(busy2.code, "server_busy");

    // 3. Replacement start on still-queued C3 reuses its own queue slot: emits cancelled(U3) then ready(U3b).
    c3.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const can3 = await c3.nextMsg();
    const r3b = await c3.nextMsg();
    assert.deepEqual(can3, { type: "cancelled", utterance_id: r3.utterance_id });
    assert.equal(r3b.type, "ready");
    assert.equal(r3b.queued, true);
    assert.notEqual(r3b.utterance_id, r3.utterance_id);

    // Finish U2 and cancel U3b so server is idle again.
    c2.ws.send(JSON.stringify({ type: "end", utterance_id: r2.utterance_id }));
    const f2 = await c2.nextMsg();
    assert.equal(f2.type, "final");
    assert.equal(f2.utterance_id, r2.utterance_id);
    c3.ws.send(JSON.stringify({ type: "cancel", utterance_id: r3b.utterance_id }));
    const can3b = await c3.nextMsg();
    assert.deepEqual(can3b, { type: "cancelled", utterance_id: r3b.utterance_id });

    // 4. Failed `start` when idle sets requireExplicitStart=true (subsequent audio must NOT implicitly start).
    c1.ws.send(JSON.stringify({ type: "start", chunk_ms: 999 }));
    const badStart = await c1.nextMsg();
    assert.equal(badStart.type, "error");
    assert.equal(badStart.terminal, false);
    assert.equal(badStart.code, "invalid_geometry");

    c1.ws.send(Buffer.alloc(640));
    c1.ws.send(JSON.stringify({ type: "ping" }));
    const pong = await c1.nextMsg();
    assert.deepEqual(pong, { type: "pong" });
    await sleep(30);
    assert.equal(app.engine.busy, false);

    // 5. `cancel` after `end` during __SLOW_FINALIZE__ emits `cancelled` (never `final`).
    c1.ws.send(JSON.stringify({ type: "start", final_mode: "stream", vocabulary: ["__SLOW_FINALIZE__"] }));
    const rSlow = await c1.nextMsg();
    assert.equal(rSlow.type, "ready");
    c1.ws.send(Buffer.alloc(640));
    const pSlow = await c1.nextMsg();
    assert.equal(pSlow.type, "partial");
    c1.ws.send(JSON.stringify({ type: "end", utterance_id: rSlow.utterance_id }));
    await sleep(40);
    c1.ws.send(JSON.stringify({ type: "cancel", utterance_id: rSlow.utterance_id }));
    const canSlow = await c1.nextMsg();
    assert.deepEqual(canSlow, { type: "cancelled", utterance_id: rSlow.utterance_id });
    await sleep(450);
    assert.equal(c1.messages.length, 0, "no final event may follow cancelled");

    c1.ws.close();
    c2.ws.close();
    c3.ws.close();
  } finally {
    await app.close();
  }
});

test("Review-3 #4: WS reserve-before-decode rejects oversize binary frames and coalesces tiny frames into 160ms blocks", async () => {
  // 1. Oversize binary frame exceeding ByteBudget rejects with server_busy before allocating/decoding.
  const appBudget = await startTestApp({
    config: { maxAggregateBufferedBytes: 16 * 1024 },
  });
  try {
    const c = await connectWs(appBudget.wsUrl);
    c.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const ready = await c.nextMsg();
    assert.equal(ready.type, "ready");

    // 64 KB PCM16LE -> 32,000 float32 samples = 128 KB > 16 KB ByteBudget.
    c.ws.send(Buffer.alloc(64 * 1024));
    const err = await c.nextMsg();
    assert.equal(err.type, "error");
    assert.equal(err.terminal, true);
    assert.equal(err.utterance_id, ready.utterance_id);
    assert.equal(err.code, "server_busy");
    await sleep(40);
    assert.equal(appBudget.app.engine.bufferedBytes, 0);
    c.ws.close();
  } finally {
    await appBudget.app.close();
  }

  // 2. Oversize binary frame exceeding maxSessionSeconds rejects with session_too_long before decoding.
  const appLen = await startTestApp({
    config: { maxSessionSeconds: 1 },
  });
  try {
    const c = await connectWs(appLen.wsUrl);
    c.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const ready = await c.nextMsg();
    assert.equal(ready.type, "ready");

    // 2s of 16 kHz PCM16LE = 64,000 bytes > 1s limit.
    c.ws.send(Buffer.alloc(64000));
    const err = await c.nextMsg();
    assert.equal(err.type, "error");
    assert.equal(err.terminal, true);
    assert.equal(err.utterance_id, ready.utterance_id);
    assert.equal(err.code, "session_too_long");
    await sleep(40);
    assert.equal(appLen.app.engine.bufferedBytes, 0);
    c.ws.close();
  } finally {
    await appLen.app.close();
  }

  // 3. Tiny WS binary frames coalesce into a single 160ms block and preserve exact sample count.
  const appTiny = await startTestApp();
  try {
    const c = await connectWs(appTiny.wsUrl);
    c.ws.send(JSON.stringify({ type: "start", final_mode: "offline", sample_rate: 16000, vocabulary: ["__SLOW_BEGIN__"] }));
    const ready = await c.nextMsg();
    assert.equal(ready.type, "ready");

    // 50 tiny 32-byte frames = 800 samples total (coalesced into one 2560-sample 160ms block for pending + offline).
    for (let i = 0; i < 50; i++) {
      c.ws.send(Buffer.alloc(32));
    }
    await sleep(40);
    assert.equal(appTiny.app.engine.bufferedBytes, 2 * 2560 * 4, "50 tiny WS frames must coalesce into one 160ms pending + offline block");
    c.ws.send(JSON.stringify({ type: "end", utterance_id: ready.utterance_id }));
    let fin;
    while (true) {
      const m = await c.nextMsg();
      if (m.type === "final") {
        fin = m;
        break;
      }
    }
    assert.equal(fin.text, "offline:800");
    assert.equal(fin.audio_ms, 50);
    await sleep(30);
    assert.equal(appTiny.app.engine.bufferedBytes, 0);
    c.ws.close();
  } finally {
    await appTiny.app.close();
  }
});

test("Review-3 #5: single-pass LF-only multipart parsing and multipart/vocabulary caps on HTTP and WS", async () => {
  const {
    MAX_MULTIPART_FIELD_BYTES,
    MAX_MULTIPART_HEADER_BYTES,
    MAX_MULTIPART_PARTS,
    parseMultipartFormData,
    parseVocabularyField,
  } = await import("../server/index.mjs");
  const { MAX_VOCABULARY_BYTES, MAX_VOCABULARY_ITEMS, ValidationError } = await import("../server/engine.mjs");

  // 1. Large (~1 MiB) LF-only multipart parses cleanly in a single pass with zero-copy file subarray.
  const boundary = "lfbound987654";
  const bigPayload = Buffer.alloc(1024 * 1024, 0x41);
  const lfBody = Buffer.concat([
    Buffer.from(`--${boundary}\nContent-Disposition: form-data; name="response_format"\n\njson\n`),
    Buffer.from(`--${boundary}\nContent-Disposition: form-data; name="file"; filename="big.wav"\nContent-Type: audio/wav\n\n`),
    bigPayload,
    Buffer.from(`\n--${boundary}--\n`),
  ]);
  const t0 = performance.now();
  const parsedLf = parseMultipartFormData(lfBody, `multipart/form-data; boundary=${boundary}`);
  const parseMs = performance.now() - t0;
  assert.equal(parsedLf.fields.get("response_format"), "json");
  assert.equal(parsedLf.file.length, bigPayload.length);
  assert.equal(parsedLf.file.buffer, lfBody.buffer, "LF-only file slice must remain zero-copy");
  assert.ok(parseMs < 200, `expected single-pass LF parse < 200ms, took ${Math.round(parseMs)}ms`);

  // 2. Direct parser cap checks: > 32 parts, > 16 KiB header, > 64 KiB field, > 128 B boundary.
  const tooManyPartsBuf = Buffer.concat([
    ...Array.from({ length: MAX_MULTIPART_PARTS + 1 }, (_, i) =>
      Buffer.from(`--${boundary}\r\nContent-Disposition: form-data; name="f${i}"\r\n\r\nv\r\n`)
    ),
    Buffer.from(`--${boundary}--\r\n`),
  ]);
  assert.throws(() => parseMultipartFormData(tooManyPartsBuf, `multipart/form-data; boundary=${boundary}`), /Too many multipart parts/);

  const bigHeaderBuf = Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="x"\r\nX-Pad: ${"A".repeat(MAX_MULTIPART_HEADER_BYTES + 16)}\r\n\r\nhi\r\n--${boundary}--\r\n`
  );
  assert.throws(() => parseMultipartFormData(bigHeaderBuf, `multipart/form-data; boundary=${boundary}`), /header/i);

  const bigFieldBuf = Buffer.from(
    `--${boundary}\r\nContent-Disposition: form-data; name="prompt"\r\n\r\n${"B".repeat(MAX_MULTIPART_FIELD_BYTES + 1)}\r\n--${boundary}--\r\n`
  );
  assert.throws(() => parseMultipartFormData(bigFieldBuf, `multipart/form-data; boundary=${boundary}`), /exceeds maximum size/);

  assert.throws(
    () => parseMultipartFormData(Buffer.from("x"), `multipart/form-data; boundary=${"b".repeat(129)}`),
    /boundary exceeds maximum/i
  );

  // Vocabulary unit caps: > 512 items and > 16 KiB bytes.
  const tooManyItems = Array.from({ length: MAX_VOCABULARY_ITEMS + 1 }, (_, i) => `t${i}`);
  assert.throws(() => parseVocabularyField(JSON.stringify(tooManyItems)), ValidationError);
  const tooManyBytes = ["x".repeat(MAX_VOCABULARY_BYTES + 1)];
  assert.throws(() => parseVocabularyField(JSON.stringify(tooManyBytes)), ValidationError);

  // 3. End-to-end HTTP 400 and WS invalid_vocabulary enforcement.
  const { app, httpUrl, wsUrl } = await startTestApp();
  try {
    const wav = makeWav(1600);

    // HTTP > 32 parts -> 400
    const rParts = await fetch(`${httpUrl}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "content-type": `multipart/form-data; boundary=${boundary}` },
      body: tooManyPartsBuf,
    });
    assert.equal(rParts.status, 400);

    // HTTP > 16 KiB headers -> 400
    const rHdr = await fetch(`${httpUrl}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "content-type": `multipart/form-data; boundary=${boundary}` },
      body: bigHeaderBuf,
    });
    assert.equal(rHdr.status, 400);

    // HTTP > 64 KiB field -> 400
    const rField = await fetch(`${httpUrl}/v1/audio/transcriptions`, {
      method: "POST",
      headers: { "content-type": `multipart/form-data; boundary=${boundary}` },
      body: bigFieldBuf,
    });
    assert.equal(rField.status, 400);

    // HTTP > 512 vocabulary items -> 400
    const fdItems = new FormData();
    fdItems.append("file", new Blob([wav], { type: "audio/wav" }), "a.wav");
    fdItems.append("vocabulary", JSON.stringify(tooManyItems));
    const rVocabItems = await fetch(`${httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fdItems });
    assert.equal(rVocabItems.status, 400);

    // HTTP > 16 KiB vocabulary bytes -> 400
    const fdBytes = new FormData();
    fdBytes.append("file", new Blob([wav], { type: "audio/wav" }), "a.wav");
    fdBytes.append("vocabulary", "w".repeat(MAX_VOCABULARY_BYTES + 10));
    const rVocabBytes = await fetch(`${httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fdBytes });
    assert.equal(rVocabBytes.status, 400);

    // WS > 512 items and > 16 KiB bytes -> non-terminal invalid_vocabulary without killing active utterance.
    const c = await connectWs(wsUrl);
    c.ws.send(JSON.stringify({ type: "start", final_mode: "stream" }));
    const rActive = await c.nextMsg();
    assert.equal(rActive.type, "ready");

    c.ws.send(JSON.stringify({ type: "start", vocabulary: tooManyItems }));
    const errItems = await c.nextMsg();
    assert.equal(errItems.type, "error");
    assert.equal(errItems.terminal, false);
    assert.equal(errItems.code, "invalid_vocabulary");

    c.ws.send(JSON.stringify({ type: "start", vocabulary: tooManyBytes }));
    const errBytes = await c.nextMsg();
    assert.equal(errBytes.type, "error");
    assert.equal(errBytes.terminal, false);
    assert.equal(errBytes.code, "invalid_vocabulary");

    // Active utterance still works.
    c.ws.send(Buffer.alloc(640));
    const p = await c.nextMsg();
    assert.equal(p.type, "partial");
    assert.equal(p.utterance_id, rActive.utterance_id);
    c.ws.send(JSON.stringify({ type: "cancel", utterance_id: rActive.utterance_id }));
    assert.deepEqual(await c.nextMsg(), { type: "cancelled", utterance_id: rActive.utterance_id });
    c.ws.close();
  } finally {
    await app.close();
  }
});
