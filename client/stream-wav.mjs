#!/usr/bin/env node
/**
 * Streaming ASR client & benchmark for stream-asr (runs on Node >=22 or Bun with zero deps).
 *
 * Usage:
 *   node client/stream-wav.mjs [options] wav1.wav [wav2.wav ...]
 *   bun  client/stream-wav.mjs [options] wav1.wav [wav2.wav ...]
 *
 * Options:
 *   --url <ws-url>          WebSocket endpoint (default: $STREAM_ASR_URL or ws://127.0.0.1:8096/v1/stream)
 *   --http-url <http-url>   HTTP base URL (default: derived from --url)
 *   --frame-ms <ms>         PCM frame size in ms (default: 40)
 *   --chunk-ms <ms>         Parakeet chunk_ms override (80|160|560|1040)
 *   --right-ms <ms>         Parakeet right_ms override (0|80|160|240|320|560|1040)
 *   --left-ms <ms>          Parakeet left_ms override (800..5600, multiple of 80)
 *   --final-mode <mode>     hybrid | stream | offline
 *   --vocab <a,b,c>         Comma-separated vocabulary/hotwords list
 *   --no-realtime           Blast frames immediately instead of pacing at 1x real-time
 *   --http-test             Also test POST /v1/audio/transcriptions (json, verbose_json, text)
 *   --concurrency-test      Run 2 simultaneous WS streams + 1 HTTP batch request and verify isolation
 *   --quiet                 Only print per-file summaries, not every partial line
 */

import fs from "node:fs";
import path from "node:path";

const DEFAULT_WS_URL = process.env.STREAM_ASR_URL || "ws://127.0.0.1:8096/v1/stream";

function parseArgs(argv) {
  const opts = {
    url: DEFAULT_WS_URL,
    httpUrl: null,
    frameMs: 40,
    chunkMs: undefined,
    rightMs: undefined,
    leftMs: undefined,
    finalMode: undefined,
    vocabulary: undefined,
    realtime: true,
    httpTest: false,
    concurrencyTest: false,
    quiet: false,
    files: [],
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--url") opts.url = argv[++i];
    else if (a === "--http-url") opts.httpUrl = argv[++i];
    else if (a === "--frame-ms") opts.frameMs = Number.parseInt(argv[++i], 10);
    else if (a === "--chunk-ms") opts.chunkMs = Number.parseInt(argv[++i], 10);
    else if (a === "--right-ms") opts.rightMs = Number.parseInt(argv[++i], 10);
    else if (a === "--left-ms") opts.leftMs = Number.parseInt(argv[++i], 10);
    else if (a === "--final-mode") opts.finalMode = argv[++i];
    else if (a === "--vocab") {
      opts.vocabulary = argv[++i]
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
    } else if (a === "--no-realtime") opts.realtime = false;
    else if (a === "--http-test") opts.httpTest = true;
    else if (a === "--concurrency-test") opts.concurrencyTest = true;
    else if (a === "--quiet") opts.quiet = true;
    else if (a === "-h" || a === "--help") {
      console.log("Usage: node client/stream-wav.mjs [--url ws://...] [--frame-ms 40] [--chunk-ms 160] [--right-ms 80] [--left-ms 4000] [--final-mode hybrid|stream|offline] [--vocab a,b] [--http-test] [--concurrency-test] [wav...]");
      process.exit(0);
    } else {
      opts.files.push(a);
    }
  }

  if (!opts.httpUrl) {
    const u = new URL(opts.url);
    opts.httpUrl = `${u.protocol === "wss:" ? "https:" : "http:"}//${u.host}`;
  }
  return opts;
}

function readWavPcm16(filePath) {
  const buf = fs.readFileSync(filePath);
  if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
    throw new Error(`${filePath}: not a RIFF/WAVE file`);
  }
  let channels = 1;
  let sampleRate = 16000;
  let bitsPerSample = 16;
  let data = null;

  let offset = 12;
  while (offset + 8 <= buf.length) {
    const id = buf.toString("ascii", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    const body = offset + 8;
    if (id === "fmt ") {
      channels = buf.readUInt16LE(body + 2);
      sampleRate = buf.readUInt32LE(body + 4);
      bitsPerSample = buf.readUInt16LE(body + 14);
    } else if (id === "data") {
      data = buf.subarray(body, Math.min(buf.length, body + size));
      break;
    }
    offset = body + size + (size & 1);
  }
  if (!data) throw new Error(`${filePath}: missing data chunk`);
  if (bitsPerSample !== 16) throw new Error(`${filePath}: expected 16-bit PCM, got ${bitsPerSample}-bit`);
  const durationMs = Math.round((data.length / (2 * channels) / sampleRate) * 1000);
  return { pcm: data, rawWav: buf, channels, sampleRate, durationMs };
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function fetchOfflineWordOnset(httpUrl, filePath) {
  const raw = fs.readFileSync(filePath);
  const fd = new FormData();
  fd.append("file", new Blob([raw], { type: "audio/wav" }), path.basename(filePath));
  fd.append("response_format", "verbose_json");
  const t0 = performance.now();
  const res = await fetch(`${httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fd });
  const elapsedMs = Math.round(performance.now() - t0);
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  const json = await res.json();
  const firstWordMs = json.words && json.words.length > 0 ? Math.round(json.words[0].start * 1000) : null;
  return { text: json.text, firstWordMs, elapsedMs, duration: json.duration, words: json.words };
}

async function streamOneWav(opts, filePath, { label, logPartials = true } = {}) {
  const wav = readWavPcm16(filePath);
  const name = label || path.basename(filePath);

  return new Promise((resolve, reject) => {
    const ws = new WebSocket(opts.url);
    ws.binaryType = "arraybuffer";

    let streamStartTime = 0;
    let endSentAt = 0;
    let firstPartialAt = null;
    let firstPartialAudioMs = null;
    let firstPartialText = "";
    let readyMsg = null;
    const partials = [];
    let settled = false;

    const fail = (err) => {
      if (settled) return;
      settled = true;
      try {
        ws.close();
      } catch {}
      reject(err);
    };

    ws.addEventListener("error", () => fail(new Error(`WebSocket error connecting to ${opts.url}`)));
    ws.addEventListener("close", (ev) => {
      if (!settled) fail(new Error(`WebSocket closed before final (code=${ev.code} reason=${ev.reason})`));
    });

    ws.addEventListener("open", () => {
      const startMsg = {
        type: "start",
        sample_rate: wav.sampleRate,
        channels: wav.channels,
        encoding: "pcm_s16le",
      };
      if (opts.leftMs !== undefined) startMsg.left_ms = opts.leftMs;
      if (opts.chunkMs !== undefined) startMsg.chunk_ms = opts.chunkMs;
      if (opts.rightMs !== undefined) startMsg.right_ms = opts.rightMs;
      if (opts.finalMode !== undefined) startMsg.final_mode = opts.finalMode;
      if (opts.vocabulary !== undefined) startMsg.vocabulary = opts.vocabulary;
      ws.send(JSON.stringify(startMsg));
    });

    ws.addEventListener("message", async (ev) => {
      const msg = JSON.parse(typeof ev.data === "string" ? ev.data : Buffer.from(ev.data).toString("utf8"));

      if (msg.type === "error") {
        fail(new Error(`Server error [${msg.code}] (terminal=${msg.terminal}): ${msg.message}`));
        return;
      }

      if (msg.type === "ready") {
        if (msg.protocol_version !== 2) {
          fail(new Error(`Unexpected protocol_version: ${msg.protocol_version} (expected 2)`));
          return;
        }
        if (typeof msg.utterance_id !== "string" || msg.utterance_id.length === 0) {
          fail(new Error("Missing utterance_id in ready frame"));
          return;
        }
        readyMsg = msg;
        streamStartTime = performance.now();
        const bytesPerFrame = Math.round((wav.sampleRate * wav.channels * 2 * opts.frameMs) / 1000);
        let frameIndex = 0;

        for (let off = 0; off < wav.pcm.length; off += bytesPerFrame) {
          if (ws.readyState !== WebSocket.OPEN) return;
          const chunk = wav.pcm.subarray(off, Math.min(off + bytesPerFrame, wav.pcm.length));
          if (opts.realtime && frameIndex > 0) {
            const targetTime = streamStartTime + frameIndex * opts.frameMs;
            const waitMs = targetTime - performance.now();
            if (waitMs > 1) await sleep(waitMs);
          }
          ws.send(chunk);
          frameIndex++;
        }

        if (opts.realtime) {
          const endTarget = streamStartTime + wav.durationMs;
          const waitMs = endTarget - performance.now();
          if (waitMs > 1) await sleep(waitMs);
        }

        endSentAt = performance.now();
        ws.send(JSON.stringify({ type: "end", utterance_id: readyMsg.utterance_id }));
        return;
      }

      if (msg.type === "partial") {
        if (readyMsg && msg.utterance_id !== readyMsg.utterance_id) return;
        const wallMs = Math.round(performance.now() - streamStartTime);
        if (firstPartialAt === null) {
          firstPartialAt = wallMs;
          firstPartialAudioMs = msg.audio_ms;
          firstPartialText = msg.text;
        }
        partials.push({ wallMs, audioMs: msg.audio_ms, text: msg.text });
        if (logPartials && !opts.quiet) {
          console.log(`  [+${String(wallMs).padStart(5)} ms | audio=${String(msg.audio_ms).padStart(5)} ms] partial: ${JSON.stringify(msg.text)}`);
        }
        return;
      }

      if (msg.type === "final") {
        if (readyMsg && msg.utterance_id !== readyMsg.utterance_id) return;
        const clientFinalizeMs = Math.round(performance.now() - endSentAt);
        settled = true;
        ws.close(1000, "done");
        resolve({
          name,
          durationMs: wav.durationMs,
          ready: readyMsg,
          firstPartialAt,
          firstPartialAudioMs,
          firstPartialText,
          partials,
          clientFinalizeMs,
          serverFinalizeMs: msg.finalize_ms,
          finalMode: msg.final_mode,
          text: msg.text,
        });
      }
    });
  });
}

async function runHttpTests(opts, sampleFile) {
  console.log(`\n=== HTTP API TESTS (${opts.httpUrl}) ===`);
  const health = await (await fetch(`${opts.httpUrl}/health`)).json();
  console.log("GET /health:", JSON.stringify(health));

  const models = await (await fetch(`${opts.httpUrl}/v1/models`)).json();
  console.log("GET /v1/models:", JSON.stringify(models));

  const raw = fs.readFileSync(sampleFile);
  for (const format of ["json", "verbose_json", "text"]) {
    const fd = new FormData();
    fd.append("file", new Blob([raw], { type: "audio/wav" }), path.basename(sampleFile));
    fd.append("model", "parakeet-unified-en-0.6b");
    fd.append("response_format", format);
    const t0 = performance.now();
    const res = await fetch(`${opts.httpUrl}/v1/audio/transcriptions`, { method: "POST", body: fd });
    const dt = Math.round(performance.now() - t0);
    const body = format === "text" ? await res.text() : await res.json();
    console.log(`POST /v1/audio/transcriptions (${format}, ${res.status}, ${dt} ms):`, typeof body === "string" ? JSON.stringify(body) : JSON.stringify(body));
  }
}

async function runConcurrencyTest(opts, files) {
  if (files.length < 2) {
    throw new Error("--concurrency-test requires at least 2 WAV files");
  }
  const fA = files[0];
  const fB = files[1];
  const fC = files[2] || files[0];

  console.log(`\n=== CONCURRENCY ISOLATION TEST (2 simultaneous WS streams + 1 HTTP batch) ===`);
  const [refA, refB, refC] = await Promise.all([
    fetchOfflineWordOnset(opts.httpUrl, fA),
    fetchOfflineWordOnset(opts.httpUrl, fB),
    fetchOfflineWordOnset(opts.httpUrl, fC),
  ]);

  // Launch WS-A, wait 150ms so WS-A holds the GPU lease, then launch WS-B + HTTP-C concurrently.
  const pA = streamOneWav(opts, fA, { label: `WS-A:${path.basename(fA)}`, logPartials: false });
  await sleep(150);
  const pB = streamOneWav(opts, fB, { label: `WS-B:${path.basename(fB)}`, logPartials: false });
  const pC = fetchOfflineWordOnset(opts.httpUrl, fC);

  const [resA, resB, resC] = await Promise.all([pA, pB, pC]);
  console.log(`  WS-A queued=${resA.ready.queued} final (${resA.clientFinalizeMs}ms): ${JSON.stringify(resA.text)}`);
  console.log(`  WS-B queued=${resB.ready.queued} final (${resB.clientFinalizeMs}ms): ${JSON.stringify(resB.text)}`);
  console.log(`  HTTP-C (${resC.elapsedMs}ms): ${JSON.stringify(resC.text)}`);

  const okA = resA.text.length > 0 && resA.text.toLowerCase().includes(refA.text.split(" ")[0].toLowerCase().replace(/[^a-z]/g, ""));
  const okB = resB.text.length > 0 && resB.text.toLowerCase().includes(refB.text.split(" ")[0].toLowerCase().replace(/[^a-z]/g, ""));
  const okC = resC.text === refC.text;
  if (!okA || !okB || !okC) {
    throw new Error(`Concurrency isolation check failed: okA=${okA} okB=${okB} okC=${okC}`);
  }
  console.log("  PASS: all 3 concurrent requests returned isolated, uncorrupted transcripts.");
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  let files = opts.files;
  if (files.length === 0) {
    console.error("Usage: node client/stream-wav.mjs [options] clip.wav [more.wav ...]");
    process.exit(1);
  }

  console.log(`Target WS: ${opts.url} | HTTP: ${opts.httpUrl} | files=${files.length} | frameMs=${opts.frameMs} | realtime=${opts.realtime}`);

  const rows = [];
  for (const filePath of files) {
    const ref = await fetchOfflineWordOnset(opts.httpUrl, filePath);
    console.log(`\n--- ${path.basename(filePath)} (${ref.duration.toFixed(2)}s, first speech @ ${ref.firstWordMs ?? "?"} ms, offline ${ref.elapsedMs} ms) ---`);
    const res = await streamOneWav(opts, filePath, { logPartials: true });
    const afterSpeechMs =
      res.firstPartialAt !== null && ref.firstWordMs !== null ? res.firstPartialAt - ref.firstWordMs : null;

    console.log(
      `  FINAL (${res.finalMode}, client=${res.clientFinalizeMs} ms, server=${res.serverFinalizeMs} ms, firstWordAfterSpeech=${afterSpeechMs ?? "n/a"} ms): ${JSON.stringify(res.text)}`
    );
    rows.push({
      file: path.basename(filePath),
      durS: ref.duration,
      firstWordMs: ref.firstWordMs,
      firstPartialAt: res.firstPartialAt,
      afterSpeechMs,
      clientFinalizeMs: res.clientFinalizeMs,
      serverFinalizeMs: res.serverFinalizeMs,
      finalMode: res.finalMode,
      offlineMs: ref.elapsedMs,
      partials: res.partials.length,
      text: res.text,
    });
  }

  console.log("\n=== SUMMARY ===");
  const validFirst = rows.map((r) => r.afterSpeechMs).filter((v) => v !== null);
  const finList = rows.map((r) => r.clientFinalizeMs);
  const avg = (arr) => (arr.length ? (arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(1) : "n/a");
  console.log(`Files: ${rows.length}`);
  console.log(`First word after speech (ms): avg=${avg(validFirst)} min=${Math.min(...validFirst)} max=${Math.max(...validFirst)}`);
  console.log(`End -> Final RTT (ms):        avg=${avg(finList)} min=${Math.min(...finList)} max=${Math.max(...finList)}`);

  if (opts.httpTest && files.length > 0) {
    await runHttpTests(opts, files[0]);
  }
  if (opts.concurrencyTest && files.length >= 2) {
    await runConcurrencyTest(opts, files);
  }
}

main().catch((err) => {
  console.error("ERROR:", err?.message || err);
  process.exit(1);
});
