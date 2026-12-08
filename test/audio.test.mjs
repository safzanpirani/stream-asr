import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  AudioAbortedError,
  AudioBusyError,
  AudioDecodeError,
  ConcurrencyLimiter,
  MAX_FFMPEG_STDERR_BYTES,
  PcmStreamDecoder,
  StreamingResampler,
  TARGET_SAMPLE_RATE,
  concatFloat32,
  decodeAudioBuffer,
  decodeWithFfmpeg,
  resampleLinear,
  tryParseWav,
} from "../server/audio.mjs";

const HAS_FFMPEG = spawnSync("ffmpeg", ["-version"], { stdio: "ignore" }).status === 0;

function makeWav({ sampleRate = 16000, channels = 1, bitsPerSample = 16, samples = null, numFrames = 0 } = {}) {
  const frames = samples ? samples.length / channels : numFrames;
  const bytesPerSample = bitsPerSample / 8;
  const dataSize = frames * channels * bytesPerSample;
  const buf = Buffer.alloc(44 + dataSize);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataSize, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(channels, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * channels * bytesPerSample, 28);
  buf.writeUInt16LE(channels * bytesPerSample, 32);
  buf.writeUInt16LE(bitsPerSample, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataSize, 40);
  if (samples && bitsPerSample === 16) {
    for (let i = 0; i < samples.length; i++) {
      buf.writeInt16LE(samples[i], 44 + i * 2);
    }
  }
  return buf;
}

test("Finding #3: WAV rejects tiny/invalid sample rates before allocation (no OOM)", () => {
  // 1000 frames at 1 Hz would project to 16,000,000 samples (64 MB) if not validated first.
  const tinyRateWav = makeWav({ sampleRate: 1, channels: 1, numFrames: 1000 });
  assert.throws(() => tryParseWav(tinyRateWav, { maxDurationSec: 10 }), AudioDecodeError);

  // Huge sample rate also rejected.
  const hugeRateWav = makeWav({ sampleRate: 1_000_000, channels: 1, numFrames: 100 });
  assert.throws(() => tryParseWav(hugeRateWav, { maxDurationSec: 10 }), AudioDecodeError);

  // Excessive channels rejected.
  const badChannelsWav = makeWav({ sampleRate: 16000, channels: 32, numFrames: 100 });
  assert.throws(() => tryParseWav(badChannelsWav, { maxDurationSec: 10 }), AudioDecodeError);
});

test("Finding #3: WAV and FFmpeg enforce the same decoded-duration cap", async () => {
  // 5 seconds of 8 kHz WAV exceeds a 2-second cap (must fail before resampling).
  const wav5s = makeWav({ sampleRate: 8000, channels: 1, numFrames: 8000 * 5 });
  assert.throws(() => tryParseWav(wav5s, { maxDurationSec: 2 }), AudioDecodeError);
  await assert.rejects(() => decodeAudioBuffer(wav5s, { maxDurationSec: 2 }), AudioDecodeError);

  // Valid 1-second WAV passes under 2-second cap.
  const wav1s = makeWav({ sampleRate: 8000, channels: 1, numFrames: 8000 });
  const okWav = tryParseWav(wav1s, { maxDurationSec: 2 });
  assert.equal(okWav.samples.length, 16000);

  // Verify ffmpeg path enforces the exact same maxDurationSec * 16000 * 4 byte cap using a deterministic stub.
  const decTmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "stream-asr-cap-"));
  try {
    const emitBin = path.join(decTmpRoot, "emit-3s.sh");
    // 3 seconds at 16kHz float32 = 192000 bytes (exceeds 2s = 128000 bytes).
    fs.writeFileSync(emitBin, "#!/bin/sh\nhead -c 192000 /dev/zero\n", { mode: 0o755 });
    await assert.rejects(
      () => decodeWithFfmpeg(Buffer.from("fake-compressed"), { ffmpegBin: emitBin, maxDurationSec: 2, tmpRoot: decTmpRoot }),
      AudioDecodeError
    );
    // Under a 4-second cap, 3 seconds succeeds.
    const okFfmpeg = await decodeWithFfmpeg(Buffer.from("fake-compressed"), {
      ffmpegBin: emitBin,
      maxDurationSec: 4,
      tmpRoot: decTmpRoot,
    });
    assert.equal(okFfmpeg.samples.length, 48000);
    assert.equal(okFfmpeg.durationSec, 3);
  } finally {
    fs.rmSync(decTmpRoot, { recursive: true, force: true });
  }
});

test("Finding #7: StreamingResampler & PcmStreamDecoder preserve phase across irregular chunks (no stretching)", () => {
  for (const rate of [8000, 22050, 44100, 48000]) {
    const durationSec = 0.5;
    const totalIn = Math.round(rate * durationSec);
    const input = new Float32Array(totalIn);
    const pcm16 = Buffer.alloc(totalIn * 2);
    for (let i = 0; i < totalIn; i++) {
      const val = Math.sin((2 * Math.PI * 440 * i) / rate) * 0.5;
      const i16 = Math.round(val * 32767);
      pcm16.writeInt16LE(i16, i * 2);
      input[i] = i16 / 32768.0;
    }

    const expected = resampleLinear(input, rate, TARGET_SAMPLE_RATE);

    // Feed through PcmStreamDecoder in tiny irregular byte slices (including odd byte counts that split samples).
    const decoder = new PcmStreamDecoder(1, rate);
    const outChunks = [];
    const sliceSizes = [1, 2, 3, 5, 7, 13, 31, 64, 100];
    let pos = 0;
    let step = 0;
    while (pos < pcm16.length) {
      const len = Math.min(sliceSizes[step % sliceSizes.length], pcm16.length - pos);
      const out = decoder.push(pcm16.subarray(pos, pos + len));
      if (out.length > 0) outChunks.push(out);
      pos += len;
      step++;
    }
    const flushed = decoder.flush();
    if (flushed.length > 0) outChunks.push(flushed);

    const streamed = concatFloat32(outChunks);
    assert.equal(streamed.length, expected.length, `rate=${rate}: streamed length must match single-shot`);
    assert.ok(Math.abs(streamed.length - 8000) <= 1, `rate=${rate}: expected ~8000 samples, got ${streamed.length}`);
    for (let i = 0; i < expected.length; i++) {
      assert.ok(
        Math.abs(streamed[i] - expected[i]) < 1e-6,
        `rate=${rate} idx=${i}: ${streamed[i]} !== ${expected[i]}`
      );
    }
  }

  // Explicitly verify 48 kHz 1-sample-per-message does NOT stretch 3x.
  const r48 = new StreamingResampler(48000, 16000);
  let totalOut = 0;
  for (let i = 0; i < 300; i++) {
    totalOut += r48.push(new Float32Array([i / 300])).length;
  }
  totalOut += r48.flush().length;
  assert.equal(totalOut, 100);
});

test("Finding #8: decodeWithFfmpeg uses a seekable private temp file and cleans up unconditionally", async () => {
  const decTmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "stream-asr-seek-"));
  const infoPath = path.join(decTmpRoot, "probe.json");
  try {
    // Stub binary inspects the -i argument: verifies it is a regular seekable file (not pipe:0),
    // mode 0600 inside a 0700 temp dir, named input.bin, and emits 16 float32 samples.
    const probeBin = path.join(decTmpRoot, "probe-ffmpeg.mjs");
    fs.writeFileSync(
      probeBin,
      `#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";
const iIdx = process.argv.indexOf("-i");
const inFile = process.argv[iIdx + 1];
const st = fs.statSync(inFile);
const dirSt = fs.statSync(path.dirname(inFile));
const content = fs.readFileSync(inFile, "utf8");
fs.writeFileSync(${JSON.stringify(infoPath)}, JSON.stringify({
  inFile,
  base: path.basename(inFile),
  isFile: st.isFile(),
  fileMode: st.mode & 0o777,
  dirMode: dirSt.mode & 0o777,
  content,
}));
const out = Buffer.alloc(64);
process.stdout.write(out);
`,
      { mode: 0o755 }
    );

    const decoded = await decodeWithFfmpeg(Buffer.from("seekable-m4a-bytes"), {
      ffmpegBin: probeBin,
      tmpRoot: decTmpRoot,
      maxDurationSec: 10,
    });
    assert.equal(decoded.samples.length, 16);

    const probe = JSON.parse(fs.readFileSync(infoPath, "utf8"));
    assert.notEqual(probe.inFile, "pipe:0");
    assert.equal(probe.base, "input.bin");
    assert.equal(probe.isFile, true);
    assert.equal(probe.fileMode, 0o600);
    assert.equal(probe.dirMode, 0o700);
    assert.equal(probe.content, "seekable-m4a-bytes");

    // Temp dir must be completely removed after completion.
    const leftover = fs.readdirSync(decTmpRoot).filter((n) => n.startsWith("stream-asr-dec-"));
    assert.deepEqual(leftover, []);
  } finally {
    fs.rmSync(decTmpRoot, { recursive: true, force: true });
  }
});

test(
  "Finding #8 (real ffmpeg): M4A with moov atom at end decodes and respects duration cap",
  { skip: !HAS_FFMPEG && "ffmpeg not installed on this host" },
  async () => {
    const workDir = fs.mkdtempSync(path.join(os.tmpdir(), "stream-asr-m4a-test-"));
    const decTmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "stream-asr-decroot-"));
    try {
      const m4aPath = path.join(workDir, "trailing-moov.m4a");
      execFileSync("ffmpeg", [
        "-hide_banner",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=0.6:sample_rate=44100",
        "-c:a",
        "aac",
        m4aPath,
      ]);
      const buf = fs.readFileSync(m4aPath);
      const mdatPos = buf.indexOf(Buffer.from("mdat"));
      const moovPos = buf.indexOf(Buffer.from("moov"));
      assert.ok(mdatPos > 0 && moovPos > mdatPos, `expected moov (${moovPos}) after mdat (${mdatPos})`);

      const decoded = await decodeAudioBuffer(buf, { tmpRoot: decTmpRoot, maxDurationSec: 10 });
      assert.ok(decoded.samples.length > 8000, `expected >8000 samples, got ${decoded.samples.length}`);
      assert.ok(decoded.durationSec > 0.5 && decoded.durationSec < 0.8);

      // Enforce duration cap on real compressed audio too.
      const m4a4sPath = path.join(workDir, "clip4s.m4a");
      execFileSync("ffmpeg", [
        "-hide_banner",
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=4:sample_rate=44100",
        "-c:a",
        "aac",
        m4a4sPath,
      ]);
      await assert.rejects(
        () => decodeAudioBuffer(fs.readFileSync(m4a4sPath), { tmpRoot: decTmpRoot, maxDurationSec: 2 }),
        AudioDecodeError
      );

      assert.deepEqual(fs.readdirSync(decTmpRoot), []);
    } finally {
      fs.rmSync(workDir, { recursive: true, force: true });
      fs.rmSync(decTmpRoot, { recursive: true, force: true });
    }
  }
);

test("Finding #5: decoder concurrency limit, stderr bounding, and abort signal", async () => {
  const decTmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "stream-asr-lim-"));
  try {
    // Concurrency limiter rejects excess before spawning.
    const limiter = new ConcurrencyLimiter(1);
    assert.equal(limiter.tryAcquire(), true);
    await assert.rejects(
      () => decodeWithFfmpeg(Buffer.from("abc"), { limiter, tmpRoot: decTmpRoot }),
      AudioBusyError
    );
    assert.deepEqual(fs.readdirSync(decTmpRoot), []);
    limiter.release();

    // Abort signal terminates slow decoder immediately and cleans up temp file.
    const ac = new AbortController();
    const slowBin = path.join(decTmpRoot, "slow-ffmpeg.sh");
    fs.writeFileSync(slowBin, "#!/bin/sh\nexec sleep 10\n", { mode: 0o755 });
    const t0 = performance.now();
    const p = decodeWithFfmpeg(Buffer.from("abc"), {
      ffmpegBin: slowBin,
      signal: ac.signal,
      tmpRoot: decTmpRoot,
    });
    setTimeout(() => ac.abort(), 80);
    await assert.rejects(() => p, AudioAbortedError);
    assert.ok(performance.now() - t0 < 2000, "abort should terminate promptly");

    // Stderr is bounded to MAX_FFMPEG_STDERR_BYTES.
    const noisyBin = path.join(decTmpRoot, "noisy-ffmpeg.sh");
    fs.writeFileSync(
      noisyBin,
      `#!/bin/sh\nhead -c 65536 /dev/zero | tr '\\0' 'E' >&2\nexit 1\n`,
      { mode: 0o755 }
    );
    await assert.rejects(
      () => decodeWithFfmpeg(Buffer.from("abc"), { ffmpegBin: noisyBin, tmpRoot: decTmpRoot }),
      (err) => {
        assert.ok(err instanceof AudioDecodeError);
        assert.ok(err.message.length <= MAX_FFMPEG_STDERR_BYTES + 64);
        return true;
      }
    );

    // No leftover stream-asr-dec-* temp dirs.
    const leftover = fs.readdirSync(decTmpRoot).filter((n) => n.startsWith("stream-asr-dec-"));
    assert.deepEqual(leftover, []);
  } finally {
    fs.rmSync(decTmpRoot, { recursive: true, force: true });
  }
});

test("Review-2 #5: WAV and FFmpeg reserve ByteBudget before allocating and clean up on failure", async () => {
  const { ByteBudget } = await import("../server/engine.mjs");

  // 1. WAV 48kHz -> 16kHz block resampling matches single-shot resampleLinear and charges exact output bytes.
  const rate = 48000;
  const numFrames = 12000; // 0.25s -> 4000 samples -> 16000 bytes
  const rawSamples = new Int16Array(numFrames);
  const floatIn = new Float32Array(numFrames);
  for (let i = 0; i < numFrames; i++) {
    const v = Math.round(Math.sin((2 * Math.PI * 440 * i) / rate) * 16000);
    rawSamples[i] = v;
    floatIn[i] = v / 32768.0;
  }
  const wav48 = makeWav({ sampleRate: rate, channels: 1, bitsPerSample: 16, samples: rawSamples });
  const expected = resampleLinear(floatIn, rate, TARGET_SAMPLE_RATE);

  // Tight budget smaller than 16000 bytes fails BEFORE allocating with AudioBusyError and leaves budget at 0.
  const tinyBudget = new ByteBudget(15999);
  assert.throws(() => tryParseWav(wav48, { byteBudget: tinyBudget }), AudioBusyError);
  assert.equal(tinyBudget.used, 0);

  // Exact budget succeeds and transfers reservedBytes to caller.
  const exactBudget = new ByteBudget(16000);
  const parsed = tryParseWav(wav48, { byteBudget: exactBudget });
  assert.equal(parsed.samples.length, expected.length);
  assert.equal(parsed.reservedBytes, 16000);
  assert.equal(exactBudget.used, 16000);
  for (let i = 0; i < expected.length; i++) {
    assert.ok(Math.abs(parsed.samples[i] - expected[i]) < 1e-6);
  }
  exactBudget.release(parsed.reservedBytes);
  assert.equal(exactBudget.used, 0);

  // 2. FFmpeg path reserves stdout chunks + final Float32Array and rejects when ByteBudget is exhausted.
  const decTmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "stream-asr-budget-"));
  try {
    const emitBin = path.join(decTmpRoot, "emit-4k.sh");
    // Emits 4096 bytes = 1024 float32 samples.
    fs.writeFileSync(emitBin, "#!/bin/sh\nhead -c 4096 /dev/zero\n", { mode: 0o755 });

    // Budget too small for chunks (2048 < 4096) -> fails with AudioBusyError, budget returns to 0.
    const smallBudget = new ByteBudget(2048);
    await assert.rejects(
      () => decodeWithFfmpeg(Buffer.from("x"), { ffmpegBin: emitBin, tmpRoot: decTmpRoot, byteBudget: smallBudget }),
      AudioBusyError
    );
    assert.equal(smallBudget.used, 0);

    // Budget enough for stdout chunks (4096) but not simultaneous Float32Array copy (8192) -> fails cleanly, budget returns to 0.
    const halfBudget = new ByteBudget(6000);
    await assert.rejects(
      () => decodeWithFfmpeg(Buffer.from("x"), { ffmpegBin: emitBin, tmpRoot: decTmpRoot, byteBudget: halfBudget }),
      AudioBusyError
    );
    assert.equal(halfBudget.used, 0);

    // Budget >= 2x (8192) succeeds, releases stdout chunks, and leaves only final Float32Array (4096) charged.
    const okBudget = new ByteBudget(8192);
    const res = await decodeWithFfmpeg(Buffer.from("x"), {
      ffmpegBin: emitBin,
      tmpRoot: decTmpRoot,
      byteBudget: okBudget,
    });
    assert.equal(res.samples.length, 1024);
    assert.equal(res.reservedBytes, 4096);
    assert.equal(okBudget.used, 4096);
    okBudget.release(res.reservedBytes);
    assert.equal(okBudget.used, 0);
  } finally {
    fs.rmSync(decTmpRoot, { recursive: true, force: true });
  }
});

test("Review-2 #5: ffmpeg decoder slot is held until child process actually closes on abort", async () => {
  const decTmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "stream-asr-slot-"));
  const pidFile = path.join(decTmpRoot, "child.pid");
  try {
    const stubBin = path.join(decTmpRoot, "pid-sleep.sh");
    fs.writeFileSync(
      stubBin,
      `#!/bin/sh\necho $$ > ${JSON.stringify(pidFile)}\nexec sleep 30\n`,
      { mode: 0o755 }
    );
    const limiter = new ConcurrencyLimiter(1);
    const ac = new AbortController();

    const p = decodeWithFfmpeg(Buffer.from("x"), {
      ffmpegBin: stubBin,
      limiter,
      signal: ac.signal,
      tmpRoot: decTmpRoot,
    });

    // Wait for child to write its PID.
    let childPid = 0;
    for (let i = 0; i < 40; i++) {
      if (fs.existsSync(pidFile)) {
        childPid = Number.parseInt(fs.readFileSync(pidFile, "utf8").trim(), 10);
        if (childPid > 0) break;
      }
      await new Promise((r) => setTimeout(r, 25));
    }
    assert.ok(childPid > 0, "stub child should have written its PID");
    assert.equal(limiter.active, 1);

    // Abort and confirm slot stays held until the child has actually exited.
    ac.abort();
    await assert.rejects(() => p, AudioAbortedError);
    assert.equal(limiter.active, 0);

    // Child must already be dead/reaped by the time decodeWithFfmpeg settles and releases the slot.
    let stillAlive = false;
    try {
      process.kill(childPid, 0);
      stillAlive = true;
    } catch (err) {
      assert.equal(err.code, "ESRCH");
    }
    assert.equal(stillAlive, false, "decoder child must be exited before slot is released");
  } finally {
    fs.rmSync(decTmpRoot, { recursive: true, force: true });
  }
});

test("Review-3 #4: estimatePushOutputSamples, estimateFlushOutputSamples, and decodeSliced are exact across rates, channels, and odd splits", () => {
  // 1. StreamingResampler estimation matches push() and flush() on every irregular chunk.
  for (const rate of [8000, 16000, 22050, 44100, 48000, 96000]) {
    const r = new StreamingResampler(rate, TARGET_SAMPLE_RATE);
    assert.equal(r.estimatePushOutputSamples(0), 0);
    assert.equal(r.estimatePushOutputSamples(-5), 0);
    const chunkSizes = [1, 2, 3, 7, 17, 63, 257, 1024];
    for (let step = 0; step < 30; step++) {
      const n = chunkSizes[step % chunkSizes.length];
      const est = r.estimatePushOutputSamples(n);
      const out = r.push(new Float32Array(n));
      assert.equal(out.length, est, `StreamingResampler rate=${rate} step=${step} n=${n}: ${out.length} !== ${est}`);
    }
    const estFlush = r.estimateFlushOutputSamples();
    const flushed = r.flush();
    assert.equal(flushed.length, estFlush, `StreamingResampler flush rate=${rate}: ${flushed.length} !== ${estFlush}`);
  }

  // 2. PcmStreamDecoder estimation and bounded decodeSliced match single-shot resampleLinear bit-for-bit.
  const sliceSizes = [1, 2, 3, 5, 7, 13, 31, 64, 513, 7000];
  for (const rate of [8000, 16000, 22050, 44100, 48000, 96000]) {
    for (const channels of [1, 2]) {
      const totalFrames = Math.round(rate * 0.25);
      const frameBytes = 2 * channels;
      const pcm = Buffer.alloc(totalFrames * frameBytes);
      const expectedMono = new Float32Array(totalFrames);
      for (let i = 0; i < totalFrames; i++) {
        const l = Math.round(Math.sin((2 * Math.PI * 440 * i) / rate) * 20000);
        if (channels === 1) {
          pcm.writeInt16LE(l, i * 2);
          expectedMono[i] = l / 32768.0;
        } else {
          const rVal = Math.round(Math.cos((2 * Math.PI * 330 * i) / rate) * 15000);
          pcm.writeInt16LE(l, i * 4);
          pcm.writeInt16LE(rVal, i * 4 + 2);
          expectedMono[i] = (l + rVal) / (32768.0 * 2);
        }
      }

      const expected = resampleLinear(expectedMono, rate, TARGET_SAMPLE_RATE);
      const decoder = new PcmStreamDecoder(channels, rate);
      const collected = [];
      const maxInputFrames = 17;
      const maxOutSlice = Math.ceil((maxInputFrames * TARGET_SAMPLE_RATE) / rate) + 2;

      let pos = 0;
      let step = 0;
      while (pos < pcm.length) {
        const len = Math.min(sliceSizes[step % sliceSizes.length], pcm.length - pos);
        const chunk = pcm.subarray(pos, pos + len);
        const est = decoder.estimatePushOutputSamples(chunk.length);
        let sliceTotal = 0;
        const emitted = decoder.decodeSliced(
          chunk,
          (outSlice) => {
            assert.ok(
              outSlice.length <= maxOutSlice,
              `rate=${rate} ch=${channels}: slice ${outSlice.length} > bound ${maxOutSlice}`
            );
            sliceTotal += outSlice.length;
            // Copy outSlice synchronously because identity 16kHz reuses scratch buffer across iterations.
            collected.push(Float32Array.from(outSlice));
          },
          maxInputFrames
        );
        assert.equal(emitted, est, `rate=${rate} ch=${channels} step=${step}: emitted ${emitted} !== est ${est}`);
        assert.equal(sliceTotal, est);
        pos += len;
        step++;
      }

      const estFlush = decoder.estimateFlushOutputSamples();
      const flushed = decoder.flush();
      assert.equal(flushed.length, estFlush, `flush rate=${rate} ch=${channels}: ${flushed.length} !== ${estFlush}`);
      if (flushed.length > 0) collected.push(flushed);

      const actual = concatFloat32(collected);
      assert.equal(actual.length, expected.length, `rate=${rate} ch=${channels}: total length mismatch`);
      for (let i = 0; i < expected.length; i++) {
        assert.ok(
          Math.abs(actual[i] - expected[i]) < 1e-6,
          `rate=${rate} ch=${channels} idx=${i}: ${actual[i]} !== ${expected[i]}`
        );
      }
    }
  }
});
