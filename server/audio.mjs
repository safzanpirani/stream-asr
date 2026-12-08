import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

export const TARGET_SAMPLE_RATE = 16000;
export const MIN_WAV_SAMPLE_RATE = 4000;
export const MAX_WAV_SAMPLE_RATE = 384000;
export const MAX_WAV_CHANNELS = 16;
export const DEFAULT_MAX_DECODED_SECONDS = Number.parseInt(process.env.STREAM_ASR_MAX_AUDIO_SECONDS || "600", 10);
export const MAX_FFMPEG_STDERR_BYTES = 16 * 1024;
export const DEFAULT_MAX_CONCURRENT_DECODERS = Number.parseInt(
  process.env.STREAM_ASR_MAX_CONCURRENT_DECODERS || "2",
  10
);
const FFMPEG_TIMEOUT_MS = Number.parseInt(process.env.STREAM_ASR_FFMPEG_TIMEOUT_MS || "30000", 10);
const IS_LITTLE_ENDIAN = os.endianness() === "LE";
const WAV_RESAMPLE_BLOCK_FRAMES = 4096;

export class AudioDecodeError extends Error {
  constructor(message, { status = 400, code = "audio_decode_error" } = {}) {
    super(message);
    this.name = "AudioDecodeError";
    this.status = status;
    this.code = code;
  }
}

export class AudioBusyError extends Error {
  constructor(message = "Too many concurrent audio decoders") {
    super(message);
    this.name = "AudioBusyError";
    this.status = 503;
    this.code = "decoder_busy";
  }
}

export class AudioAbortedError extends Error {
  constructor(message = "Audio decoding aborted") {
    super(message);
    this.name = "AudioAbortedError";
    this.status = 499;
    this.code = "aborted";
  }
}

export class ConcurrencyLimiter {
  constructor(max) {
    this.max = Math.max(1, max);
    this.active = 0;
  }

  tryAcquire() {
    if (this.active >= this.max) return false;
    this.active++;
    return true;
  }

  release() {
    if (this.active > 0) this.active--;
  }
}

export const defaultDecoderLimiter = new ConcurrencyLimiter(DEFAULT_MAX_CONCURRENT_DECODERS);

/**
 * Stateful linear resampler using exact integer rational phase stepping (`pos = _posNum / toRate`),
 * so chunked streaming input matches single-shot resampling with zero phase drift or audio stretching.
 */
export class StreamingResampler {
  constructor(fromRate, toRate = TARGET_SAMPLE_RATE) {
    if (!Number.isInteger(fromRate) || fromRate <= 0) {
      throw new AudioDecodeError(`Invalid input sample rate: ${fromRate}`);
    }
    if (!Number.isInteger(toRate) || toRate <= 0) {
      throw new AudioDecodeError(`Invalid output sample rate: ${toRate}`);
    }
    this.fromRate = fromRate;
    this.toRate = toRate;
    this._hasCarry = false;
    this._carry = 0;
    this._posNum = 0;
  }

  /**
   * Exact number of output samples that push() will produce for `inputFrames` input samples
   * without allocating or mutating resampler state.
   */
  estimatePushOutputSamples(inputFrames) {
    if (!Number.isInteger(inputFrames) || inputFrames <= 0) return 0;
    if (this.fromRate === this.toRate) return inputFrames;
    const vLen = (this._hasCarry ? 1 : 0) + inputFrames;
    const maxPosNum = (vLen - 1) * this.toRate;
    if (this._posNum > maxPosNum) return 0;
    return Math.floor((maxPosNum - this._posNum) / this.fromRate) + 1;
  }

  /**
   * Exact number of output samples that flush() will produce without allocating or mutating state.
   */
  estimateFlushOutputSamples() {
    if (this.fromRate === this.toRate || !this._hasCarry || this._posNum >= this.toRate) {
      return 0;
    }
    return Math.floor((this.toRate - 1 - this._posNum) / this.fromRate) + 1;
  }

  push(samples) {
    if (!samples || samples.length === 0) return new Float32Array(0);
    if (this.fromRate === this.toRate) return samples;

    const hasCarry = this._hasCarry;
    const carry = this._carry;
    const vLen = (hasCarry ? 1 : 0) + samples.length;
    const maxPosNum = (vLen - 1) * this.toRate;

    let out;
    if (this._posNum <= maxPosNum) {
      const count = Math.floor((maxPosNum - this._posNum) / this.fromRate) + 1;
      out = new Float32Array(count);
      const fromRate = this.fromRate;
      const toRate = this.toRate;
      let posNum = this._posNum;

      for (let i = 0; i < count; i++) {
        const idx = Math.floor(posNum / toRate);
        const rem = posNum - idx * toRate;
        const a = hasCarry ? (idx === 0 ? carry : samples[idx - 1]) : samples[idx];
        if (rem === 0) {
          out[i] = a;
        } else {
          const nextIdx = idx + 1;
          const b = hasCarry ? samples[nextIdx - 1] : samples[nextIdx];
          out[i] = a + ((b - a) * rem) / toRate;
        }
        posNum += fromRate;
      }
      this._posNum = posNum;
    } else {
      out = new Float32Array(0);
    }

    const nextIdx = Math.floor(this._posNum / this.toRate);
    if (nextIdx < vLen) {
      // Only the final sample is needed as interpolation left-endpoint for the next chunk.
      this._carry = samples[samples.length - 1];
      this._hasCarry = true;
      this._posNum -= (vLen - 1) * this.toRate;
    } else {
      this._hasCarry = false;
      this._carry = 0;
      this._posNum -= vLen * this.toRate;
    }

    return out;
  }

  flush() {
    if (this.fromRate === this.toRate || !this._hasCarry || this._posNum >= this.toRate) {
      this.reset();
      return new Float32Array(0);
    }
    const count = Math.floor((this.toRate - 1 - this._posNum) / this.fromRate) + 1;
    const out = new Float32Array(count);
    out.fill(this._carry);
    this.reset();
    return out;
  }

  reset() {
    this._hasCarry = false;
    this._carry = 0;
    this._posNum = 0;
  }
}

/**
 * Stateful PCM16LE -> 16 kHz mono Float32 streaming decoder.
 * Carries both trailing sub-frame bytes and resampler phase across WebSocket messages.
 */
const PCM_DECODE_SLICE_FRAMES = 2560; // 160 ms at 16 kHz -> bounds transient decode allocation

export class PcmStreamDecoder {
  constructor(channels = 1, sampleRate = TARGET_SAMPLE_RATE) {
    this.channels = channels;
    this.sampleRate = sampleRate;
    this.remainder = Buffer.alloc(0);
    this.resampler = new StreamingResampler(sampleRate, TARGET_SAMPLE_RATE);
  }

  get bufferedBytes() {
    return this.remainder.length;
  }

  /**
   * Exact number of 16 kHz mono Float32 samples that push(buf) / decodeSliced(buf) will emit,
   * computed before allocating any decode buffers so admission and ByteBudget checks run first.
   */
  estimatePushOutputSamples(byteLength) {
    if (!Number.isInteger(byteLength) || byteLength <= 0) return 0;
    const frameBytes = 2 * this.channels;
    const fullFrames = Math.floor((this.remainder.length + byteLength) / frameBytes);
    if (fullFrames === 0) return 0;
    return this.resampler.estimatePushOutputSamples(fullFrames);
  }

  estimateFlushOutputSamples() {
    return this.resampler.estimateFlushOutputSamples();
  }

  _decodeMonoSlice(buf, byteOffset, frames, out) {
    const frameBytes = 2 * this.channels;
    if (this.channels === 1) {
      for (let i = 0; i < frames; i++) {
        out[i] = buf.readInt16LE(byteOffset + i * 2) / 32768.0;
      }
    } else {
      const inv = 1.0 / (32768.0 * this.channels);
      for (let i = 0; i < frames; i++) {
        let sum = 0;
        const base = byteOffset + i * frameBytes;
        for (let c = 0; c < this.channels; c++) {
          sum += buf.readInt16LE(base + c * 2);
        }
        out[i] = sum * inv;
      }
    }
  }

  /**
   * Decode `buf` in bounded slices of at most `maxInputFrames` frames without ever
   * allocating a full-message intermediate Buffer or Float32Array.
   */
  decodeSliced(buf, onSlice, maxInputFrames = PCM_DECODE_SLICE_FRAMES) {
    if (!buf || buf.length === 0) return 0;
    const frameBytes = 2 * this.channels;
    let bufOffset = 0;
    let emittedTotal = 0;

    // 1. Complete a single spanning frame if there was a trailing sub-frame remainder.
    if (this.remainder.length > 0) {
      const need = frameBytes - this.remainder.length;
      if (buf.length < need) {
        this.remainder = Buffer.concat([this.remainder, buf]);
        return 0;
      }
      const bridge = Buffer.allocUnsafe(frameBytes);
      this.remainder.copy(bridge, 0);
      buf.copy(bridge, this.remainder.length, 0, need);
      this.remainder = Buffer.alloc(0);
      bufOffset = need;

      const one = new Float32Array(1);
      this._decodeMonoSlice(bridge, 0, 1, one);
      const out = this.resampler.push(one);
      if (out.length > 0) {
        emittedTotal += out.length;
        onSlice(out);
      }
    }

    // 2. Process full frames directly from `buf` in bounded slices (zero Buffer.concat).
    const remainingBytes = buf.length - bufOffset;
    const fullFrames = Math.floor(remainingBytes / frameBytes);
    const usedBytes = fullFrames * frameBytes;
    const tailOffset = bufOffset + usedBytes;
    if (tailOffset < buf.length) {
      this.remainder = Buffer.from(buf.subarray(tailOffset));
    }

    if (fullFrames === 0) return emittedTotal;

    const sliceCap = Math.max(1, Math.min(fullFrames, maxInputFrames));
    const scratch = new Float32Array(sliceCap);
    let processed = 0;
    while (processed < fullFrames) {
      const count = Math.min(sliceCap, fullFrames - processed);
      this._decodeMonoSlice(buf, bufOffset + processed * frameBytes, count, scratch);
      const inputSlice = count === sliceCap ? scratch : scratch.subarray(0, count);
      const out = this.resampler.push(inputSlice);
      if (out.length > 0) {
        emittedTotal += out.length;
        onSlice(out);
      }
      processed += count;
    }

    return emittedTotal;
  }

  push(buf) {
    if (!buf || buf.length === 0) return new Float32Array(0);
    const estimated = this.estimatePushOutputSamples(buf.length);
    if (estimated === 0) {
      this.decodeSliced(buf, () => {});
      return new Float32Array(0);
    }
    const out = new Float32Array(estimated);
    let pos = 0;
    this.decodeSliced(buf, (slice) => {
      out.set(slice, pos);
      pos += slice.length;
    });
    return pos === out.length ? out : out.subarray(0, pos);
  }

  flush() {
    this.remainder = Buffer.alloc(0);
    return this.resampler.flush();
  }

  reset() {
    this.remainder = Buffer.alloc(0);
    this.resampler.reset();
  }
}

/**
 * Single-shot linear resampler matching StreamingResampler + flush().
 */
export function resampleLinear(samples, fromRate, toRate, { maxOutputSamples } = {}) {
  if (!Number.isInteger(fromRate) || fromRate <= 0 || !Number.isInteger(toRate) || toRate <= 0) {
    throw new AudioDecodeError(`Invalid resample rates: ${fromRate} -> ${toRate}`);
  }
  if (samples.length === 0) return samples;
  if (fromRate === toRate) {
    if (maxOutputSamples !== undefined && samples.length > maxOutputSamples) {
      throw new AudioDecodeError("decoded audio exceeds maximum duration");
    }
    return samples;
  }
  const projected = Math.ceil((samples.length * toRate) / fromRate);
  if (maxOutputSamples !== undefined && projected > maxOutputSamples) {
    throw new AudioDecodeError("decoded audio exceeds maximum duration");
  }
  const r = new StreamingResampler(fromRate, toRate);
  const head = r.push(samples);
  const tail = r.flush();
  if (tail.length === 0) return head;
  if (head.length === 0) return tail;
  return concatFloat32([head, tail]);
}

/**
 * Stateless helper for converting one raw PCM16LE buffer into 16 kHz mono Float32Array.
 * For multi-message non-16 kHz streams, use PcmStreamDecoder to preserve phase across messages.
 */
export function pcm16ToFloat32(buf, channels = 1, sampleRate = TARGET_SAMPLE_RATE, prevRemainder = null) {
  const decoder = new PcmStreamDecoder(channels, sampleRate);
  if (prevRemainder && prevRemainder.length > 0) {
    decoder.remainder = Buffer.from(prevRemainder);
  }
  const head = decoder.push(buf);
  const tail = decoder.resampler.flush();
  const samples = tail.length === 0 ? head : head.length === 0 ? tail : concatFloat32([head, tail]);
  return { samples, remainder: decoder.remainder };
}

/**
 * Concatenate an array of Float32Arrays into one freshly allocated Float32Array.
 */
export function concatFloat32(chunks) {
  let total = 0;
  for (const c of chunks) total += c.length;
  const out = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

function readWavMonoFrame(buf, frameOff, channels, bytesPerSample, bitsPerSample, isFloat) {
  let sum = 0;
  for (let c = 0; c < channels; c++) {
    const p = frameOff + c * bytesPerSample;
    if (isFloat) {
      sum += buf.readFloatLE(p);
    } else if (bitsPerSample === 16) {
      sum += buf.readInt16LE(p) / 32768.0;
    } else if (bitsPerSample === 8) {
      sum += (buf.readUInt8(p) - 128) / 128.0;
    } else if (bitsPerSample === 24) {
      let v = buf[p] | (buf[p + 1] << 8) | (buf[p + 2] << 16);
      if (v & 0x800000) v |= 0xff000000;
      sum += v / 8388608.0;
    } else if (bitsPerSample === 32) {
      sum += buf.readInt32LE(p) / 2147483648.0;
    }
  }
  return sum / channels;
}

/**
 * Fast native RIFF/WAVE decoder supporting PCM (8/16/24/32-bit) and IEEE float (32-bit).
 * Validates geometry, projected duration, and ByteBudget BEFORE allocating output arrays,
 * and resamples in fixed-size blocks so no full-size intermediate array is allocated.
 * Returns null if the buffer is not a standard PCM/float WAV (caller should fall back to ffmpeg).
 */
export function tryParseWav(buf, { maxDurationSec = DEFAULT_MAX_DECODED_SECONDS, byteBudget = null } = {}) {
  if (buf.length < 44) return null;
  if (buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
    return null;
  }

  let hasFmt = false;
  let audioFormat = 0;
  let channels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataStart = -1;
  let dataSize = 0;

  let offset = 12;
  while (offset + 8 <= buf.length) {
    const id = buf.toString("ascii", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    const bodyStart = offset + 8;
    const bodyEnd = Math.min(buf.length, bodyStart + size);

    if (id === "fmt " && size >= 16 && bodyStart + 16 <= buf.length) {
      hasFmt = true;
      audioFormat = buf.readUInt16LE(bodyStart);
      channels = buf.readUInt16LE(bodyStart + 2);
      sampleRate = buf.readUInt32LE(bodyStart + 4);
      bitsPerSample = buf.readUInt16LE(bodyStart + 14);
      // WAVE_FORMAT_EXTENSIBLE carries the real format code in the first 2 bytes of SubFormat (offset +24).
      if (audioFormat === 0xfffe && size >= 40 && bodyStart + 26 <= buf.length) {
        audioFormat = buf.readUInt16LE(bodyStart + 24);
      }
    } else if (id === "data") {
      dataStart = bodyStart;
      dataSize = bodyEnd - bodyStart;
      break;
    }
    // RIFF chunks are word-aligned (padded to even byte boundary).
    offset = bodyStart + size + (size & 1);
  }

  if (!hasFmt) return null;
  const isPcm = audioFormat === 1 && (bitsPerSample === 8 || bitsPerSample === 16 || bitsPerSample === 24 || bitsPerSample === 32);
  const isFloat = audioFormat === 3 && bitsPerSample === 32;
  if (!isPcm && !isFloat) return null;

  if (channels < 1 || channels > MAX_WAV_CHANNELS) {
    throw new AudioDecodeError(`WAV channel count out of range (${channels}; allowed 1..${MAX_WAV_CHANNELS})`);
  }
  if (sampleRate < MIN_WAV_SAMPLE_RATE || sampleRate > MAX_WAV_SAMPLE_RATE) {
    throw new AudioDecodeError(
      `WAV sample rate out of range (${sampleRate} Hz; allowed ${MIN_WAV_SAMPLE_RATE}..${MAX_WAV_SAMPLE_RATE} Hz)`
    );
  }
  if (dataStart < 0) {
    throw new AudioDecodeError("WAV file is missing a data chunk");
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameBytes = bytesPerSample * channels;
  const numFrames = Math.floor(dataSize / frameBytes);
  const durationSec = numFrames / sampleRate;
  const maxSamples = Math.floor(maxDurationSec * TARGET_SAMPLE_RATE);
  const projectedSamples =
    sampleRate === TARGET_SAMPLE_RATE ? numFrames : Math.ceil((numFrames * TARGET_SAMPLE_RATE) / sampleRate);

  if (durationSec > maxDurationSec || projectedSamples > maxSamples) {
    throw new AudioDecodeError(
      `decoded audio exceeds maximum duration of ${maxDurationSec}s (got ${durationSec.toFixed(1)}s)`
    );
  }

  if (numFrames === 0 || projectedSamples === 0) {
    return { samples: new Float32Array(0), durationSec: 0, reservedBytes: 0 };
  }

  const neededBytes = projectedSamples * 4;
  if (byteBudget && !byteBudget.tryReserve(neededBytes)) {
    throw new AudioBusyError("Server audio buffer limit exceeded");
  }

  try {
    const out = new Float32Array(projectedSamples);
    let outPos = 0;

    if (sampleRate === TARGET_SAMPLE_RATE) {
      for (let i = 0; i < numFrames; i++) {
        out[i] = readWavMonoFrame(buf, dataStart + i * frameBytes, channels, bytesPerSample, bitsPerSample, isFloat);
      }
      outPos = numFrames;
    } else {
      const resampler = new StreamingResampler(sampleRate, TARGET_SAMPLE_RATE);
      const blockLen = Math.min(numFrames, WAV_RESAMPLE_BLOCK_FRAMES);
      const block = new Float32Array(blockLen);
      let frameIdx = 0;
      while (frameIdx < numFrames) {
        const count = Math.min(blockLen, numFrames - frameIdx);
        for (let i = 0; i < count; i++) {
          block[i] = readWavMonoFrame(
            buf,
            dataStart + (frameIdx + i) * frameBytes,
            channels,
            bytesPerSample,
            bitsPerSample,
            isFloat
          );
        }
        const resampled = resampler.push(count === blockLen ? block : block.subarray(0, count));
        if (resampled.length > 0) {
          const take = Math.min(resampled.length, out.length - outPos);
          out.set(resampled.subarray(0, take), outPos);
          outPos += take;
        }
        frameIdx += count;
      }
      const tail = resampler.flush();
      if (tail.length > 0 && outPos < out.length) {
        const take = Math.min(tail.length, out.length - outPos);
        out.set(tail.subarray(0, take), outPos);
        outPos += take;
      }
    }

    const samples = outPos === out.length ? out : out.subarray(0, outPos);
    return {
      samples,
      durationSec: samples.length / TARGET_SAMPLE_RATE,
      reservedBytes: byteBudget ? neededBytes : 0,
    };
  } catch (err) {
    if (byteBudget) byteBudget.release(neededBytes);
    throw err;
  }
}

function copyF32leChunksToFloat32(chunks, sampleCount) {
  const samples = new Float32Array(sampleCount);
  const targetBytes = sampleCount * 4;
  if (IS_LITTLE_ENDIAN) {
    const dst = new Uint8Array(samples.buffer, samples.byteOffset, targetBytes);
    let offset = 0;
    for (const chunk of chunks) {
      if (offset >= targetBytes) break;
      const take = Math.min(chunk.length, targetBytes - offset);
      dst.set(chunk.subarray(0, take), offset);
      offset += take;
    }
    return samples;
  }

  // Big-endian fallback without concatenating all chunks.
  const carry = Buffer.alloc(4);
  let carryLen = 0;
  let outIdx = 0;
  for (const chunk of chunks) {
    let pos = 0;
    while (pos < chunk.length && outIdx < sampleCount) {
      if (carryLen > 0) {
        const need = 4 - carryLen;
        const take = Math.min(need, chunk.length - pos);
        chunk.copy(carry, carryLen, pos, pos + take);
        carryLen += take;
        pos += take;
        if (carryLen === 4) {
          samples[outIdx++] = carry.readFloatLE(0);
          carryLen = 0;
        }
      } else if (chunk.length - pos >= 4) {
        samples[outIdx++] = chunk.readFloatLE(pos);
        pos += 4;
      } else {
        const rem = chunk.length - pos;
        chunk.copy(carry, 0, pos, chunk.length);
        carryLen = rem;
        pos = chunk.length;
      }
    }
  }
  return samples;
}

/**
 * Decode arbitrary audio bytes (mp3, m4a, ogg, flac, webm, opus, non-PCM WAV) using ffmpeg.
 * Writes input to a bounded private temp file (so seekable containers like M4A with trailing moov work)
 * and cleans it up unconditionally. Enforces concurrency (holding the decoder slot until child close),
 * ByteBudget reservations before allocation, duration, stderr, timeout, and abort limits.
 */
export async function decodeWithFfmpeg(
  buf,
  {
    maxDurationSec = DEFAULT_MAX_DECODED_SECONDS,
    signal,
    limiter = defaultDecoderLimiter,
    timeoutMs = FFMPEG_TIMEOUT_MS,
    ffmpegBin = "ffmpeg",
    tmpRoot = os.tmpdir(),
    byteBudget = null,
  } = {}
) {
  if (signal?.aborted) {
    throw new AudioAbortedError();
  }
  if (!limiter.tryAcquire()) {
    throw new AudioBusyError();
  }

  let tmpDir = null;
  let reservedOutBytes = 0;
  let reservedSamplesBytes = 0;

  const releaseOutBudget = () => {
    if (byteBudget && reservedOutBytes > 0) {
      byteBudget.release(reservedOutBytes);
      reservedOutBytes = 0;
    }
  };

  try {
    tmpDir = await fs.promises.mkdtemp(path.join(tmpRoot, "stream-asr-dec-"));
    const tmpFile = path.join(tmpDir, "input.bin");
    await fs.promises.writeFile(tmpFile, buf, { mode: 0o600 });

    if (signal?.aborted) {
      throw new AudioAbortedError();
    }

    const maxSamples = Math.floor(maxDurationSec * TARGET_SAMPLE_RATE);
    const maxOutputBytes = maxSamples * 4;

    return await new Promise((resolve, reject) => {
      const proc = spawn(
        ffmpegBin,
        [
          "-hide_banner",
          "-nostdin",
          "-v",
          "error",
          "-i",
          tmpFile,
          "-vn",
          "-sn",
          "-dn",
          "-f",
          "f32le",
          "-ac",
          "1",
          "-ar",
          String(TARGET_SAMPLE_RATE),
          "pipe:1",
        ],
        { stdio: ["ignore", "pipe", "pipe"] }
      );

      const outChunks = [];
      const errChunks = [];
      let outBytes = 0;
      let errBytes = 0;
      let settled = false;
      let pendingErr = null;

      const clearControls = () => {
        clearTimeout(timer);
        if (signal && onAbort) {
          signal.removeEventListener("abort", onAbort);
        }
      };

      const finish = (err, result) => {
        if (settled) return;
        settled = true;
        clearControls();
        if (err) reject(err);
        else resolve(result);
      };

      // Kill child and wait for actual child close before settling so the decoder slot
      // and temp dir are never released while ffmpeg is still alive.
      const killForError = (err) => {
        if (!pendingErr) pendingErr = err;
        clearControls();
        outChunks.length = 0;
        releaseOutBudget();
        try {
          proc.stdout?.destroy();
        } catch {
          // ignore
        }
        try {
          proc.stderr?.destroy();
        } catch {
          // ignore
        }
        if (proc.pid === undefined) {
          finish(pendingErr);
          return;
        }
        try {
          proc.kill("SIGKILL");
        } catch {
          // ignore
        }
      };

      const onAbort = () => {
        killForError(new AudioAbortedError());
      };

      const timer = setTimeout(() => {
        killForError(new AudioDecodeError("ffmpeg timed out while decoding audio"));
      }, timeoutMs);
      timer.unref?.();

      if (signal) {
        if (signal.aborted) {
          killForError(new AudioAbortedError());
        } else {
          signal.addEventListener("abort", onAbort, { once: true });
        }
      }

      proc.on("error", (err) => {
        const decodeErr = new AudioDecodeError(`ffmpeg unavailable: ${err.message}`);
        if (proc.pid === undefined) {
          finish(pendingErr || decodeErr);
        } else {
          killForError(decodeErr);
        }
      });

      proc.stdout.on("data", (chunk) => {
        if (settled || pendingErr) return;
        if (outBytes + chunk.length > maxOutputBytes) {
          killForError(new AudioDecodeError(`decoded audio exceeds maximum duration of ${maxDurationSec}s`));
          return;
        }
        if (byteBudget && !byteBudget.tryReserve(chunk.length)) {
          killForError(new AudioBusyError("Server audio buffer limit exceeded"));
          return;
        }
        reservedOutBytes += chunk.length;
        outBytes += chunk.length;
        outChunks.push(chunk);
      });

      proc.stderr.on("data", (chunk) => {
        if (errBytes >= MAX_FFMPEG_STDERR_BYTES) return;
        const remaining = MAX_FFMPEG_STDERR_BYTES - errBytes;
        const slice = chunk.length <= remaining ? chunk : chunk.subarray(0, remaining);
        errChunks.push(slice);
        errBytes += slice.length;
      });

      proc.on("close", (code) => {
        if (settled) return;
        if (pendingErr) {
          outChunks.length = 0;
          releaseOutBudget();
          finish(pendingErr);
          return;
        }
        if (code !== 0) {
          outChunks.length = 0;
          releaseOutBudget();
          const msg = Buffer.concat(errChunks).toString("utf8").trim() || `exit code ${code}`;
          finish(new AudioDecodeError(`could not decode audio: ${msg}`));
          return;
        }
        const count = Math.floor(outBytes / 4);
        if (count > maxSamples) {
          outChunks.length = 0;
          releaseOutBudget();
          finish(new AudioDecodeError(`decoded audio exceeds maximum duration of ${maxDurationSec}s`));
          return;
        }

        const sampleBytes = count * 4;
        if (sampleBytes > 0 && byteBudget) {
          if (!byteBudget.tryReserve(sampleBytes)) {
            outChunks.length = 0;
            releaseOutBudget();
            finish(new AudioBusyError("Server audio buffer limit exceeded"));
            return;
          }
          reservedSamplesBytes = sampleBytes;
        }

        const samples = copyF32leChunksToFloat32(outChunks, count);
        outChunks.length = 0;
        releaseOutBudget();

        // Transfer sample budget ownership to caller (caller releases after inference IPC settles).
        const transferredBytes = reservedSamplesBytes;
        reservedSamplesBytes = 0;
        finish(null, {
          samples,
          durationSec: samples.length / TARGET_SAMPLE_RATE,
          reservedBytes: transferredBytes,
        });
      });
    });
  } finally {
    releaseOutBudget();
    if (byteBudget && reservedSamplesBytes > 0) {
      byteBudget.release(reservedSamplesBytes);
      reservedSamplesBytes = 0;
    }
    if (tmpDir) {
      await fs.promises.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
    }
    limiter.release();
  }
}

/**
 * Decode an uploaded audio file into 16 kHz mono Float32Array.
 * Enforces the same decoded-duration cap and optional ByteBudget for both native WAV and FFmpeg paths.
 */
export async function decodeAudioBuffer(buf, opts = {}) {
  if (!buf || buf.length === 0) {
    return { samples: new Float32Array(0), durationSec: 0, reservedBytes: 0 };
  }
  const wav = tryParseWav(buf, opts);
  if (wav) return wav;
  return decodeWithFfmpeg(buf, opts);
}
