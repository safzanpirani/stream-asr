# stream-asr Wire Protocol (v2)

**Protocol Version:** `2` (reported in every WebSocket `ready` frame and in `GET /health` as `protocol_version: 2`).

This document specifies the WebSocket streaming protocol and HTTP batch API served by `stream-asr` (default port `8096`).

## Endpoints

The server binds to `STREAM_ASR_HOST:STREAM_ASR_PORT` (default `127.0.0.1:8096`). There is no authentication: expose it only on a private network such as a tailnet.

| Method / Upgrade | Path | Purpose |
| --- | --- | --- |
| `WS` | `/v1/stream` (alias: `/`) | Real-time streaming speech-to-text |
| `POST` | `/v1/audio/transcriptions` | OpenAI-compatible batch transcription |
| `GET` | `/health` | Readiness (`200` when ready, `503` when recovering or wedged), protocol version, device/backend info, active queue depth |
| `GET` | `/v1/models` | OpenAI-compatible model list |

---

## Protocol Version 2 Client Contract

Clients migrating from v1 must handle these breaking/behavioral updates:

1. **Version field**: `ready` (and `GET /health`) include `"protocol_version": 2`.
2. **Utterance scoping (`utterance_id`)**: `ready` replaces `session_id` with a server-unique, strictly monotonic per-connection `utterance_id` (`<conn_seq>-<rand_hex>-<utterance_seq>`), and every utterance-scoped event (`ready`, `partial`, `final`, `cancelled`, and terminal `error`) carries `"utterance_id"`. Clients should match incoming events against their current `utterance_id`. Unscoped `end`/`cancel` (omitting `utterance_id`) targets whichever utterance is currently active on the socket, so clients reusing a socket across utterances **must** include `"utterance_id"` on `end` and `cancel`.
3. **Harmless duplicate/late `end` and `cancel`**: Sending `end` when no utterance is active, after `end` was already accepted, or with a mismatched `utterance_id` is a silent no-op (no fabricated unscoped `final`). Sending `cancel` when no utterance is active or with a mismatched `utterance_id` is a silent no-op; sending `cancel` **after `end` while finalizing** cancels finalization and emits `cancelled`.
4. **Validation vs. terminal errors**: Every `error` frame includes `"terminal": boolean`.
   - `"terminal": false` (no `utterance_id`): request/protocol validation or pre-start admission error (`invalid_json`, `invalid_message`, `unknown_type`, `invalid_geometry`, `invalid_final_mode`, `invalid_audio_format`, `invalid_vocabulary`, `server_busy`, `engine_unhealthy`, `start_error`). An already-running utterance is **not** terminated by a validation or rejected replacement `start` error.
   - `"terminal": true` (includes `utterance_id`): the started utterance has terminated; no further `partial` or terminal events will arrive for that `utterance_id`.
5. **Explicit `start` required after terminal error or failed idle `start`**: After any terminal utterance error, a failed implicit start, or a failed explicit `start` while no utterance is active, leftover binary audio frames are ignored until the client sends a fresh valid `{"type":"start", ...}`. Leftover audio never implicitly starts a new utterance.

---

## WebSocket Streaming (`/v1/stream`)

One WebSocket connection can run one utterance and close, or stay open and run multiple utterances back-to-back.

### 1. Client -> Server: `start` (optional JSON text frame)

Send before binary audio to configure an utterance. On a fresh connection or after a normal `final`/`cancelled`, omitting `start` causes the first binary frame to implicitly start an utterance with server defaults. After any terminal error, failed implicit start, or failed explicit `start` when idle, an explicit `start` is **required** before binary audio is accepted again.

```json
{
  "type": "start",
  "sample_rate": 16000,
  "channels": 1,
  "encoding": "pcm_s16le",
  "vocabulary": ["Tailscale", "Kubernetes", "Hex"],
  "left_ms": 4000,
  "chunk_ms": 160,
  "right_ms": 80,
  "final_mode": "hybrid"
}
```

| Field | Type | Default | Constraints |
| --- | --- | --- | --- |
| `type` | `"start"` | required | Starts (or restarts) an utterance on this socket |
| `sample_rate` | integer | `16000` | `8000..96000`; `16000` is the zero-resample fast path; other rates use a stateful streaming resampler flushed on `end` |
| `channels` | integer | `1` | `1` (mono) or `2` (downmixed to mono) |
| `encoding` | string | `"pcm_s16le"` | Signed 16-bit little-endian PCM |
| `vocabulary` | `string[]` | `[]` | Custom terms for Parakeet vocabulary biasing (`hotwords` accepted as an alias; merged and deduplicated; max `512` unique terms and `16 KiB` total UTF-8 bytes) |
| `left_ms` | integer | `4000` | Multiple of `80` in `800..5600`. `4000` avoided a 2.6x slowdown above 64 frames on a GTX 1080 under Vulkan |
| `chunk_ms` | integer | `160` | One of `80`, `160`, `560`, `1040` (model encoder menu) |
| `right_ms` | integer | `80` | One of `0`, `80`, `160`, `240`, `320`, `560`, `1040` (model encoder menu) |
| `final_mode` | string | `"hybrid"` | `"hybrid"` (offline full-context final if audio `<= 5000 ms`, else stream finalize), `"stream"` (always `stream.finalize()`), or `"offline"` (always full-clip offline pass on `end`) |

`start` validates parameters **and** checks server admission (engine health and queue capacity, accounting for the active utterance's own queue slot if it is still queued) before cancelling an active utterance: a malformed or rejected `start` (such as `invalid_geometry`, `invalid_vocabulary`, `server_busy`, or `engine_unhealthy`) returns a non-terminal error (`terminal: false`, no `utterance_id`) and leaves the active utterance untouched. If no utterance is active when `start` fails, subsequent binary frames are ignored until a valid `start` succeeds. When validation and admission succeed while a previous utterance is still running, the server immediately cancels the previous utterance (emitting `{"type":"cancelled","utterance_id":"<prev>"}`) before emitting `ready` for the new `utterance_id`.

### 2. Server -> Client: `ready` (JSON text frame)

Sent immediately upon `start` (or on implicit start from the first binary frame).

```json
{
  "type": "ready",
  "protocol_version": 2,
  "utterance_id": "1-a1b2c3d4-1",
  "model": "parakeet-unified-en-0.6b",
  "backend": "Vulkan0",
  "sample_rate": 16000,
  "left_ms": 4000,
  "chunk_ms": 160,
  "right_ms": 80,
  "final_mode": "hybrid",
  "queued": false
}
```

- `protocol_version`: integer wire protocol version (`2`).
- `utterance_id`: opaque string identifying this utterance on all subsequent `partial`, `final`, `cancelled`, and terminal `error` frames. Strictly monotonic per WebSocket connection and unique across the server's lifetime.
- `queued: true` means another utterance, a batch request, or worker recovery currently occupies the GPU lease. The client does **not** need to wait to send audio: binary PCM frames are buffered privately for this utterance and processed in FIFO order once a ready worker lease opens (subject to `STREAM_ASR_QUEUE_WAIT_TIMEOUT_MS`).
- If the server queue is full or the inference worker is wedged, `start` fails before buffering with a non-terminal `error` (`terminal: false`, `code: "server_busy"` or `"engine_unhealthy"`, no `utterance_id`).

### 3. Client -> Server: Audio Frames (binary WebSocket frames)

Send raw PCM16LE bytes (mono 16 kHz = 32,000 bytes/second; e.g., 40 ms = 1,280 bytes, 100 ms = 3,200 bytes).

- Arbitrary frame sizes are supported, including frames that split across a 2-byte sample boundary (the server carries any trailing byte and resampler phase into the next frame and flushes on `end`).
- Only frames that yield accepted audio samples refresh the utterance's inactivity timer.
- Maximum utterance length defaults to 300 seconds (`STREAM_ASR_MAX_SESSION_SECONDS`).
- Binary frames sent after `end` while finalizing are ignored.
- Binary frames sent after a terminal utterance `error` (or failed implicit start) are ignored until a fresh `start` succeeds.

### 4. Server -> Client: `partial` (JSON text frame)

Best-effort incremental hypothesis emitted when the normalized streaming snapshot (`text`, `committed`, or `tentative`) changes, including stable-prefix promotions where `text` stays unchanged and retractions back to `""`. Partials are **best-effort**: they may be dropped under per-socket outgoing buffer backpressure (`1 MiB`), are not emitted after `end` is received, and are omitted when a queued utterance takes the offline finalization shortcut (already ended before acquiring the GPU lease).

```json
{
  "type": "partial",
  "utterance_id": "1-a1b2c3d4-1",
  "text": "Hello, how's it going",
  "committed": "Hello, how's",
  "tentative": " it going",
  "revision": 3,
  "audio_ms": 1520
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `utterance_id` | string | Utterance ID from `ready` |
| `text` | string | Full current trimmed hypothesis for this utterance (may retract to `""`) |
| `committed` | string | Append-only stable prefix (`stable_prefix` commit policy) |
| `tentative` | string | Volatile suffix that may revise on later audio; preserves the joining whitespace separator so `committed + tentative === text` |
| `revision` | integer | Per-utterance monotonic stream revision counter from `transcribe.cpp`; may skip values when multiple decode steps run in one feed or produce no snapshot change |
| `audio_ms` | integer | Milliseconds of audio fed to the engine so far |

Clients that only want live text display can render `text` directly. Clients that want stable/unstable styling can concatenate `committed + tentative` without inserting extra spaces.

### 5. Client -> Server: `end` (JSON text frame)

Signals the end of speech for the current utterance. The server flushes any buffered resampler state, stops the inactivity timer, and starts the finalize deadline timer.

```json
{ "type": "end", "utterance_id": "1-a1b2c3d4-1" }
```

- `utterance_id` is optional; when provided, `end` applies only if it matches the currently active utterance. When omitted, `end` targets whichever utterance is currently active on the socket, so reused connections **must** include `utterance_id` to prevent a late `end` from finishing a subsequent utterance.
- Duplicate, late, idle (no active utterance), or mismatched `end` messages are harmless no-ops and do not emit a fabricated `final`.

### 6. Server -> Client: `final` (JSON text frame)

Sent once the utterance finishes after `end`. The GPU lease is released before or as this message is sent.

```json
{
  "type": "final",
  "utterance_id": "1-a1b2c3d4-1",
  "text": "Hello, how's it going?",
  "audio_ms": 3630,
  "finalize_ms": 77,
  "final_mode": "offline"
}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `utterance_id` | string | Utterance ID from `ready` |
| `text` | string | Final trimmed transcript (may be `""` for silence or empty audio) |
| `audio_ms` | integer | Total utterance audio length in milliseconds |
| `finalize_ms` | integer | Server-side finalization compute time in milliseconds |
| `final_mode` | string | Actual finalization path used: `"offline"`, `"stream"`, or `"empty"` |

After `final`, the client may close the socket or begin another utterance on the same socket.

### 7. Optional Control Messages and Terminal Event Guarantee

On an open WebSocket connection, every started utterance (every `ready`) emits **exactly one terminal event** carrying its `utterance_id`: `final`, `cancelled`, or `error` with `"terminal": true`. Once a terminal event is emitted for an utterance, no further `partial` or terminal events are ever emitted for that `utterance_id`, and timers are isolated per utterance. **Transport caveat:** if the connection closes or is terminated by transport/backpressure conditions (client disconnect, slow-client close `1008`, internal/socket error `1011`, or server shutdown `1001`), the utterance is cancelled immediately without a terminal JSON frame.

- **Cancel utterance**:
  - Client -> Server: `{"type": "cancel"}` (optional `"utterance_id": "<id>"`)
  - Server -> Client (when an active matching utterance is cancelled): `{"type": "cancelled", "utterance_id": "1-a1b2c3d4-1"}`
  - Emitted immediately — including when the utterance is still queued in FIFO or **after `end` while finalizing**. Removes queued utterances from the queue without waiting their turn, discards buffered audio, aborts offline work cooperatively, applies a short cancel grace (`STREAM_ASR_CANCEL_GRACE_MS`, default `500` ms) before killing a stuck stream call (client cancellations never count toward the worker restart breaker), and releases the GPU lease.
  - Sending `cancel` when no utterance is active (or with a mismatched `utterance_id`) is a harmless no-op. Omitting `utterance_id` cancels whichever utterance is currently active on the socket, so reused connections **must** include `utterance_id` to avoid cancelling a later utterance with a late `cancel`.
- **Keepalive**:
  - Client -> Server: `{"type": "ping"}`
  - Server -> Client: `{"type": "pong"}` (connection-level, no `utterance_id`)

### 8. Server -> Client: `error` (JSON text frame)

Non-terminal validation / pre-start error (no `utterance_id`; active utterance, if any, keeps running):

```json
{
  "type": "error",
  "terminal": false,
  "code": "invalid_geometry",
  "message": "chunk_ms must be one of 80, 160, 560, 1040"
}
```

Terminal utterance error (includes `utterance_id`; client must send a fresh `start` before sending more audio):

```json
{
  "type": "error",
  "utterance_id": "1-a1b2c3d4-1",
  "terminal": true,
  "code": "idle_timeout",
  "message": "Utterance timed out waiting for audio or end"
}
```

Error codes:
- Non-terminal (`terminal: false`, no `utterance_id`): `invalid_json`, `invalid_message`, `unknown_type`, `invalid_geometry`, `invalid_final_mode`, `invalid_audio_format`, `invalid_vocabulary`, `server_busy` (pre-start), `engine_unhealthy` (pre-start), `start_error`.
- Terminal (`terminal: true`, includes `utterance_id`): `session_too_long`, `idle_timeout`, `queue_timeout`, `lease_timeout`, `finalize_timeout`, `inference_timeout`, `inference_error`, `server_busy` (mid-utterance buffer limit), `engine_unhealthy` (worker crash/recovery failure).

### Concurrency, Deadlines, and Backpressure

- Multiple simultaneous WebSocket connections and HTTP requests are serialized via a bounded FIFO lease queue (`STREAM_ASR_MAX_QUEUE_DEPTH`, default `8`). Waiters are promoted only when a ready worker exists (never during recovery, while their queue deadline remains active). Excess work is rejected with `server_busy` / HTTP `503` before buffering.
- Each active stream is bound to its worker generation: if the inference worker crashes between feeds, the utterance fails immediately with terminal `engine_unhealthy` and releases its lease.
- Each utterance enforces four independent wall-clock deadlines:
  1. **Idle timeout** (`STREAM_ASR_IDLE_TIMEOUT_MS`, default `60000` ms): refreshed only when accepted audio samples arrive; cleared on `end`.
  2. **Queue wait timeout** (`STREAM_ASR_QUEUE_WAIT_TIMEOUT_MS`, default `60000` ms): max time waiting in the FIFO queue before acquiring a ready worker lease (`queue_timeout`).
  3. **Max lease duration** (`STREAM_ASR_MAX_LEASE_MS`, default `360000` ms): hard wall-clock cap on holding the GPU lease (`lease_timeout`).
  4. **Finalize timeout** (`STREAM_ASR_FINALIZE_TIMEOUT_MS`, default `30000` ms): wall-clock cap from `end` (once leased) until final output (`finalize_timeout`).
- Global caps bound concurrent WS connections (`16`), concurrent HTTP uploads (`4`), concurrent FFmpeg decoders (`2`, held until child close), aggregate buffered bytes (`128 MiB`, reserved before decoding/allocation, coalesced into fixed 160 ms blocks on WS, held through IPC completion, and dropped before release), and per-socket outgoing buffer (`1 MiB`, checked against `ws.bufferedAmount + payloadBytes` before every send; droppable frames such as `partial` and `pong` are dropped when over cap, while exceeding on a non-droppable frame stops input and closes only that connection with close code `1008` without a terminal JSON frame).
- Closing a WebSocket immediately cancels any in-flight utterance without a terminal JSON frame and releases the lease (client cancellations never trip the permanent `wedged` worker restart breaker).

---

## HTTP Batch API

### `POST /v1/audio/transcriptions`

OpenAI-compatible `multipart/form-data` endpoint, queued on the same FIFO engine lease.

| Form field | Required | Description |
| --- | --- | --- |
| `file` | yes | Audio file. Standard PCM/float WAV is decoded natively in JS after validating geometry, duration, and byte budget; other formats (MP3, M4A including trailing-`moov`, OGG, FLAC, WebM, Opus) are decoded via `ffmpeg` using a bounded private temp file to 16 kHz mono |
| `model` | no | Ignored for compatibility (always uses `parakeet-unified-en-0.6b`) |
| `language` | no | Accepted for compatibility (Parakeet Unified EN is English) |
| `response_format` | no | `"json"` (default), `"verbose_json"`, or `"text"` |
| `vocabulary` | no | Optional biasing terms as a JSON array (`["Hex","Tailscale"]`) or comma-separated string (`hotwords` alias accepted; max `512` unique terms and `16 KiB` total UTF-8 bytes; violations return HTTP `400`) |
| `prompt` | no | Accepted for OpenAI client compatibility (Parakeet uses `vocabulary` rather than text prompts) |

Behavior notes:
- Multipart parsing runs in a single pass directly over the upload buffer (supporting both CRLF and LF-only delimiters) and enforces explicit caps: max `32` parts, max `16 KiB` headers per part, max `64 KiB` per non-file form field, and max `128` UTF-8 bytes boundary length. Violations return HTTP `400`.
- Both WAV and FFmpeg decoding enforce the same decoded-duration cap (`STREAM_ASR_MAX_AUDIO_SECONDS`, default `600` s) and reserve against the global byte budget before allocating sample arrays.
- Oversize uploads receive HTTP `413` with `Connection: close` (checked up front via `Content-Length` and flushed cleanly on streaming overflow).
- Watchdog timeouts on offline inference return HTTP `504` (even when the worker aborts cooperatively or emits a late reply after the deadline).
- Disconnecting an HTTP client aborts upload reading, FFmpeg decoding, FIFO queue wait, and in-flight offline GPU inference cooperatively.

Responses:
- `json`: `{"text": "..."}`
- `text`: plain UTF-8 text (`text/plain`)
- `verbose_json`:
  ```json
  {
    "task": "transcribe",
    "language": "en",
    "duration": 1.867,
    "text": "Hi, how's it going?",
    "words": [
      { "word": "Hi,", "start": 1.28, "end": 1.36 }
    ]
  }
  ```

### `GET /health`

Returns HTTP `200` when the supervised inference worker is ready, or HTTP `503` when the engine is starting, recovering from a hung/crashed worker, or wedged:

```json
{
  "ok": true,
  "protocol_version": 2,
  "state": "ready",
  "model": "parakeet-unified-en-0.6b",
  "backend": "Vulkan0",
  "device": "NVIDIA GeForce GTX 1080",
  "supports_streaming": true,
  "supports_vocabulary": true,
  "active_connections": 0,
  "active_uploads": 0,
  "active_decoders": 0,
  "buffered_bytes": 0,
  "busy": false,
  "queue_depth": 0,
  "defaults": {
    "left_ms": 4000,
    "chunk_ms": 160,
    "right_ms": 80,
    "final_mode": "hybrid",
    "hybrid_max_ms": 5000
  }
}
```

### `GET /v1/models`

Returns an OpenAI `list` object containing `parakeet-unified-en-0.6b`.
