# stream-asr

A small speech-to-text server for dictation apps. It runs NVIDIA's Parakeet Unified English 0.6B
through [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) on a GPU box, and gives
clients two ways in:

- **WebSocket streaming** (`/v1/stream`): send 16 kHz PCM while the user talks, get live partials,
  then a final transcript about 0.1 s after the last audio.
- **OpenAI-style batch** (`POST /v1/audio/transcriptions`): upload a WAV (or anything `ffmpeg`
  reads) and get `json`, `verbose_json` or `text` back.

The point is to keep dictation off a laptop: the laptop records and pastes, a desktop GPU does the
inference. It was built as the server for a fork of [Hex](https://github.com/safzanpirani/hex)
(branch `feat/remote-endpoints`), but any client that speaks [PROTOCOL.md](PROTOCOL.md) works.

## Numbers

Measured on a GTX 1080 (8 GB, Vulkan) over Tailscale, 8 real dictation clips streamed at 1x speed:

| | |
|---|---|
| First partial after speech starts | ~0.2 s (119–281 ms) |
| Final transcript after the last audio | ~0.09 s (74–115 ms) |
| VRAM, resident | ~720 MiB |

## Requirements

- Linux with a Vulkan-capable GPU (CPU works through `STREAM_ASR_BACKEND`, slower)
- Node.js 22 or newer
- `ffmpeg` on `PATH` for non-WAV batch uploads
- The model: `parakeet-unified-en-0.6b-Q8_0.gguf` (697 MB) from
  [handy-computer/parakeet-unified-en-0.6b-gguf](https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf)

## Quick start

```sh
git clone https://github.com/safzanpirani/stream-asr ~/stream-asr
cd ~/stream-asr
npm install --omit=dev

mkdir -p ~/models/parakeet-unified-en-0.6b
curl -L -o ~/models/parakeet-unified-en-0.6b/parakeet-unified-en-0.6b-Q8_0.gguf \
  https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf/resolve/main/parakeet-unified-en-0.6b-Q8_0.gguf

STREAM_ASR_MODEL=~/models/parakeet-unified-en-0.6b/parakeet-unified-en-0.6b-Q8_0.gguf npm start
curl -fsS http://127.0.0.1:8096/health
```

The server binds to `127.0.0.1` by default and has **no authentication**. To reach it from another
machine, bind it to a private interface you trust (a Tailscale or WireGuard address), never to a
public one: `STREAM_ASR_HOST=<tailscale-ip>`.

## Running as a service

`deploy/stream-asr.service` is a systemd user unit that expects the repo at `~/stream-asr` and the
model at the path above. Machine-specific settings go in `~/.config/stream-asr/env`, which the
unit reads last:

```sh
mkdir -p ~/.config/stream-asr
cat > ~/.config/stream-asr/env <<'EOF'
STREAM_ASR_HOST=<tailscale-ip>
# Only if node is not in ~/.local/bin, /usr/local/bin or /usr/bin:
# PATH=/path/to/node/bin:/usr/local/bin:/usr/bin:/bin
EOF
cp deploy/stream-asr.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now stream-asr.service
journalctl --user -u stream-asr.service -f
```

`deploy/deploy.sh` does the same from another machine over ssh: it copies the server and tests,
installs dependencies, runs the test suite on the server, backs up and replaces the unit,
restarts it and waits for `/health`.

```sh
STREAM_ASR_SSH_HOST=<ssh-host> STREAM_ASR_HEALTH_URL=http://<host>:8096/health ./deploy/deploy.sh
```

## Client examples

Stream WAV files at 1x real time and print partials, latency and the final text (no dependencies;
Node 22+ or Bun):

```sh
STREAM_ASR_URL=ws://<host>:8096/v1/stream node client/stream-wav.mjs clip1.wav clip2.wav
node client/stream-wav.mjs --url ws://<host>:8096/v1/stream --http-test --concurrency-test clip.wav
node client/stream-wav.mjs --chunk-ms 160 --right-ms 160 --vocab "Tailscale,Kubernetes" clip.wav
```

Batch:

```sh
curl -fsS -X POST http://<host>:8096/v1/audio/transcriptions \
  -F "file=@clip.wav" -F "model=parakeet-unified-en-0.6b" -F "response_format=json"
```

## How it works

- `server/index.mjs`: HTTP and WebSocket server, connection limits, backpressure, `/health`.
- `server/engine.mjs`: supervises one inference worker; a FIFO lease queue gives the GPU to one
  utterance at a time, with a global byte budget, per-utterance deadlines and exactly one terminal
  message per utterance.
- `server/worker.mjs`: a child process that owns the model and GPU session. A stuck call is killed
  and the worker respawned; a crash loop marks the server unhealthy instead of spinning.
- `server/audio.mjs`: streaming PCM resampler, a strict WAV parser, and a bounded `ffmpeg` decoder.

### Streaming settings

Parakeet Unified uses 80 ms encoder frames. Buffered streaming takes `chunk_ms` from
{80, 160, 560, 1040} and `right_ms` from {0, 80, 160, 240, 320, 560, 1040}.

- `left_ms = 4000`: on a GTX 1080 under Vulkan, 5600 ms of left context hit a 2.6x slowdown
  (per-chunk compute ~170 ms vs ~66 ms). Re-measure on other GPUs.
- `chunk_ms = 160`, `right_ms = 80`: 240 ms of lookahead, first partials under 300 ms.
- `final_mode = hybrid`: clips up to 5 s (`hybrid_max_ms`) get a full offline pass on `end` for
  better accuracy; longer clips finalize the stream. Clients can override all four per utterance.

## Configuration

All settings are environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `STREAM_ASR_HOST` | `127.0.0.1` | Bind address |
| `STREAM_ASR_PORT` | `8096` | Listen port |
| `STREAM_ASR_MODEL` | (unit: `~/models/parakeet-unified-en-0.6b/parakeet-unified-en-0.6b-Q8_0.gguf`) | GGUF model path |
| `STREAM_ASR_BACKEND` | `vulkan` | transcribe.cpp compute backend |
| `STREAM_ASR_THREADS` | `4` | CPU helper threads |
| `STREAM_ASR_LEFT_MS` | `4000` | Default buffered left context |
| `STREAM_ASR_CHUNK_MS` | `160` | Default buffered chunk size |
| `STREAM_ASR_RIGHT_MS` | `80` | Default buffered right lookahead |
| `STREAM_ASR_FINAL_MODE` | `hybrid` | `hybrid`, `stream` or `offline` |
| `STREAM_ASR_HYBRID_MAX_MS` | `5000` | Longest clip that gets an offline final in `hybrid` mode |
| `STREAM_ASR_MAX_SESSION_SECONDS` | `300` | Max audio per WebSocket utterance |
| `STREAM_ASR_MAX_AUDIO_SECONDS` | `600` | Max decoded length of a batch upload |
| `STREAM_ASR_IDLE_TIMEOUT_MS` | `60000` | Cancel an utterance after this long without audio |
| `STREAM_ASR_QUEUE_WAIT_TIMEOUT_MS` | `60000` | Max wait for the GPU lease |
| `STREAM_ASR_MAX_LEASE_MS` | `360000` | Max time one utterance may hold the GPU |
| `STREAM_ASR_FINALIZE_TIMEOUT_MS` | `30000` | Max finalization time after `end` |
| `STREAM_ASR_INFERENCE_CALL_TIMEOUT_MS` | `25000` | Per-call deadline before the worker is killed and respawned |
| `STREAM_ASR_CANCEL_GRACE_MS` | `500` | Grace period for a cancelled call before the kill |
| `STREAM_ASR_DEATH_WAIT_TIMEOUT_MS` | `10000` | Max wait for a killed worker to exit (never runs two workers) |
| `STREAM_ASR_MAX_QUEUE_DEPTH` | `8` | Max jobs waiting for the GPU |
| `STREAM_ASR_MAX_BUFFERED_MB` | `128` | Global budget for uploads and queued audio |
| `STREAM_ASR_BLOCK_SAMPLES` | `2560` | WebSocket audio is fed to the model in blocks of this many 16 kHz samples (160 ms) |
| `STREAM_ASR_MAX_CONCURRENT_UPLOADS` | `4` | Max concurrent batch uploads |
| `STREAM_ASR_MAX_CONCURRENT_DECODERS` | `2` | Max concurrent `ffmpeg` decoders |
| `STREAM_ASR_MAX_WS_CONNECTIONS` | `16` | Max WebSocket connections |
| `STREAM_ASR_MAX_WS_BUFFERED_BYTES` | `1048576` | Per-socket outgoing buffer cap |

## Tests

```sh
npm test
```

The suite uses a fake worker, so it needs no GPU or model.

## License

MIT for this code; see [LICENSE](LICENSE). The model weights are not included and come under
NVIDIA's [Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
transcribe.cpp is MIT.
