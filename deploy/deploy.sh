#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_HOST="${STREAM_ASR_SSH_HOST:?set STREAM_ASR_SSH_HOST to the ssh host that runs stream-asr}"
# Single canonical install path matching WorkingDirectory=%h/stream-asr and ExecStart in deploy/stream-asr.service.
REMOTE_DIR_EXPR='$HOME/stream-asr'
HEALTH_URL="${STREAM_ASR_HEALTH_URL:?set STREAM_ASR_HEALTH_URL, e.g. http://<host>:8096/health}"
TS="$(date +%Y%m%d-%H%M%S)"

echo "==> Syncing server files to ${REMOTE_HOST}:${REMOTE_DIR_EXPR}"
ssh -o ConnectTimeout=10 "${REMOTE_HOST}" "mkdir -p \"${REMOTE_DIR_EXPR}/server\" \"${REMOTE_DIR_EXPR}/test\" \"${REMOTE_DIR_EXPR}/deploy\" \"\$HOME/.config/systemd/user\""
scp -p -o ConnectTimeout=10 -- "${REPO_ROOT}/package.json" "${REMOTE_HOST}:stream-asr/package.json"
scp -p -o ConnectTimeout=10 -- "${REPO_ROOT}/server/"*.mjs "${REMOTE_HOST}:stream-asr/server/"
scp -p -o ConnectTimeout=10 -- "${REPO_ROOT}/test/"*.mjs "${REMOTE_HOST}:stream-asr/test/"
scp -p -o ConnectTimeout=10 -- "${REPO_ROOT}/deploy/deploy.sh" "${REPO_ROOT}/deploy/stream-asr.service" "${REMOTE_HOST}:stream-asr/deploy/"

echo "==> Installing production dependencies on ${REMOTE_HOST}"
ssh -o ConnectTimeout=10 "${REMOTE_HOST}" "cd \"${REMOTE_DIR_EXPR}\" && npm install --omit=dev --no-audit --no-fund"

echo "==> Running unit & integration test suite on ${REMOTE_HOST}"
ssh -o ConnectTimeout=10 "${REMOTE_HOST}" "cd \"${REMOTE_DIR_EXPR}\" && node --test test/*.test.mjs"

echo "==> Installing systemd user unit stream-asr.service"
ssh -o ConnectTimeout=10 "${REMOTE_HOST}" "if [ -f \"\$HOME/.config/systemd/user/stream-asr.service\" ]; then cp -p \"\$HOME/.config/systemd/user/stream-asr.service\" \"\$HOME/.config/systemd/user/stream-asr.service.bak-deploy-${TS}\"; fi"
scp -p -o ConnectTimeout=10 -- "${REPO_ROOT}/deploy/stream-asr.service" "${REMOTE_HOST}:.config/systemd/user/stream-asr.service"

echo "==> Reloading and restarting stream-asr.service"
ssh -o ConnectTimeout=10 "${REMOTE_HOST}" "systemctl --user daemon-reload && systemctl --user enable stream-asr.service && systemctl --user restart stream-asr.service"

echo "==> Waiting for health check on ${HEALTH_URL}"
for _ in $(seq 1 40); do
  if body="$(curl -fsS --connect-timeout 2 --max-time 5 "${HEALTH_URL}" 2>/dev/null)"; then
    echo "==> Healthy:"
    printf '%s\n' "${body}"
    exit 0
  fi
  sleep 0.5
done

echo "ERROR: stream-asr did not become healthy in time" >&2
ssh -o ConnectTimeout=10 "${REMOTE_HOST}" "journalctl --user -u stream-asr.service -n 40 --no-pager" >&2
exit 1
