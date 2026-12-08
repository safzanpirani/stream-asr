import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");

test("Finding #11: deploy.sh uses one canonical path matching stream-asr.service, quotes paths, and sets curl timeouts", () => {
  const deployPath = path.join(REPO_ROOT, "deploy", "deploy.sh");
  const unitPath = path.join(REPO_ROOT, "deploy", "stream-asr.service");

  // Valid bash syntax
  execFileSync("bash", ["-n", deployPath]);

  const deploySh = fs.readFileSync(deployPath, "utf8");
  const unit = fs.readFileSync(unitPath, "utf8");

  // No drifting STREAM_ASR_REMOTE_DIR override that disagrees with ExecStart
  assert.doesNotMatch(deploySh, /STREAM_ASR_REMOTE_DIR/);
  assert.match(unit, /^WorkingDirectory=%h\/stream-asr$/m);
  assert.match(unit, /^ExecStart=\/usr\/bin\/env node %h\/stream-asr\/server\/index\.mjs$/m);
  assert.match(deploySh, /REMOTE_DIR_EXPR='\$HOME\/stream-asr'/);

  // Every curl invocation has explicit --connect-timeout and --max-time
  const curlLines = deploySh
    .split("\n")
    .filter((line) => /\bcurl\b/.test(line) && !line.trim().startsWith("#"));
  assert.ok(curlLines.length >= 1, "expected at least one curl health probe");
  for (const line of curlLines) {
    assert.match(line, /--connect-timeout\s+\d+/, `missing --connect-timeout on: ${line}`);
    assert.match(line, /--max-time\s+\d+/, `missing --max-time on: ${line}`);
  }
});
