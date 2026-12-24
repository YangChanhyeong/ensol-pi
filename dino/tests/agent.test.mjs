import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(new URL(".", import.meta.url)));
const node = path.join(root, "node_modules/node-linux-x64/bin/node");

function listen(handler) {
  const server = http.createServer(handler);
  return new Promise(resolve => server.listen(0, "127.0.0.1", () => resolve(server)));
}

function run(args, cwd) {
  return new Promise((resolve, reject) => {
    const child = spawn(node, [path.join(root, "cli.mjs"), ...args], {
      cwd, env: { ...process.env, HOME: cwd },
    });
    let out = "", err = "";
    child.stdout.on("data", chunk => { out += chunk; });
    child.stderr.on("data", chunk => { err += chunk; });
    child.on("error", reject);
    child.on("close", code => resolve({ code, out, err }));
  });
}

test("mock vLLM can repair the demo copy and export a patch", async () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "dino-agent-"));
  const project = path.join(home, "project");
  fs.cpSync(path.join(root, "demo"), project, { recursive: true });
  const original = fs.readFileSync(path.join(project, "metrics.py"), "utf8");
  const actions = [
    { tool: "read", args: { path: "checks.py" } },
    { tool: "read", args: { path: "metrics.py" } },
    { tool: "edit", args: { path: "metrics.py", edits: [{ oldText: "len(labels) + 1", newText: "len(labels)" }] } },
    { tool: "check", args: {} },
    { answer: "metrics.py 의 분모를 고쳤고 checks.py 가 통과했습니다." },
  ];
  const server = await listen((req, res) => {
    let body = "";
    req.on("data", chunk => { body += chunk; });
    req.on("end", () => {
      const action = actions.shift() ?? { answer: "unexpected" };
      const payload = JSON.stringify({
        choices: [{ message: { content: JSON.stringify(action) }, finish_reason: "stop" }],
        usage: { prompt_tokens: 11, completion_tokens: 7, total_tokens: 18 },
      });
      res.writeHead(200, { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) });
      res.end(payload);
    });
  });
  const config = path.join(home, "mock.json");
  fs.writeFileSync(config, JSON.stringify({
    base_url: `http://127.0.0.1:${server.address().port}/v1`,
    endpoint_kind: "test_server",
    enable_thinking: false,
    json_mode: true,
    timeout: 20,
  }));
  const result = await run([
    "--root", project, "--config", config, "--test", "checks.py",
    "--out", path.join(home, "runs"), "--ask", "accuracy 오류를 고쳐", "--export",
  ], home);
  server.close();
  assert.equal(result.code, 0, result.err + result.out);
  assert.match(result.out, /checks\.py 가 통과/);
  assert.equal(fs.readFileSync(path.join(project, "metrics.py"), "utf8"), original);
  const session = fs.readdirSync(path.join(home, "runs")).map(name => path.join(home, "runs", name))[0];
  const patch = fs.readFileSync(path.join(session, "changes.patch"), "utf8");
  assert.match(patch, /len\(labels\)/);
  assert.equal(actions.length, 0);
});
