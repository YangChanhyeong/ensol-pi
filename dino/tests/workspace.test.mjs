import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { Workspace } from "../workspace.mjs";

function fixture() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "dino-ws-"));
  fs.writeFileSync(path.join(root, "model.py"), "def f(x):\n    return x - 1\n");
  fs.writeFileSync(path.join(root, "secret.py"), "token = 1\n");
  fs.writeFileSync(path.join(root, "notes.md"), "ok\n");
  fs.mkdirSync(path.join(root, "data"));
  fs.writeFileSync(path.join(root, "data", "skip.py"), "hidden = True\n");
  fs.symlinkSync(path.join(root, "model.py"), path.join(root, "link.py"));
  return root;
}

test("inventory skips secrets, data, and links", () => {
  const root = fixture();
  const ws = new Workspace(root);
  assert.deepEqual([...ws.files.keys()].sort(), ["model.py", "notes.md"]);
});

test("edit stays on the copy and produces an applicable patch", async () => {
  const root = fixture();
  const original = fs.readFileSync(path.join(root, "model.py"), "utf8");
  const ws = new Workspace(root, { test: undefined });
  const tools = Object.fromEntries(ws.tools(true).map(tool => [tool.name, tool]));
  await assert.rejects(() => tools.edit.execute("1", {
    path: "model.py", edits: [{ oldText: "x - 1", newText: "x + 1" }],
  }));
  await tools.read.execute("2", { path: "model.py" });
  await tools.edit.execute("3", {
    path: "model.py", edits: [{ oldText: "x - 1", newText: "x + 1" }],
  });
  await tools.write.execute("4", { path: "util.py", content: "VALUE = 1\n" });
  assert.equal(fs.readFileSync(path.join(root, "model.py"), "utf8"), original);
  const check = await ws.check();
  assert.match(check, /^PASS/);
  ws.verify();
  const patch = ws.diff();
  const applied = spawnSync("git", ["apply", "--check", "-"], { cwd: root, input: patch, encoding: "utf8" });
  assert.equal(applied.status, 0, applied.stderr);
  assert.match(patch, /x \+ 1/);
  assert.match(patch, /util\.py/);
});

test("review tools cannot edit", () => {
  const ws = new Workspace(fixture());
  const names = ws.tools(false).map(tool => tool.name);
  assert.deepEqual(names, ["read", "list", "search", "diff"]);
});
