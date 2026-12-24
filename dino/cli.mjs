#!/usr/bin/env node
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import readline from "node:readline";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { spawnSync } from "node:child_process";
import { ask, bridge } from "./model.mjs";
import { Workspace } from "./workspace.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const DINOMIL = "/home/chanhyeong_y/IRS.RES2VAI/model/DinoMIL";
const HELP = `Dino Pi — 로컬 Qwen용 코딩 에이전트

사용:
  bash start.sh doctor
  bash start.sh smoke
  bash start.sh files [--root 경로]
  bash start.sh [--root 경로] [--review] [--only 파일] [--test 파일.py]
  bash start.sh --demo
  bash start.sh --ask "질문" [--root 경로]

대화 중 명령:
  /help  /files  /diff  /check  /undo  /export  /quit

원본 프로젝트는 수정하지 않습니다. 변경은 세션 사본에만 남고, /export 가 패치를 만듭니다.`;

function fail(message, code = 1) {
  console.error(message);
  process.exit(code);
}

function options(argv) {
  const { values, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    options: {
      help: { type: "boolean", short: "h" },
      root: { type: "string" },
      config: { type: "string" },
      out: { type: "string" },
      only: { type: "string", multiple: true },
      test: { type: "string" },
      steps: { type: "string" },
      nproc: { type: "string" },
      review: { type: "boolean" },
      ask: { type: "string" },
      resume: { type: "string" },
      demo: { type: "boolean" },
      export: { type: "boolean" },
    },
  });
  if (values.help) {
    console.log(HELP);
    process.exit(0);
  }
  const command = positionals[0] ?? (values.demo ? "demo" : "chat");
  if (positionals.length > 1) fail("인수가 너무 많습니다. --help 를 확인하세요.", 2);
  const steps = Number(values.steps ?? 16);
  const nproc = Number(values.nproc ?? 1024);
  if (!Number.isInteger(steps) || steps < 2 || steps > 40) fail("--steps 는 2..40 입니다.", 2);
  if (!Number.isInteger(nproc) || nproc < 32 || nproc > 4096) fail("--nproc 는 32..4096 입니다.", 2);
  return {
    command,
    root: values.demo ? path.join(here, "demo") : path.resolve(values.root ?? DINOMIL),
    config: path.resolve(values.config ?? path.join(here, "vllm.json")),
    out: path.resolve(values.out ?? path.join(os.homedir(), "dino-pi-runs")),
    only: values.only ?? [],
    test: values.demo ? "checks.py" : values.test,
    steps,
    nproc,
    edit: !values.review,
    ask: values.ask ?? (values.demo
      ? "metrics.py 의 accuracy 계산 오류를 고치고 checks.py 검사를 통과한 뒤 한국어로 정리해."
      : undefined),
    resume: values.resume ? path.resolve(values.resume) : undefined,
    export: Boolean(values.export || values.demo),
  };
}

function threads() {
  let count = 0;
  for (const name of fs.readdirSync("/proc")) {
    if (!/^\d+$/.test(name)) continue;
    try {
      const status = fs.readFileSync(`/proc/${name}/status`, "utf8");
      const uid = status.match(/^Uid:\s+(\d+)/m);
      const thr = status.match(/^Threads:\s+(\d+)/m);
      if (uid && Number(uid[1]) === process.getuid() && thr) count += Number(thr[1]);
    } catch { /* process exited */ }
  }
  return count;
}

async function doctor(opts) {
  const py = spawnSync("python3", ["-I", "-S", "-B", "-c", "import sys; print(sys.version.split()[0])"], {
    encoding: "utf8",
  });
  console.log("Node:", process.versions.node, "· Python:", py.stdout.trim() || "없음");
  console.log("Git:", spawnSync("git", ["--version"], { encoding: "utf8" }).stdout.trim() || "없음");
  console.log("대상:", opts.root, fs.existsSync(opts.root) ? "확인" : "경로 확인 필요");
  console.log("/data/qwen3.8-27B:", fs.existsSync("/data/qwen3.8-27B") ? "폴더 확인" : "폴더 없음 (기동된 vLLM이면 불필요)");
  console.log("동일 UID 스레드:", threads(), "· 설정 nproc:", opts.nproc);
  try {
    const info = await bridge({ op: "config", config: opts.config });
    console.log("vLLM 설정:", info.url, info.model);
  } catch (error) {
    fail(`설정 오류: ${error.message}`);
  }
  try {
    const result = await bridge({
      op: "check", files: { "probe.py": "print('ok')\n" }, test: "probe.py", nproc: opts.nproc,
    });
    if (!result.ok || !String(result.log ?? "").includes("ok")) fail(`Bubblewrap 실패: ${JSON.stringify(result)}`);
  } catch (error) {
    fail(`Bubblewrap 실패: ${error.message}`);
  }
  console.log("Bubblewrap: 통과. 모델 통신은 smoke 로 확인하세요.");
}

async function smoke(opts) {
  const info = await bridge({ op: "config", config: opts.config });
  const response = await bridge({
    op: "chat",
    config: opts.config,
    messages: [
      { role: "system", content: 'Return JSON only: {"answer":"ok"}' },
      { role: "user", content: "health check" },
    ],
  });
  const text = String(response.content ?? "");
  if (!text.includes("ok") && !text.includes("answer")) fail(`smoke 응답이 예상과 다릅니다: ${text.slice(0, 200)}`);
  console.log("smoke 통과:", info.model, info.url);
}

function listFiles(opts) {
  const ws = new Workspace(opts.root, { only: opts.only, test: opts.test, nproc: opts.nproc });
  for (const name of [...ws.files.keys()].sort()) console.log(name);
}

function sessionDir(opts) {
  if (opts.resume) return opts.resume;
  const stamp = new Date().toISOString().replace(/[-:]/g, "").replace(/\..+/, "").replace("T", "-");
  return path.join(opts.out, `session-${stamp}-${Math.random().toString(16).slice(2, 8)}`);
}

function save(dir, ws, opts, history) {
  fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
  const payload = {
    root: ws.root, digest: ws.digest, edit: opts.edit, test: opts.test ?? null,
    only: opts.only, nproc: opts.nproc, changes: ws.changes(), history,
  };
  fs.writeFileSync(path.join(dir, "session.json"), JSON.stringify(payload, null, 2) + "\n");
}

function load(dir) {
  const file = path.join(dir, "session.json");
  if (!fs.existsSync(file)) fail(`세션이 없습니다: ${dir}`);
  return JSON.parse(fs.readFileSync(file, "utf8"));
}

function exportPatch(dir, ws) {
  ws.verify();
  const patch = ws.diff();
  if (!patch) fail("내보낼 변경이 없습니다.");
  if (ws.changes().length && !ws.checked) fail("마지막 변경 이후 /check 가 통과해야 내보낼 수 있습니다.");
  const dest = path.join(dir, "changes.patch");
  fs.writeFileSync(dest, patch);
  console.log("패치:", dest);
  console.log("적용 전 확인: git -C", ws.root, "apply --check", dest);
  return dest;
}

function showEvent(event) {
  if (event.kind === "call") process.stdout.write(`  [${event.calls}/${event.steps}] 모델 요청\n`);
  if (event.kind === "tool") console.log(`  → ${event.name}${event.path ? " " + event.path : ""}`);
  if (event.kind === "result" && event.error) console.log(`  ! ${event.name}: ${String(event.text ?? "").slice(0, 180)}`);
}

async function turn(ws, opts, info, history, question, dir, signal) {
  const result = await ask(ws, { ...opts, info }, question, history, showEvent, signal);
  history.push(result);
  save(dir, ws, opts, history);
  console.log("\n" + result.answer + "\n");
  return result;
}

async function chat(opts) {
  if (!fs.existsSync(opts.root) || !fs.statSync(opts.root).isDirectory()) fail(`대상 경로가 없습니다: ${opts.root}`);
  const info = await bridge({ op: "config", config: opts.config });
  const saved = opts.resume ? load(opts.resume) : null;
  const root = saved?.root ?? opts.root;
  const ws = new Workspace(root, {
    only: saved?.only ?? opts.only,
    test: saved?.test ?? opts.test,
    nproc: saved?.nproc ?? opts.nproc,
  });
  if (saved) {
    if (saved.digest !== ws.digest) fail("원본이 세션 시작 이후 변경됐습니다. 새 세션으로 시작하세요.");
    ws.restore(saved.changes ?? []);
    opts.edit = saved.edit;
    opts.test = saved.test ?? undefined;
    opts.only = saved.only ?? [];
  }
  const dir = sessionDir({ ...opts, resume: opts.resume });
  const history = saved?.history ?? [];
  save(dir, ws, opts, history);
  console.log(`Dino Pi · ${opts.edit ? "사본 편집" : "읽기 전용"} · ${info.model}`);
  console.log("대상:", ws.root);
  console.log("세션:", dir);
  console.log("파일", ws.files.size, "개 · /help");

  if (opts.ask) {
    await turn(ws, opts, info, history, opts.ask, dir);
    if (opts.export && ws.changes().length) exportPatch(dir, ws);
    return;
  }

  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  const askLine = () => new Promise(resolve => rl.question("> ", resolve));
  while (true) {
    const line = (await askLine()).trim();
    if (!line) continue;
    if (line === "/quit" || line === "/exit") break;
    if (line === "/help") { console.log(HELP); continue; }
    if (line === "/files") { console.log([...ws.files.keys()].sort().join("\n")); continue; }
    if (line === "/diff") { console.log(ws.diff() || "변경 없음"); continue; }
    if (line === "/check") {
      if (!opts.edit) { console.log("읽기 전용 세션입니다."); continue; }
      console.log(await ws.check());
      save(dir, ws, opts, history);
      continue;
    }
    if (line === "/undo") {
      const previous = ws.undo.pop();
      if (!previous) { console.log("되돌릴 변경이 없습니다."); continue; }
      ws.restore(previous);
      save(dir, ws, opts, history);
      console.log("마지막 파일 변경을 되돌렸습니다.");
      continue;
    }
    if (line === "/export") {
      try { exportPatch(dir, ws); } catch (error) { console.log(error.message); }
      continue;
    }
    if (line.startsWith("/")) { console.log("알 수 없는 명령입니다. /help"); continue; }
    const ac = new AbortController();
    const stop = () => ac.abort();
    process.once("SIGINT", stop);
    try {
      await turn(ws, opts, info, history, line, dir, ac.signal);
    } catch (error) {
      console.log("실패:", error.message);
      save(dir, ws, opts, history);
    } finally {
      process.removeListener("SIGINT", stop);
    }
  }
  rl.close();
}

const opts = options(process.argv.slice(2));
try {
  if (opts.command === "doctor") await doctor(opts);
  else if (opts.command === "smoke") await smoke(opts);
  else if (opts.command === "files") listFiles(opts);
  else if (opts.command === "demo" || opts.command === "chat") await chat(opts);
  else fail(`알 수 없는 명령: ${opts.command}\n${HELP}`, 2);
} catch (error) {
  fail(error.message || String(error));
}
