import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { createTwoFilesPatch } from "diff";
import ignore from "ignore";
import { createReadTool, createEditTool, createWriteTool } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { bridge } from "./model.mjs";

const hidden = /^(?:venv|env|node_modules|__pycache__|dist|build|checkpoints?|logs?|runs?|outputs?|weights?|datasets?|data|wandb)$/i;
const sensitive = /(?:secret|credential|password|private_key|api_key|token[s]?\.)/i;
const maxFile = 1024 * 1024;
const hash = text => createHash("sha256").update(text).digest("hex");
export const textResult = text => ({ content: [{ type: "text", text }], details: {} });

function allowed(name) {
  return name.length <= 210 && /^[\p{L}\p{N}_+./-]+\.(py|md)$/u.test(name)
    && name.split("/").every(part => part && !part.startsWith(".") && !hidden.test(part))
    && !sensitive.test(name);
}

function inventory(root, only) {
  const files = new Map(), rules = ignore();
  for (const name of [".gitignore", ".dinoignore"]) {
    const p = path.join(root, name);
    const st = fs.lstatSync(p, { throwIfNoEntry: false });
    if (st?.isFile() && st.nlink === 1 && st.size < maxFile) rules.add(fs.readFileSync(p, "utf8"));
  }
  let bytes = 0;
  function walk(dir) {
    for (const entry of fs.readdirSync(path.join(root, dir), { withFileTypes: true })) {
      const name = path.join(dir, entry.name);
      if (entry.name.startsWith(".") || entry.isSymbolicLink() || sensitive.test(name)) continue;
      if (entry.isDirectory()) {
        if (!hidden.test(entry.name) && !rules.ignores(name + "/")
            && (!only.length || only.some(p => p.startsWith(name + "/")))) walk(name);
        continue;
      }
      if (!entry.isFile() || !allowed(name) || rules.ignores(name) || (only.length && !only.includes(name))) continue;
      const actual = path.join(root, name);
      const stat = fs.lstatSync(actual);
      if (stat.nlink !== 1 || stat.size > maxFile || fs.realpathSync(actual) !== actual) continue;
      const raw = fs.readFileSync(actual);
      if (raw.includes(0) || !Buffer.from(raw.toString()).equals(raw)) continue;
      bytes += raw.length;
      if (files.size >= 1500 || bytes > 24 * maxFile) throw Error("범위 초과: --only 또는 .dinoignore로 대상을 줄이세요.");
      files.set(name, raw.toString());
    }
  }
  walk("");
  for (const name of only) if (!files.has(name)) throw Error(`제외되었거나 없는 파일: ${name}`);
  if (!files.size) throw Error("읽을 수 있는 .py 또는 .md 파일이 없습니다.");
  const digest = hash(JSON.stringify([...files].map(([n, t]) => [n, hash(t)]).sort()));
  return { files, rules, digest };
}

export class Workspace {
  constructor(root, { only = [], test, nproc = 1024 } = {}) {
    this.root = fs.realpathSync(root);
    this.only = only;
    const snapshot = inventory(this.root, only);
    this.base = snapshot.files;
    this.digest = snapshot.digest;
    this.rules = snapshot.rules;
    this.test = test;
    if (test && (!this.base.has(test) || !test.endsWith(".py"))) throw Error("--test 파일을 읽기 범위에 포함하세요.");
    this.nproc = nproc;
    this.undo = [];
    this.restore([]);
  }

  restore(changes) {
    this.files = new Map(this.base);
    this.seen = new Set();
    this.checked = false;
    for (const [name, value] of changes) this.update(name, value);
  }

  changes() {
    return [...this.files].filter(([name, text]) => this.base.get(name) !== text);
  }

  update(name, text) {
    if (!allowed(name) || this.rules.ignores(name) || name === this.test || text.includes("\0")
        || Buffer.byteLength(text) > maxFile) throw Error("Disallowed file or content");
    if (!this.base.has(name)) {
      if (this.only.length) throw Error("New files are disabled with --only");
      let p = this.root;
      for (const part of name.split("/")) {
        p = path.join(p, part);
        const st = fs.lstatSync(p, { throwIfNoEntry: false });
        if (st && (!st.isDirectory() || p === path.join(this.root, name))) throw Error("Path already exists or contains a link");
      }
      if (!text || (!this.files.has(name) && this.files.size >= 1500)) throw Error("Empty file or file limit");
    }
    this.files.set(name, text);
    this.seen.delete(name);
    this.checked = false;
  }

  diff() {
    return this.changes().map(([name, text]) => {
      const before = this.base.has(name) ? `a/${name}` : "/dev/null";
      const patch = createTwoFilesPatch(before, `b/${name}`, this.base.get(name) ?? "", text);
      return patch.slice(patch.indexOf("--- "));
    }).join("");
  }

  verify() {
    if (inventory(this.root, this.only).digest !== this.digest) throw Error("원본이 변경됐습니다. 새 세션으로 다시 시작하세요.");
    const patch = this.diff();
    if (!patch) return;
    const result = spawnSync("git", ["apply", "--check", "-"], {
      cwd: this.root, input: patch, encoding: "utf8",
      env: { PATH: "/usr/bin:/bin", GIT_CONFIG_NOSYSTEM: "1", GIT_CONFIG_GLOBAL: "/dev/null" },
    });
    if (result.error || result.status) throw Error(`git apply --check 실패: ${result.error ?? result.stderr}`);
  }

  async check(signal) {
    this.checked = false;
    const files = Object.fromEntries([...this.files].filter(([name, text]) => name.endsWith(".py")
      && (this.test || text !== this.base.get(name))));
    const outcome = await bridge({ op: "check", files, test: this.test ?? null, nproc: this.nproc }, signal);
    this.checked = outcome.ok;
    return `${outcome.ok ? "PASS" : "FAIL"} · ${this.test ?? "변경된 Python 문법만"}\n${outcome.log ?? outcome.error}`;
  }

  tools(editMode) {
    // Pi only sees virtual paths. No SDK file operation falls back to host I/O.
    const cwd = "/dino-workspace";
    const rel = absolute => path.relative(cwd, absolute);
    const access = async absolute => {
      if (!this.files.has(rel(absolute))) throw Error("Not in workspace");
    };
    const operations = {
      access, readFile: async p => Buffer.from(this.files.get(rel(p))),
      detectImageMimeType: async () => undefined, mkdir: async () => {},
      writeFile: async (p, text) => {
        const previous = this.changes();
        this.update(rel(p), text);
        this.undo.push(previous);
        if (this.undo.length > 20) this.undo.shift();
      },
    };
    const wrap = tool => ({
      ...tool,
      execute: async (id, args, signal) => {
        const name = args.path;
        if (!allowed(name)) throw Error("Use a relative .py or .md path from the workspace");
        if (tool.name === "write" && this.files.has(name)) throw Error("File exists: use edit");
        if (tool.name === "edit" && !this.seen.has(name)) throw Error("Read current revision before editing");
        const result = await tool.execute(id, args, signal);
        if (tool.name === "read") this.seen.add(name);
        return textResult(result.content[0].text.slice(0, 4800));
      },
    });
    const simple = (name, fields, fn) => ({
      name, label: name, description: name, parameters: Type.Object(fields),
      execute: async (_, args, signal) => textResult(await fn(args, signal)),
    });
    const tools = [
      wrap(createReadTool(cwd, { operations })),
      simple("list", { query: Type.Optional(Type.String()), offset: Type.Optional(Type.Integer({ minimum: 0 })) },
        ({ query = "", offset = 0 }) => {
          const names = [...this.files.keys()].filter(n => n.includes(query)).sort();
          return `${names.length} files\n` + names.slice(offset, offset + 60).join("\n");
        }),
      simple("search", { query: Type.String({ minLength: 1 }), path: Type.Optional(Type.String()) },
        ({ query, path: file }) => {
          const results = [];
          for (const [name, text] of this.files) {
            if (file && file !== name) continue;
            let i = 0;
            for (const line of text.split("\n")) {
              i++;
              if (line.includes(query)) results.push(`${name}:${i}: ${line.slice(0, 200)}`);
              if (results.length === 18) return results.join("\n");
            }
          }
          return results.join("\n") || "No matches";
        }),
      simple("diff", {}, () => this.diff().slice(0, 4000) || "No changes"),
    ];
    if (editMode) {
      tools.push(wrap(createEditTool(cwd, { operations })),
        simple("check", {}, (_, signal) => this.check(signal)));
      if (!this.only.length) tools.push(wrap(createWriteTool(cwd, { operations })));
    }
    return tools;
  }
}
