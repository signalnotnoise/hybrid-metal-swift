#!/usr/bin/env node
/**
 * verify-kg.mjs — Zero-dependency knowledge-graph and documentation integrity check.
 *
 * Checks:
 *   1. docs/knowledge-graph.json parses cleanly and every node has unique id plus
 *      required fields: title, dependsOn, usedBy, entryPoints, modules, wiki, smokeTest.
 *   2. Bidirectional edge integrity: dependsOn and usedBy are strict mutual inverses
 *      referencing known distinct nodes.
 *   3. Path integrity and zero unmapped files: every entryPoints, modules, and wiki path
 *      is repo-relative and exists on disk; every entryPoints path appears in modules;
 *      every git-tracked file appears in at least one node's modules array.
 *   4. Markdown link integrity: every relative link in tracked .md files (outside fenced
 *      code blocks and inline code spans) resolves inside the repository.
 *   5. Hygiene: no tracked text file contains hardcoded personal home-directory paths.
 *
 * Exit code: 0 if all checks pass, 1 otherwise.
 * Usage: node scripts/verify-kg.mjs
 */
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const rootReal = fs.realpathSync(root);
const rootPrefix = root + path.sep;
const rootRealPrefix = rootReal + path.sep;
const KG_PATH = "docs/knowledge-graph.json";
const TEXT_EXTENSIONS = new Set([
  ".swift",
  ".metal",
  ".md",
  ".json",
  ".yml",
  ".yaml",
  ".mjs",
  ".js",
  ".sh",
  ".txt",
]);
const PERSONAL_PATH_RE = new RegExp("/" + "Users/[^/\\s]+/");

const errors = [];
const err = (msg) => errors.push(msg);

function resolveRepoPath(rel, { allowDotSegments = false } = {}) {
  if (typeof rel !== "string" || rel.length === 0) return null;
  if (path.isAbsolute(rel) || rel.includes("\\")) return null;
  if (!allowDotSegments && rel.split("/").some((seg) => !seg || seg === "." || seg === "..")) {
    return null;
  }
  const normalized = path.posix.normalize(rel);
  if (
    normalized === "." ||
    normalized === ".." ||
    normalized.startsWith("../") ||
    normalized.startsWith("/")
  ) {
    return null;
  }
  const full = path.resolve(root, normalized);
  if (!full.startsWith(rootPrefix)) return null;
  if (fs.existsSync(full)) {
    const real = fs.realpathSync(full);
    if (!real.startsWith(rootRealPrefix)) return null;
  }
  return full;
}

function existsFile(rel) {
  const full = resolveRepoPath(rel);
  return full !== null && fs.existsSync(full) && fs.statSync(full).isFile();
}

// 1. Parse graph and validate node schema
let kg;
try {
  kg = JSON.parse(fs.readFileSync(path.join(root, KG_PATH), "utf8"));
} catch (e) {
  console.error(`FAIL: cannot parse ${KG_PATH}: ${e.message}`);
  process.exit(1);
}

if (!Array.isArray(kg?.nodes) || kg.nodes.length === 0) {
  console.error(`FAIL: ${KG_PATH} must contain a non-empty "nodes" array.`);
  process.exit(1);
}

const byId = new Map();
const requiredFields = [
  "id",
  "title",
  "dependsOn",
  "usedBy",
  "entryPoints",
  "modules",
  "wiki",
  "smokeTest",
];
for (const node of kg.nodes) {
  for (const field of requiredFields) {
    if (node?.[field] === undefined) {
      err(`node "${node?.id ?? "(missing id)"}": missing required field "${field}".`);
    }
  }
  if (typeof node?.id !== "string" || !node.id) {
    err(`node missing valid string "id": ${JSON.stringify(node?.id)}.`);
    continue;
  }
  if (byId.has(node.id)) {
    err(`duplicate node id "${node.id}".`);
    continue;
  }
  byId.set(node.id, node);
  for (const arrayField of ["dependsOn", "usedBy", "entryPoints", "modules"]) {
    if (!Array.isArray(node[arrayField])) {
      err(`node "${node.id}": "${arrayField}" must be an array.`);
    }
  }
}

// 2. Bidirectional edge integrity
let edgeCount = 0;
for (const [id, node] of byId.entries()) {
  const deps = Array.isArray(node.dependsOn) ? node.dependsOn : [];
  const used = Array.isArray(node.usedBy) ? node.usedBy : [];

  for (const dep of deps) {
    edgeCount++;
    if (dep === id) err(`node "${id}": depends on itself.`);
    else if (!byId.has(dep)) err(`node "${id}".dependsOn references unknown node "${dep}".`);
    else if (!(byId.get(dep).usedBy ?? []).includes(id)) {
      err(`edge mismatch: "${id}".dependsOn includes "${dep}" but "${dep}".usedBy lacks "${id}".`);
    }
  }

  for (const user of used) {
    if (user === id) err(`node "${id}": lists itself in usedBy.`);
    else if (!byId.has(user)) err(`node "${id}".usedBy references unknown node "${user}".`);
    else if (!(byId.get(user).dependsOn ?? []).includes(id)) {
      err(`edge mismatch: "${id}".usedBy includes "${user}" but "${user}".dependsOn lacks "${id}".`);
    }
  }
}

// 3. Path integrity and tracked-file coverage
let pathCount = 0;
const mappedModules = new Set();

function checkNodePath(rel, where) {
  pathCount++;
  const full = resolveRepoPath(rel, { allowDotSegments: false });
  if (full === null) {
    err(`${where}: path must be a canonical repo-relative path inside the repo, got ${JSON.stringify(rel)}.`);
    return false;
  }
  if (!fs.existsSync(full) || !fs.statSync(full).isFile()) {
    err(`${where}: missing file "${rel}".`);
    return false;
  }
  return true;
}

for (const [id, node] of byId.entries()) {
  checkNodePath(node.wiki, `node "${id}".wiki`);
  const modSet = new Set(Array.isArray(node.modules) ? node.modules : []);
  for (const mod of modSet) {
    if (checkNodePath(mod, `node "${id}".modules`)) {
      mappedModules.add(mod);
    }
  }
  for (const entry of Array.isArray(node.entryPoints) ? node.entryPoints : []) {
    checkNodePath(entry, `node "${id}".entryPoints`);
    if (!modSet.has(entry)) {
      err(`node "${id}": entryPoint "${entry}" is not listed in its modules array.`);
    }
  }
}

const trackedFiles = execFileSync("git", ["ls-files"], {
  cwd: root,
  encoding: "utf8",
})
  .split("\n")
  .map((line) => line.trim())
  .filter(Boolean);

for (const file of trackedFiles) {
  if (!mappedModules.has(file)) {
    err(`unmapped tracked file (not in any node's modules): "${file}".`);
  }
}

// 4. Relative Markdown link integrity
function stripCode(markdown) {
  const withoutFences = markdown.replace(/```[\s\S]*?```/g, "");
  return withoutFences.replace(/`[^`\n]*`/g, "");
}

let linkCount = 0;
const mdFiles = trackedFiles.filter((file) => file.endsWith(".md"));
for (const md of mdFiles) {
  if (!existsFile(md)) continue;
  const text = stripCode(fs.readFileSync(path.join(root, md), "utf8"));
  for (const match of text.matchAll(/\[[^\]]*\]\(\s*(<[^>]+>|[^)\s]+)(?:\s+"[^"]*")?\s*\)/g)) {
    let target = match[1].startsWith("<") ? match[1].slice(1, -1) : match[1];
    if (/^(https?:|mailto:|tel:|#)/i.test(target)) continue;
    target = target.split("#")[0];
    if (!target) continue;
    linkCount++;
    let decoded;
    try {
      decoded = decodeURIComponent(target);
    } catch {
      decoded = target;
    }
    const candidate = path.posix.join(path.posix.dirname(md), decoded);
    const full = resolveRepoPath(candidate, { allowDotSegments: true });
    if (full === null) {
      err(`${md}: relative link escapes repo: "${target}".`);
    } else if (!fs.existsSync(full)) {
      err(`${md}: broken relative link "${target}" (-> ${path.posix.normalize(candidate)}).`);
    }
  }
}

// 5. Personal machine path hygiene
for (const file of trackedFiles) {
  if (!existsFile(file)) continue;
  const ext = path.posix.extname(file);
  const base = path.posix.basename(file);
  if (!TEXT_EXTENSIONS.has(ext) && base !== ".gitignore") continue;
  const lines = fs.readFileSync(path.join(root, file), "utf8").split("\n");
  lines.forEach((line, idx) => {
    if (PERSONAL_PATH_RE.test(line)) {
      err(`${file}:${idx + 1}: contains hardcoded personal machine path.`);
    }
  });
}

if (errors.length > 0) {
  for (const message of errors) console.error(`ERROR ${message}`);
  console.error(`FAIL: ${errors.length} violation(s) found.`);
  process.exit(1);
}

console.log(
  `OK: ${byId.size} nodes, ${edgeCount} directed edge(s), ${pathCount} node path(s), ${trackedFiles.length} tracked file(s), ${linkCount} markdown link(s).`
);
