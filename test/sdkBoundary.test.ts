import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'vitest';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const ENTRIES = [
  { name: 'core', file: path.join(REPO_ROOT, 'src/index.ts') },
  { name: 'lipsync', file: path.join(REPO_ROOT, 'src/lipsync.ts') },
  { name: 'tracking', file: path.join(REPO_ROOT, 'src/tracking.ts') },
] as const;

const OPTIONAL_ENTRY_PACKAGES = new Map<string, string>([
  ['@mediapipe/tasks-vision', 'tracking'],
  ['pinyin-pro', 'lipsync'],
]);

function extractImports(source: string) {
  const specs: Array<{ spec: string; typeOnly: boolean; dynamic: boolean }> = [];
  const staticRe =
    /(?:^|\n)\s*(?:import|export)\s+(type\s+)?(?:[\s\S]*?\s+from\s+)?['"]([^'"]+)['"]/g;
  for (const m of source.matchAll(staticRe)) {
    const spec = m[2];
    if (spec.includes('${')) continue;
    specs.push({ spec, typeOnly: Boolean(m[1]), dynamic: false });
  }
  const dynRe = /\bimport\s*\(\s*['"]([^'"]+)['"]\s*\)/g;
  for (const m of source.matchAll(dynRe)) {
    specs.push({ spec: m[1], typeOnly: false, dynamic: true });
  }
  return specs;
}

function resolveLocalFile(fromFile: string, spec: string): string | null {
  const base = path.resolve(path.dirname(fromFile), spec);
  const candidates = [
    base,
    `${base}.ts`,
    `${base}.tsx`,
    `${base}.mts`,
    `${base}.js`,
    `${base}.mjs`,
    path.join(base, 'index.ts'),
    path.join(base, 'index.js'),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c) && fs.statSync(c).isFile()) return c;
  }
  return null;
}

function packageNameOf(spec: string): string {
  if (spec.startsWith('@')) {
    const parts = spec.split('/');
    return parts.length >= 2 ? `${parts[0]}/${parts[1]}` : spec;
  }
  return spec.split('/')[0];
}

test('SDK subpath entries respect zero-dep core and lazy subpath dependency boundaries', () => {
  const violations: string[] = [];

  for (const entry of ENTRIES) {
    const visited = new Set<string>();
    const queue = [entry.file];

    while (queue.length > 0) {
      const file = queue.shift();
      if (!file || visited.has(file)) continue;
      visited.add(file);

      const rel = path.relative(REPO_ROOT, file).split(path.sep).join('/');
      const src = fs.readFileSync(file, 'utf8');

      for (const { spec, typeOnly, dynamic } of extractImports(src)) {
        if (spec.startsWith('.')) {
          const target = resolveLocalFile(file, spec);
          if (!target) {
            violations.push(`[${entry.name}] unresolved relative import "${spec}" in ${rel}`);
            continue;
          }
          if (!typeOnly) {
            queue.push(target);
          }
          continue;
        }

        const pkg = packageNameOf(spec);
        const allowedEntry = OPTIONAL_ENTRY_PACKAGES.get(pkg);
        if (allowedEntry) {
          if (entry.name !== allowedEntry) {
            violations.push(
              `[${entry.name}] "${spec}" (${typeOnly ? 'type' : dynamic ? 'dynamic' : 'runtime'}) is only allowed in the ${allowedEntry} entry (${rel})`
            );
          } else if (!typeOnly && !dynamic) {
            violations.push(
              `[${entry.name}] lazy subpath dependency "${spec}" must be lazy dynamic or type-only (${rel})`
            );
          }
        } else {
          violations.push(`[${entry.name}] unexpected external dependency "${spec}" in ${rel}`);
        }
      }
    }
  }

  assert.deepEqual(violations, []);
});
