import { parseRigManifest } from '../characters/parseRig.ts';
import type { CharacterId, Live2DPartMeta, RigManifest } from '../types/live2d.ts';

export interface LoadRigUrlOptions {
  /** Custom fetch implementation (defaults to globalThis.fetch). */
  fetch?: typeof globalThis.fetch;
  /** Optional custom resolver for part image URLs. */
  resolveAssetUrl?: (src: string, rigUrl: string, part: Live2DPartMeta) => string;
  /** AbortSignal to cancel the rig.json fetch. */
  signal?: AbortSignal;
  /** Optional character/rig identifier passed to parseRigManifest. */
  characterId?: string;
}

const ABSOLUTE_URL_RE = /^(?:https?:|data:|blob:)/i;

/**
 * Resolves a part's `src` path against the `rigUrl` that declared it.
 * Handles both rig-directory-relative paths (`./parts/face.png`) and site-root-style
 * paths that already include the rig folder prefix (`./model/parts/face.png` with
 * `./model/rig.json`) without duplicating the folder segment.
 */
export function resolveRigAssetUrl(src: string, rigUrl: string): string {
  if (!src || ABSOLUTE_URL_RE.test(src)) return src;

  if (src.startsWith('/')) {
    if (/^https?:/i.test(rigUrl)) {
      return new URL(src, rigUrl).href;
    }
    return src;
  }

  const cleanSrc = src.replace(/^\.\//, '');
  const firstSeg = cleanSrc.split('/')[0] ?? '';

  if (/^https?:/i.test(rigUrl)) {
    const base = new URL('./', rigUrl);
    const dirSegments = base.pathname.split('/').filter(Boolean);
    const lastDirSeg = dirSegments[dirSegments.length - 1] ?? '';
    if (firstSeg && lastDirSeg === firstSeg) {
      const parent = new URL('../', base);
      return new URL(cleanSrc, parent).href;
    }
    return new URL(cleanSrc, base).href;
  }

  const lastSlash = rigUrl.lastIndexOf('/');
  const dir = lastSlash >= 0 ? rigUrl.slice(0, lastSlash + 1) : './';
  const normalizedDir = dir.replace(/^\.\//, '');
  const dirSegments = normalizedDir.split('/').filter(Boolean);
  const lastDirSeg = dirSegments[dirSegments.length - 1] ?? '';

  if (firstSeg && (normalizedDir === `${firstSeg}/` || lastDirSeg === firstSeg)) {
    if (normalizedDir === `${firstSeg}/`) {
      return dir.startsWith('./') ? `./${cleanSrc}` : cleanSrc;
    }
    const parentPrefix = dir.slice(0, dir.length - lastDirSeg.length - 1);
    return `${parentPrefix}${cleanSrc}`;
  }

  return `${dir}${cleanSrc}`;
}

/** What a cancelled load rejects with: the caller's own reason, or an error named AbortError. */
function createAbortError(signal: AbortSignal): unknown {
  if (signal.reason !== undefined) return signal.reason;
  const message = 'The operation was aborted.';
  return typeof DOMException === 'function'
    ? new DOMException(message, 'AbortError')
    : Object.assign(new Error(message), { name: 'AbortError' });
}

/**
 * Fetches, parses, and validates a `rig.json` manifest from a URL and resolves
 * each part's `src` relative to `rigUrl` (or via a custom `resolveAssetUrl` hook).
 */
export async function loadRigFromUrl(
  rigUrl: string,
  options?: LoadRigUrlOptions
): Promise<RigManifest> {
  const fetchImpl = options?.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== 'function') {
    throw new Error('fetch is not available; pass options.fetch in non-browser environments.');
  }
  const signal = options?.signal;
  const response = await fetchImpl(rigUrl, { signal });
  if (signal?.aborted) {
    throw createAbortError(signal);
  }
  if (!response.ok) {
    throw new Error(`Failed to fetch rig manifest (${response.status}): ${rigUrl}`);
  }
  const raw = (await response.json()) as unknown;
  if (signal?.aborted) {
    throw createAbortError(signal);
  }
  const manifest = parseRigManifest(raw, (options?.characterId ?? rigUrl) as CharacterId);
  const resolver = options?.resolveAssetUrl;
  const resolvedParts: Live2DPartMeta[] = manifest.parts.map((part) => ({
    ...part,
    src: resolver ? resolver(part.src, rigUrl, part) : resolveRigAssetUrl(part.src, rigUrl),
  }));
  return {
    ...manifest,
    parts: resolvedParts,
  };
}
