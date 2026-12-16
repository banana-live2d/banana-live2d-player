import { parseRigManifest } from '../../src/characters/parseRig.ts';

/** The problems the parser names when it refuses a rig, one "path: message" per line; '' when it loads. */
export function rigErrors(raw: unknown): string {
  try {
    parseRigManifest(raw, 'langcore' as Parameters<typeof parseRigManifest>[1]);
    return '';
  } catch (e) {
    return (e as Error).message
      .split('\n')
      .filter((line) => line.startsWith('- '))
      .map((line) => line.slice(2))
      .join('\n');
  }
}
