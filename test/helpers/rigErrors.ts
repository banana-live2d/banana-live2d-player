import { parseRigManifest } from '../../src/characters/parseRig.ts';

/** The problems the parser names when it refuses a rig, one "path: message" per line; '' when it loads. */
export function rigErrors(raw: unknown): string {
  try {
    parseRigManifest(raw, 'langcore' as Parameters<typeof parseRigManifest>[1]);
    return '';
  } catch (e) {
    const listed = (e as Error).message.split('\n').filter((line) => line.startsWith('- '));
    // A plain Error lists no problems; '' would read as "the rig loads".
    if (listed.length === 0) throw e;
    return listed.map((line) => line.slice(2)).join('\n');
  }
}
