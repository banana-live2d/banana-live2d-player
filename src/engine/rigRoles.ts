/**
 * Part roles: what each part of a character is. A rig states the role of every part
 * (`parts[].role`, plus `parts[].side` for the left or right one of a pair); nothing here looks
 * at part ids. The table below is the whole vocabulary, with what the engine needs to know
 * about each role: which family it belongs to, what carries it when the head moves, and
 * whether it normally comes as a left/right pair.
 */

/** What moves a part when the head turns: the head, the body, or (the jaw's shadow) the neck under the head. */
type RoleCarrier = 'head' | 'jawShadow' | 'body';

type RoleFamily =
  | 'face'
  | 'eye'
  | 'mouth'
  | 'hair'
  | 'headwear'
  | 'torso'
  | 'limb'
  | 'cloth'
  | 'prop';

export interface RoleInfo {
  readonly family: RoleFamily;
  readonly carrier: RoleCarrier;
  /** Comes as a left and a right part, so the rig should say which side each one is. */
  readonly paired: boolean;
}

const one = (family: RoleFamily, carrier: RoleCarrier): RoleInfo => ({
  family,
  carrier,
  paired: false,
});
const pair = (family: RoleFamily, carrier: RoleCarrier): RoleInfo => ({
  family,
  carrier,
  paired: true,
});

export const ROLE_INFO = {
  // Face
  face_base: one('face', 'head'),
  face_extra: one('face', 'head'),
  blush: one('face', 'head'),
  nose: one('face', 'head'),
  ear: pair('face', 'head'),
  brow: pair('face', 'head'),

  // Eyes
  eye_sclera: pair('eye', 'head'),
  eye_iris: pair('eye', 'head'),
  eye_pupil: pair('eye', 'head'),
  eye_highlight_main: pair('eye', 'head'),
  eye_highlight_sub: pair('eye', 'head'),
  eye_starry: pair('eye', 'head'),
  eye_lashes_upper: pair('eye', 'head'),
  eye_lashes_lower: pair('eye', 'head'),
  eye_crease: pair('eye', 'head'),
  eye_closed: pair('eye', 'head'),
  eye_generic: pair('eye', 'head'),

  // Mouth
  mouth_closed: one('mouth', 'head'),
  mouth_pout: one('mouth', 'head'),
  mouth_cavity: one('mouth', 'head'),
  mouth_teeth: one('mouth', 'head'),
  mouth_tongue: one('mouth', 'head'),
  mouth_tongue_out: one('mouth', 'head'),
  mouth_generic: one('mouth', 'head'),

  // Hair
  hair_bangs: one('hair', 'head'),
  hair_side: pair('hair', 'head'),
  hair_back_strand: one('hair', 'head'),
  back_hair_warp: one('hair', 'head'),
  twintail: pair('hair', 'head'),
  ahoge: one('hair', 'head'),

  // Worn on the head
  cat_ear: pair('headwear', 'head'),
  head_fin: pair('headwear', 'head'),
  maid_headdress: one('headwear', 'head'),
  butterfly: pair('headwear', 'head'),
  glasses: one('headwear', 'head'),

  // Torso
  body_inner: one('torso', 'body'),
  body_generic: one('torso', 'body'),
  jacket_torso: one('torso', 'body'),
  chest_accessory: one('torso', 'body'),
  neck_shadow: one('torso', 'jawShadow'),

  // Limbs and tail
  arm_limb: pair('limb', 'body'),
  lower_body: one('limb', 'body'),
  whale_tail: one('limb', 'body'),

  // Cloth and trims
  skirt_pleated: one('cloth', 'body'),
  cloth_sway: one('cloth', 'body'),
  strap: pair('cloth', 'body'),
  hip_pouch: one('cloth', 'body'),
  waist_ribbon: one('cloth', 'body'),
  ribbon: one('cloth', 'body'),

  // Props
  prop_head: one('prop', 'head'),
  prop_hand: one('prop', 'body'),
  prop_float: one('prop', 'body'),

  // A part that is none of the above: say only whether it belongs to the head or the body.
  fallback_head: one('prop', 'head'),
  fallback_body: one('prop', 'body'),
} as const satisfies Record<string, RoleInfo>;

/** A role name as written in rig.json, e.g. "eye_lashes_upper". */
export type RigRole = keyof typeof ROLE_INFO;

export const ROLE_NAMES = Object.keys(ROLE_INFO) as readonly RigRole[];

/** The role names as constants: `Role.EYE_PUPIL === 'eye_pupil'`. */
export const Role = Object.fromEntries(ROLE_NAMES.map((name) => [name.toUpperCase(), name])) as {
  readonly [K in RigRole as Uppercase<K>]: K;
};

export function isRigRole(value: unknown): value is RigRole {
  return typeof value === 'string' && Object.hasOwn(ROLE_INFO, value);
}

/** The part turns and tilts with the head. */
export function movesWithHead(role: RigRole): boolean {
  return ROLE_INFO[role].carrier === 'head';
}

/**
 * A head deformer may carry the part: everything that moves with the head, and the jaw's
 * shadow on the neck. Collar, chest, torso and arm parts follow the body.
 */
export function headDeformerMayCarry(role: RigRole): boolean {
  return ROLE_INFO[role].carrier !== 'body';
}

export type PartSide = 'L' | 'R' | 'C';

/** +1 for the character's own left, -1 for her right, 0 for the centre or no side. */
export function sideSign(side: PartSide | undefined): -1 | 0 | 1 {
  return side === 'L' ? 1 : side === 'R' ? -1 : 0;
}

/** The fields of a rig part that decide its role. */
export interface RoleDeclaration {
  readonly role?: string;
  readonly side?: PartSide;
  /** Move exactly like a part of this role (a layer painted over the face, say); it has no side. */
  readonly roleAs?: string;
}

export interface ResolvedRole {
  readonly role: RigRole;
  readonly side: -1 | 0 | 1;
  /** True when the role came from `roleAs`: the part borrows the motion, it is not that part. */
  readonly borrowed: boolean;
}

/** The role a part declares, or null when it declares none or one that is not in the table. */
export function declaredRole(part: RoleDeclaration): ResolvedRole | null {
  if (part.roleAs !== undefined) {
    return isRigRole(part.roleAs) ? { role: part.roleAs, side: 0, borrowed: true } : null;
  }
  if (!isRigRole(part.role)) return null;
  return { role: part.role, side: sideSign(part.side), borrowed: false };
}

// ---------------------------------------------------------------------------------------------
// Rigs that declare no roles
//
// Before parts could declare a role, a rig said what each part was through its id alone:
// "eye_L_iris", "hair_side_R", "mouth_lip_open". Those rigs still load. The table below is that
// naming convention written down; a part's id is read against it only when the part declares
// nothing (and to fill in a side the part left out).
// ---------------------------------------------------------------------------------------------

/** Where a named part's side comes from: fixed, or read from an L / R token in its id. */
type NamedSide = -1 | 0 | 1 | 'token';

/**
 * One naming rule: ids that start with any of `names` (or equal one written with a leading "=")
 * are that role. Earlier rules win, so the specific names come before the general ones.
 */
type NameRule = readonly [role: RigRole, side: NamedSide, ...names: string[]];

/** Layers of one eye, by what follows "eye_L_" / "eye_R_". */
const EYE_LAYER_NAMES: readonly (readonly [stem: string, role: RigRole, wholeWord?: boolean])[] = [
  ['closed', 'eye_closed'],
  ['sclera', 'eye_sclera'],
  ['pupil', 'eye_pupil', true],
  ['iris_pupil', 'eye_pupil', true],
  ['iris', 'eye_iris'],
  ['highlight_main', 'eye_highlight_main'],
  ['highlight_sub', 'eye_highlight_sub'],
  ['starry', 'eye_starry'],
  ['lashes_upper', 'eye_lashes_upper'],
  ['lashes_lower', 'eye_lashes_lower'],
  ['crease', 'eye_crease'],
];

const MOUTH_LAYER_NAMES: readonly (readonly [stem: string, role: RigRole])[] = [
  ['closed', 'mouth_closed'],
  ['corner_shadow', 'mouth_closed'],
  ['pout', 'mouth_pout'],
  ['cavity', 'mouth_cavity'],
  ['lip_open', 'mouth_cavity'],
  ['teeth', 'mouth_teeth'],
  ['tongue_out', 'mouth_tongue_out'],
  ['tongue', 'mouth_tongue'],
];

const NAME_RULES: readonly NameRule[] = [
  ['brow', 1, 'brow_L'],
  ['brow', -1, 'brow_R'],
  ['nose', 0, 'nose'],
  ['ear', 1, 'ear_L'],
  ['ear', -1, 'ear_R'],
  ['face_base', 0, '=face_base'],
  ['face_extra', 'token', 'face_'],
  ['blush', 'token', 'blush'],

  ['cat_ear', 1, 'cat_ear_L'],
  ['cat_ear', -1, 'cat_ear_R'],
  ['head_fin', 'token', 'head_fin_L', 'head_fin_R', 'fin_L', 'fin_R'],
  ['glasses', 0, '=glasses', 'glasses_'],
  ['maid_headdress', 'token', 'maid_headdress', 'headdress_', 'bow_head_'],
  ['butterfly', 1, 'butterfly_L'],
  ['butterfly', -1, 'butterfly_R'],

  ['back_hair_warp', 0, '=back_hair'],
  ['hair_back_strand', 'token', 'hair_back_', 'back_hair_'],
  ['twintail', 1, 'twintail_L'],
  ['twintail', -1, 'twintail_R'],
  ['hair_side', 1, 'hair_side_L'],
  ['hair_side', -1, 'hair_side_R'],
  ['hair_bangs', 'token', 'hair_bangs'],
  ['ahoge', 'token', 'ahoge'],

  ['whale_tail', 'token', 'whale_tail'],

  ['body_inner', 0, '=body_inner'],
  ['neck_shadow', 0, 'neck_shadow'],
  ['body_generic', 'token', 'body_'],
  ['jacket_torso', 'token', 'jacket_torso'],
  ['skirt_pleated', 0, '=skirt_pleated'],
  ['cloth_sway', 'token', 'skirt_', 'apron_', 'lace_'],
  ['strap', 'token', 'strap_'],
  ['hip_pouch', 'token', 'hip_pouch_'],
  ['waist_ribbon', 'token', 'waist_ribbon', 'bow_waist_'],
  ['ribbon', 'token', 'ribbon_'],
  ['arm_limb', 'token', 'arm_L', 'arm_R', 'sleeve_', 'hand_'],
  ['lower_body', 'token', 'leg_', 'shoe_'],
  ['chest_accessory', 'token', 'bodice_', 'collar_', 'brooch', 'badge_', 'shoulder_lace_'],
];

/** The side an id names with a separate L or R token: "arm_L", "ribbon_R2", "L_cuff". */
function sideToken(id: string): -1 | 0 | 1 {
  for (const [letter, sign] of [
    ['L', 1],
    ['R', -1],
  ] as const) {
    let at = id.indexOf(letter);
    while (at >= 0) {
      const before = at === 0 || id[at - 1] === '_';
      const next = id[at + 1];
      const after = next === undefined || next === '_' || (next >= '0' && next <= '9');
      if (before && after) return sign;
      at = id.indexOf(letter, at + 1);
    }
  }
  return 0;
}

function named(id: string, names: readonly string[]): boolean {
  for (const name of names) {
    if (name[0] === '=' ? id === name.slice(1) : id.startsWith(name)) return true;
  }
  return false;
}

/**
 * What a part's id says it is, by the naming convention above. `group` (the rig's own grouping:
 * head, face, hair, body ...) decides only where an unrecognised part goes: with the head, or
 * with the body.
 */
export function roleFromName(id: string, group?: string): { role: RigRole; side: -1 | 0 | 1 } {
  const token = sideToken(id);

  // Things she holds, wears or has floating beside her.
  if (id.startsWith('prop_')) {
    if (/(?:^|[_-])(hat|helmet)(?:$|[_-])/.test(id)) return { role: 'prop_head', side: 0 };
    const held = id.includes('rice') || id.includes('basin') || id.includes('hand');
    return { role: held ? 'prop_hand' : 'prop_float', side: token };
  }

  if (id.startsWith('eye_L_') || id.startsWith('eye_R_')) {
    const side = id[4] === 'L' ? 1 : -1;
    const layer = id.slice(6);
    for (const [stem, role, wholeWord] of EYE_LAYER_NAMES) {
      if (wholeWord ? layer === stem || layer.startsWith(`${stem}_`) : layer.startsWith(stem))
        return { role, side };
    }
    return { role: 'eye_generic', side };
  }

  if (id.startsWith('mouth_')) {
    const layer = id.slice(6);
    for (const [stem, role] of MOUTH_LAYER_NAMES) {
      if (layer.startsWith(stem)) return { role, side: 0 };
    }
    return { role: 'mouth_generic', side: 0 };
  }

  for (const [role, side, ...names] of NAME_RULES) {
    if (!named(id, names)) continue;
    if (side !== 'token') return { role, side };
    // Three kinds of part always have a side, so one is made up when the id has no token.
    if (role === 'head_fin') return { role, side: id.includes('_L') ? 1 : -1 };
    if (role === 'strap' && token === 0) return { role, side: id.includes('_L') ? 1 : -1 };
    if (role === 'arm_limb' && token === 0)
      return { role, side: id.includes('right') && !id.includes('left') ? -1 : 1 };
    return { role, side: token };
  }

  const withHead = group === 'head' || group === 'face' || group === 'hair';
  return { role: withHead ? 'fallback_head' : 'fallback_body', side: token };
}

/** A tongue drawn as part of the mouth cavity ("mouth_cavity_tongue"), in a rig that declares no roles. */
export function isCavityTongueName(id: string): boolean {
  return id.startsWith('mouth_cavity_tongue');
}

/**
 * A part's role and side: what it declares (`roleAs`, then `role` and `side`), and failing that
 * what its id says. `named` is false when the declaration settled the role.
 */
export function resolveRole(
  part: RoleDeclaration & { readonly id: string; readonly group?: string }
): ResolvedRole & { readonly named: boolean } {
  if (part.roleAs !== undefined && isRigRole(part.roleAs)) {
    return { role: part.roleAs, side: 0, borrowed: true, named: false };
  }
  const byName = roleFromName(part.id, part.group);
  const side = part.side !== undefined ? sideSign(part.side) : byName.side;
  if (isRigRole(part.role)) return { role: part.role, side, borrowed: false, named: false };
  return { role: byName.role, side, borrowed: false, named: true };
}

const MOUTH_ROLES: ReadonlySet<RigRole> = new Set(
  ROLE_NAMES.filter((r) => ROLE_INFO[r].family === 'mouth')
);
const EYE_ROLES: ReadonlySet<RigRole> = new Set(
  ROLE_NAMES.filter((r) => ROLE_INFO[r].family === 'eye')
);
/** The layers that slide with the gaze: iris, pupil, both highlights and the star overlay. */
const GAZE_ROLES: ReadonlySet<RigRole> = new Set<RigRole>([
  'eye_iris',
  'eye_pupil',
  'eye_highlight_main',
  'eye_highlight_sub',
  'eye_starry',
]);

export const isMouthRole = (role: RigRole): boolean => MOUTH_ROLES.has(role);
export const isEyeRole = (role: RigRole): boolean => EYE_ROLES.has(role);
export const followsGaze = (role: RigRole): boolean => GAZE_ROLES.has(role);

/**
 * Layers a parameter shows and hides (the closed eye, the star overlay, the tongue-out layer)
 * are often authored at opacity 0 so that a plain image viewer shows the face at rest. Read as
 * written they would never appear, so an opacity of 0 on one of them means "fully shown when
 * its parameter says so". Anything else is the opacity as written, 0 to 1 (1 when missing).
 */
export function authoredOpacity(role: RigRole, raw: unknown): number {
  const opacity =
    typeof raw === 'number' && Number.isFinite(raw) ? (raw <= 0 ? 0 : raw >= 1 ? 1 : raw) : 1;
  const shownByParameter =
    role === 'eye_closed' || role === 'eye_starry' || role === 'mouth_tongue_out';
  return shownByParameter && opacity <= 0.001 ? 1 : opacity;
}
