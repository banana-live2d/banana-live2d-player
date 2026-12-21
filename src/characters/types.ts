import type { ArmSwingConfig } from '../engine/armFrame.ts';
import type { RigGlue } from '../engine/glue.ts';
import type { ExpressionPreset, Live2DPartMeta, VowelPreset } from '../types/live2d.ts';
import type { HeadTurnConfig } from '../engine/head9Axis.ts';
import type { PhysicsChainSpec } from '../engine/physicsChains.ts';
import type { RigBlend } from '../engine/blends.ts';

declare const CHARACTER_ID_BRAND: unique symbol;

/** Branded character identifier created exclusively by the pack registry boundary. */
export type CharacterId = string & { readonly [CHARACTER_ID_BRAND]: true };

export interface EyeGazeConfig {
  irisX: number;
  irisUpY: number;
  irisDownY: number;
  pupilX: number;
  pupilUpY: number;
  pupilDownY: number;
  highlightMainX: number;
  highlightMainY: number;
  highlightSubX: number;
  highlightSubY: number;
}

/** Feathered transitions in the undeformed canvas, so the boundaries follow the art. */
export interface HairFinish {
  /** Intervals may run in either direction. At the end the paint lies behind the other strands. */
  fadeX?: readonly [number, number];
  fadeY?: readonly [number, number];
  /** Follow the painted contour from y0 to y1 with a signed horizontal stroke width in px. */
  ink?: readonly [number, number, number];
}

type Point2 = readonly [number, number];

/** Rest geometry of a tilted cylindrical hat, specified in canvas pixels. */
export interface HatShape {
  part: string;
  /** Centres of the two ellipses and radius of the brim. */
  top: Point2;
  brim: Point2;
  radius: number;
  /** Minor / major radius of the top ellipse in the front view. */
  opening: number;
  /** A band passing from under the opposite edge of the brim down to the temple. */
  band: { part: string; seat: Point2; end: Point2 };
  /** Centre and enclosing radius of the metal buckle on the front bow. */
  buckle: { at: Point2; radius: number };
  /** Optional cast from the moving brim onto the crown. Distance and penumbra in drawing pixels. */
  contact?: {
    alpha: number;
    depth: number;
    soft: number;
    /** Horizontal UV interval from the lifted edge to full contact. */
    ramp?: Point2;
  };
  /** A pendant carried by the pin joined to the brim. */
  pin: Point2;
  pendant: Point2;
  /** Hanging ribbon, with two weighted ends branching below the loop. */
  ribbon: {
    part: string;
    /** The back of a loop uses the same material coordinates and swing as the front. */
    returnPart?: string;
    tie: Point2;
    ends: readonly [Point2, Point2];
  };
}

export interface BodiceRig {
  /** Base of the neck and centres of the two metal ornaments in canvas pixels. */
  neck: Point2;
  choker: Point2;
  buckle: Point2;
  lapel: string;
  /** Contact point of the hand lying across the chest. */
  wrist: Point2;
  /** A soft toy painted on a sleeve, carried at a fixed point on the chest. */
  plush: { part: string; at: Point2 };
}

export interface SkirtDrape {
  waist: Point2;
  /** Vertical rest levels of the lowest frill and shoe attachment, and half width of the skirt. */
  hem: number;
  feet: number;
  halfWidth: number;
  panels: readonly [{ part: string; at: Point2 }, { part: string; at: Point2 }];
  cord: string;
}

export interface CordBridge {
  part: string;
  /** Start and end of the illustrated arc, each [x, y, slope, line width] in model space. */
  from: readonly [number, number, number, number];
  to: readonly [number, number, number, number];
  ink: readonly [number, number, number];
  /** Restore the luminance of the surviving line when the matte darkened it. */
  lift?: number;
}

export interface CharacterRenderConfig {
  /** Native display scale with optional anisotropic filtering and a small LOD bias. */
  sampling?: {
    anisotropy: number;
    mipBias: number;
    /** Only apply the extra filter to these groups. Native display resolution stays global. */
    filterGroups?: readonly Live2DPartMeta['group'][];
  };
  /** Continue a cut cord through gaps exposed when the skirt moves. */
  cordBridge?: CordBridge;
  skirtDrape?: SkirtDrape;
  bodice?: BodiceRig;
  /** Power applied to the procedural cheek tint when blush is already painted. */
  cheekCurve?: number;
  /** Visibility of lash and brow tips through side locks relative to the fringe. */
  sideHairThrough?: number;
  bangsShadow: {
    /** Optional RGB tint in the texture's [0, 1] color space. */
    color?: [number, number, number];
    /** Limit a split fringe to one shadow per forehead pixel. */
    singleLayer?: boolean;
    /** Signed offsets along the skull, in drawing pixels, for locks on a curved forehead. */
    inset?: Readonly<Record<string, number>>;
    /** Filter radius in canvas px for the joined shadow. */
    soft?: number;
    alpha: number;
    offsetY: number;
    /**
     * How far the fringe stands in front of the forehead, canvas px. With render.light the
     * shadow is cast from the light each frame instead of using offsetY.
     */
    depth?: number;
  };
  /** The scene's key light, for shadows cast live (render.bangsShadow.depth, backHairShadow.depth). */
  light?: SceneLight;
  eyeGaze?: EyeGazeConfig;
  /**
   * Canvas y (0-1, like the rig's neckPivot) of the collar's top edge under the chin, for a
   * rig whose neck pivot sits inside a high collar. The neck bends only above it; the
   * collar below moves with the body.
   */
  collarTop?: number;
  /**
   * How much the chest and shoulders rise and sink with the head's up/down angle
   * (ParamAngleY), as a multiplier of the default (1). 0 keeps the body still while the head
   * nods, as in the official Cubism tutorials; the neck then shows its own stretch.
   */
  shoulderLift?: number;
  /**
   * Upper lashes ride the eye white's closing lid and thin out, so the shut eye is the lash
   * itself; the closed-eye layer is then only used for smile-closed eyes. Lower lashes ride
   * the white's bottom edge the same way, so none of the face shows under a narrowed eye.
   */
  lashBend?: boolean;
  /** Ease the drawn lashes into an upturned smile without swapping artwork during a blink. */
  smileBend?: boolean;
  /**
   * Mouth outlines keep their drawn width as the mouth stretches: the open mouth's layers and
   * the rounded mouth get a vertex every pixel, and those near the outline keep their rest
   * distance to it, so A, I, E, O and U all show the same line.
   */
  mouthLine?: boolean;
  /** Keep the line and opening registered, with a screen-filtered contour. */
  lipSeam?: import('./lipSeam').LipSeamConfig;
  /**
   * Per-character hair physics tuning on top of the user's physics settings. Both default to 1.
   * `damping` scales the hair chains' damping (bangs, side, back, ahoge): higher settles faster.
   * `impulse` scales how hard head and body motion flings the hair.
   */
  hairPhysics?: HairPhysicsTuning;
  /**
   * Bangs and side locks move as one head of hair: the same depth on head turns and the same
   * sway at the same height, so a side lock never slides against the bangs next to it.
   */
  frontHairUnified?: boolean;
  /**
   * How much of a head tilt (ParamAngleZ) long hair below the neck takes back as it hangs, 0 to
   * 1. The default 0.58 suits hair to the shoulder blades; hair to the waist or knees swings out
   * like a board at that, and wants 0.85 or more.
   */
  hairHang?: number;
  /**
   * Front hair and headwear turned as one solid about the head's axis, roots and tips alike;
   * replaces the root pinning of hairRootPin for the front hair.
   */
  headSolid?: {
    /** Middle of the dome's base (ear height), canvas px. */
    at: readonly [number, number];
    /** Half width, height, depth of the hair's dome, px. */
    radii: readonly [number, number, number];
    /** Degrees at a full turn, look up, look down, as the face turns. */
    turn: number;
    up: number;
    down: number;
    /** px the neck carries the head at a full turn, and what a full look up and down adds. */
    neck: readonly [number, number, number];
    /** Depth of the continuous cheek surface at the nose bridge, px. */
    faceDepth?: number;
    /** Shoulder of the front hair's depth profile, 0..1. Eases the turn at the temples. */
    hairRoundness?: number;
    /** How far the back of the head (globeLayer `behind`) lies behind the axis, px. */
    back?: number;
    /**
     * How much of that way round the back of the head goes at each sixth of a full turn, head
     * turned to the viewer's left and right: evens out how fast it comes into view. Default 1.
     */
    backKeys?: { left: readonly number[]; right: readonly number[] };
    /** A stiff hat: how far it stands in front of the head's axis, px. */
    headwear?: {
      depth: number;
      shape?: HatShape;
      /** A clip on the hair sewn to it: the seam, and over what length the clip leaves it, px. */
      join?: { part: string; at: readonly [number, number]; reach: number };
    };
  };
  /**
   * Arc-face turn: the roots of the bangs and side locks stay on the crown (rigging spec: the
   * roots on top of the head do not move). Points above at[1] take the head surface's motion
   * at `at` (as hair of `kind` has it there, like a hat's headAnchor); below, the pin fades
   * out over `band` px and the strands turn by their own field.
   */
  hairRootPin?: {
    at: readonly [number, number];
    kind: 'bangs' | 'side' | 'back' | 'headwear';
    band: number;
    /** How far strands arc over the round of the skull on a turn: 0 straight, 1 level at the tips. */
    arc?: number;
    /** With arc: the edge of the headwear over the front hair, points in order of x. The arc starts there. */
    edge?: readonly (readonly [number, number])[];
  };
  /**
   * Arc-face turn, the back of the head as a globe (rigging spec §5.3): the back hair's
   * outline stays put while the hair inside it turns, so hair hidden at rest rolls out from
   * behind the head instead of the whole layer sliding. `rim` px: how far in from the outline
   * the turn reaches full strength. Applies above the neck; hanging lengths are unchanged.
   */
  backHairGlobe?: {
    rim: number;
    /** Paint the revealed side of the turning hemisphere over the inner locks. */
    cover?: boolean;
    /** Effective depth in px of the long locks draped over the shoulders. */
    drapeDepth?: number;
    /** RGBA control colour for the shaded roots behind the jaw. */
    nape?: readonly [number, number, number, number];
    finish?: Readonly<Record<string, HairFinish>>;
  };
  /**
   * Jelly eyes: how strongly the iris, pupil and highlights lag behind and squash with the
   * eye-jelly physics (ParamEyeJellyX/Y). 1 is the engine default; 2 to 3 reads clearly as a
   * soft, wobbling eye. Range 0..4.
   */
  eyeJelly?: { gain: number };
  /**
   * How much the upper lashes' outer wing flicks with the lash-wiggle physics (ParamLashWiggle),
   * 0..1. 1 (the default) flicks; 0 keeps the lashes still, e.g. for stiff painted lashes.
   */
  lashWiggle?: number;
  /**
   * Arc-face turn: false leaves out the nose fold and its side shading drawn on the turned face,
   * for a face painted with only a dot or a short line for a nose. Default true.
   */
  noseProfile?: boolean;
  /**
   * With render.light: the jaw (face) and side locks cast a soft shadow on the body layer, so
   * the neck and collar are shaded under the head and the shadow moves as it turns and nods.
   * depth: how far in front of the neck each caster stands, canvas px.
   */
  neckShadow?: {
    alpha: number;
    color?: [number, number, number];
    soft: number;
    depth: { face: number; side: number };
  };
  /**
   * Arc-face rigs, BodyAngleX: the upper torso turns as a cylinder. The front of the chest
   * (collar, bow) travels `front` eye spans toward the turn at full BodyAngleX while the
   * shoulders' outline holds, so the near side widens and the far side narrows; the near
   * collarbone drops and the far one rises by `clavicle` spans at the shoulder.
   */
  torsoTurn?: { front: number; clavicle: number };
  /**
   * The face, side locks and bangs cast a soft shadow on the back hair, drawn live so it
   * follows the front hair as it sways (for back hair art without a painted-in shadow).
   * Offsets in canvas px; `soft` spreads the edge over that many px.
   */
  backHairShadow?: BackHairShadow;
}

export interface BackHairShadow {
  alpha: number;
  color?: [number, number, number];
  offsetX: number;
  offsetY: number;
  soft: number;
  /**
   * How far in front of the back hair each kind of caster stands, canvas px. With render.light
   * the shadow is cast from the light each frame: offset and softness follow the head's turn.
   */
  depth?: { face: number; side: number; bangs: number };
}

/** A directional light: unit vector toward the light, x right, y down, z toward the viewer. */
export interface SceneLight {
  dir: readonly [number, number, number];
  /** Filter joined cast coverage in drawing space. */
  softCast?: boolean;
  /** Maximum grazing reach as a factor of front-facing length. */
  maxReach?: number;
}

export interface HairPhysicsTuning {
  damping: number;
  impulse: number;
}

/** Capabilities derived purely from a loaded rig's parts — never hardcoded per character. */
export interface RigCapabilities {
  readonly ledGlow: boolean;
  readonly whaleTail: boolean;
  readonly headFins: boolean;
  readonly catEars: boolean;
  readonly starryEyes: boolean;
  /** A blend of the rig shows something with ParamEyeHeart / ParamPose / ParamPoseB. */
  readonly eyeHeart?: boolean;
  readonly pose?: boolean;
  readonly poseB?: boolean;
  /** Torso layers carry a chest region that the local bust mesh-deform field can drive. */
  readonly bust: boolean;
  /** The rig has head deformers, or parts that fade with the head's angle: the head-turn switch applies to it. */
  readonly head9Axis: boolean;
}

/**
 * Resolved bust (chest) region in canvas pixels for the local mesh-deformation field.
 * `left` / `right` follow the character's own sides (same convention as eyeLCenter / eyeRCenter).
 */
export interface RigBustConfig {
  readonly left: readonly [number, number];
  readonly right: readonly [number, number];
  /** Elliptical influence radius [rx, ry] in pixels; the field falls to exactly zero at the rim. */
  readonly radius: readonly [number, number];
  /** Per-rig motion multiplier (flat chest ≈ 0.4, full ≈ 1.0). */
  readonly amount: number;
  /** True when the rig author placed the anchors; false when estimated from face landmarks. */
  readonly explicit: boolean;
}

/** Per-character shaping of the procedural head turn (rig.json faceTurn.shape). */
export interface FaceTurnShape {
  /** Widens the far eye about its own center on a full turn, as a fraction of its width. */
  readonly farEye?: number;
  /** Lean of the face's horizontal lines on a level turn, looking up and looking down. */
  readonly tiltLevel?: number;
  readonly tiltUp?: number;
  readonly tiltDown?: number;
  /** Looking up, lowers what lies above the eye line in proportion to its height: the forehead foreshortens. */
  readonly foreheadUp?: number;
  /** Looking down, raises what lies below the eye line in proportion to its depth: the lower face foreshortens. */
  readonly lowerDown?: number;
  /** Multiplies how much the eye line and brows bow (n looking up, U looking down). */
  readonly bow?: number;
  /** Bends the mouth into an n looking up and a U looking down, in spans at its corners. */
  readonly mouthBow?: number;
  /** Looking up, extra neck length between the collar and the jaw, as a fraction of the neck. */
  readonly neckUp?: number;
  /** Looking up, how much further the jaw's shadow reaches down the neck (1 = twice as far). */
  readonly jawShadowUp?: number;
  /** On a full turn, moves the near-side side hair back out by this many spans, off the near cheek. */
  readonly sideHairNear?: number;
  /** Extra nod at full AngleY, in radians, rotating each point about an axis behind the face by its depth. */
  readonly pitchExtra?: number;
  /** pitchExtra looking down, when it differs from looking up. */
  readonly pitchExtraDown?: number;
  /** Looking down, raises the mouth toward the nose by this many spans. */
  readonly mouthDown?: number;
  /** Looking up, widens the top of the neck toward the jaw (1 = twice as wide at the head). */
  readonly neckFlareUp?: number;
  /** 0–1: how firmly the hidden top of the neck hangs from the jaw on a collar-pinned rig. */
  readonly neckHang?: number;
  /**
   * Narrows the far eye on a turn where it would reach past the face's outline. 0 (default)
   * off, 1 ends the eye on the outline; between, its lashes still stand out past it a little.
   */
  readonly eyeInside?: number;
  /** Each eye's lids arch into an n looking up (corners drop), flatten looking down. 0 = off. */
  readonly eyeArch?: number;
  /** Looking down the upper lid comes down over the eye (half closed). 0 = off. */
  readonly eyeLidDown?: number;
}

/** Looking 20 degrees down, level and 20 degrees up. */
export type PitchTriple = readonly [down: number, level: number, up: number];

/**
 * Where a painted feature sits on the turning face, on top of the built-in projection. Canvas px
 * in the face's own frame (along and across the eye line) at 20 degrees. The feature moves as
 * one piece, so its drawing keeps the shape the projection gives it.
 */
export interface FeaturePlace {
  /** Travel toward the turn with the head turned 20 degrees; mirrored for the other side. */
  readonly turn?: PitchTriple;
  /**
   * Share of the whole shift left at a full 30 degree turn, eased in from 20 degrees on, for a
   * feature that would run into the far eye. Without it the travel goes on growing with the turn.
   */
  readonly turnEnd?: number;
  /** Drop with the head pitched 20 degrees, turned or not: [down, up]. */
  readonly drop?: readonly [down: number, up: number];
  /** Eyes only: further drop of the eye on the far side with the head turned 20 degrees. */
  readonly far?: PitchTriple;
  /** Nose only: [x, y, radius] of nose shading painted on the face, which goes with the nose. */
  readonly skin?: readonly [x: number, y: number, radius: number];
  /** Nose only: what the closed mouth's layer shows above this canvas y is the nose's line. */
  readonly lineAbove?: number;
}

/**
 * Tucks in the corner of the jaw on the side turned toward the viewer, fading out along the
 * outline toward the chin and the ear and across the cheek. Lengths in eye spans except `turn`.
 */
export interface JawPlace {
  /** Canvas px the corner moves in with the head turned 20 degrees, and no more than that at 30; mirrored for the other side. */
  readonly turn: PitchTriple;
  /** Height of the corner below the eye line. */
  readonly corner: number;
  /** How far up the outline the shift reaches, looking down, level and up. */
  readonly above: PitchTriple;
  /** How far down the outline toward the chin it reaches. */
  readonly below: number;
  /** How far across the cheek it reaches. */
  readonly across: number;
  /** Share of the shift that also goes up. */
  readonly lift: number;
  /**
   * The front hair lying on that corner goes in with it, by one field over all its layers: how
   * far out from the jaw (looking down, level, up) and how far below the corner it reaches.
   */
  readonly hair?: { readonly out: PitchTriple; readonly below: number };
}

/** Feature placement over the head angles (rig.json faceTurn.place). */
export interface FaceTurnPlace {
  readonly eyes?: FeaturePlace;
  readonly nose?: FeaturePlace;
  readonly mouth?: FeaturePlace;
  readonly jaw?: JawPlace;
}

/**
 * Optional per-rig multiplier for procedural head parallax/roll (`fAx`, `fAy`, `fAzRad`), e.g. for
 * Q-chibi proportions. Does not rescale `head9Axis` keyform evaluation.
 */
export interface RigHeadRangeConfig {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

/**
 * Optional localized chin/jaw mesh pull driven by `ParamMouthOpenY` across both `face_base`
 * and `face_extra` (e.g. muzzle/chin layers), keeping vertices above `pivotY` fixed.
 */
export interface RigJawMeshConfig {
  readonly dropPx: number;
  readonly pivotY: number;
  readonly width: number;
  readonly bottomY?: number;
}

/** Gains on mouth inputs and geometry for the mouth shaping code. Omitted fields keep schema-2 defaults. */
export interface RigMouthProfile {
  /** Fraction of mouth_cavity height, from the top, that stays fixed while the mouth opens. Range (0, 1). Default 0.24. */
  readonly hingeV?: number;
  /** Scales ParamMouthOpenY, ParamMouthUpperUp, and ParamMouthLowerDown. 0 keeps the cavity hidden. Range [0, 2]. Default 1. */
  readonly openGain?: number;
  /** Scales ParamMouthForm (smile and frown). Range [0, 2]. Default 1. */
  readonly formGain?: number;
  /** Scales funnel and pucker (O and U rounding). Range [0, 2]. Default 1. */
  readonly roundGain?: number;
  /** Scales press and shrug. Range [0, 2]. Default 1. */
  readonly pressGain?: number;
  /** Scales ParamMouthX. Range [0, 2]. Default 1. */
  readonly shiftGain?: number;
  /** Multiplies each fixed pixel offset in mouth shaping, such as the 4.2 px corner lift. Range (0, 4]. Default 1. */
  readonly pxScale?: number;
  /** Scales the fixed chin pull used when jawMesh is absent. 0 disables it, as for a visor. Range [0, 2]. Default 1. */
  readonly fallbackJawGain?: number;
}

/** Hair and headwear projection model for procedural head turns (`rig.json` `faceTurn.hairModel`). */
export type FaceTurnHairModel = 'keyform' | 'analytic';

/** Procedural head-turn configuration (`rig.json` `faceTurn`). */
export interface RigFaceTurnConfig {
  readonly chinHeight: number;
  readonly neckJoin?: readonly [number, number];
  /** Per-character shaping of the procedural head turn; omitted fields keep the defaults. */
  readonly shape?: FaceTurnShape;
  /** Moves the eyes, nose and mouth as whole pieces over the head angles. */
  readonly place?: FaceTurnPlace;
  /**
   * Takes the waves out of the turned face's outline from cheek to chin: how far along the line
   * the fit looks either way, in eye spans. Left out, the outline stays as the turn gives it.
   */
  readonly fairOutline?: number;
  /**
   * Hair and headwear projection model on procedural head turns. Omitted / `'keyform'` keeps the
   * legacy keyform tables; `'analytic'` unifies all head-attached roles on a single fold-free
   * analytic `HeadSolid` + `RearHair` surface.
   */
  readonly hairModel?: FaceTurnHairModel;
}

/** Normalized schema-2 RigManifest with guaranteed pixel-space anchors and part pivots. */
export interface ParsedRigManifest {
  readonly faceTurn?: RigFaceTurnConfig;
  readonly headRange?: RigHeadRangeConfig;
  /**
   * How much of a head tilt (ParamAngleZ) long hair below the neck takes back as it hangs, 0 to
   * 1. Overrides `renderConfig.hairHang` when declared.
   */
  readonly hairHang?: number;
  readonly jawMesh?: RigJawMeshConfig;
  readonly mouth?: RigMouthProfile;
  readonly schema: 2;
  readonly packId: CharacterId;
  readonly contentHash: string;
  readonly modelName: string;
  readonly version: string;
  readonly canvasWidth: number;
  readonly canvasHeight: number;
  readonly headPivot: readonly [number, number];
  readonly neckPivot: readonly [number, number];
  readonly eyeLCenter: readonly [number, number];
  readonly eyeRCenter: readonly [number, number];
  readonly mouthCenter: readonly [number, number];
  readonly parts: Live2DPartMeta[];
  readonly bust: RigBustConfig | null;
  readonly head9Axis: HeadTurnConfig | null;
  /** Pendulum chains from rig.json `physics.chains`, or null for the engine's built-in chains. */
  readonly physics: readonly PhysicsChainSpec[] | null;
  /** Physics step rate from rig.json physics.fps, or null for the default 60. */
  readonly physicsFps: number | null;
  /** The character's own expressions (rig.json `expressions`), or null for the shared presets. */
  readonly expressions: readonly ExpressionPreset[] | null;
  /** The character's own mouth shapes REST/A/I/U/E/O (rig.json `visemes`), or null for the shared ones. */
  readonly visemes: readonly VowelPreset[] | null;
  /** Blend layers from rig.json `blends` (empty when none). */
  readonly blends: readonly RigBlend[];
  /** Seams kept closed between parts (applied after every part is deformed). */
  readonly glue: readonly RigGlue[];
  /** Arm swing amplitudes and the keep-in-frame limit (rig.json "armSwing"), or null for the defaults. */
  readonly armSwing: ArmSwingConfig | null;
  readonly capabilities: RigCapabilities;
}

export type { HeadTurnConfig } from '../engine/head9Axis.ts';
