/**
 * Public core entry point for `banana-live2d-player`.
 * Zero runtime npm dependencies — pure WebGL2 renderer, physics, rig parser, and core types.
 */

export { loadRigFromUrl, resolveRigAssetUrl, type LoadRigUrlOptions } from './loader.ts';
export {
  CuteRigPlayer,
  createDefaultPhysicsConfig,
  createDefaultRenderOptions,
  createPlayer,
  type CuteRigPlayerOptions,
  type PlayerRendererLike,
  type PlayerViewOptions,
} from './player.ts';
export {
  Live2DWebGLRenderer,
  type Live2DWebGLDisposeOptions,
  type Live2DWebGLRendererOptions,
  type LoadRigOptions,
} from '../engine/webglRenderer.ts';
export { Live2DPhysicsEngine } from '../engine/physics.ts';
export { DEFAULT_PHYSICS_CHAINS, type PhysicsChainSpec } from '../engine/physicsChains.ts';
export { parseRigManifest, deriveRigCapabilities } from '../characters/parseRig.ts';
export { refineRender, extraLabels, extraMirrorChannels } from '../characters/options.ts';
export { ModelMotionPlayer, parseModelMotions, type ModelMotion } from '../engine/modelMotions.ts';
export { rigLayout } from '../engine/rigLayout.ts';
export {
  Role,
  ROLE_NAMES,
  isRigRole,
  resolveRole,
  roleFromName,
  movesWithHead,
  isEyeRole,
  isMouthRole,
  followsGaze,
  type RigRole,
  type PartSide,
} from '../engine/rigRoles.ts';
export { resolveCanvasPixelCoords, type CanvasRectLike } from '../engine/canvasCoords.ts';
export {
  applyGripOffsetInPlace,
  applyRigidGripOffsetInPlace,
  applySimilarityGripFromRestInPlace,
  deformPendantRestInPlace,
  evalPendantSwingAngle,
  resolveEffectiveGripMode,
  resolveGripOrder,
  type GripOrderNode,
} from '../engine/gripBinding.ts';
export {
  resolvePartZAnchors,
  Z_ANCHOR_SEMANTIC_TOKENS,
  type ZAnchorPartLike,
  type ZAnchorSemanticToken,
} from '../engine/zAnchor.ts';
export { computeMouthScaleX, computePoutBlend, MouthDetail } from '../engine/fineMouth.ts';
export {
  MOUTH_PROFILE_RANGES,
  resolveMouthProfile,
  type MouthProfileRange,
  type ResolvedMouthProfile,
} from '../engine/mouthProfile.ts';
export { TongueFrame, TONGUE_OPENS_MOUTH, TONGUE_STARTS } from '../engine/tongue.ts';
export {
  computeTailSpineSet,
  computeUnifiedSkirtBounds,
  resolveArmAnchor,
  resolveHeadFinAnchor,
  selectTailSpine,
  type AnchorPartLike,
  type TailSpineMetrics,
  type TailSpineSet,
  type UnifiedSkirtBounds,
} from '../engine/rigAnchors.ts';
export {
  EXPRESSION_PRESETS,
  PARAM_DEFINITIONS,
  PART_GROUPS,
  VOWEL_PRESETS,
  createDefaultParams,
  haveParamsChanged,
  type CharacterId,
  type CharacterRenderConfig,
  type ExpressionPreset,
  type Live2DPartMeta,
  type ParamDefinition,
  type ParamGroupId,
  type ParamId,
  type ParamValues,
  type PartAngleFade,
  type PartDrape,
  type PartGrip,
  type PartGripMode,
  type PartRect,
  type PartZAnchor,
  type PhysicsConfig,
  type PhysicsExternalForce,
  type RenderOptions,
  type RigCapabilities,
  type RigManifest,
  type TwintailSwing,
  type VowelPreset,
} from '../types/live2d.ts';
export type {
  BackHairShadow,
  BodiceRig,
  CordBridge,
  EyeGazeConfig,
  FaceTurnHairModel,
  FaceTurnPlace,
  FaceTurnShape,
  FeaturePlace,
  HairFinish,
  HairPhysicsTuning,
  HatShape,
  HeadTurnConfig,
  JawPlace,
  PitchTriple,
  RigBustConfig,
  RigFaceTurnConfig,
  RigHeadRangeConfig,
  RigJawMeshConfig,
  RigMouthProfile,
  SceneLight,
  SkirtDrape,
} from '../characters/types.ts';
export type { LipSeamConfig } from '../characters/lipSeam.ts';
export type { StrandSpec } from '../engine/strandBend.ts';
