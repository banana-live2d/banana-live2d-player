import { Live2DPhysicsEngine } from '../engine/physics.ts';
import {
  Live2DWebGLRenderer,
  type Live2DWebGLRendererOptions,
  type LoadRigOptions,
} from '../engine/webglRenderer.ts';
import {
  createDefaultParams,
  type CharacterRenderConfig,
  type ExpressionPreset,
  type Live2DPartMeta,
  type ParamId,
  type ParamValues,
  type PhysicsConfig,
  type PhysicsExternalForce,
  type RenderOptions,
  type RigManifest,
} from '../types/live2d.ts';
import { loadRigFromUrl, type LoadRigUrlOptions } from './loader.ts';

export interface PlayerViewOptions {
  zoom?: number;
  panX?: number;
  panY?: number;
}

/** Minimal renderer contract so CuteRigPlayer can also be tested headlessly in Node. */
export interface PlayerRendererLike {
  loadRig(
    manifest: RigManifest,
    renderConfig?: CharacterRenderConfig,
    signal?: AbortSignal,
    loadOptions?: LoadRigOptions
  ): Promise<void>;
  updatePartState(partStates: Record<string, { visible: boolean; opacity: number }>): void;
  render(
    params: ParamValues,
    options: RenderOptions,
    sizeOverride?: { width: number; height: number }
  ): void;
  dispose(): void;
}

export interface CuteRigPlayerOptions {
  /** URL to rig.json to load automatically via `createPlayer`. */
  rigUrl?: string;
  /** Pre-parsed RigManifest to load automatically via `createPlayer`. */
  manifest?: RigManifest;
  /** Optional character render config (hair hang, bangs shadow, etc.). */
  renderConfig?: CharacterRenderConfig;
  /** Optional physics tuning overrides. */
  physicsConfig?: Partial<PhysicsConfig>;
  /** Optional renderer visual options. */
  renderOptions?: Partial<RenderOptions>;
  /** Initial camera framing (`zoom`, `panX`, `panY`). */
  view?: PlayerViewOptions;
  /** Enable automatic blinking (default true). */
  autoBlink?: boolean;
  /** Enable automatic breathing (default true). */
  autoBreath?: boolean;
  /** Follow window pointer movement automatically (default true). */
  cursorFollow?: boolean;
  /** Start animation loop automatically after loading (default true). */
  autoPlay?: boolean;
  /** Custom part asset URL resolver. */
  resolveAssetUrl?: (src: string, part: Live2DPartMeta) => string;
  /** Custom image loader (e.g. for Blob / cached images). */
  loadImage?: (url: string) => Promise<HTMLImageElement>;
  /** Custom fetch implementation for `loadRigUrl`. */
  fetch?: typeof globalThis.fetch;
  /** Optional error hook for async lifecycle errors. */
  onError?: (error: unknown) => void;
  /** Optional injected renderer (for headless tests or custom render backends). */
  renderer?: PlayerRendererLike;
}

export function createDefaultPhysicsConfig(overrides?: Partial<PhysicsConfig>): PhysicsConfig {
  return {
    enabled: true,
    hairStiffness: 1.0,
    hairDamping: 0.9,
    eyeJellyIntensity: 1.0,
    clothIntensity: 1.0,
    earBounce: 1.0,
    bustIntensity: 0.7,
    bustSoftness: 0.55,
    breathEnabled: true,
    breathSpeed: 1.0,
    breathAmp: 1.0,
    autoBlink: true,
    blinkInterval: 3.6,
    ledPulse: true,
    ...overrides,
  };
}

export function createDefaultRenderOptions(overrides?: Partial<RenderOptions>): RenderOptions {
  return {
    showMeshWireframe: false,
    showPivots: false,
    showBounds: false,
    head9AxisEnabled: true,
    backgroundStyle: 'transparent',
    zoom: 1.0,
    panX: 0,
    panY: -0.04,
    ...overrides,
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

interface PlayerRuntimeState {
  loadSeq: number;
  inFlightLoads: number;
  rafGen: number;
  rafTick: ((nowMs: number) => void) | null;
  loadRenderConfigs: WeakMap<RigManifest, CharacterRenderConfig | undefined>;
}

const playerRuntimeStates = new WeakMap<CuteRigPlayer, PlayerRuntimeState>();

function getPlayerRuntimeState(player: CuteRigPlayer): PlayerRuntimeState {
  let state = playerRuntimeStates.get(player);
  if (!state) {
    state = {
      loadSeq: 0,
      inFlightLoads: 0,
      rafGen: 0,
      rafTick: null,
      loadRenderConfigs: new WeakMap(),
    };
    playerRuntimeStates.set(player, state);
  }
  return state;
}

function getActiveRendererManifest(renderer: PlayerRendererLike): {
  supported: boolean;
  manifest: RigManifest | null;
} {
  const getManifest = (renderer as { getManifest?: () => RigManifest | null }).getManifest;
  if (typeof getManifest !== 'function') {
    return { supported: false, manifest: null };
  }
  return { supported: true, manifest: getManifest.call(renderer) };
}

/**
 * Framework-free high-level character player wrapping `Live2DWebGLRenderer` and
 * `Live2DPhysicsEngine` with an optional `requestAnimationFrame` loop, smooth
 * expression blending, cursor follow, and deterministic `step(dt)` execution.
 */
export class CuteRigPlayer {
  public readonly renderer: PlayerRendererLike;
  public readonly physics: Live2DPhysicsEngine;

  private readonly canvas: HTMLCanvasElement | null;
  private readonly defaultFetch?: typeof globalThis.fetch;
  private readonly defaultResolveAssetUrl?: (src: string, part: Live2DPartMeta) => string;
  private readonly defaultLoadImage?: (url: string) => Promise<HTMLImageElement>;
  private readonly onError?: (error: unknown) => void;

  private manifest: RigManifest | null = null;
  private physicsConfig: PhysicsConfig;
  private renderOptions: RenderOptions;
  private partStates: Record<string, { visible: boolean; opacity: number }> = {};

  private cursorFollowEnabled: boolean;
  private cursorTargetX = 0;
  private cursorTargetY = 0;
  private cursorSmoothX = 0;
  private cursorSmoothY = 0;

  private activeExpressionId: string | null = null;
  private expressionTarget: Partial<ParamValues> = {};
  private expressionCurrent: Partial<ParamValues> = {};
  private manualOverrides: Partial<ParamValues> = {};
  private externalForce: PhysicsExternalForce | null = null;
  private latestParams: ParamValues = createDefaultParams();
  private workingParams: ParamValues = createDefaultParams();

  private playing = false;
  private rafId: number | null = null;
  private lastFrameMs: number | null = null;
  private loadAbort: AbortController | null = null;
  private disposed = false;
  private pointerAttached = false;

  constructor(canvas: HTMLCanvasElement | null, options?: CuteRigPlayerOptions) {
    this.canvas = canvas;
    this.defaultFetch = options?.fetch;
    this.defaultResolveAssetUrl = options?.resolveAssetUrl;
    this.defaultLoadImage = options?.loadImage;
    this.onError = options?.onError;

    if (options?.renderer) {
      this.renderer = options.renderer;
    } else {
      if (!canvas) {
        throw new Error('CuteRigPlayer requires an HTMLCanvasElement (or options.renderer).');
      }
      const rendererOpts: Live2DWebGLRendererOptions = {
        resolveAssetUrl: options?.resolveAssetUrl,
        loadImage: options?.loadImage,
      };
      this.renderer = new Live2DWebGLRenderer(canvas, rendererOpts);
    }

    this.physics = new Live2DPhysicsEngine();
    this.physicsConfig = createDefaultPhysicsConfig({
      ...(options?.autoBlink !== undefined ? { autoBlink: options.autoBlink } : {}),
      ...(options?.autoBreath !== undefined ? { breathEnabled: options.autoBreath } : {}),
      ...options?.physicsConfig,
    });
    this.renderOptions = createDefaultRenderOptions({
      ...options?.renderOptions,
    });
    if (options?.view) {
      this.setView(options.view);
    }

    this.cursorFollowEnabled = options?.cursorFollow ?? true;
    if (this.cursorFollowEnabled) {
      this.attachPointerListener();
    }
  }

  private readonly handlePointerMove = (event: PointerEvent): void => {
    if (!this.cursorFollowEnabled || this.disposed) return;
    if (this.canvas) {
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        const cx = rect.left + rect.width * 0.5;
        const cy = rect.top + rect.height * 0.42;
        const radius = Math.max(rect.width, rect.height) * 0.6;
        const nx = clamp((event.clientX - cx) / radius, -1, 1);
        const ny = clamp(-(event.clientY - cy) / radius, -1, 1);
        this.cursorTargetX = nx;
        this.cursorTargetY = ny;
        return;
      }
    }
    if (typeof window !== 'undefined' && window.innerWidth > 0 && window.innerHeight > 0) {
      this.cursorTargetX = clamp((event.clientX / window.innerWidth) * 2 - 1, -1, 1);
      this.cursorTargetY = clamp(-((event.clientY / window.innerHeight) * 2 - 1), -1, 1);
    }
  };

  private attachPointerListener(): void {
    if (this.pointerAttached || typeof window === 'undefined') return;
    window.addEventListener('pointermove', this.handlePointerMove, { passive: true });
    this.pointerAttached = true;
  }

  private detachPointerListener(): void {
    if (!this.pointerAttached || typeof window === 'undefined') return;
    window.removeEventListener('pointermove', this.handlePointerMove);
    this.pointerAttached = false;
  }

  public async loadRigUrl(
    rigUrl: string,
    options?: LoadRigUrlOptions & { renderConfig?: CharacterRenderConfig }
  ): Promise<RigManifest> {
    if (this.disposed) {
      throw new Error('Cannot load rig on a destroyed CuteRigPlayer.');
    }
    this.loadAbort?.abort();
    const controller = new AbortController();
    this.loadAbort = controller;
    const state = getPlayerRuntimeState(this);
    const urlSeq = ++state.loadSeq;

    const signal = options?.signal;
    const onExternalAbort = () => controller.abort();
    if (signal) {
      if (signal.aborted) controller.abort();
      else signal.addEventListener('abort', onExternalAbort, { once: true });
    }

    try {
      const manifest = await loadRigFromUrl(rigUrl, {
        fetch: options?.fetch ?? this.defaultFetch,
        resolveAssetUrl: options?.resolveAssetUrl,
        characterId: options?.characterId,
        signal: controller.signal,
      });
      if (controller.signal.aborted || this.disposed || urlSeq !== state.loadSeq) return manifest;
      await this.loadManifest(manifest, options?.renderConfig, controller.signal);
      return manifest;
    } finally {
      signal?.removeEventListener('abort', onExternalAbort);
      if (this.loadAbort === controller) this.loadAbort = null;
    }
  }

  public async loadManifest(
    manifest: RigManifest,
    renderConfig?: CharacterRenderConfig,
    signal?: AbortSignal
  ): Promise<void> {
    if (this.disposed || signal?.aborted) return;
    if (this.loadAbort && this.loadAbort.signal !== signal) {
      this.loadAbort.abort();
    }
    const state = getPlayerRuntimeState(this);
    const seq = ++state.loadSeq;
    state.inFlightLoads += 1;
    state.loadRenderConfigs.set(manifest, renderConfig);
    let loadError: unknown;
    let failed = false;
    try {
      await this.renderer.loadRig(manifest, renderConfig, signal, {
        resolveAssetUrl: this.defaultResolveAssetUrl,
        loadImage: this.defaultLoadImage,
      });
    } catch (err) {
      failed = true;
      loadError = err;
    } finally {
      state.inFlightLoads -= 1;
    }
    if (this.disposed) {
      if (failed) throw loadError;
      return;
    }

    const active = getActiveRendererManifest(this.renderer);
    let targetManifest: RigManifest;
    let targetRenderConfig: CharacterRenderConfig | undefined;
    if (!failed && !signal?.aborted && seq === state.loadSeq) {
      if (active.supported && active.manifest !== manifest) return;
      targetManifest = manifest;
      targetRenderConfig = renderConfig;
    } else if (
      state.inFlightLoads === 0 &&
      active.supported &&
      active.manifest !== null &&
      active.manifest !== this.manifest
    ) {
      targetManifest = active.manifest;
      targetRenderConfig = state.loadRenderConfigs.get(active.manifest);
    } else {
      if (failed) throw loadError;
      return;
    }

    this.manifest = targetManifest;
    this.physics.setChains(targetManifest.physics, targetManifest.physicsFps);
    this.physics.setHairTuning(targetRenderConfig?.hairPhysics);
    this.physics.setHeadRange(targetManifest.headRange);
    this.physics.reset();

    const states: Record<string, { visible: boolean; opacity: number }> = {};
    for (const part of targetManifest.parts) {
      states[part.id] = { visible: part.visible, opacity: part.opacity };
    }
    this.partStates = states;
    this.activeExpressionId = null;
    this.expressionTarget = {};
    this.expressionCurrent = {};
    try {
      this.step(0);
    } catch (stepErr) {
      if (!failed) throw stepErr;
      this.onError?.(stepErr);
    }
    if (failed) throw loadError;
  }

  public getManifest(): RigManifest | null {
    return this.manifest;
  }

  public getExpressions(): readonly ExpressionPreset[] {
    return this.manifest?.expressions ?? [];
  }

  public getActiveExpression(): string | null {
    return this.activeExpressionId;
  }

  public setExpression(id: string | null): boolean {
    if (id === null || id === '' || id === 'neutral') {
      this.activeExpressionId = null;
      this.expressionTarget = {};
      return true;
    }
    const preset = this.manifest?.expressions?.find((e) => e.id === id);
    if (!preset) return false;
    this.activeExpressionId = preset.id;
    this.expressionTarget = { ...preset.params };
    return true;
  }

  public setParam(id: ParamId, value: number): void {
    if (!Number.isFinite(value)) return;
    this.manualOverrides[id] = value;
  }

  public setParams(patch: Partial<ParamValues>): void {
    for (const [key, value] of Object.entries(patch)) {
      if (typeof value === 'number' && Number.isFinite(value)) {
        this.manualOverrides[key as ParamId] = value;
      }
    }
  }

  public clearParamOverrides(): void {
    this.manualOverrides = {};
  }

  public setExternalForce(force: PhysicsExternalForce | null): void {
    this.externalForce = force;
  }

  public setCursor(x: number, y: number): void {
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    this.cursorTargetX = clamp(x, -1, 1);
    this.cursorTargetY = clamp(y, -1, 1);
  }

  public setCursorFollow(enabled: boolean): void {
    const next = Boolean(enabled);
    this.cursorFollowEnabled = next;
    if (next) {
      this.attachPointerListener();
    } else {
      this.detachPointerListener();
      this.cursorTargetX = 0;
      this.cursorTargetY = 0;
    }
  }

  public setView(view: PlayerViewOptions): void {
    if (view.zoom !== undefined && Number.isFinite(view.zoom)) {
      this.renderOptions.zoom = clamp(view.zoom, 0.25, 4.0);
    }
    if (view.panX !== undefined && Number.isFinite(view.panX)) {
      this.renderOptions.panX = clamp(view.panX, -2, 2);
    }
    if (view.panY !== undefined && Number.isFinite(view.panY)) {
      this.renderOptions.panY = clamp(view.panY, -2, 2);
    }
  }

  public setPhysicsConfig(patch: Partial<PhysicsConfig>): void {
    this.physicsConfig = { ...this.physicsConfig, ...patch };
  }

  public setRenderOptions(patch: Partial<RenderOptions>): void {
    this.renderOptions = { ...this.renderOptions, ...patch };
  }

  public setPartState(partId: string, state: Partial<{ visible: boolean; opacity: number }>): void {
    const current = this.partStates[partId] ?? { visible: true, opacity: 1 };
    const next = {
      visible: state.visible ?? current.visible,
      opacity:
        state.opacity !== undefined && Number.isFinite(state.opacity)
          ? clamp(state.opacity, 0, 1)
          : current.opacity,
    };
    this.partStates[partId] = next;
    this.renderer.updatePartState({ [partId]: next });
  }

  public getParams(): ParamValues {
    return { ...this.latestParams };
  }

  public step(dtSec: number, nowSec?: number): ParamValues {
    const dt = Number.isFinite(dtSec) ? clamp(dtSec, 0, 0.1) : 0;
    const base = createDefaultParams();
    const working = this.workingParams;
    for (const key of Object.keys(base) as ParamId[]) {
      working[key] = base[key];
    }

    // 1. Smooth cursor follow
    const cursorAlpha = dt > 0 ? 1 - Math.exp(-8 * dt) : 1;
    this.cursorSmoothX += (this.cursorTargetX - this.cursorSmoothX) * cursorAlpha;
    this.cursorSmoothY += (this.cursorTargetY - this.cursorSmoothY) * cursorAlpha;
    if (Math.abs(this.cursorSmoothX) > 1e-4 || Math.abs(this.cursorSmoothY) > 1e-4) {
      working.ParamAngleX += this.cursorSmoothX * 22;
      working.ParamAngleY += this.cursorSmoothY * 18;
      working.ParamAngleZ += -this.cursorSmoothX * 4;
      working.ParamEyeBallX += this.cursorSmoothX * 0.75;
      working.ParamEyeBallY += this.cursorSmoothY * 0.65;
      working.ParamBodyAngleX += this.cursorSmoothX * 6;
    }

    // 2. Smooth expression blending
    const exprAlpha = dt > 0 ? 1 - Math.exp(-10 * dt) : 1;
    const exprKeys = new Set<ParamId>([
      ...(Object.keys(this.expressionCurrent) as ParamId[]),
      ...(Object.keys(this.expressionTarget) as ParamId[]),
    ]);
    for (const key of exprKeys) {
      const restVal = base[key];
      const cur = this.expressionCurrent[key] ?? restVal;
      const target = this.expressionTarget[key] ?? restVal;
      const next = cur + (target - cur) * exprAlpha;
      if (this.expressionTarget[key] === undefined && Math.abs(next - restVal) < 1e-3) {
        delete this.expressionCurrent[key];
      } else {
        this.expressionCurrent[key] = next;
        working[key] = next;
      }
    }

    // 3. Explicit manual overrides
    for (const [key, value] of Object.entries(this.manualOverrides)) {
      if (typeof value === 'number' && Number.isFinite(value)) {
        working[key as ParamId] = value;
      }
    }

    // 4. Physics + Render
    const solved = this.physics.update(
      dt,
      working,
      this.physicsConfig,
      this.physicsConfig.autoBlink,
      this.externalForce ?? undefined
    );
    this.latestParams = { ...solved };
    const opts =
      nowSec !== undefined ? { ...this.renderOptions, timeSec: nowSec } : this.renderOptions;
    this.renderer.render(solved, opts);
    return this.latestParams;
  }

  private readonly rafLoop = (nowMs: number): void => {
    const state = getPlayerRuntimeState(this);
    const gen = state.rafGen;
    if (!this.playing || this.disposed) return;
    this.rafId = null;
    const dt = this.lastFrameMs === null ? 1 / 60 : (nowMs - this.lastFrameMs) / 1000;
    this.lastFrameMs = nowMs;
    try {
      this.step(dt, nowMs / 1000);
    } catch (err) {
      this.onError?.(err);
    }
    if (
      gen === state.rafGen &&
      this.playing &&
      !this.disposed &&
      state.rafTick &&
      typeof requestAnimationFrame === 'function'
    ) {
      this.rafId = requestAnimationFrame(state.rafTick);
    }
  };

  public play(): void {
    if (this.playing || this.disposed) return;
    this.playing = true;
    this.lastFrameMs = null;
    const state = getPlayerRuntimeState(this);
    const gen = ++state.rafGen;
    const tick = (nowMs: number): void => {
      if (gen !== state.rafGen) return;
      this.rafLoop(nowMs);
    };
    state.rafTick = tick;
    if (typeof requestAnimationFrame === 'function') {
      this.rafId = requestAnimationFrame(tick);
    }
  }

  public pause(): void {
    const state = getPlayerRuntimeState(this);
    state.rafGen += 1;
    state.rafTick = null;
    this.playing = false;
    this.lastFrameMs = null;
    if (this.rafId !== null) {
      if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(this.rafId);
      }
      this.rafId = null;
    }
  }

  public isPlaying(): boolean {
    return this.playing;
  }

  public destroy(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.pause();
    this.loadAbort?.abort();
    this.loadAbort = null;
    this.detachPointerListener();
    this.renderer.dispose();
  }
}

/**
 * Convenience helper to create a `CuteRigPlayer`, optionally load a rig from
 * `options.rigUrl` or `options.manifest`, and start its animation loop.
 */
export async function createPlayer(
  canvas: HTMLCanvasElement,
  options?: CuteRigPlayerOptions
): Promise<CuteRigPlayer> {
  const player = new CuteRigPlayer(canvas, options);
  try {
    if (options?.rigUrl) {
      await player.loadRigUrl(options.rigUrl, { renderConfig: options.renderConfig });
    } else if (options?.manifest) {
      await player.loadManifest(options.manifest, options.renderConfig);
    }
    if (options?.autoPlay !== false) {
      player.play();
    }
    return player;
  } catch (err) {
    player.destroy();
    throw err;
  }
}
