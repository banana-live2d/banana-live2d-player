import type { FaceTrackingConfig, TrackingMode, TrackingSource } from '../types/live2d';

export interface EffectiveTrackingSourceInput {
  trackingSource: TrackingSource;
  isMobile: boolean;
  isObsMode: boolean;
}

export interface InitialTrackingSourceInput {
  querySource: TrackingSource | null;
  obsMode: boolean;
  isMobile: boolean;
  savedSource: string | null;
}

export interface TrackingSourceSwitchInput {
  nextSource: TrackingSource;
  webcamRunning: boolean;
  webcamStarting: boolean;
  iphoneConnected: boolean;
  petOpen: boolean;
}

export interface TrackingSourceSwitchPlan {
  stopWebcam: boolean;
  resetTelemetry: boolean;
}

export interface ModeChangeTelemetryInput {
  nextMode: TrackingMode;
  petOpen: boolean;
  webcamRunning: boolean;
  webcamStarting: boolean;
  telemetryActive: boolean;
}

export interface WebcamUiActiveInput {
  petOpen: boolean;
  petWebcamActive: boolean;
  webcamRunning: boolean;
  mockTrackingActive: boolean;
}

export interface IphoneStatusAutoModeInput {
  isObsMode: boolean;
  petOpen: boolean;
  effectiveSource: TrackingSource;
  trackingMode: TrackingMode;
  receiving: boolean;
  wasIphoneReceiving: boolean;
}

export interface IphoneStatusAutoModeResult {
  nextIphoneReceiving: boolean;
  shouldEnterWebcamMode: boolean;
}

export interface DockActiveTelemetryInput {
  trackingSource: TrackingSource;
  cameraActive: boolean;
  iphoneConnected: boolean;
  iphoneReceiving: boolean;
  telemetryActive: boolean;
}

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export interface PrivacyOffPromptInput {
  currentPrivacyMode: boolean;
  requestedPrivacyMode?: boolean;
  warnDismissed: boolean;
}

export const PRIVACY_OFF_WARN_DISMISSED_KEY = 'live2d-studio-privacy-off-warn-dismissed';

// --- Source routing and UI lifecycle predicates ---

/** Picks the active tracking source: OBS preserves its choice, non-OBS mobile forces webcam. */
export function resolveEffectiveTrackingSource(
  input: EffectiveTrackingSourceInput
): TrackingSource {
  if (!input.isObsMode && input.isMobile) return 'webcam';
  return input.trackingSource;
}

/** Selects the startup tracking source from URL query, OBS flag, device form factor, and storage. */
export function resolveInitialTrackingSource(input: InitialTrackingSourceInput): TrackingSource {
  if (input.querySource !== null) {
    return resolveEffectiveTrackingSource({
      trackingSource: input.querySource,
      isMobile: input.isMobile,
      isObsMode: input.obsMode,
    });
  }
  if (input.obsMode) return 'iphone';
  if (input.isMobile) return 'webcam';
  return input.savedSource === 'iphone' ? 'iphone' : 'webcam';
}

/** Plans webcam teardown and telemetry reset when switching between webcam and iPhone tabs. */
export function planTrackingSourceSwitch(
  input: TrackingSourceSwitchInput
): TrackingSourceSwitchPlan {
  const cameraBusy = input.webcamRunning || input.webcamStarting;
  if (input.nextSource === 'iphone') {
    const resetTelemetry = !input.petOpen && (cameraBusy || !input.iphoneConnected);
    return { stopWebcam: cameraBusy, resetTelemetry };
  }
  return {
    stopWebcam: false,
    resetTelemetry: !input.petOpen && !input.webcamRunning,
  };
}

/** Returns true when leaving webcam mode should flush stale telemetry from any active tracker. */
export function shouldResetTelemetryOnModeChange(input: ModeChangeTelemetryInput): boolean {
  if (input.petOpen || input.nextMode === 'webcam') return false;
  return input.webcamRunning || input.webcamStarting || input.telemetryActive;
}

/** Resolves whether the local webcam controls should display as active. */
export function resolveWebcamUiActive(input: WebcamUiActiveInput): boolean {
  return input.petOpen ? input.petWebcamActive : input.webcamRunning || input.mockTrackingActive;
}

/** Detects the rising edge of iPhone packet reception to auto-enter webcam mode once. */
export function evaluateIphoneStatusAutoMode(
  input: IphoneStatusAutoModeInput
): IphoneStatusAutoModeResult {
  const nextIphoneReceiving = input.effectiveSource === 'iphone' && input.receiving;
  const eligible = !input.isObsMode && !input.petOpen && input.trackingMode !== 'webcam';
  const risingEdge = nextIphoneReceiving && !input.wasIphoneReceiving;
  return {
    nextIphoneReceiving,
    shouldEnterWebcamMode: eligible && risingEdge,
  };
}

/** Returns true only when live telemetry belongs to the currently selected source tab. */
export function isDockSourceTelemetryActive(input: DockActiveTelemetryInput): boolean {
  return input.trackingSource === 'webcam'
    ? input.cameraActive
    : input.telemetryActive && (input.iphoneConnected || input.iphoneReceiving);
}

// --- Privacy preference persistence and guards ---

function accessStorage<T>(
  storage: StorageLike | null | undefined,
  action: (store: StorageLike) => T,
  fallback: T
): T {
  try {
    const resolved =
      storage !== undefined ? storage : typeof window !== 'undefined' ? window.localStorage : null;
    return resolved ? action(resolved) : fallback;
  } catch {
    return fallback;
  }
}

export function readPrivacyWarnDismissed(storage?: StorageLike | null): boolean {
  return accessStorage(
    storage,
    (store) => store.getItem(PRIVACY_OFF_WARN_DISMISSED_KEY) === '1',
    false
  );
}

export function writePrivacyWarnDismissed(storage?: StorageLike | null): void {
  accessStorage(
    storage,
    (store) => {
      store.setItem(PRIVACY_OFF_WARN_DISMISSED_KEY, '1');
    },
    undefined
  );
}

/** Returns true when turning privacy mode off requires a one-time confirmation dialog. */
export function shouldPromptBeforeDisablingPrivacy(input: PrivacyOffPromptInput): boolean {
  return input.currentPrivacyMode && input.requestedPrivacyMode === false && !input.warnDismissed;
}

/** Ensures privacy mode is re-enabled, preserving object identity when already active. */
export function restorePrivacyModeConfig(current: FaceTrackingConfig): FaceTrackingConfig {
  return current.privacyMode ? current : { ...current, privacyMode: true };
}

/** Returns true for any tracking mode outside `'webcam'` where privacy mode should auto-restore. */
export function shouldRestorePrivacyOnModeChange(nextMode: TrackingMode): boolean {
  return nextMode !== 'webcam';
}
