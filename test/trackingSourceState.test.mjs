import { describe, expect, it } from 'vitest';
import {
  PRIVACY_OFF_WARN_DISMISSED_KEY,
  evaluateIphoneStatusAutoMode,
  isDockSourceTelemetryActive,
  planTrackingSourceSwitch,
  readPrivacyWarnDismissed,
  resolveEffectiveTrackingSource,
  resolveInitialTrackingSource,
  resolveWebcamUiActive,
  restorePrivacyModeConfig,
  shouldPromptBeforeDisablingPrivacy,
  shouldResetTelemetryOnModeChange,
  shouldRestorePrivacyOnModeChange,
  writePrivacyWarnDismissed,
} from '../src/engine/trackingSourceState.ts';
import { createDefaultTrackingConfig } from '../src/types/live2d.ts';

function makeMemoryStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => {
      map.set(k, v);
    },
  };
}

describe('tracking source routing and startup selection', () => {
  it('forces webcam on non-OBS mobile while preserving OBS and desktop choices', () => {
    expect(
      resolveEffectiveTrackingSource({ trackingSource: 'iphone', isMobile: true, isObsMode: false })
    ).toBe('webcam');
    expect(
      resolveEffectiveTrackingSource({ trackingSource: 'iphone', isMobile: true, isObsMode: true })
    ).toBe('iphone');
    expect(
      resolveEffectiveTrackingSource({
        trackingSource: 'iphone',
        isMobile: false,
        isObsMode: false,
      })
    ).toBe('iphone');
    expect(
      resolveEffectiveTrackingSource({ trackingSource: 'webcam', isMobile: false, isObsMode: true })
    ).toBe('webcam');
  });

  it('resolves initial source in priority order: query -> OBS -> mobile -> saved -> webcam', () => {
    expect(
      resolveInitialTrackingSource({
        querySource: 'iphone',
        obsMode: false,
        isMobile: true,
        savedSource: 'iphone',
      })
    ).toBe('webcam');
    expect(
      resolveInitialTrackingSource({
        querySource: 'webcam',
        obsMode: true,
        isMobile: false,
        savedSource: 'iphone',
      })
    ).toBe('webcam');
    expect(
      resolveInitialTrackingSource({
        querySource: null,
        obsMode: true,
        isMobile: true,
        savedSource: 'webcam',
      })
    ).toBe('iphone');
    expect(
      resolveInitialTrackingSource({
        querySource: null,
        obsMode: false,
        isMobile: false,
        savedSource: 'iphone',
      })
    ).toBe('iphone');
    expect(
      resolveInitialTrackingSource({
        querySource: null,
        obsMode: false,
        isMobile: false,
        savedSource: 'unexpected',
      })
    ).toBe('webcam');
  });
});

describe('source switching, mode transitions, and telemetry ownership', () => {
  it('plans webcam shutdown and telemetry reset when changing tabs', () => {
    expect(
      planTrackingSourceSwitch({
        nextSource: 'iphone',
        webcamRunning: true,
        webcamStarting: false,
        iphoneConnected: true,
        petOpen: false,
      })
    ).toEqual({ stopWebcam: true, resetTelemetry: true });

    expect(
      planTrackingSourceSwitch({
        nextSource: 'iphone',
        webcamRunning: false,
        webcamStarting: true,
        iphoneConnected: false,
        petOpen: true,
      })
    ).toEqual({ stopWebcam: true, resetTelemetry: false });

    expect(
      planTrackingSourceSwitch({
        nextSource: 'iphone',
        webcamRunning: false,
        webcamStarting: false,
        iphoneConnected: true,
        petOpen: false,
      })
    ).toEqual({ stopWebcam: false, resetTelemetry: false });

    expect(
      planTrackingSourceSwitch({
        nextSource: 'webcam',
        webcamRunning: false,
        webcamStarting: false,
        iphoneConnected: true,
        petOpen: false,
      })
    ).toEqual({ stopWebcam: false, resetTelemetry: true });

    expect(
      planTrackingSourceSwitch({
        nextSource: 'webcam',
        webcamRunning: true,
        webcamStarting: false,
        iphoneConnected: false,
        petOpen: false,
      })
    ).toEqual({ stopWebcam: false, resetTelemetry: false });
  });

  it('flushes telemetry on non-webcam mode switch unless pet window owns tracking', () => {
    expect(
      shouldResetTelemetryOnModeChange({
        nextMode: 'webcam',
        petOpen: false,
        webcamRunning: true,
        webcamStarting: false,
        telemetryActive: true,
      })
    ).toBe(false);

    expect(
      shouldResetTelemetryOnModeChange({
        nextMode: 'cursor',
        petOpen: true,
        webcamRunning: true,
        webcamStarting: false,
        telemetryActive: true,
      })
    ).toBe(false);

    expect(
      shouldResetTelemetryOnModeChange({
        nextMode: 'demo',
        petOpen: false,
        webcamRunning: false,
        webcamStarting: false,
        telemetryActive: true,
      })
    ).toBe(true);

    expect(
      shouldResetTelemetryOnModeChange({
        nextMode: 'gyro',
        petOpen: false,
        webcamRunning: false,
        webcamStarting: false,
        telemetryActive: false,
      })
    ).toBe(false);
  });

  it('decouples webcam UI active state and dock telemetry ownership per tab', () => {
    expect(
      resolveWebcamUiActive({
        petOpen: true,
        petWebcamActive: false,
        webcamRunning: true,
        mockTrackingActive: true,
      })
    ).toBe(false);
    expect(
      resolveWebcamUiActive({
        petOpen: false,
        petWebcamActive: false,
        webcamRunning: false,
        mockTrackingActive: true,
      })
    ).toBe(true);

    expect(
      isDockSourceTelemetryActive({
        trackingSource: 'webcam',
        cameraActive: false,
        iphoneConnected: true,
        iphoneReceiving: true,
        telemetryActive: true,
      })
    ).toBe(false);
    expect(
      isDockSourceTelemetryActive({
        trackingSource: 'iphone',
        cameraActive: true,
        iphoneConnected: false,
        iphoneReceiving: true,
        telemetryActive: true,
      })
    ).toBe(true);
    expect(
      isDockSourceTelemetryActive({
        trackingSource: 'iphone',
        cameraActive: true,
        iphoneConnected: false,
        iphoneReceiving: false,
        telemetryActive: true,
      })
    ).toBe(false);
  });

  it('auto-enters webcam mode only on the rising edge of iPhone reception', () => {
    expect(
      evaluateIphoneStatusAutoMode({
        isObsMode: false,
        petOpen: false,
        effectiveSource: 'iphone',
        trackingMode: 'cursor',
        receiving: true,
        wasIphoneReceiving: false,
      })
    ).toEqual({ nextIphoneReceiving: true, shouldEnterWebcamMode: true });

    // Heartbeat while already receiving must not override a manual mode change
    expect(
      evaluateIphoneStatusAutoMode({
        isObsMode: false,
        petOpen: false,
        effectiveSource: 'iphone',
        trackingMode: 'cursor',
        receiving: true,
        wasIphoneReceiving: true,
      })
    ).toEqual({ nextIphoneReceiving: true, shouldEnterWebcamMode: false });

    // Suppressed in OBS or desktop pet mode
    expect(
      evaluateIphoneStatusAutoMode({
        isObsMode: true,
        petOpen: false,
        effectiveSource: 'iphone',
        trackingMode: 'cursor',
        receiving: true,
        wasIphoneReceiving: false,
      })
    ).toEqual({ nextIphoneReceiving: true, shouldEnterWebcamMode: false });
  });
});

describe('privacy mode persistence and auto-restore guards', () => {
  it('reads and writes dismissal flag safely across valid, null, and throwing storage', () => {
    const store = makeMemoryStorage();
    expect(readPrivacyWarnDismissed(store)).toBe(false);
    writePrivacyWarnDismissed(store);
    expect(store.getItem(PRIVACY_OFF_WARN_DISMISSED_KEY)).toBe('1');
    expect(readPrivacyWarnDismissed(store)).toBe(true);

    expect(readPrivacyWarnDismissed(null)).toBe(false);
    expect(() => writePrivacyWarnDismissed(null)).not.toThrow();

    const broken = {
      getItem: () => {
        throw new Error('blocked');
      },
      setItem: () => {
        throw new Error('blocked');
      },
    };
    expect(readPrivacyWarnDismissed(broken)).toBe(false);
    expect(() => writePrivacyWarnDismissed(broken)).not.toThrow();
  });

  it('prompts only when turning privacy off without prior dismissal and restores cleanly', () => {
    expect(
      shouldPromptBeforeDisablingPrivacy({
        currentPrivacyMode: true,
        requestedPrivacyMode: false,
        warnDismissed: false,
      })
    ).toBe(true);
    expect(
      shouldPromptBeforeDisablingPrivacy({
        currentPrivacyMode: true,
        requestedPrivacyMode: false,
        warnDismissed: true,
      })
    ).toBe(false);
    expect(
      shouldPromptBeforeDisablingPrivacy({
        currentPrivacyMode: false,
        requestedPrivacyMode: false,
        warnDismissed: false,
      })
    ).toBe(false);

    const enabled = createDefaultTrackingConfig({ privacyMode: true });
    expect(restorePrivacyModeConfig(enabled)).toBe(enabled);

    const disabled = createDefaultTrackingConfig({ privacyMode: false });
    const restored = restorePrivacyModeConfig(disabled);
    expect(restored).not.toBe(disabled);
    expect(restored.privacyMode).toBe(true);

    expect(shouldRestorePrivacyOnModeChange('webcam')).toBe(false);
    expect(shouldRestorePrivacyOnModeChange('cursor')).toBe(true);
    expect(shouldRestorePrivacyOnModeChange('manual')).toBe(true);
    expect(shouldRestorePrivacyOnModeChange('gyro')).toBe(true);
  });
});
