import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  IPhoneVtsTracker,
  createDefaultTrackingConfig,
  type IPhoneStreamCallbacks,
} from '../src/tracking.ts';
import { facePacket, phoneStatus, plugInBridge } from './helpers/fakeBridge.ts';

const config = createDefaultTrackingConfig({ mirror: true });
const IP = '10.0.0.7';

function subscribeTracker(callbacks: IPhoneStreamCallbacks = {}) {
  const bridge = plugInBridge();
  const tracker = new IPhoneVtsTracker();
  tracker.subscribe(callbacks);
  return { bridge, tracker, connected: () => tracker.getStatus().connected };
}

afterEach(() => vi.unstubAllGlobals());

describe('iPhone event stream', () => {
  it('takes face packets and hotkeys only while the phone is connected', () => {
    const onHotkey = vi.fn();
    const { bridge, tracker } = subscribeTracker({ onHotkey });
    const press = () => bridge.stream.send('tracking', facePacket({ hotkey: 3 }));

    press();
    expect(onHotkey).not.toHaveBeenCalled();
    expect(tracker.getStatus()).toMatchObject({ connected: false, receiving: false });
    expect(tracker.step(config).params).toBeNull();

    bridge.stream.send('status', phoneStatus(true));
    press();
    expect(onHotkey.mock.calls).toEqual([[3]]);
    expect(tracker.step(config).params!.ParamAngleX).not.toBe(0);
  });

  it('reports a lost stream once and drops the last face', () => {
    const onStatus = vi.fn();
    const { bridge, tracker } = subscribeTracker({ onStatus });
    bridge.stream.send('status', phoneStatus(true));
    bridge.stream.send('tracking', facePacket());
    for (let attempt = 0; attempt < 3; attempt++) bridge.stream.breakOff('retries');

    expect(onStatus.mock.calls.map(([status]) => status.connected)).toEqual([true, false]);
    expect(tracker.isReceiving()).toBe(false);
    expect(tracker.step(config)).toMatchObject({ params: null, telemetry: { active: false } });
  });

  it('asks for the status once when a broken stream is back', async () => {
    const onStatus = vi.fn();
    const { bridge, connected } = subscribeTracker({ onStatus });
    bridge.stream.comeBack();
    expect(bridge.to('status')).toHaveLength(0);

    bridge.stream.breakOff('retries');
    bridge.stream.comeBack();
    bridge.stream.comeBack();
    expect(bridge.to('status')).toHaveLength(1);
    bridge.to('status')[0].answer(phoneStatus(true));
    await vi.waitFor(() => expect(onStatus).toHaveBeenCalledTimes(1));
    expect(connected()).toBe(true);
  });

  it('refuses older reports while the browser reconnects to the same bridge', () => {
    const { bridge, connected } = subscribeTracker();
    bridge.stream.send('status', phoneStatus(false, 40));
    bridge.stream.breakOff('retries');
    bridge.stream.send('status', phoneStatus(true, 39));
    expect(connected()).toBe(false);
    bridge.stream.send('status', phoneStatus(true, 41));
    expect(connected()).toBe(true);
  });

  it('accepts a restarted bridge, which counts from 1 again, after the stream was given up', async () => {
    const { bridge, tracker, connected } = subscribeTracker();
    bridge.stream.send('status', phoneStatus(true, 40));
    expect(tracker.isBridgeAvailable()).toBe(true);
    bridge.stream.breakOff('gives up');
    expect(tracker.isBridgeAvailable()).toBe(false);

    const connecting = tracker.connectPhone(IP);
    bridge.to('connect')[0].answer({ ok: true, status: phoneStatus(true, 1) });
    await connecting;
    expect(connected()).toBe(true);
    expect(bridge.streams).toHaveLength(2);
    bridge.stream.send('status', phoneStatus(false, 2));
    expect(connected()).toBe(false);
  });

  it('is offline after unsubscribe() and starts afresh with the next subscribe()', () => {
    const { bridge, tracker, connected } = subscribeTracker();
    const [old] = bridge.streams;
    old.send('status', phoneStatus(true, 40));
    old.send('tracking', facePacket());
    tracker.unsubscribe();
    expect(old.readyState).toBe(2);
    expect(connected()).toBe(false);
    expect(tracker.step(config).telemetry.active).toBe(false);

    tracker.subscribe({});
    old.send('status', phoneStatus(true, 41));
    expect(connected()).toBe(false);
    bridge.stream.send('status', phoneStatus(true, 1));
    expect(connected()).toBe(true);
  });
});

describe('iPhone connect, disconnect and probe requests that overlap', () => {
  it('goes offline at once on disconnect and stays so for reports sent before it', async () => {
    const { bridge, tracker, connected } = subscribeTracker();
    bridge.stream.send('status', phoneStatus(true, 5));
    bridge.stream.send('tracking', facePacket());
    expect(tracker.isReceiving()).toBe(true);

    const disconnecting = tracker.disconnectPhone();
    expect(connected()).toBe(false);
    bridge.stream.send('status', phoneStatus(true, 6));
    expect(connected()).toBe(false);
    const probing = tracker.probeBridge();
    bridge.to('status')[0].answer(phoneStatus(true, 7));
    expect(await probing).toMatchObject({ connected: false });

    bridge.to('disconnect')[0].answer({ ok: true, status: phoneStatus(false, 9) });
    expect(await disconnecting).toMatchObject({ connected: false });
    bridge.stream.send('status', phoneStatus(true, 8));
    expect(connected()).toBe(false);

    // Connected again, but the face from before the disconnect does not come back.
    bridge.stream.send('status', phoneStatus(true, 10));
    expect(connected()).toBe(true);
    expect(tracker.step(config).params).toBeNull();
  });

  it('forgets the last face even when the bridge does not answer the disconnect', async () => {
    const { bridge, tracker, connected } = subscribeTracker();
    bridge.stream.send('status', phoneStatus(true));
    bridge.stream.send('tracking', facePacket());
    const disconnecting = tracker.disconnectPhone();
    bridge.to('disconnect')[0].fail();
    expect(await disconnecting).toMatchObject({ connected: false });
    expect(tracker.isBridgeAvailable()).toBe(false);

    bridge.stream.send('status', phoneStatus(true));
    expect(connected()).toBe(true);
    expect(tracker.step(config).params).toBeNull();
  });

  it('keeps a new connection when the answer to an earlier disconnect is late', async () => {
    const { bridge, tracker, connected } = subscribeTracker();
    bridge.stream.send('status', phoneStatus(true));
    const disconnecting = tracker.disconnectPhone();
    bridge.stream.close();
    const connecting = tracker.connectPhone(` ${IP} `, 5000);
    expect(bridge.to('connect')[0].body).toEqual({ ip: IP, port: 5000 });
    bridge.to('connect')[0].answer({ ok: true, status: phoneStatus(true) });
    expect(await connecting).toMatchObject({ connected: true });
    // The stream was closed, so connecting opened another one.
    expect(bridge.streams).toHaveLength(2);

    bridge.to('disconnect')[0].answer({ ok: true, status: phoneStatus(false) });
    await disconnecting;
    expect(connected()).toBe(true);
  });

  it.each([
    ['a web page', (r: ReturnType<typeof plugInBridge>) => r.to('connect')[0].answerText('<html>')],
    [
      'an error',
      (r: ReturnType<typeof plugInBridge>) => r.to('connect')[0].answer({ ok: false }, 500),
    ],
    [
      'an old status',
      (r: ReturnType<typeof plugInBridge>) =>
        r.to('connect')[0].answer({ ok: true, status: phoneStatus(false) }),
    ],
  ])('lets the newer of two connects win when the older gets %s', async (_name, answerOlder) => {
    const { bridge, tracker, connected } = subscribeTracker();
    const older = tracker.connectPhone(IP);
    const newer = tracker.connectPhone(IP);
    bridge.to('connect')[1].answer({ ok: true, status: phoneStatus(true) });
    await newer;
    answerOlder(bridge);
    await expect(older).resolves.toMatchObject({ connected: true });
    expect(connected()).toBe(true);
  });

  it('rejects a connect that fails with nothing newer under way', async () => {
    const { bridge, tracker } = subscribeTracker();
    const withoutBridge = tracker.connectPhone(IP);
    bridge.to('connect')[0].answerText('<html>');
    await expect(withoutBridge).rejects.toThrow('BRIDGE_UNAVAILABLE');
    const refused = tracker.connectPhone(IP);
    bridge.to('connect')[1].answer({ ok: false, error: 'port in use' }, 500);
    await expect(refused).rejects.toThrow('port in use');
  });

  it('does not call the bridge gone because a probe from before the connect failed', async () => {
    const { bridge, tracker, connected } = subscribeTracker();
    const probing = tracker.probeBridge();
    const connecting = tracker.connectPhone(IP);
    bridge.to('connect')[0].answer({ ok: true, status: phoneStatus(true) });
    await connecting;
    bridge.to('status')[0].fail();
    expect(await probing).toBeNull();
    expect(tracker.isBridgeAvailable()).toBe(true);
    expect(connected()).toBe(true);
  });

  it('stays offline when a connect is answered after unsubscribe()', async () => {
    const { bridge, tracker, connected } = subscribeTracker();
    const connecting = tracker.connectPhone(IP);
    tracker.unsubscribe();
    bridge.to('connect')[0].answer({ ok: true, status: phoneStatus(true, 3) });
    expect(await connecting).toMatchObject({ connected: false });
    expect(connected()).toBe(false);
    expect(bridge.streams).toHaveLength(1);
  });
});

describe('iPhone face values', () => {
  it('keeps telemetry in range and parameters finite for damaged packets and settings', () => {
    const { bridge, tracker } = subscribeTracker();
    bridge.stream.send('status', phoneStatus(true));
    // JSON has no NaN, but 1e999 reads as Infinity.
    const packet = facePacket({ blendShapes: { eyeBlinkLeft: 3, eyeBlinkRight: 'huge' } });
    bridge.stream.sendText('tracking', JSON.stringify(packet).replace('"huge"', '1e999'));

    const { params, telemetry } = tracker.step({ ...config, smoothing: NaN });
    // The phone names the eyes as seen in the picture; telemetry names the user's own.
    expect(telemetry).toMatchObject({ faceDetected: true, eyeBlinkL: 0, eyeBlinkR: 1 });
    expect(params!.ParamAngleX).not.toBe(0);
    expect(Object.values(params!).filter((value) => !Number.isFinite(value))).toEqual([]);
  });
});
