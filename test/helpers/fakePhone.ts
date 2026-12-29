/** A phone with motion sensors, installed as `window` and `document`. */
import { vi } from 'vitest';
import { FakePage, ListeningTarget } from './fakePage.ts';

type Permission = 'granted' | 'denied';

/** `askPermission` makes it an iOS phone, which prompts before it reports its orientation. */
export function plugInPhone(askPermission?: () => Promise<Permission>) {
  const page = new FakePage();
  const window = Object.assign(new ListeningTarget(), {
    isSecureContext: true,
    screen: { orientation: { angle: 0 } },
    DeviceOrientationEvent: { requestPermission: askPermission },
    setTimeout: (run: () => void, ms: number) => setTimeout(run, ms),
    clearTimeout: (id: number) => clearTimeout(id),
  });
  vi.stubGlobal('window', window);
  vi.stubGlobal('document', page);
  return {
    page,
    window,
    /** The phone is held front-back at `beta` and left-right at `gamma` degrees. */
    hold: (beta: number, gamma: number) => window.fire('deviceorientation', { beta, gamma }),
  };
}
