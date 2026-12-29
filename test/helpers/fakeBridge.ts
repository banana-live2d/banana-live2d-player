/** The local iPhone bridge as the browser sees it: an event stream plus a few HTTP routes. */
import { vi } from 'vitest';
import { ListeningTarget } from './fakePage.ts';

type Route = 'status' | 'connect' | 'disconnect' | 'control';

export class BridgeStream extends ListeningTarget {
  readyState = 1;

  constructor(readonly url: string) {
    super();
  }

  close(): void {
    this.readyState = 2;
  }

  send(type: 'status' | 'tracking' | 'control', body: object): void {
    this.sendText(type, JSON.stringify(body));
  }

  /** An event whose text is passed on as it is, for bodies that are not proper JSON. */
  sendText(type: string, data: string): void {
    this.fire(type, { data });
  }

  /** The connection breaks. The browser either tries again by itself or gives up. */
  breakOff(then: 'retries' | 'gives up'): void {
    this.readyState = then === 'retries' ? 0 : 2;
    this.fire('error');
  }

  comeBack(): void {
    this.readyState = 1;
    this.fire('open');
  }
}

interface BridgeRequest {
  route: Route;
  body: unknown;
  answer: (body: unknown, status?: number) => void;
  answerText: (text: string, status?: number) => void;
  fail: () => void;
}

/** Installs the bridge; every request waits until the test answers it. */
export function plugInBridge() {
  const streams: BridgeStream[] = [];
  const requests: BridgeRequest[] = [];
  vi.stubGlobal('window', {});
  vi.stubGlobal(
    'EventSource',
    class extends BridgeStream {
      constructor(url: string) {
        super(url);
        streams.push(this);
      }
    }
  );
  vi.stubGlobal(
    'fetch',
    (url: string, init?: RequestInit) =>
      new Promise<Response>((resolve, reject) => {
        const reply = (text: string, status: number, type: string) =>
          resolve(new Response(text, { status, headers: { 'content-type': type } }));
        requests.push({
          route: url.split('/').at(-1) as Route,
          body: init?.body ? JSON.parse(init.body as string) : undefined,
          answer: (body, status = 200) => reply(JSON.stringify(body), status, 'application/json'),
          answerText: (text, status = 200) => reply(text, status, 'text/html'),
          fail: () => reject(new TypeError('network down')),
        });
      })
  );
  return {
    get stream(): BridgeStream {
      return streams.at(-1)!;
    },
    streams,
    /** All requests to one route, oldest first. */
    to: (route: Route) => requests.filter((request) => request.route === route),
  };
}

/** Status report of the bridge; `seq` is its running number, if the bridge sends one. */
export function phoneStatus(connected: boolean, seq?: number) {
  return {
    connected,
    receiving: connected,
    iphoneIp: '10.0.0.7',
    iphonePort: 21412,
    listenPort: 11125,
    pps: connected ? 60 : 0,
    pcIps: ['10.0.0.2'],
    lastError: null,
    ...(seq === undefined ? {} : { statusSeq: seq }),
  };
}

const LEVEL = { x: 0, y: 0, z: 0 };

export function facePacket(fields: object = {}) {
  return {
    timestamp: 1,
    hotkey: -1,
    faceFound: true,
    rotation: { ...LEVEL, x: 12 },
    position: LEVEL,
    eyeLeft: LEVEL,
    eyeRight: LEVEL,
    blendShapes: {},
    ...fields,
  };
}
