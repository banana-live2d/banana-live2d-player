/** Browser objects that tests can hand to the engine: they dispatch real events and know who listens. */

type Listener = EventListenerOrEventListenerObject | null;

export class ListeningTarget extends EventTarget {
  readonly #active = new Map<string, Set<Listener>>();

  override addEventListener(
    type: string,
    listener: Listener,
    options?: AddEventListenerOptions | boolean
  ): void {
    if (!this.#active.has(type)) this.#active.set(type, new Set());
    this.#active.get(type)!.add(listener);
    super.addEventListener(type, listener, options);
  }

  override removeEventListener(
    type: string,
    listener: Listener,
    options?: EventListenerOptions | boolean
  ): void {
    this.#active.get(type)?.delete(listener);
    super.removeEventListener(type, listener, options);
  }

  listenersOf(type: string): number {
    return this.#active.get(type)?.size ?? 0;
  }

  fire(type: string, fields: object = {}): void {
    this.dispatchEvent(Object.assign(new Event(type), fields));
  }
}

/** A `document` whose tab can go to the background and come back. */
export class FakePage extends ListeningTarget {
  hidden = false;

  hide(): void {
    this.hidden = true;
    this.fire('visibilitychange');
  }

  show(): void {
    this.hidden = false;
    this.fire('visibilitychange');
  }
}

/** A promise that the test settles by hand. */
export function openPromise<T = void>() {
  let settle!: { resolve: (value: T) => void; reject: (reason: unknown) => void };
  const promise = new Promise<T>((resolve, reject) => (settle = { resolve, reject }));
  return { promise, ...settle };
}
