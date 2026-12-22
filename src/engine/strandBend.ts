/**
 * Strands of hanging hair that bend along their own centre line (rig.json `parts[].strand`).
 *
 * A strand is a path from its root to its tip. Its root stays with whatever it grows out of;
 * from there the bend builds up along the length, so the middle swings a little and the tip
 * swings most, and the strand keeps its length instead of being sheared. Two pendulums drive
 * it: the first bends the strand as a whole, the second, which follows later, adds the curl of
 * the last stretch. A strand may grow out of another one and then rides on it.
 *
 * No WebGL here, so the tests run the same arithmetic as the renderer.
 */

export interface StrandSpec {
  /** Centre line at rest, canvas px, root first. */
  readonly path: readonly (readonly [number, number])[];
  /** Id of the strand part this one grows out of. */
  readonly parent?: string;
  /** 0 = an inner strand (short, quick swing) ... 1 = an outer one (wide, slow, late swing). */
  readonly outer: number;
  /** Bend at the tip for a pendulum at 1, radians. */
  readonly amp: number;
}

/** Where a mapped point is written. */
type Out = [number, number] | Float32Array;

/** Pieces the path is cut into; the bend is constant over one. */
const STEPS = 40;

/** Share of the tip's bend reached at s (0 root, 1 tip) by the first and second pendulum. */
function strandBendAt(s: number, b1: number, b2: number): number {
  const t = s < 0 ? 0 : s > 1 ? 1 : s;
  return 0.5 * b1 * t * t * (3 - 2 * t) + 0.5 * b2 * t * t;
}

function resample(path: StrandSpec['path']): Float64Array {
  // Catmull-Rom through the points, then even steps along the length.
  const fine: number[] = [];
  const at = (i: number) => path[Math.max(0, Math.min(path.length - 1, i))];
  for (let i = 0; i < path.length - 1; i++) {
    const [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    for (let k = 0; k < 12; k++) {
      const t = k / 12,
        t2 = t * t,
        t3 = t2 * t;
      for (const j of [0, 1] as const) {
        fine.push(
          0.5 *
            (2 * b[j] +
              (c[j] - a[j]) * t +
              (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t2 +
              (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t3)
        );
      }
    }
  }
  const last = path[path.length - 1];
  fine.push(last[0], last[1]);
  const n = fine.length / 2,
    len = new Float64Array(n);
  for (let i = 1; i < n; i++)
    len[i] =
      len[i - 1] + Math.hypot(fine[2 * i] - fine[2 * i - 2], fine[2 * i + 1] - fine[2 * i - 1]);
  const out = new Float64Array((STEPS + 1) * 2);
  for (let i = 0, k = 0; i <= STEPS; i++) {
    const want = (len[n - 1] * i) / STEPS;
    while (k < n - 2 && len[k + 1] < want) k++;
    const f = (want - len[k]) / Math.max(1e-9, len[k + 1] - len[k]);
    out[2 * i] = fine[2 * k] + (fine[2 * k + 2] - fine[2 * k]) * f;
    out[2 * i + 1] = fine[2 * k + 1] + (fine[2 * k + 3] - fine[2 * k + 1]) * f;
  }
  return out;
}

export class Strand {
  private readonly rest: Float64Array;
  private readonly live: Float64Array;
  private readonly angle = new Float64Array(STEPS + 1);
  private readonly correction = new Float64Array((STEPS + 1) * 2);
  private joint: Float32Array | null = null;
  /** Where along the parent the root sits, in steps. */
  private readonly seat: number;
  readonly spec: StrandSpec;
  readonly parent: Strand | null;

  constructor(spec: StrandSpec, parent: Strand | null) {
    this.spec = spec;
    this.parent = parent;
    this.rest = resample(spec.path);
    this.live = Float64Array.from(this.rest);
    this.seat = parent ? parent.locate(this.rest[0], this.rest[1]) : 0;
  }

  /** The nearest place on the path to a rest point, in steps from the root (fractional). */
  locate(x: number, y: number): number {
    const r = this.rest;
    let best = Infinity,
      at = 0;
    for (let i = 0; i < STEPS; i++) {
      const ax = r[2 * i],
        ay = r[2 * i + 1],
        dx = r[2 * i + 2] - ax,
        dy = r[2 * i + 3] - ay;
      const f = Math.max(
        0,
        Math.min(1, ((x - ax) * dx + (y - ay) * dy) / Math.max(1e-9, dx * dx + dy * dy))
      );
      const d = (ax + dx * f - x) ** 2 + (ay + dy * f - y) ** 2;
      if (d < best) {
        best = d;
        at = i + f;
      }
    }
    return at;
  }

  /**
   * Bends the strand. inner / outer: the two pendulum pairs [whole strand, last stretch].
   * rootDx: how far whatever carries the root has swung (strands without a parent).
   */
  update(
    inner: readonly [number, number],
    outer: readonly [number, number],
    rootDx: number,
    out: Out
  ): void {
    this.updateScalars(inner[0], inner[1], outer[0], outer[1], rootDx, out);
  }

  /** Allocation-free scalar overload of `update`. */
  updateScalars(
    inner0: number,
    inner1: number,
    outer0: number,
    outer1: number,
    rootDx: number,
    out: Out
  ): void {
    const { outer: o, amp } = this.spec,
      r = this.rest,
      l = this.live;
    const b1 = inner0 + (outer0 - inner0) * o,
      b2 = inner1 + (outer1 - inner1) * o;
    let carried = 0;
    if (this.parent) {
      carried = this.parent.map(r[0], r[1], this.seat, out);
      l[0] = out[0];
      l[1] = out[1];
    } else {
      l[0] = r[0] + rootDx;
      l[1] = r[1];
    }
    this.angle[0] = carried;
    for (let i = 1; i <= STEPS; i++) {
      // A push to the right (+) turns a hanging strand counter-clockwise on a y-down canvas.
      const a = carried - amp * strandBendAt((i - 0.5) / STEPS, b1, b2);
      const c = Math.cos(a),
        s = Math.sin(a),
        dx = r[2 * i] - r[2 * i - 2],
        dy = r[2 * i + 1] - r[2 * i - 1];
      l[2 * i] = l[2 * i - 2] + dx * c - dy * s;
      l[2 * i + 1] = l[2 * i - 1] + dx * s + dy * c;
      this.angle[i] = carried - amp * strandBendAt(i / STEPS, b1, b2);
    }
  }

  /** Transport the overlapping part of a fork with the parent's bend. */
  mapBound(x: number, y: number, at: number, index: number, out: Out): void {
    this.map(x, y, at, out);
    const joint = this.joint;
    if (!joint || !joint[index] || !this.parent) return;
    const a = out[0],
      b = out[1],
      w = joint[index];
    this.parent.map(x, y, joint[index + 1], out);
    out[0] = a + (out[0] - a) * w;
    out[1] = b + (out[1] - b) * w;
  }

  /** Soften the path coordinate across a curl, where the nearest point
   * can switch abruptly between the two sides of a lock. Precompute the
   * overlap with its parent once, in the same undeformed space. */
  bindGrid(verts: Float32Array, at: Float32Array, cols: number, rows: number, span: number): void {
    const w = cols + 1;
    if (w * (rows + 1) === at.length) {
      const b = new Float32Array(at.length);
      for (let step = 0; step < 8; step++) {
        for (let i = 0; i < at.length; i++) {
          const j = i % w;
          const l = at[j === 0 ? i : i - 1],
            r = at[j === cols ? i : i + 1];
          const u = at[i < w ? i : i - w],
            d = at[i >= w * rows ? i : i + w];
          b[i] = 0.25 * at[i] + 0.1875 * (l + r + u + d);
        }
        at.set(b);
      }
    }
    if (!this.parent) return;
    const joint = (this.joint = new Float32Array(verts.length));
    for (let k = 0; k < verts.length; k += 2) {
      const x = verts[k],
        y = verts[k + 1];
      const dist = Math.hypot(x - this.rest[0], y - this.rest[1]);
      const t = Math.min(1, Math.max(0, (dist / span - 0.53) / 0.84));
      if (t >= 1) continue;
      joint[k] = 1 - t * t * (3 - 2 * t);
      joint[k + 1] = this.parent.locate(x, y);
    }
  }

  /** The head and the shoulders turn differently. The transition can stretch
   * a lock that falls across both. Take up part of that strain along its
   * projected tangent, keeping the root glued to the parent. */
  constrain(
    project: (x: number, y: number, rx: number, ry: number, out: Out) => void,
    span: number,
    out: Out
  ): void {
    const a = this.rest,
      b = this.live,
      c = this.correction;
    if (this.parent) this.parent.takeUp(this.seat, out);
    else out[0] = out[1] = 0;
    c[0] = out[0];
    c[1] = out[1];
    let dx = 0,
      dy = 0,
      dist = 0;
    project(b[0], b[1], a[0], a[1], out);
    let x = out[0],
      y = out[1];
    for (let i = 2; i < c.length; i += 2) {
      project(b[i], b[i + 1], a[i], a[i + 1], out);
      const u = out[0] - x,
        v = out[1] - y;
      const len = Math.hypot(a[i] - a[i - 2], a[i + 1] - a[i - 1]);
      const t = Math.min(1, (dist + len * 0.5) / (0.43 * span));
      const pull = t * t * (3 - 2 * t) * 0.85 * (len / Math.max(1e-6, Math.hypot(u, v)) - 1);
      dist += len;
      dx += u * pull;
      dy += v * pull;
      // Bound the accumulated shift. The outside lengths keep more of their
      // horizontal parallax, especially at full pitch.
      const w = 1 / Math.sqrt(1 + (dx * dx + dy * dy) / (0.5 * span * span));
      c[i] = c[0] + dx * w * (1 - 0.42 * this.spec.outer);
      c[i + 1] = c[1] + dy * w;
      x = out[0];
      y = out[1];
    }
  }

  takeUp(at: number, out: Out, index = -1): void {
    const j = Math.min(STEPS - 1, Math.floor(at)),
      k = 2 * j;
    const c = this.correction,
      f = at - j;
    out[0] = c[k] + f * (c[k + 2] - c[k]);
    out[1] = c[k + 1] + f * (c[k + 3] - c[k + 1]);
    const joint = this.joint;
    if (index < 0 || !joint || !joint[index] || !this.parent) return;
    const a = out[0],
      b = out[1],
      w = joint[index];
    this.parent.takeUp(joint[index + 1], out);
    out[0] = a + (out[0] - a) * w;
    out[1] = b + (out[1] - b) * w;
  }

  /** Carries a rest point lying beside the path at `at` steps; returns the bend there. */
  map(x: number, y: number, at: number, out: Out): number {
    const i = Math.min(STEPS - 1, Math.floor(at)),
      f = at - i,
      r = this.rest,
      l = this.live;
    const a = this.angle[i] + (this.angle[i + 1] - this.angle[i]) * f;
    const dx = x - (r[2 * i] + (r[2 * i + 2] - r[2 * i]) * f),
      dy = y - (r[2 * i + 1] + (r[2 * i + 3] - r[2 * i + 1]) * f);
    const c = Math.cos(a),
      s = Math.sin(a);
    out[0] = l[2 * i] + (l[2 * i + 2] - l[2 * i]) * f + dx * c - dy * s;
    out[1] = l[2 * i + 1] + (l[2 * i + 3] - l[2 * i + 1]) * f + dx * s + dy * c;
    return a;
  }
}

/** Builds every strand, parents first. Throws on an unknown parent or a loop. */
export function buildStrands(specs: ReadonlyMap<string, StrandSpec>): Map<string, Strand> {
  const done = new Map<string, Strand>();
  const open = new Set<string>();
  const make = (id: string): Strand => {
    const had = done.get(id);
    if (had) return had;
    const spec = specs.get(id);
    if (!spec) throw new Error(`strand parent "${id}" is not a strand`);
    if (open.has(id)) throw new Error(`strand "${id}" grows out of itself`);
    open.add(id);
    const strand = new Strand(spec, spec.parent ? make(spec.parent) : null);
    done.set(id, strand);
    return strand;
  };
  for (const id of specs.keys()) make(id);
  return done; // insertion order: every parent comes before its children
}
