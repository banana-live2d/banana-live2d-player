/** One tilted eyelid. The white and both lashes share the same closing curve. */
interface EyeBounds {
  x: number;
  y: number;
  w: number;
  h: number;
}

function smooth(a: number, b: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

export class LidProjection {
  active = false;
  shade = 0;
  taper = 0;
  visibility = 1;
  lowerLift = 1;
  fold = 0;
  /** Cached sclera part metadata & smoothed lid edges for zero-lookup vertex loops. */
  scleraPart: { alpha?: unknown; meta: { bounds: EyeBounds } } | null = null;
  edgesCache: {
    part: unknown;
    top: Float32Array;
    bot: Float32Array;
    i0: number;
    i1: number;
  } | null = null;
  private bow = 1;
  private thick = 0;
  private slope = 0;

  prepare(active: boolean, open: number, smile: number, away: number, angle: number): void {
    this.active = active;
    this.shade = active ? 0.35 * (1 - smooth(0.1, 0.5, open)) : 0;
    this.taper = active ? 1 - smooth(0.05, 0.48, open) : 0;
    this.visibility = active ? smooth(0.1, 0.195, open) : 1;
    this.lowerLift = active ? smooth(0, 0.35, open) : 1;
    this.fold = active ? 1 - smooth(0, 0.25, open) : 0;
    if (!active) return;

    this.bow = 1 - 1.85 * smile;
    this.thick = 0.128 * (1 - 0.35 * away);
    this.slope = Math.tan(angle);
  }

  /** Continue the parabola with a matching tangent past the corners to avoid hooks. */
  arc(t: number): number {
    const x = Math.abs(t);
    const u = x <= 0.82 ? x : 0.82 + 0.43 * (1 - Math.exp((0.82 - x) / 0.43));
    return this.bow * (1 - u * u);
  }

  /** Flatten the fan into a tapered stroke while keeping a positive vertical derivative.
   * A saturated curve alone made the empty margins sample distant mip levels. */
  upperY(
    eye: EyeBounds,
    x: number,
    y: number,
    across: number,
    line: number,
    lifted: number
  ): number {
    const mid = eye.y + (x - (eye.x + eye.w * 0.5)) * this.slope;
    const dy = (y - mid) / (0.19 * eye.h);
    const taper = 1 - 0.82 * smooth(0.53, 1.44, across);
    const ink = ((this.thick - 0.024) * taper * dy) / Math.sqrt(1 + dy * dy);
    const target = line + eye.h * (ink + 0.024 * dy - 0.04);
    return lifted + (target - lifted) * this.fold;
  }
}
