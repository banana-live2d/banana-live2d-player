/**
 * Moving the whole body: sideways, up and down, and toward or away from the viewer
 * (ParamBodyPosX / Y / Z, each -1..1).
 *
 * Every point of the character goes through one smooth field of the canvas position, whatever
 * part it belongs to. Parts that touch therefore stay touching: a seam between face and neck,
 * or collar and chest, cannot open. The field is stronger higher up, so the head and shoulders
 * travel and grow more than the waist, which reads as leaning rather than sliding.
 */

const signedUnit = (v: number): number =>
  Number.isFinite(v) ? (v <= -1 ? -1 : v >= 1 ? 1 : v) + 0 : 0;
const atLeastOne = (v: number): number => (Number.isFinite(v) && v > 1 ? v : 1);

/** Height over which the field grows from the waist up, in upper-body spans. */
const RISE_SPAN = 1.15;
/** Leaning in: growth at the waist, and the extra at the top (width, height). */
const LEAN_GROW = 0.055;
const LEAN_GROW_TOP_X = 0.085;
const LEAN_GROW_TOP_Y = 0.075;
/** Sideways travel at the waist and the extra at the top, in canvas widths. */
const SIDE_TRAVEL = 0.032;
const SIDE_TRAVEL_TOP = 0.058;
/** Vertical travel: less upward than downward, so rising keeps the head in the picture. */
const RISE_TRAVEL = 0.042;
const SINK_TRAVEL = 0.068;
/** Leaning in also bows the top down a little. */
const LEAN_BOW = 0.022;

export class BodyShift {
  /** False when all three parameters are at rest: `project` then returns points unchanged. */
  active = false;
  private x = 0;
  private y = 0;
  private z = 0;
  private canvasWidth = 1;
  private waistX = 0.5;
  private waistY = 0.88;
  /** Height the lean scales about: the upper chest, so a lean in enlarges the head without pushing it off the top. */
  private chestY = 0.4;
  private upperSpan = 1;
  private verticalReach = 1;
  /** Frame-hoisted torso kinematics written by `prepareFrameKinematics`. */
  rollFactor = 0;
  liftCoeff = 0;
  squeezeX = 0;

  /**
   * @param waistX, waistY the body pivot (canvas px); defaults to the lower middle of the canvas
   * @param neckY          the base of the neck (canvas px)
   * @param upperSpan      height of the upper body (canvas px)
   */
  set(
    posX: number,
    posY: number,
    posZ: number,
    canvasWidth: number,
    canvasHeight: number,
    waistX: number,
    waistY: number,
    neckY: number,
    upperSpan: number
  ): this {
    this.x = signedUnit(posX);
    this.y = signedUnit(posY);
    this.z = signedUnit(posZ);
    this.active = Math.abs(this.x) > 1e-5 || Math.abs(this.y) > 1e-5 || Math.abs(this.z) > 1e-5;

    const width = atLeastOne(canvasWidth);
    const height = atLeastOne(canvasHeight);
    const span = atLeastOne(upperSpan);
    this.canvasWidth = width;
    this.upperSpan = span;
    this.waistX = Number.isFinite(waistX) ? waistX : width * 0.5;
    this.waistY = Number.isFinite(waistY) ? waistY : height * 0.88;
    this.chestY = (Number.isFinite(neckY) ? neckY : this.waistY - span * 0.85) + span * 0.12;
    // Tied to the upper body as well as the canvas, so a very short character cannot fold over.
    this.verticalReach = Math.min(height, span * 2.2);
    return this;
  }

  /**
   * Moves a point (canvas px) through the field into out[0], out[1].
   * @param weight 0..1, how much of the shift this point takes
   * @returns the local scale, for effects sized in screen pixels
   */
  /** How far she leans toward the viewer, -1 to 1 (0 at rest). */
  get lean(): number {
    return this.z;
  }

  /** Back to rest: project() returns points unchanged until set() is called again. */
  rest(): this {
    this.x = this.y = this.z = 0;
    this.active = false;
    return this;
  }

  project(x: number, y: number, out: Float32Array | number[], weight = 1): number {
    const w = Math.max(0, signedUnit(weight));
    if (!this.active || w === 0) {
      out[0] = x;
      out[1] = y;
      return 1;
    }
    const px = this.x * w;
    const py = this.y * w;
    const pz = this.z * w;

    // 0 at the waist and below, easing to 1 at the top of the rise.
    const up = (this.waistY - y) / (this.upperSpan * RISE_SPAN);
    const t = up <= 0 ? 0 : up >= 1 ? 1 : up;
    const high = t * t * (3 - 2 * t);

    const growX = 1 + pz * (LEAN_GROW + LEAN_GROW_TOP_X * high);
    const growY = 1 + pz * (LEAN_GROW + LEAN_GROW_TOP_Y * high);
    const sideways = px * this.canvasWidth * (SIDE_TRAVEL + SIDE_TRAVEL_TOP * high);
    const vertical =
      (py >= 0 ? -py * RISE_TRAVEL : -py * SINK_TRAVEL) * this.verticalReach * (0.45 + 0.55 * high);
    const bow = pz * LEAN_BOW * this.verticalReach * high;

    out[0] = this.waistX + (x - this.waistX) * growX + sideways;
    out[1] = this.chestY + (y - this.chestY) * growY + vertical + bow;
    return (growX + growY) * 0.5;
  }
}
