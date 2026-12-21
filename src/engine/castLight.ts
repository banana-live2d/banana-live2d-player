/** Relative length of the shadow cast along a directional light.
 * Keep the straight-on pose exact. The projected length on a curved
 * cheek approaches a limit as the light grazes the silhouette.
 */
export function lightReach(lz: number, incidence: number, limit?: number): number {
  const gain = lz / Math.max(0.2, incidence);
  if (limit === undefined || gain <= 1) return gain;
  if (limit <= 1) return 1;
  const x = gain - 1;
  return 1 + x / Math.hypot(1, x / (limit - 1));
}

/** Use a drawing-space grid, independent of camera pan and rotation. Reserve a
 * filter border around the viewport even when zoomed in or rendering a tile.
 * The origin moves only in whole texels. The penumbra may change with pitch
 * without resampling the entire mask on each frame. */
export function castProjection(
  out: Float32Array,
  canvasW: number,
  canvasH: number,
  width: number,
  height: number,
  zoom: number,
  panX: number,
  panY: number,
  radius: number
): void {
  const s = Math.max(1e-6, zoom * Math.min(width / canvasW, height / canvasH));
  const pad = 2 * radius + 3;
  // Leave two physical texels per border for rounding and bilinear support.
  const k = Math.min(
    1,
    2 / Math.max(radius, 1),
    Math.max(1, width - 4) / (width / s + 2 * pad),
    Math.max(1, height - 4) / (height / s + 2 * pad)
  );
  const cx = canvasW * 0.5 - (panX * width) / (2 * s);
  const cy = canvasH * 0.5 + (panY * height) / (2 * s);
  out[0] = k / width;
  out[1] = k / height;
  out[2] = -Math.floor(cx * k - 0.5 * width) / width;
  out[3] = -Math.floor(cy * k - 0.5 * height) / height;
}

/** One filtered silhouette for all overlapping casters. u_cast.xy transforms
 * drawing coordinates to clip texture UVs with translation zw.
 * The same kernel can be used on a screen-space fringe mask.
 */
export const CAST_FILTER = `
uniform vec4 u_cast;
uniform vec2 u_castStep;
float castTap(vec2 p) {
  return textureLod(u_clipMask,p,0.).a;
}
float castMask(vec2 p) {
  vec2 x=vec2(u_castStep.x,0.), y=vec2(0.,u_castStep.y);
  float center = castTap(p);
  float inner = castTap(p-x)+castTap(p+x)+castTap(p-y)+castTap(p+y);
  float outer = castTap(p-x-y)+castTap(p+x-y)+castTap(p-x+y)+castTap(p+x+y);
  return (4.*center+2.*inner+outer)*.0625;
}
`;
