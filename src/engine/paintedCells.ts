/** Gather the cells touching ink, including a generous filtering border. A
 * summed-area table of small tiles keeps thin (even one-alpha) lines, unlike
 * downsampling the image. The original indices stay available for small
 * views, procedurally drawn shapes and inspection of the complete mesh. */
export function paintedCells(
  alpha: { w: number; h: number; data: Uint8Array },
  size: { w: number; h: number },
  uv: Float32Array,
  grid: Uint16Array
): Uint16Array | null {
  const { w, h, data } = alpha;
  const stride = Math.ceil(w / 8) + 1,
    rows = Math.ceil(h / 8) + 1;
  const table = new Uint32Array(rows * stride);
  for (let y = 0; y < h; y++) {
    const at = y * w,
      row = ((y >> 3) + 1) * stride + 1;
    for (let x = 0; x < w; x++) if (data[at + x]) table[row + (x >> 3)] = 1;
  }
  for (let y = 1; y < rows; y++) {
    let total = 0;
    for (let i = y * stride + 1; i < (y + 1) * stride; i++) {
      total += table[i];
      table[i] = total + table[i - stride];
    }
  }
  const mx = 14 / size.w,
    my = 14 / size.h;
  const live = new Uint16Array(grid.length);
  let n = 0;
  for (let i = 0; i < grid.length; i += 6) {
    const tl = 2 * grid[i],
      br = 2 * grid[i + 5];
    let x0 = Math.max(0, Math.min(stride - 1, Math.floor(((uv[tl] - mx) * w) / 8)));
    let y0 = Math.max(0, Math.min(rows - 1, Math.floor(((uv[tl + 1] - my) * h) / 8)));
    let x1 = Math.max(0, Math.min(stride - 1, Math.ceil(((uv[br] + mx) * w) / 8)));
    let y1 = Math.max(0, Math.min(rows - 1, Math.ceil(((uv[br + 1] + my) * h) / 8)));
    if (x0 > x1) {
      const t = x0;
      x0 = x1;
      x1 = t;
    }
    if (y0 > y1) {
      const t = y0;
      y0 = y1;
      y1 = t;
    }
    const r0 = y0 * stride;
    const r1 = y1 * stride;
    if (table[r1 + x1] + table[r0 + x0] > table[r1 + x0] + table[r0 + x1]) {
      for (let k = i; k < i + 6; k++) live[n++] = grid[k];
    }
  }
  return n >= grid.length * 0.95 ? null : live.subarray(0, n);
}
