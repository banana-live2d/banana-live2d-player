export interface CanvasRectLike {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * Convert CSS client coordinates into clamped WebGL framebuffer pixel coordinates
 * with Y-axis flipped (origin at bottom-left). Returns null when outside the canvas.
 */
export function resolveCanvasPixelCoords(
  clientX: number,
  clientY: number,
  rect: CanvasRectLike,
  canvasWidth: number,
  canvasHeight: number
): { glX: number; glY: number } | null {
  if (
    !Number.isFinite(clientX) ||
    !Number.isFinite(clientY) ||
    !Number.isFinite(rect.left) ||
    !Number.isFinite(rect.top) ||
    !Number.isFinite(rect.width) ||
    !Number.isFinite(rect.height) ||
    !Number.isFinite(canvasWidth) ||
    !Number.isFinite(canvasHeight) ||
    rect.width <= 0 ||
    rect.height <= 0 ||
    canvasWidth <= 0 ||
    canvasHeight <= 0
  ) {
    return null;
  }
  const relX = clientX - rect.left;
  const relY = clientY - rect.top;
  if (relX < 0 || relY < 0 || relX >= rect.width || relY >= rect.height) {
    return null;
  }
  const scaleX = canvasWidth / rect.width;
  const scaleY = canvasHeight / rect.height;
  const px = Math.min(canvasWidth - 1, Math.max(0, Math.floor(relX * scaleX)));
  const py = Math.min(canvasHeight - 1, Math.max(0, Math.floor(relY * scaleY)));
  return {
    glX: px,
    glY: canvasHeight - 1 - py,
  };
}
