// 3D mode: the histogram drawn as a height field. Pure camera math and grid sizing (no GPU, no DOM).
//
// Height = the 2D colour's tone-mapped value t = clamp(pow(log(1 + c·s) / log(1 + max·s), gamma) · exposure, 0, 1)
// (display.wgsl tone()), where c is the mean root count per pixel of a mesh cell. At 1 px per cell that is exactly
// the 2D value of each pixel; coarser cells average their pixels first (a smaller mesh, smoother peaks).
//
// World space: the visible view rectangle lies in the y = 0 plane, x in [-aspect, aspect] (left to right), z in
// [-1, 1] (top of the 2D picture at z = -1, the far side when seen from the default camera); y is up.

/** Orbit camera around a target point on the plane. */
export interface Camera {
  /** Rotation around the vertical axis, radians (0: looking from +z towards -z, the 2D picture upright). */
  yaw: number;
  /** Elevation above the plane, radians (PI/2: straight down, like the 2D view). */
  pitch: number;
  /** Distance from the target, in world units (the plane is 2 units tall). */
  distance: number;
  /** Look-at point on the plane (y = 0). */
  tx: number;
  tz: number;
}

export interface SurfaceParams {
  /** World height of t = 1 (the densest cell); the plane is 2 units tall. */
  heightScale: number;
  /** Screen pixels per mesh cell (1: one vertex per histogram pixel). Exports scale it by their pixel ratio. */
  cellPx: number;
  /** 0: the 2D colours unlit; 1: full directional lighting. */
  shading: number;
  camera: Camera;
}

export const FOV_Y = (45 * Math.PI) / 180;
export const MIN_PITCH = 0.02;
export const MAX_PITCH = Math.PI / 2 - 0.001; // straight down would make lookAt's up vector degenerate
export const MIN_DISTANCE = 0.05;
export const MAX_DISTANCE = 20;
export const CELL_PX = [1, 2, 4, 8] as const;

export const defaultCamera = (): Camera => ({ yaw: 0, pitch: 0.75, distance: 3.2, tx: 0, tz: 0 });
export const defaultSurface = (): SurfaceParams => ({ heightScale: 0.5, cellPx: 2, shading: 0.7, camera: defaultCamera() });

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Drag by (dx, dy) CSS pixels: horizontal turns around the vertical axis, vertical tilts. */
export function orbit(c: Camera, dx: number, dy: number): Camera {
  return { ...c, yaw: c.yaw - dx * 0.006, pitch: clamp(c.pitch + dy * 0.006, MIN_PITCH, MAX_PITCH) };
}

/** Moves the target along the plane so the point under the cursor roughly follows a drag of (dx, dy) CSS pixels
 * on a canvas `cssHeight` tall. */
export function pan(c: Camera, dx: number, dy: number, cssHeight: number): Camera {
  const k = (2 * c.distance * Math.tan(FOV_Y / 2)) / Math.max(cssHeight, 1); // world units per CSS px at the target
  const s = Math.sin(c.yaw);
  const co = Math.cos(c.yaw);
  // Screen right on the plane = (cos yaw, -sin yaw); screen up (away from the viewer) = (-sin yaw, -cos yaw).
  const ky = k / Math.max(Math.sin(c.pitch), 0.2); // vertical drags cover more ground at grazing angles
  return { ...c, tx: c.tx - dx * k * co + dy * ky * -s, tz: c.tz + dx * k * s + dy * ky * -co };
}

/** factor < 1 moves closer. */
export function dolly(c: Camera, factor: number): Camera {
  return { ...c, distance: clamp(c.distance * factor, MIN_DISTANCE, MAX_DISTANCE) };
}

export function eye(c: Camera): [number, number, number] {
  const h = c.distance * Math.cos(c.pitch);
  return [c.tx + h * Math.sin(c.yaw), c.distance * Math.sin(c.pitch), c.tz + h * Math.cos(c.yaw)];
}

type Vec3 = [number, number, number];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: Vec3): Vec3 => {
  const l = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / l, a[1] / l, a[2] / l];
};

/** Column-major 4x4 (WGSL mat4x4f) a·b. */
export function mul(a: Float32Array | number[], b: Float32Array | number[]): Float32Array {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}

/** World -> clip (WebGPU: depth 0..1), column-major. */
export function viewProjection(c: Camera, aspect: number): Float32Array {
  const e = eye(c);
  const f = norm(sub([c.tx, 0, c.tz], e)); // forward
  const r = norm(cross(f, [0, 1, 0]));
  const u = cross(r, f);
  const view = [r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dot(r, e), -dot(u, e), dot(f, e), 1];
  const near = c.distance * 0.01;
  const far = c.distance + 10;
  const t = 1 / Math.tan(FOV_Y / 2);
  const proj = [t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, far / (near - far), -1, 0, 0, (near * far) / (near - far), 0];
  return mul(proj, view);
}

/** Mesh vertices across and down for a width x height histogram at `cellPx` histogram pixels per cell (>= 2 each,
 * so there is at least one quad). */
export function surfaceGrid(width: number, height: number, cellPx: number): { gw: number; gh: number } {
  const g = (n: number) => Math.max(2, Math.min(n, Math.round(n / Math.max(cellPx, 1))));
  return { gw: g(width), gh: g(height) };
}

/** World position of histogram pixel centre (px, py) on the plane (y = 0) of a width x height histogram. */
export function pixelToPlane(width: number, height: number, px: number, py: number): { x: number; z: number } {
  const aspect = width / height;
  return { x: (px / width) * 2 * aspect - aspect, z: (py / height) * 2 - 1 };
}
