import { describe, expect, it } from 'vitest';
import {
  FOV_Y,
  MAX_DISTANCE,
  MAX_PITCH,
  MIN_DISTANCE,
  MIN_PITCH,
  defaultCamera,
  dolly,
  eye,
  orbit,
  pan,
  pixelToPlane,
  surfaceGrid,
  viewProjection,
  type Camera,
} from '../src/core/surface';

/** World point -> normalised device coordinates (x right, y up, depth 0..1). */
function project(c: Camera, aspect: number, p: [number, number, number]): { x: number; y: number; z: number; w: number } {
  const m = viewProjection(c, aspect);
  const v = [0, 1, 2, 3].map((r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
  return { x: v[0] / v[3], y: v[1] / v[3], z: v[2] / v[3], w: v[3] };
}

describe('viewProjection', () => {
  it('puts the target at the centre of the screen, inside the depth range', () => {
    for (const c of [defaultCamera(), { yaw: 1.2, pitch: 0.3, distance: 2, tx: 0.4, tz: -0.7 }]) {
      const p = project(c, 16 / 9, [c.tx, 0, c.tz]);
      expect(p.x).toBeCloseTo(0, 6);
      expect(p.y).toBeCloseTo(0, 6);
      expect(p.z).toBeGreaterThan(0);
      expect(p.z).toBeLessThan(1);
      expect(p.w).toBeGreaterThan(0);
    }
  });

  it('from the default camera the 2D picture is upright: its top (z = -1) is higher, its right (x > 0) is right', () => {
    const c = defaultCamera();
    expect(project(c, 1.5, [0, 0, -1]).y).toBeGreaterThan(project(c, 1.5, [0, 0, 1]).y);
    expect(project(c, 1.5, [1, 0, 0]).x).toBeGreaterThan(0);
    expect(project(c, 1.5, [0, 0.5, 0]).y).toBeGreaterThan(0); // height goes up the screen
  });

  it('looking straight down from 1/tan(fov/2), the plane fills the screen like the 2D view', () => {
    const aspect = 1.6;
    const c: Camera = { yaw: 0, pitch: MAX_PITCH, distance: 1 / Math.tan(FOV_Y / 2), tx: 0, tz: 0 };
    const tl = project(c, aspect, [-aspect, 0, -1]);
    const br = project(c, aspect, [aspect, 0, 1]);
    expect(tl.x).toBeCloseTo(-1, 2);
    expect(tl.y).toBeCloseTo(1, 2);
    expect(br.x).toBeCloseTo(1, 2);
    expect(br.y).toBeCloseTo(-1, 2);
  });

  it('nearer points get smaller depth', () => {
    const c = defaultCamera();
    expect(project(c, 1, [0, 0, 0.8]).z).toBeLessThan(project(c, 1, [0, 0, -0.8]).z);
  });
});

describe('camera controls', () => {
  it('orbit clamps the elevation and keeps the distance', () => {
    const c = defaultCamera();
    expect(orbit(c, 0, 1e6).pitch).toBe(MAX_PITCH);
    expect(orbit(c, 0, -1e6).pitch).toBe(MIN_PITCH);
    const o = orbit(c, 100, 0);
    expect(o.yaw).not.toBe(c.yaw);
    const e = eye(o);
    expect(Math.hypot(e[0] - o.tx, e[1], e[2] - o.tz)).toBeCloseTo(c.distance, 9);
  });

  it('dolly clamps the distance', () => {
    expect(dolly(defaultCamera(), 1e-9).distance).toBe(MIN_DISTANCE);
    expect(dolly(defaultCamera(), 1e9).distance).toBe(MAX_DISTANCE);
  });

  it('pan moves the picture with the drag, whatever the yaw', () => {
    for (const yaw of [0, 0.9, Math.PI, -2]) {
      const c: Camera = { ...defaultCamera(), yaw };
      const p0 = project(c, 1, [0, 0, 0]);
      const right = project(pan(c, 50, 0, 800), 1, [0, 0, 0]);
      const down = project(pan(c, 0, 50, 800), 1, [0, 0, 0]);
      expect(right.x).toBeGreaterThan(p0.x + 0.05); // dragged right: the origin moved right on screen
      expect(Math.abs(right.y - p0.y)).toBeLessThan(0.02);
      expect(down.y).toBeLessThan(p0.y - 0.05); // dragged down: it moved down
      expect(Math.abs(down.x - p0.x)).toBeLessThan(0.02);
    }
  });
});

describe('surfaceGrid / pixelToPlane', () => {
  it('one vertex per pixel at 1 px, fewer at coarser cells, never below 2', () => {
    expect(surfaceGrid(640, 360, 1)).toEqual({ gw: 640, gh: 360 });
    expect(surfaceGrid(640, 360, 4)).toEqual({ gw: 160, gh: 90 });
    expect(surfaceGrid(641, 361, 2.5)).toEqual({ gw: 256, gh: 144 });
    expect(surfaceGrid(3, 1, 8)).toEqual({ gw: 2, gh: 2 });
    expect(surfaceGrid(100, 100, 0.5)).toEqual({ gw: 100, gh: 100 }); // < 1 px per cell is clamped to 1
  });

  it('maps the picture onto x in [-aspect, aspect], z in [-1, 1]', () => {
    expect(pixelToPlane(400, 200, 0, 0)).toEqual({ x: -2, z: -1 });
    expect(pixelToPlane(400, 200, 400, 200)).toEqual({ x: 2, z: 1 });
    expect(pixelToPlane(400, 200, 200, 100)).toEqual({ x: 0, z: 0 });
  });
});
