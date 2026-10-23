import { describe, expect, it } from 'vitest';
import { frameTime, interpolateCamera, interpolateSurface, stateAt, statesFor, turntableKeys, type Keyframe, type PathFallback, type PathOptions } from '../src/core/animation';
import { defaultCamera, type Camera } from '../src/core/surface';

const c = (re: number, im = 0) => ({ re, im });
const cam = (o: Partial<Camera> = {}): Camera => ({ ...defaultCamera(), ...o });
const deg = (d: number) => (d * Math.PI) / 180;
const rect = { cx: 0, cy: 0, halfW: 1.5, halfH: 1 };
const fallback: PathFallback = { view: rect, exposure: 1, gamma: 0.6 };
const linear: PathOptions = { easing: 'linear', loop: false };
const key = (re: number, extra: Partial<Keyframe> = {}): Keyframe => ({ coeffs: [c(re)], ...extra });
/** a - b as a signed angle in (-π, π]: 0 when they are the same orientation modulo 2π. */
const angleDiff = (a: number, b: number) => Math.atan2(Math.sin(a - b), Math.cos(a - b));

describe('interpolateCamera', () => {
  it('turns yaw the short way round: 170° -> -170° passes 180°, not 0°', () => {
    const a = cam({ yaw: deg(170) });
    const b = cam({ yaw: deg(-170) });
    expect(interpolateCamera(a, b, 0.5).yaw).toBeCloseTo(deg(180), 12);
    expect(interpolateCamera(b, a, 0.5).yaw).toBeCloseTo(deg(-180), 12);
    expect(interpolateCamera(a, b, 0.25).yaw).toBeCloseTo(deg(175), 12);
  });
  it('wraps the difference into (-π, π]: an exact half turn goes the positive way', () => {
    expect(interpolateCamera(cam({ yaw: 0 }), cam({ yaw: deg(100) }), 0.5).yaw).toBeCloseTo(deg(50), 12);
    expect(interpolateCamera(cam({ yaw: 0 }), cam({ yaw: Math.PI }), 0.5).yaw).toBeCloseTo(Math.PI / 2, 12);
    expect(interpolateCamera(cam({ yaw: 0 }), cam({ yaw: -Math.PI }), 0.5).yaw).toBeCloseTo(Math.PI / 2, 12);
    expect(interpolateCamera(cam({ yaw: 0 }), cam({ yaw: 5 * Math.PI }), 0.5).yaw).toBeCloseTo(Math.PI / 2, 12);
  });
  it('pitch and target are linear, distance geometric', () => {
    const a = cam({ pitch: 0.2, distance: 2, tx: -1, tz: 4 });
    const b = cam({ pitch: 1.2, distance: 8, tx: 3, tz: 0 });
    const m = interpolateCamera(a, b, 0.5);
    expect(m.pitch).toBeCloseTo(0.7, 12);
    expect(m.distance).toBeCloseTo(4, 12);
    expect(m.tx).toBeCloseTo(1, 12);
    expect(m.tz).toBeCloseTo(2, 12);
    expect(interpolateCamera(a, b, 0.25).distance).toBeCloseTo(2 ** 1.5, 12);
  });
  it('is exact at f = 0', () => {
    const a = cam({ yaw: 0.3, distance: 1.7 });
    expect(interpolateCamera(a, cam({ yaw: 2, distance: 9 }), 0)).toEqual(a);
  });
});

describe('interpolateSurface', () => {
  it('height scale geometric, shading linear', () => {
    const m = interpolateSurface({ heightScale: 0.25, shading: 0 }, { heightScale: 1, shading: 1 }, 0.5);
    expect(m.heightScale).toBeCloseTo(0.5, 12);
    expect(m.shading).toBeCloseTo(0.5, 12);
  });
  it('falls back to a linear height scale when an end is zero', () => {
    expect(interpolateSurface({ heightScale: 0, shading: 0.7 }, { heightScale: 1, shading: 0.7 }, 0.5).heightScale).toBeCloseTo(0.5, 12);
  });
});

describe('stateAt camera channel', () => {
  it('geometric distance midpoint: 2 -> 8 at t = .5 is 4 (linear easing)', () => {
    const keys = [key(0, { camera: cam({ distance: 2 }) }), key(1, { camera: cam({ distance: 8 }) })];
    expect(stateAt(keys, 0.5, linear, fallback).camera!.distance).toBeCloseTo(4, 12);
  });
  it('a keyframe without a camera takes the value between the nearest keyframes that have one', () => {
    const keys = [key(0, { camera: cam({ yaw: 0, distance: 1 }) }), key(1), key(2, { camera: cam({ yaw: 1, distance: 4 }) })];
    const mid = stateAt(keys, 0.5, linear, fallback).camera!;
    expect(mid.yaw).toBeCloseTo(0.5, 12);
    expect(mid.distance).toBeCloseTo(2, 12);
    expect(stateAt(keys, 0.25, linear, fallback).camera!.distance).toBeCloseTo(Math.sqrt(2), 12);
  });
  it('holds the first camera before it and the last one after it', () => {
    const k0 = cam({ yaw: 0.4, distance: 2 });
    const k1 = cam({ yaw: 1.4, distance: 5 });
    const keys = [key(0), key(1, { camera: k0 }), key(2, { camera: k1 }), key(3)];
    expect(stateAt(keys, 0, linear, fallback).camera).toEqual(k0);
    expect(stateAt(keys, 0.2, linear, fallback).camera).toEqual(k0);
    expect(stateAt(keys, 0.8, linear, fallback).camera).toEqual(k1);
    expect(stateAt(keys, 1, linear, fallback).camera).toEqual(k1);
  });
  it('a single camera keyframe is held everywhere', () => {
    const k = cam({ yaw: 2 });
    const keys = [key(0), key(1, { camera: k }), key(2)];
    for (const t of [0, 0.3, 0.5, 1]) expect(stateAt(keys, t, linear, fallback).camera).toEqual(k);
  });
  it('hits camera keyframes exactly', () => {
    const ks = [cam({ yaw: 0.1 }), cam({ yaw: 3.0, distance: 7 }), cam({ yaw: -2, pitch: 0.3 })];
    const keys = ks.map((camera, i) => key(i, { camera }));
    ks.forEach((camera, i) => expect(stateAt(keys, i / 2, linear, fallback).camera).toEqual(camera));
  });
  it('smooth easing applies to the camera: the same eased position as the coefficients', () => {
    const keys = [key(0, { camera: cam({ distance: 1 }) }), key(1, { camera: cam({ distance: 16 }) })];
    const smooth: PathOptions = { easing: 'smooth', loop: false };
    const t = 0.2;
    const eased = t * t * (3 - 2 * t);
    expect(stateAt(keys, t, smooth, fallback).camera!.distance).toBeCloseTo(16 ** eased, 12);
    expect(stateAt(keys, t, smooth, fallback).camera!.distance).not.toBeCloseTo(16 ** t, 3);
  });
  it('with loop the camera returns to the first keyframe, the short way', () => {
    const keys = [key(0, { camera: cam({ yaw: deg(170) }) }), key(1, { camera: cam({ yaw: deg(-170) }) })];
    const loop: PathOptions = { easing: 'linear', loop: true };
    expect(stateAt(keys, 0.5, loop, fallback).camera!.yaw).toBeCloseTo(deg(-170), 12);
    expect(angleDiff(stateAt(keys, 0.75, loop, fallback).camera!.yaw, deg(180))).toBeCloseTo(0, 12);
    expect(stateAt(keys, 1, loop, fallback).camera).toEqual(keys[0].camera);
  });
});

describe('stateAt surface channel', () => {
  it('interpolates between the nearest keyframes that carry it and holds outside', () => {
    const keys = [key(0), key(1, { surface: { heightScale: 0.25, shading: 0 } }), key(2), key(3, { surface: { heightScale: 1, shading: 1 } })];
    expect(stateAt(keys, 0, linear, fallback).surface).toEqual({ heightScale: 0.25, shading: 0 });
    const mid = stateAt(keys, 2 / 3, linear, fallback).surface!;
    expect(mid.heightScale).toBeCloseTo(0.5, 12);
    expect(mid.shading).toBeCloseTo(0.5, 12);
    expect(stateAt(keys, 1, linear, fallback).surface).toEqual({ heightScale: 1, shading: 1 });
  });
  it('is independent of the camera channel', () => {
    const keys = [key(0, { camera: cam() }), key(1, { camera: cam({ yaw: 1 }) })];
    expect(stateAt(keys, 0.5, linear, fallback).surface).toBeUndefined();
  });
});

describe('2D animations', () => {
  it('produce no camera and no surface, even with a live camera in the fallback', () => {
    const keys = [key(0), key(1)];
    const live = { ...fallback, camera: cam() };
    for (const t of [0, 0.5, 1]) {
      const s = stateAt(keys, t, linear, live);
      expect(s.camera).toBeUndefined();
      expect(s.surface).toBeUndefined();
    }
    statesFor(keys, 4, linear, live).forEach((s) => expect(s.camera).toBeUndefined());
  });
});

describe('turntable', () => {
  const base = cam({ yaw: 0.3, pitch: 0.6, distance: 2.5, tx: 0.1, tz: -0.2 });
  const fb: PathFallback = { ...fallback, camera: base };

  it('orbits the live camera when no keyframe has one, changing only the yaw', () => {
    const turn: PathOptions = { easing: 'linear', loop: false, turntable: { turns: 1 } };
    const keys = [key(0), key(1)];
    expect(stateAt(keys, 0, turn, fb).camera).toEqual(base);
    expect(stateAt(keys, 0.25, turn, fb).camera).toEqual({ ...base, yaw: base.yaw + Math.PI / 2 });
    expect(stateAt(keys, 1, turn, fb).camera!.yaw).toBeCloseTo(base.yaw + 2 * Math.PI, 12);
  });
  it('loop + whole turns: frame N equals frame 0 (modulo 2π), so the video loops seamlessly', () => {
    for (const turns of [1, 2, -1, 3]) for (const easing of ['linear', 'smooth'] as const) for (const frames of [1, 7, 120]) {
      const opts: PathOptions = { easing, loop: true, turntable: { turns } };
      const keys = [key(0), key(1), key(2)];
      const first = stateAt(keys, frameTime(0, frames, true), opts, fb).camera!;
      const past = stateAt(keys, frameTime(frames, frames, true), opts, fb).camera!;
      expect(Math.abs(angleDiff(past.yaw, first.yaw))).toBeLessThan(1e-12);
      expect(past.pitch).toBe(first.pitch);
      expect(past.distance).toBe(first.distance);
      expect(past.tx).toBe(first.tx);
    }
  });
  it('the sign of turns is the direction', () => {
    const keys = [key(0), key(1)];
    const yawAt = (turns: number, t: number) => stateAt(keys, t, { ...linear, turntable: { turns } }, fb).camera!.yaw - base.yaw;
    expect(yawAt(1, 0.1)).toBeGreaterThan(0);
    expect(yawAt(-1, 0.1)).toBeCloseTo(-yawAt(1, 0.1), 12);
    expect(yawAt(0.5, 1)).toBeCloseTo(Math.PI, 12);
    expect(yawAt(0, 0.7)).toBe(0);
  });
  it('is added on top of the keyframed camera', () => {
    const keys = [key(0, { camera: cam({ yaw: 0, distance: 1 }) }), key(1, { camera: cam({ yaw: 1, distance: 4 }) })];
    const s = stateAt(keys, 0.5, { ...linear, turntable: { turns: 1 } }, fb).camera!;
    expect(s.yaw).toBeCloseTo(0.5 + Math.PI, 12);
    expect(s.distance).toBeCloseTo(2, 12);
  });
  it('follows the easing', () => {
    const t = 0.2;
    const eased = t * t * (3 - 2 * t);
    const s = stateAt([key(0), key(1)], t, { easing: 'smooth', loop: false, turntable: { turns: 2 } }, fb).camera!;
    expect(s.yaw - base.yaw).toBeCloseTo(4 * Math.PI * eased, 12);
  });
  it('needs a base camera', () => {
    expect(() => stateAt([key(0), key(1)], 0.5, { ...linear, turntable: { turns: 1 } }, fallback)).toThrow(RangeError);
  });
  it('does not touch the 2D channels', () => {
    const keys = [key(0), key(1)];
    const plain = stateAt(keys, 0.4, linear, fb);
    const turn = stateAt(keys, 0.4, { ...linear, turntable: { turns: 1 } }, fb);
    expect({ ...turn, camera: undefined }).toEqual({ ...plain, camera: undefined });
  });

  describe('turntableKeys (no keyframes needed)', () => {
    const live = key(5);
    it('keeps two or more keyframes as they are', () => {
      const keys = [key(0), key(1)];
      expect(turntableKeys(keys, live)).toBe(keys);
    });
    it('0 keyframes: the live one twice, as copies; frame 0 is the live camera, t = 1 a whole turn on, coefficients constant', () => {
      const ks = turntableKeys([], live);
      expect(ks).toHaveLength(2);
      expect(ks[0]).toEqual(live);
      expect(ks[0]).not.toBe(live);
      expect(ks[0].coeffs).not.toBe(live.coeffs);
      expect(ks[1]).not.toBe(ks[0]);
      for (const loop of [false, true]) for (const easing of ['linear', 'smooth'] as const) {
        const opts: PathOptions = { easing, loop, turntable: { turns: 2 } };
        expect(stateAt(ks, 0, opts, fb).camera).toEqual(base);
        expect(stateAt(ks, 1, opts, fb).camera!.yaw).toBeCloseTo(base.yaw + 4 * Math.PI, 12);
        for (const t of [0, 0.3, 1]) expect(stateAt(ks, t, opts, fb).coeffs).toEqual(live.coeffs);
      }
    });
    it('1 keyframe: that keyframe\'s coefficients and camera, not the live ones', () => {
      const one = key(2, { camera: cam({ yaw: 1, distance: 3 }) });
      const ks = turntableKeys([one], live);
      const opts: PathOptions = { ...linear, turntable: { turns: 1 } };
      expect(stateAt(ks, 0.5, opts, fb).coeffs).toEqual([c(2)]);
      expect(stateAt(ks, 0, opts, fb).camera).toEqual(one.camera);
      expect(stateAt(ks, 1, opts, fb).camera!.yaw).toBeCloseTo(1 + 2 * Math.PI, 12);
    });
  });
});

describe('surfaceFramesFor', () => {
  it('takes keyframed camera/surface per frame and falls back to base; cellPx always from base', async () => {
    const { surfaceFramesFor } = await import('../src/core/animation');
    const base = { heightScale: 0.5, cellPx: 2, shading: 0.7, camera: { yaw: 0, pitch: 0.8, distance: 3, tx: 0, tz: 0 } };
    const cam = { yaw: 1, pitch: 0.4, distance: 2, tx: 0.1, tz: -0.1 };
    const out = surfaceFramesFor(
      [
        { coeffs: [], view: { cx: 0, cy: 0, halfW: 1, halfH: 1 }, exposure: 1, gamma: 1 } as never,
        { coeffs: [], view: { cx: 0, cy: 0, halfW: 1, halfH: 1 }, exposure: 1, gamma: 1, camera: cam, surface: { heightScale: 2, shading: 0.1 } } as never,
      ],
      base,
    );
    expect(out[0]).toEqual(base);
    expect(out[0].camera).not.toBe(base.camera);
    expect(out[1]).toEqual({ heightScale: 2, shading: 0.1, cellPx: 2, camera: cam });
  });
});
