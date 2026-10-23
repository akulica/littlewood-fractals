import { describe, expect, it } from 'vitest';
import { buildKeyframe, keyMarks, keyParts, type Attach, type KeySource } from '../src/ui/keyframes';

const src = (): KeySource => ({
  coeffs: [{ re: 1, im: 0 }, { re: -1, im: 0.5 }],
  view: { cx: 0.1, cy: -0.2, halfW: 3, halfH: 2 },
  exposure: 1.4,
  gamma: 0.8,
  camera: { yaw: 0.3, pitch: 0.7, distance: 2.5, tx: 0.1, tz: -0.2 },
  heightScale: 0.9,
  shading: 0.4,
});
const none: Attach = { view: false, display: false, camera: false, surface: false };
const all: Attach = { view: true, display: true, camera: true, surface: true };

describe('buildKeyframe', () => {
  it('stores only the coefficients when nothing is attached', () => {
    expect(buildKeyframe(src(), none)).toEqual({ coeffs: src().coeffs });
  });
  it('attaches each channel on its own', () => {
    expect(buildKeyframe(src(), { ...none, camera: true })).toEqual({ coeffs: src().coeffs, camera: src().camera });
    expect(buildKeyframe(src(), { ...none, surface: true })).toEqual({ coeffs: src().coeffs, surface: { heightScale: 0.9, shading: 0.4 } });
    expect(buildKeyframe(src(), { ...none, display: true })).toEqual({ coeffs: src().coeffs, exposure: 1.4, gamma: 0.8 });
    expect(buildKeyframe(src(), { ...none, view: true })).toEqual({ coeffs: src().coeffs, view: src().view });
  });
  it('has no key for an unattached channel (not undefined: JSON and interpolation test with !== undefined)', () => {
    expect(Object.keys(buildKeyframe(src(), { ...none, camera: true })).sort()).toEqual(['camera', 'coeffs']);
  });
  it('copies the live camera and view: later orbiting does not move a stored keyframe', () => {
    const s = src();
    const k = buildKeyframe(s, all);
    s.camera.yaw = 99;
    s.view.cx = 99;
    s.coeffs.push({ re: 0, im: 0 });
    expect(k.camera!.yaw).toBe(0.3);
    expect(k.view!.cx).toBe(0.1);
    expect(k.coeffs).toHaveLength(2);
  });
});

describe('keyMarks / keyParts', () => {
  it('marks exactly the carried channels, in a fixed order', () => {
    expect(keyMarks(buildKeyframe(src(), none))).toBe('');
    expect(keyMarks(buildKeyframe(src(), { ...none, camera: true }))).toBe('🎥');
    expect(keyMarks(buildKeyframe(src(), all))).toBe('📷◐🎥⛰');
  });
  it('lists the channels a click shows', () => {
    expect(keyParts(buildKeyframe(src(), none))).toEqual(['coefficients']);
    expect(keyParts(buildKeyframe(src(), { ...none, camera: true, surface: true }))).toEqual(['coefficients', 'camera', 'height/shading']);
  });
});
