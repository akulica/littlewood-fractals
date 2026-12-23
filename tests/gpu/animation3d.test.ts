import { afterAll, describe, expect, it } from 'vitest';
import type { Complex } from '../../src/core/complex';
import { defaultSurface, type Camera, type SurfaceParams } from '../../src/core/surface';
import { fitView } from '../../src/core/view';
import { renderAnimation, type AnimationRequest, type FrameInfo } from '../../src/gpu/animation';
import { renderImage, type DisplayParams } from '../../src/gpu/engine';
import { firstDifference, nodeDevice } from './gpuHelpers';

const { device, errors } = await nodeDevice();
afterAll(() => device.destroy());

const W = 256;
const H = 192;
const DEGREE = 9;
const CELL_PX = 2;
const VIEW = fitView(W, H, 2.6);
const DISPLAY: DisplayParams = { colorMode: 0, exposure: 1, gamma: 0.6 };
const lerp = (a: Complex, b: Complex, t: number): Complex => ({ re: a.re + (b.re - a.re) * t, im: a.im + (b.im - a.im) * t });
/** {1, c}, c moving -0.9+0.15i -> -0.3+0.8i: never pinned, a different picture in every frame. */
const MOVING: Complex[][] = Array.from({ length: 6 }, (_, f) => [{ re: 1, im: 0 }, lerp({ re: -0.9, im: 0.15 }, { re: -0.3, im: 0.8 }, f / 5)]);

const camera = (yaw: number): Camera => ({ yaw, pitch: 0.6, distance: 3, tx: 0, tz: 0 });
const surfaceAt = (yaw: number): SurfaceParams => ({ ...defaultSurface(), cellPx: CELL_PX, camera: camera(yaw) });

const req = (o: Partial<AnimationRequest>): AnimationRequest => ({
  coeffFrames: MOVING,
  degree: DEGREE,
  view: VIEW,
  width: W,
  height: H,
  display: DISPLAY,
  brightness: 'perFrame',
  quality: 1,
  maxIter: 32,
  surfaceCellPx: CELL_PX,
  ...o,
});

async function collect(r: AnimationRequest) {
  const frames: Uint8ClampedArray[] = [];
  const infos: FrameInfo[] = [];
  const result = await renderAnimation(device, r, (rgba, i, info) => {
    expect(i).toBe(frames.length);
    frames.push(rgba);
    infos.push(info);
  });
  return { frames, infos, result };
}

/** The 3D still a frame is meant to equal: its own coefficients, view, surface and display, solved cold. */
const still = (coeffs: Complex[], surface: SurfaceParams, display: DisplayParams = DISPLAY) =>
  renderImage(device, { kernel: 'perPoly', params: { coeffs, degree: DEGREE, view: VIEW, maxIter: 32 }, display, width: W, height: H, surface: { params: surface, cellPx: CELL_PX } });

const same = (a: Uint8ClampedArray, b: Uint8ClampedArray) => firstDifference(new Uint32Array(a.buffer), new Uint32Array(b.buffer)) === -1;

/** Share of pixels whose RGB differs, and PSNR over RGB (dB; Infinity when equal). */
function compare(a: Uint8ClampedArray, b: Uint8ClampedArray): { differing: number; psnr: number } {
  let differing = 0;
  let se = 0;
  for (let i = 0; i < a.length; i += 4) {
    let px = false;
    for (let c = 0; c < 3; c++) {
      const d = a[i + c] - b[i + c];
      se += d * d;
      if (d !== 0) px = true;
    }
    if (px) differing++;
  }
  return { differing: differing / (a.length / 4), psnr: se === 0 ? Infinity : 10 * Math.log10((255 * 255 * (a.length / 4) * 3) / se) };
}

describe('renderAnimation in 3D (surfaceFrames)', () => {
  const SURFACES = MOVING.map((_, f) => surfaceAt(0.3 + 0.2 * f));

  it('a frame solved cold equals the renderImage 3D still pixel for pixel; warm-started frames differ by f32 edge noise only', async () => {
    const { frames, infos } = await collect(req({ surfaceFrames: SURFACES }));
    expect(frames).toHaveLength(6);
    expect(infos.map((i) => i.surface)).toEqual(SURFACES);
    let lit = 0;
    for (let i = 0; i < frames[0].length; i += 4) {
      expect(frames[0][i + 3]).toBe(255);
      if (frames[0][i] + frames[0][i + 1] + frames[0][i + 2] > 0) lit++;
    }
    expect(lit).toBeGreaterThan(5000);
    // Frame 0 starts the warm-start chain cold, as the ordinary solve does.
    expect(same(frames[0], await still(MOVING[0], SURFACES[0]))).toBe(true);
    // A batch of one frame has nothing to warm-start from: every frame is a cold solve.
    const cold = await collect(req({ surfaceFrames: SURFACES, batchFrames: 1 }));
    for (let f = 0; f < 6; f++) expect(same(cold.frames[f], await still(MOVING[f], SURFACES[f]))).toBe(true);
    // Warm-started frames (the same 3D draw, roots from the previous frame): up to a root landing one pixel over.
    for (let f = 1; f < 6; f++) {
      const { differing, psnr } = compare(frames[f], cold.frames[f]);
      console.log(`3D frame ${f} warm vs cold: ${(differing * 100).toFixed(2)} % of pixels differ, PSNR ${psnr.toFixed(1)} dB`);
      expect(differing).toBeLessThan(0.12);
      expect(psnr).toBeGreaterThan(32);
    }
    expect(errors).toEqual([]);
  });

  it('turntable seam: cameras yaw and yaw + 2 pi render the same picture; another yaw does not', async () => {
    const coeffs = [MOVING[2], MOVING[2], MOVING[2]];
    const yaw = 0.7;
    const { frames } = await collect(req({ coeffFrames: coeffs, surfaceFrames: [surfaceAt(yaw), surfaceAt(yaw + 2 * Math.PI), surfaceAt(yaw + 1)] }));
    const seam = compare(frames[0], frames[1]);
    console.log(`yaw vs yaw + 2 pi: ${(seam.differing * 100).toFixed(3)} % of pixels differ, PSNR ${seam.psnr.toFixed(1)} dB`);
    expect(seam.differing).toBeLessThan(0.002);
    expect(compare(frames[0], frames[2]).differing).toBeGreaterThan(0.1);
    // One camera per frame: with batchFrames 1 every frame is solved cold, so identical cameras give identical images
    const cold = await collect(req({ coeffFrames: coeffs, surfaceFrames: [surfaceAt(yaw), surfaceAt(yaw), surfaceAt(yaw)], batchFrames: 1 }));
    expect(same(cold.frames[0], cold.frames[1]) && same(cold.frames[1], cold.frames[2])).toBe(true);
    expect(errors).toEqual([]);
  });

  it.each(['locked', 'frame0'] as const)('%s brightness: frame 0 sets the scale; identical frames at zoom ratio 1 stay identical', async (brightness) => {
    const sameFrames = [MOVING[1], MOVING[1], MOVING[1]];
    const surfaces = [surfaceAt(0.4), surfaceAt(0.4), surfaceAt(0.4)];
    const base = req({ coeffFrames: sameFrames, surfaceFrames: surfaces, brightness, batchFrames: 1 });
    const { frames, result } = await collect(base);
    expect(result.fixedMax).toBeGreaterThan(0);
    expect(same(frames[0], frames[1]) && same(frames[1], frames[2])).toBe(true);
    // frame 0 is its own reference, so it is the perFrame picture
    const perFrame = await collect({ ...base, brightness: 'perFrame' });
    expect(perFrame.result.fixedMax).toBe(0);
    expect(same(frames[0], perFrame.frames[0])).toBe(true);
    expect(errors).toEqual([]);
  });

  it('locked / frame0: fixedMax is frame 0\'s densest mesh cell (mean roots per pixel); later frames equal a still tone-mapped against it', async () => {
    const surfaces = MOVING.slice(0, 4).map((_, f) => surfaceAt(0.5 + 0.1 * f));
    const coeffFrames = MOVING.slice(0, 4);
    const frame0 = await collect(req({ coeffFrames, surfaceFrames: surfaces, brightness: 'frame0', batchFrames: 1 }));
    const locked = await collect(req({ coeffFrames, surfaceFrames: surfaces, brightness: 'locked', batchFrames: 1 }));
    const perFrame = await collect(req({ coeffFrames, surfaceFrames: surfaces, batchFrames: 1 }));
    const max0 = frame0.result.fixedMax;
    expect(max0).toBeGreaterThan(0);
    expect(max0).toBeLessThan(2 ** DEGREE * 4); // a mean count per pixel, not a total
    expect(locked.result.fixedMax).toBe(max0); // same view in every frame: zoom ratio 1
    for (let f = 0; f < 4; f++) {
      // the 3D still of that frame, tone-mapped against frame 0's densest cell
      expect(same(frame0.frames[f], await still(MOVING[f], surfaces[f], { ...DISPLAY, fixedMax: max0 }))).toBe(true);
      expect(same(locked.frames[f], frame0.frames[f])).toBe(true);
      expect(frame0.infos[f].display.fixedMax).toBe(max0);
    }
    expect(same(frame0.frames[0], perFrame.frames[0])).toBe(true);
    expect(frame0.frames.slice(1).filter((fr, i) => !same(fr, perFrame.frames[i + 1])).length).toBeGreaterThanOrEqual(2);
    expect(errors).toEqual([]);
  });

  it('locked brightness corrects for zoom like 2D: a zoomed frame is tone-mapped with countScale z^2 and fixedMax / z^2', async () => {
    const zoomed = { ...VIEW, pxPerUnit: VIEW.pxPerUnit * 2 };
    const { infos, result } = await collect(req({ coeffFrames: [MOVING[1], MOVING[1]], viewFrames: [VIEW, zoomed], surfaceFrames: [surfaceAt(0.4), surfaceAt(0.4)], brightness: 'locked', batchFrames: 1 }));
    expect(infos[0].display.fixedMax).toBe(result.fixedMax);
    expect(infos[1].display.countScale).toBe(4);
    expect(infos[1].display.fixedMax).toBe(result.fixedMax / 4);
    expect(errors).toEqual([]);
  });

  it('a turntable is solved once: every frame equals the 3D still with its camera, pixel for pixel', async () => {
    const coeffFrames = Array.from({ length: 12 }, () => MOVING[2]);
    const surfaces = coeffFrames.map((_, f) => surfaceAt(0.5 * f));
    const { frames, infos, result } = await collect(req({ coeffFrames, surfaceFrames: surfaces }));
    expect(frames).toHaveLength(12);
    for (let f = 0; f < 12; f++) expect(same(frames[f], await still(MOVING[2], surfaces[f]))).toBe(true);
    expect(infos.every((i) => i.batch.first === 0 && i.batch.frames === 1)).toBe(true);
    expect(result.unconverged).toBe(0);
    expect(errors).toEqual([]);
  });

  it('a hold in the middle is solved once and leaves the moving frames unchanged; progress ends at the total', async () => {
    const coeffFrames = [MOVING[0], MOVING[1], MOVING[1], MOVING[1], MOVING[2], MOVING[3]];
    const moving = await collect(req({ coeffFrames: MOVING.slice(0, 4) })); // the same path without the hold
    const progress: { frame: number; polysDone: number; polysTotal: number }[] = [];
    const held: Uint8ClampedArray[] = [];
    const batches: FrameInfo['batch'][] = [];
    await renderAnimation(device, req({ coeffFrames }), (rgba, _i, info) => void (held.push(rgba), batches.push(info.batch)), (p) => progress.push(p));
    [0, 1, 1, 1, 2, 3].forEach((m, f) => expect(same(held[f], moving.frames[m])).toBe(true));
    expect(batches).toEqual(coeffFrames.map(() => ({ first: 0, frames: 4 })));
    const last = progress.at(-1)!;
    expect([last.frame, last.polysDone]).toEqual([6, last.polysTotal]);
    // Batches smaller than the path: `first` is a frame number, not a count of solves.
    const small = await collect(req({ coeffFrames, batchFrames: 2 }));
    expect(small.infos.map((i) => i.batch.first)).toEqual([0, 0, 0, 0, 4, 4]);
    expect(errors).toEqual([]);
  });

  it('needs one surface per frame; 2D requests report no surface', async () => {
    await expect(renderAnimation(device, req({ surfaceFrames: [surfaceAt(0)] }), () => undefined)).rejects.toThrow(RangeError);
    const flat = await collect(req({ coeffFrames: MOVING.slice(0, 2) }));
    expect(flat.infos.every((i) => i.surface === undefined)).toBe(true);
    expect(errors).toEqual([]);
  });
});
