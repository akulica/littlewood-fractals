import { afterAll, describe, expect, it } from 'vitest';
import type { Complex } from '../../src/core/complex';
import { FOV_Y, MAX_PITCH, defaultSurface, surfaceGrid, type SurfaceParams } from '../../src/core/surface';
import { fitView } from '../../src/core/view';
import { Engine, RgbaReadback, renderImage, type DisplayParams } from '../../src/gpu/engine';
import { Surface } from '../../src/gpu/surface';
import { nodeDevice, runToEnd } from './gpuHelpers';

const { device, errors } = await nodeDevice();
afterAll(() => device.destroy());

const LW: Complex[] = [{ re: 1, im: 0 }, { re: -1, im: 0 }];
const W = 320;
const H = 200;
const DISPLAY: DisplayParams = { colorMode: 0, exposure: 1, gamma: 0.6 };

async function accumulated(degree = 12): Promise<Engine> {
  const engine = new Engine(device, 'rgba8unorm');
  engine.resize(W, H);
  engine.setParams({ coeffs: LW, degree, view: fitView(W, H, 2.2), maxIter: 32 });
  await runToEnd(device, engine, 1 << 16);
  return engine;
}

async function draw(engine: Engine, surface: SurfaceParams, display = DISPLAY): Promise<{ rgba: Uint8ClampedArray; max: number }> {
  const s = new Surface(device, 'rgba8unorm');
  const out = new RgbaReadback(device, W, H);
  const enc = device.createCommandEncoder();
  s.encode(enc, { hist: engine.histogram!, histW: W, histH: H, target: out.view, targetW: W, targetH: H, display, surface });
  const rgba = await out.read(enc);
  const max = await s.readMax();
  out.destroy();
  s.destroy();
  return { rgba, max };
}

/** Camera straight down from the height at which the plane exactly fills the view: the 2D framing. */
const topDown = (p: Partial<SurfaceParams> = {}): SurfaceParams => ({
  ...defaultSurface(),
  cellPx: 1,
  shading: 0,
  heightScale: 0,
  camera: { yaw: 0, pitch: MAX_PITCH, distance: 1 / Math.tan(FOV_Y / 2), tx: 0, tz: 0 },
  ...p,
});

describe('Surface (3D mode)', () => {
  it('cell means: 1 px cells give the densest pixel count, coarser cells the densest block mean', async () => {
    const engine = await accumulated();
    const hist = await engine.readHistogram();
    let maxPx = 0;
    for (let i = 0; i < hist.length; i += 4) maxPx = Math.max(maxPx, hist[i]);
    expect((await draw(engine, topDown())).max).toBe(maxPx);

    const cell = 4;
    const { gw, gh } = surfaceGrid(W, H, cell);
    let maxMean = 0;
    for (let j = 0; j < gh; j++) {
      for (let i = 0; i < gw; i++) {
        const x0 = Math.floor((i * W) / gw), x1 = Math.floor(((i + 1) * W) / gw);
        const y0 = Math.floor((j * H) / gh), y1 = Math.floor(((j + 1) * H) / gh);
        let s = 0;
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) s += hist[(y * W + x) * 4];
        maxMean = Math.max(maxMean, s / ((x1 - x0) * (y1 - y0)));
      }
    }
    expect((await draw(engine, topDown({ cellPx: cell }))).max).toBeCloseTo(maxMean, 3);
    engine.destroy();
    expect(errors).toEqual([]);
  });

  it.each([0, 1] as const)('flat, unlit and seen from straight above it is the 2D picture (colour mode %i)', async (colorMode) => {
    const display = { ...DISPLAY, colorMode };
    const engine = await accumulated();
    const flat = (await draw(engine, topDown(), display)).rgba;
    const out = new RgbaReadback(device, W, H);
    const enc = device.createCommandEncoder();
    engine.encodeDisplay(enc, out.view, display);
    const ref = await out.read(enc);
    out.destroy();
    // Vertices sit on pixel centres, so each pixel shows its own vertex's colour; the 0.001 rad left of pitch
    // (lookAt needs it) and the border half-pixel shift a few pixels.
    let close = 0;
    let lit = 0;
    for (let i = 0; i < ref.length; i += 4) {
      if (ref[i] + ref[i + 1] + ref[i + 2] === 0) continue;
      lit++;
      const d = Math.max(Math.abs(ref[i] - flat[i]), Math.abs(ref[i + 1] - flat[i + 1]), Math.abs(ref[i + 2] - flat[i + 2]));
      if (d <= 6) close++;
    }
    expect(lit).toBeGreaterThan(1000);
    expect(close / lit).toBeGreaterThan(0.97);
    engine.destroy();
    expect(errors).toEqual([]);
  });

  it('height follows the tone-mapped density: raising it covers more of a side view, and stays mirror-symmetric', async () => {
    const engine = await accumulated();
    // Seen from +x (yaw = PI/2): conjugate roots (z <-> -z on the plane) become left-right mirror images.
    const side = (heightScale: number) => ({ ...defaultSurface(), cellPx: 2, shading: 0, heightScale, camera: { yaw: Math.PI / 2, pitch: 0.35, distance: 3.4, tx: 0, tz: 0 } });
    const litCount = (rgba: Uint8ClampedArray) => {
      let n = 0;
      for (let i = 0; i < rgba.length; i += 4) if (rgba[i] + rgba[i + 1] + rgba[i + 2] > 0) n++;
      return n;
    };
    const low = (await draw(engine, side(0.05))).rgba;
    const high = (await draw(engine, side(0.8))).rgba;
    expect(litCount(high)).toBeGreaterThan(litCount(low) * 1.3);
    let asym = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const a = high[(y * W + x) * 4] > 0;
        const b = high[(y * W + (W - 1 - x)) * 4] > 0;
        if (a !== b) asym++;
      }
    }
    expect(asym / litCount(high)).toBeLessThan(0.03);
    engine.destroy();
    expect(errors).toEqual([]);
  });

  it('renderImage draws the surface when asked (export path), opaque and lit', async () => {
    const rgba = await renderImage(device, {
      kernel: 'perPoly',
      params: { coeffs: LW, degree: 12, view: fitView(W, H, 2.2), maxIter: 32 },
      display: DISPLAY,
      width: W,
      height: H,
      surface: { params: defaultSurface(), cellPx: 2 },
    });
    let lit = 0;
    let opaque = true;
    for (let i = 0; i < rgba.length; i += 4) {
      if (rgba[i] + rgba[i + 1] + rgba[i + 2] > 0) lit++;
      if (rgba[i + 3] !== 255) opaque = false;
    }
    expect(opaque).toBe(true);
    expect(lit).toBeGreaterThan(1000);
    expect(errors).toEqual([]);
  });

  it('compiles its pipelines once per device and format', () => {
    let compiled = 0;
    const counting = new Proxy(device, {
      get(target, prop) {
        if (prop === 'createShaderModule' || prop === 'createComputePipeline' || prop === 'createRenderPipeline') compiled++;
        const v = Reflect.get(target, prop, target);
        return typeof v === 'function' ? v.bind(target) : v;
      },
    });
    new Surface(counting, 'rgba8unorm').destroy();
    expect(compiled).toBe(3); // module, bin, draw
    new Surface(counting, 'rgba8unorm').destroy();
    expect(compiled).toBe(3);
    new Surface(counting, 'bgra8unorm').destroy(); // another target format needs its own render pipeline only
    expect(compiled).toBe(4);
    expect(errors).toEqual([]);
  });
});
