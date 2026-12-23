import { BatchPlanner, batchFrames, frameBrightness, pinnable, solveRuns, type Brightness } from '../core/animation';
import type { Complex } from '../core/complex';
import { totalPolys } from '../core/enumeration';
import { nextBudget, type Kernel } from '../core/schedule';
import type { SurfaceParams } from '../core/surface';
import { worldToPixel, type View } from '../core/view';
import { Engine, RgbaReadback, framesKernel, type DisplayParams, type Enumeration, type FramesKernel } from './engine';
import { Surface } from './surface';

/** Fraction of each frame's polynomials to render (a golden-order prefix: unbiased, just noisier). */
export type DraftQuality = 1 | 0.5 | 0.25 | 0.1;

export interface AnimationRequest {
  /** One coefficient set per frame (core/animation framesFor), all of the same size. */
  coeffFrames: Complex[][];
  degree: number;
  /** Output view of every frame unless viewFrames is given. */
  view: View;
  /** One output view per frame (view keyframes: zoom and pan), same length as coeffFrames. */
  viewFrames?: View[];
  width: number;
  height: number;
  /** countScale = (export px per screen px)^2, as for Save PNG, so frames are as bright as the screen. */
  display: DisplayParams;
  /** Per-frame exposure and gamma (exposure/gamma keyframes); default display's. */
  displayFrames?: { exposure: number; gamma: number }[];
  /** 3D mode: one resolved surface (camera, heightScale, shading, cellPx) per frame, same length as coeffFrames. Every
   * frame is then drawn as a height field (gpu/surface) instead of the flat picture; rings are not drawn. Brightness
   * works as in 2D but in the surface's units: the reference is frame 0's densest mesh cell (mean root count per
   * pixel, Surface.readMax) and the result's fixedMax is in that unit. */
  surfaceFrames?: SurfaceParams[];
  /** 3D: histogram pixels per mesh cell at this output size (renderImage's surface.cellPx); default each frame's cellPx. */
  surfaceCellPx?: number;
  /** Coefficient rings in every frame, at that frame's coefficients; scale = output px per CSS px. */
  rings?: { scale: number };
  /** locked / frame0 tone-map against frame 0's densest pixel: it jumps 1.3-1.5x between adjacent frames (plan §1.3),
   * so per-frame normalisation makes the video pulse. locked also corrects for the zoom (core/animation frameBrightness). */
  brightness: Brightness;
  quality: DraftQuality;
  maxIter: number;
  /** Default reciprocal (Engine.enumeration). */
  enumeration?: Enumeration;
  /** Engine.skipOverflowGuard (unverified option); default false. */
  skipOverflowGuard?: boolean;
  /** Splat kernel the GPU runs faster (Engine.kernel after calibrate(), or the user's choice); default perPoly. Its
   * warm-starting batch variant renders the frames: perPoly -> splatFrames, coop -> splatFramesCoop. */
  kernel?: Kernel;
  /** Frames per warm-start batch. 'auto' (default): the first batches are rendered at different sizes and timed, the
   * fastest renders the rest (core/animation BatchPlanner). A number forces that size. Both are capped by the memory
   * rule batchFrames(). Only the frames where the warm-start chain restarts cold depend on it. */
  batchFrames?: number | 'auto';
}

export interface AnimationProgress {
  /** Frames handed to the sink so far. */
  frame: number;
  frames: number;
  /** Polynomial-frames covered so far, of polysTotal (in proportion to the solves done). */
  polysDone: number;
  polysTotal: number;
}

/** What frame i was rendered with (PNG frame metadata). */
export interface FrameInfo {
  coeffs: Complex[];
  view: View;
  display: DisplayParams;
  /** 3D: the camera and surface parameters this frame was drawn with. */
  surface?: SurfaceParams;
  /** The batch this frame was solved in: its first frame (where the warm-start chain restarted cold) and how many
   * different frames it solved (repeated frames count once). */
  batch: { first: number; frames: number };
}

/** Receives each frame's tightly packed RGBA, in order; rendering waits for it (backpressure from the encoder). */
export type FrameSink = (rgba: Uint8ClampedArray<ArrayBuffer>, frame: number, info: FrameInfo) => Promise<void> | void;

/** The batch sizes of a render: `frames` is the size that rendered the bulk (the forced size, or what auto chose),
 * `auto` that it was chosen by timing, `timings` the best solve ms per frame of each size tried (auto only). */
export interface BatchResult {
  frames: number;
  auto: boolean;
  timings: { frames: number; msPerFrame: number }[];
}

const TARGET_MS = 100; // per chunk, as in exports: big chunks, far below the ~2 s Windows TDR

/**
 * Renders every frame at full size off-screen. Frames go to the GPU in batches of up to 8 (core/animation
 * batchFrames; req.batchFrames picks the size, 'auto' by timing the first batches): the splatFrames / splatFramesCoop kernel solves each polynomial for all frames of a batch in turn,
 * warm-starting from the previous frame's roots (2.2-2.6x faster than cold frames at 1080p). Consecutive frames with
 * the same coefficients and view (a turntable, a hold) are solved once and drawn from one histogram. Then each frame's
 * histogram slice is tone-mapped, read back and passed to `sink`. Throws signal.reason when aborted (checked between
 * chunks and frames). Returns the kernel that ran (metadata) and fixedMax: the locked reference (0 for perFrame), in 2D the
 * densest pixel's root count, in 3D (req.surfaceFrames) the densest mesh cell's mean root count per pixel.
 */
export async function renderAnimation(
  device: GPUDevice,
  req: AnimationRequest,
  sink: FrameSink,
  onProgress?: (p: AnimationProgress) => void,
  signal?: AbortSignal,
): Promise<{ fixedMax: number; unconverged: number; kernel: FramesKernel; batch: BatchResult }> {
  const { width, height, coeffFrames: frames } = req;
  if (frames.length === 0) throw new RangeError('no frames to render');
  const views = req.viewFrames ?? frames.map(() => req.view);
  if (views.length !== frames.length || (req.displayFrames && req.displayFrames.length !== frames.length)) {
    throw new RangeError('need one view and one exposure/gamma per frame');
  }
  const surfaces = req.surfaceFrames;
  if (surfaces && surfaces.length !== frames.length) throw new RangeError('need one surface per frame');
  const baseScale = req.display.countScale ?? 1;
  // Display of frame f once frame 0's densest pixel (max0) is known.
  const displayOf = (f: number, max0: number): DisplayParams => ({
    ...req.display,
    ...req.displayFrames?.[f],
    ...frameBrightness(req.brightness, baseScale, views[f].pxPerUnit / views[0].pxPerUnit, max0),
    rings: req.rings && { scale: req.rings.scale, centres: frames[f].map((c) => worldToPixel(views[f], width, height, c.re, c.im)) },
  });
  const frameBytes = width * height * 16;
  const runs = solveRuns(frames, req.viewFrames); // batches are made of runs: one solve and one slice for all frames of a run
  const perBatch = Math.min(runs.length, batchFrames(frameBytes, device.limits)); // memory cap: the slices buffer holds this many
  const planner = new BatchPlanner(perBatch, runs.length, req.batchFrames ?? 'auto');
  const pinned = pinnable(frames);
  // Golden order makes every prefix an even sample of the whole set, so a draft is simply a shorter prefix.
  const share = (total: bigint) => (req.quality >= 1 ? total : (total * BigInt(Math.round(req.quality * 1000)) + 999n) / 1000n);
  const perFrame = share(totalPolys(frames[0].length, req.degree, pinned)); // polynomials (progress)
  const progress: AnimationProgress = { frame: 0, frames: frames.length, polysDone: 0, polysTotal: Number(perFrame) * frames.length };
  const engine = new Engine(device, 'rgba8unorm');
  engine.enumeration = req.enumeration ?? 'reciprocal';
  engine.skipOverflowGuard = req.skipOverflowGuard ?? false;
  engine.kernel = req.kernel ?? 'perPoly';
  const out = new RgbaReadback(device, width, height);
  let surface: Surface | null = null; // 3D: one for all frames (cell buffer, depth texture, pipelines)
  let slices: GPUBuffer | null = null;
  let fixedMax = 0;
  let unconverged = 0;
  try {
    engine.resize(width, height);
    if (surfaces) surface = new Surface(device, 'rgba8unorm');
    // Draws frame f into `out` from the histogram just loaded into the engine (3D), or tone-maps it (2D).
    const encodeFrame = (enc: GPUCommandEncoder, f: number, display: DisplayParams) => {
      if (!surface || !surfaces) return engine.encodeDisplay(enc, out.view, display);
      surface.encode(enc, { hist: engine.histogram!, histW: width, histH: height, target: out.view, targetW: width, targetH: height, display, surface: surfaces[f], cellPx: req.surfaceCellPx });
    };
    let haveRef = false;
    slices = device.createBuffer({ size: perBatch * frameBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    let budget = 1 << 12; // polynomials per chunk, each solved for a whole batch of frames; adapts to TARGET_MS
    for (let r = 0; r < runs.length; ) {
      const batch = runs.slice(r, r + planner.next(runs.length - r));
      const first = batch[0].first;
      const covered = batch.reduce((n, run) => n + run.count, 0); // frames drawn from this batch
      let solveMs = 0; // compute chunks only: no readback or sink
      engine.setFrames({ frames: batch.map((run) => frames[run.first]), views: batch.map((run) => views[run.first]), degree: req.degree, view: req.view, maxIter: req.maxIter, pinned }, slices);
      const work = share(engine.work.total); // solves (with reciprocal partners about half the polynomials)
      while (engine.work.done < work) {
        signal?.throwIfAborted();
        const left = work - engine.work.done;
        const enc = device.createCommandEncoder();
        engine.encodeCompute(enc, left < BigInt(budget) ? Number(left) : budget);
        const t0 = performance.now();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        const dt = performance.now() - t0;
        solveMs += dt;
        budget = nextBudget(budget, dt, TARGET_MS);
        const done = engine.work.done === work ? perFrame : (perFrame * engine.work.done) / work;
        progress.polysDone = first * Number(perFrame) + Number(done) * covered;
        onProgress?.({ ...progress });
      }
      planner.record(batch.length, solveMs / batch.length);
      unconverged += (await engine.readStats()).unconverged;
      for (let i = 0; i < batch.length; i++) {
        const run = batch[i];
        signal?.throwIfAborted();
        if (req.brightness !== 'perFrame' && !haveRef) {
          // Frame 0 sets the scale: one extra tone-map pass just to find its densest pixel (3D: densest mesh cell).
          const enc = device.createCommandEncoder();
          engine.loadHistogram(enc, slices, i * frameBytes);
          encodeFrame(enc, 0, { ...displayOf(0, 0), fixedMax: 0, countScale: baseScale });
          device.queue.submit([enc.finish()]);
          // Counts are integers, so >= 1 for a lit 2D frame; cell means can be fractions (floor: an empty frame 0).
          fixedMax = surface ? Math.max(1e-6, await surface.readMax()) : Math.max(1, await engine.readMaxCount());
          haveRef = true;
        }
        for (let f = run.first; f < run.first + run.count; f++) {
          signal?.throwIfAborted();
          const display = displayOf(f, fixedMax);
          const enc = device.createCommandEncoder();
          if (f === run.first) engine.loadHistogram(enc, slices, i * frameBytes); // stays loaded for the rest of the run
          encodeFrame(enc, f, display);
          await sink(await out.read(enc), f, { coeffs: frames[f], view: views[f], display, surface: surfaces?.[f], batch: { first, frames: batch.length } });
          progress.frame = f + 1;
          onProgress?.({ ...progress });
        }
      }
      r += batch.length;
    }
    return { fixedMax, unconverged, kernel: framesKernel(engine.kernel), batch: { frames: planner.chosen, auto: planner.auto, timings: planner.timings } };
  } finally {
    slices?.destroy();
    surface?.destroy();
    out.destroy();
    engine.destroy();
  }
}
