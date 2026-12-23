import { describe, expect, it } from 'vitest';
import {
  BATCH_SWITCH_GAIN,
  BatchPlanner,
  MAX_BATCH_FRAMES,
  batchCandidates,
  batchFrames,
  chooseBatchFrames,
  frameTime,
  framesFor,
  framesToShowKeyframes,
  interpolateAt,
  keyframeTime,
  pinnable,
  uncoveredKeyframes,
  videoSizeError,
  type CoeffSet,
  solveRuns,
} from '../src/core/animation';

const c = (re: number, im = 0) => ({ re, im });
const A: CoeffSet = [c(1), c(-1)];
const B: CoeffSet = [c(1), c(0, 1)];
const C: CoeffSet = [c(1), c(1, 1)];
const linear = { easing: 'linear', loop: false } as const;

describe('interpolateAt', () => {
  it('hits the keyframes exactly and interpolates linearly between them, equal time per segment', () => {
    expect(interpolateAt([A, B, C], 0, linear)).toEqual(A);
    expect(interpolateAt([A, B, C], 0.5, linear)).toEqual(B);
    expect(interpolateAt([A, B, C], 1, linear)).toEqual(C);
    const q = interpolateAt([A, B, C], 0.25, linear); // halfway through the first segment
    expect(q[0]).toEqual(c(1));
    expect(q[1].re).toBeCloseTo(-0.5, 12);
    expect(q[1].im).toBeCloseTo(0.5, 12);
  });
  it('clamps t to [0, 1]', () => {
    expect(interpolateAt([A, B], -1, linear)).toEqual(A);
    expect(interpolateAt([A, B], 2, linear)).toEqual(B);
  });
  it('smooth easing applies smoothstep to global time (same endpoints, slower start)', () => {
    const smooth = { easing: 'smooth', loop: false } as const;
    expect(interpolateAt([A, B], 0.5, smooth)[1].re).toBeCloseTo(-0.5, 12); // smoothstep(0.5) = 0.5
    expect(interpolateAt([A, B], 0.1, smooth)[1].re).toBeCloseTo(-1 + 0.028, 12); // smoothstep(0.1) = 0.028
    expect(interpolateAt([A, B], 1, smooth)).toEqual(B);
  });
  it('loop appends the first keyframe: the path returns to it at t = 1', () => {
    const loop = { easing: 'linear', loop: true } as const;
    expect(interpolateAt([A, B], 0.5, loop)).toEqual(B);
    expect(interpolateAt([A, B], 1, loop)).toEqual(A);
  });
  it('needs at least two keyframes of equal length', () => {
    expect(() => interpolateAt([A], 0, linear)).toThrow(/two keyframes/);
    expect(() => interpolateAt([A, [c(1)]], 0, linear)).toThrow(/same number/);
  });
});

describe('keyframeTime', () => {
  it('is where interpolateAt reaches each keyframe, for both easings and with loop', () => {
    for (const easing of ['linear', 'smooth'] as const) {
      for (const loop of [false, true]) {
        const keys = [A, B, C];
        keys.forEach((key, i) => {
          const at = interpolateAt(keys, keyframeTime(i, 3, { easing, loop }), { easing, loop });
          at.forEach((z, j) => {
            expect(z.re).toBeCloseTo(key[j].re, 9);
            expect(z.im).toBeCloseTo(key[j].im, 9);
          });
        });
      }
    }
    expect(keyframeTime(1, 3, linear)).toBe(0.5);
  });
});

describe('uncoveredKeyframes / framesToShowKeyframes', () => {
  const opts = (easing: 'linear' | 'smooth', loop: boolean) => ({ easing, loop });
  it('120 keyframes in 60 frames: every other keyframe has no frame (linear), two thirds mid-timeline (smooth)', () => {
    expect(uncoveredKeyframes(120, 60, opts('linear', false))).toBe(60);
    expect(uncoveredKeyframes(120, 60, opts('linear', true))).toBe(60);
    expect(uncoveredKeyframes(120, 60, opts('smooth', false))).toBe(66);
  });
  it('linear: one frame per keyframe lands exactly on every keyframe', () => {
    for (const loop of [false, true]) {
      expect(uncoveredKeyframes(120, 120, opts('linear', loop))).toBe(0);
      expect(framesToShowKeyframes(120, opts('linear', loop))).toBe(120);
      const keys = [A, B, C, A, B];
      const frames = framesFor(keys, 5, opts('linear', loop));
      frames.forEach((f, i) => expect(f).toEqual(keys[i])); // bit-exact
    }
  });
  it('smooth easing needs about 1.5x as many frames (it moves 1.5x faster mid-timeline)', () => {
    expect(uncoveredKeyframes(120, 120, opts('smooth', false))).toBeGreaterThan(0);
    const n = framesToShowKeyframes(120, opts('smooth', false));
    expect(n).toBe(174);
    expect(uncoveredKeyframes(120, n, opts('smooth', false))).toBe(0);
    expect(uncoveredKeyframes(120, n - 1, opts('smooth', false))).toBeGreaterThan(0);
  });
  it('two keyframes are always shown (first and last frame)', () => {
    expect(uncoveredKeyframes(2, 2, opts('smooth', false))).toBe(0);
    expect(framesToShowKeyframes(2, opts('smooth', true))).toBe(2);
    expect(uncoveredKeyframes(1, 10, opts('linear', false))).toBe(0);
  });
});

describe('framesFor', () => {
  it('without loop: first frame = first keyframe, last frame = last keyframe', () => {
    const f = framesFor([A, B, C], 5, linear);
    expect(f).toHaveLength(5);
    expect(f[0]).toEqual(A);
    expect(f[2]).toEqual(B);
    expect(f[4]).toEqual(C);
  });
  it('with loop: the duplicate of frame 0 is omitted so the video loops seamlessly', () => {
    const f = framesFor([A, B], 4, { easing: 'linear', loop: true });
    expect(f).toHaveLength(4);
    expect(f[0]).toEqual(A);
    expect(f[2]).toEqual(B); // t = 2/4: end of the first segment
    expect(f[3][1].re).toBeCloseTo(-0.5, 12); // halfway back; the next frame would be A again
  });
  it('matches interpolateAt at frameTime (the UI timeline uses the same math)', () => {
    const opts = { easing: 'smooth', loop: true } as const;
    const f = framesFor([A, B, C], 7, opts);
    f.forEach((frame, i) => expect(frame).toEqual(interpolateAt([A, B, C], frameTime(i, 7, true), opts)));
  });
  it('a single frame is the first keyframe', () => {
    expect(framesFor([A, B], 1, linear)).toEqual([A]);
  });
  it('rejects a frame count that is not a positive integer', () => {
    expect(() => framesFor([A, B], 0, linear)).toThrow(RangeError);
    expect(() => framesFor([A, B], 2.5, linear)).toThrow(RangeError);
  });
});

describe('pinnable', () => {
  it('is true only when every frame can pin its leading coefficient', () => {
    expect(pinnable([A, [c(2), c(-2)], [c(0, 1), c(0, -1)]])).toBe(true);
    expect(pinnable([A, B])).toBe(false); // {1, i} is not c0 times a group
    expect(pinnable([])).toBe(false);
  });
});

describe('batchFrames', () => {
  const big = { maxStorageBufferBindingSize: 2 ** 31, maxBufferSize: 2 ** 31 };
  it('is 8 at 1080p and 3 at 4K (512 MiB cap)', () => {
    expect(batchFrames(1920 * 1080 * 16, big)).toBe(MAX_BATCH_FRAMES);
    expect(MAX_BATCH_FRAMES).toBe(8);
    expect(batchFrames(3840 * 2160 * 16, big)).toBe(4); // 4 * 127 MiB = 506 MiB
    expect(batchFrames(4096 * 2160 * 16, big)).toBe(3);
  });
  it('respects the device limits and never drops below one frame', () => {
    expect(batchFrames(1920 * 1080 * 16, { maxStorageBufferBindingSize: 128 * 2 ** 20, maxBufferSize: 2 ** 31 })).toBe(4);
    expect(batchFrames(1920 * 1080 * 16, { maxStorageBufferBindingSize: 2 ** 31, maxBufferSize: 64 * 2 ** 20 })).toBe(2);
    expect(batchFrames(2 ** 30, big)).toBe(1);
  });
});

describe('batch size auto choice', () => {
  /** Drives a planner like renderAnimation: next() for the size, record() with the timing of that size (ms per frame). */
  function run(planner: BatchPlanner, frameCount: number, msPerFrame: (size: number, call: number) => number): number[] {
    const sizes: number[] = [];
    for (let first = 0, call = 0; first < frameCount; call++) {
      const size = planner.next(frameCount - first);
      sizes.push(size);
      planner.record(size, msPerFrame(size, call));
      first += size;
    }
    return sizes;
  }
  const sum = (a: number[]) => a.reduce((x, y) => x + y, 0);

  it('candidates: the cap, half, a quarter, never below 2, no duplicates', () => {
    expect(batchCandidates(8)).toEqual([8, 4, 2]);
    expect(batchCandidates(4)).toEqual([4, 2]);
    expect(batchCandidates(3)).toEqual([3, 2]);
    expect(batchCandidates(6)).toEqual([6, 3, 2]);
    expect(batchCandidates(2)).toEqual([2]);
    expect(batchCandidates(1)).toEqual([1]);
  });

  it('chooses the fastest size only if it beats the cap by at least 5 %', () => {
    const t = (cap: number, half: number, quarter: number) => new Map([[8, cap], [4, half], [2, quarter]]);
    expect(BATCH_SWITCH_GAIN).toBe(0.05);
    expect(chooseBatchFrames(8, t(100, 120, 150))).toBe(8); // laptop-like: the cap is fastest
    expect(chooseBatchFrames(8, t(100, 94, 130))).toBe(4); // 6 % faster
    expect(chooseBatchFrames(8, t(100, 96, 97))).toBe(8); // within the noise guard
    expect(chooseBatchFrames(8, t(100, 90, 80))).toBe(2); // PC-like: smaller is better, the fastest wins
    expect(chooseBatchFrames(8, new Map([[4, 10]]))).toBe(8); // no cap sample: keep the cap
  });

  it('auto: cap, half, quarter, cap again, then the winner; every frame is covered once, in order', () => {
    const p = new BatchPlanner(8, 40, 'auto');
    const sizes = run(p, 40, (size) => 100 + 10 * Math.log2(size)); // smaller batches are faster
    expect(sizes.slice(0, 4)).toEqual([8, 4, 2, 8]);
    expect(p.chosen).toBe(2);
    expect(sizes.slice(4).every((s) => s === 2)).toBe(true);
    expect(sum(sizes)).toBe(40);
    expect(p.auto).toBe(true);
    expect(p.timings.map((t) => t.frames).sort()).toEqual([2, 4, 8]);
  });

  it('auto keeps the cap when it is fastest, and the repeated cap batch absorbs a slow first batch', () => {
    const slowStart = new BatchPlanner(8, 40, 'auto');
    // the first batch pays for warm-up (300), the second cap batch shows the true 100; 4 and 2 are 110 / 140
    const sizes = run(slowStart, 40, (size, call) => (call === 0 ? 300 : size === 8 ? 100 : size === 4 ? 110 : 140));
    expect(slowStart.chosen).toBe(8);
    expect(sizes.slice(4)).toEqual([8, 8, 2]); // 18 frames left: two cap batches and the remainder
    expect(sum(sizes)).toBe(40);
  });

  it('a 4K cap of 4 compares 4 against 2', () => {
    const p = new BatchPlanner(4, 20, 'auto');
    const sizes = run(p, 20, (size) => (size === 2 ? 80 : 100));
    expect(sizes.slice(0, 3)).toEqual([4, 2, 4]);
    expect(p.chosen).toBe(2);
    expect(sum(sizes)).toBe(20);
  });

  it('short animations keep the cap and do not calibrate', () => {
    const p = new BatchPlanner(8, 29, 'auto'); // trial 8+4+2+8 = 22, plus one more cap batch = 30
    expect(p.auto).toBe(false);
    expect(run(p, 29, () => 1)).toEqual([8, 8, 8, 5]);
    expect(new BatchPlanner(8, 30, 'auto').auto).toBe(true);
    const few = new BatchPlanner(8, 5, 'auto');
    expect(few.cap).toBe(5); // never more than the frames there are
    expect(run(few, 5, () => 1)).toEqual([5]);
  });

  it('a forced size is capped and repeats; a cap of 1 or 2 has nothing to compare', () => {
    expect(run(new BatchPlanner(8, 20, 4), 20, () => 1)).toEqual([4, 4, 4, 4, 4]);
    expect(run(new BatchPlanner(4, 10, 8), 10, () => 1)).toEqual([4, 4, 2]);
    expect(new BatchPlanner(8, 40, 3).auto).toBe(false);
    expect(new BatchPlanner(1, 40, 'auto').auto).toBe(false);
    expect(new BatchPlanner(2, 40, 'auto').auto).toBe(false);
  });

  it('refuses nonsense', () => {
    expect(() => new BatchPlanner(8, 10, 0)).toThrow(RangeError);
    expect(() => new BatchPlanner(8, 10, 2.5)).toThrow(RangeError);
    expect(() => new BatchPlanner(0, 10, 'auto')).toThrow(RangeError);
  });
});

describe('videoSizeError', () => {
  it('requires an even width and height (H.264 4:2:0)', () => {
    expect(videoSizeError(1920, 1080)).toBeNull();
    expect(videoSizeError(1921, 1080)).toMatch(/even/);
    expect(videoSizeError(640, 361)).toMatch(/even/);
  });
});

describe('solveRuns', () => {
  const A = [{ re: 1, im: 0 }, { re: -1, im: 0 }];
  const B = [{ re: 1, im: 0 }, { re: -0.5, im: 0.25 }];

  it('groups consecutive equal frames only', () => {
    expect(solveRuns([A, A, B, B, B, A])).toEqual([{ first: 0, count: 2 }, { first: 2, count: 3 }, { first: 5, count: 1 }]);
    expect(solveRuns([])).toEqual([]);
  });

  it('compares as f32, against the first frame of the run: noise joins, slow motion does not drift through', () => {
    const at = (re: number) => [{ re: 1, im: 0 }, { re, im: 0 }];
    expect(solveRuns([at(0.1), at(0.1 + 2 ** -56)])).toHaveLength(1);
    const step = 2 ** -24; // half an f32 ulp at 1.x: some neighbours round to the same f32, the ends do not
    const drift = solveRuns(Array.from({ length: 9 }, (_, i) => at(1 + i * step)));
    expect(drift.length).toBeGreaterThan(3);
  });

  it('a moving view splits a run; a turntable (two equal keys) is one run', () => {
    const v = { cx: 0, cy: 0, pxPerUnit: 100 };
    expect(solveRuns([A, A, A], [v, v, { ...v, pxPerUnit: 101 }])).toEqual([{ first: 0, count: 2 }, { first: 2, count: 1 }]);
    const keys = [[{ re: 0.1, im: 0.7 }, { re: -0.3, im: 0.2 }], [{ re: 0.1, im: 0.7 }, { re: -0.3, im: 0.2 }]];
    const frames = Array.from({ length: 150 }, (_, f) => interpolateAt(keys, f / 149, { easing: 'smooth', loop: true }));
    expect(solveRuns(frames)).toEqual([{ first: 0, count: 150 }]);
  });
});
