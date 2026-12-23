// Reproduction metadata, schema "littlewood-fractals/1": everything needed to render an export again (and to load it
// back into the app). Pure: the UI supplies build info, GPU and clock; this module only assembles, describes and
// validates. Stored as a PNG iTXt chunk, the MP4 comment tag, animation.json next to PNG frames, or a settings file.
import type { Brightness, Easing, Keyframe, Turntable } from './animation';
import { formatComplex, type Complex } from './complex';
import { MAX_COEFFS, MAX_DEGREE } from './enumeration';
import type { PngText } from './png';
import type { Enumeration } from './reciprocal';
import type { Camera } from './surface';
import type { ViewRect } from './view';

export const SCHEMA = 'littlewood-fractals/1';
/** PNG iTXt keyword of the JSON. */
export const PNG_KEYWORD = 'littlewood-fractals';

/** image: Save PNG. animation: a whole render (MP4, animation.json). frame: one PNG frame of a render.
 * settings: Save settings (.json), no output. */
export type MetadataKind = 'image' | 'animation' | 'frame' | 'settings';

export interface BuildInfo {
  version: string;
  /** git describe --always --dirty at build / dev-server start, or 'unknown'. */
  commit: string;
  builtAt: string;
}

export interface GpuInfo {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
}

export interface Environment {
  gpu: GpuInfo;
  userAgent: string;
  /** ISO 8601 */
  timestamp: string;
}

export interface FractalRecord {
  /** Full double precision (JSON numbers round-trip exactly). */
  coeffs: Complex[];
  degree: number;
  maxIter: number;
  /** Backward-error stop of the Aberth iteration. */
  tol: number;
  /** Leading digit pinned (symmetric sets: same picture, k times less work). */
  pinned: boolean;
  ordering: string;
  /** Splat kernel actually used (f32 rounding differs between them): perPoly or coop; animations splatFrames or
   * splatFramesCoop (their warm-starting variants). */
  kernel: string;
  /** reciprocal (z and 1/z from one solve) or plain, as actually used (a pinned set without a shared group table
   * runs plain); f32 rounding differs slightly. Absent in files made before it existed (those were plain). */
  enumeration?: Enumeration;
}

/** Options that fail the A/B tests (`npm run ab`) and can draw wrong roots, kept for speed experiments and
 * comparison. Recorded only when one is on: an absent record means all off. */
export interface UnverifiedOptions {
  /** polish() evaluates p at z directly, without the reversed evaluation for |z| > 1 (Engine.skipOverflowGuard). */
  skipOverflowGuard: boolean;
}

/** The unverified options that are on, as short labels (empty: none). */
export const unverifiedLabels = (u: UnverifiedOptions | undefined): string[] => (u?.skipOverflowGuard ? ['skip big-root overflow guard'] : []);

/** A view on a width x height pixel grid (pxPerUnit in that grid's pixels). */
export interface ViewRecord {
  cx: number;
  cy: number;
  pxPerUnit: number;
  width: number;
  height: number;
}

export interface ScreenRecord extends ViewRecord {
  /** Device pixels per CSS pixel of the canvas (the handles' size is in CSS pixels). */
  dpr: number;
}

export interface DisplayRecord {
  colorMode: 0 | 1;
  exposure: number;
  gamma: number;
  /** Root counts are multiplied by this before tone-mapping (export: (export px per screen px)^2). */
  countScale: number;
  /** Coefficient rings drawn into the output. */
  rings: boolean;
  /** > 0: tone-mapped against this count (animation frames with locked brightness). */
  fixedMax?: number;
  /** 3D mode (core/surface): the picture drawn as a height field. Absent: the flat 2D picture. */
  surface?: SurfaceRecord;
}

/** 3D mode settings. Height of a mesh cell = the 2D colour's tone-mapped value of its mean count per pixel. */
export interface SurfaceRecord {
  /** World height of the densest cell (the plane is 2 units tall). */
  heightScale: number;
  /** Screen pixels per mesh cell. */
  cellPx: number;
  /** 0 = unlit 2D colours .. 1 = full lighting. */
  shading: number;
  camera: Camera;
  /** Output pixels per mesh cell actually used (exports: cellPx x export px per screen px). Absent: cellPx. */
  outputCellPx?: number;
}

export interface AnimationRecord {
  /** Exactly as stored in the app: coefficients plus optional view rectangle and exposure/gamma. */
  keyframes: Keyframe[];
  frames: number;
  fps: number;
  loop: boolean;
  easing: Easing;
  /** Orbit the 3D camera over the timeline (yaw += 2π · turns · eased position; the sign is the direction, 0 = off).
   * Absent: no turntable. */
  turntable?: Turntable;
  brightness: Brightness;
  quality: number;
  /** Frames per splatFrames / splatFramesCoop batch (warm-start chains are this long, so it affects f32 rounding).
   * With batchAuto: the largest batch (the memory cap); each frame's own batch is in FrameRecord. */
  batchFrames: number;
  /** The batch size was chosen while rendering, by timing the first batches (core/animation BatchPlanner). Absent: it
   * was fixed (older files: the memory cap). */
  batchAuto?: boolean;
  /** mp4 | mp4+png | png */
  output: string;
  codec: string | null;
  bitrate: number | null;
}

/** One PNG frame of an animation: what that frame was rendered with. */
export interface FrameRecord {
  index: number;
  coeffs: Complex[];
  view: { cx: number; cy: number; pxPerUnit: number };
  exposure: number;
  gamma: number;
  countScale: number;
  fixedMax: number;
  /** The batch this frame was solved in: its first frame (the warm-start chain restarted cold there) and how many
   * different frames it solved (consecutive frames with the same coefficients and view are solved once).
   * Absent: every batch had animation.batchFrames frames. */
  batch?: { first: number; frames: number };
  /** 3D animations: the camera, height scale, shading and cell size (output pixels) this frame was drawn with.
   * Absent: a 2D frame. */
  surface?: { camera: Camera; heightScale: number; shading: number; cellPx: number };
}

export interface Metadata {
  schema: typeof SCHEMA;
  kind: MetadataKind;
  build: BuildInfo;
  environment: Environment;
  fractal: FractalRecord;
  /** Absent: every unverified option was off. */
  unverified?: UnverifiedOptions;
  /** The live view when the output was made. */
  screen: ScreenRecord;
  /** The output's own view, pxPerUnit in output pixels (animation and frame: frame 0's; `frame` holds this frame's).
   * settings: the export size and view Save PNG would use now. */
  output?: ViewRecord;
  display: DisplayRecord;
  animation?: AnimationRecord;
  frame?: FrameRecord;
}

export type MetadataInput = Omit<Metadata, 'schema'>;

const copyKey = (k: Keyframe): Keyframe => ({
  coeffs: k.coeffs.map((c) => ({ re: c.re, im: c.im })),
  ...(k.view && { view: { ...k.view } }),
  ...(k.exposure !== undefined && k.gamma !== undefined && { exposure: k.exposure, gamma: k.gamma }),
  ...(k.camera && { camera: { ...k.camera } }),
  ...(k.surface && { surface: { ...k.surface } }),
});

/** Assembles the record with a fixed key order and deep copies (later UI changes cannot leak in); optional parts
 * that are undefined are left out, so the JSON has no nulls standing for "not applicable". */
export function buildMetadata(m: MetadataInput): Metadata {
  return {
    schema: SCHEMA,
    kind: m.kind,
    build: { ...m.build },
    environment: { gpu: { ...m.environment.gpu }, userAgent: m.environment.userAgent, timestamp: m.environment.timestamp },
    fractal: { ...m.fractal, coeffs: m.fractal.coeffs.map((c) => ({ re: c.re, im: c.im })) },
    ...(unverifiedLabels(m.unverified).length > 0 && { unverified: { ...m.unverified! } }),
    screen: { ...m.screen },
    ...(m.output && { output: { ...m.output } }),
    display: { ...m.display, ...(m.display.surface && { surface: { ...m.display.surface, camera: { ...m.display.surface.camera } } }) },
    ...(m.animation && { animation: { ...m.animation, keyframes: m.animation.keyframes.map(copyKey), ...(m.animation.turntable && { turntable: { ...m.animation.turntable } }) } }),
    ...(m.frame && { frame: { ...m.frame, coeffs: m.frame.coeffs.map((c) => ({ re: c.re, im: c.im })), view: { ...m.frame.view }, ...(m.frame.batch && { batch: { ...m.frame.batch } }), ...(m.frame.surface && { surface: { ...m.frame.surface, camera: { ...m.frame.surface.camera } } }) } }),
  };
}

const short = (x: number) => Number(x.toPrecision(6)).toString();

/** One human-readable line (PNG Description, MP4 title): degree, coefficients, centre and zoom. Zoom 1x is the
 * app's Reset view (radius 2 across the shorter side). Ends with UNVERIFIED (and the options) when one was on. */
export function describe(m: Metadata): string {
  const v = m.frame ? { ...m.frame.view, width: m.output?.width ?? 1, height: m.output?.height ?? 1 } : (m.output ?? m.screen);
  const zoom = (v.pxPerUnit * 4) / Math.min(v.width, v.height);
  const coeffs = (m.frame?.coeffs ?? m.fractal.coeffs).map(formatComplex).join(', ');
  // 8 significant digits: deep zooms need more than formatComplex's 3 decimals to locate the centre.
  const centre = `${Number(v.cx.toPrecision(8))}${v.cy < 0 ? '-' : '+'}${Number(Math.abs(v.cy).toPrecision(8))}i`;
  const what = m.frame ? `frame ${m.frame.index} of ${m.animation?.frames ?? '?'} · ` : m.animation ? `animation, ${m.animation.frames} frames · ` : '';
  const unverified = unverifiedLabels(m.unverified);
  const warning = unverified.length > 0 ? ` · UNVERIFIED (${unverified.join(', ')})` : '';
  return `Littlewood fractal · ${what}degree ${m.fractal.degree} · coefficients ${coeffs} · centre ${centre} · zoom ${short(zoom)}×${warning}`;
}

/** PNG chunks for `m`: the JSON as iTXt (UTF-8), plus the standard tEXt Software and Description. */
export function metadataTexts(m: Metadata): PngText[] {
  return [
    { keyword: PNG_KEYWORD, text: JSON.stringify(m), utf8: true },
    { keyword: 'Software', text: `Littlewood fractals ${m.build.version} (${m.build.commit})` },
    { keyword: 'Description', text: describe(m) },
  ];
}

export class MetadataError extends Error {}

type Obj = Record<string, unknown>;
const isObj = (x: unknown): x is Obj => typeof x === 'object' && x !== null && !Array.isArray(x);

const at = (path: string, key: string) => (path ? `${path}.${key}` : key);
function fail(path: string, what: string): never {
  throw new MetadataError(`invalid settings: ${path} ${what}`);
}
function obj(x: unknown, path: string): Obj {
  if (!isObj(x)) fail(path, 'must be an object');
  return x;
}
function num(o: Obj, key: string, path: string, check: (v: number) => boolean = () => true, what = 'a finite number'): number {
  const v = o[key];
  if (typeof v !== 'number' || !Number.isFinite(v) || !check(v)) fail(at(path, key), `must be ${what}`);
  return v;
}
const positive = (o: Obj, key: string, path: string) => num(o, key, path, (v) => v > 0, 'a positive number');
function int(o: Obj, key: string, path: string, min: number, max: number): number {
  return num(o, key, path, (v) => Number.isInteger(v) && v >= min && v <= max, `a whole number in ${min}..${max}`);
}
function str(o: Obj, key: string, path: string): string {
  const v = o[key];
  if (typeof v !== 'string') fail(at(path, key), 'must be a string');
  return v;
}
function bool(o: Obj, key: string, path: string): boolean {
  const v = o[key];
  if (typeof v !== 'boolean') fail(at(path, key), 'must be true or false');
  return v;
}
function oneOf<T extends string | number>(o: Obj, key: string, path: string, allowed: readonly T[]): T {
  const v = o[key] as T;
  if (!allowed.includes(v)) fail(at(path, key), `must be one of ${allowed.map((a) => JSON.stringify(a)).join(', ')}`);
  return v;
}
function coeffList(x: unknown, path: string): Complex[] {
  if (!Array.isArray(x) || x.length < 1 || x.length > MAX_COEFFS) fail(path, `must be a list of 1..${MAX_COEFFS} coefficients`);
  return x.map((c, i) => {
    const o = obj(c, `${path}[${i}]`);
    return { re: num(o, 're', `${path}[${i}]`), im: num(o, 'im', `${path}[${i}]`) };
  });
}
function viewRecord(x: unknown, path: string): ViewRecord {
  const o = obj(x, path);
  return { cx: num(o, 'cx', path), cy: num(o, 'cy', path), pxPerUnit: positive(o, 'pxPerUnit', path), width: int(o, 'width', path, 1, 1 << 16), height: int(o, 'height', path, 1, 1 << 16) };
}
function rect(x: unknown, path: string): ViewRect {
  const o = obj(x, path);
  return { cx: num(o, 'cx', path), cy: num(o, 'cy', path), halfW: positive(o, 'halfW', path), halfH: positive(o, 'halfH', path) };
}

function cameraRecord(x: unknown, path: string): Camera {
  const o = obj(x, path);
  return { yaw: num(o, 'yaw', path), pitch: num(o, 'pitch', path), distance: positive(o, 'distance', path), tx: num(o, 'tx', path), tz: num(o, 'tz', path) };
}
const heightScale = (o: Obj, path: string) => num(o, 'heightScale', path, (v) => v >= 0, 'a number ≥ 0');
const shading = (o: Obj, path: string) => num(o, 'shading', path, (v) => v >= 0 && v <= 1, 'a number in 0..1');
const cellPx = (o: Obj, path: string) => num(o, 'cellPx', path, (v) => v >= 1, 'a number ≥ 1');

const KINDS = ['image', 'animation', 'frame', 'settings'] as const;
const EASINGS = ['smooth', 'linear'] as const;
const BRIGHTNESS = ['locked', 'frame0', 'perFrame'] as const;
const QUALITIES = [1, 0.5, 0.25, 0.1] as const;
const ENUMERATIONS = ['reciprocal', 'plain'] as const;

/**
 * Parses and validates metadata JSON. Throws MetadataError with a message fit for the status line: not JSON,
 * no schema, a schema from a newer version, or the first malformed field (with its path).
 */
export function parseMetadata(json: string): Metadata {
  let raw: unknown;
  try {
    raw = JSON.parse(json);
  } catch {
    throw new MetadataError('not a littlewood-fractals settings file (the metadata is not valid JSON)');
  }
  if (!isObj(raw) || typeof raw.schema !== 'string') throw new MetadataError('not a littlewood-fractals settings file (no "schema" field)');
  if (raw.schema !== SCHEMA) {
    const version = /^littlewood-fractals\/(\d+)$/.exec(raw.schema);
    throw new MetadataError(
      version
        ? `made by a newer version of the app (schema ${raw.schema}); this build reads ${SCHEMA} only`
        : `unknown schema "${raw.schema}" (expected ${SCHEMA})`,
    );
  }
  const build = obj(raw.build, 'build');
  const env = obj(raw.environment, 'environment');
  const gpu = obj(env.gpu, 'environment.gpu');
  const fractal = obj(raw.fractal, 'fractal');
  const screen = obj(raw.screen, 'screen');
  const display = obj(raw.display, 'display');
  const coeffs = coeffList(fractal.coeffs, 'fractal.coeffs');
  const m: Metadata = {
    schema: SCHEMA,
    kind: oneOf(raw, 'kind', '', KINDS),
    build: { version: str(build, 'version', 'build'), commit: str(build, 'commit', 'build'), builtAt: str(build, 'builtAt', 'build') },
    environment: {
      gpu: { vendor: str(gpu, 'vendor', 'environment.gpu'), architecture: str(gpu, 'architecture', 'environment.gpu'), device: str(gpu, 'device', 'environment.gpu'), description: str(gpu, 'description', 'environment.gpu') },
      userAgent: str(env, 'userAgent', 'environment'),
      timestamp: str(env, 'timestamp', 'environment'),
    },
    fractal: {
      coeffs,
      degree: int(fractal, 'degree', 'fractal', 1, MAX_DEGREE),
      maxIter: int(fractal, 'maxIter', 'fractal', 1, 1 << 16),
      tol: positive(fractal, 'tol', 'fractal'),
      pinned: bool(fractal, 'pinned', 'fractal'),
      ordering: str(fractal, 'ordering', 'fractal'),
      kernel: str(fractal, 'kernel', 'fractal'),
    },
    screen: { ...viewRecord(screen, 'screen'), dpr: positive(screen, 'dpr', 'screen') },
    display: {
      colorMode: oneOf(display, 'colorMode', 'display', [0, 1] as const),
      exposure: positive(display, 'exposure', 'display'),
      gamma: positive(display, 'gamma', 'display'),
      countScale: positive(display, 'countScale', 'display'),
      rings: bool(display, 'rings', 'display'),
    },
  };
  if (fractal.enumeration !== undefined) m.fractal.enumeration = oneOf(fractal, 'enumeration', 'fractal', ENUMERATIONS);
  if (raw.unverified !== undefined) {
    const u = obj(raw.unverified, 'unverified');
    m.unverified = { skipOverflowGuard: bool(u, 'skipOverflowGuard', 'unverified') };
  }
  if (display.fixedMax !== undefined) m.display.fixedMax = num(display, 'fixedMax', 'display', (v) => v >= 0, 'a number ≥ 0');
  if (display.surface !== undefined) {
    const path = 'display.surface';
    const sf = obj(display.surface, path);
    m.display.surface = { heightScale: heightScale(sf, path), cellPx: cellPx(sf, path), shading: shading(sf, path), camera: cameraRecord(sf.camera, `${path}.camera`) };
    if (sf.outputCellPx !== undefined) m.display.surface.outputCellPx = positive(sf, 'outputCellPx', path);
  }
  if (raw.output !== undefined) m.output = viewRecord(raw.output, 'output');
  if (raw.animation !== undefined) {
    const a = obj(raw.animation, 'animation');
    if (!Array.isArray(a.keyframes)) fail('animation.keyframes', 'must be a list');
    const keyframes = a.keyframes.map((k, i): Keyframe => {
      const path = `animation.keyframes[${i}]`;
      const o = obj(k, path);
      const key: Keyframe = { coeffs: coeffList(o.coeffs, `${path}.coeffs`) };
      if (key.coeffs.length !== coeffs.length) fail(`${path}.coeffs`, `must have ${coeffs.length} coefficients, like fractal.coeffs`);
      if (o.view !== undefined) key.view = rect(o.view, `${path}.view`);
      if (o.exposure !== undefined || o.gamma !== undefined) {
        key.exposure = positive(o, 'exposure', path);
        key.gamma = positive(o, 'gamma', path);
      }
      if (o.camera !== undefined) key.camera = cameraRecord(o.camera, `${path}.camera`);
      if (o.surface !== undefined) {
        const sp = `${path}.surface`;
        const so = obj(o.surface, sp);
        key.surface = { heightScale: heightScale(so, sp), shading: shading(so, sp) };
      }
      return key;
    });
    m.animation = {
      keyframes,
      frames: int(a, 'frames', 'animation', 1, 100_000),
      fps: int(a, 'fps', 'animation', 1, 120),
      loop: bool(a, 'loop', 'animation'),
      easing: oneOf(a, 'easing', 'animation', EASINGS),
      brightness: oneOf(a, 'brightness', 'animation', BRIGHTNESS),
      quality: oneOf(a, 'quality', 'animation', QUALITIES),
      batchFrames: int(a, 'batchFrames', 'animation', 1, 1 << 10),
      ...(a.batchAuto !== undefined && { batchAuto: bool(a, 'batchAuto', 'animation') }),
      output: str(a, 'output', 'animation'),
      codec: a.codec === null ? null : str(a, 'codec', 'animation'),
      bitrate: a.bitrate === null ? null : positive(a, 'bitrate', 'animation'),
    };
    if (a.turntable !== undefined) m.animation.turntable = { turns: num(obj(a.turntable, 'animation.turntable'), 'turns', 'animation.turntable') };
  }
  if (raw.frame !== undefined) {
    const f = obj(raw.frame, 'frame');
    const v = obj(f.view, 'frame.view');
    m.frame = {
      index: int(f, 'index', 'frame', 0, 100_000),
      coeffs: coeffList(f.coeffs, 'frame.coeffs'),
      view: { cx: num(v, 'cx', 'frame.view'), cy: num(v, 'cy', 'frame.view'), pxPerUnit: positive(v, 'pxPerUnit', 'frame.view') },
      exposure: positive(f, 'exposure', 'frame'),
      gamma: positive(f, 'gamma', 'frame'),
      countScale: positive(f, 'countScale', 'frame'),
      fixedMax: num(f, 'fixedMax', 'frame', (v) => v >= 0, 'a number ≥ 0'),
    };
    if (f.batch !== undefined) {
      const b = obj(f.batch, 'frame.batch');
      m.frame.batch = { first: int(b, 'first', 'frame.batch', 0, 100_000), frames: int(b, 'frames', 'frame.batch', 1, 1 << 10) };
    }
    if (f.surface !== undefined) {
      const sp = 'frame.surface';
      const so = obj(f.surface, sp);
      m.frame.surface = { camera: cameraRecord(so.camera, `${sp}.camera`), heightScale: heightScale(so, sp), shading: shading(so, sp), cellPx: cellPx(so, sp) };
    }
  }
  return m;
}

/** What Load restores into the app. */
export interface LoadedState {
  coeffs: Complex[];
  degree: number;
  /** The recorded screen's visible rectangle: fitted to the current canvas, it frames the same region. */
  view: ViewRect;
  display: { colorMode: 0 | 1; exposure: number; gamma: number; rings: boolean };
  /** 3D mode settings; absent: the file is a 2D picture (Load switches to 2D). */
  surface?: { heightScale: number; cellPx: number; shading: number; camera: Camera };
  /** Absent in files made before the option existed: the app keeps its current setting. */
  enumeration?: Enumeration;
  /** Always set: a file without the record had every unverified option off. */
  unverified: UnverifiedOptions;
  /** Export / animation size (Save PNG W x H). */
  size?: { width: number; height: number };
  animation?: { keyframes: Keyframe[]; frames: number; fps: number; loop: boolean; easing: Easing; turntable?: Turntable; brightness: Brightness; quality: number; output: string };
}

/** The app state recorded in `m` (the screen at export time, not a single frame's interpolated state). */
export function stateFromMetadata(m: Metadata): LoadedState {
  const s = m.screen;
  const state: LoadedState = {
    coeffs: m.fractal.coeffs.map((c) => ({ ...c })),
    degree: m.fractal.degree,
    view: { cx: s.cx, cy: s.cy, halfW: s.width / 2 / s.pxPerUnit, halfH: s.height / 2 / s.pxPerUnit },
    display: { colorMode: m.display.colorMode, exposure: m.display.exposure, gamma: m.display.gamma, rings: m.display.rings },
    unverified: { skipOverflowGuard: m.unverified?.skipOverflowGuard ?? false },
  };
  if (m.fractal.enumeration) state.enumeration = m.fractal.enumeration;
  if (m.display.surface) {
    const { heightScale, cellPx, shading, camera } = m.display.surface;
    state.surface = { heightScale, cellPx, shading, camera: { ...camera } };
  }
  if (m.output) state.size = { width: m.output.width, height: m.output.height };
  if (m.animation) {
    const { keyframes, frames, fps, loop, easing, turntable, brightness, quality, output } = m.animation;
    state.animation = { keyframes: keyframes.map(copyKey), frames, fps, loop, easing, ...(turntable && { turntable: { ...turntable } }), brightness, quality, output };
  }
  return state;
}

/** Non-blocking notes when the file was made by another build or on another GPU (results may differ slightly). */
export function environmentNotes(m: Metadata, current: { build: BuildInfo; gpu: GpuInfo }): string[] {
  const notes: string[] = [];
  if (m.build.commit !== current.build.commit || m.build.version !== current.build.version) {
    notes.push(`made by build ${m.build.version} (${m.build.commit}); this is ${current.build.version} (${current.build.commit})`);
  }
  const gpuName = (g: GpuInfo) => [g.vendor, g.architecture, g.device, g.description].filter(Boolean).join(' ') || 'unknown GPU';
  if (gpuName(m.environment.gpu) !== gpuName(current.gpu)) {
    notes.push(`rendered on ${gpuName(m.environment.gpu)}; this is ${gpuName(current.gpu)}: up to ~0.1 % of roots may land one pixel over`);
  }
  return notes;
}
