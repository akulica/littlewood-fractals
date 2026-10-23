// docs/settings-format.md + docs/settings.schema.json are the contract for programs that generate settings files;
// these tests keep them in agreement with parseMetadata (the authority).
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { framesToShowKeyframes, uncoveredKeyframes } from '../src/core/animation';
import { MAX_COEFFS, MAX_DEGREE } from '../src/core/enumeration';
import { MetadataError, SCHEMA, parseMetadata, stateFromMetadata } from '../src/core/metadata';

const read = (path: string) => readFileSync(new URL(`../docs/${path}`, import.meta.url), 'utf8');
const schema = JSON.parse(read('settings.schema.json'));
const exampleText = read('examples/zoom-animation.settings.json');
const example = () => JSON.parse(exampleText);
const parse = (doc: unknown) => parseMetadata(JSON.stringify(doc));

/** Sets `value` at a dotted path ('animation.easing', 'animation.keyframes.0.view'); undefined deletes it. */
function withValue(path: string, value: unknown): unknown {
  const doc = example();
  const keys = path.split('.');
  const parent = keys.slice(0, -1).reduce((o, k) => o[k], doc);
  if (value === undefined) delete parent[keys.at(-1)!];
  else parent[keys.at(-1)!] = value;
  return doc;
}

describe('docs/examples/zoom-animation.settings.json', () => {
  it('loads, with the documented meaning', () => {
    const st = stateFromMetadata(parseMetadata(exampleText));
    expect(st.degree).toBe(20);
    expect(st.enumeration).toBe('reciprocal');
    expect(st.size).toEqual({ width: 1920, height: 1080 });
    // screen 1920x1080 at 270 px/unit = the rectangle of keyframe 0 (zoom 1x: halfH 2)
    expect(st.view).toEqual(st.animation!.keyframes[0].view);
    expect(st.animation!.keyframes).toHaveLength(3);
    expect(st.animation!.keyframes[2].exposure).toBeUndefined();
  });
  it('its frame count puts a frame exactly on every keyframe (linear: N = m(K-1)+1)', () => {
    const a = example().animation;
    expect((a.frames - 1) % (a.keyframes.length - 1)).toBe(0);
    expect(uncoveredKeyframes(a.keyframes.length, a.frames, { easing: a.easing, loop: a.loop })).toBe(0);
  });
  it('the documented frame-count table holds', () => {
    expect(uncoveredKeyframes(120, 60, { easing: 'linear', loop: false })).toBe(60); // every other keyframe
    expect(uncoveredKeyframes(120, 239, { easing: 'linear', loop: false })).toBe(0); // 2(K-1)+1
    expect(uncoveredKeyframes(120, 240, { easing: 'linear', loop: true })).toBe(0); // 2K
    expect(framesToShowKeyframes(120, { easing: 'smooth', loop: false })).toBe(174);
  });
});

describe('docs/settings.schema.json agrees with parseMetadata', () => {
  it('schema string, limits', () => {
    expect(schema.properties.schema.const).toBe(SCHEMA);
    expect(schema.properties.fractal.properties.degree.maximum).toBe(MAX_DEGREE);
    expect(schema.$defs.coeffList.maxItems).toBe(MAX_COEFFS);
    expect(() => parse(withValue('fractal.degree', MAX_DEGREE))).not.toThrow();
    expect(() => parse(withValue('fractal.degree', MAX_DEGREE + 1))).toThrow(MetadataError);
    const many = Array.from({ length: MAX_COEFFS + 1 }, () => ({ re: 1, im: 0 }));
    expect(() => parse(withValue('fractal.coeffs', many))).toThrow(MetadataError);
  });

  // Every enum value in the schema loads; a value outside it is refused.
  const enums: [string, unknown[]][] = [
    ['kind', schema.properties.kind.enum],
    ['fractal.enumeration', schema.properties.fractal.properties.enumeration.enum],
    ['display.colorMode', schema.properties.display.properties.colorMode.enum],
    ['animation.easing', schema.properties.animation.properties.easing.enum],
    ['animation.brightness', schema.properties.animation.properties.brightness.enum],
    ['animation.quality', schema.properties.animation.properties.quality.enum],
  ];
  it.each(enums)('%s: exactly the schema enum', (path, values) => {
    for (const v of values) expect(() => parse(withValue(path, v))).not.toThrow();
    expect(() => parse(withValue(path, 'nope'))).toThrow(MetadataError);
    expect(() => parse(withValue(path, 0.3))).toThrow(MetadataError);
  });

  it('required fields: removing any one of them is refused (including the ones Load ignores)', () => {
    const required: string[] = [
      ...schema.required,
      ...schema.properties.fractal.required.map((k: string) => `fractal.${k}`),
      ...schema.properties.display.required.map((k: string) => `display.${k}`),
      ...schema.properties.animation.required.map((k: string) => `animation.${k}`),
      ...schema.$defs.viewRecord.required.map((k: string) => `screen.${k}`),
      'screen.dpr',
      ...schema.properties.build.required.map((k: string) => `build.${k}`),
    ];
    for (const path of required) expect(() => parse(withValue(path, undefined)), path).toThrow();
  });

  it('optional fields: removing any one of them still loads', () => {
    for (const path of ['fractal.enumeration', 'animation.batchAuto', 'output', 'animation', 'animation.keyframes.0.view', 'animation.keyframes.1.exposure,animation.keyframes.1.gamma']) {
      let doc = example();
      for (const p of path.split(',')) {
        doc = JSON.parse(JSON.stringify(doc));
        const keys = p.split('.');
        delete keys.slice(0, -1).reduce((o: Record<string, any>, k) => o[k], doc)[keys.at(-1)!];
      }
      expect(() => parse(doc), path).not.toThrow();
    }
  });

  it('display.surface (3D mode): optional, schema-required parts enforced, Load restores it', () => {
    const surface = { heightScale: 0.5, cellPx: 2, shading: 0.7, camera: { yaw: 0.3, pitch: 0.8, distance: 3, tx: 0.1, tz: -0.2 } };
    const sch = schema.properties.display.properties.surface;
    expect(schema.properties.display.required).not.toContain('surface');
    expect(stateFromMetadata(parse(withValue('display.surface', surface))).surface).toEqual(surface);
    expect(stateFromMetadata(parse(example())).surface).toBeUndefined();
    const doc = () => withValue('display.surface', JSON.parse(JSON.stringify(surface))) as any;
    for (const k of sch.required as string[]) {
      const d = doc();
      delete d.display.surface[k];
      expect(() => parse(d), k).toThrow(MetadataError);
    }
    for (const k of schema.$defs.camera.required as string[]) {
      const d = doc();
      delete d.display.surface.camera[k];
      expect(() => parse(d), `camera.${k}`).toThrow(MetadataError);
    }
    const bad = doc();
    bad.display.surface.shading = 1.5; // schema maximum 1
    expect(() => parse(bad)).toThrow(MetadataError);
    const okOut = doc();
    okOut.display.surface.outputCellPx = 4.4;
    expect(() => parse(okOut)).not.toThrow();
    expect(read('settings-format.md')).toContain('`display.surface`');
  });

  it('animation.batchAuto: documented, boolean, optional', () => {
    expect(schema.properties.animation.properties.batchAuto.type).toBe('boolean');
    expect(schema.properties.animation.required).not.toContain('batchAuto');
    expect(() => parse(withValue('animation.batchAuto', true))).not.toThrow();
    expect(() => parse(withValue('animation.batchAuto', 'auto'))).toThrow(MetadataError);
    expect(read('settings-format.md')).toContain('`batchAuto`');
  });

  it('the rules JSON Schema cannot express (and dependentRequired) are enforced', () => {
    expect(() => parse(withValue('animation.keyframes.1.coeffs', [{ re: 1, im: 0 }]))).toThrow(/must have 2 coefficients/);
    expect(() => parse(withValue('animation.keyframes.1.gamma', undefined))).toThrow(/gamma/);
    expect(() => parse(withValue('fractal.coeffs.1', '1-2i'))).toThrow(MetadataError);
    expect(() => parse(withValue('schema', 'littlewood-fractals/2'))).toThrow(/newer version/);
    expect(() => parse(withValue('generator', { name: 'x' }))).not.toThrow(); // unknown fields are ignored
  });
});

describe('docs/examples/3d-turntable.settings.json', () => {
  const text3d = read('examples/3d-turntable.settings.json');
  const ex = () => JSON.parse(text3d);
  /** Sets (or with undefined deletes) a dotted path in the 3D example. */
  function edit(path: string, value: unknown): any {
    const doc = ex();
    const keys = path.split('.');
    const parent = keys.slice(0, -1).reduce((o: any, k) => o[k], doc);
    if (value === undefined) delete parent[keys.at(-1)!];
    else parent[keys.at(-1)!] = value;
    return doc;
  }

  it('loads, with the documented meaning', () => {
    const st = stateFromMetadata(parseMetadata(text3d));
    expect(st.degree).toBe(16);
    expect(st.coeffs).toEqual([{ re: 1, im: 0 }, { re: -1, im: 0 }]);
    expect(st.size).toEqual({ width: 1920, height: 1080 });
    expect(st.surface).toBeDefined();
    const a = st.animation!;
    expect(a).toMatchObject({ frames: 150, fps: 30, loop: true, easing: 'linear', turntable: { turns: 1 } });
    expect(a.keyframes).toHaveLength(2);
    expect(a.keyframes.map((k) => k.camera!.pitch)).toEqual([1, 0.5]);
    expect(a.keyframes.map((k) => k.camera!.distance)).toEqual([4, 2.4]);
    expect(a.keyframes[1].surface).toEqual({ heightScale: 0.9, shading: 0.8 });
  });
  it('a frame lands on every keyframe (loop: N = m·K) and the turntable is a whole number of turns (seamless loop)', () => {
    const a = ex().animation;
    expect(a.frames % a.keyframes.length).toBe(0);
    expect(uncoveredKeyframes(a.keyframes.length, a.frames, { easing: a.easing, loop: a.loop })).toBe(0);
    expect(Number.isInteger(a.turntable.turns)).toBe(true);
  });
  it('new optional fields: removing any one of them still loads', () => {
    for (const path of ['animation.turntable', 'animation.keyframes.0.camera', 'animation.keyframes.1.surface', 'display.surface']) {
      expect(() => parse(edit(path, undefined)), path).not.toThrow();
    }
  });
  it('schema: optional, shaped like the code, limits equal the code constants', () => {
    const kf = schema.$defs.keyframe;
    expect(kf.required).toEqual(['coeffs']);
    expect(kf.properties.camera.$ref).toBe('#/$defs/camera');
    expect(schema.$defs.camera.required).toEqual(['yaw', 'pitch', 'distance', 'tx', 'tz']);
    expect(schema.properties.display.properties.surface.properties.camera.$ref).toBe('#/$defs/camera');
    expect(schema.properties.animation.required).not.toContain('turntable');
    expect(schema.properties.animation.properties.turntable.required).toEqual(['turns']);
    expect(kf.properties.surface.required).toEqual(['heightScale', 'shading']);
    // schema limits for keyframe.surface == display.surface == frame.surface == the parser's
    const ds = schema.properties.display.properties.surface.properties;
    const fs = schema.properties.frame.properties.surface.properties;
    for (const props of [kf.properties.surface.properties, fs]) {
      expect(props.heightScale.minimum).toBe(ds.heightScale.minimum);
      expect([props.shading.minimum, props.shading.maximum]).toEqual([ds.shading.minimum, ds.shading.maximum]);
    }
    expect(fs.cellPx.minimum).toBe(ds.cellPx.minimum);
    expect(schema.properties.frame.properties.surface.required).toEqual(['camera', 'heightScale', 'shading', 'cellPx']);
    // boundary values the schema allows load; just outside is refused
    const sp = 'animation.keyframes.0.surface';
    expect(() => parse(edit(sp, { heightScale: kf.properties.surface.properties.heightScale.minimum, shading: kf.properties.surface.properties.shading.maximum }))).not.toThrow();
    expect(() => parse(edit(sp, { heightScale: -0.01, shading: 0.5 }))).toThrow(MetadataError);
    expect(() => parse(edit(sp, { heightScale: 1, shading: 1.01 }))).toThrow(MetadataError);
    expect(() => parse(edit(sp, { heightScale: 1, shading: -0.01 }))).toThrow(MetadataError);
  });
  it('out-of-range values are refused with a message naming the path', () => {
    const kc = 'animation.keyframes.0.camera';
    const cam = ex().animation.keyframes[0].camera;
    expect(() => parse(edit(`${kc}.distance`, 0))).toThrow(/animation\.keyframes\[0\]\.camera\.distance must be a positive number/);
    expect(() => parse(edit(`${kc}.distance`, -2))).toThrow(/camera\.distance/);
    expect(() => parse(edit(`${kc}.pitch`, '1'))).toThrow(/camera\.pitch must be a finite number/);
    expect(() => parse(edit(`${kc}.yaw`, undefined))).toThrow(/camera\.yaw/);
    expect(() => parse(edit(kc, { ...cam, tx: null }))).toThrow(/camera\.tx/);
    expect(() => parse(edit('animation.keyframes.1.surface.shading', 2))).toThrow(/animation\.keyframes\[1\]\.surface\.shading must be a number in 0\.\.1/);
    expect(() => parse(edit('animation.keyframes.1.surface.heightScale', -1))).toThrow(/surface\.heightScale must be a number ≥ 0/);
    expect(() => parse(edit('animation.keyframes.1.surface.heightScale', undefined))).toThrow(/surface\.heightScale/);
    expect(() => parse(edit('animation.turntable', '1'))).toThrow(/animation\.turntable must be an object/);
    expect(() => parse(edit('animation.turntable.turns', '1'))).toThrow(/animation\.turntable\.turns must be a finite number/);
    expect(() => parse(edit('animation.turntable.turns', undefined))).toThrow(/animation\.turntable\.turns/);
    expect(() => parse(edit('animation.turntable.turns', 0))).not.toThrow(); // 0 = off
    expect(() => parse(edit('animation.turntable.turns', -2.5))).not.toThrow(); // negative = the other way
  });
  it('frame.surface: optional in the schema and the parser, validated when present', () => {
    const fr = { index: 0, coeffs: [{ re: 1, im: 0 }, { re: -1, im: 0 }], view: { cx: 0, cy: 0, pxPerUnit: 270 }, exposure: 1, gamma: 0.6, countScale: 1, fixedMax: 0, surface: { camera: cam3(), heightScale: 0.5, shading: 0.8, cellPx: 2 } };
    expect(parse(edit('frame', fr)).frame!.surface).toEqual(fr.surface);
    expect(() => parse(edit('frame', { ...fr, surface: undefined }))).not.toThrow();
    expect(() => parse(edit('frame', { ...fr, surface: { ...fr.surface, cellPx: 0 } }))).toThrow(/frame\.surface\.cellPx/);
    expect(() => parse(edit('frame', { ...fr, surface: { ...fr.surface, camera: { ...cam3(), distance: 0 } } }))).toThrow(/frame\.surface\.camera\.distance/);
  });
  it('is documented', () => {
    const md = read('settings-format.md');
    for (const word of ['`animation.turntable`', 'Keyframe `camera`', 'Keyframe `surface`', '`frame.surface`', '3d-turntable.settings.json']) expect(md, word).toContain(word);
  });
});

const cam3 = () => ({ yaw: 0.2, pitch: 0.8, distance: 3, tx: 0, tz: 0 });
