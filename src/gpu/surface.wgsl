// surface.wgsl — 3D mode: the histogram as a lit height field. bin averages the histogram into mesh cells and finds
// the densest cell; vs places one vertex per cell at the height of the 2D colour's tone-mapped value (display.wgsl
// tone(), applied to the cell's mean count per pixel), coloured exactly like the 2D picture; fs adds lighting.

struct Surf {          // 128 bytes, written by Surface.encode (src/gpu/surface.ts)
  mvp: mat4x4f,        // world -> clip
  light: vec4f,        // xyz: unit direction towards the light
  histW: u32,
  histH: u32,
  gridW: u32,          // vertices across (>= 2)
  gridH: u32,
  colorMode: u32,      // as display.wgsl: 0 inferno density, 1 average hue
  exposure: f32,
  gamma: f32,
  countScale: f32,
  heightScale: f32,    // world height of t = 1
  shading: f32,        // 0 unlit .. 1 fully lit
  aspect: f32,         // histW / histH: the plane spans x in [-aspect, aspect], z in [-1, 1]
  fixedMax: f32,       // > 0: tone-map against this mean count per pixel instead of the densest cell (locked animations)
};

@group(0) @binding(0) var<uniform> S: Surf;
@group(0) @binding(1) var<storage, read> hist: array<u32>;           // 4 u32 per pixel: count, r, g, b
@group(0) @binding(2) var<storage, read_write> cellsOut: array<vec4f>; // bin only
@group(0) @binding(3) var<storage, read_write> maxOut: atomic<u32>;   // bin only: f32 bits of the largest mean
@group(0) @binding(4) var<storage, read> cells: array<vec4f>;          // vs: mean count per px, average colour
@group(0) @binding(5) var<storage, read> maxIn: u32;                   // vs (same buffer as maxOut)

// Cell (i, j) covers histogram pixels [floor(i W / gw), floor((i+1) W / gw)) across, likewise down: every pixel
// belongs to exactly one cell, so any cell size averages the same roots.
@compute @workgroup_size(8, 8)
fn bin(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= S.gridW || g.y >= S.gridH) { return; }
  let x0 = (g.x * S.histW) / S.gridW;
  let x1 = max(((g.x + 1u) * S.histW) / S.gridW, x0 + 1u);
  let y0 = (g.y * S.histH) / S.gridH;
  let y1 = max(((g.y + 1u) * S.histH) / S.gridH, y0 + 1u);
  var c = 0.0;
  var rgb = vec3f(0.0);
  for (var y = y0; y < min(y1, S.histH); y++) {
    for (var x = x0; x < min(x1, S.histW); x++) {
      let i = (y * S.histW + x) * 4u;
      c += f32(hist[i]);
      rgb += vec3f(f32(hist[i + 1u]), f32(hist[i + 2u]), f32(hist[i + 3u]));
    }
  }
  let mean = c / f32((x1 - x0) * (y1 - y0));
  let avg = select(vec3f(0.0), rgb / (63.0 * c), c > 0.0);  // display.wgsl's hue average
  cellsOut[g.y * S.gridW + g.x] = vec4f(mean, avg);
  atomicMax(&maxOut, bitcast<u32>(mean));  // non-negative f32 bits order like the values
}

// display.wgsl tone(): the 2D colour's normalised log density.
fn toneT(c: f32) -> f32 {
  if (c <= 0.0) { return 0.0; }
  let m = select(max(bitcast<f32>(maxIn), 1e-30), S.fixedMax, S.fixedMax > 0.0);
  return clamp(pow(log(1.0 + c * S.countScale) / log(1.0 + m * S.countScale), S.gamma) * S.exposure, 0.0, 1.0);
}

fn heightAt(i: i32, j: i32) -> f32 {
  let ii = u32(clamp(i, 0, i32(S.gridW) - 1));
  let jj = u32(clamp(j, 0, i32(S.gridH) - 1));
  return toneT(cells[jj * S.gridW + ii].x) * S.heightScale;
}

// Polynomial fit of matplotlib's inferno (same as display.wgsl).
fn inferno(t: f32) -> vec3f {
  let c0 = vec3f(0.0002189403691192265, 0.001651004631001012, -0.01948089843709184);
  let c1 = vec3f(0.1065134194856116, 0.5639564367884091, 3.932712388889277);
  let c2 = vec3f(11.60249308247187, -3.972853965665698, -15.9423941062914);
  let c3 = vec3f(-41.70399613139459, 17.43639888205313, 44.35414519872813);
  let c4 = vec3f(77.162935699427, -33.40235894210092, -81.80730925738993);
  let c5 = vec3f(-71.31942824499214, 32.62606426397723, 73.20951985803202);
  let c6 = vec3f(25.13112622477341, -12.24266895238567, -23.07032500287172);
  return clamp(c0 + t * (c1 + t * (c2 + t * (c3 + t * (c4 + t * (c5 + t * c6))))), vec3f(0.0), vec3f(1.0));
}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) color: vec3f,
  @location(1) normal: vec3f,
};

// Instance = quad row j, vertex = 6 per quad across. No vertex or index buffers: everything comes from `cells`.
@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) row: u32) -> VOut {
  let quad = vi / 6u;
  let corner = vi % 6u;  // two triangles: (0,0) (1,0) (0,1) / (0,1) (1,0) (1,1)
  let dx = select(0u, 1u, corner == 1u || corner == 4u || corner == 5u);
  let dy = select(0u, 1u, corner == 2u || corner == 3u || corner == 5u);
  let i = quad + dx;
  let j = row + dy;
  let cell = cells[j * S.gridW + i];
  let t = toneT(cell.x);
  let h = t * S.heightScale;
  let x = ((f32(i) + 0.5) / f32(S.gridW) * 2.0 - 1.0) * S.aspect;
  let z = (f32(j) + 0.5) / f32(S.gridH) * 2.0 - 1.0;
  // Central differences of the height field, in world units.
  let sx = 2.0 * S.aspect / f32(S.gridW);
  let sz = 2.0 / f32(S.gridH);
  let ii = i32(i);
  let jj = i32(j);
  let hx = (heightAt(ii + 1, jj) - heightAt(ii - 1, jj)) / (2.0 * sx);
  let hz = (heightAt(ii, jj + 1) - heightAt(ii, jj - 1)) / (2.0 * sz);
  var o: VOut;
  o.pos = S.mvp * vec4f(x, h, z, 1.0);
  o.color = select(inferno(t), cell.yzw * t, S.colorMode == 1u);
  if (t == 0.0) { o.color = vec3f(0.0); }  // 2D: empty pixels are black
  o.normal = vec3f(-hx, 1.0, -hz);
  return o;
}

@fragment
fn fs(v: VOut) -> @location(0) vec4f {
  let n = normalize(v.normal);
  let diffuse = max(dot(n, S.light.xyz), 0.0);
  let lit = v.color * (0.3 + 0.95 * diffuse);
  return vec4f(clamp(mix(v.color, lit, S.shading), vec3f(0.0), vec3f(1.0)), 1.0);
}
