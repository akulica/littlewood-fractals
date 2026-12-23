import surfaceSrc from './surface.wgsl?raw';
import { surfaceGrid, viewProjection, type SurfaceParams } from '../core/surface';
import type { DisplayParams } from './engine';
import { cachedCompute, cachedModule, cachedPipeline } from './pipelineCache';

const UNIFORM_BYTES = 128; // = struct Surf in surface.wgsl
const DEPTH_FORMAT: GPUTextureFormat = 'depth24plus';
/** Light from the upper left, a little towards the viewer of the default camera. */
const LIGHT = (() => {
  const v = [-0.45, 0.8, 0.4];
  const l = Math.hypot(v[0], v[1], v[2]);
  return v.map((x) => x / l);
})();

/** What one Surface.encode draws: a width x height histogram (16 bytes per pixel, Engine.histogram) into a
 * targetW x targetH colour target. */
export interface SurfaceDraw {
  hist: GPUBuffer;
  histW: number;
  histH: number;
  target: GPUTextureView;
  targetW: number;
  targetH: number;
  /** display.fixedMax > 0 tone-maps against that MEAN root count per pixel of a mesh cell (the unit of readMax) instead
   * of the densest cell of this draw; the 2D picture's fixedMax is a per-pixel count. rings are not drawn. */
  display: DisplayParams;
  surface: SurfaceParams;
  /** Histogram pixels per mesh cell; default surface.cellPx (exports pass cellPx times their pixel ratio). */
  cellPx?: number;
}

/**
 * 3D mode renderer: averages the histogram into mesh cells (compute), then draws them as a height field whose
 * height is the 2D colour's tone-mapped value (surface.wgsl). Owns its cell buffer, depth texture and uniforms;
 * reads the histogram it is given, so the live view, Save PNG and tests share it.
 */
export class Surface {
  private readonly device: GPUDevice;
  private readonly binPipe: GPUComputePipeline;
  private readonly drawPipe: GPURenderPipeline;
  private readonly uniform: GPUBuffer;
  private readonly maxBuf: GPUBuffer;
  private cells: GPUBuffer | null = null;
  private cellCount = 0;
  private depth: GPUTexture | null = null;
  private binBG: GPUBindGroup | null = null;
  private drawBG: GPUBindGroup | null = null;
  private boundHist: GPUBuffer | null = null;

  constructor(device: GPUDevice, format: GPUTextureFormat) {
    this.device = device;
    const module = cachedModule(device, 'surface', surfaceSrc);
    this.binPipe = cachedCompute(device, module, 'bin');
    this.drawPipe = cachedPipeline(device, `render:surface:${format}`, () =>
      device.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' }, // no culling: the camera may look at either side of a slope
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
      }),
    );
    this.uniform = device.createBuffer({ size: UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.maxBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  }

  /** Mesh size a draw would use (status line, tests). */
  static grid(d: Pick<SurfaceDraw, 'histW' | 'histH' | 'surface' | 'cellPx'>): { gw: number; gh: number } {
    return surfaceGrid(d.histW, d.histH, d.cellPx ?? d.surface.cellPx);
  }

  encode(enc: GPUCommandEncoder, d: SurfaceDraw): void {
    const { gw, gh } = Surface.grid(d);
    this.ensure(d.hist, gw * gh, d.targetW, d.targetH);
    const ab = new ArrayBuffer(UNIFORM_BYTES);
    const f = new Float32Array(ab);
    const u = new Uint32Array(ab);
    f.set(viewProjection(d.surface.camera, d.targetW / d.targetH), 0);
    f.set([...LIGHT, 0], 16);
    u.set([d.histW, d.histH, gw, gh, d.display.colorMode], 20);
    f.set([d.display.exposure, d.display.gamma, d.display.countScale ?? 1, d.surface.heightScale, d.surface.shading, d.histW / d.histH, d.display.fixedMax ?? 0], 25);
    this.device.queue.writeBuffer(this.uniform, 0, ab);
    enc.clearBuffer(this.maxBuf);
    const c = enc.beginComputePass();
    c.setPipeline(this.binPipe);
    c.setBindGroup(0, this.binBG!);
    c.dispatchWorkgroups(Math.ceil(gw / 8), Math.ceil(gh / 8));
    c.end();
    const r = enc.beginRenderPass({
      colorAttachments: [{ view: d.target, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      depthStencilAttachment: { view: this.depth!.createView(), depthLoadOp: 'clear', depthClearValue: 1, depthStoreOp: 'discard' },
    });
    r.setPipeline(this.drawPipe);
    r.setBindGroup(0, this.drawBG!);
    r.draw((gw - 1) * 6, gh - 1);
    r.end();
  }

  /** Largest cell mean (root count per pixel) of the last submitted encode. Tests. */
  async readMax(): Promise<number> {
    const rb = this.device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.maxBuf, 0, rb, 0, 4);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const v = new Float32Array(rb.getMappedRange().slice(0))[0];
    rb.unmap();
    rb.destroy();
    return v;
  }

  destroy(): void {
    this.cells?.destroy();
    this.depth?.destroy();
    this.uniform.destroy();
    this.maxBuf.destroy();
    this.cells = null;
    this.depth = null;
  }

  private ensure(hist: GPUBuffer, cellCount: number, w: number, h: number): void {
    let rebind = hist !== this.boundHist;
    if (!this.cells || cellCount > this.cellCount) {
      this.cells?.destroy();
      this.cells = this.device.createBuffer({ size: cellCount * 16, usage: GPUBufferUsage.STORAGE });
      this.cellCount = cellCount;
      rebind = true;
    }
    if (!this.depth || this.depth.width !== w || this.depth.height !== h) {
      this.depth?.destroy();
      this.depth = this.device.createTexture({ size: [w, h], format: DEPTH_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    }
    if (!rebind) return;
    this.boundHist = hist;
    const bg = (pipe: GPUComputePipeline | GPURenderPipeline, buffers: Record<number, GPUBuffer>) =>
      this.device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: Object.entries(buffers).map(([b, buffer]) => ({ binding: Number(b), resource: { buffer } })),
      });
    this.binBG = bg(this.binPipe, { 0: this.uniform, 1: hist, 2: this.cells, 3: this.maxBuf });
    this.drawBG = bg(this.drawPipe, { 0: this.uniform, 4: this.cells, 5: this.maxBuf });
  }
}
