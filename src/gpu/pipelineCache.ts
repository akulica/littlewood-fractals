/**
 * Pipeline cache per GPUDevice, shared by Engine and Surface. Compiling the pipelines costs ~120 ms per Engine on the
 * PC (RX 9060 XT) and Dawn does not dedupe them, so every export used to pay it again. Modules are keyed by label +
 * WGSL source, compute pipelines by module object + entry point, render pipelines by an explicit key: identical inputs
 * give the same compiled pipeline, so output is bit-identical. Held in WeakMaps: a lost/destroyed device drops its
 * entries.
 */
const moduleCache = new WeakMap<GPUDevice, Map<string, GPUShaderModule>>();
const computeCache = new WeakMap<GPUShaderModule, Map<string, GPUComputePipeline>>();
const renderCache = new WeakMap<GPUDevice, Map<string, GPURenderPipeline>>();

export function cachedModule(device: GPUDevice, label: string, code: string): GPUShaderModule {
  let m = moduleCache.get(device);
  if (!m) moduleCache.set(device, (m = new Map()));
  const key = `${label}:${code}`;
  let mod = m.get(key);
  if (!mod) m.set(key, (mod = device.createShaderModule({ label, code })));
  return mod;
}

export function cachedCompute(device: GPUDevice, module: GPUShaderModule, entryPoint: string): GPUComputePipeline {
  let m = computeCache.get(module);
  if (!m) computeCache.set(module, (m = new Map()));
  let pipe = m.get(entryPoint);
  if (!pipe) m.set(entryPoint, (pipe = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } })));
  return pipe;
}

export function cachedPipeline(device: GPUDevice, key: string, make: () => GPURenderPipeline): GPURenderPipeline {
  let m = renderCache.get(device);
  if (!m) renderCache.set(device, (m = new Map()));
  let pipe = m.get(key);
  if (!pipe) m.set(key, (pipe = make()));
  return pipe;
}
