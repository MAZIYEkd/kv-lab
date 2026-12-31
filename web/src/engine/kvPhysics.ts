// Exact TypeScript mirror of kv_lab/specs.py and kv_lab/physics.py

export type AttentionType = 'mha' | 'gqa' | 'mqa' | 'mla';
export type Precision = 'bf16' | 'fp8' | 'int8' | 'int4';
export type BottleneckType = 'COMPUTE_BOUND' | 'MEMORY_BOUND';

export const GIB_BYTES = 1024 ** 3;
export const RUNTIME_OVERHEAD_BYTES = 1.0 * GIB_BYTES;
export const PREFILL_CHUNK_CAP = 2048;

export const PRECISION_BYTES: Record<Precision, number> = {
  bf16: 2.0,
  fp8: 1.0,
  int8: 1.0,
  int4: 0.5,
};

export interface ModelSpec {
  id: string;
  name: string;
  family: string;
  paramsB: number;
  activeParamsB: number;
  nLayers: number;
  dModel: number;
  nQHeads: number;
  nKvHeads: number;
  headDim: number;
  dFf: number;
  vocabSize: number;
  maxContext: number;
  attentionType: AttentionType;
  isMoe: boolean;
  nRoutedExperts: number;
  nActiveExperts: number;
  kvLoraRank: number;
  qkRopeHeadDim: number;
  sourceNote: string;
}

export interface GPUSpec {
  id: string;
  name: string;
  vendor: string;
  memoryType: string;
  vramGib: number;
  memBandwidthGbps: number;
  peakBf16Tflops: number;
  peakFp8Tflops: number;
  peakInt8Tops: number;
  nativeFp8: boolean;
  tdpWatts: number;
  hourlyCostUsd: number;
  interconnect: string;
  sourceNote: string;
}

export const MODEL_SPECS: ModelSpec[] = [
  {
    id: 'llama-3.1-8b',
    name: 'Llama 3.1 8B',
    family: 'Llama 3.1',
    paramsB: 8.03,
    activeParamsB: 8.03,
    nLayers: 32,
    dModel: 4096,
    nQHeads: 32,
    nKvHeads: 8,
    headDim: 128,
    dFf: 14336,
    vocabSize: 128256,
    maxContext: 131072,
    attentionType: 'gqa',
    isMoe: false,
    nRoutedExperts: 0,
    nActiveExperts: 0,
    kvLoraRank: 0,
    qkRopeHeadDim: 0,
    sourceNote: 'Meta Llama 3.1 config.json (GQA 4:1, RoPE 128k)',
  },
  {
    id: 'llama-3.1-70b',
    name: 'Llama 3.1 70B',
    family: 'Llama 3.1',
    paramsB: 70.6,
    activeParamsB: 70.6,
    nLayers: 80,
    dModel: 8192,
    nQHeads: 64,
    nKvHeads: 8,
    headDim: 128,
    dFf: 28672,
    vocabSize: 128256,
    maxContext: 131072,
    attentionType: 'gqa',
    isMoe: false,
    nRoutedExperts: 0,
    nActiveExperts: 0,
    kvLoraRank: 0,
    qkRopeHeadDim: 0,
    sourceNote: 'Meta Llama 3.1 70B config.json (GQA 8:1)',
  },
  {
    id: 'llama-3.3-70b',
    name: 'Llama 3.3 70B',
    family: 'Llama 3.3',
    paramsB: 70.6,
    activeParamsB: 70.6,
    nLayers: 80,
    dModel: 8192,
    nQHeads: 64,
    nKvHeads: 8,
    headDim: 128,
    dFf: 28672,
    vocabSize: 128256,
    maxContext: 131072,
    attentionType: 'gqa',
    isMoe: false,
    nRoutedExperts: 0,
    nActiveExperts: 0,
    kvLoraRank: 0,
    qkRopeHeadDim: 0,
    sourceNote: 'Meta Llama 3.3 70B (same arch as Llama 3.1 70B, GQA 8:1)',
  },
  {
    id: 'qwen-2.5-7b',
    name: 'Qwen 2.5 7B',
    family: 'Qwen 2.5',
    paramsB: 7.62,
    activeParamsB: 7.62,
    nLayers: 28,
    dModel: 3584,
    nQHeads: 28,
    nKvHeads: 4,
    headDim: 128,
    dFf: 18944,
    vocabSize: 152064,
    maxContext: 131072,
    attentionType: 'gqa',
    isMoe: false,
    nRoutedExperts: 0,
    nActiveExperts: 0,
    kvLoraRank: 0,
    qkRopeHeadDim: 0,
    sourceNote: 'Alibaba Qwen2.5-7B config.json (GQA 7:1)',
  },
  {
    id: 'qwen-2.5-32b',
    name: 'Qwen 2.5 32B',
    family: 'Qwen 2.5',
    paramsB: 32.76,
    activeParamsB: 32.76,
    nLayers: 64,
    dModel: 5120,
    nQHeads: 40,
    nKvHeads: 8,
    headDim: 128,
    dFf: 27648,
    vocabSize: 152064,
    maxContext: 131072,
    attentionType: 'gqa',
    isMoe: false,
    nRoutedExperts: 0,
    nActiveExperts: 0,
    kvLoraRank: 0,
    qkRopeHeadDim: 0,
    sourceNote: 'Alibaba Qwen2.5-32B config.json (GQA 5:1)',
  },
  {
    id: 'qwen-2.5-72b',
    name: 'Qwen 2.5 72B',
    family: 'Qwen 2.5',
    paramsB: 72.7,
    activeParamsB: 72.7,
    nLayers: 80,
    dModel: 8192,
    nQHeads: 64,
    nKvHeads: 8,
    headDim: 128,
    dFf: 29568,
    vocabSize: 152064,
    maxContext: 131072,
    attentionType: 'gqa',
    isMoe: false,
    nRoutedExperts: 0,
    nActiveExperts: 0,
    kvLoraRank: 0,
    qkRopeHeadDim: 0,
    sourceNote: 'Alibaba Qwen2.5-72B config.json (GQA 8:1)',
  },
  {
    id: 'gemma-2-9b',
    name: 'Gemma 2 9B',
    family: 'Gemma 2',
    paramsB: 9.24,
    activeParamsB: 9.24,
    nLayers: 42,
    dModel: 3584,
    nQHeads: 16,
    nKvHeads: 8,
    headDim: 256,
    dFf: 14336,
    vocabSize: 256000,
    maxContext: 8192,
    attentionType: 'gqa',
    isMoe: false,
    nRoutedExperts: 0,
    nActiveExperts: 0,
    kvLoraRank: 0,
    qkRopeHeadDim: 0,
    sourceNote: 'Google Gemma 2 9B (GQA 2:1, head_dim=256). Full-attention upper bound; model alternates 4096-tok sliding window.',
  },
  {
    id: 'gemma-2-27b',
    name: 'Gemma 2 27B',
    family: 'Gemma 2',
    paramsB: 27.2,
    activeParamsB: 27.2,
    nLayers: 46,
    dModel: 4608,
    nQHeads: 32,
    nKvHeads: 16,
    headDim: 128,
    dFf: 36864,
    vocabSize: 256000,
    maxContext: 8192,
    attentionType: 'gqa',
    isMoe: false,
    nRoutedExperts: 0,
    nActiveExperts: 0,
    kvLoraRank: 0,
    qkRopeHeadDim: 0,
    sourceNote: 'Google Gemma 2 27B (GQA 2:1). Full-attention upper bound; model alternates 4096-tok sliding window.',
  },
  {
    id: 'deepseek-v3-mla',
    name: 'DeepSeek-V3 (MLA)',
    family: 'DeepSeek-V3',
    paramsB: 671.0,
    activeParamsB: 37.0,
    nLayers: 61,
    dModel: 7168,
    nQHeads: 128,
    nKvHeads: 128,
    headDim: 128,
    dFf: 18432,
    vocabSize: 129280,
    maxContext: 163840,
    attentionType: 'mla',
    isMoe: true,
    nRoutedExperts: 256,
    nActiveExperts: 8,
    kvLoraRank: 512,
    qkRopeHeadDim: 64,
    sourceNote: 'DeepSeek-V3: 671B MoE (37B active, 8/256 experts). MLA caches 512 + 64 = 576 elems/layer/tok.',
  },
];

export const GPU_SPECS: GPUSpec[] = [
  {
    id: 'h100-sxm-80gb',
    name: 'H100 SXM 80GB',
    vendor: 'NVIDIA',
    memoryType: 'HBM3',
    vramGib: 80.0,
    memBandwidthGbps: 3350.0,
    peakBf16Tflops: 989.0,
    peakFp8Tflops: 1979.0,
    peakInt8Tops: 1979.0,
    nativeFp8: true,
    tdpWatts: 700,
    hourlyCostUsd: 3.0,
    interconnect: 'NVLink 900 GB/s',
    sourceNote: 'NVIDIA H100 SXM5 datasheet (dense Tensor Core, no 2:4 sparsity)',
  },
  {
    id: 'a100-sxm-80gb',
    name: 'A100 SXM 80GB',
    vendor: 'NVIDIA',
    memoryType: 'HBM2e',
    vramGib: 80.0,
    memBandwidthGbps: 2039.0,
    peakBf16Tflops: 312.0,
    peakFp8Tflops: 312.0,
    peakInt8Tops: 624.0,
    nativeFp8: false,
    tdpWatts: 400,
    hourlyCostUsd: 1.6,
    interconnect: 'NVLink 600 GB/s',
    sourceNote: 'NVIDIA A100 SXM4 datasheet (no native FP8; falls back to BF16/FP16)',
  },
  {
    id: 'l40s-48gb',
    name: 'L40S 48GB',
    vendor: 'NVIDIA',
    memoryType: 'GDDR6 ECC',
    vramGib: 48.0,
    memBandwidthGbps: 864.0,
    peakBf16Tflops: 362.05,
    peakFp8Tflops: 733.0,
    peakInt8Tops: 733.0,
    nativeFp8: true,
    tdpWatts: 350,
    hourlyCostUsd: 1.14,
    interconnect: 'PCIe Gen4 x16',
    sourceNote: 'NVIDIA L40S datasheet (dense Tensor Core, no NVLink)',
  },
  {
    id: 'l4-24gb',
    name: 'L4 24GB',
    vendor: 'NVIDIA',
    memoryType: 'GDDR6',
    vramGib: 24.0,
    memBandwidthGbps: 300.0,
    peakBf16Tflops: 121.0,
    peakFp8Tflops: 242.0,
    peakInt8Tops: 242.0,
    nativeFp8: true,
    tdpWatts: 72,
    hourlyCostUsd: 0.45,
    interconnect: 'PCIe Gen4 x16',
    sourceNote: 'NVIDIA L4 datasheet (dense Tensor Core, 72W low-profile)',
  },
  {
    id: 'rtx-4090-24gb',
    name: 'RTX 4090 24GB',
    vendor: 'NVIDIA',
    memoryType: 'GDDR6X',
    vramGib: 24.0,
    memBandwidthGbps: 1008.0,
    peakBf16Tflops: 165.2,
    peakFp8Tflops: 330.3,
    peakInt8Tops: 660.6,
    nativeFp8: true,
    tdpWatts: 450,
    hourlyCostUsd: 0.4,
    interconnect: 'PCIe Gen4 x16',
    sourceNote: 'NVIDIA Ada Lovelace whitepaper (FP32-accum dense Tensor Core)',
  },
  {
    id: 'm4-max-128gb',
    name: 'M4 Max 128GB',
    vendor: 'Apple',
    memoryType: 'LPDDR5X Unified',
    vramGib: 128.0,
    memBandwidthGbps: 546.0,
    peakBf16Tflops: 36.0,
    peakFp8Tflops: 36.0,
    peakInt8Tops: 72.0,
    nativeFp8: false,
    tdpWatts: 100,
    hourlyCostUsd: 0.25,
    interconnect: 'Unified SoC Fabric',
    sourceNote: 'Apple M4 Max 40-core GPU (546 GB/s). macOS default wired limit ~75% of RAM.',
  },
];

export interface CalculationConfig {
  modelId: string;
  gpuId: string;
  tp: number;
  contextLength: number;
  batchSize: number;
  weightPrecision: Precision;
  kvPrecision: Precision;
  int4GroupSize: number;
  mfu: number;
  bwUtil: number;
  hourlyCostUsd: number;
}

export interface CalculationResult {
  model: ModelSpec;
  gpu: GPUSpec;
  weightBytesPerParam: number;
  kvBytesPerElem: number;
  kvBytesPerTokenTotal: number;
  kvBytesPerTokenMhaBaseline: number;
  kvCompressionVsMha: number;
  kvReplicationFactor: number;
  vramPerGpuGib: number;
  weightGibPerGpu: number;
  kvGibPerGpu: number;
  overheadGibPerGpu: number;
  usedGibPerGpu: number;
  freeGibPerGpu: number;
  utilizationPct: number;
  isOom: boolean;
  maxBatchSize: number;
  maxContextLength: number;
  peakTflopsPerGpu: number;
  effTflopsTotal: number;
  memBwGbpsPerGpu: number;
  effBwGbpsTotal: number;
  nominalRidgePoint: number;
  effectiveRidgePoint: number;
  prefillFlops: number;
  prefillBytes: number;
  prefillAi: number;
  prefillBottleneck: BottleneckType;
  ttftMs: number;
  decodeFlopsPerStep: number;
  decodeBytesPerStep: number;
  decodeAi: number;
  decodeBottleneck: BottleneckType;
  tpotMs: number;
  tokensPerSec: number;
  activeWeightFraction: number;
  costPer1mTokensUsd: number;
}

export function getModel(id: string): ModelSpec {
  return MODEL_SPECS.find((m) => m.id === id) ?? MODEL_SPECS[1];
}

export function getGpu(id: string): GPUSpec {
  return GPU_SPECS.find((g) => g.id === id) ?? GPU_SPECS[0];
}

export function effectiveBytesPerElem(precision: Precision, int4GroupSize = 128): number {
  if (precision === 'int4') {
    return 0.5 + 2.0 / Math.max(1, int4GroupSize);
  }
  return PRECISION_BYTES[precision];
}

export function kvBytesPerToken(
  model: ModelSpec,
  kvPrecision: Precision,
  int4GroupSize = 128
): number {
  const b = effectiveBytesPerElem(kvPrecision, int4GroupSize);
  if (model.attentionType === 'mla') {
    return (model.kvLoraRank + model.qkRopeHeadDim) * model.nLayers * b;
  }
  return 2 * model.nLayers * model.nKvHeads * model.headDim * b;
}

export function mhaBaselineKvBytesPerToken(
  model: ModelSpec,
  kvPrecision: Precision,
  int4GroupSize = 128
): number {
  const b = effectiveBytesPerElem(kvPrecision, int4GroupSize);
  return 2 * model.nLayers * model.nQHeads * model.headDim * b;
}

function kvShardingInfo(model: ModelSpec, tp: number): [number, number] {
  if (model.attentionType === 'mla') {
    return [1, tp];
  }
  const effectiveShards = Math.min(tp, model.nKvHeads);
  const replicationFactor = Math.max(1, Math.ceil(tp / model.nKvHeads));
  return [effectiveShards, replicationFactor];
}

function activationOverheadBytesPerGpu(
  model: ModelSpec,
  tp: number,
  batchSize: number,
  contextLength: number
): number {
  const activeTokens = Math.min(Math.max(1, contextLength), PREFILL_CHUNK_CAP);
  const actBytes = Math.min(
    (batchSize * activeTokens * model.dModel * 2 * 8) / tp,
    8.0 * GIB_BYTES
  );
  return RUNTIME_OVERHEAD_BYTES + actBytes;
}

function activeExpertFraction(model: ModelSpec, batchSize: number): number {
  if (!model.isMoe || model.nRoutedExperts <= 0) return 1.0;
  const pSingle = model.nActiveExperts / model.nRoutedExperts;
  if (pSingle >= 1.0) return 1.0;
  // activeParamsB already contains the experts of one token, so split the two published sizes:
  // params = alwaysRead + routed, activeParams = alwaysRead + routed * K/E
  const routedFraction = (1.0 - model.activeParamsB / model.paramsB) / (1.0 - pSingle);
  return 1.0 - routedFraction * Math.pow(1.0 - pSingle, Math.max(1, batchSize));
}

export function peakComputeTflops(gpu: GPUSpec, weightPrecision: Precision): number {
  if (weightPrecision === 'fp8') return gpu.peakFp8Tflops;
  if (weightPrecision === 'int8') return gpu.peakInt8Tops;
  return gpu.peakBf16Tflops;
}

function maxBatchForVram(
  model: ModelSpec,
  gpu: GPUSpec,
  tp: number,
  contextLength: number,
  weightBytesGpu: number,
  kvPerTokGpu: number
): number {
  const capacity = gpu.vramGib * GIB_BYTES;
  const available = capacity - weightBytesGpu;
  if (available <= RUNTIME_OVERHEAD_BYTES || contextLength <= 0 || kvPerTokGpu <= 0) return 0;
  const perSeqKv = contextLength * kvPerTokGpu;
  let rough = Math.min(100_000, Math.floor((available - RUNTIME_OVERHEAD_BYTES) / perSeqKv));
  while (rough > 0) {
    const ovh = activationOverheadBytesPerGpu(model, tp, rough, contextLength);
    if (weightBytesGpu + rough * perSeqKv + ovh <= capacity) return rough;
    rough -= 1;
  }
  return 0;
}

function maxContextForVram(
  model: ModelSpec,
  gpu: GPUSpec,
  tp: number,
  batchSize: number,
  weightBytesGpu: number,
  kvPerTokGpu: number
): number {
  const capacity = gpu.vramGib * GIB_BYTES;
  if (batchSize <= 0 || kvPerTokGpu <= 0) return 0;
  const ovhFull = activationOverheadBytesPerGpu(model, tp, batchSize, PREFILL_CHUNK_CAP);
  const rem = capacity - weightBytesGpu - ovhFull;
  if (rem <= 0) {
    const ovhTiny = activationOverheadBytesPerGpu(model, tp, batchSize, 1);
    const remTiny = capacity - weightBytesGpu - ovhTiny;
    if (remTiny <= 0) return 0;
    return Math.floor(Math.min(PREFILL_CHUNK_CAP, remTiny / (batchSize * kvPerTokGpu)));
  }
  return Math.floor(rem / (batchSize * kvPerTokGpu));
}

export function calculate(config: CalculationConfig): CalculationResult {
  const model = getModel(config.modelId);
  const gpu = getGpu(config.gpuId);

  const wBpp = effectiveBytesPerElem(config.weightPrecision, config.int4GroupSize);
  const kvBpe = effectiveBytesPerElem(config.kvPrecision, config.int4GroupSize);

  const wTotal = model.paramsB * 1e9 * wBpp;
  const wPerGpu = wTotal / config.tp;

  const kvPerTokTotal = kvBytesPerToken(model, config.kvPrecision, config.int4GroupSize);
  const kvPerTokMha = mhaBaselineKvBytesPerToken(model, config.kvPrecision, config.int4GroupSize);
  const kvCompression = kvPerTokMha / kvPerTokTotal;

  const [effShards, kvRepFactor] = kvShardingInfo(model, config.tp);
  const kvPerTokGpu = kvPerTokTotal / effShards;

  const kvTotal = kvPerTokTotal * config.contextLength * config.batchSize;
  const kvPerGpu = kvPerTokGpu * config.contextLength * config.batchSize;
  const ovhPerGpu = activationOverheadBytesPerGpu(
    model,
    config.tp,
    config.batchSize,
    config.contextLength
  );

  const vramCapBytes = gpu.vramGib * GIB_BYTES;
  const usedPerGpu = wPerGpu + kvPerGpu + ovhPerGpu;
  const freePerGpu = vramCapBytes - usedPerGpu;
  const isOom = usedPerGpu > vramCapBytes;
  const utilPct = (usedPerGpu / vramCapBytes) * 100.0;

  const maxBatchSize = maxBatchForVram(model, gpu, config.tp, config.contextLength, wPerGpu, kvPerTokGpu);
  const maxContextLength = maxContextForVram(model, gpu, config.tp, config.batchSize, wPerGpu, kvPerTokGpu);

  const peakTflopsGpu = peakComputeTflops(gpu, config.weightPrecision);
  const peakFlopsTotal = peakTflopsGpu * 1e12 * config.tp;
  const effFlopsTotal = peakFlopsTotal * config.mfu;

  const bwBpsTotal = gpu.memBandwidthGbps * 1e9 * config.tp;
  const effBwBpsTotal = bwBpsTotal * config.bwUtil;

  const nominalRidge = peakFlopsTotal / bwBpsTotal;
  const effectiveRidge = effFlopsTotal / effBwBpsTotal;

  const attnDim = model.nQHeads * model.headDim;
  const linearFlopsPerTok = 2.0 * model.activeParamsB * 1e9;

  const prefillTokens = config.batchSize * config.contextLength;
  const prefillFlops =
    prefillTokens * (linearFlopsPerTok + 2.0 * model.nLayers * attnDim * config.contextLength);
  const prefillBytes = wTotal + prefillTokens * kvPerTokTotal;
  const prefillAi = prefillFlops / prefillBytes;
  const prefillBottleneck: BottleneckType =
    prefillAi >= effectiveRidge ? 'COMPUTE_BOUND' : 'MEMORY_BOUND';
  const ttftS = Math.max(prefillFlops / effFlopsTotal, prefillBytes / effBwBpsTotal);

  const actFrac = activeExpertFraction(model, config.batchSize);
  const decodeWeightBytes = wTotal * actFrac;
  const decodeFlops =
    config.batchSize * (linearFlopsPerTok + 4.0 * model.nLayers * attnDim * config.contextLength);
  const decodeBytes = decodeWeightBytes + kvTotal;
  const decodeAi = decodeFlops / decodeBytes;
  const decodeBottleneck: BottleneckType =
    decodeAi >= effectiveRidge ? 'COMPUTE_BOUND' : 'MEMORY_BOUND';
  const tpotS = Math.max(decodeFlops / effFlopsTotal, decodeBytes / effBwBpsTotal);
  const tokensPerSec = config.batchSize / tpotS;

  const clusterCostPerSec = (config.hourlyCostUsd * config.tp) / 3600.0;
  const costPer1m = tokensPerSec > 0 ? (clusterCostPerSec / tokensPerSec) * 1e6 : 0;

  return {
    model,
    gpu,
    weightBytesPerParam: wBpp,
    kvBytesPerElem: kvBpe,
    kvBytesPerTokenTotal: kvPerTokTotal,
    kvBytesPerTokenMhaBaseline: kvPerTokMha,
    kvCompressionVsMha: kvCompression,
    kvReplicationFactor: kvRepFactor,
    vramPerGpuGib: gpu.vramGib,
    weightGibPerGpu: wPerGpu / GIB_BYTES,
    kvGibPerGpu: kvPerGpu / GIB_BYTES,
    overheadGibPerGpu: ovhPerGpu / GIB_BYTES,
    usedGibPerGpu: usedPerGpu / GIB_BYTES,
    freeGibPerGpu: freePerGpu / GIB_BYTES,
    utilizationPct: utilPct,
    isOom,
    maxBatchSize,
    maxContextLength,
    peakTflopsPerGpu: peakTflopsGpu,
    effTflopsTotal: effFlopsTotal / 1e12,
    memBwGbpsPerGpu: gpu.memBandwidthGbps,
    effBwGbpsTotal: effBwBpsTotal / 1e9,
    nominalRidgePoint: nominalRidge,
    effectiveRidgePoint: effectiveRidge,
    prefillFlops,
    prefillBytes,
    prefillAi,
    prefillBottleneck,
    ttftMs: ttftS * 1000.0,
    decodeFlopsPerStep: decodeFlops,
    decodeBytesPerStep: decodeBytes,
    decodeAi,
    decodeBottleneck,
    tpotMs: tpotS * 1000.0,
    tokensPerSec,
    activeWeightFraction: actFrac,
    costPer1mTokensUsd: costPer1m,
  };
}

export function formatBytes(n: number): string {
  if (n >= 1024 ** 2) return `${(n / 1024 ** 2).toFixed(2)} MiB`;
  if (n >= 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${Math.round(n)} B`;
}

export function buildCliCommand(cfg: CalculationConfig): string {
  const parts = [
    'python -m kv_lab calc',
    `--model ${cfg.modelId}`,
    `--gpu ${cfg.gpuId}`,
    `--tp ${cfg.tp}`,
    `--ctx ${cfg.contextLength}`,
    `--batch ${cfg.batchSize}`,
    `--quant ${cfg.weightPrecision}`,
  ];
  if (cfg.kvPrecision !== cfg.weightPrecision) {
    parts.push(`--kv-quant ${cfg.kvPrecision}`);
  }
  if (Math.abs(cfg.mfu - 0.55) > 0.001) parts.push(`--mfu ${cfg.mfu.toFixed(2)}`);
  if (Math.abs(cfg.bwUtil - 0.7) > 0.001) parts.push(`--bw-util ${cfg.bwUtil.toFixed(2)}`);
  return parts.join(' ');
}
