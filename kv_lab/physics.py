"""Analytical Transformer inference physics: exact memory sizes, roofline latency estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from kv_lab.specs import GPUSpec, ModelSpec, Precision, get_gpu, get_model

GIB_BYTES = 1024 ** 3
MIB_BYTES = 1024 ** 2
RUNTIME_OVERHEAD_BYTES = int(1.0 * GIB_BYTES)  # CUDA context, cuBLAS & graph buffers
PREFILL_CHUNK_CAP = 2048  # Typical chunked-prefill activation window

PRECISION_BYTES: dict[Precision, float] = {
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}

BottleneckType = Literal["COMPUTE_BOUND", "MEMORY_BOUND"]


@dataclass(frozen=True)
class CalculationConfig:
    model_id: str = "llama-3.1-70b"
    gpu_id: str = "h100-sxm-80gb"
    tp: int = 2
    context_length: int = 8192
    batch_size: int = 8
    weight_precision: Precision = "fp8"
    kv_precision: Precision = "fp8"
    int4_group_size: int = 128
    mfu: float = 0.55
    bw_util: float = 0.70
    hourly_cost_usd: float | None = None


@dataclass(frozen=True)
class CalculationResult:
    # Inputs echoed for serialization
    model_id: str
    model_name: str
    gpu_id: str
    gpu_name: str
    tp: int
    context_length: int
    batch_size: int
    weight_precision: Precision
    kv_precision: Precision
    int4_group_size: int
    mfu: float
    bw_util: float
    hourly_cost_usd: float

    # Effective storage per element
    weight_bytes_per_param: float
    kv_bytes_per_elem: float

    # KV cache geometry
    kv_bytes_per_token_total: float
    kv_bytes_per_token_mha_baseline: float
    kv_compression_vs_mha: float
    kv_replication_factor: int

    # Memory breakdown (per GPU, bytes & GiB)
    vram_per_gpu_gib: float
    weight_bytes_total: float
    weight_bytes_per_gpu: float
    kv_bytes_total: float
    kv_bytes_per_gpu: float
    overhead_bytes_per_gpu: float
    used_bytes_per_gpu: float
    free_bytes_per_gpu: float
    weight_gib_per_gpu: float
    kv_gib_per_gpu: float
    overhead_gib_per_gpu: float
    used_gib_per_gpu: float
    free_gib_per_gpu: float
    utilization_pct: float
    is_oom: bool
    max_batch_size: int
    max_context_length: int

    # Roofline & performance
    peak_tflops_per_gpu: float
    eff_tflops_total: float
    mem_bw_gbps_per_gpu: float
    eff_bw_gbps_total: float
    nominal_ridge_point: float
    effective_ridge_point: float

    prefill_flops: float
    prefill_bytes: float
    prefill_ai: float
    prefill_bottleneck: BottleneckType
    ttft_ms: float

    decode_flops_per_step: float
    decode_bytes_per_step: float
    decode_ai: float
    decode_bottleneck: BottleneckType
    tpot_ms: float
    tokens_per_sec: float
    active_weight_fraction: float

    # Economics
    cost_per_1m_tokens_usd: float

    def to_dict(self) -> dict:
        return asdict(self)


def effective_bytes_per_elem(precision: Precision, int4_group_size: int = 128) -> float:
    """Return effective storage bytes per element, including INT4 group scales.

    For INT4 symmetric group-wise quantization (e.g., AWQ/GPTQ scale-only),
    each group stores one FP16 (2-byte) scale factor: 0.5 + 2 / group_size.
    At group_size=128 this is 0.515625 bytes/param (4.125 bits/param).
    """
    if precision not in PRECISION_BYTES:
        raise ValueError(f"Unsupported precision: {precision}")
    if precision == "int4":
        if int4_group_size <= 0:
            raise ValueError("int4_group_size must be positive")
        return 0.5 + (2.0 / int4_group_size)
    return PRECISION_BYTES[precision]


def weight_bytes_total(
    model: ModelSpec,
    precision: Precision,
    int4_group_size: int = 128,
) -> float:
    return model.params_b * 1e9 * effective_bytes_per_elem(precision, int4_group_size)


def kv_bytes_per_token(
    model: ModelSpec,
    kv_precision: Precision,
    int4_group_size: int = 128,
) -> float:
    """Exact KV-cache bytes per token across all layers of the model."""
    elem_bytes = effective_bytes_per_elem(kv_precision, int4_group_size)
    if model.attention_type == "mla":
        # DeepSeek MLA caches the compressed latent + decoupled RoPE key per layer
        return float((model.kv_lora_rank + model.qk_rope_head_dim) * model.n_layers) * elem_bytes
    return float(2 * model.n_layers * model.n_kv_heads * model.head_dim) * elem_bytes


def mha_baseline_kv_bytes_per_token(
    model: ModelSpec,
    kv_precision: Precision,
    int4_group_size: int = 128,
) -> float:
    """Naive full Multi-Head Attention KV bytes/token using n_q_heads."""
    elem_bytes = effective_bytes_per_elem(kv_precision, int4_group_size)
    return float(2 * model.n_layers * model.n_q_heads * model.head_dim) * elem_bytes


def kv_sharding_info(model: ModelSpec, tp: int) -> tuple[int, int]:
    """Return (effective_kv_shards, kv_replication_factor) for tensor parallelism."""
    if model.attention_type == "mla":
        # Compressed MLA latent is shared by all Q heads, so standard TP replicates it
        return 1, tp
    effective_shards = min(tp, model.n_kv_heads)
    replication_factor = max(1, (tp + model.n_kv_heads - 1) // model.n_kv_heads)
    return effective_shards, replication_factor


def activation_overhead_bytes_per_gpu(
    model: ModelSpec,
    tp: int,
    batch_size: int,
    context_length: int,
) -> float:
    """Conservative CUDA context + chunked-prefill activation buffer per GPU."""
    active_tokens = min(max(1, context_length), PREFILL_CHUNK_CAP)
    # Rough peak intermediate activations across attention/MLP projections (~8 * d_model * bf16)
    act_bytes = (batch_size * active_tokens * model.d_model * 2 * 8) / tp
    # Cap activation scratch assuming FlashAttention tiled execution & chunked prefill
    act_bytes = min(act_bytes, 8.0 * GIB_BYTES)
    return float(RUNTIME_OVERHEAD_BYTES) + act_bytes


def active_expert_fraction(model: ModelSpec, batch_size: int) -> float:
    """Expected fraction of model weights read from HBM during a decode step.

    For dense models this is always 1.0. For MoE models with E routed experts
    and K active per token, assuming uniform routing across a batch of B tokens:
      P(expert touched) = 1 - (1 - K/E)^B
    applied to the routed experts only. active_params_b already contains the K experts of one
    token, so the split follows from the two published sizes:
      params = always_read + routed,  active_params = always_read + routed * K/E
    """
    if not model.is_moe or model.n_routed_experts <= 0:
        return 1.0
    p_single = model.n_active_experts / model.n_routed_experts
    if p_single >= 1.0:
        return 1.0
    routed_fraction = (1.0 - model.active_params_b / model.params_b) / (1.0 - p_single)
    return 1.0 - routed_fraction * (1.0 - p_single) ** max(1, batch_size)


def peak_compute_tflops(gpu: GPUSpec, weight_precision: Precision) -> float:
    """Return dense Tensor Core TFLOPS (or INT8 TOPS) applicable to weight precision."""
    if weight_precision == "fp8":
        return gpu.peak_fp8_tflops
    if weight_precision == "int8":
        return gpu.peak_int8_tops
    # Weight-only INT4 dequantizes to BF16/FP16 on standard Hopper/Ampere/Ada kernels
    return gpu.peak_bf16_tflops


def _max_batch_for_vram(
    model: ModelSpec,
    gpu: GPUSpec,
    tp: int,
    context_length: int,
    weight_bytes_gpu: float,
    kv_per_tok_gpu: float,
) -> int:
    capacity = gpu.vram_gib * GIB_BYTES
    available = capacity - weight_bytes_gpu
    if available <= RUNTIME_OVERHEAD_BYTES:
        return 0
    if context_length <= 0 or kv_per_tok_gpu <= 0:
        return 0
    # Upper estimate without activation term, then walk down if overhead pushes over
    per_seq_kv = context_length * kv_per_tok_gpu
    rough_max = int((available - RUNTIME_OVERHEAD_BYTES) // per_seq_kv)
    rough_max = min(rough_max, 100_000)
    while rough_max > 0:
        ovh = activation_overhead_bytes_per_gpu(model, tp, rough_max, context_length)
        if weight_bytes_gpu + rough_max * per_seq_kv + ovh <= capacity:
            return rough_max
        rough_max -= 1
    return 0


def _max_context_for_vram(
    model: ModelSpec,
    gpu: GPUSpec,
    tp: int,
    batch_size: int,
    weight_bytes_gpu: float,
    kv_per_tok_gpu: float,
) -> int:
    capacity = gpu.vram_gib * GIB_BYTES
    if batch_size <= 0 or kv_per_tok_gpu <= 0:
        return 0
    # Use worst-case activation window at PREFILL_CHUNK_CAP first
    ovh_full = activation_overhead_bytes_per_gpu(model, tp, batch_size, PREFILL_CHUNK_CAP)
    rem = capacity - weight_bytes_gpu - ovh_full
    if rem <= 0:
        # Check tiny context
        ovh_tiny = activation_overhead_bytes_per_gpu(model, tp, batch_size, 1)
        rem_tiny = capacity - weight_bytes_gpu - ovh_tiny
        if rem_tiny <= 0:
            return 0
        return int(min(PREFILL_CHUNK_CAP, rem_tiny // (batch_size * kv_per_tok_gpu)))
    return int(rem // (batch_size * kv_per_tok_gpu))


def calculate(config: CalculationConfig) -> CalculationResult:
    """Compute the memory budget, roofline bottlenecks, and estimated latency and cost."""
    if config.tp < 1:
        raise ValueError("tp must be >= 1")
    if config.context_length < 1:
        raise ValueError("context_length must be >= 1")
    if config.batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if not (0.0 < config.mfu <= 1.0):
        raise ValueError("mfu must be in (0, 1]")
    if not (0.0 < config.bw_util <= 1.0):
        raise ValueError("bw_util must be in (0, 1]")

    model = get_model(config.model_id)
    gpu = get_gpu(config.gpu_id)
    hourly_cost = gpu.hourly_cost_usd if config.hourly_cost_usd is None else config.hourly_cost_usd

    w_bpp = effective_bytes_per_elem(config.weight_precision, config.int4_group_size)
    kv_bpe = effective_bytes_per_elem(config.kv_precision, config.int4_group_size)

    w_total = weight_bytes_total(model, config.weight_precision, config.int4_group_size)
    w_per_gpu = w_total / config.tp

    kv_per_tok_total = kv_bytes_per_token(model, config.kv_precision, config.int4_group_size)
    kv_per_tok_mha = mha_baseline_kv_bytes_per_token(model, config.kv_precision, config.int4_group_size)
    kv_compression = kv_per_tok_mha / kv_per_tok_total

    eff_kv_shards, kv_rep_factor = kv_sharding_info(model, config.tp)
    kv_per_tok_gpu = kv_per_tok_total / eff_kv_shards

    kv_total = kv_per_tok_total * config.context_length * config.batch_size
    kv_per_gpu = kv_per_tok_gpu * config.context_length * config.batch_size
    ovh_per_gpu = activation_overhead_bytes_per_gpu(
        model, config.tp, config.batch_size, config.context_length
    )

    vram_cap_bytes = gpu.vram_gib * GIB_BYTES
    used_per_gpu = w_per_gpu + kv_per_gpu + ovh_per_gpu
    free_per_gpu = vram_cap_bytes - used_per_gpu
    is_oom = used_per_gpu > vram_cap_bytes
    util_pct = (used_per_gpu / vram_cap_bytes) * 100.0

    max_batch = _max_batch_for_vram(
        model, gpu, config.tp, config.context_length, w_per_gpu, kv_per_tok_gpu
    )
    max_ctx = _max_context_for_vram(
        model, gpu, config.tp, config.batch_size, w_per_gpu, kv_per_tok_gpu
    )

    # Hardware roofline parameters (cluster aggregate across TP ranks)
    peak_tflops_gpu = peak_compute_tflops(gpu, config.weight_precision)
    peak_flops_total = peak_tflops_gpu * 1e12 * config.tp
    eff_flops_total = peak_flops_total * config.mfu

    bw_bps_total = gpu.mem_bandwidth_gbps * 1e9 * config.tp
    eff_bw_bps_total = bw_bps_total * config.bw_util

    nominal_ridge = peak_flops_total / bw_bps_total
    effective_ridge = eff_flops_total / eff_bw_bps_total

    # Attention FLOP coefficient: 2 * n_layers * (n_q_heads * head_dim)
    attn_dim = model.n_q_heads * model.head_dim
    linear_flops_per_tok = 2.0 * model.active_params_b * 1e9

    # Prefill (full prompt of length ctx for batch B, causal mask -> avg ctx/2 keys)
    prefill_tokens = config.batch_size * config.context_length
    prefill_flops = prefill_tokens * (
        linear_flops_per_tok + 2.0 * model.n_layers * attn_dim * config.context_length
    )
    prefill_bytes = w_total + prefill_tokens * kv_per_tok_total
    prefill_ai = prefill_flops / prefill_bytes
    prefill_bottleneck: BottleneckType = (
        "COMPUTE_BOUND" if prefill_ai >= effective_ridge else "MEMORY_BOUND"
    )
    ttft_s = max(prefill_flops / eff_flops_total, prefill_bytes / eff_bw_bps_total)
    ttft_ms = ttft_s * 1000.0

    # Decode (1 output token per sequence in batch B attending to ctx tokens)
    act_frac = active_expert_fraction(model, config.batch_size)
    decode_weight_bytes = w_total * act_frac
    decode_flops = config.batch_size * (
        linear_flops_per_tok + 4.0 * model.n_layers * attn_dim * config.context_length
    )
    decode_bytes = decode_weight_bytes + kv_total
    decode_ai = decode_flops / decode_bytes
    decode_bottleneck: BottleneckType = (
        "COMPUTE_BOUND" if decode_ai >= effective_ridge else "MEMORY_BOUND"
    )
    tpot_s = max(decode_flops / eff_flops_total, decode_bytes / eff_bw_bps_total)
    tpot_ms = tpot_s * 1000.0
    tokens_per_sec = config.batch_size / tpot_s

    cluster_cost_per_sec = (hourly_cost * config.tp) / 3600.0
    cost_per_1m = (cluster_cost_per_sec / tokens_per_sec) * 1e6 if tokens_per_sec > 0 else 0.0

    return CalculationResult(
        model_id=model.id,
        model_name=model.name,
        gpu_id=gpu.id,
        gpu_name=gpu.name,
        tp=config.tp,
        context_length=config.context_length,
        batch_size=config.batch_size,
        weight_precision=config.weight_precision,
        kv_precision=config.kv_precision,
        int4_group_size=config.int4_group_size,
        mfu=config.mfu,
        bw_util=config.bw_util,
        hourly_cost_usd=hourly_cost,
        weight_bytes_per_param=w_bpp,
        kv_bytes_per_elem=kv_bpe,
        kv_bytes_per_token_total=kv_per_tok_total,
        kv_bytes_per_token_mha_baseline=kv_per_tok_mha,
        kv_compression_vs_mha=kv_compression,
        kv_replication_factor=kv_rep_factor,
        vram_per_gpu_gib=gpu.vram_gib,
        weight_bytes_total=w_total,
        weight_bytes_per_gpu=w_per_gpu,
        kv_bytes_total=kv_total,
        kv_bytes_per_gpu=kv_per_gpu,
        overhead_bytes_per_gpu=ovh_per_gpu,
        used_bytes_per_gpu=used_per_gpu,
        free_bytes_per_gpu=free_per_gpu,
        weight_gib_per_gpu=w_per_gpu / GIB_BYTES,
        kv_gib_per_gpu=kv_per_gpu / GIB_BYTES,
        overhead_gib_per_gpu=ovh_per_gpu / GIB_BYTES,
        used_gib_per_gpu=used_per_gpu / GIB_BYTES,
        free_gib_per_gpu=free_per_gpu / GIB_BYTES,
        utilization_pct=util_pct,
        is_oom=is_oom,
        max_batch_size=max_batch,
        max_context_length=max_ctx,
        peak_tflops_per_gpu=peak_tflops_gpu,
        eff_tflops_total=eff_flops_total / 1e12,
        mem_bw_gbps_per_gpu=gpu.mem_bandwidth_gbps,
        eff_bw_gbps_total=eff_bw_bps_total / 1e9,
        nominal_ridge_point=nominal_ridge,
        effective_ridge_point=effective_ridge,
        prefill_flops=prefill_flops,
        prefill_bytes=prefill_bytes,
        prefill_ai=prefill_ai,
        prefill_bottleneck=prefill_bottleneck,
        ttft_ms=ttft_ms,
        decode_flops_per_step=decode_flops,
        decode_bytes_per_step=decode_bytes,
        decode_ai=decode_ai,
        decode_bottleneck=decode_bottleneck,
        tpot_ms=tpot_ms,
        tokens_per_sec=tokens_per_sec,
        active_weight_fraction=act_frac,
        cost_per_1m_tokens_usd=cost_per_1m,
    )


def compare_models(
    model_ids: list[str],
    gpu_id: str = "h100-sxm-80gb",
    tp: int = 2,
    context_length: int = 8192,
    batch_size: int = 8,
    weight_precision: Precision = "fp8",
    kv_precision: Precision = "fp8",
    mfu: float = 0.55,
    bw_util: float = 0.70,
) -> list[CalculationResult]:
    return [
        calculate(
            CalculationConfig(
                model_id=mid,
                gpu_id=gpu_id,
                tp=tp,
                context_length=context_length,
                batch_size=batch_size,
                weight_precision=weight_precision,
                kv_precision=kv_precision,
                mfu=mfu,
                bw_util=bw_util,
            )
        )
        for mid in model_ids
    ]
