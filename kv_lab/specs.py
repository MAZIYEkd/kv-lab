"""Published model architecture and GPU datasheet specifications.

All model dimensions match public config.json / technical reports.
All GPU FLOP/s figures are DENSE Tensor Core peaks (without 2:4 sparsity).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AttentionType = Literal["mha", "gqa", "mqa", "mla"]
Precision = Literal["bf16", "fp8", "int8", "int4"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str
    params_b: float
    active_params_b: float
    n_layers: int
    d_model: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    vocab_size: int
    max_context: int
    attention_type: AttentionType
    is_moe: bool = False
    n_routed_experts: int = 0
    n_active_experts: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    source_note: str = ""

    @property
    def gqa_group_size(self) -> int:
        if self.attention_type == "mla":
            return 1
        return max(1, self.n_q_heads // self.n_kv_heads)


@dataclass(frozen=True)
class GPUSpec:
    id: str
    name: str
    vendor: str
    memory_type: str
    vram_gib: float
    mem_bandwidth_gbps: float
    peak_bf16_tflops: float
    peak_fp8_tflops: float
    peak_int8_tops: float
    native_fp8: bool
    tdp_watts: int
    hourly_cost_usd: float
    interconnect: str
    source_note: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "llama-3.1-8b": ModelSpec(
        id="llama-3.1-8b",
        name="Llama 3.1 8B",
        family="Llama 3.1",
        params_b=8.03,
        active_params_b=8.03,
        n_layers=32,
        d_model=4096,
        n_q_heads=32,
        n_kv_heads=8,
        head_dim=128,
        d_ff=14336,
        vocab_size=128256,
        max_context=131072,
        attention_type="gqa",
        source_note="Meta Llama 3.1 config.json (GQA 4:1, RoPE 128k)",
    ),
    "llama-3.1-70b": ModelSpec(
        id="llama-3.1-70b",
        name="Llama 3.1 70B",
        family="Llama 3.1",
        params_b=70.6,
        active_params_b=70.6,
        n_layers=80,
        d_model=8192,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=128,
        d_ff=28672,
        vocab_size=128256,
        max_context=131072,
        attention_type="gqa",
        source_note="Meta Llama 3.1 70B config.json (GQA 8:1)",
    ),
    "llama-3.3-70b": ModelSpec(
        id="llama-3.3-70b",
        name="Llama 3.3 70B",
        family="Llama 3.3",
        params_b=70.6,
        active_params_b=70.6,
        n_layers=80,
        d_model=8192,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=128,
        d_ff=28672,
        vocab_size=128256,
        max_context=131072,
        attention_type="gqa",
        source_note="Meta Llama 3.3 70B (same arch as Llama 3.1 70B, GQA 8:1)",
    ),
    "qwen-2.5-7b": ModelSpec(
        id="qwen-2.5-7b",
        name="Qwen 2.5 7B",
        family="Qwen 2.5",
        params_b=7.62,
        active_params_b=7.62,
        n_layers=28,
        d_model=3584,
        n_q_heads=28,
        n_kv_heads=4,
        head_dim=128,
        d_ff=18944,
        vocab_size=152064,
        max_context=131072,
        attention_type="gqa",
        source_note="Alibaba Qwen2.5-7B config.json (GQA 7:1)",
    ),
    "qwen-2.5-32b": ModelSpec(
        id="qwen-2.5-32b",
        name="Qwen 2.5 32B",
        family="Qwen 2.5",
        params_b=32.76,
        active_params_b=32.76,
        n_layers=64,
        d_model=5120,
        n_q_heads=40,
        n_kv_heads=8,
        head_dim=128,
        d_ff=27648,
        vocab_size=152064,
        max_context=131072,
        attention_type="gqa",
        source_note="Alibaba Qwen2.5-32B config.json (GQA 5:1)",
    ),
    "qwen-2.5-72b": ModelSpec(
        id="qwen-2.5-72b",
        name="Qwen 2.5 72B",
        family="Qwen 2.5",
        params_b=72.7,
        active_params_b=72.7,
        n_layers=80,
        d_model=8192,
        n_q_heads=64,
        n_kv_heads=8,
        head_dim=128,
        d_ff=29568,
        vocab_size=152064,
        max_context=131072,
        attention_type="gqa",
        source_note="Alibaba Qwen2.5-72B config.json (GQA 8:1)",
    ),
    "gemma-2-9b": ModelSpec(
        id="gemma-2-9b",
        name="Gemma 2 9B",
        family="Gemma 2",
        params_b=9.24,
        active_params_b=9.24,
        n_layers=42,
        d_model=3584,
        n_q_heads=16,
        n_kv_heads=8,
        head_dim=256,
        d_ff=14336,
        vocab_size=256000,
        max_context=8192,
        attention_type="gqa",
        source_note=(
            "Google Gemma 2 9B (GQA 2:1, head_dim=256). "
            "Full-attention upper bound; model alternates 4096-tok sliding window."
        ),
    ),
    "gemma-2-27b": ModelSpec(
        id="gemma-2-27b",
        name="Gemma 2 27B",
        family="Gemma 2",
        params_b=27.2,
        active_params_b=27.2,
        n_layers=46,
        d_model=4608,
        n_q_heads=32,
        n_kv_heads=16,
        head_dim=128,
        d_ff=36864,
        vocab_size=256000,
        max_context=8192,
        attention_type="gqa",
        source_note=(
            "Google Gemma 2 27B (GQA 2:1). "
            "Full-attention upper bound; model alternates 4096-tok sliding window."
        ),
    ),
    "deepseek-v3-mla": ModelSpec(
        id="deepseek-v3-mla",
        name="DeepSeek-V3 (MLA)",
        family="DeepSeek-V3",
        params_b=671.0,
        active_params_b=37.0,
        n_layers=61,
        d_model=7168,
        n_q_heads=128,
        n_kv_heads=128,
        head_dim=128,
        d_ff=18432,
        vocab_size=129280,
        max_context=163840,
        attention_type="mla",
        is_moe=True,
        n_routed_experts=256,
        n_active_experts=8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        source_note=(
            "DeepSeek-V3 tech report: 671B MoE (37B active, 8/256 routed experts), "
            "MLA caches kv_lora_rank(512) + qk_rope_head_dim(64) = 576 elems/layer/token."
        ),
    ),
}


GPU_SPECS: dict[str, GPUSpec] = {
    "h100-sxm-80gb": GPUSpec(
        id="h100-sxm-80gb",
        name="H100 SXM 80GB",
        vendor="NVIDIA",
        memory_type="HBM3",
        vram_gib=80.0,
        mem_bandwidth_gbps=3350.0,
        peak_bf16_tflops=989.0,
        peak_fp8_tflops=1979.0,
        peak_int8_tops=1979.0,
        native_fp8=True,
        tdp_watts=700,
        hourly_cost_usd=3.00,
        interconnect="NVLink 900 GB/s",
        source_note="NVIDIA H100 SXM5 datasheet (dense Tensor Core, no 2:4 sparsity)",
    ),
    "a100-sxm-80gb": GPUSpec(
        id="a100-sxm-80gb",
        name="A100 SXM 80GB",
        vendor="NVIDIA",
        memory_type="HBM2e",
        vram_gib=80.0,
        mem_bandwidth_gbps=2039.0,
        peak_bf16_tflops=312.0,
        peak_fp8_tflops=312.0,
        peak_int8_tops=624.0,
        native_fp8=False,
        tdp_watts=400,
        hourly_cost_usd=1.60,
        interconnect="NVLink 600 GB/s",
        source_note="NVIDIA A100 SXM4 datasheet (no native FP8; falls back to BF16/FP16)",
    ),
    "l40s-48gb": GPUSpec(
        id="l40s-48gb",
        name="L40S 48GB",
        vendor="NVIDIA",
        memory_type="GDDR6 ECC",
        vram_gib=48.0,
        mem_bandwidth_gbps=864.0,
        peak_bf16_tflops=362.05,
        peak_fp8_tflops=733.0,
        peak_int8_tops=733.0,
        native_fp8=True,
        tdp_watts=350,
        hourly_cost_usd=1.14,
        interconnect="PCIe Gen4 x16",
        source_note="NVIDIA L40S datasheet (dense Tensor Core, no NVLink)",
    ),
    "l4-24gb": GPUSpec(
        id="l4-24gb",
        name="L4 24GB",
        vendor="NVIDIA",
        memory_type="GDDR6",
        vram_gib=24.0,
        mem_bandwidth_gbps=300.0,
        peak_bf16_tflops=121.0,
        peak_fp8_tflops=242.0,
        peak_int8_tops=242.0,
        native_fp8=True,
        tdp_watts=72,
        hourly_cost_usd=0.45,
        interconnect="PCIe Gen4 x16",
        source_note="NVIDIA L4 datasheet (dense Tensor Core, 72W low-profile)",
    ),
    "rtx-4090-24gb": GPUSpec(
        id="rtx-4090-24gb",
        name="RTX 4090 24GB",
        vendor="NVIDIA",
        memory_type="GDDR6X",
        vram_gib=24.0,
        mem_bandwidth_gbps=1008.0,
        peak_bf16_tflops=165.2,
        peak_fp8_tflops=330.3,
        peak_int8_tops=660.6,
        native_fp8=True,
        tdp_watts=450,
        hourly_cost_usd=0.40,
        interconnect="PCIe Gen4 x16",
        source_note="NVIDIA Ada Lovelace whitepaper (FP32-accum dense Tensor Core)",
    ),
    "m4-max-128gb": GPUSpec(
        id="m4-max-128gb",
        name="M4 Max 128GB",
        vendor="Apple",
        memory_type="LPDDR5X Unified",
        vram_gib=128.0,
        mem_bandwidth_gbps=546.0,
        peak_bf16_tflops=36.0,
        peak_fp8_tflops=36.0,
        peak_int8_tops=72.0,
        native_fp8=False,
        tdp_watts=100,
        hourly_cost_usd=0.25,
        interconnect="Unified SoC Fabric",
        source_note=(
            "Apple M4 Max 40-core GPU (546 GB/s published). "
            "macOS default GPU wired limit is ~75% of unified memory unless raised."
        ),
    ),
}


def get_model(model_id: str) -> ModelSpec:
    if model_id not in MODEL_SPECS:
        valid = ", ".join(sorted(MODEL_SPECS))
        raise KeyError(f"Unknown model '{model_id}'. Valid models: {valid}")
    return MODEL_SPECS[model_id]


def get_gpu(gpu_id: str) -> GPUSpec:
    if gpu_id not in GPU_SPECS:
        valid = ", ".join(sorted(GPU_SPECS))
        raise KeyError(f"Unknown GPU '{gpu_id}'. Valid GPUs: {valid}")
    return GPU_SPECS[gpu_id]
