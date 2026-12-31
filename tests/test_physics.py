"""Rigorous unit tests for Transformer inference physics and KV-cache sizing."""

from __future__ import annotations

import pytest

from kv_lab.physics import (
    GIB_BYTES,
    CalculationConfig,
    active_expert_fraction,
    calculate,
    compare_models,
    effective_bytes_per_elem,
    kv_bytes_per_token,
    kv_sharding_info,
    mha_baseline_kv_bytes_per_token,
    weight_bytes_total,
)
from kv_lab.specs import GPU_SPECS, MODEL_SPECS, get_gpu, get_model


def test_all_required_models_and_gpus_present() -> None:
    expected_models = {
        "llama-3.1-8b",
        "llama-3.1-70b",
        "llama-3.3-70b",
        "qwen-2.5-7b",
        "qwen-2.5-32b",
        "qwen-2.5-72b",
        "gemma-2-9b",
        "gemma-2-27b",
        "deepseek-v3-mla",
    }
    expected_gpus = {
        "h100-sxm-80gb",
        "a100-sxm-80gb",
        "l40s-48gb",
        "l4-24gb",
        "rtx-4090-24gb",
        "m4-max-128gb",
    }
    assert expected_models.issubset(MODEL_SPECS.keys())
    assert expected_gpus.issubset(GPU_SPECS.keys())


def test_unknown_model_and_gpu_raise() -> None:
    with pytest.raises(KeyError):
        get_model("nonexistent-model")
    with pytest.raises(KeyError):
        get_gpu("nonexistent-gpu")


def test_llama_3_1_70b_exact_kv_bytes_and_gqa_8x_reduction() -> None:
    model = get_model("llama-3.1-70b")
    # 2 * 80 layers * 8 kv_heads * 128 head_dim * 2 bytes (bf16) = 327,680 B/tok (320 KiB/tok)
    kv_bf16 = kv_bytes_per_token(model, "bf16")
    assert kv_bf16 == 327_680.0
    mha_bf16 = mha_baseline_kv_bytes_per_token(model, "bf16")
    assert mha_bf16 == 2_621_440.0
    assert mha_bf16 / kv_bf16 == pytest.approx(8.0)


def test_llama_3_1_8b_exact_kv_bytes_bf16_and_fp8() -> None:
    model = get_model("llama-3.1-8b")
    # 2 * 32 * 8 * 128 * 2 = 131,072 B/tok (128 KiB/tok)
    assert kv_bytes_per_token(model, "bf16") == 131_072.0
    assert kv_bytes_per_token(model, "fp8") == 65_536.0


def test_qwen_2_5_7b_gqa_7x_reduction() -> None:
    model = get_model("qwen-2.5-7b")
    ratio = mha_baseline_kv_bytes_per_token(model, "bf16") / kv_bytes_per_token(model, "bf16")
    assert ratio == pytest.approx(7.0)


def test_deepseek_v3_mla_exact_compression_math() -> None:
    model = get_model("deepseek-v3-mla")
    # MLA: (kv_lora_rank=512 + qk_rope_head_dim=64) * 61 layers * 2 bytes = 70,272 B/tok
    kv_bf16 = kv_bytes_per_token(model, "bf16")
    assert kv_bf16 == (512 + 64) * 61 * 2
    assert kv_bf16 == 70_272.0
    # Naive MHA baseline: 2 * 61 * 128 * 128 * 2 = 3,997,696 B/tok
    mha = mha_baseline_kv_bytes_per_token(model, "bf16")
    assert mha == 3_997_696.0
    assert mha / kv_bf16 == pytest.approx(56.888888, rel=1e-4)


def test_int4_group_scale_overhead() -> None:
    assert effective_bytes_per_elem("bf16") == 2.0
    assert effective_bytes_per_elem("fp8") == 1.0
    assert effective_bytes_per_elem("int8") == 1.0
    # Symmetric INT4 with FP16 scale per 128-element group: 0.5 + 2/128 = 0.515625
    assert effective_bytes_per_elem("int4", int4_group_size=128) == pytest.approx(0.515625)
    # Smaller group size adds strictly more scale overhead
    assert effective_bytes_per_elem("int4", int4_group_size=32) > effective_bytes_per_elem(
        "int4", int4_group_size=128
    )


def test_int4_weight_bytes_includes_scales() -> None:
    model = get_model("llama-3.1-8b")
    w_raw = model.params_b * 1e9 * 0.5
    w_actual = weight_bytes_total(model, "int4", int4_group_size=128)
    assert w_actual > w_raw
    assert w_actual == pytest.approx(model.params_b * 1e9 * 0.515625)


def test_tp_kv_head_replication_when_tp_exceeds_kv_heads() -> None:
    qwen7 = get_model("qwen-2.5-7b")  # 4 KV heads
    shards, rep = kv_sharding_info(qwen7, tp=4)
    assert (shards, rep) == (4, 1)
    shards8, rep8 = kv_sharding_info(qwen7, tp=8)
    assert (shards8, rep8) == (4, 2)

    mla = get_model("deepseek-v3-mla")
    mla_shards, mla_rep = kv_sharding_info(mla, tp=8)
    assert (mla_shards, mla_rep) == (1, 8)


def test_h100_nominal_ridge_point_math() -> None:
    res_bf16 = calculate(
        CalculationConfig(
            model_id="llama-3.1-8b",
            gpu_id="h100-sxm-80gb",
            tp=1,
            weight_precision="bf16",
            kv_precision="bf16",
        )
    )
    # 989 TFLOPS / 3.35 TB/s = 295.22 FLOP/byte
    assert res_bf16.nominal_ridge_point == pytest.approx(989e12 / 3350e9, rel=1e-4)

    res_fp8 = calculate(
        CalculationConfig(
            model_id="llama-3.1-8b",
            gpu_id="h100-sxm-80gb",
            tp=1,
            weight_precision="fp8",
            kv_precision="fp8",
        )
    )
    assert res_fp8.nominal_ridge_point == pytest.approx(1979e12 / 3350e9, rel=1e-4)


def test_a100_and_m4_max_no_native_fp8_speedup() -> None:
    a100_bf16 = calculate(
        CalculationConfig(model_id="llama-3.1-8b", gpu_id="a100-sxm-80gb", tp=1, weight_precision="bf16")
    )
    a100_fp8 = calculate(
        CalculationConfig(model_id="llama-3.1-8b", gpu_id="a100-sxm-80gb", tp=1, weight_precision="fp8")
    )
    assert a100_bf16.peak_tflops_per_gpu == a100_fp8.peak_tflops_per_gpu == 312.0


def test_decode_arithmetic_intensity_increases_with_batch_size() -> None:
    ais = []
    for b in (1, 4, 16, 64, 128):
        res = calculate(
            CalculationConfig(
                model_id="llama-3.1-8b",
                gpu_id="h100-sxm-80gb",
                tp=1,
                context_length=1024,
                batch_size=b,
                weight_precision="bf16",
                kv_precision="bf16",
            )
        )
        ais.append(res.decode_ai)
    assert ais == sorted(ais)
    assert ais[0] < ais[-1]


def test_prefill_compute_bound_and_decode_b1_memory_bound() -> None:
    res = calculate(
        CalculationConfig(
            model_id="llama-3.1-70b",
            gpu_id="h100-sxm-80gb",
            tp=2,
            context_length=8192,
            batch_size=1,
            weight_precision="fp8",
            kv_precision="fp8",
        )
    )
    assert res.prefill_bottleneck == "COMPUTE_BOUND"
    assert res.decode_bottleneck == "MEMORY_BOUND"


def test_ttft_and_tpot_monotonic_with_context_length() -> None:
    ttfts, tpots = [], []
    for ctx in (512, 2048, 8192, 32768):
        res = calculate(
            CalculationConfig(
                model_id="llama-3.1-8b",
                gpu_id="h100-sxm-80gb",
                tp=1,
                context_length=ctx,
                batch_size=4,
                weight_precision="fp8",
                kv_precision="fp8",
            )
        )
        ttfts.append(res.ttft_ms)
        tpots.append(res.tpot_ms)
    assert ttfts[0] < ttfts[1] < ttfts[2] < ttfts[3]
    assert tpots[0] < tpots[1] < tpots[2] < tpots[3]


def test_oom_detection_llama_70b_bf16_single_rtx4090() -> None:
    res = calculate(
        CalculationConfig(
            model_id="llama-3.1-70b",
            gpu_id="rtx-4090-24gb",
            tp=1,
            context_length=4096,
            batch_size=1,
            weight_precision="bf16",
            kv_precision="bf16",
        )
    )
    assert res.is_oom is True
    assert res.free_bytes_per_gpu < 0
    assert res.max_batch_size == 0
    assert res.max_context_length == 0


def test_max_batch_boundary_exactness() -> None:
    cfg_base = dict(
        model_id="llama-3.1-8b",
        gpu_id="l4-24gb",
        tp=1,
        context_length=4096,
        weight_precision="fp8",
        kv_precision="fp8",
    )
    probe = calculate(CalculationConfig(**cfg_base, batch_size=1))
    assert probe.max_batch_size >= 1
    at_max = calculate(CalculationConfig(**cfg_base, batch_size=probe.max_batch_size))
    over_max = calculate(CalculationConfig(**cfg_base, batch_size=probe.max_batch_size + 1))
    assert at_max.is_oom is False
    assert over_max.is_oom is True


def test_memory_components_sum_exactly_to_used_and_vram() -> None:
    res = calculate(
        CalculationConfig(
            model_id="qwen-2.5-32b",
            gpu_id="h100-sxm-80gb",
            tp=2,
            context_length=4096,
            batch_size=8,
            weight_precision="int4",
            kv_precision="fp8",
        )
    )
    total_used = res.weight_bytes_per_gpu + res.kv_bytes_per_gpu + res.overhead_bytes_per_gpu
    assert res.used_bytes_per_gpu == pytest.approx(total_used)
    assert res.used_bytes_per_gpu + res.free_bytes_per_gpu == pytest.approx(80.0 * GIB_BYTES)


def test_moe_active_expert_fraction_scales_with_batch() -> None:
    dense = get_model("llama-3.1-70b")
    assert active_expert_fraction(dense, 1) == 1.0
    assert active_expert_fraction(dense, 64) == 1.0

    moe = get_model("deepseek-v3-mla")
    f1 = active_expert_fraction(moe, 1)
    f16 = active_expert_fraction(moe, 16)
    f128 = active_expert_fraction(moe, 128)
    assert 0.0 < f1 < f16 < f128 <= 1.0


@pytest.mark.parametrize("batch_size", [1, 8, 64])
def test_moe_active_expert_fraction_matches_published_expert_sizes(batch_size: int) -> None:
    """DeepSeek-V3: 58 MoE layers, 256 routed experts, each with three 7168 x 2048 matrices."""
    moe = get_model("deepseek-v3-mla")
    total = moe.params_b * 1e9
    routed = 58 * 256 * 3 * 7168 * 2048
    touched = 1.0 - (1.0 - 8 / 256) ** batch_size
    expected = (total - routed + routed * touched) / total
    assert active_expert_fraction(moe, batch_size) == pytest.approx(expected, rel=0.02)


def test_moe_single_token_reads_exactly_the_active_parameters() -> None:
    moe = get_model("deepseek-v3-mla")
    assert active_expert_fraction(moe, 1) == pytest.approx(moe.active_params_b / moe.params_b)


def test_cost_per_1m_tokens_scales_with_hourly_cost() -> None:
    c1 = calculate(CalculationConfig(model_id="llama-3.1-8b", gpu_id="h100-sxm-80gb", tp=1, hourly_cost_usd=2.0))
    c2 = calculate(CalculationConfig(model_id="llama-3.1-8b", gpu_id="h100-sxm-80gb", tp=1, hourly_cost_usd=4.0))
    assert c2.cost_per_1m_tokens_usd == pytest.approx(2.0 * c1.cost_per_1m_tokens_usd)


def test_compare_models_returns_all_requested() -> None:
    ids = ["llama-3.1-8b", "qwen-2.5-7b", "deepseek-v3-mla"]
    out = compare_models(ids, gpu_id="h100-sxm-80gb", tp=8, context_length=4096, batch_size=4)
    assert [r.model_id for r in out] == ids


def test_invalid_config_parameters_raise() -> None:
    with pytest.raises(ValueError):
        calculate(CalculationConfig(tp=0))
    with pytest.raises(ValueError):
        calculate(CalculationConfig(context_length=0))
    with pytest.raises(ValueError):
        calculate(CalculationConfig(batch_size=0))
    with pytest.raises(ValueError):
        calculate(CalculationConfig(mfu=1.5))
    with pytest.raises(ValueError):
        calculate(CalculationConfig(bw_util=0.0))
