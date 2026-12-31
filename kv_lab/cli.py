"""CLI interface for kv-lab."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from kv_lab.paged_kv import run_comparison
from kv_lab.physics import CalculationConfig, calculate, compare_models
from kv_lab.specs import GPU_SPECS, MODEL_SPECS


def _fmt_bytes(n: float) -> str:
    if n >= 1024 ** 2:
        return f"{n / (1024 ** 2):.2f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n:.0f} B"


def _cmd_calc(args: argparse.Namespace) -> int:
    cfg = CalculationConfig(
        model_id=args.model,
        gpu_id=args.gpu,
        tp=args.tp,
        context_length=args.ctx,
        batch_size=args.batch,
        weight_precision=args.quant,
        kv_precision=args.kv_quant or args.quant,
        int4_group_size=args.group_size,
        mfu=args.mfu,
        bw_util=args.bw_util,
        hourly_cost_usd=args.cost,
    )
    res = calculate(cfg)

    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
        return 0

    status = "OOM" if res.is_oom else "FITS"
    print(f"kv-lab  |  {res.model_name} on {res.tp}x {res.gpu_name}  [{status}]")
    print("-" * 68)
    print(f"  Precision         : weights={res.weight_precision} ({res.weight_bytes_per_param:.4f} B/param), "
          f"kv={res.kv_precision} ({res.kv_bytes_per_elem:.4f} B/elem)")
    print(f"  Workload          : ctx={res.context_length:,} tok, batch={res.batch_size}, tp={res.tp}")
    print(f"  KV / token (full) : {_fmt_bytes(res.kv_bytes_per_token_total)} "
          f"({res.kv_compression_vs_mha:.1f}x smaller than naive MHA)")
    if res.kv_replication_factor > 1:
        print(f"  KV replication    : {res.kv_replication_factor}x per TP group (replicated latent/heads)")
    print()
    print("Memory Budget (per GPU):")
    print(f"  Weights           : {res.weight_gib_per_gpu:7.2f} GiB")
    print(f"  KV Cache          : {res.kv_gib_per_gpu:7.2f} GiB")
    print(f"  Runtime + Act     : {res.overhead_gib_per_gpu:7.2f} GiB")
    print(f"  Total Used / Cap  : {res.used_gib_per_gpu:7.2f} / {res.vram_per_gpu_gib:.2f} GiB "
          f"({res.utilization_pct:.1f}%)")
    print(f"  Headroom Bounds   : max_batch={res.max_batch_size:,} @ ctx={res.context_length:,}  |  "
          f"max_ctx={res.max_context_length:,} @ batch={res.batch_size}")
    print()
    print("Roofline Analysis:")
    print(f"  Ridge Point       : {res.nominal_ridge_point:.1f} FLOP/B nominal  |  "
          f"{res.effective_ridge_point:.1f} FLOP/B effective (MFU={res.mfu:.2f}, BW={res.bw_util:.2f})")
    print(f"  Prefill           : AI={res.prefill_ai:.1f} FLOP/B  [{res.prefill_bottleneck}]  TTFT={res.ttft_ms:.1f} ms")
    print(f"  Decode            : AI={res.decode_ai:.1f} FLOP/B  [{res.decode_bottleneck}]  TPOT={res.tpot_ms:.2f} ms/tok")
    print(f"  Throughput        : {res.tokens_per_sec:,.1f} tok/s  |  Est. cost: ${res.cost_per_1m_tokens_usd:.2f} / 1M tok")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    model_ids = args.models.split(",") if args.models else list(MODEL_SPECS.keys())
    results = compare_models(
        model_ids=model_ids,
        gpu_id=args.gpu,
        tp=args.tp,
        context_length=args.ctx,
        batch_size=args.batch,
        weight_precision=args.quant,
        kv_precision=args.kv_quant or args.quant,
        mfu=args.mfu,
        bw_util=args.bw_util,
    )
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
        return 0

    print(
        f"Compare on {args.tp}x {GPU_SPECS[args.gpu].name}  "
        f"(ctx={args.ctx:,}, batch={args.batch}, w={args.quant}, kv={args.kv_quant or args.quant})"
    )
    print("-" * 92)
    header = f"{'Model':<20} {'KV/tok':>10} {'vs MHA':>7} {'Used GiB':>10} {'Status':>7} {'TPOT ms':>9} {'tok/s':>9} {'$/1M':>8}"
    print(header)
    print("-" * 92)
    for r in results:
        status = "OOM" if r.is_oom else "FITS"
        print(
            f"{r.model_name:<20} "
            f"{_fmt_bytes(r.kv_bytes_per_token_total):>10} "
            f"{r.kv_compression_vs_mha:>6.1f}x "
            f"{r.used_gib_per_gpu:>10.2f} "
            f"{status:>7} "
            f"{r.tpot_ms:>9.2f} "
            f"{r.tokens_per_sec:>9.0f} "
            f"{r.cost_per_1m_tokens_usd:>7.2f}"
        )
    return 0


def _cmd_paged(args: argparse.Namespace) -> int:
    snap = run_comparison(steps=args.steps, pool_tokens=args.pool, block_size=args.block_size)
    if args.json:
        payload = {
            "step": snap.step,
            "pool_tokens": snap.pool_tokens,
            "block_size": snap.block_size,
            "contiguous": snap.contiguous.__dict__,
            "paged": snap.paged.__dict__,
        }
        print(json.dumps(payload, indent=2))
        return 0

    c, p = snap.contiguous, snap.paged
    print(f"PagedAttention vs Contiguous KV Allocator  (pool={snap.pool_tokens} tok, block={snap.block_size}, steps={snap.step})")
    print("-" * 74)
    print(f"{'Metric':<28} {'Contiguous':>20} {'Paged (16-tok)':>20}")
    print("-" * 74)
    print(f"{'Used tokens':<28} {c.used_tokens:>20} {p.used_tokens:>20}")
    print(f"{'Reserved tokens':<28} {c.reserved_tokens:>20} {p.reserved_tokens:>20}")
    print(f"{'Internal waste (tok / %)':<28} {f'{c.internal_wasted_tokens} ({c.internal_frag_pct:.1f}%)':>20} {f'{p.internal_wasted_tokens} ({p.internal_frag_pct:.1f}%)':>20}")
    print(f"{'External waste (tok / %)':<28} {f'{c.external_wasted_tokens} ({c.external_frag_pct:.1f}%)':>20} {f'{p.external_wasted_tokens} ({p.external_frag_pct:.1f}%)':>20}")
    print(f"{'Total waste % of pool':<28} {f'{c.waste_pct:.1f}%':>20} {f'{p.waste_pct:.1f}%':>20}")
    print(f"{'Completed requests':<28} {c.completed_requests:>20} {p.completed_requests:>20}")
    print(f"{'Rejected requests':<28} {c.rejected_requests:>20} {p.rejected_requests:>20}")
    print(f"{'Peak concurrent':<28} {c.peak_concurrent:>20} {p.peak_concurrent:>20}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kv-lab",
        description="Analytical Transformer KV-cache sizing, roofline, and PagedAttention simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_calc = sub.add_parser("calc", help="Calculate memory budget, roofline, and cost")
    p_calc.add_argument("--model", default="llama-3.1-70b", choices=sorted(MODEL_SPECS))
    p_calc.add_argument("--gpu", default="h100-sxm-80gb", choices=sorted(GPU_SPECS))
    p_calc.add_argument("--tp", type=int, default=2)
    p_calc.add_argument("--ctx", type=int, default=8192)
    p_calc.add_argument("--batch", type=int, default=8)
    p_calc.add_argument("--quant", default="fp8", choices=["bf16", "fp8", "int8", "int4"])
    p_calc.add_argument("--kv-quant", default=None, choices=["bf16", "fp8", "int8", "int4"])
    p_calc.add_argument("--group-size", type=int, default=128)
    p_calc.add_argument("--mfu", type=float, default=0.55)
    p_calc.add_argument("--bw-util", type=float, default=0.70)
    p_calc.add_argument("--cost", type=float, default=None)
    p_calc.add_argument("--json", action="store_true")
    p_calc.set_defaults(func=_cmd_calc)

    p_cmp = sub.add_parser("compare", help="Compare models side-by-side on a GPU config")
    p_cmp.add_argument("--models", default=None, help="Comma-separated model IDs")
    p_cmp.add_argument("--gpu", default="h100-sxm-80gb", choices=sorted(GPU_SPECS))
    p_cmp.add_argument("--tp", type=int, default=2)
    p_cmp.add_argument("--ctx", type=int, default=8192)
    p_cmp.add_argument("--batch", type=int, default=8)
    p_cmp.add_argument("--quant", default="fp8", choices=["bf16", "fp8", "int8", "int4"])
    p_cmp.add_argument("--kv-quant", default=None, choices=["bf16", "fp8", "int8", "int4"])
    p_cmp.add_argument("--mfu", type=float, default=0.55)
    p_cmp.add_argument("--bw-util", type=float, default=0.70)
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare)

    p_paged = sub.add_parser("paged", help="Run PagedAttention vs Contiguous simulation")
    p_paged.add_argument("--steps", type=int, default=16)
    p_paged.add_argument("--pool", type=int, default=512)
    p_paged.add_argument("--block-size", type=int, default=16)
    p_paged.add_argument("--json", action="store_true")
    p_paged.set_defaults(func=_cmd_paged)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
