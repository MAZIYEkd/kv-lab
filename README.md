# kv-lab

First-principles analytical Transformer inference physics, KV-cache sizing, roofline modeling, and deterministic PagedAttention simulation.

**Live interactive lab:** https://maziyekd.github.io/kv-lab/

The Python core (`kv_lab/`) has no runtime dependencies. Memory sizes follow exactly from published model configs. Latency, throughput and cost are estimates from dense GPU datasheet peaks, an assumed 55% use of compute and 70% use of memory bandwidth, and an example hourly price, all of which can be changed.

## How close the numbers are

Checked on 2026-12-31 against published sources ([script, sources and raw results](https://github.com/MAZIYEkd/MAZIYEkd.github.io/tree/main/evidence/kv_lab)):

| Check | Result |
| --- | --- |
| Model dimensions, nine models | 71 of 71 fields equal to the published configs |
| KV-cache bytes per token | equal for 9 of 9 models |
| Time per output token against NVIDIA's TensorRT-LLM figures on H100, light load (2 requests/s, 6 settings) | estimate 14.5% too short at the median |
| Same, all published loads (36 settings) | estimate 30.5% too short at the median, up to 96.5% under full load |

Read the latency figures as a lower bound: every published value is slower.

## Core Equations

- **Weight storage per GPU** (with tensor parallelism `tp`):
  - `bf16`: `2.0` bytes/param
  - `fp8` / `int8`: `1.0` byte/param
  - `int4` (symmetric group-wise, FP16 scale): `0.5 + 2.0 / group_size` bytes/param (`0.515625` B/param at `g=128`, or `4.125` bits/param)
- **KV-cache bytes per token (full model)**:
  - MHA / GQA / MQA: `2 * n_layers * n_kv_heads * head_dim * bytes_per_elem`
  - DeepSeek-V3 MLA: `(kv_lora_rank + qk_rope_head_dim) * n_layers * bytes_per_elem` (`576 * 61 * 2 = 70,272 B/tok` in BF16 — **56.9×** less than the same model would need with 128 uncompressed heads, and 4.7× less than Llama 3.1 70B)
- **Roofline ridge point**:
  - `nominal_ridge = peak_FLOP/s / peak_BW_B/s`
  - `effective_ridge = (peak_FLOP/s * MFU) / (peak_BW_B/s * bw_util)`
- **Phase latency**:
  - `TTFT = max(prefill_FLOPs / eff_FLOP/s, prefill_bytes / eff_BW)`
  - `TPOT = max(decode_FLOPs / eff_FLOP/s, decode_bytes / eff_BW)`
  - `throughput = batch_size / TPOT`
- **Share of MoE weights read per decode step**:
  - `routed = (params - active_params) / (1 - K/E)`, `always_read = params - routed`
  - `bytes_read = always_read + routed * (1 - (1 - K/E)^B)` for `B` sequences under uniform routing

## CLI Usage

```bash
python -m kv_lab calc --model llama-3.1-70b --gpu h100-sxm-80gb --tp 2 --ctx 8192 --batch 8 --quant fp8
python -m kv_lab compare --tp 8 --ctx 8192 --batch 8 --quant fp8
python -m kv_lab paged --steps 16
```

Sample output (`Llama 3.1 70B` on `2x H100 SXM 80GB`, FP8, `ctx=8192`, `batch=8`):

| Metric | Value |
| --- | ---: |
| KV / token (full model) | `160.0 KiB` (`8.0×` vs naive MHA) |
| Weights / GPU | `32.88 GiB` |
| KV Cache / GPU | `5.00 GiB` |
| Runtime + Activations / GPU | `2.00 GiB` |
| Total Used / Capacity | `39.88 / 80.00 GiB` (`49.8%`) |
| Max batch @ `ctx=8192` | `61` |
| Max ctx @ `batch=8` | `73,931 tok` |
| Decode AI / TPOT / Throughput | `16.0 FLOP/B` · `17.34 ms/tok` · `461.3 tok/s` |
| Est. cost | `$3.61 / 1M output tok` |

Sample comparison (`8x H100 SXM 80GB`, FP8, `ctx=8192`, `batch=8`):

| Model | KV/tok | vs MHA | Used GiB/GPU | Status | TPOT (ms) | tok/s | $/1M |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Llama 3.1 8B | `64.0 KiB` | `4.0×` | `2.56` | FITS | `0.66` | `12,177` | `$0.55` |
| Llama 3.1 70B | `160.0 KiB` | `8.0×` | `10.72` | FITS | `4.34` | `1,845` | `$3.61` |
| Qwen 2.5 7B | `28.0 KiB` | `7.0×` | `2.43` | FITS | `0.51` | `15,799` | `$0.42` |
| Qwen 2.5 72B | `160.0 KiB` | `8.0×` | `10.96` | FITS | `4.45` | `1,799` | `$3.71` |
| DeepSeek-V3 (MLA) | `34.3 KiB` | `56.9×` | `81.48` | OOM | `8.83` | `906` | `$7.36` |

## Assumptions and limits

1. **Dense Tensor Core peaks only.** Datasheet figures exclude the 2:4 structured sparsity numbers. The defaults of 55% MFU and 70% bandwidth use are assumptions, not measurements.
2. **No kernel launch or collective latency.** The analytical roofline omits Python dispatch overhead, NCCL all-reduce latency across TP ranks (substantial on PCIe-only cards such as L40S, L4, and RTX 4090), and page-table lookup costs.
3. **Approximated runtime & activation scratch.** Overhead uses a `1 GiB` CUDA context baseline plus a capped chunked-prefill activation window (`2,048` tokens). Actual vLLM/SGLang footprints depend on CUDA Graph captures and allocator block sizes.
4. **MoE routing & sliding-window attention.** DeepSeek-V3 estimates the routed experts read per decode step as `1 - (1 - K/E)^B` under uniform routing; real routing is uneven. Gemma 2 reports a full-attention upper bound; actual models alternate 4,096-token sliding-window local layers.
5. **What was not checked.** The specs of the RTX 4090 and M4 Max, power draw and hourly prices have not been compared with a source.
6. **Out of scope.** Speculative decoding, prefix caching, disaggregated prefill/decode pools, and FlashAttention tiling IO are not modeled here.

## Development

```bash
# Python tests & CLI (stdlib only + pytest)
python -m pytest -v
python -m kv_lab calc --model deepseek-v3-mla --gpu h100-sxm-80gb --tp 8 --quant bf16

# Web interactive lab (React 18 + TypeScript + Vite)
cd web
npm install
npm run dev
npm run build
```

## Suite

- [Home](https://maziyekd.github.io/)
- [kv-lab](https://maziyekd.github.io/kv-lab/) · [trace-diff](https://maziyekd.github.io/trace-diff/) · [aegis-flow](https://maziyekd.github.io/aegis-flow/) · [prism-rag](https://maziyekd.github.io/prism-rag/) · [sentinel-eval](https://maziyekd.github.io/sentinel-eval/)

Built by **MA ZIYE** (M.S. Student @ Kyushu University).
