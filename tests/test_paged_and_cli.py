"""Unit tests for PagedAttention simulator and CLI entry points."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from kv_lab.cli import main as cli_main
from kv_lab.paged_kv import PagedSimulation, run_comparison


def test_paged_external_fragmentation_is_always_zero() -> None:
    sim = PagedSimulation(pool_tokens=512, block_size=16)
    for _ in range(4):
        sim.add_request()
    for _ in range(25):
        snap = sim.step(decode_tokens=8, auto_admit=True)
        assert snap.paged.external_wasted_tokens == 0
        assert snap.paged.external_frag_pct == 0.0
        # Internal waste per active request is strictly < block_size
        assert snap.paged.internal_wasted_tokens <= snap.paged.active_requests * (sim.block_size - 1)


def test_paged_beats_contiguous_on_waste_and_throughput() -> None:
    snap = run_comparison(steps=20, pool_tokens=512, block_size=16)
    assert snap.paged.waste_pct < snap.contiguous.waste_pct
    assert snap.paged.completed_requests >= snap.contiguous.completed_requests
    assert snap.paged.rejected_requests <= snap.contiguous.rejected_requests


def test_paged_pool_must_be_multiple_of_block_size() -> None:
    with pytest.raises(ValueError):
        PagedSimulation(pool_tokens=500, block_size=16)


def test_paged_reset_clears_state() -> None:
    sim = PagedSimulation(pool_tokens=256, block_size=16)
    sim.add_request(30, 96, 16)
    sim.step()
    sim.reset()
    snap = sim.snapshot()
    assert snap.step == 0
    assert snap.contiguous.active_requests == 0
    assert snap.paged.active_requests == 0
    assert all(o is None for o in snap.paged_block_owners)


def test_paged_deterministic_across_runs() -> None:
    a = run_comparison(steps=12, pool_tokens=512, block_size=16)
    b = run_comparison(steps=12, pool_tokens=512, block_size=16)
    assert a == b


def test_cli_calc_json_and_text(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "calc",
            "--model",
            "llama-3.1-70b",
            "--gpu",
            "h100-sxm-80gb",
            "--tp",
            "2",
            "--ctx",
            "8192",
            "--batch",
            "8",
            "--quant",
            "fp8",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Llama 3.1 70B" in out
    assert "Memory Budget" in out

    rc_json = cli_main(
        [
            "calc",
            "--model",
            "deepseek-v3-mla",
            "--gpu",
            "h100-sxm-80gb",
            "--tp",
            "8",
            "--quant",
            "bf16",
            "--json",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kv_bytes_per_token_total"] == 70272.0

    rc_fp8 = cli_main(
        [
            "calc",
            "--model",
            "deepseek-v3-mla",
            "--gpu",
            "h100-sxm-80gb",
            "--tp",
            "8",
            "--quant",
            "fp8",
            "--json",
        ]
    )
    assert rc_fp8 == 0
    payload_fp8 = json.loads(capsys.readouterr().out)
    assert payload_fp8["kv_bytes_per_token_total"] == 35136.0


def test_cli_compare_and_paged(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["compare", "--models", "llama-3.1-8b,qwen-2.5-7b", "--tp", "1"]) == 0
    cmp_out = capsys.readouterr().out
    assert "Llama 3.1 8B" in cmp_out
    assert "Qwen 2.5 7B" in cmp_out

    assert cli_main(["paged", "--steps", "10", "--json"]) == 0
    paged_data = json.loads(capsys.readouterr().out)
    assert paged_data["paged"]["external_wasted_tokens"] == 0


def test_python_module_cli_subprocess() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "kv_lab", "calc", "--model", "llama-3.1-8b", "--gpu", "rtx-4090-24gb", "--tp", "1", "--quant", "int4"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "FITS" in proc.stdout
