"""Deterministic PagedAttention vs Contiguous KV-Cache block allocator simulator.

Both allocators manage the exact same token pool capacity (default 512 tokens
with block_size=16, i.e., 32 physical blocks) and receive the exact same
sequence arrival / decode / completion workload so comparisons are strictly fair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Request:
    req_id: int
    prompt_len: int
    reserved_max_len: int
    target_output_len: int
    current_len: int = 0
    finished: bool = False
    arrival_step: int = 0

    @property
    def target_total_len(self) -> int:
        return min(self.reserved_max_len, self.prompt_len + self.target_output_len)


@dataclass(frozen=True)
class AllocatorMetrics:
    pool_tokens: int
    used_tokens: int
    reserved_tokens: int
    internal_wasted_tokens: int
    external_wasted_tokens: int
    total_wasted_tokens: int
    internal_frag_pct: float
    external_frag_pct: float
    waste_pct: float
    active_requests: int
    completed_requests: int
    rejected_requests: int
    peak_concurrent: int


@dataclass(frozen=True)
class ContiguousSegment:
    req_id: int
    start: int
    reserved: int
    used: int


@dataclass(frozen=True)
class SimulationSnapshot:
    step: int
    pool_tokens: int
    block_size: int
    contiguous_segments: tuple[ContiguousSegment, ...]
    paged_block_owners: tuple[int | None, ...]
    paged_block_used: tuple[int, ...]
    contiguous: AllocatorMetrics
    paged: AllocatorMetrics


# Deterministic workload resembling real LLM traffic: short prompts, varied decode tails,
# and conservative max_len reservations that mirror pre-PagedAttention serving engines.
DEFAULT_WORKLOAD: tuple[tuple[int, int, int], ...] = (
    # (prompt_len, reserved_max_len, target_output_len)
    (28, 128, 18),
    (36, 96, 20),
    (44, 144, 24),
    (20, 80, 14),
    (52, 160, 28),
    (24, 96, 12),
    (40, 112, 22),
    (18, 64, 16),
    (32, 128, 26),
    (48, 144, 19),
    (22, 80, 15),
    (38, 112, 21),
)


class PagedSimulation:
    """Side-by-side deterministic simulator for Contiguous vs Paged KV allocation."""

    def __init__(
        self,
        pool_tokens: int = 512,
        block_size: int = 16,
        bytes_per_token: float = 16384.0,
    ) -> None:
        if pool_tokens % block_size != 0:
            raise ValueError("pool_tokens must be a multiple of block_size")
        self.pool_tokens = pool_tokens
        self.block_size = block_size
        self.num_blocks = pool_tokens // block_size
        self.bytes_per_token = bytes_per_token
        self.step_count = 0
        self._next_req_id = 1
        self._workload_cursor = 0

        # Contiguous allocator state: free-list managed via first-fit placement
        self._contig_active: list[tuple[int, int, Request]] = []  # (start, reserved, req)
        self._contig_completed = 0
        self._contig_rejected = 0
        self._contig_peak = 0

        # Paged allocator state: flat physical block pool
        self._paged_owners: list[int | None] = [None] * self.num_blocks
        self._paged_used: list[int] = [0] * self.num_blocks
        self._paged_active: dict[int, Request] = {}
        self._paged_completed = 0
        self._paged_rejected = 0
        self._paged_peak = 0

    def reset(self) -> None:
        self.__init__(self.pool_tokens, self.block_size, self.bytes_per_token)

    def _next_spec(self) -> tuple[int, int, int]:
        spec = DEFAULT_WORKLOAD[self._workload_cursor % len(DEFAULT_WORKLOAD)]
        self._workload_cursor += 1
        return spec

    def _find_contiguous_hole(self, size: int) -> int | None:
        occupied = sorted((start, start + res) for start, res, _ in self._contig_active)
        cursor = 0
        for s, e in occupied:
            if s - cursor >= size:
                return cursor
            cursor = max(cursor, e)
        if self.pool_tokens - cursor >= size:
            return cursor
        return None

    def _largest_contiguous_hole(self) -> int:
        occupied = sorted((start, start + res) for start, res, _ in self._contig_active)
        cursor = 0
        largest = 0
        for s, e in occupied:
            largest = max(largest, s - cursor)
            cursor = max(cursor, e)
        return max(largest, self.pool_tokens - cursor)

    def _free_blocks(self) -> list[int]:
        return [i for i, owner in enumerate(self._paged_owners) if owner is None]

    def _allocate_blocks(self, req_id: int, count: int) -> bool:
        free = self._free_blocks()
        if len(free) < count:
            return False
        for idx in free[:count]:
            self._paged_owners[idx] = req_id
            self._paged_used[idx] = 0
        return True

    def _free_request_blocks(self, req_id: int) -> None:
        for i, owner in enumerate(self._paged_owners):
            if owner == req_id:
                self._paged_owners[i] = None
                self._paged_used[i] = 0

    def _sync_paged_block_fill(self, req: Request) -> None:
        blocks = [i for i, owner in enumerate(self._paged_owners) if owner == req.req_id]
        remaining = req.current_len
        for idx in blocks:
            fill = min(self.block_size, max(0, remaining))
            self._paged_used[idx] = fill
            remaining -= fill

    def add_request(
        self,
        prompt_len: int | None = None,
        reserved_max_len: int | None = None,
        target_output_len: int | None = None,
    ) -> tuple[bool, bool]:
        """Try admitting the same logical request into both allocators.

        Returns (admitted_contiguous, admitted_paged).
        """
        if prompt_len is None or reserved_max_len is None or target_output_len is None:
            dp, dr, do = self._next_spec()
            prompt_len = dp if prompt_len is None else prompt_len
            reserved_max_len = dr if reserved_max_len is None else reserved_max_len
            target_output_len = do if target_output_len is None else target_output_len

        reserved_max_len = max(reserved_max_len, prompt_len)
        req_id = self._next_req_id
        self._next_req_id += 1

        # 1) Contiguous reservation must allocate full reserved_max_len upfront
        admitted_c = False
        start = self._find_contiguous_hole(reserved_max_len)
        if start is not None:
            req_c = Request(
                req_id=req_id,
                prompt_len=prompt_len,
                reserved_max_len=reserved_max_len,
                target_output_len=target_output_len,
                current_len=prompt_len,
                arrival_step=self.step_count,
            )
            self._contig_active.append((start, reserved_max_len, req_c))
            self._contig_peak = max(self._contig_peak, len(self._contig_active))
            admitted_c = True
        else:
            self._contig_rejected += 1

        # 2) PagedAttention only allocates blocks needed for prompt_len initially
        admitted_p = False
        needed_blocks = math.ceil(prompt_len / self.block_size)
        if self._allocate_blocks(req_id, needed_blocks):
            req_p = Request(
                req_id=req_id,
                prompt_len=prompt_len,
                reserved_max_len=reserved_max_len,
                target_output_len=target_output_len,
                current_len=prompt_len,
                arrival_step=self.step_count,
            )
            self._paged_active[req_id] = req_p
            self._sync_paged_block_fill(req_p)
            self._paged_peak = max(self._paged_peak, len(self._paged_active))
            admitted_p = True
        else:
            self._paged_rejected += 1

        return admitted_c, admitted_p

    def step(self, decode_tokens: int = 8, auto_admit: bool = True) -> SimulationSnapshot:
        """Advance both allocators by one decode tick."""
        self.step_count += 1

        # Advance contiguous requests
        still_active_c: list[tuple[int, int, Request]] = []
        for start, res, req in self._contig_active:
            req.current_len = min(req.target_total_len, req.current_len + decode_tokens)
            if req.current_len >= req.target_total_len:
                req.finished = True
                self._contig_completed += 1
            else:
                still_active_c.append((start, res, req))
        self._contig_active = still_active_c

        # Advance paged requests, allocating a new block only on block-boundary crossing
        finished_ids: list[int] = []
        for req_id, req in self._paged_active.items():
            next_len = min(req.target_total_len, req.current_len + decode_tokens)
            cur_blocks = sum(1 for o in self._paged_owners if o == req_id)
            req_blocks = math.ceil(next_len / self.block_size)
            if req_blocks > cur_blocks:
                extra = req_blocks - cur_blocks
                if not self._allocate_blocks(req_id, extra):
                    # Out of free blocks — wait this tick (preemption/stall avoided for determinism)
                    continue
            req.current_len = next_len
            self._sync_paged_block_fill(req)
            if req.current_len >= req.target_total_len:
                req.finished = True
                finished_ids.append(req_id)

        for req_id in finished_ids:
            del self._paged_active[req_id]
            self._free_request_blocks(req_id)
            self._paged_completed += 1

        if auto_admit:
            self.add_request()

        return self.snapshot()

    def snapshot(self) -> SimulationSnapshot:
        # Contiguous metrics
        c_used = sum(req.current_len for _, _, req in self._contig_active)
        c_reserved = sum(res for _, res, _ in self._contig_active)
        c_internal = c_reserved - c_used
        c_free_total = self.pool_tokens - c_reserved
        c_largest_hole = self._largest_contiguous_hole()
        # External fragmentation: unallocated space split into unusable gaps outside largest block
        c_external = max(0, c_free_total - c_largest_hole)
        c_total_wasted = c_internal + c_external
        c_int_pct = (c_internal / c_reserved * 100.0) if c_reserved > 0 else 0.0
        c_ext_pct = (c_external / self.pool_tokens * 100.0) if self.pool_tokens > 0 else 0.0
        c_waste_pct = (c_total_wasted / self.pool_tokens * 100.0) if self.pool_tokens > 0 else 0.0

        contig_metrics = AllocatorMetrics(
            pool_tokens=self.pool_tokens,
            used_tokens=c_used,
            reserved_tokens=c_reserved,
            internal_wasted_tokens=c_internal,
            external_wasted_tokens=c_external,
            total_wasted_tokens=c_total_wasted,
            internal_frag_pct=c_int_pct,
            external_frag_pct=c_ext_pct,
            waste_pct=c_waste_pct,
            active_requests=len(self._contig_active),
            completed_requests=self._contig_completed,
            rejected_requests=self._contig_rejected,
            peak_concurrent=self._contig_peak,
        )

        # Paged metrics (external fragmentation is strictly 0 by construction!)
        p_used = sum(self._paged_used)
        p_reserved = sum(self.block_size for o in self._paged_owners if o is not None)
        p_internal = p_reserved - p_used
        p_external = 0
        p_int_pct = (p_internal / p_reserved * 100.0) if p_reserved > 0 else 0.0
        p_waste_pct = (p_internal / self.pool_tokens * 100.0) if self.pool_tokens > 0 else 0.0

        paged_metrics = AllocatorMetrics(
            pool_tokens=self.pool_tokens,
            used_tokens=p_used,
            reserved_tokens=p_reserved,
            internal_wasted_tokens=p_internal,
            external_wasted_tokens=p_external,
            total_wasted_tokens=p_internal,
            internal_frag_pct=p_int_pct,
            external_frag_pct=0.0,
            waste_pct=p_waste_pct,
            active_requests=len(self._paged_active),
            completed_requests=self._paged_completed,
            rejected_requests=self._paged_rejected,
            peak_concurrent=self._paged_peak,
        )

        segs = tuple(
            ContiguousSegment(req_id=req.req_id, start=start, reserved=res, used=req.current_len)
            for start, res, req in sorted(self._contig_active, key=lambda x: x[0])
        )

        return SimulationSnapshot(
            step=self.step_count,
            pool_tokens=self.pool_tokens,
            block_size=self.block_size,
            contiguous_segments=segs,
            paged_block_owners=tuple(self._paged_owners),
            paged_block_used=tuple(self._paged_used),
            contiguous=contig_metrics,
            paged=paged_metrics,
        )


def run_comparison(steps: int = 16, pool_tokens: int = 512, block_size: int = 16) -> SimulationSnapshot:
    """Run a deterministic head-to-head comparison and return the final snapshot."""
    sim = PagedSimulation(pool_tokens=pool_tokens, block_size=block_size)
    for _ in range(4):
        sim.add_request()
    for _ in range(steps):
        sim.step(decode_tokens=8, auto_admit=True)
    return sim.snapshot()
