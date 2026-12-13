"""Bounded positive certificates for a determinant excitation graph.

An edge joins fixed-particle-number rows whose total XOR popcount is at most
four. A pair basis has two spin sectors; a spinless basis has one sector of
arbitrary width. Only existing rows participate in paths. A failed or resource-
limited search is inconclusive and must retain the full component analysis.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import os
from typing import Any

import numpy as np
import torch
from torch import Tensor

from torch_sci_solver.torch_impl.helpers import _popcount_u64

_MASKS = tuple(sum(1 << bit for bit in range(group, 64, 5)) for group in range(5))
# One projected-key table. It bounds the certificate's sorted lookup scratch,
# independently of the determinant count.
_INDEX_BYTES = 64 << 20
# Total certificate budget: reached-state bits, projected keys and probe rows.
_BUDGET_BYTES = 256 << 20
# Every CUDA connectivity route reserves this beyond its forest/state and
# enumerator workspace for overlapping allocator and collective temporaries.
CONNECTIVITY_HEADROOM_BYTES = 128 << 20
_MAX_COMPARISONS = 1 << 27
_MAX_ROUNDS = 16
_MAX_NEIGHBORS = 128
_INDEX_MIN_PAIRS = 1_000_000
_ROWS = 65_536
_BLOCK = 128

try:
    import triton
    import triton.language as tl

    from torch_sci_solver.torch_impl.mult_triton import _mask_below64, _popc64

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001 - a broken optional install must retain the portable path
    _HAVE_TRITON = False


def _signed(word: int) -> int:
    """Represent an unsigned bit pattern as a signed Torch integer."""
    return word - (1 << 64) if word >= 1 << 63 else word


def _mix(limb: int) -> int:
    """Use distinct odd multipliers; collisions are checked by the exact predicate."""
    return (0x9E3779B97F4A7C15 + 2 * limb) & ((1 << 64) - 1)


if _HAVE_TRITON:

    @triton.jit
    def _distance(
        A,
        B,
        left,
        right,
        valid,
        NA: tl.constexpr,
        NB: tl.constexpr,
        AS0: tl.constexpr,
        AS1: tl.constexpr,
        BS0: tl.constexpr,
        BS1: tl.constexpr,
    ):
        distance = tl.full(left.shape, 0, tl.int32)
        for limb in tl.static_range(NA):
            x = tl.load(A + left * AS0 + limb * AS1, valid, other=0)
            y = tl.load(A + right * AS0 + limb * AS1, valid, other=0)
            distance += _popc64(x ^ y).to(tl.int32)
        for limb in tl.static_range(NB):
            x = tl.load(B + left * BS0 + limb * BS1, valid, other=0)
            y = tl.load(B + right * BS0 + limb * BS1, valid, other=0)
            distance += _popc64(x ^ y).to(tl.int32)
        return distance

    @triton.jit
    def _projection(
        A,
        B,
        rows,
        valid,
        MASK: tl.constexpr,
        NA: tl.constexpr,
        NB: tl.constexpr,
        AS0: tl.constexpr,
        AS1: tl.constexpr,
        BS0: tl.constexpr,
        BS1: tl.constexpr,
    ):
        key = tl.full(rows.shape, 0, tl.uint64)
        for limb in tl.static_range(NA):
            word = tl.load(A + rows * AS0 + limb * AS1, valid, other=0).to(tl.uint64)
            factor = (0x9E3779B97F4A7C15 + 2 * limb) & 0xFFFFFFFFFFFFFFFF
            key ^= (word & MASK) * factor
        for limb in tl.static_range(NB):
            word = tl.load(B + rows * BS0 + limb * BS1, valid, other=0).to(tl.uint64)
            factor = (0x9E3779B97F4A7C15 + 2 * (NA + limb)) & 0xFFFFFFFFFFFFFFFF
            key ^= (word & MASK) * factor
        return key.to(tl.int64)

    @triton.jit
    def _reference_kernel(
        A,
        B,
        Match,
        N,
        PA: tl.constexpr,
        PB: tl.constexpr,
        NA: tl.constexpr,
        NB: tl.constexpr,
        AS0: tl.constexpr,
        AS1: tl.constexpr,
        BS0: tl.constexpr,
        BS1: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        equal = row < N
        for limb in tl.static_range(NA):
            bits = tl.minimum(64, tl.maximum(0, PA - 64 * limb))
            expected = _mask_below64(bits).to(tl.int64)
            equal &= tl.load(A + row * AS0 + limb * AS1, row < N, other=0) == expected
        for limb in tl.static_range(NB):
            bits = tl.minimum(64, tl.maximum(0, PB - 64 * limb))
            expected = _mask_below64(bits).to(tl.int64)
            equal &= tl.load(B + row * BS0 + limb * BS1, row < N, other=0) == expected
        tl.store(Match + row, equal, row < N)

    @triton.jit
    def _probe_kernel(
        A,
        B,
        Reached,
        Frontier,
        Keys,
        Orders,
        New,
        Counts,
        START,
        STOP,
        F,
        LIMIT,
        NA: tl.constexpr,
        NB: tl.constexpr,
        AS0: tl.constexpr,
        AS1: tl.constexpr,
        BS0: tl.constexpr,
        BS1: tl.constexpr,
        INDEXED: tl.constexpr,
        M0: tl.constexpr,
        M1: tl.constexpr,
        M2: tl.constexpr,
        M3: tl.constexpr,
        M4: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Find one witnessed edge per row without emitting excitation metadata."""
        block = tl.program_id(0).to(tl.int64)
        row = START + block * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        valid = row < STOP
        active = valid & (tl.load(Reached + row, valid, other=1) == 0)
        hit = row < 0
        checked = tl.full((BLOCK,), 0, tl.int32)
        if INDEXED:
            masks = (M0, M1, M2, M3, M4)
            lows, highs = (), ()
            bucket_size = tl.full((BLOCK,), 0, tl.int64)
            for group in tl.static_range(5):
                query = _projection(A, B, row, valid, masks[group], NA, NB, AS0, AS1, BS0, BS1)
                lo = tl.full((BLOCK,), 0, tl.int64)
                hi = tl.full((BLOCK,), F, tl.int64)
                while tl.max(hi - lo, 0) > 0:
                    mid = (lo + hi) // 2
                    value = tl.load(Keys + group * F + mid, mid < F, other=0)
                    less = value < query
                    searching = lo < hi
                    lo = tl.where(searching & less, mid + 1, lo)
                    hi = tl.where(searching & (less == 0), mid, hi)
                lower = lo
                hi = tl.full((BLOCK,), F, tl.int64)
                while tl.max(hi - lo, 0) > 0:
                    mid = (lo + hi) // 2
                    value = tl.load(Keys + group * F + mid, mid < F, other=0)
                    less_equal = value <= query
                    searching = lo < hi
                    lo = tl.where(searching & less_equal, mid + 1, lo)
                    hi = tl.where(searching & (less_equal == 0), mid, hi)
                lows, highs = lows + (lower,), highs + (lo,)
                bucket_size += lo - lower
            use_index = bucket_size < F
        for group in tl.static_range(5 if INDEXED else 1):
            if INDEXED:
                pos = tl.where(use_index, lows[group], 0 if group == 0 else F)
                stop = tl.where(use_index, highs[group], F)
            else:
                pos = tl.full((BLOCK,), 0, tl.int64)
                stop = tl.full((BLOCK,), F, tl.int64)
            searching = active & (hit == 0) & (checked < LIMIT) & (pos < stop)
            while tl.max(searching.to(tl.int32), 0) > 0:
                if INDEXED:
                    index = tl.load(Orders + group * F + pos, searching & use_index, other=0)
                    index = tl.where(use_index, index, pos)
                else:
                    index = pos
                neighbor = tl.load(Frontier + index, searching, other=0)
                distance = _distance(A, B, row, neighbor, searching, NA, NB, AS0, AS1, BS0, BS1)
                hit |= searching & (distance <= 4)
                checked += searching.to(tl.int32)
                pos += 1
                searching = active & (hit == 0) & (checked < LIMIT) & (pos < stop)
        tl.store(New + row, hit.to(tl.uint8), valid)
        tl.store(Counts + block, tl.sum(checked.to(tl.int64), 0))


def _cpu_projection(sectors: tuple[np.ndarray, ...], rows: np.ndarray, group: int) -> np.ndarray:
    """Hash one of five disjoint bit groups across every sector and limb."""
    key = np.zeros(rows.size, dtype=np.uint64)
    offset = 0
    for sector in sectors:
        for limb in range(sector.shape[1]):
            key ^= (sector[rows, limb] & np.uint64(_MASKS[group])) * np.uint64(_mix(offset))
            offset += 1
    return key


def _cpu_probe(
    sectors: tuple[np.ndarray, ...],
    reached: np.ndarray,
    frontier: np.ndarray,
    start: int,
    stop: int,
    limit: int,
) -> tuple[np.ndarray, int]:
    """Use bounded row arrays and early exits, never a row-by-frontier matrix."""
    indexed = (stop - start) * frontier.size >= _INDEX_MIN_PAIRS
    keys = orders = None
    if indexed:
        keys = np.empty((5, frontier.size), dtype=np.uint64)
        orders = np.empty((5, frontier.size), dtype=np.int64)
        for group in range(5):
            values = _cpu_projection(sectors, frontier, group)
            order = np.argsort(values)
            keys[group], orders[group] = values[order], order
    result = np.zeros(reached.size, dtype=np.uint8)
    comparisons = 0
    for first in range(start, stop, _ROWS):
        rows = np.arange(first, min(first + _ROWS, stop))
        rows = rows[~reached[rows]]
        hit = np.zeros(rows.size, dtype=bool)
        checked = np.zeros(rows.size, dtype=np.int32)
        lows = highs = None
        if indexed:
            lows, highs = [], []
            for group in range(5):
                query = _cpu_projection(sectors, rows, group)
                lows.append(np.searchsorted(keys[group], query, side="left"))
                highs.append(np.searchsorted(keys[group], query, side="right"))
            use_index = sum(hi - lo for lo, hi in zip(lows, highs)) < frontier.size
        for group in range(5 if indexed else 1):
            if indexed:
                pos = np.where(use_index, lows[group], 0 if group == 0 else frontier.size)
                end = np.where(use_index, highs[group], frontier.size)
            else:
                pos, end = np.zeros(rows.size, dtype=np.int64), frontier.size
            while (active := np.flatnonzero(~hit & (checked < limit) & (pos < end))).size:
                slots = pos[active]
                if indexed:
                    slots = np.where(use_index[active], orders[group, slots], slots)
                neighbors = frontier[slots]
                distance = np.zeros(active.size, dtype=np.int32)
                for sector in sectors:
                    for limb in range(sector.shape[1]):
                        xor = sector[rows[active], limb] ^ sector[neighbors, limb]
                        count = (
                            np.bitwise_count(xor)
                            if hasattr(np, "bitwise_count")
                            else _popcount_u64(xor)
                        )
                        distance += count.astype(np.int32)
                hit[active] |= distance <= 4
                checked[active] += 1
                pos[active] += 1
            # Every row is done once a witness is found or its work limit is exhausted.
        result[rows] = hit
        comparisons += int(checked.sum())
    return result, comparisons


def _gpu_index(sectors: tuple[Tensor, ...], frontier: Tensor) -> tuple[Tensor, Tensor]:
    """Build a bounded transient index; it is released after this frontier round."""
    keys = torch.empty((5, frontier.numel()), dtype=torch.int64, device=frontier.device)
    orders = torch.empty_like(keys)
    for group in range(5):
        key = torch.zeros_like(frontier)
        offset = 0
        for sector in sectors:
            for limb in range(sector.shape[1]):
                key ^= (sector[frontier, limb] & _signed(_MASKS[group])) * _signed(_mix(offset))
                offset += 1
        values, order = key.sort()
        keys[group], orders[group] = values, order
    return keys, orders


def _collective(tensor: Tensor, context: Any, operation: str) -> Tensor:
    """Keep decisions and reached rows identical on every rank of the solver group."""
    if context is not None and context.world_size > 1:
        import torch.distributed as dist

        op = {"min": dist.ReduceOp.MIN, "max": dist.ReduceOp.MAX, "sum": dist.ReduceOp.SUM}[
            operation
        ]
        dist.all_reduce(tensor, op=op, group=context.group)
    return tensor


def _frontier(mask: Tensor, cap: int) -> Tensor:
    """Collect a bounded subset without allocating a full length-N int64 index array."""
    parts = []
    count = 0
    for start in range(0, mask.numel(), _ROWS):
        indices = torch.nonzero(mask[start : start + _ROWS], as_tuple=True)[0]
        indices = indices[: cap - count] + start
        parts.append(indices)
        count += indices.numel()
        if count == cap:
            break
    return torch.cat(parts)


def is_connected(
    strings: tuple[Tensor, ...],
    n_particles: tuple[int, ...],
    *,
    context: Any = None,
    budget_bytes: int = _BUDGET_BYTES,
    stats: dict | None = None,
    use_triton: bool = True,
) -> bool:
    """Prove the fixed-particle-number excitation graph is one component.

    Hartree--Fock (lowest occupied orbitals) is preferred when present; otherwise
    row zero seeds the search. This changes no Davidson seed. A direct seed pass
    provides an O(N) certificate for a star. Subsequent rounds explore witnessed
    paths through existing rows only. Five disjoint bit projections cannot miss
    an edge of distance <= 4 before work limits are applied; exact popcounts
    reject every hash collision. Limits can omit edges, never invent them.

    True is a positive structural-connectivity certificate. False means only
    that the existing component analysis must run. The masks, bounded frontier
    and index are transient. CUDA runs only with optional NVIDIA Triton; low
    memory and other GPU backends bypass the optimization collectively.
    With ``use_triton=False``, CUDA defers to full Torch component analysis;
    the CPU certificate remains available.
    """
    if len(strings) not in (1, 2) or len(strings) != len(n_particles):
        raise ValueError("Supply one spinless sector or two paired spin sectors")
    sectors = tuple(s[:, None] if s.ndim == 1 else s for s in strings)
    a = sectors[0]
    n = a.shape[0]
    if any(
        s.ndim != 2 or s.shape[0] != n or s.dtype != torch.int64 or s.device != a.device
        for s in sectors
    ):
        raise ValueError("Sectors must be row-aligned int64 strings on one device")
    if stats is not None:
        stats.update(proved=False, rounds=0, comparisons=0, hf_present=False)
    if n <= 1:
        if stats is not None:
            stats["proved"] = True
        return True
    interpreter = os.environ.get("TRITON_INTERPRET") == "1"
    gpu = use_triton and _HAVE_TRITON and ((a.is_cuda and torch.version.hip is None) or interpreter)
    budget = min(int(budget_bytes), _BUDGET_BYTES)
    state_bytes = 4 * n + 8 * ((n + _BLOCK - 1) // _BLOCK)
    if not gpu:
        # Row-local NumPy queries, exact probes and their indexing temporaries.
        state_bytes += 256 * min(n, _ROWS)
    index_bytes = min(_INDEX_BYTES, budget - state_bytes)
    ready = (a.device.type == "cpu" or gpu) and index_bytes >= 160
    if a.is_cuda and ready:
        free, _ = torch.cuda.mem_get_info(a.device)
        reusable = max(
            0, torch.cuda.memory_reserved(a.device) - torch.cuda.memory_allocated(a.device)
        )
        ready = free + reusable >= state_bytes + index_bytes + CONNECTIVITY_HEADROOM_BYTES
    vote = torch.tensor(int(ready), dtype=torch.int32, device=a.device)
    if not int(_collective(vote, context, "min")):
        return False
    cap = max(1, index_bytes // 160)
    b = sectors[1] if len(sectors) == 2 else a
    shape = (
        a.shape[1],
        b.shape[1] if len(sectors) == 2 else 0,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
    )
    reached = torch.zeros(n, dtype=torch.bool, device=a.device)
    if gpu:
        _reference_kernel[(triton.cdiv(n, _BLOCK),)](
            a,
            b,
            reached,
            n,
            n_particles[0],
            n_particles[-1],
            *shape,
            _BLOCK,
        )
        hf_present = bool(reached.any())
        seed = int(reached.view(torch.uint8).argmax()) if hf_present else 0
    else:
        arrays = tuple(s.detach().numpy().view(np.uint64) for s in sectors)
        seed, hf_present = 0, False
        for start in range(0, n, _ROWS):
            match = np.ones(min(_ROWS, n - start), dtype=bool)
            for sector, particles in zip(arrays, n_particles):
                for limb in range(sector.shape[1]):
                    bits = min(64, max(0, particles - 64 * limb))
                    match &= sector[start : start + _ROWS, limb] == np.uint64((1 << bits) - 1)
            if match.any():
                seed, hf_present = start + int(match.argmax()), True
                break
    reached.zero_()
    reached[seed] = True
    frontier = torch.tensor([seed], dtype=torch.int64, device=a.device)
    rank = 0 if context is None else context.rank
    size = 1 if context is None else context.world_size
    start, stop = n * rank // size, n * (rank + 1) // size
    remaining = _MAX_COMPARISONS
    for round_index in range(_MAX_ROUNDS):
        unreached = n - int(reached.sum())
        limit = min(_MAX_NEIGHBORS, remaining // max(1, unreached))
        if limit == 0:
            break
        if gpu:
            indexed = unreached * frontier.numel() >= _INDEX_MIN_PAIRS
            keys, orders = _gpu_index(sectors, frontier) if indexed else (frontier, frontier)
            new = torch.zeros(n, dtype=torch.uint8, device=a.device)
            counts = torch.zeros(
                triton.cdiv(stop - start, _BLOCK), dtype=torch.int64, device=a.device
            )
            if stop > start:
                _probe_kernel[(counts.numel(),)](
                    a,
                    b,
                    reached,
                    frontier,
                    keys,
                    orders,
                    new,
                    counts,
                    start,
                    stop,
                    frontier.numel(),
                    limit,
                    *shape,
                    indexed,
                    *_MASKS,
                    _BLOCK,
                )
            work = counts.sum()
            del keys, orders, counts
        else:
            found, comparisons = _cpu_probe(
                arrays, reached.numpy(), frontier.numpy(), start, stop, limit
            )
            new = torch.from_numpy(found)
            work = torch.tensor(comparisons, dtype=torch.int64)
        _collective(new, context, "max")
        work = int(_collective(work, context, "sum"))
        remaining -= work
        reached |= new.bool()
        if stats is not None:
            stats.update(
                rounds=round_index + 1,
                comparisons=_MAX_COMPARISONS - remaining,
                hf_present=hf_present,
                seed=seed,
                backend="triton" if gpu else "numpy",
            )
        if bool(reached.all()):
            if stats is not None:
                stats["proved"] = True
            return True
        if not bool(new.any()):
            break
        frontier = _frontier(new, cap)
    return False
