"""Fused signed lexicographic membership for sorted multi-limb determinants."""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None


if triton is not None:

    @triton.jit(do_not_specialize=["row_count"])
    def _lookup_kernel(
        rows,
        queries,
        hits,
        indices,
        query_count,
        row_count,
        limbs: tl.constexpr,
        steps: tl.constexpr,
        block: tl.constexpr,
    ):
        lane = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
        active = lane < query_count
        words = ()
        for limb in tl.static_range(limbs):
            words += (tl.load(queries + limbs * lane + limb, active, other=0),)
        past = tl.full((block,), 0, tl.int64)
        for step in tl.static_range(steps):
            probe = past + (1 << (steps - 1 - step))
            valid = active & (probe <= row_count)
            pos = limbs * (probe - 1)
            last = tl.load(rows + pos + (limbs - 1), valid, other=0)
            take = last <= words[limbs - 1]
            for offset in tl.static_range(2, limbs + 1):
                word = tl.load(rows + pos + (limbs - offset), valid, other=0)
                take = (word < words[limbs - offset]) | ((word == words[limbs - offset]) & take)
            past = tl.where(valid & take, probe, past)
        uid = tl.maximum(past - 1, 0)
        match = tl.load(rows + limbs * uid, active, other=0) == words[0]
        for limb in tl.static_range(1, limbs):
            match &= tl.load(rows + limbs * uid + limb, active, other=0) == words[limb]
        tl.store(indices + lane, uid, active)
        tl.store(hits + lane, match, active)


def _supports_lookup(rows: Tensor, shape: torch.Size) -> bool:
    return (
        triton is not None
        and torch.version.cuda is not None
        and rows.is_cuda
        and len(shape) == 2
        and shape[1] >= 2
        and shape[0] > 0
        and rows.dtype == torch.int64
        and rows.is_contiguous()
    )


def supports_multilimb_lookup(rows: Tensor) -> bool:
    """Select contiguous, nonempty int64 tables with at least two limbs on NVIDIA GPUs."""
    return _supports_lookup(rows, rows.shape)


def lookup_multilimb_triton(rows: Tensor, queries: Tensor) -> tuple[Tensor, Tensor]:
    """Return hits and clamped predecessor indices for same-device int64 query rows."""
    shape = rows.shape
    if (
        len(shape) != 2
        or queries.ndim != 2
        or queries.size(1) != shape[1]
        or queries.dtype != torch.int64
    ):
        raise ValueError("Queries must match the table's row shape and have dtype int64")
    if queries.device != rows.device:
        raise ValueError("Queries and rows must use the same device")
    if not _supports_lookup(rows, shape):
        raise ValueError(
            "Lookup requires a nonempty contiguous int64 CUDA table with at least two limbs and Triton"
        )
    row_count, limbs = shape
    count = queries.size(0)
    hits = torch.empty(count, dtype=torch.bool, device=rows.device)
    indices = torch.empty(count, dtype=torch.int64, device=rows.device)
    if count:
        block = 128
        with torch.cuda.device(rows.device):
            _lookup_kernel[(triton.cdiv(count, block),)](
                rows,
                queries.contiguous(),
                hits,
                indices,
                count,
                row_count,
                limbs,
                row_count.bit_length(),
                block,
            )
    return hits, indices
