"""Bounded exact excitation forests with GPU discovery and in-place union-find.

Only endpoint chunks and a parent per determinant are stored; no adjacency
graph or integral factors are retained. Distributed discovery assigns each
source to one rank and merges the forests at shared checkpoints.

Notes
-----
Root-only atomic hooking and path shortening follow the union-find approach
of J. Jaiganesh and M. Burtscher, "A High-Performance Connected Components
Implementation for GPUs", HPDC 2018, doi:10.1145/3208040.3208041.
Hooks always decrease a root's index and only join witnessed excitation edges.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import math
import os
from typing import Any

import torch
from torch import Tensor

from torch_sci_solver.torch_impl.connectivity import CONNECTIVITY_HEADROOM_BYTES

_BLOCK = 256
# Fixed discovery scratch cap: endpoint tiles and their prefix/count arrays.
# The exact forest is accounted separately by ``_ready``.
_WORKSPACE_BYTES = 16 << 20
_SOURCE_ROWS = 128
_CHECKPOINT_ROWS = 4096

try:
    import triton
    import triton.language as tl

    from torch_sci_solver.torch_impl.mult_pair_moves_triton import (
        _endpoints,
        _layout,
        _positions_kernel,
    )
    from torch_sci_solver.torch_impl.mult_triton import _popc64

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001 - a broken optional install must retain the portable path
    _HAVE_TRITON = False


def available(strings: Tensor, n_orb: int = 1) -> bool:
    """Keep the portable path for unsupported devices, layouts and orbital widths."""
    return (
        _HAVE_TRITON
        and strings.dtype == torch.int64
        and strings.is_contiguous()
        and 0 < n_orb <= 1024
        and (
            (strings.is_cuda and torch.version.hip is None)
            or os.environ.get("TRITON_INTERPRET") == "1"
        )
    )


if _HAVE_TRITON:

    @triton.jit
    def _root(Parent, vertex, active):
        """Follow decreasing parents while atomically shortening witnessed paths."""
        node = tl.where(active, vertex, 0).to(tl.int64)
        parent = tl.load(Parent + node, active, other=0, volatile=True)
        walking = active & (parent != node)
        while tl.sum(walking.to(tl.int32), 0) > 0:
            grand = tl.load(Parent + parent, walking, other=0, volatile=True)
            tl.atomic_min(Parent + node, grand, walking & (grand != parent), sem="relaxed")
            node = tl.where(walking, parent, node)
            parent = tl.where(walking, grand, parent)
            walking = active & (parent != node)
        return node

    @triton.jit
    def _join(Parent, u, v, active):
        left, right = _root(Parent, u, active), _root(Parent, v, active)
        pending = active & (left != right)
        while tl.sum(pending.to(tl.int32), 0) > 0:
            high = tl.where(pending, tl.maximum(left, right), 0)
            low = tl.where(pending, tl.minimum(left, right), 0)
            # Inactive lanes CAS root zero to itself; a root-zero hook is never needed.
            previous = tl.atomic_cas(Parent + high, high, low, sem="relaxed")
            pending &= previous != high
            left = _root(Parent, previous, pending)
            right = _root(Parent, low, pending)
            pending &= left != right

    @triton.jit
    def _fill_kernel(Output, N, START, STRIDE, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        tl.store(Output + row, START + row * STRIDE, row < N)

    @triton.jit
    def _compress_kernel(Parent, Counts, N, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        root = _root(Parent, row, row < N)
        tl.store(Parent + row, root, row < N)
        tl.store(Counts + tl.program_id(0), tl.sum(((root == row) & (row < N)).to(tl.int64), 0))

    @triton.jit
    def _union_kernel(Parent, U, V, N, BLOCK: tl.constexpr):
        edge = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        u = tl.load(U + edge, edge < N, other=0)
        v = tl.load(V + edge, edge < N, other=0)
        _join(Parent, u, v, edge < N)

    @triton.jit
    def _component_min_kernel(Parent, Labels, Work, N, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        root = tl.load(Parent + row, row < N, other=0)
        label = tl.load(Labels + row, row < N, other=0)
        current = tl.load(Work + root, row < N, other=0, volatile=True)
        tl.atomic_min(Work + root, label, (row < N) & (label < current), sem="relaxed")

    @triton.jit
    def _component_expand_kernel(Parent, Work, N, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        root = tl.load(Parent + row, row < N, other=0)
        value = tl.load(Work + root, row < N, other=0)
        # Roots are left untouched, so all lanes read stable component minima.
        tl.store(Work + row, value, (row < N) & (root != row))

    @triton.jit
    def _different_kernel(A, B, Counts, N, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(A + row, row < N, other=0)
        b = tl.load(B + row, row < N, other=0)
        tl.store(Counts + tl.program_id(0), tl.sum(((a != b) & (row < N)).to(tl.int64), 0))

    @triton.jit
    def _children_kernel(Parent, Children, N, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        root = tl.load(Parent + row, row < N, other=0)
        current = tl.load(Children + root, row < N, other=1, volatile=True)
        tl.atomic_or(Children + root, 1, (row < N) & (root != row) & (current == 0), sem="relaxed")

    @triton.jit
    def _root_flags_kernel(
        Parent,
        Swap,
        Mapping,
        N,
        SWAPPED: tl.constexpr,
        SWAP_STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        root = tl.load(Parent + row, row < N, other=0)
        if SWAPPED:
            mirror = tl.load(Swap + row * SWAP_STRIDE, row < N, other=0)
            root = tl.minimum(root, tl.load(Parent + mirror, row < N, other=0))
        flag = tl.load(Mapping + root, row < N, other=1, volatile=True)
        tl.atomic_or(Mapping + root, 1, (row < N) & (flag == 0), sem="relaxed")

    @triton.jit
    def _encode_isolated_kernel(Parent, Children, Mapping, N, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        root = tl.load(Parent + row, row < N, other=0)
        isolated = tl.load(Children + root, row < N, other=0) == 0
        prefix = tl.load(Mapping + row, row < N, other=0)
        tl.store(Mapping + row, 2 * prefix + isolated.to(tl.int64), row < N)

    @triton.jit
    def _labels_kernel(
        Parent,
        Swap,
        Mapping,
        Labels,
        N,
        SWAPPED: tl.constexpr,
        SWAP_STRIDE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        root = tl.load(Parent + row, row < N, other=0)
        if SWAPPED:
            mirror = tl.load(Swap + row * SWAP_STRIDE, row < N, other=0)
            root = tl.minimum(root, tl.load(Parent + mirror, row < N, other=0))
        label = tl.load(Mapping + root, row < N, other=0) // 2 - 1
        isolated = tl.load(Mapping + row, row < N, other=0) & 1
        tl.store(Labels + row, 2 * label + isolated, row < N)

    @triton.jit
    def _trivial_kernel(Labels, Trivial, N, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        encoded = tl.load(Labels + row, row < N, other=0)
        label, isolated = encoded // 2, encoded & 1
        tl.store(Labels + row, label, row < N)
        current = tl.load(Trivial + label, row < N, other=0, volatile=True)
        tl.atomic_min(
            Trivial + label, 0, (row < N) & (isolated == 0) & (current != 0), sem="relaxed"
        )

    @triton.jit
    def _lookup_move(
        U,
        Positions,
        row,
        source_uid,
        candidate,
        active,
        N,
        NP: tl.constexpr,
        NORB: tl.constexpr,
        LIMBS: tl.constexpr,
        ORDER: tl.constexpr,
        PAIRWISE: tl.constexpr,
    ):
        if PAIRWISE:
            removed = tl.full(candidate.shape, 0, tl.int32)
            added = tl.full(candidate.shape, 0, tl.int32)
            for limb in tl.static_range(LIMBS):
                source = tl.load(U + source_uid * LIMBS + limb).to(tl.int64)
                target = tl.load(U + candidate * LIMBS + limb, active, other=0).to(tl.int64)
                removed += _popc64(source & ~target).to(tl.int32)
                added += _popc64(target & ~source).to(tl.int32)
            return candidate, active & (removed == ORDER) & (added == ORDER)
        else:
            an0, an1, cr0, cr1 = _endpoints(Positions, row, candidate, NP, NORB, ORDER, active)
            lo = tl.full(candidate.shape, 0, tl.int64)
            hi = tl.where(active, N, 0).to(tl.int64)
            while tl.max(hi - lo, 0) > 0:
                mid = (lo + hi) // 2
                less = tl.full(candidate.shape, False, tl.int1)
                equal = tl.full(candidate.shape, True, tl.int1)
                for limb in tl.static_range(LIMBS):
                    source = tl.load(U + source_uid * LIMBS + limb).to(tl.uint64)
                    one = tl.full(candidate.shape, 1, tl.uint64)
                    change = tl.where(an0 // 64 == limb, one << (an0 & 63), 0)
                    change ^= tl.where(cr0 // 64 == limb, one << (cr0 & 63), 0)
                    if ORDER == 2:
                        change ^= tl.where(an1 // 64 == limb, one << (an1 & 63), 0)
                        change ^= tl.where(cr1 // 64 == limb, one << (cr1 & 63), 0)
                    query = (source ^ change).to(tl.int64)
                    value = tl.load(U + mid * LIMBS + limb, mid < N, other=0)
                    less |= equal & (value < query)
                    equal &= value == query
                searching = lo < hi
                lo = tl.where(searching & less, mid + 1, lo)
                hi = tl.where(searching & ~less, mid, hi)
            found = active & (lo < N)
            for limb in tl.static_range(LIMBS):
                source = tl.load(U + source_uid * LIMBS + limb).to(tl.uint64)
                one = tl.full(candidate.shape, 1, tl.uint64)
                change = tl.where(an0 // 64 == limb, one << (an0 & 63), 0)
                change ^= tl.where(cr0 // 64 == limb, one << (cr0 & 63), 0)
                if ORDER == 2:
                    change ^= tl.where(an1 // 64 == limb, one << (an1 & 63), 0)
                    change ^= tl.where(cr1 // 64 == limb, one << (cr1 & 63), 0)
                value = tl.load(U + lo * LIMBS + limb, found, other=0).to(tl.uint64)
                found &= value == (source ^ change)
            return lo, found

    @triton.jit
    def _discover_kernel(
        U,
        Sources,
        Positions,
        Left,
        Right,
        Count,
        N,
        WORK,
        TILES,
        FIRST,
        NP: tl.constexpr,
        NORB: tl.constexpr,
        LIMBS: tl.constexpr,
        ORDER: tl.constexpr,
        PAIRWISE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = FIRST + tl.program_id(0).to(tl.int64)
        row = tile // TILES
        candidate = tile % TILES * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        uid = tl.load(Sources + row).to(tl.int64)
        active = candidate < WORK
        if PAIRWISE:
            active &= candidate > uid
        target, found = _lookup_move(
            U, Positions, row, uid, candidate, active, N, NP, NORB, LIMBS, ORDER, PAIRWISE
        )
        found &= target > uid
        base = tl.atomic_add(Count, tl.sum(found.to(tl.int64), 0), sem="relaxed")
        out = base + tl.cumsum(found.to(tl.int64)) - 1
        tl.store(Left + out, uid, found)
        tl.store(Right + out, target, found)

    @triton.jit
    def _lengths_kernel(U, V, Offsets, Prefix, N, BLOCK: tl.constexpr):
        move = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        u = tl.load(U + move, move < N, other=0)
        v = tl.load(V + move, move < N, other=0)
        nu = tl.load(Offsets + u + 1, move < N, other=0) - tl.load(Offsets + u, move < N, other=0)
        nv = tl.load(Offsets + v + 1, move < N, other=0) - tl.load(Offsets + v, move < N, other=0)
        tl.store(Prefix + move, tl.minimum(nu, nv), move < N)

    @triton.jit
    def _scan_kernel(Values, Sums, N, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(Values + row, row < N, other=0)
        tl.store(Values + row, tl.cumsum(value), row < N)
        tl.store(Sums + tl.program_id(0), tl.sum(value, 0))

    @triton.jit
    def _scan_add_kernel(Values, Sums, N, BLOCK: tl.constexpr):
        tile = tl.program_id(0).to(tl.int64)
        row = tile * BLOCK + tl.arange(0, BLOCK)
        before = tl.load(Sums + tile - 1, tile > 0, other=0)
        value = tl.load(Values + row, row < N, other=0)
        tl.store(Values + row, value + before, row < N)

    @triton.jit
    def _upper_bound(Prefix, value, N):
        lo = tl.full(value.shape, 0, tl.int64)
        hi = tl.full(value.shape, N, tl.int64)
        while tl.max(hi - lo, 0) > 0:
            mid = (lo + hi) // 2
            before = tl.load(Prefix + mid, mid < N, other=0) <= value
            searching = lo < hi
            lo = tl.where(searching & before, mid + 1, lo)
            hi = tl.where(searching & ~before, mid, hi)
        return lo

    @triton.jit
    def _expand_same_kernel(
        Parent,
        U,
        V,
        Prefix,
        Offsets,
        PairIds,
        Spectators,
        MOVES,
        FIRST,
        STOP,
        STRIDE,
        BLOCK: tl.constexpr,
    ):
        flat = FIRST + tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        active = flat < STOP
        move = _upper_bound(Prefix, flat, MOVES)
        u = tl.load(U + move, active, other=0)
        v = tl.load(V + move, active, other=0)
        u0 = tl.load(Offsets + u, active, other=0).to(tl.int64)
        v0 = tl.load(Offsets + v, active, other=0).to(tl.int64)
        nu = tl.load(Offsets + u + 1, active, other=0) - u0
        nv = tl.load(Offsets + v + 1, active, other=0) - v0
        smaller = nu <= nv
        source = tl.where(smaller, u, v)
        target = tl.where(smaller, v, u)
        before = tl.load(Prefix + move - 1, active & (move > 0), other=0)
        source_at = tl.where(smaller, u0, v0) + flat - before
        key = tl.load(Spectators + source_at, active, other=0) + (target - source) * STRIDE
        lo = tl.where(smaller, v0, u0)
        hi = lo + tl.where(smaller, nv, nu)
        end = hi
        while tl.max(hi - lo, 0) > 0:
            mid = (lo + hi) // 2
            value = tl.load(Spectators + mid, active & (mid < end), other=0)
            searching = active & (lo < hi)
            lo = tl.where(searching & (value < key), mid + 1, lo)
            hi = tl.where(searching & (value >= key), mid, hi)
        found = active & (lo < end)
        value = tl.load(Spectators + lo, found, other=0)
        found &= value == key
        bra = tl.load(PairIds + source_at, found, other=0)
        ket = tl.load(PairIds + lo, found, other=0)
        _join(Parent, bra, ket, found)

    @triton.jit
    def _neighbors_kernel(
        U,
        Sources,
        Positions,
        Targets,
        Counts,
        N,
        WORK,
        TILES,
        CAPACITY,
        NP: tl.constexpr,
        NORB: tl.constexpr,
        LIMBS: tl.constexpr,
        PAIRWISE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        tile = tl.program_id(0).to(tl.int64)
        row = tile // TILES
        candidate = tile % TILES * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        uid = tl.load(Sources + row).to(tl.int64)
        target, found = _lookup_move(
            U, Positions, row, uid, candidate, candidate < WORK, N, NP, NORB, LIMBS, 1, PAIRWISE
        )
        base = tl.atomic_add(Counts + row, tl.sum(found.to(tl.int64), 0), sem="relaxed")
        slot = base + tl.cumsum(found.to(tl.int64)) - 1
        tl.store(Targets + row * CAPACITY + slot, target, found)

    @triton.jit
    def _cross_counts_kernel(A, B, Prefix, N, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        a = tl.load(A + row, row < N, other=0)
        b = tl.load(B + row, row < N, other=0)
        tl.store(Prefix + row, a * b, row < N)

    @triton.jit
    def _cross_kernel(
        Parent,
        A,
        B,
        BCount,
        Prefix,
        PairKeys,
        ROWS,
        FIRST_PAIR,
        PAIR_STRIDE,
        A_CAP,
        B_CAP,
        M_B,
        N,
        FIRST,
        STOP,
        BLOCK: tl.constexpr,
    ):
        flat = FIRST + tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        active = flat < STOP
        row = _upper_bound(Prefix, flat, ROWS)
        before = tl.load(Prefix + row - 1, active & (row > 0), other=0)
        b_count = tl.load(BCount + row, active, other=1)
        position = flat - before
        a_slot, b_slot = position // b_count, position % b_count
        a = tl.load(A + row * A_CAP + a_slot, active, other=0)
        b = tl.load(B + row * B_CAP + b_slot, active, other=0)
        query = a * M_B + b
        lo = tl.full((BLOCK,), 0, tl.int64)
        hi = tl.where(active, N, 0).to(tl.int64)
        while tl.max(hi - lo, 0) > 0:
            mid = (lo + hi) // 2
            key = tl.load(PairKeys + mid, active & (mid < N), other=0)
            searching = lo < hi
            lo = tl.where(searching & (key < query), mid + 1, lo)
            hi = tl.where(searching & (key >= query), mid, hi)
        found = active & (lo < N)
        key = tl.load(PairKeys + lo, found, other=0)
        bra = FIRST_PAIR + row * PAIR_STRIDE
        found &= (key == query) & (lo > bra)
        _join(Parent, bra, lo, found)


def _fill(output: Tensor, start: int = 0, stride: int = 1) -> None:
    _fill_kernel[(triton.cdiv(output.numel(), _BLOCK),)](
        output,
        output.numel(),
        start,
        stride,
        _BLOCK,
    )


def compress(parent: Tensor) -> int:
    """Compress in place and count roots with only one scalar returned to the host."""
    if not parent.numel():
        return 0
    counts = torch.empty(
        triton.cdiv(parent.numel(), _BLOCK), dtype=torch.int64, device=parent.device
    )
    _compress_kernel[(counts.numel(),)](parent, counts, parent.numel(), _BLOCK)
    return int(counts.sum())


def union_edges(parent: Tensor, u: Tensor, v: Tensor) -> Tensor:
    """Merge an endpoint chunk exactly without allocating per-edge root/filter arrays."""
    if u.numel():
        _union_kernel[(triton.cdiv(u.numel(), _BLOCK),)](parent, u, v, u.numel(), _BLOCK)
    compress(parent)
    return parent


def _merge_label_dtype(n: int) -> torch.dtype:
    """Keep both determinant IDs and the empty-component sentinel ``n`` exact."""
    return torch.int32 if n <= torch.iinfo(torch.int32).max else torch.int64


def merge_forests(parent: Tensor, context: Any) -> Tensor:
    """Merge ranks exactly with narrow scratch labels and a connected-component exit.

    The caller's int64 parent buffer is retained. The two temporary buffers
    hold only determinant IDs and sentinel ``n``, so int32 is exact below
    2**31 determinants and halves their memory and collective payload.
    """
    if not parent.numel() or context is None or context.world_size <= 1:
        compress(parent)
        return parent
    from torch_sci_solver.torch_impl.hamiltonian_blocks import all_reduce_fn

    reduce_min = all_reduce_fn(context, "min")
    compress(parent)
    labels = parent.to(dtype=_merge_label_dtype(parent.numel()), copy=True)
    reduce_min(labels)
    # Each reduced parent is a witnessed path in some rank's forest. One root
    # proves the global graph connected even if the local forests were not.
    if compress(labels) <= 1:
        parent.copy_(labels)
        return parent
    work = torch.empty_like(labels)
    counts = torch.empty(
        triton.cdiv(parent.numel(), _BLOCK), dtype=torch.int64, device=parent.device
    )
    while True:
        _fill(work, parent.numel(), 0)
        _component_min_kernel[(counts.numel(),)](parent, labels, work, parent.numel(), _BLOCK)
        _component_expand_kernel[(counts.numel(),)](parent, work, parent.numel(), _BLOCK)
        reduce_min(work)
        if compress(work) <= 1:
            parent.copy_(work)
            return parent
        _different_kernel[(counts.numel(),)](labels, work, counts, parent.numel(), _BLOCK)
        if not int(counts.sum()):
            parent.copy_(work)
            return parent
        labels, work = work, labels


def _scan(values: Tensor) -> int:
    if not values.numel():
        return 0
    sums = torch.empty(triton.cdiv(values.numel(), _BLOCK), dtype=torch.int64, device=values.device)
    _scan_kernel[(sums.numel(),)](values, sums, values.numel(), _BLOCK)
    if sums.numel() > 1:
        _scan(sums)
        _scan_add_kernel[(sums.numel(),)](values, sums, values.numel(), _BLOCK)
    return int(values[-1])


def graph_block_labels(
    forest: Tensor,
    *,
    swap: Tensor | None = None,
    index: Tensor | None = None,
) -> tuple[Tensor, int, Tensor]:
    """Build the same ordered component labels and singleton flags without sorting.

    Two int64 length-N arrays are the largest simultaneous scratch payload.
    Singleton bits temporarily share the prefix/label words, rather than
    allocating another length-N tensor beside both arrays.
    """
    n = forest.numel()
    if not n:
        return forest.clone(), 0, torch.empty(0, dtype=torch.bool)
    children = torch.empty(n, dtype=torch.int32, device=forest.device)
    _fill(children, 0, 0)
    grid = (triton.cdiv(n, _BLOCK),)
    _children_kernel[grid](forest, children, n, _BLOCK)
    mapping = torch.empty_like(forest)
    _fill(mapping, 0, 0)
    swapped = swap is not None
    mirror = forest if swap is None else swap.to(device=forest.device, dtype=torch.int64)
    _root_flags_kernel[grid](forest, mirror, mapping, n, swapped, mirror.stride(0), _BLOCK)
    n_blocks = _scan(mapping)
    _encode_isolated_kernel[grid](forest, children, mapping, n, _BLOCK)
    del children
    labels = torch.empty_like(forest)
    _labels_kernel[grid](forest, mirror, mapping, labels, n, swapped, mirror.stride(0), _BLOCK)
    del mapping
    trivial = torch.empty(n_blocks, dtype=torch.int32, device=forest.device)
    _fill(trivial, 1, 0)
    _trivial_kernel[grid](labels, trivial, n, _BLOCK)
    if index is not None:
        labels = labels[index.to(device=forest.device, dtype=torch.int64)]
    return labels, n_blocks, trivial.bool().cpu()


def _checkpoint(parent: Tensor, context: Any) -> bool:
    merge_forests(parent, context)
    return compress(parent) <= 1


def _ready(strings: Tensor, n_orb: int, n: int, budget: int, context: Any) -> bool:
    ready = available(strings, n_orb) and budget >= 32 << 10
    if strings.is_cuda and ready:
        free, _ = torch.cuda.mem_get_info(strings.device)
        reusable = torch.cuda.memory_reserved(strings.device) - torch.cuda.memory_allocated(
            strings.device
        )
        ranks = 1 if context is None else context.world_size
        label_bytes = 4 if _merge_label_dtype(n) == torch.int32 else 8
        forest_bytes = n * (8 + (2 * label_bytes if ranks > 1 else 0))
        required = forest_bytes + min(budget, _WORKSPACE_BYTES) + CONNECTIVITY_HEADROOM_BYTES
        ready = free + reusable >= required
    if context is not None and context.world_size > 1:
        from torch_sci_solver.torch_impl.hamiltonian_blocks import all_reduce_fn

        vote = torch.tensor(int(ready), dtype=torch.int64, device=strings.device)
        ready = bool(int(all_reduce_fn(context, "min")(vote)))
    return ready


def _workspace(budget: int, device: torch.device, context: Any) -> int:
    """Use identical chunk and checkpoint schedules even with unequal rank budgets."""
    workspace = min(budget, _WORKSPACE_BYTES)
    if context is not None and context.world_size > 1:
        from torch_sci_solver.torch_impl.hamiltonian_blocks import all_reduce_fn

        shared = torch.tensor(workspace, dtype=torch.int64, device=device)
        workspace = int(all_reduce_fn(context, "min")(shared))
    return workspace


def _spin_channel(
    parent: Tensor,
    unique: Tensor,
    n_orb: int,
    n_particles: int,
    order: int,
    workspace: int,
    context: Any,
    partners: tuple[Tensor, Tensor, Tensor, int] | None = None,
) -> bool:
    """Discover one excitation channel and immediately merge its expanded endpoints."""
    n = unique.shape[0]
    n_per = math.comb(n_particles, order) * math.comb(n_orb - n_particles, order)
    if not n_per or not n:
        return _checkpoint(parent, context)
    rank = 0 if context is None else context.rank
    size = 1 if context is None else context.world_size
    _, pairwise, _ = _layout(n_orb, n_particles, order, n)
    work = n if pairwise else n_per
    tiles = triton.cdiv(work, _BLOCK)
    rows_per = min(_SOURCE_ROWS, max(1, workspace // max(1, 16 * n_orb)))
    capacity = max(_BLOCK, workspace // 40 // _BLOCK * _BLOCK)
    max_tiles = capacity // _BLOCK
    rounds = triton.cdiv(n, size * rows_per)
    limbs = 1 if unique.ndim == 1 else unique.shape[1]
    for step in range(rounds):
        first_source = rank + step * rows_per * size
        rows = min(rows_per, max(0, triton.cdiv(n - first_source, size)))
        if rows:
            sources = torch.empty(rows, dtype=torch.int64, device=unique.device)
            _fill(sources, first_source, size)
            positions = torch.empty((rows, n_orb), dtype=torch.int32, device=unique.device)
            if not pairwise:
                _positions_kernel[(rows,)](
                    unique,
                    sources,
                    positions,
                    0,
                    n_particles,
                    n_orb,
                    limbs,
                    triton.next_power_of_2(n_orb),
                )
            endpoints = torch.empty(
                (2, min(capacity, rows * tiles * _BLOCK)), dtype=torch.int64, device=unique.device
            )
            count = torch.empty((), dtype=torch.int64, device=unique.device)
            for first_tile in range(0, rows * tiles, max_tiles):
                n_tiles = min(max_tiles, rows * tiles - first_tile)
                _fill(count.reshape(1), 0, 0)
                _discover_kernel[(n_tiles,)](
                    unique,
                    sources,
                    positions,
                    endpoints[0],
                    endpoints[1],
                    count,
                    n,
                    work,
                    tiles,
                    first_tile,
                    n_particles,
                    n_orb,
                    limbs,
                    order,
                    pairwise,
                    _BLOCK,
                )
                moves = int(count)
                if not moves:
                    continue
                if partners is None:
                    _union_kernel[(triton.cdiv(moves, _BLOCK),)](
                        parent,
                        endpoints[0],
                        endpoints[1],
                        moves,
                        _BLOCK,
                    )
                else:
                    offsets, pair_ids, spectators, stride = partners
                    prefix = torch.empty(moves, dtype=torch.int64, device=unique.device)
                    _lengths_kernel[(triton.cdiv(moves, _BLOCK),)](
                        endpoints[0],
                        endpoints[1],
                        offsets,
                        prefix,
                        moves,
                        _BLOCK,
                    )
                    total = _scan(prefix)
                    for first in range(0, total, capacity):
                        stop = min(first + capacity, total)
                        _expand_same_kernel[(triton.cdiv(stop - first, _BLOCK),)](
                            parent,
                            endpoints[0],
                            endpoints[1],
                            prefix,
                            offsets,
                            pair_ids,
                            spectators,
                            moves,
                            first,
                            stop,
                            stride,
                            _BLOCK,
                        )
                    del prefix
            del positions, sources, endpoints, count
        checkpoint = (
            step * rows_per // _CHECKPOINT_ROWS != (step + 1) * rows_per // _CHECKPOINT_ROWS
        )
        if checkpoint or step + 1 == rounds:
            if _checkpoint(parent, context):
                return True
    return False


def _neighbors(
    unique: Tensor, sources: Tensor, n_orb: int, particles: int
) -> tuple[Tensor, Tensor]:
    n = unique.shape[0]
    n_per = particles * (n_orb - particles)
    _, pairwise, _ = _layout(n_orb, particles, 1, n)
    work = n if pairwise else n_per
    rows = sources.numel()
    limbs = 1 if unique.ndim == 1 else unique.shape[1]
    positions = torch.empty((rows, n_orb), dtype=torch.int32, device=unique.device)
    if not pairwise:
        _positions_kernel[(rows,)](
            unique, sources, positions, 0, particles, n_orb, limbs, triton.next_power_of_2(n_orb)
        )
    capacity = min(n, n_per)
    targets = torch.empty((rows, capacity), dtype=torch.int64, device=unique.device)
    counts = torch.empty(rows, dtype=torch.int64, device=unique.device)
    _fill(counts, 0, 0)
    tiles = triton.cdiv(work, _BLOCK)
    _neighbors_kernel[(rows * tiles,)](
        unique,
        sources,
        positions,
        targets,
        counts,
        n,
        work,
        tiles,
        capacity,
        particles,
        n_orb,
        limbs,
        pairwise,
        _BLOCK,
    )
    return targets, counts


def _cross_channel(parent: Tensor, helpers: Any, workspace: int, context: Any) -> bool:
    """Filter each spin before crossing its survivors, with no pair-edge outputs."""
    n = parent.numel()
    n_per_a = helpers.n_a * (helpers.n_orb - helpers.n_a)
    n_per_b = helpers.n_b * (helpers.n_orb - helpers.n_b)
    if not n or not n_per_a or not n_per_b:
        return _checkpoint(parent, context)
    rank = 0 if context is None else context.rank
    size = 1 if context is None else context.world_size
    cap_a, cap_b = min(helpers.m_alpha, n_per_a), min(helpers.m_beta, n_per_b)
    per_row = 8 * (cap_a + cap_b + helpers.n_orb + 16)
    rows_per = min(_SOURCE_ROWS, max(1, workspace // max(1, per_row)))
    capacity = max(_BLOCK, workspace // 40 // _BLOCK * _BLOCK)
    rounds = triton.cdiv(n, rows_per * size)
    for step in range(rounds):
        first = rank + step * rows_per * size
        rows = min(rows_per, max(0, triton.cdiv(n - first, size)))
        if rows:
            stop = first + rows * size
            a_sources = helpers.alpha_uid_of_pair[first:stop:size].contiguous()
            b_sources = helpers.beta_uid_of_pair[first:stop:size].contiguous()
            a, a_count = _neighbors(helpers.unique_alphas, a_sources, helpers.n_orb, helpers.n_a)
            b, b_count = _neighbors(helpers.unique_betas, b_sources, helpers.n_orb, helpers.n_b)
            prefix = torch.empty(rows, dtype=torch.int64, device=parent.device)
            _cross_counts_kernel[(triton.cdiv(rows, _BLOCK),)](
                a_count, b_count, prefix, rows, _BLOCK
            )
            total = _scan(prefix)
            for start in range(0, total, capacity):
                end = min(start + capacity, total)
                _cross_kernel[(triton.cdiv(end - start, _BLOCK),)](
                    parent,
                    a,
                    b,
                    b_count,
                    prefix,
                    helpers.pair_keys,
                    rows,
                    first,
                    size,
                    cap_a,
                    cap_b,
                    helpers.m_beta,
                    n,
                    start,
                    end,
                    _BLOCK,
                )
            del a_sources, b_sources, a, b, a_count, b_count, prefix
        checkpoint = (
            step * rows_per // _CHECKPOINT_ROWS != (step + 1) * rows_per // _CHECKPOINT_ROWS
        )
        if checkpoint or step + 1 == rounds:
            if _checkpoint(parent, context):
                return True
    return False


def pair_components(
    helpers: Any, *, context: Any = None, stats: dict | None = None
) -> Tensor | None:
    """Return the exact selected-pair forest, or defer collectively to the portable path.

    The per-rank forest has the same int64 representation as the portable
    implementation. Discovery scratch is capped independently of edge count.
    At a checkpoint, one global component is a proof; several provisional
    components never justify stopping before the remaining channels are read.
    """
    if helpers.alpha_uid_of_pair is None:
        return None
    n = helpers.alpha_uid_of_pair.numel()
    if not _ready(helpers.unique_alphas, helpers.n_orb, n, helpers.budget_bytes, context):
        return None
    if not _ready(helpers.unique_betas, helpers.n_orb, n, helpers.budget_bytes, context):
        return None
    workspace = _workspace(helpers.budget_bytes, helpers.device, context)
    n_per_a = helpers.n_a * (helpers.n_orb - helpers.n_a)
    n_per_b = helpers.n_b * (helpers.n_orb - helpers.n_b)
    cross_row_bytes = 8 * (
        min(helpers.m_alpha, n_per_a) + min(helpers.m_beta, n_per_b) + helpers.n_orb + 16
    )
    # Even a single neighbor row must fit; a minimum batch of one is not a byte cap.
    if n > 1 and n_per_a and n_per_b and cross_row_bytes > workspace:
        return None
    parent = torch.empty(n, dtype=torch.int64, device=helpers.device)
    if n:
        _fill(parent)
    channels = 0
    if n > 1:
        for order in (1, 2):
            for alpha in (True, False):
                unique = helpers.unique_alphas if alpha else helpers.unique_betas
                particles = helpers.n_a if alpha else helpers.n_b
                partners = (
                    helpers.partners_a_offsets if alpha else helpers.partners_b_offsets,
                    helpers.partners_a_pair_idx if alpha else helpers.partners_b_pair_idx,
                    helpers.partners_a_spectator_key if alpha else helpers.partners_b_spectator_key,
                    helpers.m_beta if alpha else helpers.m_alpha,
                )
                channels += 1
                if _spin_channel(
                    parent, unique, helpers.n_orb, particles, order, workspace, context, partners
                ):
                    if stats is not None:
                        stats.update(proved=True, channels=channels, components=1, backend="triton")
                    return parent
        channels += 1
        _cross_channel(parent, helpers, workspace, context)
    components = compress(parent)
    if stats is not None:
        stats.update(
            proved=components <= 1, channels=channels, components=components, backend="triton"
        )
    return parent


def string_components(
    strings: Tensor,
    n_orb: int,
    n_particles: int,
    *,
    budget_bytes: int = _WORKSPACE_BYTES,
    context: Any = None,
    stats: dict | None = None,
) -> Tensor | None:
    """Return an exact fixed-particle-number flat-string forest without spin assumptions."""
    n = strings.shape[0]
    if not _ready(strings, n_orb, n, budget_bytes, context):
        return None
    parent = torch.empty(n, dtype=torch.int64, device=strings.device)
    if n:
        _fill(parent)
    workspace = _workspace(budget_bytes, strings.device, context)
    channels = 0
    if n > 1:
        for order in (1, 2):
            channels += 1
            if _spin_channel(parent, strings, n_orb, n_particles, order, workspace, context):
                break
    components = compress(parent)
    if stats is not None:
        stats.update(
            proved=components <= 1, channels=channels, components=components, backend="triton"
        )
    return parent
