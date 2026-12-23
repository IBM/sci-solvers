"""Discover single-spin excitations without materializing candidate bitstring grids.

At fixed electron count, a single/double excitation removes and adds one/two
occupied orbitals. Small target sets are compared directly by XOR/popcount;
larger sets use generated excitations and lexicographic membership lookup.
Count and emission passes share discovery code. Only surviving moves are kept,
in the source/annihilation/creation order of the portable enumerators.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import math
import os
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from sci_solvers.torch.impl.pair_helpers import _sort_strings

if TYPE_CHECKING:
    from sci_solvers.torch.impl.spinless_helpers import SpinlessHelpers

_WORKSPACE_BYTES = 16 << 20
_BLOCK = 256
# Keep small target sorts unchanged. At 64 MiB per target table, avoiding the
# sorted copy and its int64 permutation saves substantial setup scratch.
_SORT_TARGET_MIN_BYTES = 64 << 20

try:
    import triton
    import triton.language as tl

    from sci_solvers.torch.impl.mult_triton import _mask_below64, _popc64

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001 - a broken optional install must retain the portable path
    _HAVE_TRITON = False


def moves_available(unique: Tensor, n_orb: int) -> bool:
    """Select optional NVIDIA kernels independently of the matvec's floating dtype."""
    return (
        _HAVE_TRITON
        and unique.is_cuda
        and torch.version.hip is None
        and unique.dtype == torch.int64
        and 0 < n_orb <= 1024
    )


def _layout(
    n_orb: int, n_particles: int, order: int, n_dst: int, *, allow_pairwise: bool = True
) -> tuple[int, bool, int]:
    """Choose discovery work and a source batch whose positions/counts fit the cap."""
    if order not in (1, 2):
        raise ValueError("Excitation order must be one or two")
    n_empty = n_orb - n_particles
    n_per = math.comb(n_particles, order) * math.comb(n_empty, order)
    pairwise = allow_pairwise and n_dst <= n_per
    tiles = ((n_dst if pairwise else n_per) + _BLOCK - 1) // _BLOCK
    per_source = 4 * n_orb + 16 * tiles
    return n_per, pairwise, max(1, _WORKSPACE_BYTES // max(1, per_source))


if _HAVE_TRITON:

    @triton.jit
    def _target_word(
        U,
        Uids,
        row,
        active,
        limb: tl.constexpr,
        N_UNIQUE,
        LIMBS: tl.constexpr,
        UID_STRIDE: tl.constexpr,
        INDEXED: tl.constexpr,
    ):
        """Read a target directly or through its caller-owned, possibly strided UID list."""
        if INDEXED:
            uid = tl.load(Uids + row * UID_STRIDE, active, other=0).to(tl.int64)
            uid = tl.where(uid < 0, uid + N_UNIQUE, uid)
            active &= (uid >= 0) & (uid < N_UNIQUE)
        else:
            uid = row
        return tl.load(U + uid * LIMBS + limb, active, other=0)

    @triton.jit
    def _ordered_targets_kernel(
        U,
        Uids,
        Invalid,
        N,
        N_UNIQUE,
        LIMBS: tl.constexpr,
        UID_STRIDE: tl.constexpr,
        INDEXED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Prove strict signed lexicographic order with one small count per tile."""
        row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        active = (row > 0) & (row < N)
        invalid = tl.full((BLOCK,), False, tl.int1)
        if INDEXED:
            uid = tl.load(Uids + row * UID_STRIDE, row < N, other=0).to(tl.int64)
            invalid = (row < N) & ((uid < -N_UNIQUE) | (uid >= N_UNIQUE))
        less = tl.full((BLOCK,), False, tl.int1)
        equal = tl.full((BLOCK,), True, tl.int1)
        for limb in tl.static_range(LIMBS):
            previous = _target_word(
                U, Uids, row - 1, active, limb, N_UNIQUE, LIMBS, UID_STRIDE, INDEXED
            )
            current = _target_word(U, Uids, row, active, limb, N_UNIQUE, LIMBS, UID_STRIDE, INDEXED)
            less |= equal & (previous < current)
            equal &= previous == current
        tl.store(Invalid + tl.program_id(0), tl.sum((invalid | (active & ~less)).to(tl.int32), 0))

    @triton.jit
    def _pair_indices(rank, size: tl.constexpr):
        """Invert an upper-triangle index, correcting floating-point boundary rounding."""
        edge = 2 * size - 1
        i = tl.floor((edge - tl.sqrt((edge * edge - 8 * rank).to(tl.float32))) * 0.5).to(tl.int64)
        before = i * (2 * size - i - 1) // 2
        i -= (before > rank).to(tl.int64)
        following = (i + 1) * (2 * size - i - 2) // 2
        i += (following <= rank).to(tl.int64)
        before = i * (2 * size - i - 1) // 2
        return i, i + 1 + rank - before

    @triton.jit
    def _positions_kernel(
        U,
        Src,
        Positions,
        START,
        NP: tl.constexpr,
        NORB: tl.constexpr,
        LIMBS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Store ascending occupied and empty orbital positions in one small row table."""
        row = tl.program_id(0).to(tl.int64)
        uid = tl.load(Src + START + row).to(tl.int64)
        orbital = tl.arange(0, BLOCK).to(tl.int64)
        word = tl.load(U + uid * LIMBS + orbital // 64, orbital < NORB, other=0).to(tl.uint64)
        occupied = ((word >> (orbital & 63)) & 1).to(tl.int32)
        occupied = tl.where(orbital < NORB, occupied, 0)
        occ_rank = tl.cumsum(occupied) - 1
        empty_rank = orbital - tl.cumsum(occupied)
        slot = tl.where(occupied != 0, occ_rank, NP + empty_rank)
        tl.store(Positions + row * NORB + slot, orbital.to(tl.int32), orbital < NORB)

    @triton.jit
    def _endpoints(
        Positions, row, ordinal, NP: tl.constexpr, NORB: tl.constexpr, ORDER: tl.constexpr, active
    ):
        """Decode source-local excitation order into ascending orbital labels."""
        empty: tl.constexpr = NORB - NP
        creations: tl.constexpr = empty if ORDER == 1 else empty * (empty - 1) // 2
        ordinal = tl.where(active, ordinal, 0)
        an_rank, cr_rank = ordinal // creations, ordinal % creations
        if ORDER == 1:
            ai, ci = an_rank, cr_rank
            aj, cj = ai, ci
        else:
            ai, aj = _pair_indices(an_rank, NP)
            ci, cj = _pair_indices(cr_rank, empty)
        an0 = tl.load(Positions + row * NORB + ai, active, other=0).to(tl.int64)
        cr0 = tl.load(Positions + row * NORB + NP + ci, active, other=0).to(tl.int64)
        an1 = tl.load(Positions + row * NORB + aj, active, other=0).to(tl.int64)
        cr1 = tl.load(Positions + row * NORB + NP + cj, active, other=0).to(tl.int64)
        return an0, an1, cr0, cr1

    @triton.jit
    def _changed_labels(word, first, second, limb: tl.constexpr, NORB: tl.constexpr):
        """Merge the two lowest changed bits of a limb into global ascending labels."""
        low = word & (0 - word)
        p0 = tl.where(word != 0, 64 * limb + _popc64(low - 1), NORB)
        rest = word ^ low
        low_next = rest & (0 - rest)
        p1 = tl.where(rest != 0, 64 * limb + _popc64(low_next - 1), NORB)
        return tl.minimum(first, p0), tl.minimum(second, tl.minimum(tl.maximum(first, p0), p1))

    @triton.jit
    def _move_tile_kernel(
        U,
        Src,
        Dst,
        DstUids,
        Positions,
        Counts,
        Offsets,
        Keys,
        Targets,
        START,
        N_DST,
        N_UNIQUE,
        TILES,
        WORK,
        FIRST_TILE,
        LOCAL_BASE,
        NP: tl.constexpr,
        NORB: tl.constexpr,
        LIMBS: tl.constexpr,
        ORDER: tl.constexpr,
        PAIRWISE: tl.constexpr,
        WRITE: tl.constexpr,
        TARGET_UID_STRIDE: tl.constexpr,
        INDEXED_TARGETS: tl.constexpr,
        BLOCK: tl.constexpr,
        Labels=None,
    ):
        """Count or compact one source/target tile; no candidate arrays reach global memory."""
        local_tile = tl.program_id(0).to(tl.int64)
        tile = FIRST_TILE + local_tile
        row = tile // TILES
        candidate = (tile % TILES) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = candidate < WORK
        uid = tl.load(Src + START + row).to(tl.int64)
        empty: tl.constexpr = NORB - NP
        creations: tl.constexpr = empty if ORDER == 1 else empty * (empty - 1) // 2
        annihilations: tl.constexpr = NP if ORDER == 1 else NP * (NP - 1) // 2
        n_per: tl.constexpr = creations * annihilations
        if PAIRWISE:
            removed = tl.full((BLOCK,), 0, tl.int64)
            added = tl.full((BLOCK,), 0, tl.int64)
            distinct = candidate == 0
            if WRITE:
                an0 = tl.full((BLOCK,), NORB, tl.int64)
                an1 = tl.full((BLOCK,), NORB, tl.int64)
                cr0 = tl.full((BLOCK,), NORB, tl.int64)
                cr1 = tl.full((BLOCK,), NORB, tl.int64)
            for limb in tl.static_range(LIMBS):
                source = tl.load(U + uid * LIMBS + limb).to(tl.int64)
                target = _target_word(
                    Dst,
                    DstUids,
                    candidate,
                    active,
                    limb,
                    N_UNIQUE,
                    LIMBS,
                    TARGET_UID_STRIDE,
                    INDEXED_TARGETS,
                ).to(tl.int64)
                previous = _target_word(
                    Dst,
                    DstUids,
                    tl.maximum(candidate - 1, 0),
                    active,
                    limb,
                    N_UNIQUE,
                    LIMBS,
                    TARGET_UID_STRIDE,
                    INDEXED_TARGETS,
                ).to(tl.int64)
                distinct |= target != previous
                an_word, cr_word = source & ~target, target & ~source
                removed += _popc64(an_word)
                added += _popc64(cr_word)
                if WRITE:
                    an0, an1 = _changed_labels(an_word, an0, an1, limb, NORB)
                    cr0, cr1 = _changed_labels(cr_word, cr0, cr1, limb, NORB)
            found = active & distinct & (removed == ORDER) & (added == ORDER)
            target_position = candidate
            if WRITE:
                ar0 = tl.full((BLOCK,), 0, tl.int64)
                ar1 = tl.full((BLOCK,), 0, tl.int64)
                occupied_cr0 = tl.full((BLOCK,), 0, tl.int64)
                occupied_cr1 = tl.full((BLOCK,), 0, tl.int64)
                for limb in tl.static_range(LIMBS):
                    source = tl.load(U + uid * LIMBS + limb).to(tl.uint64)
                    ar0 += _popc64(source & _mask_below64(an0 - 64 * limb).to(tl.uint64))
                    ar1 += _popc64(source & _mask_below64(an1 - 64 * limb).to(tl.uint64))
                    occupied_cr0 += _popc64(source & _mask_below64(cr0 - 64 * limb).to(tl.uint64))
                    occupied_cr1 += _popc64(source & _mask_below64(cr1 - 64 * limb).to(tl.uint64))
                er0, er1 = cr0 - occupied_cr0, cr1 - occupied_cr1
                if ORDER == 1:
                    ordinal = ar0 * creations + er0
                else:
                    an_rank = ar0 * (2 * NP - ar0 - 1) // 2 + ar1 - ar0 - 1
                    cr_rank = er0 * (2 * empty - er0 - 1) // 2 + er1 - er0 - 1
                    ordinal = an_rank * creations + cr_rank
        else:
            an0, an1, cr0, cr1 = _endpoints(Positions, row, candidate, NP, NORB, ORDER, active)
            if Labels is not None:
                parity = tl.load(Labels + an0, active, 0) ^ tl.load(Labels + cr0, active, 0)
                if ORDER == 2:
                    parity ^= tl.load(Labels + an1, active, 0) ^ tl.load(Labels + cr1, active, 0)
                active &= parity == 0
            lo = tl.full((BLOCK,), 0, tl.int64)
            hi = tl.full((BLOCK,), N_DST, tl.int64)
            if Labels is not None:
                hi = tl.where(active, hi, 0)
            while tl.max(hi - lo, 0) > 0:
                mid = (lo + hi) // 2
                less = candidate < 0
                equal = candidate >= 0
                for limb in tl.static_range(LIMBS):
                    source = tl.load(U + uid * LIMBS + limb).to(tl.uint64)
                    one = tl.full((BLOCK,), 1, tl.uint64)
                    change = tl.where(an0 // 64 == limb, one << (an0 & 63), 0)
                    change ^= tl.where(cr0 // 64 == limb, one << (cr0 & 63), 0)
                    if ORDER == 2:
                        change ^= tl.where(an1 // 64 == limb, one << (an1 & 63), 0)
                        change ^= tl.where(cr1 // 64 == limb, one << (cr1 & 63), 0)
                    query = (source ^ change).to(tl.int64)
                    value = _target_word(
                        Dst,
                        DstUids,
                        mid,
                        (mid < N_DST) & active,
                        limb,
                        N_UNIQUE,
                        LIMBS,
                        TARGET_UID_STRIDE,
                        INDEXED_TARGETS,
                    )
                    less |= equal & (value < query)
                    equal &= value == query
                searching = lo < hi
                lo = tl.where(searching & less, mid + 1, lo)
                hi = tl.where(searching & (less == 0), mid, hi)
            target_position = lo
            found = active & (lo < N_DST)
            for limb in tl.static_range(LIMBS):
                source = tl.load(U + uid * LIMBS + limb).to(tl.uint64)
                one = tl.full((BLOCK,), 1, tl.uint64)
                change = tl.where(an0 // 64 == limb, one << (an0 & 63), 0)
                change ^= tl.where(cr0 // 64 == limb, one << (cr0 & 63), 0)
                if ORDER == 2:
                    change ^= tl.where(an1 // 64 == limb, one << (an1 & 63), 0)
                    change ^= tl.where(cr1 // 64 == limb, one << (cr1 & 63), 0)
                value = _target_word(
                    Dst,
                    DstUids,
                    lo,
                    found,
                    limb,
                    N_UNIQUE,
                    LIMBS,
                    TARGET_UID_STRIDE,
                    INDEXED_TARGETS,
                ).to(tl.uint64)
                found &= value == (source ^ change)
            ordinal = candidate
        if WRITE:
            destination = (
                LOCAL_BASE + tl.load(Offsets + local_tile) + tl.cumsum(found.to(tl.int64)) - 1
            )
            tl.store(Keys + destination, row * n_per + ordinal, found)
            tl.store(Targets + destination, target_position, found)
        else:
            tl.store(Counts + local_tile, tl.sum(found.to(tl.int64), 0))

    @triton.jit
    def _plane_offset(total, plane):
        return tl.cast(total, tl.int64) * plane

    @triton.jit
    def _decode_moves_kernel(
        Keys,
        Targets,
        Permutation,
        TargetOrder,
        Positions,
        Output,
        N,
        START,
        BASE,
        TOTAL,
        NP: tl.constexpr,
        NORB: tl.constexpr,
        ORDER: tl.constexpr,
        SPIN: tl.constexpr,
        PAIRWISE: tl.constexpr,
        ORDERED_TARGETS: tl.constexpr,
        BLOCK: tl.constexpr,
        ORBITAL_STRIDE: tl.constexpr = 2,
    ):
        """Restore portable move order and emit only the six/four required int64 arrays."""
        move = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = move < N
        index = tl.load(Permutation + move, active, other=0) if PAIRWISE else move
        key = tl.load(Keys + index, active, other=0)
        target = tl.load(Targets + index, active, other=0)
        empty: tl.constexpr = NORB - NP
        n_per: tl.constexpr = NP * empty if ORDER == 1 else NP * (NP - 1) * empty * (empty - 1) // 4
        row, ordinal = key // n_per, key % n_per
        an0, an1, cr0, cr1 = _endpoints(Positions, row, ordinal, NP, NORB, ORDER, active)
        dst = target if ORDERED_TARGETS else tl.load(TargetOrder + target, active, other=0)
        dest = Output + BASE + move
        tl.store(dest, START + row, active)
        tl.store(dest + _plane_offset(TOTAL, 1), dst, active)
        tl.store(dest + _plane_offset(TOTAL, 2), ORBITAL_STRIDE * cr0 + SPIN, active)
        if ORDER == 1:
            tl.store(dest + _plane_offset(TOTAL, 3), ORBITAL_STRIDE * an0 + SPIN, active)
        else:
            tl.store(dest + _plane_offset(TOTAL, 3), ORBITAL_STRIDE * cr1 + SPIN, active)
            tl.store(dest + _plane_offset(TOTAL, 4), ORBITAL_STRIDE * an0 + SPIN, active)
            tl.store(dest + _plane_offset(TOTAL, 5), ORBITAL_STRIDE * an1 + SPIN, active)


def _targets_are_sorted(strings: Tensor, indices: Tensor | None = None) -> bool:
    """Prove strict target order; duplicates retain the original sorting tie behavior."""
    n = strings.shape[0] if indices is None else indices.numel()
    if n <= 1:
        return indices is None or n == 0 or -strings.shape[0] <= int(indices[0]) < strings.shape[0]
    counts = torch.empty(triton.cdiv(n, _BLOCK), dtype=torch.int32, device=strings.device)
    limbs = 1 if strings.ndim == 1 else strings.shape[1]
    _ordered_targets_kernel[(counts.numel(),)](
        strings,
        strings if indices is None else indices,
        counts,
        n,
        strings.shape[0],
        limbs,
        1 if indices is None else indices.stride(0),
        indices is not None,
        _BLOCK,
    )
    return not bool(counts.any())


def _target_values(unique: Tensor, target_uids: Tensor) -> tuple[Tensor, bool, bool]:
    """Reuse slices or indexed ordered targets; unordered sets keep the original gather/sort."""
    limbs = 1 if unique.ndim == 1 else unique.shape[1]
    n = target_uids.numel()
    if n * limbs * unique.element_size() < _SORT_TARGET_MIN_BYTES:
        return unique[target_uids], False, False
    first, last = int(target_uids[0]), int(target_uids[-1])
    # N distinct increasing integer uids spanning N positions must be consecutive.
    contiguous = (
        target_uids.is_contiguous()
        and 0 <= first <= last < unique.shape[0]
        and last - first + 1 == n
        and _targets_are_sorted(target_uids)
    )
    if contiguous:
        dst = unique[first : last + 1]
        # Structural uid order need not be bitstring order, so check the values too.
        return dst, _targets_are_sorted(dst), False
    if _targets_are_sorted(unique, target_uids):
        return unique, True, True
    return unique[target_uids], False, False


def enumerate_moves(
    source_uids: Tensor | range,
    target_uids: Tensor | None,
    unique: Tensor | SpinlessHelpers,
    *,
    n_orb: int | None = None,
    n_particles: int | None = None,
    spin_offset: int | None = None,
    order: int,
) -> tuple[Tensor, ...] | None:
    """Return exact moves with bounded positions/count workspace and survivor-sized outputs.

    The 16 MiB cap covers position tables and tile counts/offsets; input/target
    tables, survivors and library sorting scratch are separate. Pairwise output
    is sorted by excitation ordinal so forward and inverse consumers retain
    the portable enumerator's summation order. Large strictly ordered targets
    use a slice or UID-indexed reads without gathered/sorted copies or a permutation array.
    A pair table requires explicit source and target UIDs and sector parameters.
    A spinless helper takes a contiguous source range and no target UIDs. Its validated
    basis supplies every target, the particle sector and any verified parity labels.
    """
    verified_labels = None
    if isinstance(unique, Tensor):
        if not isinstance(target_uids, Tensor):
            raise ValueError("Pair move discovery requires target UIDs")
        if not isinstance(source_uids, Tensor) or None in (n_orb, n_particles, spin_offset):
            raise ValueError("Pair move discovery requires source UIDs and sector parameters")
    else:
        from sci_solvers.torch.impl.spinless_helpers import SpinlessHelpers

        if not isinstance(unique, SpinlessHelpers):
            raise TypeError("Move discovery requires a pair table or spinless helper")
        if target_uids is not None or not isinstance(source_uids, range):
            raise ValueError("Flat moves require a source range and no target UIDs")
        if (n_orb, n_particles, spin_offset) != (None, None, None):
            raise ValueError("Flat moves take sector parameters from the basis")
        helpers = unique
        if (
            helpers.basis.device.type == "cuda"
            and helpers.basis.device.index != torch.cuda.current_device()
        ):
            raise ValueError("Flat move discovery requires the basis CUDA device to be current")
        unique = helpers._fused_dets
        if source_uids.step != 1 or not 0 <= source_uids.start <= source_uids.stop <= len(unique):
            raise ValueError("Flat source range must be contiguous and within the basis")
        n_orb, n_particles, spin_offset = helpers.basis.n_spinorb, helpers.basis.n_particles, 0
        if source_uids:
            verified_labels = helpers._verified_labels
        source_uids = torch.arange(
            source_uids.start, source_uids.stop, dtype=torch.int64, device=unique.device
        )
    if not _HAVE_TRITON or (not unique.is_cuda and os.environ.get("TRITON_INTERPRET") != "1"):
        raise RuntimeError("Triton move discovery requires CUDA")
    if order not in (1, 2) or spin_offset not in (0, 1):
        raise ValueError("Use excitation order one/two and spin offset zero/one")
    if not 0 < n_orb <= 1024:
        raise ValueError("Triton enumeration supports 1–1024 spatial orbitals")
    flat = target_uids is None
    n_src = source_uids.numel()
    n_dst = unique.shape[0] if target_uids is None else target_uids.numel()
    if not n_src or not n_dst or n_particles < order or n_orb - n_particles < order:
        return None
    n_per, pairwise, rows_per = _layout(n_orb, n_particles, order, n_dst, allow_pairwise=not flat)
    unique = unique.contiguous()
    source_uids = source_uids.to(device=unique.device, dtype=torch.int64).contiguous()
    if target_uids is None:
        dst, ordered_targets, indexed_targets = unique, True, False
        target_uids = source_uids
    else:
        target_uids = target_uids.to(device=unique.device, dtype=torch.int64)
        dst, ordered_targets, indexed_targets = _target_values(unique, target_uids)
    if ordered_targets:
        target_order = target_uids  # unused: target positions already match the caller's order
    else:
        dst, target_order = _sort_strings(dst)
    limbs = 1 if unique.ndim == 1 else unique.shape[1]
    work = n_dst if pairwise else n_per
    tiles = triton.cdiv(work, _BLOCK)
    batches = []

    def position_table(start: int, stop: int) -> Tensor:
        positions = torch.empty((stop - start, n_orb), dtype=torch.int32, device=unique.device)
        _positions_kernel[(stop - start,)](
            unique,
            source_uids,
            positions,
            start,
            n_particles,
            n_orb,
            limbs,
            triton.next_power_of_2(n_orb),
        )
        return positions

    def count(start: int, positions: Tensor, first_tile: int, n_tiles: int) -> Tensor:
        counts = torch.empty(n_tiles, dtype=torch.int64, device=unique.device)
        _move_tile_kernel[(counts.numel(),)](
            unique,
            source_uids,
            dst,
            target_uids,
            positions,
            counts,
            counts,
            counts,
            counts,
            start,
            n_dst,
            unique.shape[0],
            tiles,
            work,
            first_tile,
            0,
            n_particles,
            n_orb,
            limbs,
            order,
            pairwise,
            False,
            target_uids.stride(0),
            indexed_targets,
            _BLOCK,
            Labels=verified_labels,
        )
        return counts

    total = 0
    for start in range(0, n_src, rows_per):
        stop = min(start + rows_per, n_src)
        positions = position_table(start, stop)
        max_tiles = max(1, (_WORKSPACE_BYTES - positions.numel() * 4) // 16)
        windows = []
        batch_tiles = (stop - start) * tiles
        batch_size = 0
        for first in range(0, batch_tiles, max_tiles):
            n_tiles = min(max_tiles, batch_tiles - first)
            counts = count(start, positions, first, n_tiles)
            size = int(counts.sum().item())
            windows.append((first, n_tiles, size))
            batch_size += size
            if n_src > rows_per or batch_tiles > max_tiles:
                del counts
        batches.append((start, stop, batch_size, windows))
        total += batch_size
        if n_src > rows_per or batch_tiles > max_tiles:
            del positions
    if not total:
        return None
    output = torch.empty((2 + 2 * order, total), dtype=torch.int64, device=unique.device)
    base = 0
    retained = len(batches) == 1 and len(batches[0][3]) == 1
    for start, stop, size, windows in batches:
        if not size:
            continue
        if not retained:
            positions = position_table(start, stop)
        keys = torch.empty(size, dtype=torch.int64, device=unique.device)
        targets = torch.empty_like(keys)
        local_base = 0
        for first, n_tiles, window_size in windows:
            if not window_size:
                continue
            if not retained:
                counts = count(start, positions, first, n_tiles)
            offsets = torch.empty_like(counts)
            torch.cumsum(counts, 0, out=offsets)
            offsets.sub_(counts)
            _move_tile_kernel[(n_tiles,)](
                unique,
                source_uids,
                dst,
                target_uids,
                positions,
                counts,
                offsets,
                keys,
                targets,
                start,
                n_dst,
                unique.shape[0],
                tiles,
                work,
                first,
                local_base,
                n_particles,
                n_orb,
                limbs,
                order,
                pairwise,
                True,
                target_uids.stride(0),
                indexed_targets,
                _BLOCK,
                Labels=verified_labels,
            )
            local_base += window_size
            del counts, offsets
        permutation = keys.argsort() if pairwise else keys
        _decode_moves_kernel[(triton.cdiv(size, _BLOCK),)](
            keys,
            targets,
            permutation,
            target_order,
            positions,
            output,
            size,
            start,
            base,
            total,
            n_particles,
            n_orb,
            order,
            spin_offset,
            pairwise,
            ordered_targets,
            _BLOCK,
            ORBITAL_STRIDE=1 if flat else 2,
        )
        base += size
        del positions, keys, targets, permutation
    return tuple(output.unbind())
