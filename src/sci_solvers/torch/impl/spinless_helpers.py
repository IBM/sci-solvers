"""Flat spin-orbital ("spinless") basis + streaming excitation tables.

A spinless Hamiltonian (GHF / spin-orbit-coupled / generalized-spinor) has no
alpha/beta factorization: the wavefunction lives over an explicit list of
``N`` flat ``n_spinorb``-bit determinants (dim = N), not a Cartesian product
or an ``(alpha, beta)`` pair list. This module is the flat-determinant
analogue of :mod:`sci_solvers.torch.impl.pairs` (the basis container +
initial-vector helper) and
:mod:`sci_solvers.torch.impl.pair_helpers` (the streaming excitation-
table generator) — genuinely simpler than both, since there is no per-spin
partner/uid bookkeeping to maintain: each basis row already *is* the unique
element, so membership testing is a single ``torch.searchsorted`` against the
sorted determinant list, with no "expand over partners sharing a spectator"
step (:func:`~sci_solvers.torch.impl.pair_helpers._stream_same_spin_dedup`'s
whole reason to exist).

Excitation enumeration mirrors :func:`~sci_solvers.torch.impl.pair_helpers.
_stream_same_spin` (the non-dedup reference there): for each determinant,
enumerate every way to annihilate ``order`` occupied spin-orbitals and create
``order`` empty ones (``order=1`` singles, ``order=2`` doubles), then keep the
candidates whose excited determinant is also in the (sorted) basis.

Determinants are stored as a stacked ``(N, n_limbs)`` int64 tensor (see
:mod:`sci_solvers.torch.impl.determinants`'s module docstring for the
limb convention), so ``n_spinorb`` is not capped at 64.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


from dataclasses import dataclass, field
from functools import cached_property
from math import comb
from typing import Any, Callable, Iterator, Literal, Optional

import numpy as np
import torch
from torch import Tensor

from sci_solvers.torch.impl.davidson import SEED_NOISE_SCALE
from sci_solvers.torch.impl.determinants import _popcount64
from sci_solvers.torch.impl.helpers import _n_limbs
from sci_solvers.torch.impl.mult_pair_moves_triton import enumerate_moves, moves_available
from sci_solvers.torch.impl.multilimb_lookup_triton import (
    lookup_multilimb_triton,
    supports_multilimb_lookup,
)
from sci_solvers.torch.impl.pair_helpers import (
    DEFAULT_BUDGET_BYTES,
    _bit_positions_of_pattern_multilimb,
    _found_in_multilimb,
    _triu_indices,
    resolve_budget_bytes,
)
from sci_solvers.torch.impl.pairs import (
    _to_signed_int64,
    basis_init_vector_pair_torch,
)

# int64 temporaries alive per candidate during one enumeration chunk. Fewer
# than pair mode's (_TEMPS_PER_CANDIDATE): no uid/partner bookkeeping, no
# per-pair spectator key — just the candidate's excitation indices, its
# target determinant, and the searchsorted result.
_TEMPS_PER_CANDIDATE = {"singles": 8, "doubles": 12}
_AUTO_FUSED_MIN_ROWS = 100_000
FusedMoves = Literal["auto", "on", "off"] | bool


def _fused_moves_policy(value: FusedMoves) -> Literal["auto", "on", "off"]:
    if value is True:
        return "on"
    if value is False:
        return "off"
    if value not in ("auto", "on", "off"):
        raise ValueError(f"fused_moves must be 'auto', 'on', 'off', True or False, got {value!r}")
    return value


def _chunk_dets(n_per_det: int, kind: str, budget_bytes: int) -> int:
    """Determinants per chunk that keep one enumeration chunk within ``budget_bytes``."""
    per_det_bytes = max(1, n_per_det * 8 * _TEMPS_PER_CANDIDATE[kind])
    return max(1, int(budget_bytes) // per_det_bytes)


@dataclass(frozen=True)
class SpinlessSCIState:
    """Spinless analog of ``qiskit_sqd.fermion.SCIState``.

    ``SCIState`` requires ``amplitudes.shape == (len(ci_strs_a), len(ci_strs_b))``
    -- a Cartesian alpha/beta product. A spinless basis is a single length-N
    list of N-particle spin-orbital determinants; the eigenvector is a flat
    length-N 1-D vector and there is one string array, not two. Mirrors
    ``sci_solvers.torch.impl.pairs.PairSCIState`` (the pair-mode
    lookalike) and ``sci_solvers.spinless_ci_problem.SpinlessSCIState`` (the
    numpy/general-algebra equivalent) -- kept here rather than imported from
    ``sci_solvers`` since ``sci_solvers.torch`` is the standalone lower-level
    package (``sci_solvers`` depends on it, not the reverse).
    """

    amplitudes: "np.ndarray"  # flat length-N 1-D vector
    ci_strs: "np.ndarray"  # parallel length-N spin-orbital bitmask list
    norb: int  # number of spin-orbitals (nmo)
    nelec: "tuple[int, int]"  # (N, 0) embedding for the (N, 0)-sector RDM reuse

    def save(self, filename):
        """Save the SpinlessSCIState object to an .npz file."""
        np.savez(
            filename,
            amplitudes=self.amplitudes,
            ci_strs=self.ci_strs,
            norb=self.norb,
            nelec=self.nelec,
        )


def _n_limbs_for(n_spinorb: int) -> int:
    """Number of int64 limbs needed to hold an ``n_spinorb``-bit determinant."""
    return _n_limbs(n_spinorb)


def _string_mask_limbs(n_spinorb: int, n_limbs: int, device: torch.device) -> Tensor:
    """Per-limb complement mask covering exactly bits ``[0, n_spinorb)``.

    Limb ``k`` gets its low ``min(64, n_spinorb - 64k)`` bits set and the rest
    zero, so XORing a det against this (broadcast over the batch) complements
    only the ``n_spinorb`` orbital bits — any unused high bits in the last
    limb (when ``n_spinorb`` isn't a multiple of 64) stay zero rather than
    being wrongly flagged "empty".
    """
    masks = []
    for k in range(n_limbs):
        bits_in_limb = max(0, min(64, n_spinorb - 64 * k))
        masks.append(-1 if bits_in_limb == 64 else (1 << bits_in_limb) - 1)
    return torch.tensor(masks, dtype=torch.int64, device=device)


def _flip_bits(dets: Tensor, *positions: Tensor) -> Tensor:
    """XOR-flip the bit at each position in ``positions`` of every det.

    ``dets`` is ``(batch, n_limbs)``; each entry of ``positions`` is a
    ``(batch,)`` int64 tensor of bit indices in ``[0, 64 * n_limbs)``. The
    positions within one det are assumed distinct (true for the excitation
    indices this is used for — annihilation/creation operators never target
    the same spin-orbital twice), so composing their single-bit masks with
    ``|`` before one final XOR against ``dets`` is equivalent to XORing them
    in one at a time.
    """
    batch, n_limbs = dets.shape
    one = torch.tensor(1, dtype=torch.int64, device=dets.device)
    mask = torch.zeros_like(dets)
    for pos in positions:
        limb_idx = (pos >> 6).unsqueeze(-1)
        bit = (one << (pos & 63)).unsqueeze(-1)
        contrib = torch.zeros(batch, n_limbs, dtype=torch.int64, device=dets.device)
        contrib.scatter_(-1, limb_idx, bit)
        mask = mask | contrib
    return dets ^ mask


@dataclass(frozen=True)
class SpinlessBasis:
    """An explicit, sorted, deduplicated list of flat spin-orbital determinants.

    Attributes:
        dets: sorted, deduplicated ``(N, n_limbs)`` int64 determinant
            bitmasks. Sorted lexicographically by limb index (limb 0 — the
            lowest 64 bits, see :mod:`sci_solvers.torch.impl.
            determinants` for the per-limb bit layout — compares first),
            which is :func:`torch.unique`'s own ``dim=0`` row order and is
            *not* the dets' numeric order once ``n_limbs > 1``. Lookups only
            need self-consistency with that order (every one goes through
            :func:`~sci_solvers.torch.impl.pair_helpers.
            _found_in_multilimb`, which compares limbs in the same order) —
            but the sort order is *not* semantically neutral: the Davidson
            seed used to assume index 0 was the HF determinant, which this
            order only guarantees while ``n_limbs == 1``. The seed is now
            chosen by diagonal (:func:`basis_init_vector_spinless_torch`'s
            ``seed_index``, set to the argmin of ``hii`` by the adapter),
            not by basis order.
        n_spinorb: number of spin-orbitals (``nmo``); each determinant is a
            bitmask over ``[0, n_spinorb)``.
        n_particles: total particle number ``N`` (every determinant has this
            popcount; not validated here, callers should have already
            filtered to a uniform particle number).
    """

    dets: Tensor
    n_spinorb: int
    n_particles: int

    @property
    def dim(self) -> int:
        """N — the flat basis dimension."""
        return int(self.dets.shape[0])

    @property
    def n_limbs(self) -> int:
        """Number of int64 limbs each determinant occupies."""
        return _n_limbs_for(self.n_spinorb)

    @property
    def device(self) -> torch.device:
        """Torch device of ``dets``."""
        return self.dets.device


def _split_to_limbs(value: int, n_limbs: int) -> list[int]:
    """Split an unsigned Python int into ``n_limbs`` signed-int64 limbs, low limb first."""
    LO_MASK = (1 << 64) - 1
    return [_to_signed_int64((value >> (64 * k)) & LO_MASK) for k in range(n_limbs)]


def dets_to_limb_rows(dets: Any, n_spinorb: int) -> "np.ndarray":
    """Pack Python-int determinant strings into an ``(N, n_limbs)`` int64 matrix.

    The matrix uses the same low-limb-first signed-int64 layout as
    :func:`spinless_basis_from_array`, so two determinants compare equal here
    exactly when they compare equal in a :class:`SpinlessBasis` -- including
    determinants wider than 64 bits, where a single int64 cannot hold the
    string. The row lexicographic order of this matrix is the basis order.

    Args:
        dets: iterable of determinant bitmasks (Python ints, or an integer /
            object array).
        n_spinorb: number of spin-orbitals (``nmo``).

    Returns:
        ``(len(dets), n_limbs)`` int64 matrix, low limb first.

    Raises:
        ValueError: a determinant is negative or sets a bit at or above
            ``n_spinorb``.
    """
    n_limbs = _n_limbs_for(n_spinorb)
    values = [int(det) for det in dets]
    out = np.empty((len(values), n_limbs), dtype=np.int64)
    for i, value in enumerate(values):
        if value < 0 or value.bit_length() > int(n_spinorb):
            raise ValueError(
                f"determinant {value:#x} does not fit in n_spinorb={int(n_spinorb)} spin-orbitals."
            )
        out[i] = _split_to_limbs(value, n_limbs)
    return out


def dets_to_python_ints(dets: Tensor) -> "np.ndarray":
    """Reassemble a ``(N, n_limbs)`` determinant tensor into unsigned Python ints.

    Inverse of the per-row packing :func:`_split_to_limbs` does, generalized
    to a whole basis. Returns an ``(N,)`` object-dtype array (Python
    arbitrary-precision ints), since once ``n_limbs > 1`` no fixed-width
    numpy integer type can hold the full bitmask. Needed at API boundaries
    that still expect a flat per-determinant bitmask (e.g.
    :class:`SpinlessSCIState.ci_strs`), where the stacked limb layout is an
    internal-only representation.
    """
    INT64_OFFSET = 1 << 64
    rows = dets.cpu().tolist()
    out = []
    for row in rows:
        v = 0
        for k, limb in enumerate(row):
            v |= ((limb + INT64_OFFSET) & (INT64_OFFSET - 1)) << (64 * k)
        out.append(v)
    return np.array(out, dtype=object)


def _strings_to_limb_matrix(strs, n_limbs: int) -> "np.ndarray":
    """Pack determinant bitmasks into a low-limb-first ``(N, n_limbs)`` int64 matrix.

    A 2-D integer input is treated as an already-packed limb matrix. Otherwise
    each limb column is extracted with one ``np.fromiter`` pass over the Python
    ints, which avoids materialising a per-string list of limbs; any
    spin-orbital width works because the packing is the usual multi-limb layout.
    """
    arr = np.asarray(strs)
    if arr.ndim == 2 and np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(arr.astype(np.int64))
    if arr.dtype.kind in "iu":
        values = [int(v) for v in arr.reshape(-1)]
    else:
        # ``np.asarray`` picks float64 for a Python list mixing values above
        # the int64 range with ordinary small ints, silently rounding bit-63
        # strings and dropping their low bits; an object array keeps the exact
        # ints.
        values = [int(v) for v in np.asarray(strs, dtype=object).reshape(-1)]
    mask64 = (1 << 64) - 1
    out = np.empty((len(values), n_limbs), dtype=np.int64)
    for k in range(n_limbs):
        shift = 64 * k
        column = np.fromiter(
            ((value >> shift) & mask64 for value in values), dtype=np.uint64, count=len(values)
        )
        out[:, k] = column.view(np.int64)
    return out


def spinless_basis_from_array(
    strs,
    n_spinorb: int,
    n_particles: int,
    *,
    device: "torch.device | str" = "cpu",
) -> SpinlessBasis:
    """Build a :class:`SpinlessBasis` from an iterable of determinant bitmasks.

    Dedups and sorts ``strs``, mirroring
    :func:`~sci_solvers.torch.impl.pairs.pair_basis_from_arrays`'s
    dedup/sort convention (see :class:`SpinlessBasis` for the resulting sort
    order once ``n_spinorb > 64``).

    Args:
        strs: iterable of ``N``-particle spin-orbital determinant bitmasks.
        n_spinorb: number of spin-orbitals (``nmo``).
        n_particles: total particle number ``N``.
        device: torch device for the returned basis.

    Raises:
        ValueError: ``strs`` is empty.
    """
    if isinstance(device, str):
        device = torch.device(device)

    n_limbs = _n_limbs_for(n_spinorb)
    arr = _strings_to_limb_matrix(strs, n_limbs)
    if arr.shape[0] == 0:
        raise ValueError("spinless_basis_from_array: empty determinant list.")
    dets_np = np.unique(arr, axis=0)
    dets = torch.from_numpy(np.ascontiguousarray(dets_np)).to(device)
    return SpinlessBasis(dets=dets, n_spinorb=n_spinorb, n_particles=n_particles)


def basis_init_vector_spinless_torch(
    n_dets: int,
    init: int = 0,
    device: "torch.device | str" = "cpu",
    dtype: torch.dtype = torch.float64,
    seed: Optional[int] = None,
    seed_index: int = 0,
) -> Tensor:
    """Initial wavefunction over an N-determinant spinless basis.

    Same seeded-or-random recipe as
    :func:`~sci_solvers.torch.impl.pairs.basis_init_vector_pair_torch`,
    but the seeded index is caller-chosen rather than fixed at 0. Pair mode's
    index-0 convention ("pair 0 is the smallest-int pair after the canonical
    sort") does not carry over: a multi-limb spinless basis sorts
    lexicographically by the *low* limb first, so index 0 is not the
    numerically smallest determinant and has no claim to being HF. Callers
    that know the physical seed determinant pass its index via
    ``seed_index`` (the adapter passes the argmin of the diagonal).

    Args:
        n_dets: N — number of determinants in the basis.
        init: 0 = seed at ``seed_index``, 1 = random unit vector.
        device: torch device.
        dtype: float dtype.
        seed: optional seed for ``init=1``.
        seed_index: basis index receiving the unit seed when ``init=0``
            (default 0, preserving the single-limb behavior).

    Raises:
        ValueError: ``init`` is neither 0 nor 1, or ``seed_index`` is out of
            range.
    """
    if init == 1:
        return basis_init_vector_pair_torch(n_dets, init=1, device=device, dtype=dtype, seed=seed)
    if init != 0:
        raise ValueError(f"init must be 0 (seeded) or 1 (random), got {init}")
    if not 0 <= seed_index < n_dets:
        raise ValueError(f"seed_index must be in [0, {n_dets}), got {seed_index}")
    if isinstance(device, str):
        device = torch.device(device)
    w = torch.zeros(n_dets, dtype=dtype, device=device)
    w[seed_index] = 1.0
    # Add random noise, same fix as basis_init_vector_torch in product mode
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    noise = torch.randn(n_dets, generator=gen, dtype=dtype, device=device)
    noise = noise / torch.linalg.norm(noise).clamp_min(torch.finfo(dtype).tiny)
    w = w + SEED_NOISE_SCALE * noise
    w = w / torch.linalg.norm(w)
    return w


@dataclass(frozen=True)
class _TwoLimbKeys:
    first: Tensor
    second: Tensor
    keys: Tensor

    @classmethod
    def from_rows(cls, rows: Tensor) -> "_TwoLimbKeys | None":
        """Index sorted two-limb rows, or return None if no int64 index can be built."""
        if rows.shape[1] != 2 or not rows.shape[0]:
            return None
        first, first_uid = torch.unique_consecutive(rows[:, 0], return_inverse=True)
        second, second_uid = torch.unique(rows[:, 1], sorted=True, return_inverse=True)
        if first.numel() * second.numel() >= 1 << 63:
            return None
        return cls(first, second, first_uid * second.numel() + second_uid)

    def lookup(self, rows: Tensor, queries: Tensor) -> tuple[Tensor, Tensor]:
        """Return exact hits and clamped predecessor indices in signed lexicographic order."""
        first = queries[:, 0].contiguous()
        first_uid = torch.searchsorted(self.first, first)
        present = (first_uid < self.first.numel()) & (
            self.first[first_uid.clamp(max=self.first.numel() - 1)] == first
        )
        past_second = torch.searchsorted(self.second, queries[:, 1].contiguous(), right=True)
        past_key = first_uid * self.second.numel() + torch.where(present, past_second, 0)
        uid = (torch.searchsorted(self.keys, past_key) - 1).clamp_min(0)
        return (rows[uid] == queries).all(dim=1), uid


def _stream_spinless(
    *,
    dets: Tensor,
    n_spinorb: int,
    n_particles: int,
    order: int,
    device: torch.device,
    budget_bytes: int,
    src_dets: "Tensor | None" = None,
    target_dets: "Tensor | None" = None,
    lookup: Callable[[Tensor, Tensor], tuple[Tensor, Tensor]] = _found_in_multilimb,
    verified_labels: Tensor | None = None,
) -> Iterator[dict[str, Tensor]]:
    """Yield chunks of flat single (``order=1``) or double (``order=2``) excitations.

    For each determinant in the chunk, enumerate every way to annihilate
    ``order`` occupied spin-orbitals and create ``order`` empty ones over the
    whole ``[0, n_spinorb)`` space (no alpha/beta split), keep the candidates
    whose excited determinant is also in ``target_dets``, via
    :func:`sci_solvers.torch.impl.pair_helpers._found_in_multilimb`. Mirrors
    :func:`sci_solvers.torch.impl.pair_helpers._stream_same_spin` with
    the per-spin split removed (one enumeration over the full orbital space
    instead of one per spin sector).

    ``src_dets`` (the determinants enumerated **from**, ``k_bra``'s index
    space) and ``target_dets`` (the determinants excitations are matched
    **against**, ``k_ket``'s index space) default to ``dets`` each --
    the ordinary selected-CI matvec table, where both the pre- and
    post-excitation determinant must be selected. :meth:`SpinlessHelpers.
    connected_singles` passes them independently (``src_dets`` = the
    connected set, ``target_dets`` = ``dets``) to build the wider table the
    2-RDM Gram term needs -- see :mod:`sci_solvers.torch.impl.
    rdm_spinless`.
    """
    if src_dets is None:
        src_dets = dets
    if target_dets is None:
        target_dets = dets
    n_dets = int(src_dets.shape[0])
    n_empty = n_spinorb - n_particles
    if n_dets == 0 or n_particles < order or n_empty < order:
        return
    if order == 1:
        n_per_det = n_particles * n_empty
    else:
        n_per_det = (n_particles * (n_particles - 1) // 2) * (n_empty * (n_empty - 1) // 2)
    if n_per_det == 0:
        return

    chunk = _chunk_dets(n_per_det, "singles" if order == 1 else "doubles", budget_bytes)
    n_limbs = src_dets.shape[-1]
    string_mask = _string_mask_limbs(n_spinorb, n_limbs, device)
    if order == 2:
        an_i, an_j = _triu_indices(n_particles, device=device)
        cr_i, cr_j = _triu_indices(n_empty, device=device)

    for cs in range(0, n_dets, chunk):
        ce = min(cs + chunk, n_dets)
        src_chunk = src_dets[cs:ce]
        occ_pos = _bit_positions_of_pattern_multilimb(src_chunk, n_spinorb, n_particles)
        empty_pos = _bit_positions_of_pattern_multilimb(src_chunk ^ string_mask, n_spinorb, n_empty)

        if verified_labels is not None:
            occupied_labels = verified_labels[occ_pos]
            empty_labels = verified_labels[empty_pos]
            if order == 2:
                occupied_labels = occupied_labels[:, an_i] ^ occupied_labels[:, an_j]
                empty_labels = empty_labels[:, cr_i] ^ empty_labels[:, cr_j]
            allowed = occupied_labels.unsqueeze(2) == empty_labels.unsqueeze(1)
            ordinal = allowed.flatten().nonzero().flatten()
            local = ordinal // n_per_det
            occupied = (ordinal % n_per_det) // empty_labels.shape[1]
            empty = ordinal % empty_labels.shape[1]
            k_bra = local + cs
            if order == 1:
                an0, cr0 = occ_pos[local, occupied], empty_pos[local, empty]
            else:
                an0, an1 = occ_pos[local, an_i[occupied]], occ_pos[local, an_j[occupied]]
                cr0, cr1 = empty_pos[local, cr_i[empty]], empty_pos[local, cr_j[empty]]
        elif order == 1:
            an0 = occ_pos.unsqueeze(-1).expand(-1, -1, n_empty).reshape(-1)
            cr0 = empty_pos.unsqueeze(-2).expand(-1, n_particles, -1).reshape(-1)
        else:
            n_op = an_i.shape[0]
            n_ep = cr_i.shape[0]
            an0 = occ_pos[:, an_i].unsqueeze(-1).expand(-1, -1, n_ep).reshape(-1)
            an1 = occ_pos[:, an_j].unsqueeze(-1).expand(-1, -1, n_ep).reshape(-1)
            cr0 = empty_pos[:, cr_i].unsqueeze(-2).expand(-1, n_op, -1).reshape(-1)
            cr1 = empty_pos[:, cr_j].unsqueeze(-2).expand(-1, n_op, -1).reshape(-1)

        if verified_labels is None:
            k_bra = (
                torch
                .arange(cs, ce, dtype=torch.int64, device=device)
                .unsqueeze(-1)
                .expand(-1, n_per_det)
                .reshape(-1)
            )
        if order == 1:
            target = _flip_bits(src_dets[k_bra], an0, cr0)
        else:
            target = _flip_bits(src_dets[k_bra], an0, cr0, an1, cr1)

        found, k_ket = lookup(target_dets, target)
        if not found.any():
            continue

        out = {
            "k_bra": k_bra[found],
            "k_ket": k_ket[found],
            "cr0": cr0[found],
            "an0": an0[found],
        }
        if order == 2:
            out["cr1"] = cr1[found]
            out["an1"] = an1[found]
        yield out


def _all_single_targets_spinless(
    *,
    dets: Tensor,
    n_spinorb: int,
    n_particles: int,
    device: torch.device,
    budget_bytes: int,
) -> Iterator[dict[str, Tensor]]:
    """Yield ``{"k_bra", "cr0", "an0", "target"}`` for every single excitation of ``dets``.

    Same enumeration as :func:`_stream_spinless` with ``order=1``, but
    without the membership filter on the excited string: every candidate is
    yielded, with the raw excited-determinant
    bitmask (``target``) in place of its looked-up index. ``k_bra`` is the
    enumeration source row index into ``dets`` (always valid, as in
    :func:`_stream_spinless`). Used to discover the *connected set* (see
    :func:`_connected_set_spinless`) and by :meth:`SpinlessHelpers.
    connected_singles`, which looks ``target`` up in the connected set
    instead of ``dets``.
    """
    n_dets = int(dets.shape[0])
    n_empty = n_spinorb - n_particles
    if n_dets == 0 or n_particles < 1 or n_empty < 1:
        return
    n_per_det = n_particles * n_empty
    if n_per_det == 0:
        return

    chunk = _chunk_dets(n_per_det, "singles", budget_bytes)
    n_limbs = dets.shape[-1]
    string_mask = _string_mask_limbs(n_spinorb, n_limbs, device)

    for cs in range(0, n_dets, chunk):
        ce = min(cs + chunk, n_dets)
        src_chunk = dets[cs:ce]
        occ_pos = _bit_positions_of_pattern_multilimb(src_chunk, n_spinorb, n_particles)
        empty_pos = _bit_positions_of_pattern_multilimb(src_chunk ^ string_mask, n_spinorb, n_empty)

        an0 = occ_pos.unsqueeze(-1).expand(-1, -1, n_empty).reshape(-1)
        cr0 = empty_pos.unsqueeze(-2).expand(-1, n_particles, -1).reshape(-1)
        k_bra = (
            torch
            .arange(cs, ce, dtype=torch.int64, device=device)
            .unsqueeze(-1)
            .expand(-1, n_per_det)
            .reshape(-1)
        )
        target = _flip_bits(dets[k_bra], an0, cr0)
        yield {"k_bra": k_bra, "cr0": cr0, "an0": an0, "target": target}


def _connected_set_spinless(basis: SpinlessBasis, *, budget_bytes: int) -> Tensor:
    """Connected set ``S ∪ {single-excitation reachable targets}``, sorted (see :class:`SpinlessBasis`).

    Required for a correct selected-CI 2-RDM Gram term: see
    :mod:`sci_solvers.torch.impl.rdm_spinless` and
    ``sci_solvers.complex_rdm._restrict_to_connected_set``, whose docstring
    derives why the Gram term's intermediate axis must span this set rather
    than the selected set ``S`` (= ``basis.dets``) alone.
    """
    targets = [basis.dets]
    for t in _all_single_targets_spinless(
        dets=basis.dets,
        n_spinorb=basis.n_spinorb,
        n_particles=basis.n_particles,
        device=basis.device,
        budget_bytes=budget_bytes,
    ):
        targets.append(t["target"])
    return torch.unique(torch.cat(targets, dim=0), dim=0)


@dataclass(frozen=True)
class SpinlessHelpers:
    """Streaming excitation-table accessor over a :class:`SpinlessBasis`.

    Holds only the ``O(N)`` determinant list; the two table-kind methods are
    generators that re-derive their entries in chunks on each call, exactly
    as :class:`~sci_solvers.torch.impl.pair_helpers.PairHelpers` does —
    nothing of size ``nnz(H)`` is ever materialized.
    """

    basis: SpinlessBasis
    budget_bytes: int = DEFAULT_BUDGET_BYTES
    last_nnz: dict[str, int] = field(default_factory=dict)
    parity_labels: tuple[int, ...] | None = None
    fused_moves: FusedMoves = "auto"

    @cached_property
    def _use_fused_moves(self) -> bool:
        policy = _fused_moves_policy(self.fused_moves)
        if policy == "off" or (
            policy == "auto"
            and (self.basis.n_limbs not in (1, 2) or self.basis.dim < _AUTO_FUSED_MIN_ROWS)
        ):
            return False
        return moves_available(self.basis.dets, self.basis.n_spinorb)

    @cached_property
    def _verified_labels(self) -> Tensor | None:
        labels = self.parity_labels
        if labels is None:
            return None
        if len(labels) != self.basis.n_spinorb or any(label not in (0, 1) for label in labels):
            raise ValueError("parity_labels must supply one binary label per orbital")
        rows = self.basis.dets
        folded = torch.zeros_like(rows[:, 0])
        for limb in range(rows.shape[1]):
            mask = sum(
                int(label) << bit for bit, label in enumerate(labels[64 * limb : 64 * (limb + 1)])
            )
            folded ^= rows[:, limb] & _to_signed_int64(mask)
        for shift in (32, 16, 8, 4, 2, 1):
            folded ^= folded >> shift
        if not torch.all((folded & 1) == (folded[0] & 1)):
            return None
        return torch.tensor(labels, dtype=torch.bool, device=rows.device)

    @cached_property
    def _fused_dets(self) -> Tensor:
        basis = self.basis
        rows = basis.dets
        if rows.ndim != 2 or rows.shape[1] != basis.n_limbs or rows.dtype != torch.int64:
            raise ValueError("Fused moves require one int64 column per determinant limb")
        invalid = torch.zeros((), dtype=torch.bool, device=rows.device)
        last_bits = basis.n_spinorb % 64
        for start in range(0, len(rows), 65_536):
            batch = rows[start : start + 65_536]
            invalid |= (_popcount64(batch).sum(dim=1) != basis.n_particles).any()
            if last_bits:
                invalid |= (batch[:, -1] >> last_bits != 0).any()
            previous = rows[max(0, start - 1) : start + len(batch) - 1]
            current = batch if start else batch[1:]
            ordered = previous[:, -1] < current[:, -1]
            for limb in reversed(range(basis.n_limbs - 1)):
                left, right = previous[:, limb], current[:, limb]
                ordered = (left < right) | ((left == right) & ordered)
            invalid |= (~ordered).any()
        if invalid:
            raise ValueError(
                "Fused moves require strictly sorted rows matching the orbital and particle counts"
            )
        return rows

    @cached_property
    def _two_limb_keys(self) -> _TwoLimbKeys | None:
        return _TwoLimbKeys.from_rows(self.basis.dets)

    def singles(self, *, triton_lookup: bool = False) -> Iterator[dict[str, Tensor]]:
        """Stream flat single excitations, chunk by chunk."""
        return self._counted("singles", self._stream(order=1, triton_lookup=triton_lookup))

    def doubles(self, *, triton_lookup: bool = False) -> Iterator[dict[str, Tensor]]:
        """Stream flat double excitations, chunk by chunk."""
        return self._counted("doubles", self._stream(order=2, triton_lookup=triton_lookup))

    def connected_singles(self) -> tuple[Tensor, Iterator[dict[str, Tensor]]]:
        """Connected-set singles table for the 2-RDM Gram term.

        Returns ``(connected, chunks)``: ``connected`` is the sorted
        determinant list ``S ∪ {reachable targets}`` (see
        :func:`_connected_set_spinless`); ``chunks`` streams
        ``{"k_bra", "k_ket", "cr0", "an0"}`` -- unlike :meth:`singles`,
        enumerated **from** ``connected`` (so ``k_bra`` indexes ``connected``,
        not ``basis.dets``) and filtered against the *selected* set, so
        ``k_ket`` indexes ``basis.dets`` as before. This is the opposite
        direction from :meth:`singles` (which enumerates from ``basis.dets``
        and filters against ``basis.dets``): :func:`~sci_solvers.torch.
        impl.rdm_spinless.build_b_tensor_spinless` scatters
        ``amplitudes[k_ket]`` (always a valid selected-set read) onto ``B``'s
        ``k_bra``-indexed axis, which must therefore range over the full
        connected set for the Gram term to see every intermediate the
        selected set's single excitations reach -- restricting it to
        ``basis.dets`` (:meth:`singles`'s table) is exactly selected-CI's
        2-RDM bug.
        """
        connected = _connected_set_spinless(self.basis, budget_bytes=self.budget_bytes)
        chunks = _stream_spinless(
            dets=self.basis.dets,
            n_spinorb=self.basis.n_spinorb,
            n_particles=self.basis.n_particles,
            order=1,
            device=self.basis.device,
            budget_bytes=self.budget_bytes,
            src_dets=connected,
            target_dets=self.basis.dets,
        )
        return connected, self._counted("connected_singles", chunks)

    def _stream(self, *, order: int, triton_lookup: bool) -> Iterator[dict[str, Tensor]]:
        if self._use_fused_moves:
            return self._flat_moves(order, 0, self.basis.dim)
        if triton_lookup and supports_multilimb_lookup(self.basis.dets):
            lookup = lookup_multilimb_triton
        else:
            keys = self._two_limb_keys
            lookup = _found_in_multilimb if keys is None else keys.lookup
        return _stream_spinless(
            dets=self.basis.dets,
            n_spinorb=self.basis.n_spinorb,
            n_particles=self.basis.n_particles,
            order=order,
            device=self.basis.device,
            budget_bytes=self.budget_bytes,
            lookup=lookup,
            verified_labels=self._verified_labels,
        )

    def _flat_moves(self, order: int, start: int, stop: int) -> Iterator[dict[str, Tensor]]:
        basis = self.basis
        candidates = comb(basis.n_particles, order) * comb(
            basis.n_spinorb - basis.n_particles, order
        )
        if not candidates:
            return
        kind = "singles" if order == 1 else "doubles"
        chunk = _chunk_dets(candidates, kind, self.budget_bytes)
        fields = (
            ("k_bra", "k_ket", "cr0", "an0")
            if order == 1
            else ("k_bra", "k_ket", "cr0", "cr1", "an0", "an1")
        )
        for first in range(start, stop, chunk):
            with torch.cuda.device_of(basis.dets):
                values = enumerate_moves(
                    range(first, min(first + chunk, stop)), None, self, order=order
                )
            if values is not None:
                table = dict(zip(fields, values, strict=True))
                table["k_bra"] = table["k_bra"] + first
                yield table

    def _counted(self, name: str, gen: Iterator[dict[str, Tensor]]) -> Iterator[dict[str, Tensor]]:
        total = 0
        for chunk in gen:
            total += int(chunk["k_bra"].shape[0])
            yield chunk
        self.last_nnz[name] = total

    def nnz(self) -> dict[str, int]:
        """Row count of both table kinds, by streaming each one (diagnostics only)."""
        for stream in (self.singles, self.doubles):
            for _ in stream():
                pass
        return dict(self.last_nnz)


def generate_spinless_helpers(
    basis: SpinlessBasis,
    *,
    budget_bytes: "int | None" = None,
    parity_labels: tuple[int, ...] | None = None,
    fused_moves: FusedMoves = "auto",
) -> SpinlessHelpers:
    """Build the streaming excitation-table accessor for a :class:`SpinlessBasis`.

    Trivial (no precomputation beyond what ``basis`` already holds) — the
    flat analogue of
    :func:`~sci_solvers.torch.impl.pair_helpers.generate_pair_helpers`.
    """
    return SpinlessHelpers(
        basis=basis,
        budget_bytes=resolve_budget_bytes(budget_bytes),
        parity_labels=parity_labels,
        fused_moves=fused_moves,
    )
