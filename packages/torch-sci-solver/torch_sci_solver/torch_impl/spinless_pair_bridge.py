"""Bridge a collinear flat-spinless problem onto the GDB pair engine.

A flat spinless CI basis is an explicit list of ``nmo``-bit determinants with a
total particle number ``N``. When those determinants split at a fixed boundary
``L = nmo // 2`` into an *up* half (low bits ``[0, L)``) and a *down* half (high
bits ``[L, nmo)``) with constant per-half occupations, and the Hamiltonian
conserves both half counts, the basis is exactly an ``(alpha, beta)`` pair list
over two ``L``-orbital strings. Converting such a problem to the pair/GDB
representation lets it reuse the deduplicated excitation enumeration and the
Triton block kernels rather than the flat enumerator's per-determinant candidate
grid.

Two conventions must be bridged:

* The flat spinless path stores a determinant as an ``[up | down]`` block bitmask
  and evaluates Slater--Condon parity on that bitmask.
* The pair engine interleaves the halves (``alpha_i -> 2i``, ``beta_j -> 2j+1``,
  see :func:`~torch_sci_solver.torch_impl.determinants.det_from_alpha_beta_batch`)
  and evaluates parity on the interleaved bitmask.

The same physical determinant therefore carries a relative sign

.. math::

    \\sigma_k = (-1)^{\\sum_{j \\in \\alpha_k}
        \\mathrm{popcount}(\\beta_k \\,\\&\\, ((1 \\ll j) - 1))}

so ``C_block = sigma * C_inter``. Every vector crossing the boundary is multiplied
by ``sigma`` (``inter_to_block_signs``), and the integrals are re-indexed by
``permute_block_to_interleaved`` so the pair Hamiltonian is the same operator.

Nothing here touches the solver; these are pure helpers used by the adapter when
it decides to route a collinear spinless solve through the pair engine.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor

from torch_sci_solver.torch_impl.integrals import CompactEri, TorchIntegrals
from torch_sci_solver.torch_impl.rdm_pairs import _inter_to_block_signs_pair
from torch_sci_solver.torch_impl.spinless_helpers import (
    _n_limbs_for,
    dets_to_python_ints,
)
from torch_sci_solver.torch_impl.spinless_tiles import _split_limbs

# Elements per chunk when scanning a forbidden ERI quadrant for its largest
# magnitude. Bounds the transient ``abs`` allocation to a few tens of MiB even
# for a large ``nmo``.
_MAX_ABS_CHUNK = 1 << 22


@dataclass(frozen=True)
class CollinearSplit:
    """A flat spinless basis that factors into fixed up/down half occupations.

    Attributes:
        split: Boundary ``L``; bits ``[0, L)`` are the up half, ``[L, nmo)`` the
            down half. Always ``nmo // 2``.
        n_up: Constant up-half electron count across the basis.
        n_down: Constant down-half electron count across the basis.
    """

    split: int
    n_up: int
    n_down: int

    @property
    def n_orb(self) -> int:
        """Spatial-orbital count of each half (the pair engine's ``n_orb``)."""
        return self.split


def _mask_below64_int(n: int) -> int:
    """Low ``n`` bits of one int64 word, all ones for ``n >= 64``."""
    n = int(n)
    if n <= 0:
        return 0
    if n >= 64:
        return -1
    return (1 << n) - 1


def _popcount64(x: Tensor) -> Tensor:
    """SWAR popcount of int64 words (torch 2.15 has no ``bitwise_count``)."""
    m1 = 0x5555555555555555
    m2 = 0x3333333333333333
    m4 = 0x0F0F0F0F0F0F0F0F
    h01 = 0x0101010101010101
    x = x - ((x >> 1) & m1)
    x = (x & m2) + ((x >> 2) & m2)
    x = (x + (x >> 4)) & m4
    return (x * h01) >> 56


def _range_popcount(rows: Tensor, lo: int, hi: int) -> Tensor:
    """Popcount of bits ``[lo, hi)`` of every ``(N, n_limbs)`` limb row."""
    total = torch.zeros(rows.shape[0], dtype=torch.int64, device=rows.device)
    for k in range(rows.shape[1]):
        off = 64 * k
        mask = _mask_below64_int(hi - off) ^ _mask_below64_int(lo - off)
        total = total + _popcount64(rows[:, k] & mask)
    return total


def _as_limb_rows(dets: Any, n_bits: int) -> Tensor:
    """Normalize a determinant container to a ``(N, n_limbs)`` int64 limb matrix.

    Accepts a torch limb matrix (the :class:`SpinlessBasis` storage), a numpy
    limb matrix, or a 1-D iterable of Python ints (packed low-limb-first with
    the usual limb layout, so any spin-orbital count works).
    """
    if isinstance(dets, Tensor):
        rows = dets.detach()
        if rows.dim() == 1:
            rows = rows.reshape(-1, 1)
        return rows if rows.dtype == torch.int64 else rows.to(torch.int64)
    arr = np.asarray(dets)
    if arr.ndim == 2 and np.issubdtype(arr.dtype, np.integer):
        return torch.from_numpy(np.ascontiguousarray(arr.astype(np.int64)))
    values = [int(v) for v in arr.reshape(-1)]
    n_limbs = _n_limbs_for(int(n_bits))
    mask64 = (1 << 64) - 1
    columns = np.empty((len(values), n_limbs), dtype=np.int64)
    for k in range(n_limbs):
        shift = 64 * k
        column = np.fromiter(
            ((value >> shift) & mask64 for value in values), dtype=np.uint64, count=len(values)
        )
        columns[:, k] = column.view(np.int64)
    return torch.from_numpy(columns)


def _has_bits_above(rows: Tensor, n_bits: int) -> bool:
    """Whether any limb row sets a bit at or above ``n_bits``."""
    for k in range(rows.shape[1]):
        invalid = ~_mask_below64_int(int(n_bits) - 64 * k)
        if bool((rows[:, k] & invalid).any()):
            return True
    return False


def _merge_halves(alpha: Tensor, beta: Tensor, split: int, n_spinorb: int) -> Tensor:
    """Recombine low-half ``alpha`` and high-half ``beta`` limb rows into full rows.

    ``flat = alpha | (beta << split)`` at arbitrary ``split`` and ``n_spinorb``,
    carrying across limb boundaries (the inverse of the ``_split_limbs`` packing).
    """
    n_total = (int(n_spinorb) + 63) // 64
    out = torch.zeros((alpha.shape[0], n_total), dtype=torch.int64, device=alpha.device)
    n_alpha = alpha.shape[1]
    out[:, :n_alpha] = out[:, :n_alpha] | alpha
    whole, rem = divmod(int(split), 64)
    for k in range(beta.shape[1]):
        column = whole + k
        if column >= n_total:
            break
        if rem == 0:
            out[:, column] = out[:, column] | beta[:, k]
        else:
            out[:, column] = out[:, column] | (beta[:, k] << rem)
            if column + 1 < n_total:
                carry = (beta[:, k] >> (64 - rem)) & ((1 << rem) - 1)
                out[:, column + 1] = out[:, column + 1] | carry
    return out


def _row_positions(keys: Tensor, queries: Tensor) -> Tensor:
    """Position of each limb-matrix query row among the key rows, or ``-1``.

    Folds the limb columns into one rank key exactly (the same no-overflow
    technique as the adapter's ``_first_index``), so it stays vectorized for any
    spin-orbital width instead of comparing Python integers row by row.
    """
    c = keys.to(torch.int64)
    q = queries.to(device=c.device, dtype=torch.int64)
    if c.shape[0] == 0:
        return torch.full((q.shape[0],), -1, dtype=torch.int64, device=q.device)
    both = torch.cat([c, q])
    row_id = torch.unique(both[:, 0], return_inverse=True)[1]
    for j in range(1, both.shape[1]):
        column = torch.unique(both[:, j], return_inverse=True)[1]
        row_id = torch.unique(row_id * len(both) + column, return_inverse=True)[1]
    key_id, query_id = row_id[: c.shape[0]], row_id[c.shape[0] :]
    sorted_keys, order = torch.sort(key_id, stable=True)
    position = torch.searchsorted(sorted_keys, query_id).clamp_max(len(sorted_keys) - 1)
    found = sorted_keys[position] == query_id
    return torch.where(found, order[position], torch.full_like(query_id, -1))


def collinear_split(
    dets: Any,
    n_spinorb: int,
    *,
    n_particles: Optional[int] = None,
) -> Optional[CollinearSplit]:
    """Detect a fixed up/down half split of a flat determinant list.

    The half popcounts are evaluated on the multi-limb representation, so this
    is vectorized and not capped at 64 (or 128) spin-orbitals.

    Args:
        dets: the determinant set (torch limb matrix, numpy array, or iterable
            of ints).
        n_spinorb: ``nmo``; must be even.
        n_particles: optional total particle number to cross-check.

    Returns:
        A :class:`CollinearSplit` when every determinant has the same popcount in
        the low half and in the high half and ``n_up + n_down`` matches
        ``n_particles``; otherwise ``None``.
    """
    nmo = int(n_spinorb)
    if nmo < 2 or nmo % 2:
        return None
    split = nmo // 2
    rows = _as_limb_rows(dets, nmo)
    if rows.shape[0] == 0 or _has_bits_above(rows, nmo):
        return None
    low = _range_popcount(rows, 0, split)
    high = _range_popcount(rows, split, nmo)
    if not (bool((low == low[0]).all()) and bool((high == high[0]).all())):
        return None
    n_up, n_down = int(low[0].item()), int(high[0].item())
    if n_particles is not None and n_up + n_down != int(n_particles):
        return None
    return CollinearSplit(split=split, n_up=n_up, n_down=n_down)


def _to_numpy(array: Any) -> np.ndarray:
    """Return ``array`` as a numpy array on the host."""
    if isinstance(array, Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def _max_abs(array: np.ndarray) -> float:
    """Largest magnitude of ``array``, scanned in bounded chunks along axis 0."""
    arr = np.asarray(array)
    if arr.size == 0:
        return 0.0
    if arr.size <= _MAX_ABS_CHUNK:
        return float(np.max(np.abs(arr)))
    trailing = int(np.prod(arr.shape[1:])) if arr.ndim > 1 else 1
    rows = max(1, _MAX_ABS_CHUNK // max(1, trailing))
    largest = 0.0
    for start in range(0, arr.shape[0], rows):
        largest = max(largest, float(np.max(np.abs(arr[start : start + rows]))))
    return largest


def is_spin_conserving(
    hcore: Any,
    eri: Any,
    split: int,
    *,
    atol: float = 1e-8,
    rtol: float = 1e-10,
) -> bool:
    """Whether ``hcore``/``eri`` conserve both half-spin counts exactly.

    In the ``[up | down]`` block layout a Sz-conserving operator has a one-body
    matrix with zero cross-half blocks and a chemist-order ERI that vanishes
    unless ``spin(p) == spin(q)`` and ``spin(r) == spin(s)``. This is the exact
    precondition under which the pair α/β enumeration and the pair diagonal's
    same-spin exchange guard reproduce the spinless operator.

    Args:
        hcore: ``(nmo, nmo)`` one-body matrix (block layout).
        eri: ``(nmo, nmo, nmo, nmo)`` chemist-order ``(pq|rs)`` tensor
            (block layout).
        split: half boundary ``L``.
        atol, rtol: a forbidden block is accepted as zero when its largest
            magnitude is at most ``atol + rtol * scale``, with ``scale`` the
            largest magnitude of either input.

    Returns:
        ``True`` when every forbidden one- and two-body spin block is within
        tolerance.
    """
    h = _to_numpy(hcore)
    e = _to_numpy(eri)
    L = int(split)
    if h.shape != (2 * L, 2 * L):
        raise ValueError(f"hcore shape {h.shape} does not match split={L}")
    if e.shape != (2 * L,) * 4:
        raise ValueError(f"eri shape {e.shape} does not match split={L}")
    scale = max(_max_abs(h), _max_abs(e))
    tol = float(atol) + float(rtol) * scale
    # One-body: no coupling between the two halves.
    if _max_abs(h[:L, L:]) > tol or _max_abs(h[L:, :L]) > tol:
        return False
    up, down = slice(0, L), slice(L, 2 * L)
    halves = (up, down)
    # Two-body: keep only (P == Q) and (R == S); the other 12 quads are forbidden.
    for p, q, r, s in _spin_quads():
        if p == q and r == s:
            continue
        if _max_abs(e[halves[p], halves[q], halves[r], halves[s]]) > tol:
            return False
    return True


def _spin_quads() -> list[tuple[int, int, int, int]]:
    """The 16 half-order combinations ``(p, q, r, s)`` of the ERI spin quads."""
    return [(p, q, r, s) for p in (0, 1) for q in (0, 1) for r in (0, 1) for s in (0, 1)]


def _interleaved_permutation(split: int, device: torch.device) -> Tensor:
    """Gather index mapping block order to interleaved order.

    ``perm[k]`` is the block index of interleaved spin-orbital ``k``: even
    ``k = 2i`` maps to up orbital ``i``; odd ``k = 2j + 1`` maps to down orbital
    ``L + j``.
    """
    L = int(split)
    perm = torch.empty(2 * L, dtype=torch.int64, device=device)
    perm[0::2] = torch.arange(L, dtype=torch.int64, device=device)
    perm[1::2] = torch.arange(L, dtype=torch.int64, device=device) + L
    return perm


def permute_block_to_interleaved(integrals: TorchIntegrals, split: int) -> TorchIntegrals:
    """Re-index a block-layout spin-orbital bundle into the pair interleaved layout.

    All five index-bearing fields are permuted (``I1``, ``I2_eri``, ``I1_diag``,
    ``I2_direct``, ``I2_exchange``); ``I0`` and ``n_spinorb`` are unchanged. A
    compact ERI is materialised dense first because the RHF compact structure
    does not survive the permutation, and the returned bundle has
    ``eri_compact=False``.

    Notes:
        The dense ERI is copied once through the four ``index_select`` calls, so
        peak memory holds roughly two ERIs. Accepted for the one-time setup.
    """
    L = int(split)
    if int(integrals.n_spinorb) != 2 * L:
        raise ValueError(f"integral bundle has n_spinorb={integrals.n_spinorb}, expected {2 * L}")
    perm = _interleaved_permutation(L, integrals.I1.device)
    eri = integrals.I2_eri
    if isinstance(eri, CompactEri):
        eri = eri.to_dense()
    eri = (
        eri.index_select(0, perm).index_select(1, perm).index_select(2, perm).index_select(3, perm)
    )
    return TorchIntegrals(
        I0=integrals.I0,
        I1=integrals.I1.index_select(0, perm).index_select(1, perm),
        I2_eri=eri,
        I1_diag=integrals.I1_diag.index_select(0, perm),
        I2_direct=integrals.I2_direct.index_select(0, perm).index_select(1, perm),
        I2_exchange=integrals.I2_exchange.index_select(0, perm).index_select(1, perm),
        n_spinorb=int(integrals.n_spinorb),
        device=integrals.device,
        dtype=integrals.dtype,
        eri_compact=False,
    )


def flat_to_pair_arrays(dets: Tensor, split: int) -> tuple[Tensor, Tensor]:
    """Split ``(N, n_limbs)`` block-layout determinants into ``(alpha, beta)`` limbs.

    Args:
        dets: ``(N, n_limbs)`` int64 limb matrix over ``nmo`` bits.
        split: boundary ``L``; low ``L`` bits are ``alpha``, the rest ``beta``.

    Returns:
        ``(alpha, beta)`` limb matrices, each holding ``L`` bits low-limb-first,
        as expected by :func:`~torch_sci_solver.torch_impl.pairs.pair_basis_from_arrays`.
    """
    row, col = _split_limbs(dets, int(split))
    return col, row


def _rows_to_ints(rows: Tensor) -> list[int]:
    """Python ints of a 1-D word array or an ``(N, n_limbs)`` limb matrix."""
    if rows.dim() == 1:
        return [int(v) for v in rows.detach().cpu().tolist()]
    return [int(v) for v in dets_to_python_ints(rows)]


def pairs_to_flat_dets(alpha: Tensor, beta: Tensor, split: int) -> np.ndarray:
    """Recombine ``(alpha, beta)`` limb rows into block-layout Python integers.

    Returns:
        An ``(N,)`` object-dtype array of ``alpha | (beta << split)``.
    """
    a = _rows_to_ints(alpha)
    b = _rows_to_ints(beta)
    shift = int(split)
    return np.array([ai | (bi << shift) for ai, bi in zip(a, b)], dtype=object)


def inter_to_block_signs(alpha: Tensor, beta: Tensor, split: int) -> Tensor:
    """Per-pair sign ``sigma`` with ``C_block = sigma * C_inter``.

    Thin wrapper over
    :func:`~torch_sci_solver.torch_impl.rdm_pairs._inter_to_block_signs_pair`.
    """
    return _inter_to_block_signs_pair(alpha, beta, int(split))


def pair_basis_flat_index(
    pair_alpha: Tensor,
    pair_beta: Tensor,
    flat_dets: Tensor,
    split: int,
    *,
    n_spinorb: "Optional[int]" = None,
) -> np.ndarray:
    """Index of each pair's determinant in the canonical flat basis order.

    The pair engine returns amplitudes in its own ``(alpha, beta)`` lexicographic
    order; the flat path uses ``spinless_basis_from_array``'s low-limb-first
    order. This map translates between them by limb-row identity, vectorized.

    Raises:
        KeyError: a pair's determinant is absent from ``flat_dets``.
    """
    nmo = 2 * int(split) if n_spinorb is None else int(n_spinorb)
    pair_rows = _merge_halves(
        _as_limb_rows(pair_alpha, int(split)),
        _as_limb_rows(pair_beta, int(split)),
        int(split),
        nmo,
    )
    positions = _row_positions(_as_limb_rows(flat_dets, nmo), pair_rows)
    if bool((positions < 0).any()):
        raise KeyError("a pair determinant is absent from the flat basis")
    return positions.cpu().numpy()


def flat_vector_to_pair(vector: Tensor, flat_index: np.ndarray) -> Tensor:
    """Gather a flat-order vector into pair order (``vector[flat_index]``)."""
    index = torch.as_tensor(flat_index, dtype=torch.int64, device=vector.device)
    return vector[index]


def pair_vector_to_flat(
    pair_vector: Tensor,
    sigma: Tensor,
    flat_index: np.ndarray,
    n_flat: int,
) -> Tensor:
    """Scatter ``sigma * pair_vector`` into a zero flat-order vector of length ``n_flat``."""
    out = torch.zeros(int(n_flat), dtype=pair_vector.dtype, device=pair_vector.device)
    index = torch.as_tensor(flat_index, dtype=torch.int64, device=pair_vector.device)
    out[index] = sigma.to(pair_vector.dtype) * pair_vector
    return out


def n_limbs_for(n_spinorb: int) -> int:
    """Number of int64 limbs a spin-orbital determinant of ``n_spinorb`` bits needs."""
    return _n_limbs_for(int(n_spinorb))


def pair_basis_strings(alpha: Tensor, beta: Tensor, split: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``(alpha, beta)`` arrays in the representation the pair engine prefers.

    A half of at most 64 orbitals is returned as 1-D signed int64 words; a wider
    half keeps its ``(M, n_limbs)`` limb matrix. This matches
    :func:`torch_sci_solver.torch_impl.pairs.pair_basis_from_arrays`'s wide/narrow
    split so a single-word basis stays on the fast path.
    """
    if int(split) <= 64:
        a = alpha if alpha.dim() == 1 else alpha[:, 0]
        b = beta if beta.dim() == 1 else beta[:, 0]
        return a.cpu().numpy().astype(np.int64), b.cpu().numpy().astype(np.int64)
    return alpha.cpu().numpy().astype(np.int64), beta.cpu().numpy().astype(np.int64)


def pair_strings_to_limbs(strings: Any) -> Tensor:
    """Normalize pair strings (1-D words, ``(M, 1)`` or ``(M, n_limbs)``) to limbs.

    A ``uint64`` view from
    :func:`~torch_sci_solver.torch_impl.qiskit_adapter._pair_strs_arrays` is
    reinterpreted as its two's-complement ``int64`` bit pattern, which is what
    the limb reassembly expects.
    """
    arr = np.asarray(strings)
    return torch.from_numpy(np.ascontiguousarray(arr.astype(np.int64))).reshape(
        arr.shape[0], -1 if arr.ndim > 1 else 1
    )


def _pair_rows(pair_alpha: Tensor, pair_beta: Tensor, split: int) -> Tensor:
    """Full block-layout limb rows for ``(alpha, beta)`` pairs at ``split``."""
    nmo = 2 * int(split)
    return _merge_halves(
        _as_limb_rows(pair_alpha, int(split)),
        _as_limb_rows(pair_beta, int(split)),
        int(split),
        nmo,
    )


def flat_to_pair_vector(
    flat_vector: Tensor,
    pair_alpha: Tensor,
    pair_beta: Tensor,
    flat_dets: Tensor,
    split: int,
) -> Tensor:
    """Re-express a flat-order (block-convention) vector in pair order.

    ``C_inter[k] = sigma[k] * C_block[flat_position(k)]``.

    Raises:
        KeyError: a pair's determinant is absent from ``flat_dets``.
    """
    pair_rows = _pair_rows(pair_alpha, pair_beta, split)
    positions = _row_positions(_as_limb_rows(flat_dets, 2 * int(split)), pair_rows)
    if bool((positions < 0).any()):
        raise KeyError("a pair determinant is absent from the flat basis")
    sigma = inter_to_block_signs(pair_alpha, pair_beta, split).to(flat_vector.dtype)
    return flat_vector[positions] * sigma


def pair_to_flat_vector(
    pair_alpha: Tensor,
    pair_beta: Tensor,
    pair_vector: np.ndarray,
    flat_dets: Tensor,
    split: int,
    *,
    n_flat: int,
) -> np.ndarray:
    """Map pair-order amplitudes back to a flat-order (block-convention) vector.

    Pairs whose determinant is not in ``flat_dets`` (a distributed solve may
    carry a Cartesian superset with zero amplitude) are dropped. The lookup is a
    vectorized limb-row search, not a Python dictionary loop.

    Returns:
        A length-``n_flat`` numpy array with the same dtype as ``pair_vector``.
    """
    pair_rows = _pair_rows(pair_alpha, pair_beta, split)
    positions = _row_positions(_as_limb_rows(flat_dets, 2 * int(split)), pair_rows)
    sigma = inter_to_block_signs(pair_alpha, pair_beta, split)
    amplitudes = np.asarray(pair_vector).reshape(-1)
    out = np.zeros(int(n_flat), dtype=amplitudes.dtype)
    position_np = positions.cpu().numpy()
    sigma_np = sigma.cpu().numpy()
    selected = position_np >= 0
    out[position_np[selected]] = sigma_np[selected] * amplitudes[selected]
    return out
