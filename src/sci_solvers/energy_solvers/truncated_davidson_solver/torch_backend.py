"""
Torch (GPU) backend for the multi-root truncated Davidson solver.

This module reimplements the driver in ``truncated_davidson.py`` on ``"cpu"``
and ``"cuda"`` torch devices while keeping the CI vectors and the Hamiltonian
strictly sparse: the alpha/beta determinant space is never materialized as an
``na*nb`` dense array, no dense Hamiltonian is formed, and the subspace matrices
are the only ``O(n_basis**2)`` objects. Sparse vectors are compact
``(idx, val)`` pairs sorted by the flat determinant index
``idx = ia*nb + ib``; connections are generated in chunks of at most
``chunk_size`` candidates and accumulated by merge/scatter-add, then truncated
with a top-k pass.

Notes
-----
The truncated-Davidson-specific pieces are local to this module: the compact
sparse container and merge/scatter/top-k primitives, the multi-root driver
(seeding, buffer roots, convergence/plateau detection, restart and history),
the incremental subspace and its ``torch.linalg.eigh`` solve, and the
support-driven product enumeration (torch-sci has no sparse-support product
excitation table).

Everything physics-related is reused from ``torch_sci_solver``:

* integral bundles: ``sbd_ref.integrals.setup_integrals_from_pyscf_h1_eri``
  plus ``torch_impl.integrals.to_torch_integrals`` for real spatial problems,
  ``torch_impl.integrals.to_torch_integrals_spinless`` for the flat spinless
  embedding, and :func:`sci_solvers.complex_ci_problem._complex_torch_integrals`
  for complex spatial problems;
* Slater-Condon evaluators: ``one_excite_batch``, ``two_excite_batch``,
  ``zero_excite_batch`` and ``zero_excite_batch_spinless`` from
  ``torch_impl.determinants``;
* diagonals: ``make_diag_terms_torch`` (``torch_impl.mult``) and
  ``make_diag_terms_spinless_torch`` (``torch_impl.mult_spinless``) when
  ``precomputed_diag=True``;
* spinless determinant enumeration: ``SpinlessBasis`` /
  ``spinless_basis_from_array`` and the support-driven ``_stream_spinless``
  stream from ``torch_impl.spinless_helpers``;
* the interleaved-to-spin-block sign factor from
  ``torch_impl.rdm_pairs._inter_to_block_signs_pair`` and the occupancy/upper-
  triangle primitives from ``torch_impl.pair_helpers``;
* connection kernels: the entry-parallel Triton kernels
  ``apply_single_entries`` / ``apply_double_entries`` on CUDA when Triton is
  importable (``kernel="auto"``), with the batched evaluators as the CPU and
  fallback path. Each connection chunk is remapped onto chunk-local source and
  target indices so the Triton path stays sparse.

``device="auto"`` selects CUDA when available, otherwise CPU (MPS is rejected:
the arithmetic is float64/complex128), and ``kernel="auto"`` selects the Triton
entry kernels on CUDA when importable, otherwise the batched torch path.
Resolved choices and actual Triton use are reported in ``last_stats``.

The multi-root driver mirrors ``truncated_davidson.truncated_davidson``. The
incremental subspace builds a new column as ``SIGMA = H b_new`` evaluated with
the sparse connection generator, and ``H[i, new] = <b_i | SIGMA>``,
``H[new, i] = conj(H[i, new])`` (conjugate-linear in the first argument, so
complex Hermitian integrals work unchanged). The truncated PCR residual is the
Fig. 4 form ``r = psi + [D - E]^-1 (H - E) psi`` restricted to single/double
connections of each active determinant, with off-diagonal contributions
accumulated per target before the diagonal preconditioner and the ``delta``
threshold are applied.

torch-sci's evaluators work on interleaved-Wick determinant signs while the
returned amplitudes follow the spin-block convention of the rest of the
package; the per-determinant ``+/-1`` similarity is applied when packing the
result (and only there), so the sparse solve itself runs in the interleaved
convention. The spinless embedding is already flat and needs no conversion.

``mode="gdb"`` solves an explicit parallel ``(alpha_i, beta_i)`` pair list: the
torch-sci ``pair_basis_from_arrays`` basis (deduplicated and lexicographically
sorted) defines the flat index, the same excitation-category enumerator is
reused with a sorted pair-key address lookup, and amplitudes stay in torch-sci's
interleaved-Wick convention (the spin-block conversion is skipped).

Single-word int64 CI strings are required (``norb <= 62``), matching the
existing numba path. The default diagonal is evaluated on the fly from the
upstream evaluators, so the default path never allocates ``O(na*nb)`` storage;
passing ``precomputed_diag=True`` opts into the historical dense ``O(na*nb)``
1-D diagonal cache (a 1-D array only -- still no dense CI vector or
Hamiltonian).
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import math
import time
from typing import Any

import numpy as np
import torch
from pyscf.fci import cistring
from scipy.optimize import linear_sum_assignment
from torch_sci_solver.sbd_ref.integrals import setup_integrals_from_pyscf_h1_eri
from torch_sci_solver.torch_impl.determinants import (
    det_from_alpha_beta_batch,
    one_excite_batch,
    two_excite_batch,
    zero_excite_batch,
    zero_excite_batch_spinless,
)
from torch_sci_solver.torch_impl.integrals import (
    to_torch_integrals,
    to_torch_integrals_spinless,
)
from torch_sci_solver.torch_impl.mult import make_diag_terms_torch
from torch_sci_solver.torch_impl.mult_entries_triton import (
    _HAVE_TRITON,
    apply_double_entries,
    apply_single_entries,
)
from torch_sci_solver.torch_impl.mult_pairs import make_diag_terms_pair_torch
from torch_sci_solver.torch_impl.mult_spinless import make_diag_terms_spinless_torch
from torch_sci_solver.torch_impl.pair_helpers import (
    _bit_positions_of_pattern_multilimb,
    _triu_indices,
)
from torch_sci_solver.torch_impl.pairs import pair_basis_from_arrays
from torch_sci_solver.torch_impl.rdm_pairs import _inter_to_block_signs_pair
from torch_sci_solver.torch_impl.spinless_helpers import (
    _stream_spinless,
    spinless_basis_from_array,
)

from sci_solvers.energy_solvers.truncated_davidson_solver import distributed_sparse as _dsp
from sci_solvers.energy_solvers.truncated_davidson_solver.hamiltonian import (
    hf_reference_string,
    insert_reference_strings,
)
from sci_solvers.hamiltonian import HamiltonianData

#: Diagnostics of the most recent ``truncated_davidson_torch`` call.
#: ``max_tensor_elems`` is the largest dynamic scratch tensor allocated (chunk
#: candidates, evaluator batches, merge buffers, subspace matrices); fixed
#: integral tables are excluded, as is the opt-in ``precomputed_diag`` cache
#: (reported separately in ``dense_diag_elems``). ``peak_nnz`` is the largest
#: sparse-vector support seen (post-merge, before truncation). ``device`` is
#: the resolved device string, ``device_requested`` the value the caller
#: passed, ``kernel`` the resolved connection kernel, ``triton_entries``
#: whether at least one Triton entry kernel actually ran, and ``distributed`` /
#: ``rank`` / ``world_size`` / ``backend`` describe the process group.
last_stats: dict[str, int | str | bool] = {
    "max_tensor_elems": 0,
    "peak_nnz": 0,
    "device": "cpu",
    "device_requested": "cpu",
    "kernel": "torch",
    "triton_entries": False,
    "dense_diag_elems": 0,
    "distributed": False,
    "rank": 0,
    "world_size": 1,
    "backend": "none",
}

_PCR_FLOOR = 1e-10
_NORMALIZE_TOL = 1e-14
_SCRATCH_ELEMS = 1 << 21
_MAX_NORB = 62
_SUPPORTED_DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)
_STREAM_BYTES_PER_ENTRY = 8 * 12


def _reset_stats(
    device_requested: str | torch.device,
    device: torch.device,
    kernel: str,
    *,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    backend: str = "none",
) -> None:
    """Reset the module-level diagnostics for a new solve."""
    last_stats["max_tensor_elems"] = 0
    last_stats["peak_nnz"] = 0
    last_stats["device"] = str(device)
    last_stats["device_requested"] = str(device_requested)
    last_stats["kernel"] = kernel
    last_stats["triton_entries"] = False
    last_stats["dense_diag_elems"] = 0
    last_stats["distributed"] = bool(distributed)
    last_stats["rank"] = int(rank)
    last_stats["world_size"] = int(world_size)
    last_stats["backend"] = str(backend)


def _note_elems(count: int) -> None:
    """Record a newly allocated scratch tensor of ``count`` elements."""
    count = int(count)
    last_stats["max_tensor_elems"] = max(count, int(last_stats["max_tensor_elems"]))


def _note_nnz(count: int) -> None:
    """Record the support size of a sparse vector."""
    count = int(count)
    last_stats["peak_nnz"] = max(count, int(last_stats["peak_nnz"]))


def _resolve_device(requested: str | torch.device) -> torch.device:
    """Resolve ``"auto"`` to CUDA when available, otherwise CPU.

    An explicit device is honored as given. MPS is rejected because the
    algorithm's arithmetic is float64/complex128, which torch's MPS backend
    does not support.
    """
    if isinstance(requested, str) and requested == "auto":
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved = torch.device(requested)
    if resolved.type == "mps":
        raise ValueError(
            "truncated_davidson_torch requires float64/complex128 arithmetic, which "
            "torch's MPS backend does not support; use device='auto', 'cpu' or 'cuda'."
        )
    return resolved


def _resolve_kernel(requested: str, device: torch.device) -> str:
    """Resolve ``kernel="auto"`` and validate an explicit kernel request.

    ``auto`` selects the Triton entry kernels on CUDA when Triton is
    importable, else the batched torch evaluators; CPU always uses torch. An
    explicit ``"triton"`` that cannot run raises with an actionable message
    (mirroring torch-sci) instead of silently falling back.
    """
    if requested not in ("auto", "torch", "triton"):
        raise ValueError(f"kernel must be 'auto', 'torch' or 'triton', got {requested!r}.")
    if requested == "torch":
        return "torch"
    if requested == "triton":
        if device.type != "cuda":
            raise RuntimeError(
                f"kernel='triton' requires a CUDA device; got device={device}. "
                "Use kernel='torch' on CPU."
            )
        if not _HAVE_TRITON:
            raise RuntimeError(
                "kernel='triton' requires Triton (pip install triton). "
                "Use kernel='torch' otherwise."
            )
        return "triton"
    if device.type == "cuda" and _HAVE_TRITON:
        return "triton"
    return "torch"


# ---------------------------------------------------------------------------
# Sparse (compact sorted idx/val) vector primitives
# ---------------------------------------------------------------------------


def _empty_vector(dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return an empty compact sparse vector on ``device``."""
    return (
        torch.empty(0, dtype=torch.int64, device=device),
        torch.empty(0, dtype=dtype, device=device),
    )


def _merge_add(
    parts: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum compact sparse vectors that may share indices.

    Concatenates the inputs, sorts by index, and scatter-adds equal indices so
    the result is again a compact index-sorted vector. This is the only
    accumulation primitive used by the backend; it never densifies to the
    ``na*nb`` CI dimension.
    """
    idx = torch.cat([p[0] for p in parts])
    val = torch.cat([p[1] for p in parts])
    if idx.numel() == 0:
        return idx, val
    _note_elems(idx.numel())

    order = torch.argsort(idx)
    idx = idx[order]
    val = val[order]

    new_group = torch.ones(idx.numel(), dtype=torch.bool, device=idx.device)
    new_group[1:] = idx[1:] != idx[:-1]
    starts = torch.nonzero(new_group, as_tuple=False).squeeze(1)
    groups = torch.cumsum(new_group.to(torch.int64), dim=0) - 1
    uniq = idx[starts]
    out = torch.zeros(uniq.numel(), dtype=val.dtype, device=idx.device)
    out.scatter_add_(0, groups, val)
    _note_elems(uniq.numel())
    _note_nnz(uniq.numel())
    return uniq, out


def _sparse_dot(
    idx1: torch.Tensor,
    val1: torch.Tensor,
    idx2: torch.Tensor,
    val2: torch.Tensor,
) -> torch.Tensor:
    """``sum_i conj(val1_i) * val2_i`` over the intersection of two compact vectors.

    The first argument is conjugate-linear, matching ``<a|b>`` for complex
    amplitudes (a no-op for real ones).
    """
    if idx1.numel() == 0 or idx2.numel() == 0:
        return torch.zeros((), dtype=val1.dtype, device=val1.device)
    pos = torch.searchsorted(idx2, idx1)
    pos_c = pos.clamp(max=idx2.numel() - 1)
    hit = (pos < idx2.numel()) & (idx2[pos_c] == idx1)
    gathered = torch.where(hit, val2[pos_c], torch.zeros_like(val2[pos_c]))
    return (torch.conj(val1) * gathered).sum()


def _norm(val: torch.Tensor) -> torch.Tensor:
    """Euclidean norm ``sqrt(sum |v_i|^2)`` of a compact vector."""
    return torch.sqrt((val.abs() ** 2).sum())


def _normalize_inplace(val: torch.Tensor, tol: float = _NORMALIZE_TOL) -> None:
    """Normalize a compact vector in place; no-op when the norm is below ``tol``."""
    norm_sq = (val.abs() ** 2).sum()
    denom = torch.where(
        norm_sq > tol * tol,
        torch.sqrt(norm_sq),
        torch.ones_like(norm_sq),
    )
    val.div_(denom.to(val.real.dtype))


def _truncate_topk(
    idx: torch.Tensor,
    val: torch.Tensor,
    target_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the ``target_size`` largest-magnitude entries, re-sorted by index."""
    target_size = max(int(target_size), 1)
    if idx.numel() <= target_size:
        return idx, val
    sel = torch.topk(val.abs(), target_size).indices
    out_idx = idx[sel]
    out_val = val[sel]
    order = torch.argsort(out_idx)
    _note_elems(idx.numel())
    return out_idx[order], out_val[order]


# -- distributed-aware operation dispatch (single-process paths unchanged) ----


def _dot_op(problem: "_TorchProblem", idx1, val1, idx2, val2):
    """Sparse dot: local when single-process, all-rank summed when distributed."""
    if problem.dist is None:
        return _sparse_dot(idx1, val1, idx2, val2)
    return problem.dist.dot(idx1, val1, idx2, val2)


def _norm_op(problem: "_TorchProblem", val: torch.Tensor) -> torch.Tensor:
    """Sparse norm with the global all-rank sum in distributed mode."""
    if problem.dist is None:
        return _norm(val)
    return problem.dist.norm(val)


def _normalize_op(problem: "_TorchProblem", val: torch.Tensor) -> None:
    """Normalize by the global norm in distributed mode."""
    if problem.dist is None:
        _normalize_inplace(val)
    else:
        problem.dist.normalize_inplace(val)


def _truncate_op(problem: "_TorchProblem", idx: torch.Tensor, val: torch.Tensor, target_size: int):
    """Top-k truncation, global and deterministic in distributed mode."""
    if problem.dist is None:
        return _truncate_topk(idx, val, target_size)
    return problem.dist.truncate_topk(idx, val, target_size)


def _support_size_op(problem: "_TorchProblem", idx: torch.Tensor) -> int:
    """Support size used for the shared truncation schedule.

    The growth target must agree on every rank, so distributed mode sums the
    local supports; a rank may legitimately hold an empty slice of a globally
    non-empty residual.
    """
    if problem.dist is None:
        return int(idx.numel())
    return problem.dist.global_count(idx)


# ---------------------------------------------------------------------------
# Bit-string helpers for product-space enumeration and addressing
# ---------------------------------------------------------------------------


def _decode(bits: torch.Tensor, norb: int, nelec: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sorted ``(n, nelec)`` occupied and ``(n, norb-nelec)`` virtual indices."""
    rows = bits.unsqueeze(-1)
    occ = _bit_positions_of_pattern_multilimb(rows, norb, nelec)
    virt = _bit_positions_of_pattern_multilimb(rows ^ ((1 << norb) - 1), norb, norb - nelec)
    _note_elems(occ.numel() + virt.numel())
    return occ, virt


def _bit(index: torch.Tensor) -> torch.Tensor:
    """``1 << index`` as an int64 tensor (broadcasting over ``index``)."""
    one = torch.ones((), dtype=torch.int64, device=index.device)
    return torch.bitwise_left_shift(one, index)


def _pair_indices(n: int, device: torch.device) -> torch.Tensor:
    """All ``(i, j)`` with ``0 <= i < j < n`` as an ``(n_pairs, 2)`` tensor."""
    rows, cols = _triu_indices(n, device=device)
    return torch.stack((rows, cols), dim=1)


def _addr_lookup(strs: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Map bitmasks to addresses in sorted ``strs``; ``-1`` for absent strings."""
    n = strs.numel()
    pos = torch.searchsorted(strs, bits.contiguous())
    pos_c = pos.clamp(max=n - 1)
    valid = (pos < n) & (strs[pos_c] == bits)
    return torch.where(valid, pos, torch.full_like(pos, -1))


# ---------------------------------------------------------------------------
# Problem context: determinant space, integrals, sparse operator
# ---------------------------------------------------------------------------


class _TorchProblem:
    """Device-resident determinant space and sparse Hamiltonian operations.

    Holds the sorted CI strings, the upstream integral bundle and the chunking
    strategy. ``connections`` is the shared single/double excitation generator used
    by both ``matvec`` and the PCR residual; it emits only
    ``(target_index, matrix_element)`` pairs for determinants present in the
    selected space, with matrix elements evaluated by the torch-sci
    Slater-Condon kernels.
    """

    dim: int
    integrals: Any

    def __init__(
        self,
        one_body_tensor: np.ndarray,
        two_body_tensor: np.ndarray,
        norb: int,
        nelec: tuple[int, int],
        ci_strings: tuple[np.ndarray, np.ndarray] | None,
        *,
        device: str | torch.device,
        dtype: torch.dtype,
        kernel: str,
        mode: str = "tpb",
        precomputed_diag: bool,
        add_reference_determinant: bool,
        chunk_size: int,
        verbose: bool,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.kernel = kernel
        self.mode = mode
        self.gdb = mode == "gdb"
        self.triton_used = False
        # Set by the distributed launcher after the determinant dimension is
        # known; ``None`` keeps the single-process path untouched.
        self.dist: _dsp.DistributedSparse | None = None
        self.real_dtype = (
            torch.float32 if dtype in (torch.float32, torch.complex64) else torch.float64
        )
        self.norb = int(norb)
        if self.norb > _MAX_NORB:
            raise ValueError(
                f"the torch backend stores CI strings as single int64 words, so "
                f"norb <= {_MAX_NORB} is required (got {self.norb})."
            )
        self.nelec_a = int(nelec[0])
        self.nelec_b = int(nelec[1])
        for n_elec in (self.nelec_a, self.nelec_b):
            if n_elec < 0 or n_elec > self.norb:
                raise ValueError(f"invalid electron count {n_elec} for norb={self.norb}.")
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        self.selected = ci_strings is not None

        if self.gdb:
            self._resolve_pair_basis(ci_strings, add_reference_determinant, verbose)
            self.na = self.dim
            self.nb = 1
            self.strs_a = self.pair_basis.alpha_of_pair.to(self.device)
            self.strs_b = self.pair_basis.beta_of_pair.to(self.device)
            self._build_pair_lookup()
        else:
            self.strs_a_host, self.strs_b_host = self._resolve_strings(
                ci_strings, add_reference_determinant, verbose
            )
            self.na = self.strs_a_host.shape[0]
            self.nb = self.strs_b_host.shape[0]
            self.dim = self.na * self.nb
            self.strs_a = torch.as_tensor(self.strs_a_host, dtype=torch.int64, device=self.device)
            self.strs_b = torch.as_tensor(self.strs_b_host, dtype=torch.int64, device=self.device)

        # A flat spin-orbital problem is passed through the (N, 0) embedding with
        # a single trivial beta string; it has no alpha/beta product structure.
        # An explicit GDB pair list is never the flat spinless embedding.
        self.spinless = (not self.gdb) and self.nelec_b == 0 and self.nb == 1
        if self.spinless:
            # The spinless operator is complex Hermitian by construction.
            self.dtype = torch.complex128
            self.real_dtype = torch.float64

        hcore, eri = self._normalize_integrals(one_body_tensor, two_body_tensor)
        self._build_integrals(hcore, eri)
        self.entry_batch = max(
            1, min(self.chunk_size, _SCRATCH_ELEMS // max(self.integrals.n_spinorb, 1))
        )
        self.n_spinorb = self.integrals.n_spinorb

        n_empty = self.norb - self.nelec_a
        if self.spinless:
            self.moves_per_det = self.nelec_a * n_empty + (
                self.nelec_a * (self.nelec_a - 1) // 2
            ) * (n_empty * (n_empty - 1) // 2)
        else:
            nva = n_empty
            nvb = self.norb - self.nelec_b
            cross_moves = self.nelec_a * nva * self.nelec_b * nvb
            self.moves_per_det = (
                self.nelec_a * nva
                + self.nelec_b * nvb
                + (self.nelec_a * (self.nelec_a - 1) // 2) * (nva * (nva - 1) // 2)
                + (self.nelec_b * (self.nelec_b - 1) // 2) * (nvb * (nvb - 1) // 2)
                + cross_moves
            )
        # Source determinants per product connection chunk; the spinless path
        # is chunked by the upstream stream's ``budget_bytes`` instead.
        self.chunk_n = max(1, min(self.chunk_size, _SCRATCH_ELEMS) // max(self.moves_per_det, 1))
        self.stream_budget = max(1, self.entry_batch * _STREAM_BYTES_PER_ENTRY)

        self.dense_diag = self._build_dense_diagonal() if precomputed_diag else None

    # -- construction helpers ------------------------------------------------

    def _resolve_strings(
        self,
        ci_strings: tuple[np.ndarray, np.ndarray] | None,
        add_reference_determinant: bool,
        verbose: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate the full canonical strings or adopt the selected list."""
        if ci_strings is not None:
            strs_a = np.asarray(ci_strings[0], dtype=np.int64)
            strs_b = np.asarray(ci_strings[1], dtype=np.int64)
            if strs_a.ndim != 1 or strs_b.ndim != 1:
                raise ValueError(
                    "the torch backend supports single-word int64 CI strings only "
                    "(one int64 per determinant)."
                )
            if add_reference_determinant:
                strs_a, strs_b = insert_reference_strings(
                    strs_a, strs_b, (self.nelec_a, self.nelec_b), verbose=verbose
                )
        else:
            strs_a = np.asarray(
                cistring.make_strings(range(self.norb), self.nelec_a), dtype=np.int64
            )
            strs_b = np.asarray(
                cistring.make_strings(range(self.norb), self.nelec_b), dtype=np.int64
            )
        if strs_a.size == 0 or strs_b.size == 0:
            raise ValueError("ci_strings must contain at least one string per spin.")
        return np.ascontiguousarray(strs_a), np.ascontiguousarray(strs_b)

    def _resolve_pair_basis(
        self,
        ci_strings: tuple[np.ndarray, np.ndarray] | None,
        add_reference_determinant: bool,
        verbose: bool,
    ) -> None:
        """Normalize a parallel ``(alpha_i, beta_i)`` pair list through torch-sci.

        Duplicate pairs are collapsed and the pair set is lexicographically
        sorted, which defines the GDB flat index. The Hartree-Fock pair is
        injected before normalization when requested and missing.
        """
        if ci_strings is None:
            raise ValueError(
                "mode='gdb' requires an explicit parallel (strs_a, strs_b) pair list; "
                "ci_strings=None is the product-space full-CI space."
            )
        strs_a = np.asarray(ci_strings[0], dtype=np.int64)
        strs_b = np.asarray(ci_strings[1], dtype=np.int64)
        if strs_a.ndim != 1 or strs_b.ndim != 1:
            raise ValueError(
                "mode='gdb' supports single-word int64 pair lists only (one int64 per determinant)."
            )
        if strs_a.size != strs_b.size:
            raise ValueError(
                "mode='gdb' pair lists must have equal length: strs_a[i] and "
                f"strs_b[i] form one determinant (got {strs_a.size} vs {strs_b.size})."
            )
        if strs_a.size == 0:
            raise ValueError("mode='gdb' requires at least one determinant pair.")
        rows = np.unique(np.stack([strs_a, strs_b], axis=1), axis=0)
        if add_reference_determinant:
            hf_a = hf_reference_string(self.nelec_a)
            hf_b = hf_reference_string(self.nelec_b)
            present = np.any((rows[:, 0] == hf_a) & (rows[:, 1] == hf_b))
            if not present:
                rows = np.unique(np.vstack([rows, [hf_a, hf_b]]), axis=0)
                if verbose:
                    print("  injecting missing HF pair into the GDB pair list")
        self.pair_basis = pair_basis_from_arrays(
            rows[:, 0], rows[:, 1], n_orb=self.norb, device=self.device
        )
        self.dim = int(self.pair_basis.alpha_of_pair.shape[0])
        self.strs_a_host = np.ascontiguousarray(
            self.pair_basis.alpha_of_pair.detach().cpu().numpy(), dtype=np.int64
        )
        self.strs_b_host = np.ascontiguousarray(
            self.pair_basis.beta_of_pair.detach().cpu().numpy(), dtype=np.int64
        )
        if self.strs_a_host.ndim != 1 or self.strs_b_host.ndim != 1:
            raise ValueError(
                "the torch GDB backend stores CI strings as single int64 words, so "
                f"norb <= {_MAX_NORB} is required (got {self.norb})."
            )
        if self.strs_a_host.size != rows.shape[0]:
            raise RuntimeError(
                "pair_basis_from_arrays changed the pair count; the GDB flat index "
                "would not align with the caller's pair list."
            )

    def _build_pair_lookup(self) -> None:
        """Sorted pair key ``alpha_uid * n_unique_betas + beta_uid`` for addressing."""
        self._pair_unique_a = torch.unique(self.strs_a)
        self._pair_unique_b = torch.unique(self.strs_b)
        n_beta = int(self._pair_unique_b.numel())
        uid_a = torch.searchsorted(self._pair_unique_a, self.strs_a)
        uid_b = torch.searchsorted(self._pair_unique_b, self.strs_b)
        self._pair_n_beta = n_beta
        self._pair_key = uid_a * n_beta + uid_b
        if self.dim > 1 and not bool(torch.all(self._pair_key[1:] >= self._pair_key[:-1])):
            raise RuntimeError(
                "the GDB pair basis is not lexicographically sorted; torch-sci's "
                "pair-order contract is violated."
            )

    def _pair_addr_lookup(self, bit_a: torch.Tensor, bit_b: torch.Tensor) -> torch.Tensor:
        """Map ``(alpha, beta)`` bitmask pairs to GDB flat indices; ``-1`` if absent."""
        bit_a = bit_a.contiguous()
        bit_b = bit_b.contiguous()
        n_a = self._pair_unique_a.numel()
        n_b = self._pair_unique_b.numel()
        ua = torch.searchsorted(self._pair_unique_a, bit_a)
        ub = torch.searchsorted(self._pair_unique_b, bit_b)
        ua_c = ua.clamp(max=n_a - 1)
        ub_c = ub.clamp(max=n_b - 1)
        valid = (ua < n_a) & (ub < n_b)
        valid = valid & (self._pair_unique_a[ua_c] == bit_a)
        valid = valid & (self._pair_unique_b[ub_c] == bit_b)
        key = ua_c * self._pair_n_beta + ub_c
        pos = torch.searchsorted(self._pair_key, key)
        pos_c = pos.clamp(max=self.dim - 1)
        valid = valid & (pos < self.dim) & (self._pair_key[pos_c] == key)
        return torch.where(valid, pos, torch.full_like(pos, -1))

    def _normalize_integrals(
        self, one_body_tensor: np.ndarray, two_body_tensor: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate shapes and expand packed real ERIs through ``HamiltonianData``."""
        data = HamiltonianData(
            hcore=one_body_tensor,
            eri=two_body_tensor,
            e_nuc=0.0,
            num_orbitals=self.norb,
            num_elec_a=self.nelec_a,
            num_elec_b=self.nelec_b,
        )
        return data.hcore, data.eri

    def _build_integrals(self, hcore: np.ndarray, eri: np.ndarray) -> None:
        """Build the torch-sci integral bundle for the active path."""
        if self.spinless:
            self.basis = spinless_basis_from_array(
                self.strs_a_host,
                n_spinorb=self.norb,
                n_particles=self.nelec_a,
                device=self.device,
            )
            dets = self.basis.dets
            if dets.shape[0] != self.na or not torch.equal(dets[:, 0], self.strs_a):
                raise ValueError(
                    "flat spinless determinants must be sorted and unique "
                    "(the selected basis is mapped straight onto flat indices)."
                )
            self.integrals = to_torch_integrals_spinless(
                hcore,
                eri,
                0.0,
                device=self.device,
                dtype=torch.complex128,
            )
            return

        if np.iscomplexobj(hcore) or np.iscomplexobj(eri):
            from sci_solvers.complex_ci_problem import (  # noqa: PLC0415
                _complex_torch_integrals,
            )

            self.integrals = _complex_torch_integrals(
                hcore, eri, self.norb, self.device, self.dtype
            )
        else:
            i0, i1, i2 = setup_integrals_from_pyscf_h1_eri(hcore, eri, 0.0)
            self.integrals = to_torch_integrals(i0, i1, i2, device=self.device, dtype=self.dtype)

    def _build_dense_diagonal(self) -> torch.Tensor:
        """Materialize the opt-in ``O(dim)`` 1-D diagonal through torch-sci."""
        if self.gdb:
            diag = make_diag_terms_pair_torch(
                self.pair_basis, self.norb, self.integrals, chunk_size=self.entry_batch
            )
        elif self.spinless:
            diag = make_diag_terms_spinless_torch(self.basis, self.integrals)
        else:
            diag = make_diag_terms_torch(
                self.strs_a,
                self.strs_b,
                self.norb,
                self.integrals,
                chunk_size=self.entry_batch,
            )
        last_stats["dense_diag_elems"] = int(diag.numel())
        return diag

    # -- diagonal ------------------------------------------------------------

    def _diag_from_bits(self, bit_a: torch.Tensor, bit_b: torch.Tensor) -> torch.Tensor:
        """``H_ii`` for product determinant bitmask pairs via ``zero_excite_batch``."""
        if bit_a.numel() == 0:
            return torch.empty(0, dtype=self.real_dtype, device=self.device)
        det = det_from_alpha_beta_batch(bit_a, bit_b, self.norb)
        _note_elems(det.numel())
        parts = []
        for start in range(0, det.shape[0], self.entry_batch):
            end = min(det.shape[0], start + self.entry_batch)
            _note_elems((end - start) * self.n_spinorb)
            hii = zero_excite_batch(
                det[start:end],
                None,
                self.n_spinorb,
                self.integrals.I0,
                self.integrals.I1_diag,
                self.integrals.I2_direct,
                self.integrals.I2_exchange,
            )
            parts.append(hii.real)
        return torch.cat(parts) if len(parts) > 1 else parts[0]

    def _spinless_diag(self, flat: torch.Tensor) -> torch.Tensor:
        """``H_ii`` for flat spin-orbital indices via ``zero_excite_batch_spinless``."""
        if flat.numel() == 0:
            return torch.empty(0, dtype=self.real_dtype, device=self.device)
        parts = []
        for start in range(0, flat.numel(), self.entry_batch):
            end = min(flat.numel(), start + self.entry_batch)
            dets = self.basis.dets[flat[start:end]]
            _note_elems(dets.numel())
            hii = zero_excite_batch_spinless(
                dets,
                None,
                self.n_spinorb,
                self.integrals.I0,
                self.integrals.I1_diag,
                self.integrals.I2_direct,
                self.integrals.I2_exchange,
            )
            parts.append(hii.real)
        return torch.cat(parts) if len(parts) > 1 else parts[0]

    def diag_for_flat(self, flat: torch.Tensor) -> torch.Tensor:
        """Diagonal elements for flat determinant/pair indices."""
        if self.dense_diag is not None:
            return self.dense_diag[flat]
        if self.gdb:
            return self._diag_from_bits(self.strs_a[flat], self.strs_b[flat])
        if self.spinless:
            return self._spinless_diag(flat)
        ia = torch.div(flat, self.nb, rounding_mode="floor")
        ib = torch.remainder(flat, self.nb)
        return self._diag_from_bits(self.strs_a[ia], self.strs_b[ib])

    # -- connection evaluation ----------------------------------------------

    def _eval_entries(self, fn, det, args: tuple, tail: tuple) -> torch.Tensor:
        """Evaluate a torch-sci Slater-Condon batch in entry-bounded slices."""
        n = det.shape[0]
        if n == 0:
            return torch.empty(0, dtype=self.dtype, device=self.device)
        parts = []
        for start in range(0, n, self.entry_batch):
            end = min(n, start + self.entry_batch)
            _note_elems((end - start) * self.n_spinorb)
            parts.append(fn(det[start:end], None, *(a[start:end] for a in args), *tail))
        return torch.cat(parts) if len(parts) > 1 else parts[0]

    def _eval_single(self, det: torch.Tensor, an: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
        """``one_excite_batch(det=source, i=an, a=cr)`` in entry-bounded slices."""
        return self._eval_entries(
            one_excite_batch,
            det,
            (an, cr),
            (self.integrals.I1, self.integrals.I2_eri, self.integrals.n_spinorb),
        )

    def _eval_double(
        self,
        det: torch.Tensor,
        an0: torch.Tensor,
        an1: torch.Tensor,
        cr0: torch.Tensor,
        cr1: torch.Tensor,
    ) -> torch.Tensor:
        """``two_excite_batch(det=source, i=an, a=cr)`` in entry-bounded slices."""
        return self._eval_entries(
            two_excite_batch,
            det,
            (an0, an1, cr0, cr1),
            (self.integrals.I2_eri,),
        )

    @staticmethod
    def _expand_to(value: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        """Broadcast a per-source tensor over a move shape whose first axis is the source.

        The input's leading axes must already match the start of ``shape`` (a
        bare ``(n,)`` source vector is padded with trailing singleton axes).
        """
        padded = value.reshape(value.shape + (1,) * (len(shape) - value.dim()))
        return padded.expand(*shape)

    @staticmethod
    def _expand_det(det: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        """Broadcast ``(n, limbs)`` source determinants over a move shape."""
        n, limbs = det.shape
        view = (n,) + (1,) * (len(shape) - 1) + (limbs,)
        return det.reshape(view).expand(*shape, limbs).reshape(-1, limbs)

    def _product_tables(self, bit_a0: torch.Tensor, bit_b0: torch.Tensor) -> list[dict[str, Any]]:
        """Enumerate one product source chunk into per-category entry tables.

        torch-sci has no support-driven product excitation table, so the
        determinant enumeration is local. Each category carries the source
        positions, global target indices, target block strings and the
        ``an``/``cr`` spin-orbital tables in the batched convention
        (``an`` = source-occupied, ``cr`` = target-occupied); the consumer
        either evaluates the elements with the batched torch kernels or feeds
        the tables to the Triton entry kernels.
        """
        n = bit_a0.numel()
        device = self.device
        rows = torch.arange(n, dtype=torch.int64, device=device)

        occ_a, virt_a = _decode(bit_a0, self.norb, self.nelec_a)
        occ_b, virt_b = _decode(bit_b0, self.norb, self.nelec_b)
        nva = virt_a.shape[1]
        nvb = virt_b.shape[1]
        src_det = det_from_alpha_beta_batch(bit_a0, bit_b0, self.norb)
        _note_elems(src_det.numel())

        cats: list[dict[str, Any]] = []

        def emit(
            kind: str,
            tgt_bit_a: torch.Tensor,
            tgt_bit_b: torch.Tensor,
            det: torch.Tensor,
            src: torch.Tensor,
            an0: torch.Tensor,
            cr0: torch.Tensor,
            an1: torch.Tensor | None = None,
            cr1: torch.Tensor | None = None,
        ) -> None:
            """Filter by address validity and append one move category."""
            if self.gdb:
                flat = self._pair_addr_lookup(tgt_bit_a, tgt_bit_b)
                valid = flat >= 0
            else:
                addr_a = _addr_lookup(self.strs_a, tgt_bit_a)
                addr_b = _addr_lookup(self.strs_b, tgt_bit_b)
                valid = (addr_a >= 0) & (addr_b >= 0)
                flat = addr_a * self.nb + addr_b
            _note_elems(max(det.numel(), src.numel()))
            cat: dict[str, Any] = {
                "kind": kind,
                "tgt": flat[valid],
                "src": src[valid],
                "an0": an0[valid],
                "cr0": cr0[valid],
                "det": det[valid],
                "tgt_a": tgt_bit_a[valid],
                "tgt_b": tgt_bit_b[valid],
            }
            if an1 is not None and cr1 is not None:
                cat["an1"] = an1[valid]
                cat["cr1"] = cr1[valid]
            cats.append(cat)

        # ---- alpha singles: i -> a, beta fixed ----
        if self.nelec_a > 0 and nva > 0:
            shape: tuple[int, ...] = (n, self.nelec_a, nva)
            i_3d = self._expand_to(occ_a[:, :, None], shape)
            a_3d = self._expand_to(virt_a[:, None, :], shape)
            tgt_a = torch.bitwise_xor(self._expand_to(bit_a0, shape), _bit(i_3d))
            tgt_a = torch.bitwise_xor(tgt_a, _bit(a_3d)).reshape(-1)
            tgt_b = self._expand_to(bit_b0, shape).reshape(-1)
            emit(
                "single",
                tgt_a,
                tgt_b,
                self._expand_det(src_det, shape),
                self._expand_to(rows, shape).reshape(-1),
                (2 * i_3d).reshape(-1),
                (2 * a_3d).reshape(-1),
            )

        # ---- beta singles: j -> b, alpha fixed ----
        if self.nelec_b > 0 and nvb > 0:
            shape = (n, self.nelec_b, nvb)
            j_3d = self._expand_to(occ_b[:, :, None], shape)
            b_3d = self._expand_to(virt_b[:, None, :], shape)
            tgt_b = torch.bitwise_xor(self._expand_to(bit_b0, shape), _bit(j_3d))
            tgt_b = torch.bitwise_xor(tgt_b, _bit(b_3d)).reshape(-1)
            tgt_a = self._expand_to(bit_a0, shape).reshape(-1)
            emit(
                "single",
                tgt_a,
                tgt_b,
                self._expand_det(src_det, shape),
                self._expand_to(rows, shape).reshape(-1),
                (2 * j_3d + 1).reshape(-1),
                (2 * b_3d + 1).reshape(-1),
            )

        # ---- same-spin alpha doubles: i<j -> a<b ----
        occ_pa = self.nelec_a * (self.nelec_a - 1) // 2
        virt_pa = nva * (nva - 1) // 2
        if occ_pa > 0 and virt_pa > 0:
            shape = (n, occ_pa, virt_pa)
            ip = occ_a[:, _pair_indices(self.nelec_a, device)]
            vp = virt_a[:, _pair_indices(nva, device)]
            i_3d = self._expand_to(ip[..., 0].unsqueeze(-1), shape)
            j_3d = self._expand_to(ip[..., 1].unsqueeze(-1), shape)
            a_3d = self._expand_to(vp[..., 0].unsqueeze(1), shape)
            b_3d = self._expand_to(vp[..., 1].unsqueeze(1), shape)
            tgt_a = torch.bitwise_xor(self._expand_to(bit_a0, shape), _bit(i_3d))
            tgt_a = torch.bitwise_xor(tgt_a, _bit(j_3d))
            tgt_a = torch.bitwise_xor(tgt_a, _bit(a_3d))
            tgt_a = torch.bitwise_xor(tgt_a, _bit(b_3d)).reshape(-1)
            tgt_b = self._expand_to(bit_b0, shape).reshape(-1)
            emit(
                "double",
                tgt_a,
                tgt_b,
                self._expand_det(src_det, shape),
                self._expand_to(rows, shape).reshape(-1),
                (2 * i_3d).reshape(-1),
                (2 * a_3d).reshape(-1),
                (2 * j_3d).reshape(-1),
                (2 * b_3d).reshape(-1),
            )

        # ---- same-spin beta doubles: i<j -> a<b ----
        occ_pb = self.nelec_b * (self.nelec_b - 1) // 2
        virt_pb = nvb * (nvb - 1) // 2
        if occ_pb > 0 and virt_pb > 0:
            shape = (n, occ_pb, virt_pb)
            ip = occ_b[:, _pair_indices(self.nelec_b, device)]
            vp = virt_b[:, _pair_indices(nvb, device)]
            i_3d = self._expand_to(ip[..., 0].unsqueeze(-1), shape)
            j_3d = self._expand_to(ip[..., 1].unsqueeze(-1), shape)
            a_3d = self._expand_to(vp[..., 0].unsqueeze(1), shape)
            b_3d = self._expand_to(vp[..., 1].unsqueeze(1), shape)
            tgt_b = torch.bitwise_xor(self._expand_to(bit_b0, shape), _bit(i_3d))
            tgt_b = torch.bitwise_xor(tgt_b, _bit(j_3d))
            tgt_b = torch.bitwise_xor(tgt_b, _bit(a_3d))
            tgt_b = torch.bitwise_xor(tgt_b, _bit(b_3d)).reshape(-1)
            tgt_a = self._expand_to(bit_a0, shape).reshape(-1)
            emit(
                "double",
                tgt_a,
                tgt_b,
                self._expand_det(src_det, shape),
                self._expand_to(rows, shape).reshape(-1),
                (2 * i_3d + 1).reshape(-1),
                (2 * a_3d + 1).reshape(-1),
                (2 * j_3d + 1).reshape(-1),
                (2 * b_3d + 1).reshape(-1),
            )

        # ---- cross-spin doubles: i(a) -> a, j(b) -> b ----
        if self.nelec_a > 0 and nva > 0 and self.nelec_b > 0 and nvb > 0:
            shape = (n, self.nelec_a, nva, self.nelec_b, nvb)
            i_5d = self._expand_to(occ_a[:, :, None, None, None], shape)
            a_5d = self._expand_to(virt_a[:, None, :, None, None], shape)
            j_5d = self._expand_to(occ_b[:, None, None, :, None], shape)
            b_5d = self._expand_to(virt_b[:, None, None, None, :], shape)
            tgt_a = torch.bitwise_xor(self._expand_to(bit_a0, shape), _bit(i_5d))
            tgt_a = torch.bitwise_xor(tgt_a, _bit(a_5d)).reshape(-1)
            tgt_b = torch.bitwise_xor(self._expand_to(bit_b0, shape), _bit(j_5d))
            tgt_b = torch.bitwise_xor(tgt_b, _bit(b_5d)).reshape(-1)
            emit(
                "double",
                tgt_a,
                tgt_b,
                self._expand_det(src_det, shape),
                self._expand_to(rows, shape).reshape(-1),
                (2 * i_5d).reshape(-1),
                (2 * a_5d).reshape(-1),
                (2 * j_5d + 1).reshape(-1),
                (2 * b_5d + 1).reshape(-1),
            )

        return cats

    def _eval_torch_category(self, cat: dict[str, Any]) -> torch.Tensor:
        """Evaluate one entry-table category with the batched torch kernels."""
        if cat["kind"] == "single":
            return self._eval_single(cat["det"], cat["an0"], cat["cr0"])
        return self._eval_double(cat["det"], cat["an0"], cat["an1"], cat["cr0"], cat["cr1"])

    def _triton_unsupported(self, name: str) -> RuntimeError:
        """Build the explicit-``kernel='triton'`` rejection error."""
        return RuntimeError(
            f"kernel='triton' was requested but {name} rejected the connection "
            "layout (device, dtype or tensor layout); use kernel='auto' or "
            "kernel='torch'."
        )

    def _product_chunk_triton(self, cats: list[dict[str, Any]], T: torch.Tensor):
        """Accumulate one product source chunk with the Triton entry kernels.

        Targets are remapped to chunk-local indices; ``T`` is the chunk's
        source amplitudes and ``Wb`` is a local target accumulator, so the
        kernel never sees an ``na*nb`` or full-selected-space array. Pair mode
        passes the target (bra) block strings and the source amplitudes, so the
        kernel's ``<bra|H|ket>`` matches the batched ``<target|H|source>``.
        """
        if not cats:
            return
        tgt_all = torch.cat([cat["tgt"] for cat in cats])
        if tgt_all.numel() == 0:
            return
        uniq, inv = torch.unique(tgt_all, return_inverse=True)
        _note_elems(uniq.numel())
        n_tgt = uniq.numel()
        n_src = int(T.numel())
        n_pad = max(n_tgt, n_src)

        alpha_t = torch.zeros(n_tgt, dtype=torch.int64, device=self.device)
        beta_t = torch.zeros(n_tgt, dtype=torch.int64, device=self.device)
        off = 0
        for cat in cats:
            n_entries = int(cat["tgt"].numel())
            local = inv[off : off + n_entries]
            alpha_t[local] = cat["tgt_a"]
            beta_t[local] = cat["tgt_b"]
            off += n_entries
        alpha_pad = torch.zeros(n_pad, dtype=torch.int64, device=self.device)
        beta_pad = torch.zeros(n_pad, dtype=torch.int64, device=self.device)
        alpha_pad[:n_tgt] = alpha_t
        beta_pad[:n_tgt] = beta_t
        T_pad = torch.zeros(n_pad, dtype=self.dtype, device=self.device)
        T_pad[:n_src] = T
        _note_elems(n_pad)
        Wb = torch.zeros(n_tgt, dtype=self.dtype, device=self.device)

        off = 0
        for cat in cats:
            n_entries = int(cat["tgt"].numel())
            k_bra = inv[off : off + n_entries]
            k_ket = cat["src"]
            if cat["kind"] == "single":
                ok = apply_single_entries(
                    Wb,
                    T_pad,
                    self.integrals,
                    k_bra=k_bra,
                    k_ket=k_ket,
                    cr=cat["cr0"],
                    an=cat["an0"],
                    mode="pair",
                    alpha_of_pair=alpha_pad,
                    beta_of_pair=beta_pad,
                )
            else:
                ok = apply_double_entries(
                    Wb,
                    T_pad,
                    self.integrals,
                    k_bra=k_bra,
                    k_ket=k_ket,
                    cr0=cat["cr0"],
                    cr1=cat["cr1"],
                    an0=cat["an0"],
                    an1=cat["an1"],
                    mode="pair",
                    alpha_of_pair=alpha_pad,
                    beta_of_pair=beta_pad,
                )
            if ok:
                self.triton_used = True
            elif self.kernel == "triton":
                raise self._triton_unsupported(
                    "apply_single_entries" if cat["kind"] == "single" else "apply_double_entries"
                )
            else:
                elem = self._eval_torch_category(cat)
                Wb.index_add_(0, k_bra, elem * T[k_ket])
            off += n_entries
        _note_elems(Wb.numel())
        yield uniq, Wb

    def _connections_product(self, idx: torch.Tensor, val: torch.Tensor):
        """Yield ``(tgt_flat, contributions)`` chunks over a product/GDB vector."""
        n = idx.numel()
        start = 0
        while start < n:
            end = min(n, start + self.chunk_n)
            if self.gdb:
                bit_a0 = self.strs_a[idx[start:end]]
                bit_b0 = self.strs_b[idx[start:end]]
            else:
                ia = torch.div(idx[start:end], self.nb, rounding_mode="floor")
                ib = torch.remainder(idx[start:end], self.nb)
                bit_a0 = self.strs_a[ia]
                bit_b0 = self.strs_b[ib]
            cats = [
                cat for cat in self._product_tables(bit_a0, bit_b0) if int(cat["tgt"].numel()) > 0
            ]
            chunk_val = val[start:end]
            if self.kernel == "triton":
                yield from self._product_chunk_triton(cats, chunk_val)
            else:
                for cat in cats:
                    elem = self._eval_torch_category(cat)
                    contrib = elem * chunk_val[cat["src"]]
                    _note_elems(contrib.numel())
                    yield cat["tgt"], contrib
            start = end

    def _spinless_chunk_triton(self, order: int, T: torch.Tensor, src_dets, chunk):
        """Accumulate one flat spinless stream chunk with the Triton entry kernel.

        The kernel evaluates the ket (source) determinant, so ``dets`` is the
        support determinant list and the stream's ``an``/``cr`` are swapped to
        express ``<target|H|source>`` (the stream labels its source side
        ``k_bra``; here it is the kernel's ``k_ket``).
        """
        k_ket = chunk["k_bra"]
        uniq, inv = torch.unique(chunk["k_ket"], return_inverse=True)
        if uniq.numel() == 0:
            return
        _note_elems(uniq.numel())
        Wb = torch.zeros(uniq.numel(), dtype=self.dtype, device=self.device)
        if order == 1:
            ok = apply_single_entries(
                Wb,
                T,
                self.integrals,
                k_bra=inv,
                k_ket=k_ket,
                cr=chunk["an0"],
                an=chunk["cr0"],
                mode="spinless",
                dets=src_dets,
            )
        else:
            ok = apply_double_entries(
                Wb,
                T,
                self.integrals,
                k_bra=inv,
                k_ket=k_ket,
                cr0=chunk["an0"],
                cr1=chunk["an1"],
                an0=chunk["cr0"],
                an1=chunk["cr1"],
                mode="spinless",
                dets=src_dets,
            )
        if ok:
            self.triton_used = True
        elif self.kernel == "triton":
            raise self._triton_unsupported(
                "apply_single_entries" if order == 1 else "apply_double_entries"
            )
        else:
            det = src_dets[k_ket]
            if order == 1:
                elem = self._eval_single(det, chunk["an0"], chunk["cr0"])
            else:
                elem = self._eval_double(
                    det, chunk["an0"], chunk["an1"], chunk["cr0"], chunk["cr1"]
                )
            Wb.index_add_(0, inv, elem * T[k_ket])
        _note_elems(Wb.numel())
        yield uniq, Wb

    def _connections_spinless(self, idx: torch.Tensor, val: torch.Tensor):
        """Yield ``(tgt_flat, contributions)`` chunks via torch-sci's flat stream.

        ``_stream_spinless`` enumerates from the current sparse support
        (``src_dets``) and matches targets against the full selected basis
        (``target_dets``); ``k_bra`` indexes the support array and ``k_ket`` the
        full basis. The batched path evaluates on the source determinant
        (``an`` = source-only, ``cr`` = target-only), i.e. ``<target|H|source>``.
        """
        src_dets = self.basis.dets[idx]
        for order in (1, 2):
            for chunk in _stream_spinless(
                dets=self.basis.dets,
                n_spinorb=self.n_spinorb,
                n_particles=self.nelec_a,
                order=order,
                device=self.device,
                budget_bytes=self.stream_budget,
                src_dets=src_dets,
                target_dets=self.basis.dets,
            ):
                k_bra = chunk["k_bra"]
                _note_elems(k_bra.numel())
                if self.kernel == "triton":
                    yield from self._spinless_chunk_triton(order, val, src_dets, chunk)
                else:
                    det = src_dets[k_bra]
                    if order == 1:
                        elem = self._eval_single(det, chunk["an0"], chunk["cr0"])
                    else:
                        elem = self._eval_double(
                            det, chunk["an0"], chunk["an1"], chunk["cr0"], chunk["cr1"]
                        )
                    contrib = elem * val[k_bra]
                    _note_elems(contrib.numel())
                    yield chunk["k_ket"], contrib

    def connections(self, idx: torch.Tensor, val: torch.Tensor):
        """Yield ``(tgt_flat, contributions)`` chunks over the source vector."""
        if self.spinless:
            yield from self._connections_spinless(idx, val)
        else:
            yield from self._connections_product(idx, val)

    # -- operator application ------------------------------------------------

    def matvec(self, idx: torch.Tensor, val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sparse ``H psi``: diagonal at the sources plus routed off-diagonal terms."""
        acc_idx = idx
        acc_val = self.diag_for_flat(idx) * val
        if self.dist is None:
            for tgt, contrib in self.connections(idx, val):
                acc_idx, acc_val = _merge_add([(acc_idx, acc_val), (tgt, contrib)])
            return acc_idx, acc_val
        off_idx, off_val = self.dist.route(list(self.connections(idx, val)))
        return _merge_add([(acc_idx, acc_val), (off_idx, off_val)])

    def pcr_residual(
        self,
        idx: torch.Tensor,
        val: torch.Tensor,
        energy: torch.Tensor,
        delta: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Truncated, diagonally preconditioned residual ``r = psi + [D-E]^-1 (H-E) psi``.

        Off-diagonal contributions are merged per target first (routed to their
        owners in distributed mode), then divided by the target diagonal shift,
        thresholded on ``|post|`` and merged with the seed ``psi`` (the
        ``[D-E]^-1 [D-E] psi`` part).
        """
        if self.dist is None:
            off_idx, off_val = _empty_vector(self.dtype, self.device)
            for tgt, contrib in self.connections(idx, val):
                off_idx, off_val = _merge_add([(off_idx, off_val), (tgt, contrib)])
        else:
            off_idx, off_val = self.dist.route(list(self.connections(idx, val)))

        if off_idx.numel() > 0:
            denom = self.diag_for_flat(off_idx) - energy
            small = denom.abs() < _PCR_FLOOR
            sign = torch.where(
                torch.real(denom) >= 0,
                torch.ones((), dtype=denom.dtype, device=self.device),
                -torch.ones((), dtype=denom.dtype, device=self.device),
            )
            denom = torch.where(small, sign * _PCR_FLOOR, denom)
            post = off_val / denom
            keep = post.abs() > delta
            post_idx = off_idx[keep]
            post_val = post[keep]
        else:
            post_idx, post_val = off_idx, off_val
        return _merge_add([(idx, val), (post_idx, post_val)])

    # -- seeds ---------------------------------------------------------------

    def hf_vector(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Hartree-Fock reference as a single-entry sparse vector."""
        hf_a = hf_reference_string(self.nelec_a)
        hf_b = hf_reference_string(self.nelec_b)
        if self.gdb:
            addr = self._pair_addr_lookup(
                torch.tensor([hf_a], dtype=torch.int64, device=self.device),
                torch.tensor([hf_b], dtype=torch.int64, device=self.device),
            )
            if int(addr[0]) < 0:
                raise ValueError(
                    "Hartree-Fock (alpha, beta) pair not present in the GDB pair "
                    "list -- selected pair spaces must include the reference "
                    "determinant."
                )
            return self._single_vector(int(addr[0]))
        ia = int(np.searchsorted(self.strs_a_host, hf_a))
        ib = int(np.searchsorted(self.strs_b_host, hf_b))
        if ia >= self.na or int(self.strs_a_host[ia]) != hf_a:
            raise ValueError(
                "Hartree-Fock alpha string not present in ci_strs -- "
                "selected-CI spaces must include the reference determinant."
            )
        if ib >= self.nb or int(self.strs_b_host[ib]) != hf_b:
            raise ValueError(
                "Hartree-Fock beta string not present in ci_strs -- "
                "selected-CI spaces must include the reference determinant."
            )
        return self._single_vector(ia * self.nb + ib)

    def _single_vector(self, flat: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Unit sparse vector at flat index ``flat`` (owner-local when distributed)."""
        if self.dist is not None:
            return self.dist.local_seed(flat)
        return (
            torch.tensor([flat], dtype=torch.int64, device=self.device),
            torch.ones(1, dtype=self.dtype, device=self.device),
        )

    def lowest_diagonal_seeds(self, k: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """``k`` unit vectors at the lowest-diagonal determinants.

        With the dense diagonal cache this scans the full ``na*nb`` diagonal;
        otherwise it mirrors the CPU on-the-fly seeding and scans only the
        single/double neighborhood of the Hartree-Fock reference.
        """
        if self.dense_diag is not None:
            k = min(k, self.dim)
            sel = torch.topk(self.dense_diag, k, largest=False).indices
            sel = sel[torch.argsort(self.dense_diag[sel])]
            flats = sel.detach().cpu().tolist()
            return [self._single_vector(int(i)) for i in flats]

        pairs = self._sd_candidates_host()
        if not pairs:
            return []
        if self.gdb:
            sa = torch.as_tensor([p[0] for p in pairs], dtype=torch.int64, device=self.device)
            sb = torch.as_tensor([p[1] for p in pairs], dtype=torch.int64, device=self.device)
            addr = self._pair_addr_lookup(sa, sb)
            keep = addr >= 0
            sa = sa[keep]
            sb = sb[keep]
            addr = addr[keep]
            if addr.numel() == 0:
                return []
            k = min(k, int(addr.numel()))
            vals = self._diag_from_bits(sa, sb)
            sel = torch.topk(vals, k, largest=False).indices
            sel = sel[torch.argsort(vals[sel])]
            return [self._single_vector(int(addr[i])) for i in sel.detach().cpu().tolist()]
        k = min(k, len(pairs))
        if self.spinless:
            flats = [int(np.searchsorted(self.strs_a_host, sa)) for sa, _sb in pairs]
            flat = torch.as_tensor(flats, dtype=torch.int64, device=self.device)
            vals = self.diag_for_flat(flat)
        else:
            sa = torch.as_tensor([p[0] for p in pairs], dtype=torch.int64, device=self.device)
            sb = torch.as_tensor([p[1] for p in pairs], dtype=torch.int64, device=self.device)
            vals = self._diag_from_bits(sa, sb)
        sel = torch.topk(vals, k, largest=False).indices
        sel = sel[torch.argsort(vals[sel])]
        seeds = []
        for ii in sel.detach().cpu().tolist():
            sa_i, sb_i = pairs[int(ii)]
            addr_a = int(np.searchsorted(self.strs_a_host, sa_i))
            addr_b = int(np.searchsorted(self.strs_b_host, sb_i))
            seeds.append(self._single_vector(addr_a * self.nb + addr_b))
        return seeds

    def _sd_candidates_host(self) -> list[tuple[int, int]]:
        """Single/double neighborhood of the HF reference (host-side, small)."""
        from sci_solvers.energy_solvers.truncated_davidson_solver.truncated_davidson import (
            _sd_excited_pairs,
        )

        hf_a = hf_reference_string(self.nelec_a)
        hf_b = hf_reference_string(self.nelec_b)
        pairs = _sd_excited_pairs(hf_a, hf_b, self.norb)
        if self.selected:
            valid_a = set(self.strs_a_host.tolist())
            valid_b = set(self.strs_b_host.tolist())
            pairs = {(sa, sb) for sa, sb in pairs if sa in valid_a and sb in valid_b}
        return list(pairs)

    # -- convention ----------------------------------------------------------

    def _block_signs(self, flat: torch.Tensor) -> torch.Tensor:
        """``sigma`` such that ``C_block = sigma * C_interleaved`` for flat indices."""
        ia = torch.div(flat, self.nb, rounding_mode="floor")
        ib = torch.remainder(flat, self.nb)
        _note_elems(flat.numel())
        return _inter_to_block_signs_pair(self.strs_a[ia], self.strs_b[ib], self.norb)


# ---------------------------------------------------------------------------
# Incremental subspace H/S
# ---------------------------------------------------------------------------


class _TorchSubspaceHamiltonian:
    """Incremental device-resident ``H``/``S`` builder.

    Appending ``b_new`` only requires ``SIGMA = H b_new`` (one sparse matvec)
    and a sparse dot of ``SIGMA`` with each existing basis vector. Hermiticity
    is enforced by conjugation.
    """

    def __init__(self, problem: _TorchProblem):
        self.problem = problem
        self.basis: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.Hmat = torch.zeros((0, 0), dtype=problem.dtype, device=problem.device)
        self.Smat = torch.zeros((0, 0), dtype=problem.dtype, device=problem.device)

    def add_basis_vector(self, new_vector: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Append ``new_vector`` and grow ``Hmat``/``Smat`` by one row/column."""
        idx, val = new_vector
        n_new = len(self.basis)
        self.basis.append(new_vector)

        sig_idx, sig_val = self.problem.matvec(idx, val)
        ncol = n_new + 1
        col = torch.empty(ncol, dtype=self.problem.dtype, device=self.problem.device)
        s_col = torch.empty(ncol, dtype=self.problem.dtype, device=self.problem.device)
        if self.problem.dist is None:
            for i, (basis_idx, basis_val) in enumerate(self.basis):
                col[i] = _sparse_dot(basis_idx, basis_val, sig_idx, sig_val)
                s_col[i] = _sparse_dot(basis_idx, basis_val, idx, val)
        else:
            # One all-reduce for the whole H/S column pair.
            local = [
                _sparse_dot(basis_idx, basis_val, sig_idx, sig_val)
                for basis_idx, basis_val in self.basis
            ]
            local += [
                _sparse_dot(basis_idx, basis_val, idx, val) for basis_idx, basis_val in self.basis
            ]
            reduced = self.problem.dist.column_dots(local, self.problem.dtype)
            col = reduced[:ncol]
            s_col = reduced[ncol:]

        Hnew = torch.zeros((ncol, ncol), dtype=self.problem.dtype, device=self.problem.device)
        Snew = torch.zeros((ncol, ncol), dtype=self.problem.dtype, device=self.problem.device)
        if n_new:
            Hnew[:n_new, :n_new] = self.Hmat
            Snew[:n_new, :n_new] = self.Smat
        Hnew[:, n_new] = col
        Hnew[n_new, :] = torch.conj(col)
        Snew[:, n_new] = s_col
        Snew[n_new, :] = torch.conj(s_col)
        _note_elems(ncol * ncol)
        self.Hmat = Hnew
        self.Smat = Snew


# ---------------------------------------------------------------------------
# Driver helpers (mirroring truncated_davidson.py)
# ---------------------------------------------------------------------------


def _solve_generalized_eigenproblem(
    Hmat: torch.Tensor, Smat: torch.Tensor, nroots: int, cutoff: float
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Lowest ``nroots`` solutions of ``H c = E S c`` via Loewdin orthogonalization.

    ``S`` is diagonalized on the device; modes with ``w <= cutoff * w_max`` are
    dropped, matching the CPU rank rule. Energies are real (``torch.linalg.eigh``
    returns real eigenvalues for Hermitian input); subspace coefficients follow
    the matrix dtype.
    """
    n = Smat.shape[0]
    if n == 1:
        energy = torch.real(Hmat[0, 0] / Smat[0, 0]).reshape(1)
        coeff = torch.ones((1, 1), dtype=Hmat.dtype, device=Hmat.device) / torch.sqrt(
            torch.real(Smat[0, 0])
        ).to(Hmat.dtype)
        return energy, coeff, 1

    w, U = torch.linalg.eigh(Smat)
    keep = w > cutoff * w[-1]
    Uk = U[:, keep]
    wk = w[keep]
    X = Uk / torch.sqrt(wk).to(U.dtype)
    Hred = X.conj().transpose(0, 1) @ Hmat @ X
    evals, evecs = torch.linalg.eigh(Hred)
    k = min(nroots, evals.numel())
    return evals[:k], X @ evecs[:, :k], int(keep.sum())


def _build_ritz_vectors(
    coeff: torch.Tensor, basis: list[tuple[torch.Tensor, torch.Tensor]]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Ritz vectors ``sum_i C[i, r] b_i`` as compact sparse vectors."""
    psi = []
    for r in range(coeff.shape[1]):
        parts = [
            (basis_idx, basis_val * coeff[i, r]) for i, (basis_idx, basis_val) in enumerate(basis)
        ]
        psi.append(_merge_add(parts))
    return psi


def _sort_roots_by_similarity(
    energies: np.ndarray,
    psi_new: list[tuple[torch.Tensor, torch.Tensor]],
    psi_prev: list[tuple[torch.Tensor, torch.Tensor]] | None,
    problem: "_TorchProblem",
):
    """Hungarian matching of new roots onto previous-iteration root slots."""
    if psi_prev is None or len(psi_new) == 1:
        return energies, psi_new
    n_new = len(psi_new)
    n_prev = len(psi_prev)
    if n_new != n_prev:
        return energies, psi_new

    cost = torch.empty((n_new, n_prev), dtype=psi_new[0][1].real.dtype, device=psi_new[0][0].device)
    for a in range(n_new):
        for b in range(n_prev):
            overlap = _dot_op(problem, *psi_new[a], *psi_prev[b])
            cost[a, b] = -(overlap.abs() ** 2)
    row_idx, col_idx = linear_sum_assignment(cost.detach().cpu().numpy())
    order = np.argsort(col_idx)
    perm = row_idx[order]
    return energies[perm], [psi_new[i] for i in perm]


def _select_bottom_k(energies: np.ndarray, psi_all, k: int):
    """Return the ``k`` lowest-energy ``(E, psi)`` pairs by energy."""
    order = np.argsort(energies)
    k = min(k, order.size)
    idx = order[:k]
    return energies[idx], [psi_all[i] for i in idx]


def _restart_subspace(
    problem: _TorchProblem,
    psi_all: list[tuple[torch.Tensor, torch.Tensor]],
    k_full: int,
    accepted: list[tuple[int, tuple[torch.Tensor, torch.Tensor]]],
) -> _TorchSubspaceHamiltonian:
    """Collapse the subspace onto the current Ritz vectors + accepted corrections."""
    new_builder = _TorchSubspaceHamiltonian(problem)
    for r in range(k_full):
        vec_idx, vec_val = psi_all[r]
        _normalize_op(problem, vec_val)
        new_builder.add_basis_vector((vec_idx, vec_val))
    for _slot_idx, vec in accepted:
        new_builder.add_basis_vector(vec)
    return new_builder


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def truncated_davidson_torch(
    ci_strings: tuple[np.ndarray, np.ndarray] | None,
    one_body_tensor: np.ndarray,
    two_body_tensor: np.ndarray,
    norb: int,
    nelec: tuple[int, int],
    *,
    device: str | torch.device = "auto",
    kernel: str = "auto",
    nroots: int = 1,
    n_extra_roots: int = 1,
    eps: float = 1e-4,
    tol_residual: float | None = None,
    max_iter: int = 50,
    delta_max: float = 1e-3,
    delta_min: float = 1e-7,
    growth_factor: float = 2.0,
    precomputed_diag: bool | None = None,
    lindep_cutoff: float = 1e-7,
    plateau_window: int = 3,
    plateau_rel_tol: float = 0.3,
    require_buffer_convergence: bool = True,
    max_space_size: int | None = None,
    ignore_res: bool | None = None,
    verbose: bool = False,
    print_every: int = 5,
    e_nuc: float = 0.0,
    add_reference_determinant: bool = True,
    seed_indices: np.ndarray | None = None,
    distributed: bool | dict | None = None,
    mode: str = "tpb",
    dtype: torch.dtype | None = None,
    chunk_size: int = 2_000_000,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]], int, list]:
    """Multi-root truncated Davidson on a torch device, fully sparse.

    This is the device counterpart of :func:`truncated_davidson` with the same
    multi-root/buffer-root driver. Determinants are compact ``(idx, val)``
    tensors; connections are generated in chunks bounded by ``chunk_size`` and
    accumulated by merge/scatter-add. No dense ``na*nb`` CI vector or dense
    Hamiltonian is ever allocated. The break-even sizes are ``O(n_basis**2)``
    for the subspace and ``O(chunk_nnz * moves_per_det)`` for connection
    scratch; the optional ``precomputed_diag=True`` cache is the only
    ``O(na*nb)`` object and is off by default here (the on-the-fly diagonal is
    used for ``False``/``None``, unlike the CPU driver's ``norb <= 18``
    default, so the sparse guarantee holds by default).

    Parameters
    ----------
    ci_strings : (strs_a, strs_b) or None
        Selected-CI bitstring arrays, or ``None`` for the full canonical space.
        The HF reference is inserted when ``add_reference_determinant`` is True.
    one_body_tensor : (norb, norb) array
        One-electron integrals (real or complex Hermitian).
    two_body_tensor : array
        Two-electron integrals in chemists' notation. Real packed tensors are
        expanded by ``HamiltonianData``; complex integrals must be full 4-index.
    norb, nelec : int, (int, int)
        Orbital count (``<= 62``) and alpha/beta electron counts.
        ``nelec=(N, 0)`` with a single beta string is the flat spinless
        embedding (always solved in complex128).
    device : str or torch.device
        Torch device. ``"auto"`` (default) resolves to ``"cuda"`` when a CUDA
        device is available, otherwise ``"cpu"``; an explicit ``"cpu"`` or
        ``"cuda"`` is honored. ``"mps"`` is rejected: the algorithm needs
        float64/complex128 arithmetic, which torch's MPS backend does not
        support.
    kernel : str
        Connection kernel: ``"auto"`` (default) selects the Triton entry
        kernels on CUDA when Triton is importable, else the batched torch
        evaluators; CPU always uses ``"torch"``. An explicit ``"triton"``
        without CUDA/Triton raises, while ``"auto"`` falls back to torch.
    chunk_size : int
        Maximum number of generated connection candidates per chunk. An
        internal scratch cap may reduce the source chunk further.
    seed_indices : ndarray of int, optional
        Flat determinant indices (row-major ``ia * nb + ib``) used as the
        ``nroots == 1`` seed instead of the Hartree-Fock reference. Each index
        becomes a unit sparse vector in the integral dtype; must lie in
        ``[0, na*nb)`` and is rejected when ``nroots != 1``.
    distributed : bool or dict or None
        Distributed sparse state vector. ``True`` auto-selects all visible CUDA
        devices when at least two are present, else the launcher's
        ``WORLD_SIZE``; a dict accepts ``world_size``, ``backend``
        (``"gloo"``/``"nccl"``), ``device_ids``, ``master_addr``,
        ``master_port``, ``init_method`` and ``timeout``. Each rank owns a
        contiguous slice of the flat index; results are replicated to every
        rank at the end. Other torch-sci distributed options (tile, checkpoint,
        hand_back, matvec) are rejected rather than ignored.

    Other parameters and the return contract ``(E, [(keys, vals), ...], dim,
    history)`` match :func:`truncated_davidson`. Energies are real; sparse
    vectors are returned as CPU numpy arrays in the spin-block amplitude
    convention.

    Notes
    -----
    The residual is the merged form of the Cotton Fig. 4 update

    .. math:: r = \\psi + [\\mathrm{diag}(H) - E]^{-1} (H - E)\\psi,

    with off-diagonal contributions summed per target before the diagonal
    division and the ``delta`` threshold. Every inner product is
    conjugate-linear in its first argument and every magnitude weight uses
    ``|x|^2`` so complex amplitudes follow the same code path as real ones.

    Diagnostics are published in the module-level :data:`last_stats` mapping
    (``max_tensor_elems``, ``peak_nnz``, ``device``, ``device_requested``,
    ``kernel``, ``triton_entries``, and the opt-in ``dense_diag_elems``).
    """
    if tol_residual is None:
        tol_residual = math.sqrt(eps)
    if mode not in ("tpb", "gdb"):
        raise ValueError(f"mode must be 'tpb' or 'gdb', got {mode!r}.")
    if ignore_res is None:
        ignore_res = nroots == 1
    if precomputed_diag is None:
        precomputed_diag = False
    if dtype is None:
        dtype = (
            torch.complex128
            if (np.iscomplexobj(one_body_tensor) or np.iscomplexobj(two_body_tensor))
            else torch.float64
        )
    if not isinstance(dtype, torch.dtype) or dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"dtype must be one of {[str(d) for d in _SUPPORTED_DTYPES]}, got {dtype!r}."
        )
    if (np.iscomplexobj(one_body_tensor) or np.iscomplexobj(two_body_tensor)) and (
        not dtype.is_complex
    ):
        raise ValueError(
            "complex integrals require a complex dtype (torch.complex128 or torch.complex64)."
        )
    if np.isscalar(nelec):
        nelec = (int(nelec), 0)
    nelec = (int(nelec[0]), int(nelec[1]))

    if seed_indices is not None and nroots != 1:
        raise ValueError(
            f"seed_indices is only used for the single-root seed; got nroots={nroots}. "
            "Pass nroots=1 or omit seed_indices."
        )

    resolved_device = _resolve_device(device)
    cfg = _dsp.resolve_distributed_config(
        distributed,
        device=resolved_device,
        cuda_device_count=torch.cuda.device_count(),
    )

    if cfg is not None:
        rank_kwargs = {
            "one_body_tensor": one_body_tensor,
            "two_body_tensor": two_body_tensor,
            "norb": norb,
            "nelec": nelec,
            "ci_strings": ci_strings,
            "dtype": dtype,
            "kernel": kernel,
            "mode": mode,
            "device_requested": device,
            "precomputed_diag": bool(precomputed_diag),
            "add_reference_determinant": add_reference_determinant,
            "chunk_size": chunk_size,
            "verbose": verbose,
            "nroots": nroots,
            "n_extra_roots": n_extra_roots,
            "eps": eps,
            "tol_residual": tol_residual,
            "max_iter": max_iter,
            "delta_max": delta_max,
            "delta_min": delta_min,
            "growth_factor": growth_factor,
            "lindep_cutoff": lindep_cutoff,
            "plateau_window": plateau_window,
            "plateau_rel_tol": plateau_rel_tol,
            "require_buffer_convergence": require_buffer_convergence,
            "max_space_size": max_space_size,
            "ignore_res": ignore_res,
            "print_every": print_every,
            "e_nuc": e_nuc,
            "seed_indices": seed_indices,
        }
        return _dsp.run_distributed(cfg, rank_kwargs, _run_rank_solve)

    resolved_kernel = _resolve_kernel(kernel, resolved_device)
    _reset_stats(device, resolved_device, resolved_kernel)

    problem = _TorchProblem(
        one_body_tensor,
        two_body_tensor,
        norb,
        nelec,
        ci_strings,
        device=resolved_device,
        dtype=dtype,
        kernel=resolved_kernel,
        mode=mode,
        precomputed_diag=bool(precomputed_diag),
        add_reference_determinant=add_reference_determinant,
        chunk_size=chunk_size,
        verbose=verbose,
    )

    return _run_davidson_body(
        problem,
        nroots=nroots,
        n_extra_roots=n_extra_roots,
        eps=eps,
        tol_residual=tol_residual,
        max_iter=max_iter,
        delta_max=delta_max,
        delta_min=delta_min,
        growth_factor=growth_factor,
        lindep_cutoff=lindep_cutoff,
        plateau_window=plateau_window,
        plateau_rel_tol=plateau_rel_tol,
        require_buffer_convergence=require_buffer_convergence,
        max_space_size=max_space_size,
        ignore_res=ignore_res,
        verbose=verbose,
        print_every=print_every,
        e_nuc=e_nuc,
        seed_indices=seed_indices,
    )


def _run_davidson_body(
    problem: _TorchProblem,
    *,
    nroots: int,
    n_extra_roots: int,
    eps: float,
    tol_residual: float,
    max_iter: int,
    delta_max: float,
    delta_min: float,
    growth_factor: float,
    lindep_cutoff: float,
    plateau_window: int,
    plateau_rel_tol: float,
    require_buffer_convergence: bool,
    max_space_size: int | None,
    ignore_res: bool,
    verbose: bool,
    print_every: int,
    e_nuc: float,
    seed_indices: np.ndarray | None,
):
    """Run the multi-root driver on one (local or distributed) problem."""
    if nroots == 1:
        n_extra_roots = 0
    nroots_total = nroots + n_extra_roots

    space_cap = math.inf if max_space_size is None else max_space_size
    if space_cap < nroots_total:
        raise ValueError(
            f"max_space_size ({space_cap}) must be >= nroots_total "
            f"({nroots_total}) or restart can never retain all tracked/buffer roots."
        )

    builder = _TorchSubspaceHamiltonian(problem)
    t0 = time.perf_counter()
    if nroots == 1:
        if seed_indices is None:
            init_vectors = [problem.hf_vector()]
            if verbose:
                print(
                    f"  seeding initial basis with HF determinant (nroots=1, "
                    f"n_extra_roots={n_extra_roots})"
                )
        else:
            seeds = np.asarray(seed_indices, dtype=np.int64).reshape(-1)
            if seeds.size == 0:
                raise ValueError("seed_indices must contain at least one determinant index.")
            if np.any(seeds < 0) or np.any(seeds >= problem.dim):
                raise ValueError(
                    f"seed_indices must lie in [0, {problem.dim}); got {seeds.tolist()}."
                )
            init_vectors = [problem._single_vector(int(i)) for i in seeds]
            if verbose:
                print(
                    f"  seeding initial basis with {len(init_vectors)} supplied "
                    f"determinant(s) (nroots=1, n_extra_roots={n_extra_roots})"
                )
    else:
        init_vectors = problem.lowest_diagonal_seeds(nroots_total)
        if verbose:
            print(
                f"  seeding initial basis with {len(init_vectors)} "
                f"lowest-diagonal determinant(s) (nroots={nroots}, "
                f"n_extra_roots={n_extra_roots})"
            )
    for v in init_vectors:
        builder.add_basis_vector(v)
    if verbose:
        print(f"  init subspace: {(time.perf_counter() - t0) * 1e3:.1f}ms")

    E_save = np.full(nroots_total, np.nan)
    converged = np.zeros(nroots_total, dtype=bool)
    last_contrib_size = [1] * nroots_total
    residual_history: dict[int, list[float]] = {r: [] for r in range(nroots_total)}

    psi_ritz_prev = None
    history = []
    n = 1
    t_iter_start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        E_all_t, coeff, effective_rank = _solve_generalized_eigenproblem(
            builder.Hmat, builder.Smat, nroots_total, lindep_cutoff
        )
        t_eig = time.perf_counter() - t0
        E_all = E_all_t.detach().cpu().numpy()

        k_avail = E_all.size
        k_tracked = min(nroots, k_avail)
        k_full = min(nroots_total, k_avail)
        if k_avail < nroots and verbose:
            print(
                f"  WARNING: subspace rank only supports {k_avail}/{nroots} "
                f"requested roots this iteration (effective_rank={effective_rank})"
            )

        psi_all = _build_ritz_vectors(coeff, builder.basis)
        E_all, psi_all = _sort_roots_by_similarity(E_all, psi_all, psi_ritz_prev, problem)
        E_all_t = torch.as_tensor(E_all, dtype=problem.real_dtype, device=problem.device)
        E_tracked = E_all[:k_tracked]

        history.append({
            "iteration": n,
            "n_basis": len(builder.basis),
            "basis_sizes": [len(b[0]) for b in builder.basis],
            "E_ritz": E_tracked.copy(),
            "effective_rank": effective_rank,
            "restarted": False,
        })
        if verbose:
            print(
                f"iter {n:3d}   n_basis={len(builder.basis):3d}   "
                f"|b_n|={len(builder.basis[-1][0]):7d}   "
                f"rank={effective_rank:3d}   "
                f"E_ritz={np.array2string(E_tracked, precision=10)}"
            )
            if n % print_every == 0:
                e_elec = float(E_tracked[0])
                sep = "─" * 48
                print(
                    f"  {sep}\n"
                    f"  iter {n}\n"
                    f"  solve time:        {time.perf_counter() - t_iter_start:.1f} s\n"
                    f"  electronic energy: {e_elec:.10f} Ha\n"
                    f"  total energy:      {e_elec + e_nuc:.10f} Ha\n"
                    f"  {sep}"
                )

        if n > 1:
            de = np.full(k_full, np.inf)
            valid = ~np.isnan(E_save[:k_full])
            de[valid] = np.abs(E_save[:k_full][valid] - E_all[:k_full][valid])
            energy_ok = de < eps
        else:
            energy_ok = np.zeros(k_full, dtype=bool)

        E_save = np.full(nroots_total, np.nan)
        E_save[:k_full] = E_all[:k_full]

        candidates = []
        residual_norms = {}

        for r in range(k_avail):
            if converged[r]:
                continue

            pk, pv = psi_all[r]
            _normalize_op(problem, pv)

            T = math.ceil(growth_factor * last_contrib_size[r])
            delta = min(delta_max, max(delta_min, 0.1 / T))

            t0 = time.perf_counter()
            res_keys, res_vals = problem.pcr_residual(pk, pv, E_all_t[r], delta)
            t_pcr = time.perf_counter() - t0
            if not ignore_res:
                residual_norms[r] = float(_norm_op(problem, res_vals).detach().cpu())

            t0 = time.perf_counter()
            res_keys, res_vals = _truncate_op(problem, res_keys, res_vals, T)
            t_trunc = time.perf_counter() - t0
            _normalize_op(problem, res_vals)
            candidates.append((r, (res_keys, res_vals)))

            if verbose:
                tag = "buffer" if r >= nroots else "root"
                norm_str = f"|r|_pretrunc={residual_norms[r]:.3e}  " if not ignore_res else ""
                print(
                    f"         {tag} {r}: delta={delta:.2e}  T={T}  "
                    f"{norm_str}"
                    f"t_pcr={t_pcr * 1e3:.1f}ms  t_trunc={t_trunc * 1e3:.1f}ms"
                )

        for r in range(k_full):
            if converged[r]:
                continue
            if ignore_res:
                if energy_ok[r]:
                    converged[r] = True
                continue

            res_norm = residual_norms.get(r)
            if res_norm is None:
                continue

            hist = residual_history[r]
            hist.append(res_norm)
            if len(hist) > plateau_window:
                hist.pop(0)
            plateaued = len(hist) == plateau_window and (
                max(hist) - min(hist) < plateau_rel_tol * max(hist[-1], 1e-300)
            )

            if energy_ok[r] and (res_norm < tol_residual or plateaued):
                converged[r] = True
                if verbose and plateaued and res_norm >= tol_residual:
                    print(
                        f"         slot {r} converged via residual-plateau "
                        f"detection (residual stuck at {res_norm:.3e}, "
                        f"above tol_residual={tol_residual:.3e} but not "
                        f"decreasing -- likely a truncation-induced floor)"
                    )

        if require_buffer_convergence:
            all_done = (
                k_avail >= nroots_total and np.all(converged[:k_full]) and k_full == nroots_total
            )
        else:
            all_done = k_avail >= nroots and np.all(converged[:nroots])

        if all_done or n >= max_iter or not candidates:
            E_out, psi_out = _select_bottom_k(E_all, psi_all, nroots)
            return _pack_result(E_out, psi_out, problem.dim, history, problem)

        accepted = list(candidates)
        n_basis_after_growth = len(builder.basis) + len(accepted)
        do_restart = n_basis_after_growth > space_cap

        t0 = time.perf_counter()
        if do_restart:
            n_basis_before = len(builder.basis)
            builder = _restart_subspace(problem, psi_all, k_full, accepted)
            for slot_idx, vec in accepted:
                last_contrib_size[slot_idx] = _support_size_op(problem, vec[0])
            history[-1]["restarted"] = True
            if verbose:
                print(
                    f"         ** restart **  n_basis {n_basis_before} -> "
                    f"{len(builder.basis)}  (cap={space_cap})"
                )
        else:
            for slot_idx, vec in accepted:
                builder.add_basis_vector(vec)
                last_contrib_size[slot_idx] = _support_size_op(problem, vec[0])
        t_add_basis = time.perf_counter() - t0

        if verbose:
            print(f"         t_add_basis={t_add_basis * 1e3:.1f}ms  t_eig={t_eig * 1e3:.1f}ms")

        if nroots_total > 1:
            psi_ritz_prev = psi_all
        n += 1


def _run_rank_solve(
    rank: int,
    world_size: int,
    device: torch.device,
    cfg: dict,
    rank_kwargs: dict,
):
    """Build this rank's problem and run the Davidson driver.

    Module-level and free of closures so ``torch.multiprocessing`` spawn can
    pickle it; every rank calls it with the same ``rank_kwargs``.
    """
    resolved_kernel = _resolve_kernel(rank_kwargs["kernel"], device)
    _reset_stats(
        rank_kwargs["device_requested"],
        device,
        resolved_kernel,
        distributed=True,
        rank=rank,
        world_size=world_size,
        backend=cfg["backend"],
    )
    problem = _TorchProblem(
        rank_kwargs["one_body_tensor"],
        rank_kwargs["two_body_tensor"],
        rank_kwargs["norb"],
        rank_kwargs["nelec"],
        rank_kwargs["ci_strings"],
        device=device,
        dtype=rank_kwargs["dtype"],
        kernel=resolved_kernel,
        mode=rank_kwargs["mode"],
        precomputed_diag=rank_kwargs["precomputed_diag"],
        add_reference_determinant=rank_kwargs["add_reference_determinant"],
        chunk_size=rank_kwargs["chunk_size"],
        verbose=rank_kwargs["verbose"],
    )
    problem.dist = _dsp.DistributedSparse(
        problem.dim,
        rank=rank,
        world_size=world_size,
        backend=cfg["backend"],
        device=device,
        dtype=problem.dtype,
    )
    return _run_davidson_body(
        problem,
        nroots=rank_kwargs["nroots"],
        n_extra_roots=rank_kwargs["n_extra_roots"],
        eps=rank_kwargs["eps"],
        tol_residual=rank_kwargs["tol_residual"],
        max_iter=rank_kwargs["max_iter"],
        delta_max=rank_kwargs["delta_max"],
        delta_min=rank_kwargs["delta_min"],
        growth_factor=rank_kwargs["growth_factor"],
        lindep_cutoff=rank_kwargs["lindep_cutoff"],
        plateau_window=rank_kwargs["plateau_window"],
        plateau_rel_tol=rank_kwargs["plateau_rel_tol"],
        require_buffer_convergence=rank_kwargs["require_buffer_convergence"],
        max_space_size=rank_kwargs["max_space_size"],
        ignore_res=rank_kwargs["ignore_res"],
        verbose=rank_kwargs["verbose"],
        print_every=rank_kwargs["print_every"],
        e_nuc=rank_kwargs["e_nuc"],
        seed_indices=rank_kwargs["seed_indices"],
    )


def _pack_result(
    energies: np.ndarray,
    psi,
    dim: int,
    history: list,
    problem: _TorchProblem,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]], int, list]:
    """Convert device sparse vectors to CPU numpy ``(keys, vals)`` pairs.

    Product-space solves run in torch-sci's interleaved-Wick amplitude
    convention; multiply by the per-determinant similarity sign so the
    returned amplitudes match the spin-block convention of the rest of the
    package. The flat spinless embedding is already in that convention.
    """
    psi_out = []
    for vec_idx, vec_val in psi:
        if problem.dist is not None:
            # Replicate the final sparse Ritz vector to every rank.
            vec_idx, vec_val = problem.dist.gather_vector(vec_idx, vec_val)
        if not problem.spinless and not problem.gdb:
            # GDB amplitudes stay in torch-sci's interleaved-Wick convention;
            # product-space amplitudes are converted to the spin-block one.
            vec_val = vec_val * problem._block_signs(vec_idx).to(vec_val.dtype)
        psi_out.append((
            vec_idx.detach().cpu().numpy().astype(np.int64, copy=False),
            vec_val.detach().cpu().numpy(),
        ))
    last_stats["triton_entries"] = bool(problem.triton_used)
    return np.asarray(energies), psi_out, int(dim), history
