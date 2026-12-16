"""
hamiltonian.py
==============

High-level Hamiltonian access used by the truncated Davidson driver.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import time
from typing import Tuple

import numpy as np
from numba.core import types as nbtypes
from numba.typed import Dict as NumbaDict
from pyscf.fci import cistring, direct_spin1, selected_ci

import sci_solvers.energy_solvers.truncated_davidson_solver.sparse_vector as spv
from sci_solvers.energy_solvers.truncated_davidson_solver.numba_diag import (
    HDiagCache,
    hii_batch,
    hii_from_bits,
    precompute_diag_ints,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.sparse_vector import from_single
from sci_solvers.hamiltonian import HamiltonianData

# Flat indices per chunk when materialising the dense H_ii diagonal in
# hii_batch calls (bounds the temporary (chunk,) alpha/beta string arrays).
_DIAG_CHUNK = 1 << 20


def _hdiag_from_bits(
    strs_a: np.ndarray,
    strs_b: np.ndarray,
    nelec: Tuple[int, int],
    diag_ints: tuple[np.ndarray, np.ndarray, np.ndarray],
    dtype: np.dtype,
) -> np.ndarray:
    """Materialise the dense ``(na*nb,)`` H_ii diagonal in chunks via `hii_batch`.

    Used instead of PySCF's ``make_hdiag`` for complex integrals and for a
    spinless ``(N, 0)`` embedding, neither of which PySCF's real alpha/beta
    diagonal builder handles.
    """
    na = strs_a.shape[0]
    nb = strs_b.shape[0]
    hdiag1, jdiag, kdiag = diag_ints
    nelec_a, nelec_b = nelec
    out = np.empty(na * nb, dtype=dtype)
    for start in range(0, out.shape[0], _DIAG_CHUNK):
        stop = min(start + _DIAG_CHUNK, out.shape[0])
        flat = np.arange(start, stop, dtype=np.int64)
        ia = flat // nb
        ib = flat - ia * nb
        hii_batch(
            strs_a[ia],
            strs_b[ib],
            hdiag1,
            jdiag,
            kdiag,
            nelec_a,
            nelec_b,
            out[start:stop],
        )
    return out


def hf_reference_string(nelec: int) -> int:
    """Hartree-Fock reference bitstring: the lowest `nelec` orbitals occupied."""
    return int("1" * nelec, 2) if nelec > 0 else 0


class _PairHDiagCache(HDiagCache):
    """On-the-fly H_ii cache over an explicit (alpha, beta) pair list.

    The GDB flat index *is* the pair index, so ``strings_a[idx]`` and
    ``strings_b[idx]`` are the determinant; the product-space ``idx // nb`` /
    ``idx % nb`` decomposition does not apply.
    """

    def __init__(self, h1e, eri_full, norb, nelec, diag_ints=None, strings_a=None, strings_b=None):
        super().__init__(
            h1e,
            eri_full,
            norb,
            nelec,
            diag_ints=diag_ints,
            strings_a=strings_a,
            strings_b=strings_b,
        )
        self.nb = 1

    def __call__(self, idx):
        """Return H_ii for a pair index or array of pair indices."""
        if isinstance(idx, (int, np.integer)):
            i = int(idx)
            if i in self.cache:
                return self.cache[i]
            hdiag1, jdiag, kdiag = self.diag_ints
            val = hii_from_bits(
                self.strings_a[i],
                self.strings_b[i],
                hdiag1,
                jdiag,
                kdiag,
                self.nelec[0],
                self.nelec[1],
            )
            self.cache[i] = val
            return val
        idx = np.asarray(idx, dtype=np.int64)
        out = np.empty(idx.shape[0], dtype=np.asarray(self.diag_ints[0]).dtype)
        missing_mask = np.array([int(i) not in self.cache for i in idx], dtype=bool)
        if missing_mask.any():
            missing = idx[missing_mask]
            vals = np.empty(missing.shape[0], dtype=out.dtype)
            hdiag1, jdiag, kdiag = self.diag_ints
            hii_batch(
                self.strings_a[missing],
                self.strings_b[missing],
                hdiag1,
                jdiag,
                kdiag,
                self.nelec[0],
                self.nelec[1],
                vals,
            )
            for i, v in zip(missing, vals):
                self.cache[int(i)] = v
        for k, i in enumerate(idx):
            out[k] = self.cache[int(i)]
        return out, int(missing_mask.sum())


def insert_reference_string(strs: np.ndarray, nelec: int) -> Tuple[np.ndarray, bool]:
    """Return `(strs_with_hf, inserted)` inserting the HF reference if absent.

    `strs` is assumed sorted ascending (as the selected-CI machinery requires);
    the returned array stays sorted. If the reference is already present, the
    input array is returned unchanged with ``inserted=False``.
    """
    strs = np.asarray(strs, dtype=np.int64)
    hf = hf_reference_string(nelec)
    pos = int(np.searchsorted(strs, hf))
    if pos < strs.shape[0] and strs[pos] == hf:
        return strs, False
    return np.insert(strs, pos, hf), True


def insert_reference_strings(
    strs_a: np.ndarray,
    strs_b: np.ndarray,
    nelec: Tuple[int, int],
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ensure both alpha/beta string arrays contain the HF reference determinant.

    Convenience wrapper around `insert_reference_string` for the (alpha, beta)
    pair, keeping both arrays sorted. Emits a note per spin channel when it had
    to inject and `verbose` is True.
    """
    strs_a, inserted_a = insert_reference_string(strs_a, nelec[0])
    strs_b, inserted_b = insert_reference_string(strs_b, nelec[1])
    if verbose:
        if inserted_a:
            print("  injecting missing HF alpha reference determinant into ci_strs")
        if inserted_b:
            print("  injecting missing HF beta reference determinant into ci_strs")
    return strs_a, strs_b


class Hamiltonian:
    """
    Wraps a HamiltonianData instance and exposes:
      - dense <-> sparse CI vector conversion
      - diagonal elements of H (for the diagonal preconditioner D-hat)
      - the Hartree-Fock reference determinant as a sparse vector
      - an exact FCI solve, for benchmarking small test systems
    """

    @classmethod
    def from_arrays(
        cls,
        one_body_tensor: np.ndarray,
        two_body_tensor: np.ndarray,
        norb: int,
        nelec: Tuple[int, int],
        ci_strs: Tuple[np.ndarray, np.ndarray] | None = None,
        precomputed_diag: bool = False,
        verbose: bool = False,
        e_nuc: float = 0.0,
        add_reference_determinant: bool = True,
        mode: str = "tpb",
    ) -> "Hamiltonian":
        """Construct from raw integral arrays (matches the stub's input signature).

        ci_strs : optional (strs_a, strs_b) int64 arrays of alpha/beta
            determinant bitstrings, restricting the CI space to a
            selected-CI subset instead of the full FCI space. Every
            string must have popcount matching the corresponding entry
            of `nelec`. The Hartree-Fock reference string is inserted
            automatically if absent (see `add_reference_determinant`).
        e_nuc : float, optional
            Nuclear repulsion energy (ECORE from FCIDUMP). Used only for
            reporting total energy; does not affect the eigensolver.
        add_reference_determinant : bool, optional
            If True (default), inject the Hartree-Fock reference string
            into a selected `ci_strs` space when missing. If False,
            leave `ci_strs` untouched (`hf_vector` then raises if the
            reference is absent). Ignored for the full FCI space.
        mode : str, optional
            ``"tpb"`` (default, Cartesian alpha/beta product) or ``"gdb"``
            (explicit parallel ``(alpha_i, beta_i)`` pair list, deduplicated and
            lexicographically sorted). In ``"gdb"`` mode the flat index is the
            pair index, ``na`` is the pair count and ``nb`` is 1.
        """
        data = HamiltonianData(
            hcore=one_body_tensor,
            eri=two_body_tensor,
            e_nuc=float(e_nuc),
            num_orbitals=norb,
            num_elec_a=nelec[0],
            num_elec_b=nelec[1],
        )
        return cls(
            data,
            precomputed_diag=precomputed_diag,
            ci_strs=ci_strs,
            verbose=verbose,
            add_reference_determinant=add_reference_determinant,
            mode=mode,
        )

    def __init__(
        self,
        data: HamiltonianData,
        precomputed_diag: bool = False,
        ci_strs: Tuple[np.ndarray, np.ndarray] | None = None,
        verbose: bool = False,
        add_reference_determinant: bool = True,
        mode: str = "tpb",
    ):
        """
        Parameters
        ----------
        data:
            Hamiltonian integrals and system metadata.
        precomputed_diag:
            If True, materialise the full O(na*nb) diagonal up front (fast
            lookup, high memory). If False, compute H_ii on the fly from
            compact O(norb^2) arrays (low memory, small per-element cost).
        ci_strs:
            Optional (strs_a, strs_b) int64 bitstring arrays restricting the
            CI space to a selected-CI subset. The HF reference is inserted
            automatically when missing (see `add_reference_determinant`).
            Pass None for the full FCI space. Each array must be strictly
            ascending (sorted, unique): the HF lookup (``np.searchsorted``) and
            PySCF's ``selected_ci`` assume it and are silently wrong otherwise.
            In ``mode="gdb"`` the arrays are *parallel* `(alpha_i, beta_i)`
            pairs; they are deduplicated and lexicographically sorted here.
        verbose:
            Print timing information when True.
        add_reference_determinant:
            If True (default), inject the Hartree-Fock reference string into a
            selected `ci_strs` space when absent, keeping the string arrays
            sorted. If False, use `ci_strs` verbatim (`hf_vector` then raises
            when the reference is missing). No effect on the full FCI space.
            In ``mode="gdb"`` the ``(hf_alpha, hf_beta)`` pair is injected.
        mode:
            ``"tpb"`` (default) for a Cartesian alpha/beta product space, or
            ``"gdb"`` for an explicit parallel pair list. In GDB mode the flat
            index is the pair index, ``na`` is the pair count and ``nb`` is 1.
        """
        self.verbose = verbose
        self.mode = mode
        if mode not in ("tpb", "gdb"):
            raise ValueError(f"mode must be 'tpb' or 'gdb', got {mode!r}.")
        self.gdb = mode == "gdb"
        self.data = data
        self.norb = data.num_orbitals
        self.nelec = (data.num_elec_a, data.num_elec_b)
        self.nelec_a = data.num_elec_a
        self.nelec_b = data.num_elec_b
        # Complex Hermitian integrals are kept complex128 end to end; the real
        # path keeps its historical float64 normalization.
        self.value_dtype = (
            np.dtype(np.complex128)
            if np.iscomplexobj(data.hcore) or np.iscomplexobj(data.eri)
            else np.dtype(np.float64)
        )
        self.h1e = np.asarray(data.hcore, dtype=self.value_dtype)
        self.eri = np.asarray(data.eri, dtype=self.value_dtype)

        # ---- determinant space: full FCI, selected CI, or GDB pair list ----
        # ci_strs=None: generate canonical sorted string arrays via make_strings.
        # ci_strs=(strs_a, strs_b): use caller-supplied strings as-is (assumed
        # sorted+unique) in TPB mode, or as a parallel pair list in GDB mode.
        self.selected = ci_strs is not None
        _t0 = time.perf_counter()
        if self.gdb:
            if ci_strs is None:
                raise ValueError(
                    "mode='gdb' requires an explicit parallel (strs_a, strs_b) pair "
                    "list; ci_strs=None is the product-space full-CI space."
                )
            strs_a = np.asarray(ci_strs[0], dtype=np.int64)
            strs_b = np.asarray(ci_strs[1], dtype=np.int64)
            if strs_a.ndim != 1 or strs_b.ndim != 1:
                raise ValueError(
                    "mode='gdb' supports single-word int64 pair lists only "
                    "(one int64 per determinant)."
                )
            if strs_a.size != strs_b.size:
                raise ValueError(
                    "mode='gdb' pair lists must have equal length: strs_a[i] and "
                    f"strs_b[i] form one determinant (got {strs_a.size} vs {strs_b.size})."
                )
            # Dedup + lexicographic (alpha, beta) sort, matching torch-sci's
            # pair_basis_from_arrays. Idempotent on an already-normalized list.
            rows = np.unique(np.stack([strs_a, strs_b], axis=1), axis=0)
            if add_reference_determinant:
                hf_a = hf_reference_string(self.nelec[0])
                hf_b = hf_reference_string(self.nelec[1])
                if not np.any((rows[:, 0] == hf_a) & (rows[:, 1] == hf_b)):
                    rows = np.unique(np.vstack([rows, [hf_a, hf_b]]), axis=0)
                    if self.verbose:
                        print("  injecting missing HF pair into the GDB pair list")
            if rows.shape[0] == 0:
                raise ValueError("mode='gdb' requires at least one determinant pair.")
            self.strs_a = np.ascontiguousarray(rows[:, 0], dtype=np.int64)
            self.strs_b = np.ascontiguousarray(rows[:, 1], dtype=np.int64)
            self.na = rows.shape[0]
            self.nb = 1
            self._pair_positions = {(int(a), int(b)): i for i, (a, b) in enumerate(rows)}
        elif ci_strs is not None:
            strs_a, strs_b = ci_strs
            self.strs_a = np.asarray(strs_a, dtype=np.int64)
            self.strs_b = np.asarray(strs_b, dtype=np.int64)
            if add_reference_determinant:
                self.strs_a, self.strs_b = insert_reference_strings(
                    self.strs_a, self.strs_b, self.nelec, verbose=self.verbose
                )
            self.na = self.strs_a.shape[0]
            self.nb = self.strs_b.shape[0]
        else:
            self.strs_a = np.asarray(
                cistring.make_strings(range(self.norb), data.num_elec_a), dtype=np.int64
            )
            self.strs_b = np.asarray(
                cistring.make_strings(range(self.norb), data.num_elec_b), dtype=np.int64
            )
            self.na = self.strs_a.shape[0]
            self.nb = self.strs_b.shape[0]
        if self.verbose:
            print(
                f"  ci_strings build:  {(time.perf_counter() - _t0) * 1e3:.1f}ms  (na={self.na}, nb={self.nb})"
            )

        self._hdiag: np.ndarray | None
        if precomputed_diag:
            # Dense O(na*nb) diagonal, O(1) indexed directly by the
            # kernels. PySCF's make_hdiag only handles real integrals with
            # both spin blocks populated, so complex integrals and a
            # spinless (N, 0) embedding compute the same diagonal from the
            # occupation bits instead. For a selected real ci space,
            # delegate to PySCF's own selected_ci.make_hdiag.
            _t0 = time.perf_counter()
            if self.gdb:
                # Pair flat index == pair index: evaluate H_ii directly on the
                # parallel pair strings; there is no ia*nb+ib grid.
                hdiag1, jdiag, kdiag = precompute_diag_ints(self.h1e, self.eri)
                self._hdiag = np.empty(self.na, dtype=self.value_dtype)
                hii_batch(
                    self.strs_a,
                    self.strs_b,
                    hdiag1,
                    jdiag,
                    kdiag,
                    self.nelec[0],
                    self.nelec[1],
                    self._hdiag,
                )
            elif np.issubdtype(self.value_dtype, np.complexfloating) or self.nelec_b == 0:
                diag_ints = precompute_diag_ints(self.h1e, self.eri)
                self._hdiag = _hdiag_from_bits(
                    self.strs_a, self.strs_b, self.nelec, diag_ints, self.value_dtype
                )
            elif self.selected:
                # TODO: adapt this for spin0
                self._hdiag = selected_ci.make_hdiag(
                    self.h1e,
                    self.eri,
                    (self.strs_a, self.strs_b),
                    self.norb,
                    self.nelec,
                    compress=True,
                )
            else:
                # TODO: adapt this for spin0
                self._hdiag = direct_spin1.make_hdiag(self.h1e, self.eri, self.norb, self.nelec)
            if self.verbose:
                print(f"make_hdiag time: {time.perf_counter() - _t0:.3f} s")
            self._hdiag_cache = None
            self._diag_ints = None
        else:
            # On-the-fly path: H_ii for any target is computed inline
            # from its occupation bits via hii_from_bits, using only the
            # small O(norb)/O(norb^2) hdiag1/jdiag/kdiag arrays -- the
            # full O(na*nb) diagonal is never materialized. Computed
            # once here (O(norb^4) einsum) and reused by both the
            # kernels (via diag_inputs()) and HDiagCache (single-index
            # `diag(idx)` convenience queries). strings_a/strings_b are
            # passed explicitly so HDiagCache indexes into the SAME
            # (possibly selected) string arrays as everything else,
            # rather than silently regenerating the full FCI space.
            self._hdiag = None
            self._diag_ints = precompute_diag_ints(self.h1e, self.eri)
            cache_cls = _PairHDiagCache if self.gdb else HDiagCache
            self._hdiag_cache = cache_cls(
                self.h1e,
                self.eri,
                self.norb,
                self.nelec,
                diag_ints=self._diag_ints,
                strings_a=self.strs_a,
                strings_b=self.strs_b,
            )

    def diag_inputs(self):
        """
        Returns (use_dense_hdiag, hdiag, hdiag1, jdiag, kdiag) for the
        numba kernels (add_basis_vector_fused / calc_trunc_pcr_fused /
        pcr_doubles_*_kernel):

          precomputed_diag=True  -> use_dense_hdiag=True; hdiag is the
              real O(na*nb) array, indexed directly (O(1)); hdiag1/
              jdiag/kdiag are empty placeholders, never touched.
          precomputed_diag=False -> use_dense_hdiag=False; hdiag is an
              empty placeholder, never touched; hdiag1/jdiag/kdiag
              drive the inline O(nelec^2) hii_from_bits computation.
        """
        if self._hdiag is not None:
            empty1 = np.zeros(0, dtype=self.value_dtype)
            empty2 = np.zeros((0, 0), dtype=self.value_dtype)
            return True, self._hdiag, empty1, empty2, empty2
        else:
            assert self._diag_ints is not None  # set whenever _hdiag is None
            hdiag1, jdiag, kdiag = self._diag_ints
            empty_dense = np.zeros(0, dtype=self.value_dtype)
            return False, empty_dense, hdiag1, jdiag, kdiag

    def flat_index(self, ia: int, ib: int) -> int:
        """Flat sparse-vector index for (alpha address, beta address).

        In GDB pair mode the flat index is the pair index ``ia``; ``ib`` is
        unused (it is 0 by the pair list's ``nb == 1`` convention).
        """
        if self.gdb:
            return int(ia)
        return ia * self.nb + ib

    def unflatten(self, idx: int):
        """Inverse of flat_index: returns (ia, ib) from a flat determinant index."""
        if self.gdb:
            return (idx, 0)
        return divmod(idx, self.nb)

    def to_dense(self, v: NumbaDict) -> np.ndarray:
        """Convert a sparse CI vector to a dense array.

        TPB mode returns an ``(na, nb)`` matrix; GDB pair mode returns a flat
        ``(n_pairs,)`` vector.
        """
        if self.gdb:
            dense = np.zeros(self.na, dtype=self.value_dtype)
            for idx, val in v.items():
                dense[idx] = val
            return dense
        dense = np.zeros((self.na, self.nb), dtype=self.value_dtype)
        for idx, val in v.items():
            ia, ib = self.unflatten(idx)
            dense[ia, ib] = val
        return dense

    def from_dense(self, dense: np.ndarray, atol: float = 0.0) -> NumbaDict:
        """Convert a dense (na, nb) CI array to a sparse vector, dropping entries with |c| <= atol."""
        flat = dense.reshape(-1)
        nz = np.nonzero(np.abs(flat) > atol)[0]
        value_type = (
            nbtypes.complex128
            if np.issubdtype(self.value_dtype, np.complexfloating)
            else nbtypes.float64
        )
        d = NumbaDict.empty(key_type=nbtypes.int64, value_type=value_type)
        for i in nz:
            d[int(i)] = flat[i]
        return d

    def hf_vector(self):
        """Return the Hartree-Fock reference as a compact (idx, val) sparse vector.

        Uses the lowest `nelec_a` alpha and `nelec_b` beta orbitals. Looked up by
        string value (not assumed to be address 0 -- not guaranteed for selected-CI
        subsets). In GDB pair mode the ``(hf_alpha, hf_beta)`` pair is looked up
        in the pair list. Raises if the reference isn't in the space.
        """
        hf_a = hf_reference_string(self.nelec[0])
        hf_b = hf_reference_string(self.nelec[1])
        if self.gdb:
            pos = self._pair_positions.get((hf_a, hf_b))
            if pos is None:
                raise ValueError(
                    "Hartree-Fock pair not present in the GDB pair list -- "
                    "selected pair bases must include the reference determinant."
                )
            return spv.from_flat(*from_single(pos, 1.0, dtype=self.value_dtype))
        ia = int(np.searchsorted(self.strs_a, hf_a))
        ib = int(np.searchsorted(self.strs_b, hf_b))
        if ia >= self.na or self.strs_a[ia] != hf_a:
            raise ValueError(
                "Hartree-Fock alpha string not present in ci_strs -- "
                "selected-CI spaces must include the reference determinant."
            )
        if ib >= self.nb or self.strs_b[ib] != hf_b:
            raise ValueError(
                "Hartree-Fock beta string not present in ci_strs -- "
                "selected-CI spaces must include the reference determinant."
            )
        return spv.from_flat(*from_single(self.flat_index(ia, ib), 1.0, dtype=self.value_dtype))

    def diag(self, idx: int) -> float:
        """D-hat diagonal element for determinant `idx` (real for a Hermitian Hamiltonian)."""
        if self._hdiag_cache is not None:
            return float(np.real(self._hdiag_cache(idx)))
        assert self._hdiag is not None  # set whenever _hdiag_cache is None
        return float(np.real(self._hdiag[idx]))
