"""Kernel-level GDB pair-list tests for the numba truncated-Davidson backend.

The numba pair kernels treat a flat index as a pair index and resolve
``(alpha, beta)`` targets through a tuple-keyed ``DictType``. They are checked
against:

* the dense ``PairCIProblem`` operator transformed to the spin-block convention
  (``sigma * H_inter * sigma``), for H columns and the truncated PCR residual;
* the product (TPB) numba kernels on a full Cartesian product fed as pairs,
  where the pair index coincides with the product-space flat index;
* the C++ pair kernels when the optional extension is built.

Real and complex integrals and both diagonal paths (dense and on-the-fly) are
covered.
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import numpy as np
import pytest
import torch
from pyscf.fci.cistring import make_strings
from torch_sci_solver.torch_impl.rdm_pairs import _inter_to_block_signs_pair

from sci_solvers.eigen_problem import PairCIProblem
from sci_solvers.energy_solvers.truncated_davidson_solver import numba_kernels as nk
from sci_solvers.energy_solvers.truncated_davidson_solver.calc_trunc_pcr import (
    SortedIntegralTables,
    calc_trunc_pcr,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.hamiltonian import Hamiltonian
from sci_solvers.energy_solvers.truncated_davidson_solver.hash_table import EMPTY
from sci_solvers.energy_solvers.truncated_davidson_solver.numba_diag import hii_batch
from sci_solvers.energy_solvers.truncated_davidson_solver.subspace_hamiltonian import (
    SubspaceHamiltonianBuilder,
)
from sci_solvers.hamiltonian import HamiltonianData

try:  # optional native backend, used only for cross-checks
    from sci_solvers.energy_solvers.truncated_davidson_solver import (
        kernels_cpp_wrapper as _cpp,
    )
except ImportError:  # pragma: no cover - depends on the build environment
    _cpp = None


# ---------------------------------------------------------------------------
# Integrals / bases / oracle helpers
# ---------------------------------------------------------------------------
def _real_integrals(norb: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Real symmetric ``hcore`` and a real ERI with full permutational symmetry."""
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((norb, norb))
    hcore = h + h.T
    eri = np.zeros((norb, norb, norb, norb))
    for _ in range(norb + 1):
        g = rng.standard_normal((norb, norb))
        L = g + g.T
        eri += np.einsum("pq,rs->pqrs", L, L)
    return hcore, eri


def _complex_integrals(norb: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Complex Hermitian ``hcore`` and a genuinely complex Hermitian ERI."""
    rng = np.random.default_rng(seed)
    hc = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
    hcore = hc + hc.conj().T
    eri = np.zeros((norb, norb, norb, norb), dtype=np.complex128)
    for _ in range(norb + 1):
        g = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
        L = g + g.conj().T
        eri += np.einsum("pq,rs->pqrs", L, L)
    return hcore, eri


def _non_product_pairs(norb: int, nelec: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """A pair list that is not a Cartesian product, including the HF pair."""
    strs_a = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), nelec[1]), dtype=np.int64)
    candidates = [
        (strs_a[0], strs_b[0]),
        (strs_a[min(1, len(strs_a) - 1)], strs_b[0]),
        (strs_a[0], strs_b[min(1, len(strs_b) - 1)]),
    ]
    if len(strs_a) > 2:
        candidates.append((strs_a[2], strs_b[0]))
    if len(strs_b) > 2:
        candidates.append((strs_a[0], strs_b[2]))
    unique = sorted(set(candidates))
    return (
        np.asarray([p[0] for p in unique], dtype=np.int64),
        np.asarray([p[1] for p in unique], dtype=np.int64),
    )


def _mesh_pairs(strs_a: np.ndarray, strs_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full Cartesian product as a lexicographic pair list (== row-major TPB order)."""
    return np.repeat(strs_a, len(strs_b)), np.tile(strs_b, len(strs_a))


def _hamiltonian(
    hcore, eri, norb, nelec, ci_strs, *, precomputed_diag: bool, mode: str
) -> Hamiltonian:
    data = HamiltonianData(
        hcore=hcore,
        eri=eri,
        e_nuc=0.0,
        num_orbitals=norb,
        num_elec_a=nelec[0],
        num_elec_b=nelec[1],
    )
    return Hamiltonian(
        data,
        precomputed_diag=precomputed_diag,
        ci_strs=ci_strs,
        mode=mode,
        add_reference_determinant=False,
    )


def _random_compact(dim: int, dtype: np.dtype, rng, support: int | None = None):
    """Normalized compact (sorted idx, val) vector over pair flat indices."""
    if support is None or support >= dim:
        idx = np.arange(dim, dtype=np.int64)
    else:
        idx = np.sort(rng.choice(dim, size=support, replace=False)).astype(np.int64)
    n = idx.shape[0]
    vals = rng.standard_normal(n)
    if np.issubdtype(dtype, np.complexfloating):
        vals = vals + 1j * rng.standard_normal(n)
    vals = np.ascontiguousarray(vals, dtype=dtype)
    vals /= np.linalg.norm(vals)
    return idx, vals


def _block_hamiltonian(pair_a, pair_b, hcore, eri, norb, nelec) -> tuple[np.ndarray, np.ndarray]:
    """Dense block-convention pair operator ``sigma * H_inter * sigma``."""
    H_inter = (
        PairCIProblem(pair_a, pair_b, hcore, eri, norb, nelec, device="cpu").sparse().toarray()
    )
    sigma = (
        _inter_to_block_signs_pair(
            torch.as_tensor(pair_a, dtype=torch.int64),
            torch.as_tensor(pair_b, dtype=torch.int64),
            norb,
        )
        .cpu()
        .numpy()
    )
    return sigma[:, None] * H_inter * sigma[None, :], sigma


def _pair_diag(H: Hamiltonian) -> np.ndarray:
    """The kernel's per-pair H_ii values (dense array or on-the-fly inputs)."""
    if H._hdiag is not None:
        return np.asarray(H._hdiag)
    diag = np.empty(H.na, dtype=H.value_dtype)
    hii_batch(H.strs_a, H.strs_b, *H._diag_ints, *H.nelec, diag)
    return diag


def _run_pcr(builder, tables, psi, E: float, *, level_shift: float, trunc_eps: float):
    """Direct numba pair-PCR kernel call with explicit denominator settings."""
    same_a, same_b, same_v, cross_a, cross_b, cross_v = tables._flat
    use_dense, hdiag, hdiag1, jdiag, kdiag = builder.H.diag_inputs()
    return nk.calc_trunc_pcr_fused_pair(
        psi_keys=psi[0],
        psi_vals=psi[1],
        norb=builder.norb,
        nelec_a=builder.nelec_a,
        nelec_b=builder.nelec_b,
        pair_a=builder._pair_a,
        pair_b=builder._pair_b,
        pair_addr=builder._pair_addr,
        h1e=builder.h1e,
        eri=builder.eri,
        use_dense_hdiag=use_dense,
        hdiag=hdiag,
        hdiag1=hdiag1,
        jdiag=jdiag,
        kdiag=kdiag,
        same_a=same_a,
        same_b=same_b,
        same_v=same_v,
        cross_a=cross_a,
        cross_b=cross_b,
        cross_v=cross_v,
        E=np.float64(E),
        delta=np.float64(0.0),
        level_shift=level_shift,
        trunc_eps=trunc_eps,
    )


def _as_dense_vector(result, dim: int, dtype: np.dtype) -> np.ndarray:
    """Unpack a hash-table (keys, vals) result into a dense pair-index vector."""
    keys, vals = (np.asarray(a) for a in result)
    mask = keys != EMPTY
    out = np.zeros(dim, dtype=dtype)
    out[keys[mask]] = vals[mask]
    return out


def _run_tpb_pcr(builder, tables, psi, E: float, *, level_shift: float, trunc_eps: float):
    """Direct product-mode numba PCR kernel call (reference for the pair kernel)."""
    same_a, same_b, same_v, cross_a, cross_b, cross_v = tables._flat
    use_dense, hdiag, hdiag1, jdiag, kdiag = builder.H.diag_inputs()
    return nk.calc_trunc_pcr_fused(
        psi_keys=psi[0],
        psi_vals=psi[1],
        norb=builder.norb,
        nb=np.int64(builder.H.nb),
        nelec_a=builder.nelec_a,
        nelec_b=builder.nelec_b,
        bits_a=builder._bits_a,
        bits_b=builder._bits_b,
        addr_table_a=builder._addr_table_a,
        addr_table_b=builder._addr_table_b,
        h1e=builder.h1e,
        eri=builder.eri,
        use_dense_hdiag=use_dense,
        hdiag=hdiag,
        hdiag1=hdiag1,
        jdiag=jdiag,
        kdiag=kdiag,
        same_a=same_a,
        same_b=same_b,
        same_v=same_v,
        cross_a=cross_a,
        cross_b=cross_b,
        cross_v=cross_v,
        E=np.float64(E),
        delta=np.float64(0.0),
        level_shift=level_shift,
        trunc_eps=trunc_eps,
    )


# ---------------------------------------------------------------------------
# Non-product pairs: numba pair kernels vs the dense block operator
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("complex_values", [False, True], ids=["real", "complex"])
@pytest.mark.parametrize("precomputed_diag", [False, True], ids=["otf_diag", "dense_diag"])
def test_numba_pair_kernels_match_dense_block_operator(
    complex_values: bool, precomputed_diag: bool
):
    """Numba H columns and PCR match the dense block-convention pair operator."""
    norb, nelec = 4, (2, 1)
    dtype = np.complex128 if complex_values else np.float64
    hcore, eri = (
        _complex_integrals(norb, seed=71) if complex_values else _real_integrals(norb, seed=71)
    )
    pair_a, pair_b = _non_product_pairs(norb, nelec)
    dim = pair_a.size

    H = _hamiltonian(
        hcore,
        eri,
        norb,
        nelec,
        (pair_a, pair_b),
        precomputed_diag=precomputed_diag,
        mode="gdb",
    )
    builder = SubspaceHamiltonianBuilder(H, warmup_jit=False, backend="numba")
    for i in range(dim):
        builder.add_basis_vector((np.array([i], dtype=np.int64), np.array([1.0], dtype=dtype)))

    H_block, _sigma = _block_hamiltonian(pair_a, pair_b, hcore, eri, norb, nelec)
    np.testing.assert_allclose(builder.Hmat, H_block, rtol=0, atol=1e-10)
    np.testing.assert_allclose(builder.Smat, np.eye(dim), atol=1e-14)

    # Exact PCR reference: r = psi + (H_offdiag psi) / (diag(H) - E), with
    # level_shift=0 and no truncation.
    diag = _pair_diag(H)
    E = float(np.max(np.real(diag))) + 1.0
    rng = np.random.default_rng(72)
    psi = _random_compact(dim, np.dtype(dtype), rng)
    tables = SortedIntegralTables(H.eri, H.norb, nelec=H.nelec)
    out = _run_pcr(builder, tables, psi, E, level_shift=0.0, trunc_eps=0.0)

    psi_dense = np.zeros(dim, dtype=dtype)
    psi_dense[psi[0]] = psi[1]
    off_diag = H_block - np.diag(np.asarray(diag, dtype=H_block.dtype))
    r_ref = psi_dense + (off_diag @ psi_dense) / (np.asarray(diag) - E)
    np.testing.assert_allclose(
        _as_dense_vector(out, dim, np.dtype(dtype)), r_ref, rtol=0, atol=1e-9
    )

    # The shared dispatch reaches the numba pair kernel and, when the native
    # extension is built, agrees with the C++ pair kernel.
    via_entry = calc_trunc_pcr(builder, tables, psi, 0.0, 1e-12)
    assert np.asarray(via_entry[1]).dtype == np.dtype(dtype)
    if _cpp is not None:
        cpp_builder = SubspaceHamiltonianBuilder(H, warmup_jit=False, backend="cpp")
        for i in range(dim):
            cpp_builder.add_basis_vector((
                np.array([i], dtype=np.int64),
                np.array([1.0], dtype=dtype),
            ))
        via_cpp = calc_trunc_pcr(cpp_builder, tables, psi, 0.0, 1e-12)
        np.testing.assert_allclose(
            _as_dense_vector(via_entry, dim, np.dtype(dtype)),
            _as_dense_vector(via_cpp, dim, np.dtype(dtype)),
            rtol=0,
            atol=1e-10,
        )


# ---------------------------------------------------------------------------
# Full product as pairs: numba pair kernels == numba TPB kernels
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("complex_values", [False, True], ids=["real", "complex"])
@pytest.mark.parametrize("precomputed_diag", [False, True], ids=["otf_diag", "dense_diag"])
def test_numba_pair_matches_tpb_on_full_product(complex_values: bool, precomputed_diag: bool):
    """A full product fed as pairs reproduces the TPB numba H/S columns."""
    norb, nelec = 3, (1, 1)
    dtype = np.complex128 if complex_values else np.float64
    hcore, eri = (
        _complex_integrals(norb, seed=81) if complex_values else _real_integrals(norb, seed=81)
    )
    strs_a = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), nelec[1]), dtype=np.int64)
    pairs = _mesh_pairs(strs_a, strs_b)

    H_tpb = _hamiltonian(
        hcore,
        eri,
        norb,
        nelec,
        (strs_a, strs_b),
        precomputed_diag=precomputed_diag,
        mode="tpb",
    )
    H_gdb = _hamiltonian(
        hcore,
        eri,
        norb,
        nelec,
        pairs,
        precomputed_diag=precomputed_diag,
        mode="gdb",
    )
    b_tpb = SubspaceHamiltonianBuilder(H_tpb, warmup_jit=False, backend="numba")
    b_gdb = SubspaceHamiltonianBuilder(H_gdb, warmup_jit=False, backend="numba")

    rng = np.random.default_rng(82)
    dim = H_gdb.na
    assert dim == H_tpb.na * H_tpb.nb
    for _ in range(3):
        vec = _random_compact(dim, np.dtype(dtype), rng, support=dim // 2)
        b_tpb.add_basis_vector(vec)
        b_gdb.add_basis_vector(vec)

    np.testing.assert_allclose(b_gdb.Hmat, b_tpb.Hmat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b_gdb.Smat, b_tpb.Smat, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Zero-width sorted-table block
# ---------------------------------------------------------------------------
def test_numba_pair_spinless_zero_width_cross_tables():
    """The ``(N, 0)`` pair embedding matches TPB with a zero-width cross table."""
    norb, nelec = 4, (3, 0)
    hcore, eri = _complex_integrals(norb, seed=91)
    strs = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    zeros = np.zeros(strs.shape[0], dtype=np.int64)

    H_tpb = _hamiltonian(
        hcore,
        eri,
        norb,
        nelec,
        (strs, np.zeros(1, dtype=np.int64)),
        precomputed_diag=False,
        mode="tpb",
    )
    H_gdb = _hamiltonian(
        hcore,
        eri,
        norb,
        nelec,
        (strs, zeros),
        precomputed_diag=False,
        mode="gdb",
    )
    b_tpb = SubspaceHamiltonianBuilder(H_tpb, warmup_jit=False, backend="numba")
    b_gdb = SubspaceHamiltonianBuilder(H_gdb, warmup_jit=False, backend="numba")

    rng = np.random.default_rng(92)
    dim = H_gdb.na
    for _ in range(2):
        vec = _random_compact(dim, np.dtype(np.complex128), rng)
        b_tpb.add_basis_vector(vec)
        b_gdb.add_basis_vector(vec)
    np.testing.assert_allclose(b_gdb.Hmat, b_tpb.Hmat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b_gdb.Smat, b_tpb.Smat, rtol=0, atol=1e-12)

    tables_gdb = SortedIntegralTables(H_gdb.eri, H_gdb.norb, nelec=H_gdb.nelec)
    tables_tpb = SortedIntegralTables(H_tpb.eri, H_tpb.norb, nelec=H_tpb.nelec)
    assert tables_gdb._flat[3].shape == (norb, norb, 0)  # cross_a
    assert tables_tpb._flat[3].shape == (norb, norb, 0)

    psi = _random_compact(dim, np.dtype(np.complex128), rng)
    E = float(np.max(np.real(_pair_diag(H_gdb)))) + 1.0
    out_gdb = _run_pcr(b_gdb, tables_gdb, psi, E, level_shift=0.0, trunc_eps=0.0)
    out_tpb = _run_tpb_pcr(b_tpb, tables_tpb, psi, E, level_shift=0.0, trunc_eps=0.0)
    np.testing.assert_allclose(
        _as_dense_vector(out_gdb, dim, np.dtype(np.complex128)),
        _as_dense_vector(out_tpb, dim, np.dtype(np.complex128)),
        rtol=0,
        atol=1e-12,
    )
