"""Kernel-level GDB pair-list tests for the C++ truncated-Davidson backend.

The pair-mode kernels treat a flat index as a pair index and resolve an
``(alpha, beta)`` target through the registry's pair map. Two independent
checks pin them down:

* a full Cartesian product fed as pairs must reproduce the TPB kernels exactly
  (the pair index then coincides with the product-space flat index), including
  the zero-width sorted-table blocks of a ``(1, 1)`` space;
* a genuinely non-product pair list must reproduce the dense
  ``PairCIProblem`` operator after the per-pair interleaved -> spin-block
  similarity, for both the H columns and the truncated PCR residual.

The module skips cleanly when the extension is not built.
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

# Skip the whole module unless the compiled extension imports.
cpp = pytest.importorskip(
    "sci_solvers.energy_solvers.truncated_davidson_solver.kernels_cpp_wrapper",
    reason="C++ kernel extension not built (run `uv sync` / `uv pip install -e .`)",
    exc_type=ImportError,
)
from sci_solvers.eigen_problem import PairCIProblem  # noqa: E402
from sci_solvers.energy_solvers.truncated_davidson_solver.calc_trunc_pcr import (  # noqa: E402
    SortedIntegralTables,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.hamiltonian import (  # noqa: E402
    Hamiltonian,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.hash_table import EMPTY  # noqa: E402
from sci_solvers.energy_solvers.truncated_davidson_solver.numba_diag import (  # noqa: E402
    hii_batch,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.subspace_hamiltonian import (  # noqa: E402
    SubspaceHamiltonianBuilder,
)
from sci_solvers.hamiltonian import HamiltonianData  # noqa: E402


# ---------------------------------------------------------------------------
# Integrals / bases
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


def _mesh_pairs(strs_a: np.ndarray, strs_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full Cartesian product as a lexicographic pair list (== row-major TPB order)."""
    return np.repeat(strs_a, len(strs_b)), np.tile(strs_b, len(strs_a))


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


def _gdb_hamiltonian(hcore, eri, norb, nelec, pairs, *, precomputed_diag: bool) -> Hamiltonian:
    data = HamiltonianData(
        hcore=hcore,
        eri=eri,
        e_nuc=0.0,
        num_orbitals=norb,
        num_elec_a=nelec[0],
        num_elec_b=nelec[1],
    )
    # add_reference_determinant=False keeps the pair basis identical to `pairs`
    # (every caller includes the HF pair explicitly).
    return Hamiltonian(
        data,
        precomputed_diag=precomputed_diag,
        ci_strs=pairs,
        mode="gdb",
        add_reference_determinant=False,
    )


def _tpb_hamiltonian(hcore, eri, norb, nelec, ci_strs, *, precomputed_diag: bool) -> Hamiltonian:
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


def _block_signs(pair_a: np.ndarray, pair_b: np.ndarray, norb: int) -> np.ndarray:
    """``sigma`` with ``C_block = sigma * C_interleaved`` for each pair."""
    sigma = _inter_to_block_signs_pair(
        torch.as_tensor(pair_a, dtype=torch.int64),
        torch.as_tensor(pair_b, dtype=torch.int64),
        norb,
    )
    return sigma.cpu().numpy()


def _pair_diag(H: Hamiltonian) -> np.ndarray:
    """The kernel's per-pair H_ii values (dense or on-the-fly inputs)."""
    if H._hdiag is not None:
        return np.asarray(H._hdiag)
    diag = np.empty(H.na, dtype=H.value_dtype)
    hii_batch(H.strs_a, H.strs_b, *H._diag_ints, *H.nelec, diag)
    return diag


# ---------------------------------------------------------------------------
# Full product as pairs: pair kernels == TPB kernels
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("complex_values", [False, True], ids=["real", "complex"])
@pytest.mark.parametrize("precomputed_diag", [False, True], ids=["otf_diag", "dense_diag"])
def test_pair_add_matches_tpb_on_full_product(complex_values: bool, precomputed_diag: bool):
    """Pair-mode H/S columns equal the TPB columns for a full product pair list.

    With a full Cartesian product the lexicographic pair index equals the TPB
    flat index ``ia*nb+ib``, so the two builders register identical vectors and
    must produce identical matrices (this also exercises the ``(1, 1)`` space,
    whose same-spin sorted tables have zero width).
    """
    norb, nelec = 3, (1, 1)
    dtype = np.complex128 if complex_values else np.float64
    hcore, eri = (
        _complex_integrals(norb, seed=31) if complex_values else _real_integrals(norb, seed=31)
    )
    strs_a = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), nelec[1]), dtype=np.int64)
    pairs = _mesh_pairs(strs_a, strs_b)

    H_tpb = _tpb_hamiltonian(
        hcore, eri, norb, nelec, (strs_a, strs_b), precomputed_diag=precomputed_diag
    )
    H_gdb = _gdb_hamiltonian(hcore, eri, norb, nelec, pairs, precomputed_diag=precomputed_diag)
    b_tpb = SubspaceHamiltonianBuilder(H_tpb, warmup_jit=False, backend="cpp")
    b_gdb = SubspaceHamiltonianBuilder(H_gdb, warmup_jit=False, backend="cpp")

    rng = np.random.default_rng(32)
    dim = H_gdb.na
    assert dim == H_tpb.na * H_tpb.nb
    for _ in range(3):
        vec = _random_compact(dim, np.dtype(dtype), rng, support=dim // 2)
        b_tpb.add_basis_vector(vec)
        b_gdb.add_basis_vector(vec)

    assert b_gdb.Hmat.dtype == np.dtype(dtype)
    np.testing.assert_allclose(b_gdb.Hmat, b_tpb.Hmat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b_gdb.Smat, b_tpb.Smat, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Non-product pairs: pair kernels == dense block-convention operator
# ---------------------------------------------------------------------------
def _run_pair_pcr(builder, tables, psi, E: float, delta: float = 0.0):
    """Call the C++ PCR kernel in pair mode through the registry auto-detection."""
    psi_keys, psi_vals = psi
    same_a, same_b, same_v, cross_a, cross_b, cross_v = tables._flat
    use_dense, hdiag, hdiag1, jdiag, kdiag = builder.H.diag_inputs()
    return cpp.calc_trunc_pcr_fused(
        psi_keys,
        psi_vals,
        builder.norb,
        np.int64(builder.H.nb),
        builder.nelec_a,
        builder.nelec_b,
        builder._bits_a,
        builder._bits_b,
        builder._addr_table_a,
        builder._addr_table_b,
        builder._use_direct_table,
        builder.registry,
        builder.h1e,
        builder.eri,
        use_dense,
        hdiag,
        hdiag1,
        jdiag,
        kdiag,
        same_a,
        same_b,
        same_v,
        cross_a,
        cross_b,
        cross_v,
        float(E),
        float(delta),
        level_shift=0.0,
        trunc_eps=0.0,
    )


def _as_dense_vector(result, dim: int, dtype: np.dtype) -> np.ndarray:
    """Unpack a hash-table (keys, vals) result into a dense pair-index vector."""
    keys, vals = (np.asarray(a) for a in result)
    mask = keys != EMPTY
    out = np.zeros(dim, dtype=dtype)
    out[keys[mask]] = vals[mask]
    return out


@pytest.mark.parametrize("complex_values", [False, True], ids=["real", "complex"])
@pytest.mark.parametrize("precomputed_diag", [False, True], ids=["otf_diag", "dense_diag"])
def test_pair_kernels_match_dense_block_operator(complex_values: bool, precomputed_diag: bool):
    """Pair H columns and PCR match the dense ``PairCIProblem`` in block convention.

    ``PairCIProblem`` builds the operator in torch-sci's interleaved-Wick
    convention; the C++ kernels use the spin-block convention, so the dense
    reference is ``sigma * H_inter * sigma``. On a non-product pair list this
    checks every matrix element and the full single/double connection set.
    """
    norb, nelec = 4, (2, 1)
    dtype = np.complex128 if complex_values else np.float64
    hcore, eri = (
        _complex_integrals(norb, seed=41) if complex_values else _real_integrals(norb, seed=41)
    )
    pair_a, pair_b = _non_product_pairs(norb, nelec)
    pairs = (pair_a, pair_b)
    dim = pair_a.shape[0]

    H = _gdb_hamiltonian(hcore, eri, norb, nelec, pairs, precomputed_diag=precomputed_diag)
    builder = SubspaceHamiltonianBuilder(H, warmup_jit=False, backend="cpp")
    for i in range(dim):
        builder.add_basis_vector((np.array([i], dtype=np.int64), np.array([1.0], dtype=dtype)))

    H_inter = PairCIProblem(pair_a, pair_b, hcore, eri, norb, nelec, device="cpu").sparse()
    H_inter = H_inter.toarray()
    sigma = _block_signs(pair_a, pair_b, norb)
    H_block = sigma[:, None] * H_inter * sigma[None, :]

    np.testing.assert_allclose(builder.Hmat, H_block, rtol=0, atol=1e-10)
    np.testing.assert_allclose(builder.Smat, np.eye(dim), atol=1e-14)

    # PCR: r = psi + (H_offdiag psi) / (diag(H) - E), with level_shift=0 and no
    # truncation so the kernel must realize the exact full connection set.
    diag = _pair_diag(H)
    assert abs(np.max(np.imag(diag.astype(complex)))) < 1e-10
    np.testing.assert_allclose(np.real(np.diag(H_block)), np.real(diag), atol=1e-10)
    E = float(np.max(np.real(diag))) + 1.0
    rng = np.random.default_rng(42)
    psi = _random_compact(dim, np.dtype(dtype), rng)
    tables = SortedIntegralTables(H.eri, H.norb, nelec=H.nelec)
    out = _run_pair_pcr(builder, tables, psi, E)

    psi_dense = np.zeros(dim, dtype=dtype)
    psi_dense[psi[0]] = psi[1]
    off_diag = H_block - np.diag(np.asarray(diag, dtype=H_block.dtype))
    r_ref = psi_dense + (off_diag @ psi_dense) / (np.asarray(diag) - E)
    np.testing.assert_allclose(
        _as_dense_vector(out, dim, np.dtype(dtype)), r_ref, rtol=0, atol=1e-9
    )


# ---------------------------------------------------------------------------
# Zero-width sorted-table blocks
# ---------------------------------------------------------------------------
def test_pair_kernels_spinless_zero_width_cross_tables():
    """The ``(N, 0)`` pair embedding matches TPB with a zero-width cross table.

    The spinless embedding has ``nelec_b == 0``, so ``SortedIntegralTables``
    skips the cross-spin block. Pair mode must not mis-stride that empty table.
    """
    norb, nelec = 4, (3, 0)
    hcore, eri = _complex_integrals(norb, seed=51)
    strs = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    zeros = np.zeros(strs.shape[0], dtype=np.int64)

    H_tpb = _tpb_hamiltonian(
        hcore, eri, norb, nelec, (strs, np.zeros(1, dtype=np.int64)), precomputed_diag=False
    )
    H_gdb = _gdb_hamiltonian(hcore, eri, norb, nelec, (strs, zeros), precomputed_diag=False)
    b_tpb = SubspaceHamiltonianBuilder(H_tpb, warmup_jit=False, backend="cpp")
    b_gdb = SubspaceHamiltonianBuilder(H_gdb, warmup_jit=False, backend="cpp")

    rng = np.random.default_rng(52)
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
    out_gdb = _run_pair_pcr(b_gdb, tables_gdb, psi, E)
    out_tpb = _run_pair_pcr(b_tpb, tables_tpb, psi, E)
    np.testing.assert_allclose(
        _as_dense_vector(out_gdb, dim, np.dtype(np.complex128)),
        _as_dense_vector(out_tpb, dim, np.dtype(np.complex128)),
        rtol=0,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# Pair-aware Hamiltonian helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("precomputed_diag", [False, True], ids=["otf_diag", "dense_diag"])
def test_gdb_hamiltonian_pair_aware_accessors(precomputed_diag: bool):
    """``Hamiltonian`` exposes pair indices for diag, HF lookup and dense conversion."""
    norb, nelec = 3, (1, 1)
    hcore, eri = _complex_integrals(norb, seed=61)
    pair_a, pair_b = _non_product_pairs(norb, nelec)
    H = _gdb_hamiltonian(
        hcore, eri, norb, nelec, (pair_a, pair_b), precomputed_diag=precomputed_diag
    )
    assert H.gdb and H.selected
    assert H.na == pair_a.size and H.nb == 1

    expected = _pair_diag(H)
    if not precomputed_diag:
        out, n_missing = H._hdiag_cache(np.arange(H.na, dtype=np.int64))
        assert n_missing == H.na
        np.testing.assert_allclose(out, expected, atol=1e-12)
        out2, n_missing2 = H._hdiag_cache(np.arange(H.na, dtype=np.int64))
        assert n_missing2 == 0
        np.testing.assert_allclose(out2, expected, atol=1e-12)

    for i in range(H.na):
        assert H.flat_index(i, 0) == i
        assert H.unflatten(i) == (i, 0)
        assert H.diag(i) == pytest.approx(float(np.real(expected[i])), abs=1e-12)

    hf_a, hf_b = (1 << nelec[0]) - 1, (1 << nelec[1]) - 1
    hf_pos = int(np.flatnonzero((pair_a == hf_a) & (pair_b == hf_b))[0])
    keys, vals = H.hf_vector()
    np.testing.assert_array_equal(keys, [hf_pos])
    assert vals[0] == pytest.approx(1.0)

    dense = H.to_dense({0: 1.0, 1: 0.5})
    assert dense.shape == (H.na,)
    assert dense[0] == pytest.approx(1.0)
    assert dense[1] == pytest.approx(0.5)
    roundtrip = H.from_dense(dense)
    assert roundtrip[0] == pytest.approx(1.0)
    assert roundtrip[1] == pytest.approx(0.5)
