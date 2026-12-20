"""Complex128 parity tests for the C++ (pybind11) truncated-Davidson backend.

The C++ kernels are templated on the value type and dispatch on the numpy array
dtype, so the same Python functions serve ``float64`` and ``complex128``. Here
every complex result is pinned to the numba reference (and, for the subspace
builder, to the dense complex selected-CI operator), and the real path is
spot-checked alongside. The module skips cleanly when the extension is not
built, so CI stays green without the native toolchain.

Direct-kernel checks use a tight absolute tolerance rather than bit equality:
both backends reduce per-thread partial sums in a machine-dependent order. The
enumeration kernels are order-independent, so they must agree to round-off.
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import numpy as np
import pytest
from pyscf.fci import cistring

# Skip the whole module unless the compiled extension imports. importorskip
# reports the reason so `-rs` shows why it was skipped in CI.
cpp = pytest.importorskip(
    "sci_solvers.energy_solvers.truncated_davidson_solver.kernels_cpp_wrapper",
    reason="C++ kernel extension not built (run `uv sync` / `uv pip install -e .`)",
    exc_type=ImportError,
)
from sci_solvers.complex_ci_problem import build_selected_complex_ci_problem  # noqa: E402
from sci_solvers.energy_solvers.truncated_davidson_solver import numba_kernels as nb  # noqa: E402
from sci_solvers.energy_solvers.truncated_davidson_solver.calc_trunc_pcr import (  # noqa: E402
    SortedIntegralTables,
    calc_trunc_pcr,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.hamiltonian import (  # noqa: E402
    Hamiltonian,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.hash_table import EMPTY  # noqa: E402
from sci_solvers.energy_solvers.truncated_davidson_solver.subspace_hamiltonian import (  # noqa: E402
    SubspaceHamiltonianBuilder,
)
from sci_solvers.hamiltonian import HamiltonianData  # noqa: E402

ATOL = 1e-12

NORB = 4
NELEC = (2, 2)
# Strict product subsets of the full C(4,2)=6 strings per spin. Position 0 is
# the Hartree-Fock string (lowest bitmask) in both lists, so the default
# reference-determinant injection is a no-op and the builders run on exactly
# these strings.
_SEL_A_POS = [0, 1, 3]
_SEL_B_POS = [0, 2, 4, 5]


# ---------------------------------------------------------------------------
# Integrals and determinant helpers
# ---------------------------------------------------------------------------
def _complex_hermitian_integrals(norb: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Complex Hermitian ``hcore`` and a physically valid complex chemist ERI.

    The ERI is a sum of ``L (x) L`` outer products of complex Hermitian factors
    ``L``. That form satisfies both Hermitian symmetries the CI operator needs
    -- bra/ket exchange ``(pq|rs) == conj((qp|sr))`` and particle exchange
    ``(pq|rs) == (rs|pq)`` -- while keeping genuinely nonzero imaginary parts
    (``L (x) conj(L)`` would collapse to a real tensor). The real analogue uses
    real symmetric factors.
    """
    rng = np.random.default_rng(seed)
    hc = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
    hcore = hc + hc.conj().T
    eri = np.zeros((norb, norb, norb, norb), dtype=np.complex128)
    for _ in range(norb + 2):
        g = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
        L = g + g.conj().T
        eri += np.einsum("pq,rs->pqrs", L, L)
    return hcore, eri


def _real_integrals(norb: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Real symmetric ``hcore`` and a real ERI with full permutational symmetry."""
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((norb, norb))
    hcore = h + h.T
    eri = np.zeros((norb, norb, norb, norb))
    for _ in range(norb + 2):
        g = rng.standard_normal((norb, norb))
        L = g + g.T
        eri += np.einsum("pq,rs->pqrs", L, L)
    return hcore, eri


def _bits_to_occ_virt(bits: int, norb: int) -> tuple[np.ndarray, np.ndarray]:
    """(occ, virt) orbital-index arrays for a determinant bitstring."""
    occ = np.array([p for p in range(norb) if (bits >> p) & 1], dtype=np.int64)
    virt = np.array([p for p in range(norb) if not ((bits >> p) & 1)], dtype=np.int64)
    return occ, virt


def _random_compact_vector(
    dim: int,
    dtype: np.dtype,
    rng: np.random.Generator,
    support: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized compact (sorted idx, val) vector, optionally on a random support."""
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


def _spatial_hamiltonian(
    complex_values: bool, *, selected: bool, precomputed_diag: bool, seed: int = 17
) -> Hamiltonian:
    """4-orbital/(2,2) Hamiltonian, optionally restricted to a selected product space."""
    if complex_values:
        hcore, eri = _complex_hermitian_integrals(NORB, seed)
    else:
        hcore, eri = _real_integrals(NORB, seed)
    data = HamiltonianData(
        hcore=hcore,
        eri=eri,
        e_nuc=0.0,
        num_orbitals=NORB,
        num_elec_a=NELEC[0],
        num_elec_b=NELEC[1],
    )
    ci_strs = None
    if selected:
        strs_a = np.asarray(cistring.make_strings(range(NORB), NELEC[0]), dtype=np.int64)
        strs_b = np.asarray(cistring.make_strings(range(NORB), NELEC[1]), dtype=np.int64)
        ci_strs = (strs_a[_SEL_A_POS], strs_b[_SEL_B_POS])
    return Hamiltonian(data, precomputed_diag=precomputed_diag, ci_strs=ci_strs)


def _builders(H: Hamiltonian) -> tuple[SubspaceHamiltonianBuilder, SubspaceHamiltonianBuilder]:
    """Fresh numba and cpp builders over the same Hamiltonian."""
    b_nb = SubspaceHamiltonianBuilder(H, warmup_jit=False, backend="numba")
    b_cpp = SubspaceHamiltonianBuilder(H, warmup_jit=False, backend="cpp")
    return b_nb, b_cpp


# ---------------------------------------------------------------------------
# Enumeration kernels: cpp vs numba, real and complex
# ---------------------------------------------------------------------------
def _assert_tuple_allclose(cpp_out, nb_out, dtype: np.dtype) -> None:
    """Every array in the two returned tuples must match; value arrays keep `dtype`."""
    assert len(cpp_out) == len(nb_out)
    for c, n in zip(cpp_out, nb_out):
        c = np.asarray(c)
        n = np.asarray(n)
        assert c.shape == n.shape, f"shape {c.shape} != {n.shape}"
        if np.issubdtype(c.dtype, np.integer):
            assert c.dtype == n.dtype
            np.testing.assert_array_equal(c, n)
        else:
            assert c.dtype == np.dtype(dtype), f"cpp dtype {c.dtype} != {dtype}"
            assert n.dtype == np.dtype(dtype), f"numba dtype {n.dtype} != {dtype}"
            np.testing.assert_allclose(c, n, rtol=0, atol=ATOL)


@pytest.mark.parametrize("complex_values", [False, True], ids=["real", "complex"])
def test_singles_kernel_matches_numba(complex_values: bool):
    """singles_kernel: cpp == numba for both value dtypes."""
    norb = 6
    dtype = np.complex128 if complex_values else np.float64
    if complex_values:
        h1e, eri = _complex_hermitian_integrals(norb, seed=2)
    else:
        h1e, eri = _real_integrals(norb, seed=2)
    bits_a = 0b001011
    bits_b = 0b000101
    occ, virt = _bits_to_occ_virt(bits_a, norb)
    occ_other, _ = _bits_to_occ_virt(bits_b, norb)

    cpp_out = cpp.singles_kernel(occ, virt, occ_other, bits_a, h1e, eri)
    nb_out = nb.singles_kernel(occ, virt, occ_other, bits_a, h1e, eri)
    _assert_tuple_allclose(cpp_out, nb_out, np.dtype(dtype))
    if complex_values:
        assert np.max(np.abs(np.asarray(cpp_out[1]).imag)) > 1e-8


@pytest.mark.parametrize("complex_values", [False, True], ids=["real", "complex"])
def test_doubles_same_spin_kernel_matches_numba(complex_values: bool):
    """doubles_same_spin_kernel: cpp == numba for both value dtypes."""
    norb = 7
    dtype = np.complex128 if complex_values else np.float64
    if complex_values:
        _, eri = _complex_hermitian_integrals(norb, seed=3)
    else:
        _, eri = _real_integrals(norb, seed=3)
    bits0 = 0b0010110
    occ, virt = _bits_to_occ_virt(bits0, norb)

    cpp_out = cpp.doubles_same_spin_kernel(occ, virt, bits0, eri)
    nb_out = nb.doubles_same_spin_kernel(occ, virt, bits0, eri)
    _assert_tuple_allclose(cpp_out, nb_out, np.dtype(dtype))
    if complex_values:
        assert np.max(np.abs(np.asarray(cpp_out[1]).imag)) > 1e-8


@pytest.mark.parametrize("complex_values", [False, True], ids=["real", "complex"])
def test_doubles_cross_spin_kernel_matches_numba(complex_values: bool):
    """doubles_cross_spin_kernel: cpp == numba for both value dtypes."""
    norb = 6
    dtype = np.complex128 if complex_values else np.float64
    if complex_values:
        _, eri = _complex_hermitian_integrals(norb, seed=4)
    else:
        _, eri = _real_integrals(norb, seed=4)
    bits_a0 = 0b001011
    bits_b0 = 0b010010
    occ_a, virt_a = _bits_to_occ_virt(bits_a0, norb)
    occ_b, virt_b = _bits_to_occ_virt(bits_b0, norb)

    cpp_out = cpp.doubles_cross_spin_kernel(occ_a, virt_a, occ_b, virt_b, bits_a0, bits_b0, eri)
    nb_out = nb.doubles_cross_spin_kernel(occ_a, virt_a, occ_b, virt_b, bits_a0, bits_b0, eri)
    _assert_tuple_allclose(cpp_out, nb_out, np.dtype(dtype))
    if complex_values:
        assert np.max(np.abs(np.asarray(cpp_out[2]).imag)) > 1e-8


# ---------------------------------------------------------------------------
# Fused kernels: cpp vs numba, real and complex
# ---------------------------------------------------------------------------
def _add_basis(
    backend: str,
    builder: SubspaceHamiltonianBuilder,
    vector: tuple[np.ndarray, np.ndarray],
    n_new: int,
    use_dense_hdiag: bool,
    hdiag,
    hdiag1,
    jdiag,
    kdiag,
    *,
    use_dense_addr: bool = True,
) -> np.ndarray:
    """Call one backend's add_basis_vector_fused and return the filled column."""
    new_idx, new_val = vector
    col = np.zeros(n_new + 1, dtype=builder.value_dtype)
    if backend == "numba":
        nb.add_basis_vector_fused(
            new_idx,
            new_val,
            np.int64(n_new),
            builder.registry,
            builder.norb,
            np.int64(builder.H.nb),
            builder.nelec_a,
            builder.nelec_b,
            builder._bits_a,
            builder._bits_b,
            builder._addr_table_a,
            builder._addr_table_b,
            inner_template=builder._inner_template,
            h1e=builder.h1e,
            eri=builder.eri,
            use_dense_hdiag=use_dense_hdiag,
            hdiag=hdiag,
            hdiag1=hdiag1,
            jdiag=jdiag,
            kdiag=kdiag,
            col=col,
        )
    else:
        cpp.add_basis_vector_fused(
            new_idx,
            new_val,
            n_new,
            builder.registry,
            builder.norb,
            builder.H.nb,
            builder.nelec_a,
            builder.nelec_b,
            builder._bits_a,
            builder._bits_b,
            builder._addr_table_a,
            builder._addr_table_b,
            use_dense_addr,
            builder.h1e,
            builder.eri,
            use_dense_hdiag,
            hdiag,
            hdiag1,
            jdiag,
            kdiag,
            col,
        )
    return col


@pytest.mark.parametrize("dtype", [np.float64, np.complex128], ids=["real", "complex"])
@pytest.mark.parametrize("precomputed_diag", [False, True], ids=["otf_diag", "dense_diag"])
@pytest.mark.parametrize("cpp_use_dense_addr", [True, False], ids=["dense_addr", "map_addr"])
def test_add_basis_vector_fused_matches_numba(
    dtype: np.dtype, precomputed_diag: bool, cpp_use_dense_addr: bool
):
    """The H-column kernel matches numba, including the conjugate-linear bra.

    Two vectors are registered on each backend: the second column then holds
    ``<b_0|H|b_1>`` off-diagonal (genuinely complex for complex integrals and
    coefficients) next to the real expectation ``<b_1|H|b_1>``.
    """
    dtype = np.dtype(dtype)
    H = _spatial_hamiltonian(
        np.issubdtype(dtype, np.complexfloating),
        selected=True,
        precomputed_diag=precomputed_diag,
    )
    b_nb, b_cpp = _builders(H)
    if not cpp_use_dense_addr:
        # norb <= 24 builders use the dense bitmask table at runtime; the map
        # path is exercised directly by passing use_dense_addr=False.
        cpp.build_addr_maps(b_cpp.registry, H.strs_a, H.strs_b)

    use_dense, hdiag, hdiag1, jdiag, kdiag = H.diag_inputs()
    rng = np.random.default_rng(123)
    dim = H.na * H.nb
    v0 = _random_compact_vector(dim, dtype, rng, support=dim // 2)
    v1 = _random_compact_vector(dim, dtype, rng, support=dim // 2)

    cols = {}
    for backend, builder in (("numba", b_nb), ("cpp", b_cpp)):
        _add_basis(
            backend,
            builder,
            v0,
            0,
            use_dense,
            hdiag,
            hdiag1,
            jdiag,
            kdiag,
            use_dense_addr=cpp_use_dense_addr,
        )
        cols[backend] = _add_basis(
            backend,
            builder,
            v1,
            1,
            use_dense,
            hdiag,
            hdiag1,
            jdiag,
            kdiag,
            use_dense_addr=cpp_use_dense_addr,
        )

    assert cols["cpp"].dtype == dtype
    np.testing.assert_allclose(cols["cpp"], cols["numba"], rtol=0, atol=ATOL)
    if np.issubdtype(dtype, np.complexfloating):
        # b_1 is registered against b_0, so col[0] carries a complex matrix
        # element; a dropped conjugate or imaginary part would zero/misalign it.
        assert abs(cols["cpp"][0].imag) > 1e-8
        # The diagonal expectation is real up to round-off.
        assert abs(cols["cpp"][1].imag) < 1e-10


def _run_pcr(
    backend: str,
    builder: SubspaceHamiltonianBuilder,
    tables: SortedIntegralTables,
    psi: tuple[np.ndarray, np.ndarray],
    *,
    E: float = 0.0,
    delta: float = 1e-12,
    use_dense_addr: bool = True,
):
    """Call one backend's calc_trunc_pcr_fused with the builder's setup."""
    psi_keys, psi_vals = psi
    same_a, same_b, same_v, cross_a, cross_b, cross_v = tables._flat
    use_dense, hdiag, hdiag1, jdiag, kdiag = builder.H.diag_inputs()
    kwargs = dict(
        psi_keys=psi_keys,
        psi_vals=psi_vals,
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
        delta=np.float64(delta),
    )
    if backend == "numba":
        return nb.calc_trunc_pcr_fused(**kwargs)
    return cpp.calc_trunc_pcr_fused(
        **kwargs,
        use_dense_addr=use_dense_addr,
        registry=builder.registry,
    )


def _as_dense_map(result) -> tuple[np.ndarray, np.ndarray]:
    """Drop EMPTY holes from a hash-table result and sort by key."""
    keys, vals = (np.asarray(a) for a in result)
    mask = keys != EMPTY
    order = np.argsort(keys[mask])
    return keys[mask][order], vals[mask][order]


def _assert_pcr_maps_equal(cpp_out, nb_out, dtype: np.dtype) -> None:
    """Both backends produce the same (key -> coefficient) residual map."""
    c_keys, c_vals = _as_dense_map(cpp_out)
    n_keys, n_vals = _as_dense_map(nb_out)
    assert c_vals.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(c_keys, n_keys)
    np.testing.assert_allclose(c_vals, n_vals, rtol=0, atol=1e-10)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128], ids=["real", "complex"])
@pytest.mark.parametrize("precomputed_diag", [False, True], ids=["otf_diag", "dense_diag"])
@pytest.mark.parametrize("cpp_use_dense_addr", [True, False], ids=["dense_addr", "map_addr"])
def test_calc_trunc_pcr_fused_matches_numba(
    dtype: np.dtype, precomputed_diag: bool, cpp_use_dense_addr: bool
):
    """The truncated-PCR residual kernel matches numba for both value dtypes."""
    dtype = np.dtype(dtype)
    H = _spatial_hamiltonian(
        np.issubdtype(dtype, np.complexfloating),
        selected=True,
        precomputed_diag=precomputed_diag,
    )
    b_nb, b_cpp = _builders(H)
    if not cpp_use_dense_addr:
        cpp.build_addr_maps(b_cpp.registry, H.strs_a, H.strs_b)

    tables = SortedIntegralTables(H.eri, H.norb, nelec=H.nelec)
    rng = np.random.default_rng(321)
    psi = _random_compact_vector(H.na * H.nb, dtype, rng, support=H.na * H.nb)

    out_nb = _run_pcr("numba", b_nb, tables, psi)
    out_cpp = _run_pcr("cpp", b_cpp, tables, psi, use_dense_addr=cpp_use_dense_addr)
    _assert_pcr_maps_equal(out_cpp, out_nb, dtype)
    if np.issubdtype(dtype, np.complexfloating):
        _, c_vals = _as_dense_map(out_cpp)
        assert np.max(np.abs(c_vals.imag)) > 1e-8


def test_calc_trunc_pcr_entry_point_complex_cpp():
    """The shared ``calc_trunc_pcr`` driver (the in-loop call path) works on cpp."""
    H = _spatial_hamiltonian(True, selected=True, precomputed_diag=False)
    b_nb, b_cpp = _builders(H)
    tables = SortedIntegralTables(H.eri, H.norb, nelec=H.nelec)
    rng = np.random.default_rng(654)
    psi = _random_compact_vector(H.na * H.nb, np.complex128, rng)

    out_nb = calc_trunc_pcr(b_nb, tables, psi, 0.0, 1e-12)
    out_cpp = calc_trunc_pcr(b_cpp, tables, psi, 0.0, 1e-12)
    _assert_pcr_maps_equal(out_cpp, out_nb, np.dtype(np.complex128))


# ---------------------------------------------------------------------------
# Subspace builder: cpp vs numba vs the dense complex selected-CI operator
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("precomputed_diag", [False, True], ids=["otf_diag", "dense_diag"])
def test_builder_complex_matches_numba_and_dense_oracle(precomputed_diag: bool):
    """Complex Hmat/Smat match numba and ``B^H H_dense B`` on a selected space."""
    H = _spatial_hamiltonian(True, selected=True, precomputed_diag=precomputed_diag)
    b_nb, b_cpp = _builders(H)

    rng = np.random.default_rng(77)
    dim = H.na * H.nb
    dense_cols = []
    for _ in range(3):
        vals = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
        vals /= np.linalg.norm(vals)
        vec = (np.arange(dim, dtype=np.int64), vals.astype(np.complex128))
        b_nb.add_basis_vector(vec)
        b_cpp.add_basis_vector(vec)
        dense_cols.append(vals)

    assert b_cpp.Hmat.dtype == np.complex128
    assert b_cpp.Smat.dtype == np.complex128
    np.testing.assert_allclose(b_cpp.Hmat, b_nb.Hmat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b_cpp.Smat, b_nb.Smat, rtol=0, atol=1e-12)

    problem = build_selected_complex_ci_problem(
        H.strs_a, H.strs_b, H.data.hcore, H.data.eri, H.norb, H.nelec
    )
    H_dense = problem.sparse().toarray()
    basis = np.column_stack(dense_cols)
    np.testing.assert_allclose(b_cpp.Hmat, basis.conj().T @ H_dense @ basis, atol=1e-10)
    np.testing.assert_allclose(b_cpp.Smat, basis.conj().T @ basis, atol=1e-10)
    # Incremental Hermitian updates: H[n, i] = conj(H[i, n]).
    np.testing.assert_allclose(b_cpp.Hmat, b_cpp.Hmat.conj().T, atol=1e-12)


def test_builder_spinless_embedding_matches_numba():
    """The complex ``(N, 0)`` flat-spinless embedding matches numba.

    This path has ``nelec_b == 0`` and ``nb == 1``; its sorted integral tables
    legitimately carry a zero-width cross-spin block, which the kernels must
    handle without mis-striding the table rows.
    """
    norb = 4
    nelec = (3, 0)
    hcore, eri = _complex_hermitian_integrals(norb, seed=29)
    data = HamiltonianData(
        hcore=hcore,
        eri=eri,
        e_nuc=0.0,
        num_orbitals=norb,
        num_elec_a=nelec[0],
        num_elec_b=nelec[1],
    )
    strs = np.asarray(cistring.make_strings(range(norb), nelec[0]), dtype=np.int64)
    H = Hamiltonian(data, precomputed_diag=False, ci_strs=(strs, np.zeros(1, dtype=np.int64)))
    assert H.nelec_b == 0 and H.nb == 1

    b_nb, b_cpp = _builders(H)
    rng = np.random.default_rng(91)
    dim = H.na * H.nb
    for _ in range(2):
        vec = _random_compact_vector(dim, np.complex128, rng)
        b_nb.add_basis_vector(vec)
        b_cpp.add_basis_vector(vec)

    np.testing.assert_allclose(b_cpp.Hmat, b_nb.Hmat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b_cpp.Smat, b_nb.Smat, rtol=0, atol=1e-12)

    # PCR on the same embedding: the skip-unused-tables path leaves the
    # cross-spin block zero-width.
    tables = SortedIntegralTables(H.eri, H.norb, nelec=H.nelec)
    cross_a = tables._flat[3]
    assert cross_a.shape == (norb, norb, 0)

    psi = _random_compact_vector(dim, np.complex128, rng)
    out_nb = _run_pcr("numba", b_nb, tables, psi)
    out_cpp = _run_pcr("cpp", b_cpp, tables, psi)
    _assert_pcr_maps_equal(out_cpp, out_nb, np.dtype(np.complex128))
