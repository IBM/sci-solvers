"""Tests for complex Hermitian support in the truncated Davidson solver.

The real spatial path is covered by ``test_truncated_davidson.py`` and the
general-algebra suite; here we exercise the complex Hermitian ``(n_a, n_b)``
path end to end through :class:`TruncatedDavidsonSolver`:

* energies against the dense complex selected-CI operator
  (:func:`build_selected_complex_ci_problem`) on the full canonical product
  basis and on an arbitrary selected product subset, with ``nroots`` 1 and 3,
  and with the diagonal computed up front and on the fly;
* result packing: complex128 amplitudes over the active support, Hermitian
  1-RDM with the correct trace, a populated 2-RDM whose energy reproduces the
  reported Ritz energy, real occupancies, ascending roots;
* capability gating (``is_complex_capable`` and the real-only C++ backend);
* a real-integrals regression check against the existing real dense oracle;
* the factory entry point on a complex selected batch.

Truncation is disabled (``delta_max=0, delta_min=0``) so the subspace
eigenproblem is solved exactly on these tiny spaces.
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import numpy as np
import pytest
from pyscf.fci import cistring

from sci_solvers.complex_ci_problem import build_selected_complex_ci_problem
from sci_solvers.complex_rdm import energy_from_rdm
from sci_solvers.eigen_problem import EigenProblem
from sci_solvers.energy_solvers.factory import create_solver, is_complex_capable
from sci_solvers.energy_solvers.truncated_davidson_solver import TruncatedDavidsonSolver

NORB = 4
NELEC = (2, 2)
ATOL_ENERGY = 1e-6

# No-truncation recipe: keep every PCR residual element (delta = 0) and give the
# Davidson loop a generous iteration budget, so the returned roots are the exact
# lowest eigenpairs of the selected-CI operator.
NO_TRUNCATION = {"delta_max": 0.0, "delta_min": 0.0, "max_cycle": 1000, "eps": 1e-9}

# A strict product subset of the full C(4,2)=6 strings per spin. Position 0 is the
# Hartree-Fock string (lowest bitmask) in both lists, so the solver's default
# reference-determinant injection is a no-op and the dense oracle below spans
# exactly the space the solver runs on.
SEL_A_POS = [0, 1, 3]
SEL_B_POS = [0, 2, 4, 5]


def _random_complex_hermitian_integrals(norb: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Complex ``hcore`` and a physically valid complex chemist-order ERI.

    The ERI is built as ``(pq|rs) = sum_P L[P,p,q] * conj(L[P,r,s])`` from a
    random complex factor ``L[P]`` that is itself Hermitian in ``(p, q)``. This
    gives the bra/ket exchange symmetry ``(pq|rs) == conj((qp|sr))``; the final
    ``(pq)<->(rs)`` symmetrization adds the particle-exchange symmetry
    ``(pq|rs) == (rs|pq)``, so the CI operator is Hermitian.
    """
    rng = np.random.default_rng(seed)
    hc = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
    hcore = hc + hc.conj().T
    naux = norb + 2
    eri = np.zeros((norb, norb, norb, norb), dtype=np.complex128)
    for _ in range(naux):
        g = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
        L = g + g.conj().T
        eri += np.einsum("pq,rs->pqrs", L, L.conj())
    eri = 0.5 * (eri + np.transpose(eri, (2, 3, 0, 1)))
    return hcore, eri


def _real_ci_integrals(norb: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Real symmetric ``hcore`` and a real ERI with full permutational symmetry."""
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((norb, norb))
    hcore = h + h.T
    naux = norb + 2
    eri = np.zeros((norb, norb, norb, norb))
    for _ in range(naux):
        g = rng.standard_normal((norb, norb))
        L = g + g.T
        eri += np.einsum("pq,rs->pqrs", L, L)
    return hcore, eri


def _full_strings(norb: int, nelec: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Full-CAS ascending alpha/beta CI-string bitmasks."""
    strs_a = np.asarray(cistring.make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(cistring.make_strings(range(norb), nelec[1]), dtype=np.int64)
    return strs_a, strs_b


def _dense_spectrum(
    strs_a: np.ndarray, strs_b: np.ndarray, hcore: np.ndarray, eri: np.ndarray
) -> np.ndarray:
    """Ascending eigenvalues of the dense complex selected-CI operator on the product basis."""
    problem = build_selected_complex_ci_problem(strs_a, strs_b, hcore, eri, NORB, NELEC)
    return np.linalg.eigvalsh(problem.sparse().toarray())


def _solve(
    strs_a: np.ndarray,
    strs_b: np.ndarray,
    hcore: np.ndarray,
    eri: np.ndarray,
    *,
    nroots: int,
    precomputed_diag: bool | None = None,
    backend: str = "numba",
    **call_kwargs: bool,
) -> list:
    """Run the no-truncation solve and return its roots (``SCIResult`` objects)."""
    solver = TruncatedDavidsonSolver(
        symmetrize_spin=False,
        nroots=nroots,
        precomputed_diag=precomputed_diag,
        backend=backend,
        **NO_TRUNCATION,
    )
    return solver.sci_solver_callable_eigen_states(
        [(strs_a, strs_b)], hcore, eri, NORB, NELEC, **call_kwargs
    )[0].states


def _energies(states: list) -> np.ndarray:
    """Ritz energies of the given roots as a real array."""
    return np.array([state.energy for state in states], dtype=np.float64)


# ---------------------------------------------------------------------------
# energies against the dense complex oracle
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("nroots", [1, 3])
@pytest.mark.parametrize("precomputed_diag", [False, True])
def test_complex_full_space_energies_match_dense_oracle(
    nroots: int, precomputed_diag: bool
) -> None:
    """On the full product basis the complex path returns the dense lowest roots."""
    hcore, eri = _random_complex_hermitian_integrals(NORB, seed=21)
    strs_a, strs_b = _full_strings(NORB, NELEC)
    ref = _dense_spectrum(strs_a, strs_b, hcore, eri)[:nroots]

    states = _solve(strs_a, strs_b, hcore, eri, nroots=nroots, precomputed_diag=precomputed_diag)

    assert len(states) == nroots
    energies = _energies(states)
    assert np.all(np.diff(energies) >= 0.0), "root energies are not ascending"
    np.testing.assert_allclose(energies, ref, atol=ATOL_ENERGY)
    # The complex path is auto-detected from the integrals (no dtype opt-in), and
    # the Ritz vectors keep their complex dtype with genuinely nonzero imaginary
    # parts -- the imaginary components were not dropped.
    for state in states:
        amps = state.sci_state.amplitudes
        assert amps.dtype == np.complex128
        assert np.max(np.abs(amps.imag)) > 1e-8


@pytest.mark.parametrize("nroots", [1, 3])
@pytest.mark.parametrize("precomputed_diag", [False, True])
def test_complex_selected_subspace_energies_match_projected_oracle(
    nroots: int, precomputed_diag: bool
) -> None:
    """On a strict selected product subset the complex path matches the dense oracle."""
    hcore, eri = _random_complex_hermitian_integrals(NORB, seed=22)
    strs_a, strs_b = _full_strings(NORB, NELEC)
    sel_a, sel_b = strs_a[SEL_A_POS], strs_b[SEL_B_POS]
    # The HF determinant is in the selected space, so the default injection is a
    # no-op and the oracle space is exactly the solved space.
    hf = (1 << NELEC[0]) - 1
    assert sel_a[0] == hf and sel_b[0] == hf
    ref = _dense_spectrum(sel_a, sel_b, hcore, eri)[:nroots]

    states = _solve(sel_a, sel_b, hcore, eri, nroots=nroots, precomputed_diag=precomputed_diag)

    assert len(states) == nroots
    energies = _energies(states)
    assert np.all(np.diff(energies) >= 0.0), "root energies are not ascending"
    np.testing.assert_allclose(energies, ref, atol=ATOL_ENERGY)
    for state in states:
        assert state.sci_state.amplitudes.dtype == np.complex128


# ---------------------------------------------------------------------------
# result packing and RDMs
# ---------------------------------------------------------------------------
def test_complex_result_packing_and_rdms() -> None:
    """Complex roots carry complex amplitudes, a Hermitian 1-RDM and a consistent 2-RDM."""
    hcore, eri = _random_complex_hermitian_integrals(NORB, seed=41)
    strs_a, strs_b = _full_strings(NORB, NELEC)
    ref = _dense_spectrum(strs_a, strs_b, hcore, eri)[:2]

    states = _solve(
        strs_a,
        strs_b,
        hcore,
        eri,
        nroots=2,
        precomputed_diag=True,
        compute_rdm1=True,
        compute_rdm2=True,
    )

    np.testing.assert_allclose(_energies(states), ref, atol=ATOL_ENERGY)
    for state in states:
        sci_state = state.sci_state
        amps = sci_state.amplitudes
        assert amps.dtype == np.complex128
        # Amplitudes live on the active support, one row/column per active string.
        assert amps.shape == (len(sci_state.ci_strs_a), len(sci_state.ci_strs_b))
        assert len(sci_state.ci_strs_a) <= len(strs_a)
        assert len(sci_state.ci_strs_b) <= len(strs_b)

        assert state.rdm1 is not None
        np.testing.assert_allclose(state.rdm1, state.rdm1.conj().T, atol=1e-8)
        assert np.isclose(state.rdm1.trace().real, sum(NELEC), atol=1e-8)

        assert state.rdm2 is not None
        assert state.rdm2.shape == (NORB,) * 4
        e_from_rdm = energy_from_rdm(state.rdm1, state.rdm2, hcore, eri)
        assert abs(e_from_rdm.imag) < 1e-8
        assert np.isclose(state.energy, e_from_rdm.real, atol=1e-8)

        assert state.orbital_occupancies is not None
        assert len(state.orbital_occupancies) == 2
        for occ in state.orbital_occupancies:
            occ = np.asarray(occ)
            assert not np.iscomplexobj(occ), "orbital occupancies must be real"
            assert occ.shape == (NORB,)
        total_occ = sum(np.asarray(occ).sum() for occ in state.orbital_occupancies)
        assert np.isclose(total_occ, sum(NELEC), atol=1e-8)


# ---------------------------------------------------------------------------
# capability flags and gating
# ---------------------------------------------------------------------------
def test_complex_capability_flag() -> None:
    """The factory advertises the truncated Davidson solver as complex-capable."""
    assert is_complex_capable("truncated_davidson") is True


def test_complex_cpp_backend_matches_dense_oracle() -> None:
    """Complex integrals solve through the C++ kernels and match the dense oracle."""
    pytest.importorskip(
        "sci_solvers.energy_solvers.truncated_davidson_solver.kernels_cpp_wrapper",
        exc_type=ImportError,
    )
    hcore, eri = _random_complex_hermitian_integrals(NORB, seed=31)
    strs_a, strs_b = _full_strings(NORB, NELEC)
    ref = _dense_spectrum(strs_a, strs_b, hcore, eri)[:2]

    states = _solve(strs_a, strs_b, hcore, eri, nroots=2, backend="cpp")

    np.testing.assert_allclose(_energies(states), ref, atol=ATOL_ENERGY)
    assert np.iscomplexobj(states[0].sci_state.amplitudes)


# ---------------------------------------------------------------------------
# real path regression
# ---------------------------------------------------------------------------
def test_real_path_matches_real_dense_oracle() -> None:
    """Real integrals still match the existing real dense oracle and stay float64."""
    hcore, eri = _real_ci_integrals(NORB, seed=202)
    strs_a, strs_b = _full_strings(NORB, NELEC)
    problem = EigenProblem(strs_a, strs_b, hcore, eri, NORB, NELEC)
    ref = np.linalg.eigvalsh(problem.sparse().toarray())[:3]

    states = _solve(strs_a, strs_b, hcore, eri, nroots=3)

    np.testing.assert_allclose(_energies(states), ref, atol=ATOL_ENERGY)
    for state in states:
        amps = state.sci_state.amplitudes
        assert amps.dtype == np.float64
        assert not np.iscomplexobj(amps)


# ---------------------------------------------------------------------------
# factory entry point
# ---------------------------------------------------------------------------
def test_factory_complex_selected_batch_end_to_end() -> None:
    """``create_solver`` drives a complex selected batch end to end."""
    hcore, eri = _random_complex_hermitian_integrals(NORB, seed=51)
    strs_a, strs_b = _full_strings(NORB, NELEC)
    sel_a, sel_b = strs_a[SEL_A_POS], strs_b[SEL_B_POS]
    ref = _dense_spectrum(sel_a, sel_b, hcore, eri)[0]

    solver = create_solver("truncated_davidson", symmetrize_spin=False, nroots=1, **NO_TRUNCATION)
    result = solver.sci_solver_callable([(sel_a, sel_b)], hcore, eri, NORB, NELEC)[0]

    assert np.isclose(result.energy, ref, atol=ATOL_ENERGY)
    assert result.sci_state.amplitudes.dtype == np.complex128
