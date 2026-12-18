"""Tests for the truncated Davidson flat spinless and collinear paths.

A scalar ``nelec`` on :class:`TruncatedDavidsonSolver` is the genuinely spinless
(spinor / GHF / SOC) request: one flat block of ``nmo`` spin-orbitals with only a
total particle number ``N``, complex Hermitian integrals, and a flat determinant
list. The oracle is the independent spinless selected-CI operator from
:mod:`sci_solvers.spinless_ci_problem`; the spatial complex oracle is
:func:`~sci_solvers.complex_ci_problem.build_selected_complex_ci_problem`.

The collinear case is not separate physics: a spin-conserving Hamiltonian in a
``[up|down]`` block spin-orbital layout is exactly a spatial ``(n_up, n_down)``
product problem, so the flat spinless solver must reproduce the spatial solver.
That equivalence is pinned twice -- first the dense operators on the two bases,
then the two end-to-end solves -- so a regression in either the integral
mapping or the flat path is localized.
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import numpy as np
import pytest
import torch
from pyscf.fci.cistring import make_strings
from test_spinless_complex_ci import (
    _canonical_strings,
    _random_complex_hermitian_spinorbital_integrals,
)

from sci_solvers.complex_ci_problem import build_selected_complex_ci_problem
from sci_solvers.energy_solvers.factory import is_complex_capable, supports_spinless
from sci_solvers.energy_solvers.truncated_davidson_solver import TruncatedDavidsonSolver
from sci_solvers.spinless_ci_problem import (
    SpinlessSCIState,
    build_spinless_complex_ci_problem,
)


def _spinless_dense(hcore, eri, n_particles, strs):
    """Dense spinless CI operator over ``strs`` from the independent oracle."""
    return build_spinless_complex_ci_problem(hcore, eri, n_particles, strs).sparse().toarray()


def _hcore_so(hcore, n_half):
    """``[up|down]`` block extension of a spatial ``hcore``: same-half entries only."""
    nmo = 2 * n_half
    out = np.zeros((nmo, nmo), dtype=np.complex128)
    out[:n_half, :n_half] = hcore
    out[n_half:, n_half:] = hcore
    return out


def _eri_so(eri, n_half):
    """``[up|down]`` block extension of a spatial ``eri``.

    Chemist convention: a nonzero entry needs *both* the bra pair and the ket pair
    to be same-spin (so the operator conserves ``S_z``). The four populated
    ``(up, up, up, up)``-style blocks are the spatial ERI.
    """
    nmo = 2 * n_half
    out = np.zeros((nmo,) * 4, dtype=np.complex128)
    out[:n_half, :n_half, :n_half, :n_half] = eri
    out[:n_half, :n_half, n_half:, n_half:] = eri
    out[n_half:, n_half:, :n_half, :n_half] = eri
    out[n_half:, n_half:, n_half:, n_half:] = eri
    return out


def _collinear_flat_problem(n_half, n_up, n_down, seed=0):
    """Build the ``[up|down]`` flat spin-orbital image of a spatial product problem.

    Returns ``(hcore, eri, hcore_so, eri_so, strs_a, strs_b, flat_strs)``: the
    spatial ``(n_half, n_half)`` integrals, their ``nmo = 2*n_half`` spin-conserving
    extension (spin-orbital ``p`` and ``p + n_half`` are the up/down copies of
    spatial orbital ``p``), the spatial canonical strings, and the flat
    ``a | (b << n_half)`` determinant list.
    """
    hcore, eri = _random_complex_hermitian_spinorbital_integrals(n_half, seed)
    strs_a = np.asarray(make_strings(range(n_half), n_up), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(n_half), n_down), dtype=np.int64)
    flat = np.array(
        sorted(int(a) | (int(b) << n_half) for a in strs_a for b in strs_b),
        dtype=np.int64,
    )
    return hcore, eri, _hcore_so(hcore, n_half), _eri_so(eri, n_half), strs_a, strs_b, flat


def _flat_to_spatial_order(flat_strs, strs_a, strs_b, n_half):
    """Index map taking flat ``[up|down]`` order to the spatial alpha-major order.

    The spatial dense operator uses ``ia * len(strs_b) + ib``; the flat list is in
    integer order of ``a | (b << n_half)``, which sorts on ``b`` first. The map is
    a permutation, so ``H_spatial[perm][:, perm]`` is the flat operator.
    """
    pos_a = {int(s): i for i, s in enumerate(strs_a)}
    pos_b = {int(s): i for i, s in enumerate(strs_b)}
    mask = (1 << n_half) - 1
    return np.array(
        [pos_a[int(d) & mask] * len(strs_b) + pos_b[int(d) >> n_half] for d in flat_strs],
        dtype=np.int64,
    )


def _solve_energies(solver, batches, hcore, eri, norb, nelec):
    """Run one ``sci_solver_callable_eigen_states`` call and return ascending energies."""
    states = solver.sci_solver_callable_eigen_states(
        batches, hcore, eri, norb, nelec, compute_rdm1=False, compute_rdm2=False
    )[0].states
    return np.array([state.energy for state in states])


def _spinless_solver(nroots, **kwargs):
    """A tightly converged truncated Davidson solver for the flat spinless path."""
    options = dict(
        symmetrize_spin=False,
        nroots=nroots,
        eps=1e-8,
        tol_residual=1e-8,
        max_cycle=300,
    )
    options.update(kwargs)
    return TruncatedDavidsonSolver(**options)


# ---------------------------------------------------------------------------
# genuinely spinless: canonical and selected spaces
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("nroots", [1, 2, 3])
def test_spinless_full_canonical_matches_dense_oracle(nroots):
    """The lowest roots on the full canonical flat space match the spinless oracle.

    A genuinely spinless operator has no ``(n_alpha, n_beta)`` factorization; the
    scalar ``nelec=N`` request must diagonalize it on the flat canonical list and
    return the same lowest ``nroots`` eigenvalues as the independent dense
    spinless operator.
    """
    nmo, n_particles = 6, 3
    hcore, eri = _random_complex_hermitian_spinorbital_integrals(nmo, seed=1)
    strs = _canonical_strings(nmo, n_particles)
    ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore, eri, n_particles, strs)))[:nroots]

    got = _solve_energies(_spinless_solver(nroots), [strs], hcore, eri, nmo, n_particles)

    assert got.shape == (nroots,)
    np.testing.assert_allclose(got, ref, atol=1e-7)


def test_spinless_cpp_backend_matches_dense_oracle():
    """The C++ kernels solve the complex spinless embedding like the dense oracle."""
    pytest.importorskip(
        "sci_solvers.energy_solvers.truncated_davidson_solver.kernels_cpp_wrapper",
        exc_type=ImportError,
    )
    nmo, n_particles, nroots = 6, 3, 2
    hcore, eri = _random_complex_hermitian_spinorbital_integrals(nmo, seed=30)
    strs = _canonical_strings(nmo, n_particles)
    ref = np.linalg.eigvalsh(_spinless_dense(hcore, eri, n_particles, strs))[:nroots]

    solver = _spinless_solver(nroots, backend="cpp")
    got = _solve_energies(solver, [strs], hcore, eri, nmo, n_particles)

    np.testing.assert_allclose(got, ref, atol=1e-6)


@pytest.mark.parametrize("nroots", [2, 3])
def test_spinless_selected_subset_matches_dense_oracle(nroots):
    """A selected subset (strict, not canonical) matches the projected oracle.

    The subset is taken from the canonical list including the HF determinant, so
    the wrapper's reference injection is a no-op and the solved space is exactly
    the requested subset.
    """
    nmo, n_particles = 6, 3
    hcore, eri = _random_complex_hermitian_spinorbital_integrals(nmo, seed=8)
    canonical = [int(s) for s in _canonical_strings(nmo, n_particles)]
    strs = np.array([canonical[i] for i in (0, 2, 5, 7, 11, 15, 18)], dtype=np.int64)
    assert (1 << n_particles) - 1 in strs.tolist()  # HF present: no injection
    assert len(strs) < len(canonical)
    ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore, eri, n_particles, strs)))[:nroots]

    got = _solve_energies(_spinless_solver(nroots), [strs], hcore, eri, nmo, n_particles)

    np.testing.assert_allclose(got, ref, atol=1e-7)


def test_spinless_selected_subset_is_used_verbatim():
    """A selected subset missing HF is solved exactly as given -- no injection.

    The flat spinless path has no alpha/beta reference determinant to inject, so
    the batch is used verbatim and ``add_reference_determinant`` has no effect.
    The oracle is the dense spinless operator on the requested subset alone; the
    old injection behaviour would solve a larger space with a different ground
    energy.
    """
    nmo, n_particles = 6, 3
    hcore, eri = _random_complex_hermitian_spinorbital_integrals(nmo, seed=9)
    canonical = [int(s) for s in _canonical_strings(nmo, n_particles)]
    strs = np.array([canonical[i] for i in (1, 3, 5, 9)], dtype=np.int64)
    hf = (1 << n_particles) - 1
    assert hf not in strs.tolist()
    ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore, eri, n_particles, strs)))[0]

    # Discriminating check: injecting HF would change the ground energy.
    augmented = np.array(sorted(set(strs.tolist()) | {hf}), dtype=np.int64)
    injected_ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore, eri, n_particles, augmented)))[
        0
    ]
    assert not np.isclose(ref, injected_ref, atol=1e-3)

    energies = []
    for add_reference in (True, False):
        state = (
            _spinless_solver(1, add_reference_determinant=add_reference)
            .sci_solver_callable_eigen_states(
                [strs], hcore, eri, nmo, n_particles, compute_rdm1=False, compute_rdm2=False
            )[0]
            .states[0]
        )
        energies.append(state.energy)
        # No injected determinant (HF or otherwise) appears in the active support.
        assert hf not in state.sci_state.ci_strs.tolist()
        assert np.all(np.isin(state.sci_state.ci_strs, strs))
        assert state.sci_state.amplitudes.shape == (len(state.sci_state.ci_strs),)
    np.testing.assert_allclose(energies, [ref, ref], atol=1e-7)


# ---------------------------------------------------------------------------
# result packing: SpinlessSCIState, occupancies, RDMs, energy from RDMs
# ---------------------------------------------------------------------------
def test_spinless_result_packing_and_rdm_energy():
    """The spinless result carries a flat state and RDMs that rebuild its energy.

    Checks the wrapper contract root by root: one flat complex amplitude vector
    over its active strings, ``(N, 0)`` embedding labels, one real occupancy
    vector, a Hermitian 1-RDM with trace ``N``, a 2-RDM whose energy contraction
    equals the reported Ritz value, and ascending real energies.
    """
    nmo, n_particles, nroots = 6, 3, 2
    hcore, eri = _random_complex_hermitian_spinorbital_integrals(nmo, seed=10)
    strs = _canonical_strings(nmo, n_particles)
    ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore, eri, n_particles, strs)))[:nroots]

    states = (
        _spinless_solver(nroots)
        .sci_solver_callable_eigen_states(
            [strs], hcore, eri, nmo, n_particles, compute_rdm1=True, compute_rdm2=True
        )[0]
        .states
    )

    assert len(states) == nroots
    energies = np.array([state.energy for state in states])
    assert np.all(np.diff(energies) >= 0)
    np.testing.assert_allclose(energies, ref, atol=1e-7)

    for state in states:
        assert isinstance(state.energy, float)  # real Ritz value
        sci_state = state.sci_state
        assert isinstance(sci_state, SpinlessSCIState)
        assert sci_state.norb == nmo
        assert sci_state.nelec == (n_particles, 0)
        assert sci_state.amplitudes.ndim == 1
        assert sci_state.amplitudes.dtype == np.complex128
        assert sci_state.amplitudes.shape == (len(sci_state.ci_strs),)
        assert np.isclose(np.linalg.norm(sci_state.amplitudes), 1.0, atol=1e-8)
        assert np.all(np.diff(sci_state.ci_strs) > 0)
        assert np.all(np.isin(sci_state.ci_strs, strs))

        assert len(state.orbital_occupancies) == 1
        occupancy = state.orbital_occupancies[0]
        assert occupancy.shape == (nmo,)
        np.testing.assert_allclose(np.imag(occupancy), 0.0, atol=1e-10)
        assert np.isclose(np.real(occupancy.sum()), n_particles, atol=1e-8)

        dm1 = state.rdm1
        assert dm1.shape == (nmo, nmo)
        np.testing.assert_allclose(dm1, dm1.conj().T, atol=1e-8)
        assert np.isclose(np.real(np.trace(dm1)), n_particles, atol=1e-8)
        np.testing.assert_allclose(occupancy, np.real(np.diagonal(dm1)), atol=1e-10)

        dm2 = state.rdm2
        assert dm2 is not None and dm2.shape == (nmo,) * 4
        # In the pyscf selected_ci.make_rdm2 convention used here, the total
        # pair occupation is sum_pq dm2[p, q, q, p] = -N(N-1).
        assert np.isclose(
            np.real(np.einsum("pqqp->", dm2)), -n_particles * (n_particles - 1), atol=1e-8
        )
        energy_rdm = np.einsum("pr,pr->", dm1, hcore) + 0.5 * np.einsum("prqs,prqs->", dm2, eri)
        assert abs(energy_rdm.imag) < 1e-9
        assert np.isclose(energy_rdm.real, state.energy, atol=1e-9)


# ---------------------------------------------------------------------------
# collinear: the flat [up|down] problem is the spatial (n_up, n_down) problem
# ---------------------------------------------------------------------------
def test_collinear_flat_dense_operator_equals_spatial_product():
    """Pin the recipe itself: the flat dense operator equals the spatial one.

    The collinear mapping is only useful if it is exact before any solver is
    involved. Compare the two dense operators entry-for-entry after reordering
    flat integer order into the spatial alpha-major order, and compare spectra.
    """
    n_half, n_up, n_down, seed = 3, 2, 1, 1
    hcore, eri, hcore_so, eri_so, strs_a, strs_b, flat = _collinear_flat_problem(
        n_half, n_up, n_down, seed
    )
    n_particles = n_up + n_down

    dense_flat = _spinless_dense(hcore_so, eri_so, n_particles, flat)
    dense_spatial = (
        build_selected_complex_ci_problem(strs_a, strs_b, hcore, eri, n_half, (n_up, n_down))
        .sparse()
        .toarray()
    )

    perm = _flat_to_spatial_order(flat, strs_a, strs_b, n_half)
    np.testing.assert_array_equal(np.sort(perm), np.arange(len(flat)))  # bijection
    assert dense_flat.shape == (len(strs_a) * len(strs_b),) * 2
    np.testing.assert_allclose(dense_flat, dense_spatial[np.ix_(perm, perm)], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        np.linalg.eigvalsh(dense_flat),
        np.linalg.eigvalsh(dense_spatial),
        atol=1e-12,
        rtol=0,
    )


def test_collinear_flat_solver_matches_spatial_solver():
    """The multi-root flat spinless solve equals the spatial product solve.

    With ``nroots >= 2`` seeding uses the lowest-diagonal determinants, so
    ``add_reference_determinant=False`` keeps the flat space exactly the product
    list (the internal HF determinant lies in another ``S_z`` sector here and
    would be decoupled). The flat and spatial energies must agree with each other
    and with the dense flat spectrum.
    """
    n_half, n_up, n_down, nroots, seed = 3, 2, 1, 3, 1
    hcore, eri, hcore_so, eri_so, strs_a, strs_b, flat = _collinear_flat_problem(
        n_half, n_up, n_down, seed
    )
    n_particles = n_up + n_down
    ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore_so, eri_so, n_particles, flat)))[:nroots]

    solver = _spinless_solver(nroots, add_reference_determinant=False)
    flat_energies = _solve_energies(solver, [flat], hcore_so, eri_so, 2 * n_half, n_particles)
    spatial_energies = _solve_energies(
        solver, [(strs_a, strs_b)], hcore, eri, n_half, (n_up, n_down)
    )

    np.testing.assert_allclose(flat_energies, spatial_energies, atol=1e-8)
    np.testing.assert_allclose(flat_energies, ref, atol=1e-7)


@pytest.mark.parametrize("backend", ["numba", "cpp", "torch"])
def test_collinear_solver_matches_dense_on_every_backend(backend):
    """Collinear flat solves agree with the dense flat operator on all backends."""
    if backend == "cpp":
        pytest.importorskip(
            "sci_solvers.energy_solvers.truncated_davidson_solver.kernels_cpp_wrapper",
            exc_type=ImportError,
        )
    n_half, n_up, n_down, nroots, seed = 3, 2, 1, 3, 1
    hcore, eri, hcore_so, eri_so, strs_a, strs_b, flat = _collinear_flat_problem(
        n_half, n_up, n_down, seed
    )
    n_particles = n_up + n_down
    ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore_so, eri_so, n_particles, flat)))[:nroots]

    solver = _spinless_solver(
        nroots,
        backend=backend,
        device="cpu" if backend == "torch" else "auto",
        add_reference_determinant=False,
    )
    got = _solve_energies(solver, [flat], hcore_so, eri_so, 2 * n_half, n_particles)

    np.testing.assert_allclose(got, ref, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_collinear_torch_cuda_matches_dense():
    """The collinear flat solve stays correct on the CUDA/Triton backend."""
    n_half, n_up, n_down, nroots, seed = 3, 2, 1, 3, 1
    _, _, hcore_so, eri_so, _, _, flat = _collinear_flat_problem(n_half, n_up, n_down, seed)
    n_particles = n_up + n_down
    ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore_so, eri_so, n_particles, flat)))[:nroots]

    solver = _spinless_solver(
        nroots,
        backend="torch",
        device="cuda",
        kernel="auto",
        add_reference_determinant=False,
    )
    got = _solve_energies(solver, [flat], hcore_so, eri_so, 2 * n_half, n_particles)

    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_collinear_single_root_seeds_from_batch_not_hf():
    """A single-root collinear solve must not be stranded on the out-of-sector HF level.

    The internal HF determinant ``(1 << N) - 1`` occupies the lowest ``N``
    spin-orbitals. For a product with ``n_up < N`` it lies in a different ``S_z``
    sector than every batch determinant, so it is an exact eigenvector with no
    coupling to the batch: a single-root Davidson run seeded from it returns its
    (higher) energy with one-determinant support. The spinless path must seed
    from the batch's own first determinant instead, recovering the batch ground
    -- equal to the dense spatial product ground.
    """
    n_half, n_up, n_down, seed = 3, 2, 1, 1
    hcore, eri, hcore_so, eri_so, strs_a, strs_b, flat = _collinear_flat_problem(
        n_half, n_up, n_down, seed
    )
    n_particles = n_up + n_down
    hf = (1 << n_particles) - 1
    assert hf not in flat.tolist()

    dense_spatial = (
        build_selected_complex_ci_problem(strs_a, strs_b, hcore, eri, n_half, (n_up, n_down))
        .sparse()
        .toarray()
    )
    ground = np.linalg.eigvalsh(dense_spatial)[0]

    augmented = np.array(sorted(set(flat.tolist()) | {hf}), dtype=np.int64)
    dense_augmented = _spinless_dense(hcore_so, eri_so, n_particles, augmented)
    hf_index = augmented.tolist().index(hf)
    hf_energy = dense_augmented[hf_index, hf_index].real
    # The HF determinant is exactly decoupled from the batch (another S_z sector).
    np.testing.assert_allclose(np.delete(dense_augmented[hf_index], hf_index), 0.0, atol=1e-12)

    def _ground_state(**kwargs):
        """Solve the flat batch with default single-root settings."""
        return (
            _spinless_solver(1, **kwargs)
            .sci_solver_callable_eigen_states(
                [flat],
                hcore_so,
                eri_so,
                2 * n_half,
                n_particles,
                compute_rdm1=False,
                compute_rdm2=False,
            )[0]
            .states[0]
        )

    state = _ground_state()  # default: add_reference_determinant=True
    assert hf not in state.sci_state.ci_strs.tolist()
    assert len(state.sci_state.ci_strs) > 1  # not a one-determinant stall
    assert np.isclose(state.energy, ground, atol=1e-7)
    assert abs(state.energy - hf_energy) > 1e-3  # not the isolated HF level

    # The flag is ignored on the spinless path: no HF reference is needed, and
    # the same batch ground is recovered.
    without_flag = _ground_state(add_reference_determinant=False)
    assert np.isclose(without_flag.energy, state.energy, atol=1e-10)


def test_collinear_all_up_half_nroots_one_exact():
    """An ``n_up = n_half`` case where the internal HF determinant is in the list.

    With every up orbital occupied there is a single alpha string, so the internal
    HF determinant ``(1 << N) - 1`` is a member of the product list. A
    ``nroots=1`` solve with ``add_reference_determinant=False`` therefore seeds
    from a determinant of the product space and is exactly the spatial solve --
    no reference injection and no externally decoupled block.
    """
    n_half, n_up, n_down, seed = 3, 3, 1, 6
    hcore, eri, hcore_so, eri_so, strs_a, strs_b, flat = _collinear_flat_problem(
        n_half, n_up, n_down, seed
    )
    n_particles = n_up + n_down
    assert (1 << n_particles) - 1 in flat.tolist()
    ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore_so, eri_so, n_particles, flat)))[0]

    solver = _spinless_solver(1, add_reference_determinant=False)
    flat_energy = _solve_energies(solver, [flat], hcore_so, eri_so, 2 * n_half, n_particles)[0]
    spatial_energy = _solve_energies(
        solver, [(strs_a, strs_b)], hcore, eri, n_half, (n_up, n_down)
    )[0]

    assert np.isclose(flat_energy, spatial_energy, atol=1e-9)
    assert np.isclose(flat_energy, ref, atol=1e-9)


# ---------------------------------------------------------------------------
# gating and capability
# ---------------------------------------------------------------------------
def test_spinless_real_integrals_rejected():
    """Real integrals with a scalar ``nelec`` raise a clear ``ValueError``.

    The spinless operator is complex Hermitian by construction; a real
    Hamiltonian in this shape has no spin structure and belongs on the real
    spatial path.
    """
    nmo, n_particles = 4, 2
    strs = _canonical_strings(nmo, n_particles)
    hcore = np.eye(nmo)
    eri = np.zeros((nmo,) * 4)
    with pytest.raises(ValueError, match="spinless|complex"):
        _spinless_solver(1).sci_solver_callable_eigen_states([strs], hcore, eri, nmo, n_particles)


def test_truncated_davidson_capability_flags():
    """The factory reports truncated Davidson as complex- and spinless-capable."""
    assert supports_spinless("truncated_davidson")
    assert is_complex_capable("truncated_davidson")
    assert TruncatedDavidsonSolver.supports_spinless
    assert TruncatedDavidsonSolver.complex_capable


def test_spinless_symmetrize_spin_is_ignored():
    """``symmetrize_spin=True`` is a spatial-parity no-op on the spinless path.

    The flat path never reshapes amplitudes to a square ``(na, nb)`` matrix, so
    the flag must neither crash nor change the recovered roots.
    """
    nmo, n_particles, nroots = 6, 3, 2
    hcore, eri = _random_complex_hermitian_spinorbital_integrals(nmo, seed=11)
    strs = _canonical_strings(nmo, n_particles)
    ref = np.sort(np.linalg.eigvalsh(_spinless_dense(hcore, eri, n_particles, strs)))[:nroots]

    plain = _solve_energies(
        _spinless_solver(nroots, symmetrize_spin=False), [strs], hcore, eri, nmo, n_particles
    )
    symmetrized = _solve_energies(
        _spinless_solver(nroots, symmetrize_spin=True), [strs], hcore, eri, nmo, n_particles
    )

    np.testing.assert_allclose(symmetrized, plain, atol=1e-10)
    np.testing.assert_allclose(plain, ref, atol=1e-7)
