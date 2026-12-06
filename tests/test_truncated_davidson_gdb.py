"""GDB (explicit alpha/beta pair-list) mode for the truncated Davidson torch backend."""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import numpy as np
import pytest
import torch
from pyscf.fci.cistring import make_strings

from sci_solvers.eigen_problem import PairCIProblem
from sci_solvers.energy_solvers.truncated_davidson_solver import (
    TruncatedDavidsonSolver,
    torch_backend,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.truncated_davidson import (
    truncated_davidson,
)
from sci_solvers.hamiltonian import HamiltonianData

GLOO = {"world_size": 2, "backend": "gloo"}
TIGHT_ATOL = 1e-8
# Both GDB-capable backends. cpp is skipped when the optional extension is not
# built (the importorskip inside the tests reports why).
GDB_BACKENDS = ["torch", "cpp"]


def _require_cpp(backend: str) -> None:
    """Skip a cpp-parametrized test when the compiled extension is unavailable."""
    if backend == "cpp":
        pytest.importorskip(
            "sci_solvers.energy_solvers.truncated_davidson_solver.kernels_cpp_wrapper",
            reason="C++ kernel extension not built (run `uv sync` / `uv pip install -e .`)",
        )


def _real_integrals(norb: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Real symmetric ``hcore`` and a real chemists'-order ERI with full symmetry."""
    rng = np.random.default_rng(seed)
    hc = rng.standard_normal((norb, norb))
    hcore = hc + hc.T
    factor = rng.standard_normal((norb, norb))
    factor = factor + factor.T
    eri = np.einsum("pq,rs->pqrs", factor, factor)
    return hcore, 0.5 * (eri + np.transpose(eri, (2, 3, 0, 1)))


def _complex_integrals(norb: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Complex Hermitian ``hcore`` and a complex Hermitian chemists'-order ERI."""
    rng = np.random.default_rng(seed)
    hc = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
    hcore = hc + hc.conj().T
    eri = np.zeros((norb,) * 4, dtype=np.complex128)
    for _ in range(norb + 1):
        g = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
        herm = g + g.conj().T
        eri += np.einsum("pq,rs->pqrs", herm, herm.conj())
    return hcore, 0.5 * (eri + np.transpose(eri, (2, 3, 0, 1)))


def _mesh_pairs(strs_a: np.ndarray, strs_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The full Cartesian product as a parallel pair list."""
    grid_a, grid_b = np.meshgrid(strs_a, strs_b)
    return grid_a.ravel(), grid_b.ravel()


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
    if len(strs_a) > 1 and len(strs_b) > 1:
        candidates.append((strs_a[1], strs_b[1]))
    unique = sorted(set(candidates))
    a = np.asarray([p[0] for p in unique], dtype=np.int64)
    b = np.asarray([p[1] for p in unique], dtype=np.int64)
    return a, b


@pytest.mark.parametrize("backend", GDB_BACKENDS)
@pytest.mark.parametrize("integrals", ["real", "complex"])
@pytest.mark.parametrize("nroots", [1, 2])
def test_full_product_as_pairs_matches_tpb(integrals: str, nroots: int, backend: str):
    """A full product fed as pairs reproduces the TPB energies and RDM energies."""
    _require_cpp(backend)
    norb, nelec = 3, (1, 1)
    if integrals == "real":
        hcore, eri = _real_integrals(norb, seed=1)
    else:
        hcore, eri = _complex_integrals(norb, seed=2)
    strs_a = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), nelec[1]), dtype=np.int64)
    pairs = _mesh_pairs(strs_a, strs_b)

    kwargs = dict(
        nroots=nroots,
        n_extra_roots=1,
        eps=1e-10,
        max_iter=200,
        delta_max=0.0,
        delta_min=0.0,
        backend=backend,
    )
    E_tpb, _, dim_tpb, _ = truncated_davidson((strs_a, strs_b), hcore, eri, norb, nelec, **kwargs)
    E_gdb, psi_gdb, dim_gdb, _ = truncated_davidson(
        pairs, hcore, eri, norb, nelec, mode="gdb", **kwargs
    )
    assert dim_tpb == dim_gdb == len(strs_a) * len(strs_b)
    np.testing.assert_allclose(E_gdb, E_tpb, atol=TIGHT_ATOL, rtol=0)
    for keys, _vals in psi_gdb:
        assert np.all(np.diff(keys) > 0)

    # The wrapper's GDB packing (PairSCIState + pair-engine RDMs) reproduces
    # the TPB RDM energy.
    tpb_solver = TruncatedDavidsonSolver(
        symmetrize_spin=False, nroots=1, eps=1e-9, max_cycle=100, backend=backend
    )
    gdb_solver = TruncatedDavidsonSolver(
        symmetrize_spin=False,
        nroots=1,
        eps=1e-9,
        max_cycle=100,
        backend=backend,
        mode="gdb",
    )
    ref = tpb_solver.sci_solver_callable_eigen_states(
        [(strs_a, strs_b)], hcore, eri, norb, nelec, compute_rdm2=True
    )[0].states[0]
    got = gdb_solver.sci_solver_callable_eigen_states(
        [pairs], hcore, eri, norb, nelec, compute_rdm2=True
    )[0].states[0]
    assert type(got.sci_state).__name__ == "PairSCIState"
    np.testing.assert_allclose(got.energy, ref.energy, atol=TIGHT_ATOL, rtol=0)
    np.testing.assert_allclose(got.rdm1, ref.rdm1, atol=1e-8)
    np.testing.assert_allclose(got.rdm2, ref.rdm2, atol=1e-7)


@pytest.mark.parametrize("backend", GDB_BACKENDS)
@pytest.mark.parametrize("integrals", ["real", "complex"])
def test_non_product_pairs_match_pair_ci_problem(integrals: str, backend: str):
    """A genuinely non-product pair list matches the pair-CI dense oracle."""
    _require_cpp(backend)
    norb, nelec = 4, (2, 1)
    if integrals == "real":
        hcore, eri = _real_integrals(norb, seed=3)
        is_complex = False
    else:
        hcore, eri = _complex_integrals(norb, seed=4)
        is_complex = True
    strs_a, strs_b = _non_product_pairs(norb, nelec)
    problem = PairCIProblem(strs_a, strs_b, hcore, eri, norb, nelec, device="cpu")
    dense = problem.sparse().toarray()
    assert np.max(np.abs(dense - dense.conj().T)) < 1e-10
    ref = np.linalg.eigvalsh(dense)[:2]

    solver = TruncatedDavidsonSolver(
        symmetrize_spin=False,
        nroots=2,
        eps=1e-10,
        max_cycle=200,
        backend=backend,
        mode="gdb",
        precomputed_diag=True,
    )
    states = solver.sci_solver_callable_eigen_states(
        [(strs_a, strs_b)], hcore, eri, norb, nelec, compute_rdm2=True
    )[0].states
    energies = np.asarray([state.energy for state in states])
    np.testing.assert_allclose(energies, ref, atol=TIGHT_ATOL, rtol=0)
    assert len(states[0].orbital_occupancies) == 2
    assert np.trace(states[0].rdm1).real == pytest.approx(sum(nelec), abs=1e-8)
    energy_rdm = np.real(
        np.einsum("pr,pr->", states[0].rdm1, hcore)
        + 0.5 * np.einsum("prqs,prqs->", states[0].rdm2, eri)
    )
    assert energy_rdm == pytest.approx(states[0].energy, abs=1e-10)
    if is_complex:
        assert np.iscomplexobj(states[0].sci_state.amplitudes)


@pytest.mark.parametrize("backend", GDB_BACKENDS)
def test_gdb_restart_matches_unbounded_subspace(backend: str):
    """A restarted GDB solve reaches the same eigenpairs as an unbounded one."""
    _require_cpp(backend)
    norb, nelec = 3, (1, 1)
    hcore, eri = _complex_integrals(norb, seed=5)
    strs_a = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), nelec[1]), dtype=np.int64)
    pairs = _mesh_pairs(strs_a, strs_b)
    kwargs = dict(
        nroots=2,
        n_extra_roots=1,
        eps=1e-9,
        max_iter=200,
        delta_max=0.0,
        delta_min=0.0,
        backend=backend,
        mode="gdb",
    )
    E_full, _, _, _ = truncated_davidson(pairs, hcore, eri, norb, nelec, **kwargs)
    E_restart, _, _, history = truncated_davidson(
        pairs, hcore, eri, norb, nelec, max_space_size=6, **kwargs
    )
    assert any(entry["restarted"] for entry in history)
    np.testing.assert_allclose(E_restart, E_full, atol=1e-7, rtol=0)


@pytest.mark.parametrize("backend", GDB_BACKENDS)
def test_gdb_injects_missing_hf_pair(backend: str):
    """The missing HF pair is injected, and ``add_reference_determinant=False`` raises."""
    _require_cpp(backend)
    norb, nelec = 3, (1, 1)
    hcore, eri = _real_integrals(norb, seed=12)
    strs_a = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), nelec[1]), dtype=np.int64)
    pairs = _mesh_pairs(strs_a, strs_b)
    hf_a, hf_b = (1 << nelec[0]) - 1, (1 << nelec[1]) - 1
    keep = ~((pairs[0] == hf_a) & (pairs[1] == hf_b))
    no_hf = (pairs[0][keep], pairs[1][keep])

    kwargs = dict(
        nroots=1,
        n_extra_roots=0,
        eps=1e-10,
        max_iter=200,
        delta_max=0.0,
        delta_min=0.0,
        backend=backend,
        mode="gdb",
    )
    E_ref, _, dim_ref, _ = truncated_davidson(pairs, hcore, eri, norb, nelec, **kwargs)
    E_inj, _, dim_inj, _ = truncated_davidson(no_hf, hcore, eri, norb, nelec, **kwargs)
    assert dim_ref == dim_inj == len(pairs[0])
    np.testing.assert_allclose(E_inj, E_ref, atol=TIGHT_ATOL, rtol=0)

    with pytest.raises(ValueError, match="Hartree-Fock"):
        truncated_davidson(
            no_hf,
            hcore,
            eri,
            norb,
            nelec,
            add_reference_determinant=False,
            **kwargs,
        )


def test_gdb_distributed_gloo_matches_single_process():
    """A 2-rank gloo spawn reproduces the single-process GDB solve."""
    norb, nelec = 3, (1, 1)
    hcore, eri = _complex_integrals(norb, seed=6)
    strs_a, strs_b = _non_product_pairs(norb, nelec)
    kwargs = dict(
        nroots=2,
        n_extra_roots=1,
        eps=1e-9,
        max_iter=200,
        delta_max=0.0,
        delta_min=0.0,
        backend="torch",
        mode="gdb",
    )
    E_ref, _, dim_ref, _ = truncated_davidson((strs_a, strs_b), hcore, eri, norb, nelec, **kwargs)
    E, _, dim, _ = truncated_davidson(
        (strs_a, strs_b), hcore, eri, norb, nelec, distributed=GLOO, **kwargs
    )
    assert dim == dim_ref == len(strs_a)
    np.testing.assert_allclose(E, E_ref, atol=TIGHT_ATOL, rtol=0)
    assert torch_backend.last_stats["distributed"] is True
    assert torch_backend.last_stats["world_size"] == 2


@pytest.mark.parametrize("kernel", ["torch", "auto"])
def test_gdb_cuda_path(kernel: str):
    """GDB runs on CUDA (and Triton under ``auto``) and matches the CPU solve."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    norb, nelec = 3, (1, 1)
    hcore, eri = _complex_integrals(norb, seed=7)
    strs_a = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), nelec[1]), dtype=np.int64)
    pairs = _mesh_pairs(strs_a, strs_b)
    kwargs = dict(
        nroots=2,
        n_extra_roots=1,
        eps=1e-9,
        max_iter=200,
        delta_max=0.0,
        delta_min=0.0,
        backend="torch",
        mode="gdb",
    )
    E_cpu, _, _, _ = truncated_davidson(
        pairs, hcore, eri, norb, nelec, device="cpu", kernel="torch", **kwargs
    )
    E_gpu, _, _, _ = truncated_davidson(
        pairs, hcore, eri, norb, nelec, device="cuda", kernel=kernel, **kwargs
    )
    np.testing.assert_allclose(E_gpu, E_cpu, atol=1e-8, rtol=0)


def test_gdb_rejects_numba_and_bad_mode():
    """GDB runs on cpp/torch only; unknown modes are rejected."""
    norb, nelec = 2, (1, 1)
    hcore, eri = _real_integrals(norb, seed=1)
    strs_a, strs_b = np.array([1], dtype=np.int64), np.array([1], dtype=np.int64)
    with pytest.raises(NotImplementedError, match="cpp"):
        TruncatedDavidsonSolver(symmetrize_spin=False, backend="numba", mode="gdb")
    with pytest.raises(NotImplementedError, match="cpp"):
        truncated_davidson((strs_a, strs_b), hcore, eri, norb, nelec, backend="numba", mode="gdb")
    with pytest.raises(ValueError, match="mode"):
        TruncatedDavidsonSolver(symmetrize_spin=False, backend="torch", mode="bad")


@pytest.mark.parametrize("backend", GDB_BACKENDS)
def test_gdb_compute_energy_dedups_pairs_and_reports_capabilities(backend: str):
    """``compute_energy`` keeps the parallel pairing and dedups the pair list."""
    _require_cpp(backend)
    norb, nelec = 3, (1, 1)
    hcore, eri = _real_integrals(norb, seed=8)
    hamiltonian = HamiltonianData(
        hcore=hcore,
        eri=eri,
        e_nuc=0.0,
        num_orbitals=norb,
        num_elec_a=nelec[0],
        num_elec_b=nelec[1],
    )
    clean_a, clean_b = _non_product_pairs(norb, nelec)
    # Shuffled with duplicates; sorting each spin independently would break pairs.
    noisy_a = np.concatenate([clean_a[::-1], clean_a[:2]])
    noisy_b = np.concatenate([clean_b[::-1], clean_b[:2]])

    solver = TruncatedDavidsonSolver(
        symmetrize_spin=False,
        hamiltonian=hamiltonian,
        nroots=1,
        eps=1e-9,
        backend=backend,
        mode="gdb",
    )
    clean = solver.compute_energy(ci_strs_batches=[(clean_a, clean_b)])[0]
    noisy = solver.compute_energy(ci_strs_batches=[(noisy_a, noisy_b)])[0]
    assert clean.energy == pytest.approx(noisy.energy, abs=1e-9)
    state = clean.sci_state
    active_pairs = set(zip(state.ci_strs_a.tolist(), state.ci_strs_b.tolist()))
    full_pairs = set(zip(clean_a.tolist(), clean_b.tolist()))
    assert active_pairs
    assert active_pairs <= full_pairs
    assert solver.capabilities()["gdb"] is True
    assert solver.capabilities()["gdb_backends"] == ["cpp", "torch"]
    preflight = solver.preflight([(clean_a, clean_b)], nelec)
    assert preflight["mode"] == "gdb"
    assert preflight["batches"] == [{"n_pairs": len(clean_a), "dim": len(clean_a)}]


@pytest.mark.parametrize("backend", GDB_BACKENDS)
def test_gdb_multiroot_on_the_fly_seeding_matches_dense(backend: str):
    """Multi-root GDB seeding from the HF single/double pair neighborhood works.

    ``precomputed_diag=False`` forces the seed path that evaluates H_ii on the
    SD-neighborhood pairs and filters them to the explicit pair basis.
    """
    _require_cpp(backend)
    norb, nelec = 4, (2, 1)
    hcore, eri = _complex_integrals(norb, seed=13)
    strs_a, strs_b = _non_product_pairs(norb, nelec)
    ref = np.linalg.eigvalsh(
        PairCIProblem(strs_a, strs_b, hcore, eri, norb, nelec, device="cpu").sparse().toarray()
    )[:3]

    solver = TruncatedDavidsonSolver(
        symmetrize_spin=False,
        nroots=3,
        eps=1e-10,
        max_cycle=300,
        backend=backend,
        mode="gdb",
        precomputed_diag=False,
    )
    states = solver.sci_solver_callable_eigen_states(
        [(strs_a, strs_b)], hcore, eri, norb, nelec, compute_rdm2=False
    )[0].states
    energies = np.asarray([state.energy for state in states])
    np.testing.assert_allclose(energies, ref, atol=TIGHT_ATOL, rtol=0)
