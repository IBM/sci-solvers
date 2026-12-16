"""Tests for the sparse torch backend of the truncated Davidson solver.

The backend under test (:mod:`sci_solvers.energy_solvers.truncated_davidson_solver.torch_backend`)
must reproduce the numba reference on the real and complex spatial selected-product
paths and on the spinless ``(N, 0)`` embedding, run on ``"cpu"`` with ``"cuda"``
covered when a GPU is present, and stay strictly sparse: the largest recorded
scratch tensor must stay below the dense CI dimension ``na*nb``, with no dense
diagonal cache unless explicitly requested.
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import numpy as np
import pytest
import torch
from pyscf.fci.cistring import make_strings

from sci_solvers.energy_solvers.truncated_davidson_solver import (
    TruncatedDavidsonSolver,
    torch_backend,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.truncated_davidson import (
    truncated_davidson,
)
from sci_solvers.spinless_ci_problem import SpinlessSCIState

# No-truncation solves must agree to the requested energy-change tolerance;
# the default PCR truncation has its own floor (delta_max=1e-3), so its
# cross-backend agreement is bounded by that floor instead.
TIGHT_ATOL = 1e-7
TRUNC_ATOL = 1e-4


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
    """Complex Hermitian ``hcore`` and a complex Hermitian chemists'-order ERI.

    The ERI is built from Hermitian factors as ``(pq|rs) = sum_P L_pq conj(L_rs)``
    and symmetrized over the ``(pq) <-> (rs)`` swap, so it satisfies
    ``(pq|rs) == conj((qp|sr))`` and ``(pq|rs) == (rs|pq)``.
    """
    rng = np.random.default_rng(seed)
    hc = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
    hcore = hc + hc.conj().T
    eri = np.zeros((norb,) * 4, dtype=np.complex128)
    for _ in range(norb + 2):
        g = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
        herm = g + g.conj().T
        eri += np.einsum("pq,rs->pqrs", herm, herm.conj())
    return hcore, 0.5 * (eri + np.transpose(eri, (2, 3, 0, 1)))


def _selected_product(
    norb: int = 4, nelec: tuple[int, int] = (2, 2)
) -> tuple[np.ndarray, np.ndarray]:
    """Selected alpha/beta string lists that both contain the HF determinant."""
    strs_a = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), nelec[1]), dtype=np.int64)
    hf_a = (1 << nelec[0]) - 1
    hf_b = (1 << nelec[1]) - 1
    sel_a = strs_a[[0, 1, 2, 3]]
    sel_b = strs_b[[0, 1, 3, 4]]
    assert hf_a in sel_a and hf_b in sel_b
    return sel_a, sel_b


def _solve_states(
    backend: str,
    hcore: np.ndarray,
    eri: np.ndarray,
    norb: int,
    nelec: "tuple[int, int] | int",
    ci_strs_batches: list,
    *,
    nroots: int,
    device: str = "cpu",
    delta_max: float = 1e-3,
    delta_min: float = 1e-7,
    compute_rdm1: bool = False,
    compute_rdm2: bool = False,
) -> list:
    """Solve one batch with the given backend and return the ``SCIResult`` states."""
    solver = TruncatedDavidsonSolver(
        symmetrize_spin=False,
        nroots=nroots,
        eps=1e-9,
        max_cycle=200,
        delta_max=delta_max,
        delta_min=delta_min,
        backend=backend,
        device=device,
    )
    eigen_states = solver.sci_solver_callable_eigen_states(
        ci_strs_batches,
        hcore,
        eri,
        norb,
        nelec,
        compute_rdm1=compute_rdm1,
        compute_rdm2=compute_rdm2,
    )
    return eigen_states[0].states


def _energies(states: list) -> np.ndarray:
    """Extract the real energies of a list of ``SCIResult`` states."""
    return np.asarray([state.energy for state in states], dtype=np.float64)


@pytest.mark.parametrize("nroots", [1, 2])
@pytest.mark.parametrize("truncate", [False, True], ids=["no-truncation", "default-truncation"])
@pytest.mark.parametrize("integrals", ["real", "complex"])
def test_spatial_selected_product_matches_numba(integrals: str, truncate: bool, nroots: int):
    """Torch and numba agree on a selected product space, real or complex, 1-2 roots."""
    if integrals == "real":
        hcore, eri = _real_integrals(4, seed=0)
        expected_dtype = np.float64
    else:
        hcore, eri = _complex_integrals(4, seed=0)
        expected_dtype = np.complex128
    strs_a, strs_b = _selected_product()
    nelec = (2, 2)
    truncation = {} if truncate else {"delta_max": 0.0, "delta_min": 0.0}
    atol = TRUNC_ATOL if truncate else TIGHT_ATOL

    ref = _solve_states(
        "numba", hcore, eri, 4, nelec, [(strs_a, strs_b)], nroots=nroots, **truncation
    )
    got = _solve_states(
        "torch",
        hcore,
        eri,
        4,
        nelec,
        [(strs_a, strs_b)],
        nroots=nroots,
        device="cpu",
        **truncation,
    )

    assert len(ref) == len(got) == nroots
    ref_energies = _energies(ref)
    got_energies = _energies(got)
    assert np.all(np.isfinite(got_energies))
    np.testing.assert_allclose(got_energies, ref_energies, atol=atol, rtol=0)
    assert np.all(np.diff(got_energies) >= -atol)

    for state in got:
        assert state.sci_state.amplitudes.dtype == expected_dtype
    assert torch_backend.last_stats["device"] == "cpu"


def test_spinless_zero_beta_embedding_matches_numba():
    """The scalar-``nelec`` spinless path matches numba on the ``(N, 0)`` embedding."""
    nmo = 4
    n_particles = 2
    hcore, eri = _complex_integrals(nmo, seed=11)
    strs = np.asarray(make_strings(range(nmo), n_particles), dtype=np.int64)
    kwargs = dict(
        nroots=2,
        delta_max=0.0,
        delta_min=0.0,
        compute_rdm1=True,
        compute_rdm2=False,
    )

    ref = _solve_states("numba", hcore, eri, nmo, n_particles, [strs], **kwargs)
    got = _solve_states("torch", hcore, eri, nmo, n_particles, [strs], device="cpu", **kwargs)

    assert len(ref) == len(got) == 2
    np.testing.assert_allclose(_energies(got), _energies(ref), atol=TIGHT_ATOL, rtol=0)

    for state in got:
        spinless = state.sci_state
        assert isinstance(spinless, SpinlessSCIState)
        assert spinless.nelec == (n_particles, 0)
        assert spinless.norb == nmo
        assert spinless.amplitudes.ndim == 1
        assert spinless.amplitudes.dtype == np.complex128
        assert spinless.amplitudes.size == spinless.ci_strs.size
        assert len(state.orbital_occupancies) == 1
        assert state.rdm1.shape == (nmo, nmo)
        np.testing.assert_allclose(state.rdm1, state.rdm1.conj().T, atol=1e-10)
        assert np.trace(state.rdm1).real == pytest.approx(n_particles, abs=1e-8)


def test_spinless_single_root_seeds_first_selected_determinant():
    """A single-root spinless solve seeds the batch's first determinant, not HF.

    The selected flat batch deliberately omits the flat lowest-``N``-bit
    reference string, so a solve seeded from that internal string would land in
    a disconnected one-determinant subspace. The wrapper seeds flat index 0 on
    both backends; they must agree on the resulting energy.
    """
    nmo = 5
    n_particles = 2
    hcore, eri = _complex_integrals(nmo, seed=13)
    all_strs = np.asarray(make_strings(range(nmo), n_particles), dtype=np.int64)
    hf = (1 << n_particles) - 1
    strs = all_strs[all_strs != hf][:6]
    assert strs[0] != hf
    kwargs = dict(nroots=1, delta_max=0.0, delta_min=0.0)

    ref = _solve_states("numba", hcore, eri, nmo, n_particles, [strs], **kwargs)
    got = _solve_states("torch", hcore, eri, nmo, n_particles, [strs], device="cpu", **kwargs)

    assert len(ref) == len(got) == 1
    np.testing.assert_allclose(_energies(got), _energies(ref), atol=TIGHT_ATOL, rtol=0)
    assert isinstance(got[0].sci_state, SpinlessSCIState)
    assert got[0].sci_state.nelec == (n_particles, 0)
    assert got[0].sci_state.ci_strs.size <= strs.size


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_cpu_and_cuda(device: str):
    """CPU always runs; CUDA is exercised when available and skipped otherwise."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    hcore, eri = _real_integrals(4, seed=3)
    strs_a, strs_b = _selected_product()
    kwargs = dict(nroots=2, delta_max=0.0, delta_min=0.0)

    ref = _solve_states("numba", hcore, eri, 4, (2, 2), [(strs_a, strs_b)], **kwargs)
    got = _solve_states("torch", hcore, eri, 4, (2, 2), [(strs_a, strs_b)], device=device, **kwargs)

    np.testing.assert_allclose(_energies(got), _energies(ref), atol=TIGHT_ATOL, rtol=0)
    assert torch_backend.last_stats["device"] == str(torch.device(device))
    assert torch_backend.last_stats["device_requested"] == str(torch.device(device))
    expected_kernel = "triton" if device == "cuda" and torch_backend._HAVE_TRITON else "torch"
    assert torch_backend.last_stats["kernel"] == expected_kernel
    if expected_kernel == "triton":
        assert torch_backend.last_stats["triton_entries"] is True


def test_auto_device_and_kernel_resolution():
    """``device="auto"``/``kernel="auto"`` resolve like torch-sci on this host."""
    hcore, eri = _real_integrals(4, seed=3)
    strs_a, strs_b = _selected_product()
    energies, _, _, _ = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b),
        hcore,
        eri,
        4,
        (2, 2),
        nroots=1,
        eps=1e-7,
        delta_max=0.0,
        delta_min=0.0,
    )
    expected_device = "cuda" if torch.cuda.is_available() else "cpu"
    expected_kernel = (
        "triton" if expected_device == "cuda" and torch_backend._HAVE_TRITON else "torch"
    )
    assert np.all(np.isfinite(energies))
    assert torch_backend.last_stats["device"] == expected_device
    assert torch_backend.last_stats["device_requested"] == "auto"
    assert torch_backend.last_stats["kernel"] == expected_kernel
    if expected_kernel == "torch":
        assert torch_backend.last_stats["triton_entries"] is False
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            torch_backend.truncated_davidson_torch(
                (strs_a, strs_b), hcore, eri, 4, (2, 2), kernel="triton"
            )


def test_kernel_is_rejected_on_non_torch_backends():
    """A non-auto kernel is rejected by numba/cpp rather than silently dropped."""
    with pytest.raises(ValueError, match="only to backend='torch'"):
        TruncatedDavidsonSolver(symmetrize_spin=False, backend="numba", kernel="triton")
    with pytest.raises(ValueError, match="kernel must be"):
        TruncatedDavidsonSolver(symmetrize_spin=False, backend="torch", kernel="bogus")


def test_sparse_backend_never_materializes_a_dense_ci_vector():
    """A ~40k-dimensional product space stays sparse with a small ``chunk_size``.

    Two independent 200-string lists are sampled over ``norb=14`` so the product
    dimension is ``200*200 = 40000`` while the truncated support stays small.
    ``last_stats`` must report scratch below that dimension and no dense
    diagonal cache.
    """
    norb = 14
    nelec = (7, 7)
    hf = (1 << nelec[0]) - 1
    all_strings = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)

    def sample(seed: int) -> np.ndarray:
        """Sample 199 non-reference strings and add the HF determinant."""
        rng = np.random.default_rng(seed)
        rest = all_strings[all_strings != hf]
        picked = rng.choice(rest, size=199, replace=False)
        return np.unique(np.concatenate([[hf], picked])).astype(np.int64)

    strs_a = sample(1)
    strs_b = sample(2)
    na, nb = strs_a.size, strs_b.size
    assert (na, nb) == (200, 200)
    assert na * nb >= 40_000

    hcore, eri = _real_integrals(norb, seed=5)
    energies, psi, dim, history = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b),
        hcore,
        eri,
        norb,
        nelec,
        device="cpu",
        nroots=1,
        chunk_size=256,
        growth_factor=1.0,
        max_iter=8,
        eps=1e-6,
        precomputed_diag=False,
        add_reference_determinant=False,
    )

    assert dim == na * nb
    stats = torch_backend.last_stats
    assert stats["dense_diag_elems"] == 0
    assert stats["max_tensor_elems"] < dim
    assert stats["peak_nnz"] < dim
    assert 1 <= len(history) <= 8
    assert np.all(np.isfinite(energies))
    assert len(psi) == 1
    keys, vals = psi[0]
    assert keys.size == vals.size
    assert np.all((keys >= 0) & (keys < dim))
    assert np.all(np.diff(keys) > 0)
    assert vals.dtype == np.float64


@pytest.mark.parametrize("kernel", ["torch", "auto", "triton"])
def test_sparse_bound_with_resolved_connection_kernel(kernel: str):
    """The sparse bound holds for torch and Triton connection kernels.

    ``auto`` resolves to Triton on CUDA+Triton and torch elsewhere; an explicit
    ``triton`` is skipped when the host cannot run it. At least one connection
    is seeded so a Triton run must actually execute entry kernels.
    """
    cuda_triton = torch.cuda.is_available() and torch_backend._HAVE_TRITON
    if kernel == "triton" and not cuda_triton:
        pytest.skip("Triton entry kernels require CUDA + Triton")

    norb = 10
    nelec = (5, 5)
    hf = (1 << nelec[0]) - 1
    # Two guaranteed connections of the HF determinant: one single and one double.
    connected = [hf, (hf & ~1) | (1 << 5), (hf & ~3) | (3 << 5)]
    all_strings = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    rng = np.random.default_rng(17)
    rest = all_strings[~np.isin(all_strings, connected)]
    picked = rng.choice(rest, size=97, replace=False)
    strs_a = np.unique(np.concatenate([connected, picked])).astype(np.int64)
    strs_b = strs_a.copy()
    na, nb = strs_a.size, strs_b.size
    assert (na, nb) == (100, 100)

    hcore, eri = _real_integrals(norb, seed=5)
    energies, psi, dim, _ = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b),
        hcore,
        eri,
        norb,
        nelec,
        device="auto",
        kernel=kernel,
        nroots=1,
        chunk_size=256,
        growth_factor=1.0,
        max_iter=4,
        eps=1e-6,
        precomputed_diag=False,
        add_reference_determinant=False,
    )

    expected_device = "cuda" if torch.cuda.is_available() else "cpu"
    expected_kernel = (
        "triton" if expected_device == "cuda" and torch_backend._HAVE_TRITON else "torch"
    )
    stats = torch_backend.last_stats
    assert dim == na * nb
    assert stats["device"] == expected_device
    assert stats["kernel"] == (expected_kernel if kernel == "auto" else kernel)
    if stats["kernel"] == "triton":
        assert stats["triton_entries"] is True
    assert stats["max_tensor_elems"] < dim
    assert stats["peak_nnz"] < dim
    assert np.all(np.isfinite(energies))
    keys, vals = psi[0]
    assert np.all(np.diff(keys) > 0)
    assert vals.dtype == np.float64


def test_invalid_backend_name_raises():
    """An unknown backend is rejected by the solver wrapper and by the driver."""
    with pytest.raises(ValueError, match="backend"):
        TruncatedDavidsonSolver(symmetrize_spin=False, backend="not-a-backend")

    hcore, eri = _real_integrals(2, seed=1)
    with pytest.raises(ValueError, match="Unknown backend"):
        truncated_davidson(
            None,
            hcore,
            eri,
            2,
            (1, 1),
            backend="not-a-backend",
        )
