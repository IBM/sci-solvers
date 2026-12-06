"""Distributed truncated Davidson tests: gloo spawn, launcher, NCCL, sparsity."""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import os
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch
from pyscf.fci.cistring import make_strings
from test_truncated_davidson_spinless import _collinear_flat_problem

from sci_solvers.energy_solvers.truncated_davidson_solver import (
    TruncatedDavidsonSolver,
    torch_backend,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.truncated_davidson import (
    truncated_davidson,
)
from sci_solvers.spinless_ci_problem import SpinlessSCIState

GLOO = {"world_size": 2, "backend": "gloo"}
TIGHT_ATOL = 1e-8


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


def _selected_product(norb: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Small selected alpha/beta lists that contain the HF determinant."""
    strs_a = np.asarray(make_strings(range(norb), 2), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), 2), dtype=np.int64)
    return strs_a[:4], strs_b[:4]


def _overlap(psi_a, psi_b, dim: int) -> float:
    """``|<psi_a|psi_b>|`` after expanding both compact vectors to ``dim``."""
    k_a, v_a = psi_a
    k_b, v_b = psi_b
    dtype = np.result_type(v_a.dtype, v_b.dtype)
    x_a = np.zeros(dim, dtype=dtype)
    x_b = np.zeros(dim, dtype=dtype)
    x_a[k_a] = v_a
    x_b[k_b] = v_b
    return float(abs(np.vdot(x_a, x_b)))


def _compare(ref, got, dim: int) -> None:
    """Compare a single-process and a distributed result."""
    E_ref, psi_ref, dim_ref, _ = ref
    E, psi, dim_got, _ = got
    assert dim_got == dim_ref == dim
    np.testing.assert_allclose(E, E_ref, atol=TIGHT_ATOL, rtol=0)
    assert len(psi) == len(psi_ref)
    for got_vec, ref_vec in zip(psi, psi_ref):
        assert abs(_overlap(got_vec, ref_vec, dim) - 1.0) < 1e-6


@pytest.mark.parametrize("nroots", [1, 2])
def test_gloo_real_spatial_matches_single_process(nroots: int):
    """A 2-rank gloo spawn reproduces the single-process real spatial solve."""
    hcore, eri = _real_integrals(4, seed=0)
    strs_a, strs_b = _selected_product()
    kwargs = dict(
        nroots=nroots,
        n_extra_roots=1,
        eps=1e-9,
        max_iter=200,
        delta_max=0.0,
        delta_min=0.0,
    )
    ref = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b), hcore, eri, 4, (2, 2), device="cpu", **kwargs
    )
    got = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b), hcore, eri, 4, (2, 2), distributed=GLOO, **kwargs
    )
    _compare(ref, got, 4 * 4)
    stats = torch_backend.last_stats
    assert stats["distributed"] is True
    assert stats["world_size"] == 2
    assert stats["rank"] == 0
    assert stats["backend"] == "gloo"


def test_gloo_complex_spatial_with_restart_matches_single_process():
    """Complex selected product agrees across ranks with subspace restarts."""
    hcore, eri = _complex_integrals(3, seed=4)
    strs_a, strs_b = _selected_product(3)
    kwargs = dict(
        nroots=2,
        n_extra_roots=1,
        eps=1e-9,
        max_iter=200,
        max_space_size=6,
        delta_max=0.0,
        delta_min=0.0,
    )
    ref = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b), hcore, eri, 3, (2, 2), device="cpu", **kwargs
    )
    got = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b), hcore, eri, 3, (2, 2), distributed=GLOO, **kwargs
    )
    _compare(ref, got, len(strs_a) * len(strs_b))


def test_gloo_spinless_matches_single_process_and_rdm_energy():
    """Spinless (N, 0) matches, including the wrapper's RDM-derived energy."""
    nmo, n_particles = 4, 2
    hcore, eri = _complex_integrals(nmo, seed=7)
    strs = np.asarray(make_strings(range(nmo), n_particles), dtype=np.int64)
    ci = (strs, np.zeros(1, dtype=np.int64))
    kwargs = dict(
        nroots=2,
        n_extra_roots=1,
        eps=1e-9,
        max_iter=100,
        delta_max=0.0,
        delta_min=0.0,
    )
    ref = torch_backend.truncated_davidson_torch(
        ci, hcore, eri, nmo, (n_particles, 0), device="cpu", **kwargs
    )
    got = torch_backend.truncated_davidson_torch(
        ci, hcore, eri, nmo, (n_particles, 0), distributed=GLOO, **kwargs
    )
    _compare(ref, got, len(strs))

    # Single-root seed_indices path, also through the RDM-packing wrapper.
    seed = np.array([0], dtype=np.int64)
    ref_seed = torch_backend.truncated_davidson_torch(
        ci, hcore, eri, nmo, (n_particles, 0), nroots=1, seed_indices=seed, eps=1e-9
    )
    got_seed = torch_backend.truncated_davidson_torch(
        ci,
        hcore,
        eri,
        nmo,
        (n_particles, 0),
        nroots=1,
        seed_indices=seed,
        eps=1e-9,
        distributed=GLOO,
    )
    _compare(ref_seed, got_seed, len(strs))

    single = TruncatedDavidsonSolver(
        symmetrize_spin=False,
        nroots=1,
        eps=1e-9,
        max_cycle=100,
        backend="torch",
        device="cpu",
    )
    distributed = TruncatedDavidsonSolver(
        symmetrize_spin=False,
        nroots=1,
        eps=1e-9,
        max_cycle=100,
        backend="torch",
        distributed=GLOO,
    )
    kwargs_rdm = dict(compute_rdm1=True, compute_rdm2=False)
    ref_state = single.sci_solver_callable_eigen_states(
        [strs], hcore, eri, nmo, n_particles, **kwargs_rdm
    )[0].states[0]
    got_state = distributed.sci_solver_callable_eigen_states(
        [strs], hcore, eri, nmo, n_particles, **kwargs_rdm
    )[0].states[0]
    assert isinstance(got_state.sci_state, SpinlessSCIState)
    np.testing.assert_allclose(got_state.energy, ref_state.energy, atol=TIGHT_ATOL, rtol=0)
    np.testing.assert_allclose(got_state.rdm1, ref_state.rdm1, atol=1e-8)
    assert np.trace(got_state.rdm1).real == pytest.approx(n_particles, abs=1e-8)


def test_gloo_collinear_spinless_matches_single_process():
    """A collinear flat basis stays correct when the state vector is distributed."""
    n_half, n_up, n_down, seed = 3, 2, 1, 1
    _, _, hcore_so, eri_so, _, _, flat = _collinear_flat_problem(n_half, n_up, n_down, seed)
    n_particles = n_up + n_down
    ci = (flat, np.zeros(1, dtype=np.int64))
    kwargs = dict(
        nroots=2,
        n_extra_roots=0,
        eps=1e-9,
        max_iter=100,
        delta_max=0.0,
        delta_min=0.0,
        add_reference_determinant=False,
    )
    ref = torch_backend.truncated_davidson_torch(
        ci, hcore_so, eri_so, 2 * n_half, (n_particles, 0), device="cpu", **kwargs
    )
    got = torch_backend.truncated_davidson_torch(
        ci, hcore_so, eri_so, 2 * n_half, (n_particles, 0), distributed=GLOO, **kwargs
    )
    _compare(ref, got, len(flat))

    single = TruncatedDavidsonSolver(
        symmetrize_spin=False, nroots=2, eps=1e-9, max_cycle=100, backend="torch", device="cpu"
    )
    distributed = TruncatedDavidsonSolver(
        symmetrize_spin=False, nroots=2, eps=1e-9, max_cycle=100, backend="torch", distributed=GLOO
    )
    ref_state = single.sci_solver_callable_eigen_states(
        [flat], hcore_so, eri_so, 2 * n_half, n_particles, compute_rdm1=True, compute_rdm2=False
    )[0].states
    got_state = distributed.sci_solver_callable_eigen_states(
        [flat], hcore_so, eri_so, 2 * n_half, n_particles, compute_rdm1=True, compute_rdm2=False
    )[0].states
    np.testing.assert_allclose(
        [s.energy for s in got_state], [s.energy for s in ref_state], atol=TIGHT_ATOL, rtol=0
    )
    np.testing.assert_allclose(got_state[0].rdm1, ref_state[0].rdm1, atol=1e-8)


def test_distributed_sparse_bound_and_replication():
    """A ~10k-dimensional distributed product space stays sparse and replicated."""
    norb = 10
    nelec = (5, 5)
    hf = (1 << nelec[0]) - 1
    all_strings = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)

    def sample(seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        rest = all_strings[all_strings != hf]
        picked = rng.choice(rest, size=99, replace=False)
        return np.unique(np.concatenate([[hf], picked])).astype(np.int64)

    strs_a, strs_b = sample(1), sample(2)
    dim = strs_a.size * strs_b.size
    hcore, eri = _real_integrals(norb, seed=5)
    energies, psi, got_dim, _ = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b),
        hcore,
        eri,
        norb,
        nelec,
        nroots=1,
        chunk_size=256,
        growth_factor=1.0,
        max_iter=6,
        eps=1e-6,
        precomputed_diag=False,
        add_reference_determinant=False,
        distributed=GLOO,
    )
    stats = torch_backend.last_stats
    assert got_dim == dim
    assert np.all(np.isfinite(energies))
    assert stats["distributed"] is True
    assert stats["max_tensor_elems"] < dim
    assert stats["peak_nnz"] < dim
    keys, vals = psi[0]
    assert keys.size == vals.size
    assert np.all((keys >= 0) & (keys < dim))
    assert np.all(np.diff(keys) > 0)


def test_non_torch_backend_rejects_distributed():
    """``distributed`` is rejected rather than ignored by non-torch backends."""
    hcore, eri = _real_integrals(2, seed=1)
    with pytest.raises(ValueError, match="distributed"):
        TruncatedDavidsonSolver(symmetrize_spin=False, backend="numba", distributed=True)
    with pytest.raises(ValueError, match="distributed"):
        truncated_davidson(None, hcore, eri, 2, (1, 1), backend="numba", distributed=True)


def test_unsupported_distributed_options_raise():
    """torch-sci options this backend does not implement are rejected loudly."""
    hcore, eri = _real_integrals(2, seed=1)
    with pytest.raises(NotImplementedError, match="tile"):
        torch_backend.truncated_davidson_torch(
            None, hcore, eri, 2, (1, 1), distributed={**GLOO, "tile": True}
        )
    with pytest.raises(NotImplementedError, match="checkpoint"):
        torch_backend.truncated_davidson_torch(
            None,
            hcore,
            eri,
            2,
            (1, 1),
            distributed={**GLOO, "checkpoint_dir": "/tmp/td_dist_ckpt"},
        )


def test_distributed_auto_is_a_noop_without_launcher_or_two_gpus():
    """``distributed=True`` runs single-process when no world is available."""
    if torch.cuda.device_count() >= 2 or int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
        pytest.skip("an auto world size is available on this host")
    hcore, eri = _real_integrals(2, seed=1)
    energies, _, _, _ = torch_backend.truncated_davidson_torch(
        None, hcore, eri, 2, (1, 1), nroots=1, eps=1e-6, max_iter=5, distributed=True
    )
    assert np.all(np.isfinite(energies))
    assert torch_backend.last_stats["distributed"] is False
    assert torch_backend.last_stats["world_size"] == 1


_LAUNCHER_SCRIPT = """
import numpy as np
from pyscf.fci.cistring import make_strings
from sci_solvers.energy_solvers.truncated_davidson_solver import torch_backend

rng = np.random.default_rng(3)
a = rng.normal(size=(3, 3)); hcore = a + a.T
b = rng.normal(size=(3, 3)); b = b + b.T
eri = np.einsum("pq,rs->pqrs", b, b) * 0.3
energies, psi, dim, _ = torch_backend.truncated_davidson_torch(
    None, hcore, eri, 3, (1, 1), nroots=1, eps=1e-8, max_iter=50,
    distributed={"backend": "gloo"},
)
assert np.all(np.isfinite(energies))
assert torch_backend.last_stats["world_size"] == 2
print("LAUNCHER_OK", energies)
"""


def _torchrun_available() -> bool:
    """Whether a short-lived torchrun rendezvous completes in this sandbox."""
    if sys.platform == "darwin":
        return False
    probe = textwrap.dedent(
        """
        import torch.distributed as dist
        dist.init_process_group("gloo")
        print("PROBE_OK")
        dist.destroy_process_group()
        """
    )
    env = dict(os.environ)
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")
    with tempfile.TemporaryDirectory(prefix="td_torchrun_probe_") as workdir:
        script = Path(workdir) / "probe.py"
        script.write_text(probe)
        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc-per-node=2",
                    str(script),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                env=env,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
    return completed.returncode == 0 and "PROBE_OK" in completed.stdout


@pytest.mark.skipif(not _torchrun_available(), reason="torchrun rendezvous unavailable")
def test_external_torchrun_launcher_gloo(tmp_path):
    """An external ``torchrun --nproc-per-node=2`` gloo launch completes."""
    script = tmp_path / "dist_launcher.py"
    script.write_text(_LAUNCHER_SCRIPT)
    env = dict(os.environ)
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(script),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    assert "LAUNCHER_OK" in completed.stdout


@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="NCCL spawn needs at least two CUDA devices"
)
def test_nccl_in_process_spawn_matches_single_gpu():
    """Two-rank NCCL spawn (one device per rank) matches the single-GPU solve."""
    hcore, eri = _real_integrals(4, seed=0)
    strs_a, strs_b = _selected_product()
    kwargs = dict(
        nroots=1,
        n_extra_roots=0,
        eps=1e-9,
        max_iter=100,
        delta_max=0.0,
        delta_min=0.0,
        kernel="torch",
    )
    ref = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b), hcore, eri, 4, (2, 2), device="cuda:0", **kwargs
    )
    got = torch_backend.truncated_davidson_torch(
        (strs_a, strs_b),
        hcore,
        eri,
        4,
        (2, 2),
        distributed={"world_size": 2, "backend": "nccl", "device_ids": [0, 1]},
        **kwargs,
    )
    _compare(ref, got, len(strs_a) * len(strs_b))
    assert torch_backend.last_stats["backend"] == "nccl"
