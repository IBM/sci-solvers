"""MPI transport for the CPU truncated Davidson backends.

The same file doubles as the worker script: the pytest cases launch it with
``mpiexec -n 2 python test_truncated_davidson_mpi.py <case>`` and the worker
compares every rank's replicated result against a single-process solve. The
resolution/rejection and graceful-``ImportError`` tests run in the pytest
process itself and do not need a launcher.
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import importlib.util
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from pyscf.fci.cistring import make_strings

from sci_solvers.energy_solvers.truncated_davidson_solver import TruncatedDavidsonSolver
from sci_solvers.energy_solvers.truncated_davidson_solver.distributed_mpi import (
    _mpi_available,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.truncated_davidson import (
    is_mpi_distributed,
    resolve_backend,
    truncated_davidson,
)

THIS_FILE = Path(__file__).resolve()
MPIEXEC = shutil.which("mpiexec") or shutil.which("mpirun")
HAVE_MPI4PY = importlib.util.find_spec("mpi4py") is not None
# mpi4py can be installed without a loadable MPI runtime, so probe the import.
HAVE_MPI = _mpi_available()
ATOL = 1e-8

_needs_launcher = pytest.mark.skipif(
    MPIEXEC is None or not HAVE_MPI,
    reason="needs mpi4py and an mpiexec/mpirun launcher",
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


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


def _selected_product(norb: int = 4, n_pick: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Small selected alpha/beta lists that contain the HF determinant."""
    strs_a = np.asarray(make_strings(range(norb), 2), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), 2), dtype=np.int64)
    return strs_a[:n_pick], strs_b[:n_pick]


def _non_product_pairs(norb: int, nelec: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """A non-Cartesian pair list including the Hartree-Fock pair."""
    strs_a = np.asarray(make_strings(range(norb), nelec[0]), dtype=np.int64)
    strs_b = np.asarray(make_strings(range(norb), nelec[1]), dtype=np.int64)
    picked = {
        (strs_a[0], strs_b[0]),
        (strs_a[min(1, len(strs_a) - 1)], strs_b[0]),
        (strs_a[0], strs_b[min(1, len(strs_b) - 1)]),
        (strs_a[min(1, len(strs_a) - 1)], strs_b[min(1, len(strs_b) - 1)]),
    }
    unique = sorted(picked)
    return (
        np.asarray([p[0] for p in unique], dtype=np.int64),
        np.asarray([p[1] for p in unique], dtype=np.int64),
    )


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
    """Compare a single-process and a distributed-directory result."""
    E_ref, psi_ref, dim_ref, _ = ref
    E, psi, dim_got, _ = got
    assert dim_got == dim_ref == dim
    np.testing.assert_allclose(E, E_ref, atol=ATOL, rtol=0)
    assert len(psi) == len(psi_ref)
    for got_vec, ref_vec in zip(psi, psi_ref):
        keys, vals = got_vec
        assert keys.size == vals.size
        assert np.all((keys >= 0) & (keys < dim))
        assert np.all(np.diff(keys) > 0)
        assert abs(_overlap(got_vec, ref_vec, dim) - 1.0) < 1e-6


_CPP_AVAILABLE: bool | None = None


def _require_cpp() -> bool:
    """Whether the optional C++ kernel extension is importable in this process."""
    global _CPP_AVAILABLE
    if _CPP_AVAILABLE is None:
        try:
            from sci_solvers.energy_solvers.truncated_davidson_solver import (  # noqa: F401, PLC0415
                kernels_cpp_wrapper,
            )
        except ImportError:
            _CPP_AVAILABLE = False
        else:
            _CPP_AVAILABLE = True
    return _CPP_AVAILABLE


# ---------------------------------------------------------------------------
# Worker cases (executed under mpiexec)
# ---------------------------------------------------------------------------


def _worker_direct(
    ci_strings,
    hcore,
    eri,
    norb,
    nelec,
    *,
    backend,
    nroots=2,
    mode="tpb",
    distributed="mpi",
    **kw,
):
    """Solve the same problem single-process and across MPI ranks, then compare."""
    kwargs = dict(
        nroots=nroots,
        n_extra_roots=1,
        eps=1e-9,
        max_iter=200,
        delta_max=0.0,
        delta_min=0.0,
        mode=mode,
        backend=backend,
        **kw,
    )
    ref = truncated_davidson(ci_strings, hcore, eri, norb, nelec, distributed=None, **kwargs)
    got = truncated_davidson(ci_strings, hcore, eri, norb, nelec, distributed=distributed, **kwargs)
    dim = ref[2]
    _compare(ref, got, dim)
    return got


def _worker_real() -> dict:
    norb = 4
    hcore, eri = _real_integrals(norb, seed=0)
    ci = _selected_product(norb)
    out = {}
    backends = ["numba"] + (["cpp"] if _require_cpp() else [])
    for backend in backends:
        for nroots in (1, 2):
            got = _worker_direct(ci, hcore, eri, norb, (2, 2), backend=backend, nroots=nroots)
            out[f"{backend}/nroots={nroots}"] = [float(e) for e in got[0]]
        # Subspace collapse: re-adds the distributed Ritz vectors on a fresh builder.
        got = _worker_direct(
            ci, hcore, eri, norb, (2, 2), backend=backend, nroots=2, max_space_size=4
        )
        out[f"{backend}/restart"] = [float(e) for e in got[0]]
    # Dict form with the matching world_size check.
    got = _worker_direct(
        ci,
        hcore,
        eri,
        norb,
        (2, 2),
        backend="numba",
        nroots=1,
        distributed={"backend": "mpi", "world_size": 2},
    )
    out["dict/world_size"] = [float(e) for e in got[0]]
    return out


def _worker_complex() -> dict:
    norb = 3
    hcore, eri = _complex_integrals(norb, seed=4)
    strs_a = np.asarray(make_strings(range(norb), 2), dtype=np.int64)[:3]
    strs_b = np.asarray(make_strings(range(norb), 2), dtype=np.int64)[:3]
    out = {}
    backends = ["numba"] + (["cpp"] if _require_cpp() else [])
    for backend in backends:
        got = _worker_direct((strs_a, strs_b), hcore, eri, norb, (2, 2), backend=backend, nroots=2)
        out[backend] = [float(e) for e in got[0]]
        got = _worker_direct(
            (strs_a, strs_b),
            hcore,
            eri,
            norb,
            (2, 2),
            backend=backend,
            nroots=2,
            max_space_size=5,
        )
        out[f"{backend}/restart"] = [float(e) for e in got[0]]
        # On-the-fly H_ii keeps the complex diagonal dtype through hii_batch.
        got = _worker_direct(
            (strs_a, strs_b),
            hcore,
            eri,
            norb,
            (2, 2),
            backend=backend,
            nroots=2,
            precomputed_diag=False,
        )
        out[f"{backend}/otf_diag"] = [float(e) for e in got[0]]
    return out


def _worker_spinless() -> dict:
    nmo, n_particles = 4, 2
    hcore, eri = _complex_integrals(nmo, seed=7)
    strs = np.asarray(make_strings(range(nmo), n_particles), dtype=np.int64)
    ci = (strs, np.zeros(1, dtype=np.int64))
    out = {}
    backends = ["numba"] + (["cpp"] if _require_cpp() else [])
    for backend in backends:
        # Multi-root uses the lowest-diagonal seeds, which the flat basis supports.
        got = _worker_direct(ci, hcore, eri, nmo, (n_particles, 0), backend=backend, nroots=2)
        out[backend] = [float(e) for e in got[0]]

        # Single-root seed_indices path, also through the RDM-packing wrapper.
        ref_seed = truncated_davidson(
            ci,
            hcore,
            eri,
            nmo,
            (n_particles, 0),
            nroots=1,
            eps=1e-9,
            seed_indices=np.array([0], dtype=np.int64),
            backend=backend,
        )
        got_seed = truncated_davidson(
            ci,
            hcore,
            eri,
            nmo,
            (n_particles, 0),
            nroots=1,
            eps=1e-9,
            seed_indices=np.array([0], dtype=np.int64),
            backend=backend,
            distributed="mpi",
        )
        _compare(ref_seed, got_seed, len(strs))

        single = TruncatedDavidsonSolver(
            symmetrize_spin=False,
            nroots=1,
            eps=1e-9,
            max_cycle=100,
            backend=backend,
        )
        mpi = TruncatedDavidsonSolver(
            symmetrize_spin=False,
            nroots=1,
            eps=1e-9,
            max_cycle=100,
            backend=backend,
            distributed="mpi",
        )
        kwargs_rdm = dict(compute_rdm1=True, compute_rdm2=False)
        ref_state = single.sci_solver_callable_eigen_states(
            [strs], hcore, eri, nmo, n_particles, **kwargs_rdm
        )[0].states[0]
        got_state = mpi.sci_solver_callable_eigen_states(
            [strs], hcore, eri, nmo, n_particles, **kwargs_rdm
        )[0].states[0]
        np.testing.assert_allclose(got_state.energy, ref_state.energy, atol=ATOL, rtol=0)
        np.testing.assert_allclose(got_state.rdm1, ref_state.rdm1, atol=1e-8)
    return out


def _worker_collinear() -> dict:
    from test_truncated_davidson_spinless import _collinear_flat_problem

    n_half, n_up, n_down = 3, 2, 1
    _, _, hcore_so, eri_so, _strs_a, _strs_b, flat = _collinear_flat_problem(
        n_half, n_up, n_down, seed=1
    )
    n_particles = n_up + n_down
    nmo = 2 * n_half
    ci = (flat, np.zeros(1, dtype=np.int64))
    out = {}
    backends = ["numba"] + (["cpp"] if _require_cpp() else [])
    for backend in backends:
        got = _worker_direct(
            ci,
            hcore_so,
            eri_so,
            nmo,
            (n_particles, 0),
            backend=backend,
            nroots=2,
            add_reference_determinant=False,
        )
        out[backend] = [float(e) for e in got[0]]

        single = TruncatedDavidsonSolver(
            symmetrize_spin=False,
            nroots=2,
            eps=1e-9,
            max_cycle=100,
            backend=backend,
        )
        mpi = TruncatedDavidsonSolver(
            symmetrize_spin=False,
            nroots=2,
            eps=1e-9,
            max_cycle=100,
            backend=backend,
            distributed="mpi",
        )
        kwargs_rdm = dict(
            compute_rdm1=True,
            compute_rdm2=False,
            add_reference_determinant=False,
        )
        ref_states = single.sci_solver_callable_eigen_states(
            [flat], hcore_so, eri_so, nmo, n_particles, **kwargs_rdm
        )[0].states
        got_states = mpi.sci_solver_callable_eigen_states(
            [flat], hcore_so, eri_so, nmo, n_particles, **kwargs_rdm
        )[0].states
        np.testing.assert_allclose(
            [s.energy for s in got_states],
            [s.energy for s in ref_states],
            atol=ATOL,
            rtol=0,
        )
        np.testing.assert_allclose(got_states[0].rdm1, ref_states[0].rdm1, atol=1e-8)
    return out


def _worker_gdb() -> dict:
    out = {}
    backends = ["numba"] + (["cpp"] if _require_cpp() else [])
    norb, nelec = 3, (1, 1)
    ci = _non_product_pairs(norb, nelec)
    for backend in backends:
        for name, (hcore, eri) in (
            ("real", _real_integrals(norb, seed=1)),
            ("complex", _complex_integrals(norb, seed=2)),
        ):
            got = _worker_direct(ci, hcore, eri, norb, nelec, backend=backend, nroots=2, mode="gdb")
            out[f"{name}_{backend}"] = [float(e) for e in got[0]]

            # The wrapper's pair-RDM packing is shared by both CPU backends.
            single = TruncatedDavidsonSolver(
                symmetrize_spin=False,
                nroots=2,
                eps=1e-9,
                max_cycle=100,
                backend=backend,
                mode="gdb",
            )
            mpi = TruncatedDavidsonSolver(
                symmetrize_spin=False,
                nroots=2,
                eps=1e-9,
                max_cycle=100,
                backend=backend,
                mode="gdb",
                distributed="mpi",
            )
            kwargs_rdm = dict(compute_rdm1=True, compute_rdm2=False)
            ref_states = single.sci_solver_callable_eigen_states(
                [ci], hcore, eri, norb, nelec, **kwargs_rdm
            )[0].states
            got_states = mpi.sci_solver_callable_eigen_states(
                [ci], hcore, eri, norb, nelec, **kwargs_rdm
            )[0].states
            np.testing.assert_allclose(
                [s.energy for s in got_states],
                [s.energy for s in ref_states],
                atol=ATOL,
                rtol=0,
            )
            np.testing.assert_allclose(got_states[0].rdm1, ref_states[0].rdm1, atol=1e-8)
    return out


def _worker_sparse_bound() -> dict:
    from sci_solvers.energy_solvers.truncated_davidson_solver import distributed_mpi

    norb, nelec = 10, (5, 5)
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
    energies, psi, got_dim, _ = truncated_davidson(
        (strs_a, strs_b),
        hcore,
        eri,
        norb,
        nelec,
        nroots=1,
        growth_factor=1.0,
        max_iter=4,
        eps=1e-6,
        precomputed_diag=False,
        add_reference_determinant=False,
        backend="numba",
        distributed="mpi",
    )
    assert got_dim == dim
    assert np.all(np.isfinite(energies))
    keys, vals = psi[0]
    assert keys.size == vals.size
    assert np.all((keys >= 0) & (keys < dim))
    assert np.all(np.diff(keys) > 0)
    assert int(distributed_mpi.last_stats["max_sparse_elems"]) < dim
    assert int(distributed_mpi.last_stats["world_size"]) == 2
    return {"dim": dim, "max_sparse_elems": int(distributed_mpi.last_stats["max_sparse_elems"])}


_WORKERS = {
    "real": _worker_real,
    "complex": _worker_complex,
    "spinless": _worker_spinless,
    "collinear": _worker_collinear,
    "gdb": _worker_gdb,
    "sparse_bound": _worker_sparse_bound,
}


def _worker_main(argv: list[str]) -> None:
    """Run one named case on every MPI rank; rank 0 prints the JSON summary."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    payload = _WORKERS[argv[1]]()
    if comm.Get_rank() == 0:
        print("MPI_RESULT " + json.dumps(payload))
    comm.Barrier()


# ---------------------------------------------------------------------------
# Launcher tests
# ---------------------------------------------------------------------------


def _run_worker(case: str) -> dict:
    """Launch the worker on two ranks and return rank 0's JSON payload."""
    assert MPIEXEC is not None
    completed = subprocess.run(
        [MPIEXEC, "-n", "2", sys.executable, str(THIS_FILE), case],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, (
        f"mpiexec worker {case!r} failed\n"
        f"--- stdout ---\n{completed.stdout}\n--- stderr ---\n{completed.stderr}"
    )
    for line in completed.stdout.splitlines():
        if line.startswith("MPI_RESULT "):
            return json.loads(line[len("MPI_RESULT ") :])
    raise AssertionError(f"worker {case!r} produced no MPI_RESULT line:\n{completed.stdout}")


@_needs_launcher
@pytest.mark.parametrize("case", ["real", "complex", "spinless", "collinear", "gdb"])
def test_mpi_solve_matches_single_process(case: str):
    """Every rank's replicated result matches the single-process solve."""
    payload = _run_worker(case)
    assert payload


@_needs_launcher
def test_mpi_sparse_bound_and_replication():
    """A ~10k-dimensional selected space stays sparse across two ranks."""
    payload = _run_worker("sparse_bound")
    assert payload["dim"] == 100 * 100
    assert payload["max_sparse_elems"] < payload["dim"]


# ---------------------------------------------------------------------------
# Resolution / validation (no launcher required)
# ---------------------------------------------------------------------------


def test_is_mpi_distributed_and_backend_resolution():
    """MPI requests are recognized and auto resolves to a CPU backend."""
    assert is_mpi_distributed("mpi")
    assert is_mpi_distributed("MPI")
    assert is_mpi_distributed({"backend": "mpi"})
    assert is_mpi_distributed({"backend": "MPI", "world_size": 2})
    assert not is_mpi_distributed(True)
    assert not is_mpi_distributed({"backend": "gloo"})
    assert not is_mpi_distributed(None)

    resolved = resolve_backend("auto", distributed="mpi", kernel="auto")
    assert resolved in ("cpp", "numba")
    assert resolved == ("cpp" if _require_cpp() else "numba")
    assert resolve_backend("auto", distributed="mpi", kernel="auto") == (
        "cpp" if _require_cpp() else "numba"
    )


def test_mpi_rejects_torch_backend():
    """MPI and the torch transport are distinct; mixing them raises."""
    with pytest.raises(ValueError, match="mpi"):
        TruncatedDavidsonSolver(
            symmetrize_spin=False, backend="torch", distributed={"backend": "mpi"}
        )
    hcore, eri = _real_integrals(2, seed=1)
    with pytest.raises(ValueError, match="mpi"):
        truncated_davidson(None, hcore, eri, 2, (1, 1), backend="torch", distributed="mpi")


def test_mpi_gdb_uses_cpu_pair_kernels():
    """GDB pair lists run on both CPU backends; MPI never selects torch."""
    solver = TruncatedDavidsonSolver(
        symmetrize_spin=False, backend="numba", distributed="mpi", mode="gdb"
    )
    assert solver.backend == "numba"
    assert resolve_backend("auto", distributed="mpi", kernel="auto") == (
        "cpp" if _require_cpp() else "numba"
    )


def test_unknown_distributed_requests_raise():
    """Strings other than 'mpi' and unknown MPI dict keys are rejected."""
    hcore, eri = _real_integrals(2, seed=1)
    with pytest.raises(ValueError, match="distributed"):
        truncated_davidson(None, hcore, eri, 2, (1, 1), backend="numba", distributed="gloo")
    with pytest.raises(ValueError, match="unknown"):
        truncated_davidson(
            None,
            hcore,
            eri,
            2,
            (1, 1),
            backend="numba",
            distributed={"backend": "mpi", "tile": True},
        )
    if HAVE_MPI:
        with pytest.raises(ValueError, match="world_size"):
            truncated_davidson(
                None,
                hcore,
                eri,
                2,
                (1, 1),
                backend="numba",
                distributed={"backend": "mpi", "world_size": 3},
            )


@pytest.mark.skipif(not HAVE_MPI, reason="needs mpi4py and a loadable MPI runtime")
def test_mpi_world_size_one_falls_back_to_single_process():
    """A one-rank COMM_WORLD runs the ordinary single-process solve."""
    from mpi4py import MPI

    if MPI.COMM_WORLD.Get_size() > 1:
        pytest.skip("this process was launched with more than one MPI rank")
    hcore, eri = _real_integrals(3, seed=2)
    strs_a, strs_b = _selected_product(3, 3)
    energies, _, dim, _ = truncated_davidson(
        (strs_a, strs_b), hcore, eri, 3, (2, 2), backend="numba", distributed="mpi"
    )
    assert dim == len(strs_a) * len(strs_b)
    assert np.all(np.isfinite(energies))


def test_mpi_import_error_is_actionable(monkeypatch):
    """Without mpi4py the MPI request raises ImportError naming the package."""
    from sci_solvers.energy_solvers.truncated_davidson_solver import distributed_mpi

    monkeypatch.setitem(sys.modules, "mpi4py", None)
    assert distributed_mpi._mpi_available() is False
    hcore, eri = _real_integrals(2, seed=1)
    with pytest.raises(ImportError, match="mpi4py") as excinfo:
        truncated_davidson(None, hcore, eri, 2, (1, 1), backend="numba", distributed="mpi")
    assert "mpiexec -n" in str(excinfo.value)


def test_mpi_missing_runtime_is_actionable(monkeypatch):
    """An installed mpi4py without libmpi is reported as an actionable ImportError."""
    from sci_solvers.energy_solvers.truncated_davidson_solver import distributed_mpi

    fake = types.ModuleType("mpi4py")

    def _load_failure(name):
        if name == "MPI":
            raise RuntimeError("cannot load MPI library")
        raise AttributeError(name)

    fake.__getattr__ = _load_failure
    monkeypatch.setitem(sys.modules, "mpi4py", fake)
    assert distributed_mpi._mpi_available() is False
    with pytest.raises(ImportError, match="mpi4py"):
        distributed_mpi._import_mpi()


@pytest.mark.skipif(not HAVE_MPI4PY, reason="needs mpi4py")
def test_capabilities_advertise_mpi():
    """The discovery map lists the MPI-capable CPU backends."""
    solver = TruncatedDavidsonSolver(symmetrize_spin=False)
    assert solver.capabilities()["distributed"]["mpi"] == ["cpp", "numba"]


if __name__ == "__main__":
    _worker_main(sys.argv)
