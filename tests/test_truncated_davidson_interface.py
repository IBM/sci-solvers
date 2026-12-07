"""Common-interface coverage for the truncated Davidson solver.

Workflows construct solvers through :func:`create_solver` and inspect them via
``config`` / ``capabilities`` / ``preflight``. Every constructor setting must be
reachable through that interface, and per-call overrides must be explicit rather
than silently ignored.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import numpy as np
import pytest

from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.energy_solvers.truncated_davidson_solver.truncated_davidson import (
    cpp_kernels_available,
)

SETTINGS = {
    "symmetrize_spin": False,
    "nroots": 2,
    "n_extra_roots": 1,
    "eps": 1e-6,
    "tol_residual": 1e-8,
    "max_cycle": 77,
    "delta_max": 1e-2,
    "delta_min": 1e-8,
    "growth_factor": 3.0,
    "precomputed_diag": True,
    "lindep_cutoff": 1e-9,
    "plateau_window": 4,
    "plateau_rel_tol": 0.2,
    "require_buffer_convergence": False,
    "davidson_block_size": 12,
    "ignore_res": False,
    "print_every": 7,
    "add_reference_determinant": False,
    "backend": "torch",
    "device": "cpu",
    "kernel": "torch",
    "chunk_size": 1234,
    "mode": "tpb",
    "verbose": True,
}


def _solver():
    return create_solver("truncated_davidson", **SETTINGS)


def test_create_solver_exposes_every_setting_in_config():
    """Each constructor setting is accepted by the factory and reported in ``config``."""
    config = _solver().config
    assert config["solver"] == "truncated_davidson"
    for name, value in SETTINGS.items():
        assert config[name] == value, name
    assert config["distributed"] is None
    assert "max_cycle" in config["call_settings"]
    assert "backend" not in config["call_settings"]


def test_capabilities_reports_supported_paths():
    """The capability map names both bases, complex/multiroot/sparse and distributed."""
    capabilities = _solver().capabilities()
    assert capabilities["spatial"] is True
    assert capabilities["spinless"] is True
    assert capabilities["complex"] is True
    assert capabilities["multiroot"] is True
    assert capabilities["sparse"] is True
    assert capabilities["distributed"] == {
        "cpu": "gloo",
        "gpu": "nccl",
        "mpi": ["cpp", "numba"],
    }
    assert capabilities["gpu"]["torch"] is True
    assert capabilities["kernels"] == ["auto", "torch", "triton"]


def test_preflight_reports_batches_and_resolved_engine():
    """``preflight`` resolves the device/kernel and reports per-batch dimensions."""
    solver = create_solver(
        "truncated_davidson", symmetrize_spin=False, backend="torch", device="cpu"
    )
    plan = solver.preflight([(np.array([3]), np.array([3]))], (1, 1), max_cycle=9)
    assert plan["mode"] == "spatial"
    assert plan["batches"] == [{"na": 1, "nb": 1, "dim": 1}]
    assert plan["device"] == "cpu"
    assert plan["kernel"] == "torch"
    assert plan["settings"]["max_cycle"] == 9


def test_auto_backend_prefers_cpp_then_numba():
    """``backend="auto"`` uses cpp when built and numba as the CPU fallback."""
    solver = create_solver("truncated_davidson", symmetrize_spin=False)
    expected = "cpp" if cpp_kernels_available() else "numba"
    assert solver.backend == expected
    assert solver.config["backend"] == expected
    assert solver.config["backend_requested"] == "auto"


def test_auto_backend_gdb_fallback_and_torch_for_distributed_kernels():
    """GDB resolves to cpp or numba; distributed/custom kernels force torch."""
    gdb = create_solver("truncated_davidson", symmetrize_spin=False, mode="gdb")
    assert gdb.backend == ("cpp" if cpp_kernels_available() else "numba")

    distributed = create_solver(
        "truncated_davidson",
        symmetrize_spin=False,
        distributed={"world_size": 2, "backend": "gloo"},
    )
    assert distributed.backend == "torch"

    kernel = create_solver("truncated_davidson", symmetrize_spin=False, kernel="triton")
    assert kernel.backend == "torch"


def test_per_call_settings_override_constructor_and_unknown_rejected():
    """Overrides are explicit; an unrecognized keyword raises instead of disappearing."""
    solver = _solver()
    plan = solver.preflight(
        [(np.array([3]), np.array([3]))],
        (1, 1),
        eps=1e-4,
        delta_max=0.0,
        davidson_block_size=6,
    )
    assert plan["settings"]["eps"] == 1e-4
    assert plan["settings"]["delta_max"] == 0.0
    assert plan["settings"]["davidson_block_size"] == 6
    # The constructor values are unchanged.
    assert solver.config["eps"] == 1e-6

    with pytest.raises(TypeError, match="unexpected keyword"):
        solver.sci_solver_callable_eigen_states(
            [(np.array([3]), np.array([3]))],
            np.zeros((2, 2)),
            np.zeros((2, 2, 2, 2)),
            2,
            (1, 1),
            bogus_setting=1,
        )
