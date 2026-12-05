"""Bound occupancy workspace and retire solve-only state before GDB hand-back."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
from test_distributed_regressions import _hubbard
from torch_sci_solver import make_torch_sci_solver
from torch_sci_solver.torch_impl import distributed_pairs_tile as dpt
from torch_sci_solver.torch_impl import pairs, qiskit_adapter, rdm_pairs
from torch_sci_solver.torch_impl.distributed_davidson import DistributedContext


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
@pytest.mark.parametrize("norb", [8, 70])
def test_chunked_occupancies_match_bit_reference(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    norb: int,
) -> None:
    """Small capped chunks retain exact occupations and complex coefficient weights."""
    rng = np.random.default_rng(31)
    occupations = rng.integers(0, 2, size=(2, 33, norb))
    words = np.zeros((2, 33, (norb + 63) // 64), dtype=np.uint64)
    for p in range(norb):
        words[:, :, p // 64] |= occupations[:, :, p].astype(np.uint64) << np.uint64(p % 64)
    strings = torch.from_numpy(words.view(np.int64))
    if norb <= 64:
        strings = strings[:, :, 0]
    coeffs = torch.tensor(rng.normal(size=33), dtype=dtype)
    if dtype.is_complex:
        coeffs += 1j * torch.tensor(rng.normal(size=33), dtype=dtype)
    coeffs /= torch.linalg.vector_norm(coeffs)
    rows: list[int] = []
    original = rdm_pairs._occupancy_bits

    def observed(strings: torch.Tensor, n_orb: int) -> torch.Tensor:
        rows.append(strings.shape[0])
        return original(strings, n_orb)

    monkeypatch.setattr(rdm_pairs, "_occupancy_bits", observed)
    monkeypatch.setattr(rdm_pairs, "_DIAG_WORKSPACE_BYTES", 16 << 10)
    actual = rdm_pairs.make_one_rdm_diag_pair_torch(
        coeffs,
        strings[0],
        strings[1],
        norb,
        chunk_size=7,
    )
    reference = np.einsum("i,sip->sp", coeffs.abs().double().numpy() ** 2, occupations)
    for result, expected in zip(actual, reference, strict=True):
        np.testing.assert_allclose(result.numpy(), expected, atol=2e-7, rtol=2e-7)
        assert result.dtype == dtype
    assert rows and max(rows) <= 7
    assert max(rows) * (norb * (32 + 2 * coeffs.element_size()) + coeffs.element_size()) <= 16 << 10


def test_empty_occupancies() -> None:
    """An empty rank contributes correctly shaped zeros."""
    empty = torch.empty(0, dtype=torch.int64)
    result = rdm_pairs.make_one_rdm_diag_pair_torch(torch.empty(0), empty, empty, 60)
    assert all(torch.equal(occ, torch.zeros(60)) for occ in result)


@pytest.mark.parametrize("diagnostic", ["occupancies", "rdm", "spin", "penalty"])
def test_local_hand_back_releases_only_unneeded_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    diagnostic: str,
) -> None:
    """Real local solves release tables, while RDMs and spin retain their operator."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo is required")
    h1, eri, strings, matrix = _hubbard()
    alpha = np.repeat(strings, len(strings))
    beta = np.tile(strings, len(strings))
    basis_refs: list[weakref.ReferenceType] = []
    operator_refs: list[weakref.ReferenceType] = []
    original_basis = pairs.pair_basis_from_arrays
    original_operator = dpt.LocalPairTileOperator.__init__
    original_finish = qiskit_adapter.TorchSCISolver._finish_pair_local_subspace

    def basis(*args: Any, **kwargs: Any) -> Any:
        result = original_basis(*args, **kwargs)
        basis_refs.append(weakref.ref(result))
        return result

    def operator(instance: Any, *args: Any, **kwargs: Any) -> None:
        original_operator(instance, *args, **kwargs)
        operator_refs.append(weakref.ref(instance))

    calls = []

    def finish(solver: Any, **kwargs: Any) -> Any:
        calls.append(True)
        assert basis_refs and operator_refs
        if diagnostic == "occupancies":
            assert all(ref() is None for ref in basis_refs + operator_refs)
            assert kwargs["operator"] is None
        else:
            assert all(ref() is not None for ref in basis_refs + operator_refs)
            assert kwargs["operator"] is not None
        return original_finish(solver, **kwargs)

    monkeypatch.setattr(pairs, "pair_basis_from_arrays", basis)
    monkeypatch.setattr(dpt.LocalPairTileOperator, "__init__", operator)
    monkeypatch.setattr(qiskit_adapter.TorchSCISolver, "_finish_pair_local_subspace", finish)
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'group'}", rank=0, world_size=1
    )
    try:
        with make_torch_sci_solver(
            device="cpu",
            mode="gdb",
            matvec_impl="torch",
            apply_ab_projection=False,
            davidson_block_size=4,
            max_davidson_iters=40,
            davidson_tolerance=1e-8,
            chunk_size=3,
            compute_full_rdm=diagnostic == "rdm",
            compute_spin_squared=diagnostic == "spin",
            gdb_kwargs={"block_matvec": "on"},
            distributed={"world_size": 1, "backend": "gloo", "matvec": "local", "tile": [1, 1]},
        ) as solver:
            # Exercise the rank-local path in-process so lifetime hooks observe
            # its real objects; the public world-size-one option stays serial.
            solver._distributed_ctx = DistributedContext(
                0,
                1,
                "gloo",
                torch.device("cpu"),
                tile=(1, 1),
            )
            kwargs = {"spin_sq": 0.0} if diagnostic == "penalty" else {}
            state = solver([(alpha, beta)], h1, eri, 4, (2, 2), **kwargs)[0].states[0]
            assert calls and state.state == "converged"
            np.testing.assert_allclose(state.energy, np.linalg.eigvalsh(matrix)[0], atol=1e-8)
            assert solver.stats["per_call_log"][-1]["subspaces"][0]["gdb_block_matvec"]
            for occ in state.orbital_occupancies:
                np.testing.assert_allclose(np.sum(occ), 2, atol=1e-8)
    finally:
        dist.destroy_process_group()
