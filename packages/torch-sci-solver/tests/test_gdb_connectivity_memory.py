"""Memory-policy and result tests for exact GDB connectivity."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch_sci_solver import make_torch_sci_solver
from torch_sci_solver.torch_impl import pair_helpers, qiskit_adapter
from torch_sci_solver.torch_impl.pair_helpers import generate_pair_helpers
from torch_sci_solver.torch_impl.pairs import pair_basis_from_arrays

DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)


@pytest.mark.parametrize("count", [10_000_000, 1_000_000_000, 2**31])
def test_connectivity_budget_preserves_forest_headroom_and_peer_minimum(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """The budget tracks free/reusable GPU bytes and rejects tiny peer budgets."""
    from torch_sci_solver.torch_impl import connectivity
    from torch_sci_solver.torch_impl import hamiltonian_blocks as hb

    device = torch.device("cuda", 0)
    context = SimpleNamespace(world_size=8)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (70 << 30, 80 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 2 << 30)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 3 << 30)
    tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda value, **kw: tensor(value, **(kw | {"device": "cpu"}))
    )
    peer = 8 << 30
    monkeypatch.setattr(hb, "all_reduce_fn", lambda _ctx, _op: lambda v: v.clamp_max_(peer))
    assert qiskit_adapter._pair_connectivity_budget(count, 8 << 30, device, context) == 8 << 30
    peer = 64 << 20
    with pytest.raises(RuntimeError, match="exact GDB connectivity"):
        qiskit_adapter._pair_connectivity_budget(count, 8 << 30, device, context)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _device: (count * 16 + (512 << 20), 80 << 30)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 2 << 30)
    peer = 8 << 30
    forest_bytes = count * (16 if count < 2**31 else 24)
    if count < 2**31:
        budget = qiskit_adapter._pair_connectivity_budget(count, 8 << 30, device, context)
        assert (
            2 * budget + forest_bytes + connectivity.CONNECTIVITY_HEADROOM_BYTES
            <= count * 16 + (512 << 20)
        )
        assert budget < 8 << 30
    else:
        with pytest.raises(RuntimeError, match="exact GDB connectivity"):
            qiskit_adapter._pair_connectivity_budget(count, 8 << 30, device, context)
    assert qiskit_adapter._pair_connectivity_budget(count, 8 << 30, torch.device("cpu")) == 8 << 30


def test_connectivity_budget_fails_at_the_shared_workspace_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact connectivity fallback rejects one byte below its viable budget."""
    from torch_sci_solver.torch_impl import connectivity

    count = 10_000_000
    minimum = qiskit_adapter._MIN_CONNECTIVITY_FALLBACK_WORKSPACE_BYTES
    forest_bytes = count * 8
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _device: (
            forest_bytes + connectivity.CONNECTIVITY_HEADROOM_BYTES + 2 * minimum,
            80 << 30,
        ),
    )
    assert qiskit_adapter._pair_connectivity_budget(count, 8 << 30, device) == minimum
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda _device: (
            forest_bytes + connectivity.CONNECTIVITY_HEADROOM_BYTES + 2 * minimum - 1,
            80 << 30,
        ),
    )
    with pytest.raises(RuntimeError, match="exact GDB connectivity"):
        qiskit_adapter._pair_connectivity_budget(count, 8 << 30, device)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pressured_pair_fallback_keeps_exact_components_and_cache_ownership(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """Smaller uncached chunks preserve disconnected blocks, seeds and complex weights."""
    from test_cold_seed_blocks import NORB, PAIRS
    from torch_sci_solver.torch_impl import connectivity

    basis = pair_basis_from_arrays(*PAIRS, n_orb=NORB)
    helpers = generate_pair_helpers(
        basis, NORB, block_matvec="off", budget_bytes=1 << 20, use_triton=False
    )
    engine = make_torch_sci_solver(
        device="cpu", mode="gdb", matvec_impl="torch", dtype=dtype, apply_ab_projection=False
    )
    monkeypatch.setattr(connectivity, "is_connected", lambda *_args, **_kw: False)
    diagonal = torch.linspace(-1, 1, basis.n_pairs, dtype=dtype.to_real())
    try:
        reference = engine._pair_blocks(basis, helpers, NORB, diagonal)
        assert reference is not None and reference.n_nonempty == 4
        saved = (helpers._same_spin_cache, helpers._ab_cache, helpers.budget_bytes)
        calls = []
        original = pair_helpers._stream_same_spin_dedup

        def stream(**kw: Any) -> Any:
            calls.append(kw["budget_bytes"])
            assert kw["cache"] is None
            return original(**kw)

        monkeypatch.setattr(qiskit_adapter, "_pair_connectivity_budget", lambda *_args: 32 << 10)
        monkeypatch.setattr(pair_helpers, "_stream_same_spin_dedup", stream)
        actual = engine._pair_blocks(basis, helpers, NORB, diagonal)
        assert actual is not None and calls == [32 << 10] * 4
        for field in ("labels", "minima", "seeds", "trivial", "sizes"):
            assert torch.equal(getattr(actual, field), getattr(reference, field))
        assert saved == (helpers._same_spin_cache, helpers._ab_cache, helpers.budget_bytes)
        vector = torch.randn(basis.n_pairs, dtype=dtype)
        torch.testing.assert_close(actual.weights(vector), reference.weights(vector))
        helpers.release_caches()
        assert helpers._same_spin_cache is not None and helpers._same_spin_cache.used_bytes == 0
        # Rebuilding a cleared cache must enumerate precisely the original graph.
        monkeypatch.setattr(pair_helpers, "_stream_same_spin_dedup", original)
        monkeypatch.setattr(
            qiskit_adapter, "_pair_connectivity_budget", lambda _n, cap, *_args: cap
        )
        rebuilt = engine._pair_blocks(basis, helpers, NORB, diagonal)
        assert rebuilt is not None and torch.equal(rebuilt.labels, reference.labels)
    finally:
        engine.close()
