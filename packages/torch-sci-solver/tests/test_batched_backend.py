"""The Torch backend and its legacy alias disable all custom Triton kernels."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import itertools
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch_sci_solver import make_torch_sci_solver
from torch_sci_solver.torch_impl import connectivity as certificate
from torch_sci_solver.torch_impl import connectivity_triton as native
from torch_sci_solver.torch_impl import hamiltonian_blocks as forests
from torch_sci_solver.torch_impl import mult_pair_blocks as blocks
from torch_sci_solver.torch_impl import mult_pair_moves_triton as moves


@pytest.fixture
def forbid_native(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make optional kernels look available but fail if any native entry point is used."""

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("The batched backend called a Triton entry point")

    monkeypatch.setattr(native, "available", lambda *_args: True)
    monkeypatch.setattr(moves, "moves_available", lambda *_args: True)
    monkeypatch.setattr(moves, "enumerate_moves", forbidden)
    for name in (
        "pair_components",
        "string_components",
        "compress",
        "union_edges",
        "merge_forests",
        "graph_block_labels",
    ):
        monkeypatch.setattr(native, name, forbidden)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.usefixtures("forbid_native")
def test_torch_move_discovery_overrides_available_native_kernels(
    order: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPU dispatch eligibility cannot override the caller's Torch-only choice."""
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _tensor: True))
    strings = torch.tensor([3, 5, 6, 9, 10, 12])
    uids = torch.arange(strings.numel())
    discover = blocks._single_moves if order == 1 else blocks._double_moves
    result = discover(
        uids,
        uids,
        strings,
        n_orb=4,
        n_particles=2,
        spin_offset=0,
        use_triton=False,
    )
    assert result is not None and result[0].numel() == (24 if order == 1 else 6)
    for source, target, *labels in zip(*(part.tolist() for part in result)):
        mask = sum(1 << (label // 2) for label in labels)
        assert int(strings[source]) ^ mask == int(strings[target])


@pytest.mark.usefixtures("forbid_native")
def test_torch_forest_helpers_override_available_native_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Union, compression, rank merging and labels retain exact Torch components."""
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _tensor: True))
    edges = [(torch.tensor([0, 1, 3]), torch.tensor([1, 2, 4]))]
    parent = forests.edge_forest(6, edges, use_triton=False)
    assert parent.tolist() == [0, 0, 0, 3, 3, 5]
    compressed = forests._compress(torch.tensor([0, 0, 1, 3, 3, 5]), use_triton=False)
    torch.testing.assert_close(compressed, parent, atol=0, rtol=0)
    context = SimpleNamespace(world_size=2, device=torch.device("cpu"))
    monkeypatch.setattr(forests, "all_reduce_fn", lambda *_args: lambda tensor: tensor)
    merged = forests.merge_rank_forests(parent, context, use_triton=False)
    labels, count, trivial = forests.graph_block_labels(merged, use_triton=False)
    assert labels.tolist() == [0, 0, 0, 1, 1, 2]
    assert count == 3 and trivial.tolist() == [False, False, True]


def test_torch_certificate_does_not_use_native_interpreter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The native certificate stays disabled even when the Triton interpreter is requested."""
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(certificate, "_HAVE_TRITON", True)
    assert certificate.is_connected((torch.tensor([3, 5, 12]),), (2,), use_triton=False)


@pytest.mark.parametrize("spinless", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("matvec_impl", ["torch", "batched"])
@pytest.mark.usefixtures("forbid_native")
def test_batched_solve_keeps_move_discovery_and_components_on_torch(
    spinless: bool,
    device: str,
    matvec_impl: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Complete solves keep backend ownership through helpers and exact component analysis."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    calls: list[str] = []

    def observe(name: str, original: Any) -> Any:
        def checked(*args: Any, **kwargs: Any) -> Any:
            assert kwargs.get("use_triton") is False, name
            calls.append(name)
            return original(*args, **kwargs)

        return checked

    for name in ("_single_moves", "_double_moves"):
        monkeypatch.setattr(blocks, name, observe(name, getattr(blocks, name)))
    for name in ("edge_forest", "merge_rank_forests", "graph_block_labels"):
        monkeypatch.setattr(forests, name, observe(name, getattr(forests, name)))

    def defer_certificate(*_args: Any, **kwargs: Any) -> bool:
        assert kwargs.get("use_triton") is False
        calls.append("certificate")
        return False

    monkeypatch.setattr(certificate, "is_connected", defer_certificate)
    norb = 4
    strings = np.array([
        sum(1 << bit for bit in occ) for occ in itertools.combinations(range(norb), 2)
    ])
    basis = (
        strings
        if spinless
        else (
            np.repeat(strings, len(strings)),
            np.tile(strings, len(strings)),
        )
    )
    solver = make_torch_sci_solver(
        mode="tpb" if spinless else "gdb",
        device=device,
        matvec_impl=matvec_impl,
        gdb_kwargs=None if spinless else {"block_matvec": "on"},
        apply_ab_projection=False,
        davidson_tolerance=1e-8,
        davidson_block_size=4,
    )
    state = solver(
        [basis],
        np.diag(np.arange(norb, dtype=float)),
        np.zeros((norb,) * 4),
        norb,
        2 if spinless else (2, 2),
    )[0].states[0]
    assert state.state == "converged"
    assert state.energy == pytest.approx(1.0 if spinless else 2.0, abs=1e-12)
    if spinless:
        assert "certificate" in calls and "edge_forest" in calls
    else:
        # A full Cartesian product with connected halves is proven on the
        # string forests, so the pair-level certificate/forest analysis is
        # skipped; the per-half label pass still runs on Torch.
        assert "graph_block_labels" in calls
    if not spinless:
        assert "_single_moves" in calls and "_double_moves" in calls
