"""Exact GPU forests retain all components, projections and bounded scratch."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import itertools
import os
import weakref
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from torch_sci_solver.torch_impl import connectivity_triton as native
from torch_sci_solver.torch_impl import hamiltonian_blocks as hb
from torch_sci_solver.torch_impl.pair_helpers import generate_pair_helpers
from torch_sci_solver.torch_impl.pairs import pair_basis_from_arrays
from torch_sci_solver.torch_impl.spinless_helpers import spinless_basis_from_array


def _device() -> torch.device:
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA CUDA is required")
    return torch.device("cuda")


def _values(strings: torch.Tensor) -> list[int]:
    rows = strings.cpu().reshape(strings.shape[0], -1).tolist()
    return [sum((word & ((1 << 64) - 1)) << (64 * k) for k, word in enumerate(row)) for row in rows]


def _oracle(sectors: tuple[list[int], ...]) -> list[int]:
    n = len(sectors[0])
    parent = list(range(n))

    def root(row: int) -> int:
        while parent[row] != row:
            row = parent[row]
        return row

    for u in range(n):
        for v in range(u):
            if sum((sector[u] ^ sector[v]).bit_count() for sector in sectors) <= 4:
                left, right = root(u), root(v)
                parent[max(left, right)] = min(left, right)
    return [root(row) for row in range(n)]


def test_optional_native_forest_keeps_cpu_path() -> None:
    """Ordinary CPU calls never require the optional NVIDIA package."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        assert not native.available(torch.tensor([0, 0], dtype=torch.int64))


@pytest.mark.parametrize("n", [0, 600_000_000, 1_000_000_000, (1 << 31) - 1, 1 << 31])
def test_merge_labels_keep_ids_and_sentinel_exact(n: int) -> None:
    """Narrow labels never overflow the sentinel used for an untouched component."""
    dtype = native._merge_label_dtype(n)
    sentinel = torch.tensor(n, dtype=dtype)
    assert int(sentinel) == n
    assert dtype == (torch.int32 if n < 1 << 31 else torch.int64)


@pytest.mark.parametrize("connected", [False, True])
@pytest.mark.parametrize("wide_labels", [False, True])
def test_merge_host_control_preserves_components_and_bounds_scratch(
    connected: bool, wide_labels: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real merge control flow with exact Torch kernels and a second rank."""
    dtype = torch.int64 if wide_labels else torch.int32
    if wide_labels:
        monkeypatch.setattr(native, "_merge_label_dtype", lambda n: torch.int64)

    def compress(parent: torch.Tensor) -> int:
        while True:
            shortened = parent[parent.to(torch.int64)]
            if torch.equal(shortened, parent):
                break
            parent.copy_(shortened)
        return int((parent == torch.arange(parent.numel())).sum())

    class Kernel:
        def __init__(self, function: Callable[..., None]) -> None:
            self.function = function

        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            return self.function

    def minimum(
        parent: torch.Tensor, labels: torch.Tensor, work: torch.Tensor, _n: int, _block: int
    ) -> None:
        work.scatter_reduce_(0, parent, labels, reduce="amin", include_self=True)

    def expand(parent: torch.Tensor, work: torch.Tensor, _n: int, _block: int) -> None:
        work.copy_(work[parent])

    def different(
        a: torch.Tensor, b: torch.Tensor, counts: torch.Tensor, _n: int, _block: int
    ) -> None:
        counts.zero_()
        counts[0] = (a != b).sum()

    monkeypatch.setattr(
        native, "triton", SimpleNamespace(cdiv=lambda n, b: (n + b - 1) // b), raising=False
    )
    monkeypatch.setattr(native, "compress", compress)
    monkeypatch.setattr(native, "_fill", lambda output, start, stride: output.fill_(start))
    for name, function in (
        ("_component_min_kernel", minimum),
        ("_component_expand_kernel", expand),
        ("_different_kernel", different),
    ):
        monkeypatch.setattr(native, name, Kernel(function), raising=False)
    parent = torch.tensor([0, 0, 2, 2] if connected else [0, 1, 2, 2, 4])
    remote = torch.tensor([0, 1, 1, 3] if connected else [0, 1, 1, 3, 4])
    previous = None

    def reduce(labels: torch.Tensor) -> torch.Tensor:
        nonlocal previous
        assert labels.dtype == dtype
        if previous is None:
            remote_labels = remote.to(dtype)
        else:
            minima = torch.full_like(labels, labels.numel())
            minima.scatter_reduce_(0, remote, previous, reduce="amin", include_self=True)
            remote_labels = minima[remote]
        labels.copy_(torch.minimum(labels, remote_labels))
        previous = labels.clone()
        compress(previous)
        return labels

    monkeypatch.setattr(hb, "all_reduce_fn", lambda context, op: reduce)
    allocate = torch.empty_like
    work_dtypes = []

    def observed(tensor: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        result = allocate(tensor, **kwargs)
        work_dtypes.append(result.dtype)
        return result

    monkeypatch.setattr(torch, "empty_like", observed)
    actual = native.merge_forests(parent, SimpleNamespace(world_size=2))
    assert actual is parent and actual.dtype == torch.int64
    assert actual.tolist() == ([0, 0, 0, 0] if connected else [0, 1, 1, 1, 4])
    assert work_dtypes == ([] if connected else [dtype])


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, 257, 4097])
def test_scan_preserves_zero_counts_and_int64(n: int) -> None:
    """The multi-level scan keeps empty rows and counts beyond int32 exactly."""
    device = _device()
    values = torch.arange(n, device=device, dtype=torch.int64).remainder(5)
    values[0] = 1 << 33
    expected = values.cumsum(0)
    total = native._scan(values)
    torch.testing.assert_close(values, expected, atol=0, rtol=0)
    assert total == int(expected[-1])


@pytest.mark.gpu
def test_atomic_union_handles_chains_contention_and_duplicates() -> None:
    """Concurrent joins find canonical minima for every component without merging an orphan."""
    device = _device()
    generator = torch.Generator().manual_seed(71)
    u = torch.randint(0, 96, (1024,), generator=generator).to(device)
    v = torch.randint(0, 96, (1024,), generator=generator).to(device)
    parent = torch.arange(100, dtype=torch.int64, device=device)
    parent = native.union_edges(parent, u, v)
    assert parent[:96].tolist() == [0] * 96
    assert parent[96:].tolist() == list(range(96, 100))
    native.union_edges(parent, torch.tensor([95], device=device), torch.tensor([98], device=device))
    assert int(parent[98]) == 0 and int(parent[97]) == 97
    torch.testing.assert_close(native.union_edges(parent, u[:0], v[:0]), parent, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
def test_labels_preserve_order_singletons_and_swap(swapped: bool, indexed: bool) -> None:
    """Label conversion agrees with the portable definition even under a nontrivial permutation."""
    device = _device()
    forest = torch.tensor([0, 0, 0, 3, 4, 4, 6, 7, 7, 7], device=device)
    snapshot = forest.clone()
    swap = torch.tensor([3, 4, 9, 0, 1, 8, 7, 6, 5, 2], device=device) if swapped else None
    index = torch.tensor([9, 0, 6, 3], device=device) if indexed else None
    expected = hb.graph_block_labels(
        snapshot.cpu(),
        swap=None if swap is None else swap.cpu(),
        index=None if index is None else index.cpu(),
    )
    actual = native.graph_block_labels(forest, swap=swap, index=index)
    assert actual[1] == expected[1]
    torch.testing.assert_close(actual[0].cpu(), expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)
    torch.testing.assert_close(forest, snapshot, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["cross", "alpha-double", "beta-double", "disconnected"])
@pytest.mark.parametrize("pairwise", [False, True])
def test_all_excitation_channels_preserve_exact_components(
    kind: str,
    pairwise: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Doubles and cross-spin bridges are found when singles cannot finish the graph."""
    device = _device()
    layout = native._layout
    monkeypatch.setattr(native, "_layout", lambda *args: (layout(*args)[0], pairwise, 1))
    a, b = {
        "cross": ([7, 11], [7, 11]),
        "alpha-double": ([7, 25], [7, 7]),
        "beta-double": ([7, 7], [7, 25]),
        "disconnected": ([7, 25], [7, 11]),
    }[kind]
    basis = pair_basis_from_arrays(a, b, n_orb=6, device=device)
    helpers = generate_pair_helpers(basis, 6, budget_bytes=64 << 10)
    stats: dict = {}
    actual = native.pair_components(helpers, stats=stats)
    expected = _oracle((_values(basis.alpha_of_pair), _values(basis.beta_of_pair)))
    assert actual.tolist() == expected
    assert stats["components"] == len(set(expected))
    assert (
        stats["channels"]
        == {"cross": 5, "alpha-double": 3, "beta-double": 4, "disconnected": 5}[kind]
    )
    assert helpers._ab_cache is None or not helpers._ab_cache.entries


@pytest.mark.gpu
@pytest.mark.parametrize("norb", [8, 64, 130])
@pytest.mark.parametrize("pairwise", [False, True])
def test_pair_discovery_matches_scalar_graphs(
    norb: int,
    pairwise: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both lookup strategies retain signed high bits and shared-spectator membership."""
    device = _device()
    layout = native._layout
    monkeypatch.setattr(native, "_layout", lambda *args: (layout(*args)[0], pairwise, 1))
    monkeypatch.setattr(native, "_SOURCE_ROWS", 3)
    monkeypatch.setattr(native, "_CHECKPOINT_ROWS", 6)
    orbitals = (
        list(range(8))
        if norb == 8
        else ([0, 1, 2, 60, 62, 63] if norb == 64 else [0, 1, 63, 64, 127, 129])
    )
    choices = [sum(1 << p for p in occ) for occ in itertools.combinations(orbitals, 3)]
    rng = np.random.default_rng(14)
    if norb == 8:
        a, b = (list(rng.choice(choices, size=24)) for _ in range(2))
    else:
        a = [
            sum(1 << p for p in occ)
            for occ in (
                orbitals[:3],
                [orbitals[0], orbitals[1], orbitals[-1]],
                [orbitals[0], orbitals[-2], orbitals[-1]],
            )
        ]
        b = [a[0]] * len(a)
    basis = pair_basis_from_arrays(
        np.array(a, dtype=object), np.array(b, dtype=object), n_orb=norb, device=device
    )
    helpers = generate_pair_helpers(basis, norb, budget_bytes=64 << 10)
    forest = native.pair_components(helpers)
    assert forest.tolist() == _oracle((_values(basis.alpha_of_pair), _values(basis.beta_of_pair)))


@pytest.mark.gpu
@pytest.mark.parametrize("norb", [8, 130])
def test_spinless_components_match_exact_graph(norb: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Flat strings need no alpha/beta interpretation and retain distant disconnected groups."""
    device = _device()
    orbitals = range(8) if norb == 8 else [0, 1, 2, 63, 64, 65, 127, 129]
    values = [sum(1 << p for p in occ) for occ in itertools.combinations(orbitals, 3)]
    basis = spinless_basis_from_array(values[::3], norb, 3, device=device)
    monkeypatch.setattr(native, "_SOURCE_ROWS", 4)
    forest = native.string_components(basis.dets, norb, 3, budget_bytes=64 << 10)
    assert forest.tolist() == _oracle((_values(basis.dets),))
    assert native.string_components(basis.dets, norb, 3, budget_bytes=1) is None


@pytest.mark.gpu
@pytest.mark.parametrize("values", [[], [7], [7, 25], [7, 56]])
def test_flat_empty_singleton_doubles_and_orphans(values: list[int]) -> None:
    """Flat analysis retains trivial graphs, double-only bridges and isolated components."""
    strings = torch.tensor(values, dtype=torch.int64, device=_device()).reshape(-1, 1)
    forest = native.string_components(strings, 6, 3, budget_bytes=64 << 10)
    assert forest.tolist() == _oracle((values,))
    labels, count, trivial = native.graph_block_labels(forest)
    assert count == len(set(forest.tolist())) and labels.numel() == len(values)
    assert trivial.tolist() == ([False] if values == [7, 25] else [True] * count)


@pytest.mark.gpu
def test_forest_scratch_is_bounded_and_not_retained(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live allocations stay within parent plus the scratch cap and leave no new memo payload."""
    device = _device()
    choices = [sum(1 << p for p in occ) for occ in itertools.combinations(range(8), 3)]
    basis = pair_basis_from_arrays(choices, choices[::-1], n_orb=8, device=device)
    budget = 64 << 10
    helpers = generate_pair_helpers(basis, 8, budget_bytes=budget)
    live, peak = {}, [0]

    def observed(original):
        def allocate(*args, **kwargs):
            result = original(*args, **kwargs)
            key = id(result)
            live[key] = result.numel() * result.element_size()
            weakref.finalize(result, live.pop, key)
            peak[0] = max(peak[0], sum(live.values()))
            return result

        return allocate

    monkeypatch.setattr(torch, "empty", observed(torch.empty))
    monkeypatch.setattr(torch, "empty_like", observed(torch.empty_like))
    forest = native.pair_components(helpers)
    assert peak[0] <= forest.numel() * 8 + budget
    assert sum(live.values()) == forest.numel() * 8


@pytest.mark.gpu
def test_oversized_cross_neighbor_row_defers_before_allocating_forest() -> None:
    """A single large cross-spin row cannot silently exceed a small scratch budget."""
    device = _device()
    hf = (1 << 64) - 1
    values = [
        hf ^ (1 << remove) ^ (1 << create) for remove in range(64) for create in range(64, 128)
    ]
    basis = pair_basis_from_arrays(
        np.array(values, dtype=object),
        np.array(values[::-1], dtype=object),
        n_orb=128,
        device=device,
    )
    helpers = generate_pair_helpers(basis, 128, budget_bytes=32 << 10)
    assert native.pair_components(helpers) is None


def _distributed_worker(rank: int, path: str, cuda: bool, wide_labels: bool) -> None:
    import torch.distributed as dist

    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=90),
    )
    try:
        if wide_labels:
            native._merge_label_dtype = lambda n: torch.int64
        context = SimpleNamespace(rank=rank, world_size=4, group=dist.group.WORLD, device=device)
        edges = [([0, 5], [5, 6]), ([2], [6]), ([1], [2]), ([7], [8])][rank]
        parent = torch.arange(10, dtype=torch.int64, device=device)
        native.union_edges(
            parent, torch.tensor(edges[0], device=device), torch.tensor(edges[1], device=device)
        )
        native.merge_forests(parent, context)
        assert parent.tolist() == [0, 0, 0, 3, 4, 0, 0, 7, 7, 9]
        assert parent.dtype == torch.int64
        # No rank has a connected local forest, but their union is a chain.
        parent = torch.arange(9, dtype=torch.int64, device=device)
        native.union_edges(
            parent,
            torch.tensor([2 * rank, 2 * rank + 1], device=device),
            torch.tensor([2 * rank + 1, 2 * rank + 2], device=device),
        )
        assert native.compress(parent) > 1
        allocate = torch.empty_like
        work_dtypes = []

        def observed(tensor: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            result = allocate(tensor, **kwargs)
            work_dtypes.append(result.dtype)
            return result

        torch.empty_like = observed
        try:
            native.merge_forests(parent, context)
        finally:
            torch.empty_like = allocate
        assert parent.tolist() == [0] * 9 and parent.dtype == torch.int64
        assert not work_dtypes  # the initial collective already proved connectivity
        basis = pair_basis_from_arrays([7, 11], [7, 11], n_orb=6, device=device)
        helpers = generate_pair_helpers(basis, 6, budget_bytes=(32 << 10) * (rank + 1))
        assert native._workspace(helpers.budget_bytes, basis.device, context) == 32 << 10
        assert native.pair_components(helpers, context=context).tolist() == [0, 0]
        helpers = replace(helpers, budget_bytes=1 if rank == 2 else 64 << 10)
        assert native.pair_components(helpers, context=context) is None
    finally:
        dist.destroy_process_group()


@pytest.mark.gpu
@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="gloo is required")
@pytest.mark.parametrize("wide_labels", [False, True])
def test_distributed_exact_merge_and_collective_checkpoints(tmp_path, wide_labels: bool) -> None:
    """Empty rank work and transitive cross-rank bridges cannot cause premature exit or deadlock."""
    _device()
    cuda = os.environ.get("TRITON_INTERPRET") != "1"
    if cuda and (torch.cuda.device_count() < 4 or not torch.distributed.is_nccl_available()):
        pytest.skip("Four NVIDIA devices and NCCL are required")
    torch.multiprocessing.spawn(
        _distributed_worker, args=(str(tmp_path / "forest"), cuda, wide_labels), nprocs=4
    )


@pytest.mark.gpu
def test_labels_with_many_components_cross_scan_tiles() -> None:
    """Many roots, isolated rows and mirrored labels retain the portable component ordering."""
    device = _device()
    forest = torch.arange(4097, dtype=torch.int64, device=device)
    forest[:3584] = forest[:3584] // 7 * 7
    swap = torch.randperm(forest.numel(), generator=torch.Generator().manual_seed(3)).to(device)
    expected = hb.graph_block_labels(forest.cpu(), swap=swap.cpu())
    actual = native.graph_block_labels(forest, swap=swap)
    assert actual[1] == expected[1]
    torch.testing.assert_close(actual[0].cpu(), expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[2], expected[2], atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("spinless", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_native_solver_keeps_disconnected_block_energies_and_convergence(
    spinless: bool,
    dtype: torch.dtype,
    device_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native analysis must preserve full solves, including the other-block safeguard."""
    device = torch.device("cpu") if device_name == "cpu" else _device()
    if device_name == "cuda" and device.type != "cuda":
        pytest.skip("Full native solver dispatch requires a real NVIDIA device")
    from test_cold_seed_blocks import NELEC, NORB, PAIRS, STRS, _counter_integrals
    from torch_sci_solver import make_torch_sci_solver

    h1, eri = _counter_integrals()
    basis = STRS if spinless else PAIRS
    particles = NELEC[0] if spinless else NELEC
    ready = native._ready
    results, records, convergence, used = [], [], [], []
    for enabled in (True, False):

        def observed(*args, **kwargs):
            result = ready(*args, **kwargs) if enabled else False
            used.append(result)
            return result

        monkeypatch.setattr(native, "_ready", observed)
        solver = make_torch_sci_solver(
            device=device,
            dtype=dtype,
            davidson_dtype=dtype,
            mode="gdb",
            matvec_impl="batched",
            apply_ab_projection=not spinless,
            davidson_block_size=4 if spinless else 8,
            max_davidson_iters=50,
            davidson_tolerance=1e-4,
        )
        finish = solver._solve_other_blocks

        def capture(*args: object, **kwargs: object) -> tuple:
            output = finish(*args, **kwargs)
            records.append(dict(output[1]))
            convergence.append(dict(output[0][2]))
            return output

        monkeypatch.setattr(solver, "_solve_other_blocks", capture)
        torch.manual_seed(71)
        results.append(solver([basis], h1, eri, NORB, particles)[0].states[0])
    assert len(records) == len(convergence) == 2 and records[0]["n_blocks"] > 1
    if device.type == "cuda":
        assert any(used)
    energy_atol, vector_atol = (2e-6, 1e-5) if dtype == torch.float32 else (1e-12, 1e-10)
    assert results[0].energy == pytest.approx(results[1].energy, rel=0, abs=energy_atol)
    vectors = [np.asarray(result.sci_state.amplitudes) for result in results]
    phase = 1 if np.vdot(*vectors).real >= 0 else -1
    np.testing.assert_allclose(vectors[0], phase * vectors[1], atol=vector_atol, rtol=0)
    assert results[0].state == results[1].state == "converged"
    assert records[0]["n_blocks"] == records[1]["n_blocks"]
    assert convergence[0]["n_matvecs"] == convergence[1]["n_matvecs"]
    for info in convergence:
        assert info["converged"] and info["final_residual_norm"] < 1e-4
