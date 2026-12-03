"""Positive connectivity certificates preserve the disconnected-block safeguard."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import itertools
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_sci_solver.torch_impl import connectivity as conn


def _pack(values: list[int], limbs: int, device: str = "cpu") -> torch.Tensor:
    """Pack arbitrary-width integers without losing signed limb high bits."""
    return torch.tensor(
        [
            [conn._signed((value >> (64 * limb)) & ((1 << 64) - 1)) for limb in range(limbs)]
            for value in values
        ],
        dtype=torch.int64,
        device=device,
    )


def _oracle(sectors: tuple[list[int], ...]) -> bool:
    """Scalar graph traversal independent of projections and the production probe."""
    if not sectors[0]:
        return True
    reached, frontier = {0}, [0]
    while frontier:
        row = frontier.pop()
        for other in range(len(sectors[0])):
            if other not in reached and sum((s[row] ^ s[other]).bit_count() for s in sectors) <= 4:
                reached.add(other)
                frontier.append(other)
    return len(reached) == len(sectors[0])


def _device() -> str:
    """Validate Triton with the interpreter or a real NVIDIA GPU."""
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "cpu"
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA CUDA is required")
    return "cuda"


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("n_sectors", [1, 2])
@pytest.mark.parametrize("wide", [False, True])
def test_certificates_match_scalar_graphs(
    indexed: bool,
    n_sectors: int,
    wide: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both search strategies match whole-row connectivity, including disconnected pools."""
    monkeypatch.setattr(conn, "_INDEX_MIN_PAIRS", 0 if indexed else 1 << 60)
    orbitals = [0, 1, 2, 63, 64, 127, 128, 129] if wide else list(range(8))
    choices = [sum(1 << bit for bit in occ) for occ in itertools.combinations(orbitals, 3)]
    rng = np.random.default_rng(19)
    for size in (2, 7, 32):
        sectors = tuple([int(x) for x in rng.choice(choices, size)] for _ in range(n_sectors))
        tensors = tuple(_pack(s, 3 if wide else 1) for s in sectors)
        assert conn.is_connected(tensors, (3,) * n_sectors) == _oracle(sectors)


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("colliding", [False, True])
def test_chain_reaches_beyond_direct_hf_neighbors(
    indexed: bool,
    colliding: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A witnessed chain reaches distant rows, preserving the HF seed under permutation."""
    monkeypatch.setattr(conn, "_INDEX_MIN_PAIRS", 0 if indexed else 1 << 60)
    if colliding:
        monkeypatch.setattr(conn, "_MASKS", (0,) * 5)
    chain = [sum(1 << bit for bit in range(start, start + 4)) for start in (0, 2, 4, 6)]
    tensors = (_pack([chain[3], chain[1], chain[0], chain[2]], 1),)
    stats: dict = {}
    assert conn.is_connected(tensors, (4,), stats=stats)
    assert stats["hf_present"] and stats["seed"] == 2
    assert stats["rounds"] == 3 and stats["proved"]


def test_star_is_certified_in_one_pass() -> None:
    """Every direct HF neighbor needs only the initial linear pass."""
    stats: dict = {}
    assert conn.is_connected((_pack([3, 5, 9, 6, 10, 12], 1),), (2,), stats=stats)
    assert stats["rounds"] == 1 and stats["comparisons"] == 5


def test_absent_hf_does_not_insert_a_bridge() -> None:
    """Rows connected through an absent HF determinant still require the fallback."""
    # Each row is a double of HF=15, but the rows are four excitations apart.
    tensors = (_pack([0b00110011, 0b11001100], 1),)
    stats: dict = {}
    assert not conn.is_connected(tensors, (4,), stats=stats)
    assert not stats["hf_present"] and stats["seed"] == 0


def test_spin_marginals_are_not_a_pair_certificate() -> None:
    """A single alpha plus double beta change cannot join two selected pairs."""
    tensors = (_pack([7, 11], 1), _pack([7, 25], 1))
    assert not conn.is_connected(tensors, (3, 3))


@pytest.mark.parametrize("limit", ["memory", "work", "rounds", "frontier"])
def test_incomplete_search_is_only_inconclusive(
    limit: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resource caps cannot promote an incomplete traversal to a connected result."""
    rows = _pack([15, 60, 240, 960], 1)
    kwargs: dict = {}
    if limit == "memory":
        kwargs["budget_bytes"] = 1
    elif limit == "work":
        monkeypatch.setattr(conn, "_MAX_COMPARISONS", 1)
    elif limit == "rounds":
        monkeypatch.setattr(conn, "_MAX_ROUNDS", 1)
    else:
        # A bounded frontier may omit the bridge; that must not invent connectivity.
        rows = _pack([15, 195, 60, 816], 1)
        monkeypatch.setattr(conn, "_INDEX_BYTES", 160)
    result = conn.is_connected((rows,), (4,), **kwargs)
    assert not result


def test_empty_singleton_and_duplicate_rows() -> None:
    """Trivial graphs and repeated representations never require fabricated edges."""
    for values in ([], [7], [7, 7]):
        assert conn.is_connected((_pack(values, 1).reshape(-1, 1),), (3,))


@pytest.mark.parametrize("n_particles", [64, 65, 130])
def test_hf_reference_crosses_full_limbs(n_particles: int) -> None:
    """The canonical reference includes fully occupied signed limbs without shifts by 64."""
    hf = (1 << n_particles) - 1
    excited = hf ^ 1 ^ (1 << (n_particles + 1))
    stats: dict = {}
    assert conn.is_connected((_pack([excited, hf], 3),), (n_particles,), stats=stats)
    assert stats["hf_present"] and stats["seed"] == 1


@pytest.mark.gpu
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("n_sectors", [1, 2])
@pytest.mark.parametrize("limbs", [1, 3])
def test_triton_probes_match_scalar_graphs(
    indexed: bool,
    n_sectors: int,
    limbs: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native discovery covers pair and spinless graphs across signed limb boundaries."""
    device = _device()
    monkeypatch.setattr(conn, "_INDEX_MIN_PAIRS", 0 if indexed else 1 << 60)
    orbitals = list(range(8)) if limbs == 1 else [0, 1, 2, 63, 64, 127, 128, 129]
    values = [sum(1 << bit for bit in occ) for occ in itertools.combinations(orbitals, 3)]
    rng = np.random.default_rng(37)
    for size in (3, 16):
        sectors = tuple([int(x) for x in rng.choice(values, size)] for _ in range(n_sectors))
        tensors = tuple(_pack(s, limbs, device) for s in sectors)
        assert conn.is_connected(tensors, (3,) * n_sectors) == _oracle(sectors)


@pytest.mark.gpu
@pytest.mark.parametrize("n_particles", [64, 65, 130])
def test_triton_hf_reference_crosses_full_limbs(n_particles: int) -> None:
    """GPU reference matching supports fully occupied limbs and a nonzero HF index."""
    device = _device()
    hf = (1 << n_particles) - 1
    excited = hf ^ 1 ^ (1 << (n_particles + 1))
    stats: dict = {}
    assert conn.is_connected((_pack([excited, hf], 3, device),), (n_particles,), stats=stats)
    assert stats["hf_present"] and stats["seed"] == 1 and stats["rounds"] == 1


@pytest.mark.gpu
def test_triton_collision_fallback_and_hf_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unselective projections fall back to direct witnesses without accepting an orphan."""
    device = _device()
    monkeypatch.setattr(conn, "_INDEX_MIN_PAIRS", 0)
    monkeypatch.setattr(conn, "_MASKS", (0,) * 5)
    for values, expected in (([960, 60, 15, 240], True), ([15, 240], False)):
        stats: dict = {}
        assert conn.is_connected((_pack(values, 1, device),), (4,), stats=stats) == expected
        assert stats["hf_present"]


def _distributed_worker(rank: int, path: str) -> None:
    """Share witnessed rows and conservative skip decisions across actual gloo ranks."""
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        context = SimpleNamespace(rank=rank, world_size=2, group=dist.group.WORLD)
        rows = _pack([960, 60, 15, 240], 1)
        assert conn.is_connected((rows,), (4,), context=context)
        assert not conn.is_connected((_pack([15, 240], 1),), (4,), context=context)
        assert not conn.is_connected(
            (rows,), (4,), context=context, budget_bytes=1 if rank == 0 else 1 << 20
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="gloo is required")
def test_distributed_frontier_and_memory_votes(tmp_path) -> None:
    """Global connectedness requires paths witnessed across rank-owned target rows."""
    torch.multiprocessing.spawn(_distributed_worker, args=(str(tmp_path / "group"),), nprocs=2)


@pytest.mark.parametrize("spinless", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_solver_results_and_convergence_are_unchanged(
    spinless: bool,
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connected full solves retain energies, states, vectors and matvec counts exactly."""
    from torch_sci_solver import make_torch_sci_solver

    norb = 5
    rng = np.random.default_rng(91)
    h1 = rng.standard_normal((norb, norb))
    h1 = 0.5 * (h1 + h1.T)
    eri = rng.standard_normal((norb,) * 4)
    eri = (
        sum(
            eri.transpose(p)
            for p in (
                (0, 1, 2, 3),
                (1, 0, 2, 3),
                (0, 1, 3, 2),
                (1, 0, 3, 2),
                (2, 3, 0, 1),
                (3, 2, 0, 1),
                (2, 3, 1, 0),
                (3, 2, 1, 0),
            )
        )
        / 8
    )
    values = np.array([
        sum(1 << bit for bit in occ) for occ in itertools.combinations(range(norb), 2)
    ])
    basis = values if spinless else (np.repeat(values, values.size), np.tile(values, values.size))
    energies, records, states, vectors, convergence = [], [], [], [], []
    original = conn.is_connected
    observed: list[bool] = []

    def observe(*args: object, **kwargs: object) -> bool:
        result = original(*args, **kwargs)
        observed.append(result)
        return result

    for enabled in (True, False):
        monkeypatch.setattr(
            conn, "is_connected", observe if enabled else lambda *_args, **_kw: False
        )
        solver = make_torch_sci_solver(
            device="cpu",
            dtype=dtype,
            davidson_dtype=dtype,
            mode="tpb" if spinless else "gdb",
            apply_ab_projection=False,
            davidson_block_size=8,
            max_davidson_iters=100,
            davidson_tolerance=1e-4,
        )
        finish = solver._solve_other_blocks

        def capture(*args: object, **kwargs: object) -> tuple:
            output = finish(*args, **kwargs)
            records.append(dict(output[1]))
            convergence.append(dict(output[0][2]))
            return output

        monkeypatch.setattr(solver, "_solve_other_blocks", capture)
        result = solver([basis], h1, eri, norb, 2 if spinless else (2, 2))[0].states[0]
        energies.append(result.energy)
        states.append(result.state)
        vectors.append(np.asarray(result.sci_state.amplitudes).copy())
    assert observed and all(observed)
    assert energies[0] == energies[1] and states[0] == states[1]
    np.testing.assert_array_equal(vectors[0], vectors[1])
    for key in ("n_matvecs", "n_blocks", "converged"):
        assert records[0].get(key) == records[1].get(key)
    for key in ("n_matvecs", "converged", "residual_norm", "n_iters"):
        assert convergence[0].get(key) == convergence[1].get(key)
