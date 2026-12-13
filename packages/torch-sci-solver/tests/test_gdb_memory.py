"""Memory regressions for Davidson, GDB setup, enumeration inputs and distributed exchange."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import weakref
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch_sci_solver.torch_impl.distributed_pairs_tile as dpt
from test_distributed_pairs import _init_gloo, _init_vector_worker, _run_spawned
from test_distributed_pairs_tile import _FullVectorExchange, _tile_operator_worker
from test_distributed_solver import _synthetic_h4
from test_mult_pair_blocks import _complex_integrals, _real_integrals
from test_pair_blocks import _full_product, _tier_blocks
from test_pair_setup_memory import _basis as _multilimb_basis
from test_pair_tiled_postprocess import _check as _check_observables
from test_pair_tiled_postprocess import _reference as _reference_observables
from torch_sci_solver import make_torch_sci_solver
from torch_sci_solver.torch_impl import distributed_davidson as davidson
from torch_sci_solver.torch_impl import (
    distributed_pairs,
    distributed_pairs_tile,
    mult_pair_blocks,
    mult_pairs,
    pair_blocks,
    pair_helpers,
    pair_tiles,
    pairs,
    qiskit_adapter,
)
from torch_sci_solver.torch_impl import distributed_solver as solver
from torch_sci_solver.torch_impl.davidson import SEED_NOISE_SCALE
from torch_sci_solver.torch_impl.distributed_davidson import DistributedContext
from torch_sci_solver.torch_impl.distributed_solver import _prepare_pair_nccl
from torch_sci_solver.torch_impl.integrals import TorchIntegrals
from torch_sci_solver.torch_impl.mult_pairs import make_diag_terms_pair_torch, mult_pair_torch
from torch_sci_solver.torch_impl.pair_helpers import generate_pair_helpers
from torch_sci_solver.torch_impl.pair_tiles import PairTileBounds, pair_tile_bounds
from torch_sci_solver.torch_impl.pairs import PairBasis, pair_basis_from_arrays

# Compact persistent metadata and pair-count ownership


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (10_000_000, torch.int64),
        (16_777_215, torch.int64),
        (16_777_216, torch.int32),
        (2**31 - 1, torch.int32),
        (2**31, torch.int64),
    ],
)
def test_pair_index_storage_bounds(count: int, expected: torch.dtype) -> None:
    """Keep small bases unchanged and include the terminal CSR offset in the range guard."""
    assert pairs._pair_index_dtype(count) == expected


def test_compact_uids_keep_large_pair_keys_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """UID products above int32 remain exact across bounded key-construction chunks."""
    monkeypatch.setattr(pairs, "_PAIR_KEY_CHUNK_ELEMENTS", 2)
    alpha = torch.tensor([0, 50_000, 100_000, 2**31 - 2], dtype=torch.int32)
    beta = torch.tensor([0, 30_000, 40_000, 2**31 - 2], dtype=torch.int32)
    expected = alpha.to(torch.int64) * (2**31 - 1) + beta
    actual = pairs._pair_keys_from_uids(alpha, beta, 2**31 - 1)
    assert actual.dtype == torch.int64
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("layout", ["tier", "irregular", "multilimb", "collision"])
@pytest.mark.parametrize("bounded", [False, True])
def test_compact_pair_tables_preserve_values_and_sharing(
    monkeypatch: pytest.MonkeyPatch, layout: str, bounded: bool
) -> None:
    """Halve index storage without narrowing occupations, keys or streamed table payloads."""
    reference = _block_index_basis(layout)
    monkeypatch.setattr(pairs, "_PAIR_INDEX_MIN_BYTES", 0)
    monkeypatch.setattr(pairs, "_PAIR_KEY_CHUNK_ELEMENTS", 3)
    if bounded:
        monkeypatch.setattr(pair_blocks, "_PAIR_SORT_LABEL_BYTES", 0)
        monkeypatch.setattr(pair_blocks, "_CSR_SETUP_MIN_BYTES", 0)
        monkeypatch.setattr(pair_blocks, "_CSR_SETUP_CHUNK_ELEMENTS", 3)
        monkeypatch.setattr(pair_blocks, "_PAIR_INDEX_CHUNK_ELEMENTS", 3)
    compact = _block_index_basis(layout)
    for name in (
        "alpha_uid_of_pair",
        "beta_uid_of_pair",
        "partners_of_alpha_offsets",
        "partners_of_beta_offsets",
        "partners_of_alpha_pair_idx",
        "partners_of_beta_pair_idx",
        "partners_of_alpha_beta_uid",
        "partners_of_beta_alpha_uid",
    ):
        actual, original = getattr(compact, name), getattr(reference, name)
        assert actual.dtype == torch.int32
        assert actual.element_size() * 2 == original.element_size()
        assert torch.equal(actual, original)
    for name in ("alpha_of_pair", "beta_of_pair", "unique_alphas", "unique_betas"):
        assert getattr(compact, name).dtype == torch.int64
        assert torch.equal(getattr(compact, name), getattr(reference, name))
    assert compact.partners_of_alpha_beta_uid is compact.beta_uid_of_pair
    norb = 70 if layout == "multilimb" else 6
    helpers = generate_pair_helpers(compact, norb, block_matvec="on", use_triton=False)
    original_helpers = generate_pair_helpers(reference, norb, block_matvec="on", use_triton=False)
    assert helpers.alpha_uid_of_pair is compact.alpha_uid_of_pair
    assert helpers.partners_a_pair_idx is compact.partners_of_alpha_pair_idx
    assert helpers.partners_a_spectator_key is helpers.pair_keys
    assert helpers.pair_keys.dtype == torch.int64
    assert torch.equal(helpers.pair_keys, original_helpers.pair_keys)
    assert torch.equal(helpers.partners_b_spectator_key, original_helpers.partners_b_spectator_key)
    assert helpers.blocks is not None and original_helpers.blocks is not None
    assert helpers.blocks.stats["block_bytes"] < original_helpers.blocks.stats["block_bytes"]
    for axis in ("by_alpha", "by_beta"):
        for actual, original in zip(
            getattr(helpers.blocks, axis).groups,
            getattr(original_helpers.blocks, axis).groups,
            strict=True,
        ):
            assert actual.pair_idx.dtype == torch.int32
            assert torch.equal(actual.pair_idx, original.pair_idx)
    if layout != "multilimb":
        for method in ("asingles", "adoubles", "bsingles", "bdoubles", "ab_doubles"):
            for chunk in getattr(helpers, method)():
                assert all(value.dtype == torch.int64 for value in chunk.values())


def test_pair_count_cuts_ignore_unique_string_cap() -> None:
    """Two dense strings need different slabs even when most strings have few partners."""
    weights = torch.tensor([100, 100, 1, 1, 1, 1, 1, 1], dtype=torch.float64)
    capped = davidson.partition_tiles(8, 1, 2, grid=(2, 1), row_weights=weights)
    cut = capped.grid.alpha_bounds[0][1]
    previous_peak = max(float(weights[:cut].sum()), float(weights[cut:].sum()))
    cuts = pair_tiles._pair_axis_boundaries(weights, 2)
    current_peak = max(float(weights[a:b].sum()) for a, b in zip(cuts, cuts[1:]))
    assert cuts == [0, 1, 8]
    assert current_peak == 106 and previous_peak == 201
    assert pair_tiles._pair_axis_boundaries(torch.zeros(3), 4) == [0, 0, 1, 2, 3]
    assert pair_tiles._pair_axis_boundaries(torch.ones(1), 4) == [0, 0, 0, 1, 1]


@pytest.mark.parametrize("layout", ["tier", "irregular", "multilimb", "collision"])
def test_pair_partition_counts_exact_ownership_without_pair_labels(layout: str) -> None:
    """Cartesian intersection counts match brute ownership and never increase the largest tile."""
    basis = _block_index_basis(layout)
    helpers = generate_pair_helpers(basis, 70 if layout == "multilimb" else 6, block_matvec="on")
    rows, cols = pair_tiles.pair_axis_weights(helpers)
    legacy = davidson.partition_tiles(
        helpers.m_alpha, helpers.m_beta, 8, grid=(2, 4), row_weights=rows, col_weights=cols
    )
    current = pair_tiles.pair_tile_partition(helpers, 8, grid=(2, 4))
    for partition in (legacy, current):
        expected = max(pair_tile_bounds(partition, basis, rank).local_size for rank in range(8))
        assert pair_tiles._pair_max_tile_size(helpers.blocks.by_beta, partition) == expected
    assert pair_tiles._pair_max_tile_size(helpers.blocks.by_beta, current) <= (
        pair_tiles._pair_max_tile_size(helpers.blocks.by_beta, legacy)
    )


def test_pair_partition_rejects_worse_joint_ownership() -> None:
    """Better axis margins must not enlarge a correlated pair tile from four to five entries."""
    strings = np.array([3, 5, 9, 6, 10, 12])
    basis = pair_basis_from_arrays(
        strings[[0, 0, 0, 0, 1, 2, 2, 2, 3, 3, 3, 4]],
        strings[[0, 3, 4, 5, 2, 1, 3, 5, 0, 1, 3, 5]],
    )
    helpers = generate_pair_helpers(basis, 4, block_matvec="on")
    rows, cols = pair_tiles.pair_axis_weights(helpers)
    legacy = davidson.partition_tiles(
        helpers.m_alpha, helpers.m_beta, 4, grid=(2, 2), row_weights=rows, col_weights=cols
    )
    candidate = davidson.TilePartition.from_boundaries(
        helpers.m_alpha,
        helpers.m_beta,
        pair_tiles._pair_axis_boundaries(rows, 2),
        pair_tiles._pair_axis_boundaries(cols, 2),
    )
    assert pair_tiles._pair_max_tile_size(helpers.blocks.by_beta, legacy) == 4
    assert pair_tiles._pair_max_tile_size(helpers.blocks.by_beta, candidate) == 5
    chosen = pair_tiles.pair_tile_partition(helpers, 4, grid=(2, 2))
    assert chosen.grid == legacy.grid


def _compact_tile_worker(
    rank: int, world_size: int, complex_values: bool, init_file: str, out_file: str
) -> None:
    """Exercise compact metadata and uncapped ownership with real staged collectives."""
    pairs._PAIR_INDEX_MIN_BYTES = 0
    pair_blocks._PAIR_SORT_LABEL_BYTES = 0
    _init_gloo(rank, world_size, init_file)
    try:
        basis = _block_index_basis("tier")
        helpers = generate_pair_helpers(basis, 6, block_matvec="on", use_triton=False)
        integrals = _complex_integrals(6) if complex_values else _real_integrals(6)
        dtype = torch.complex128 if complex_values else torch.float64
        vector = torch.randn(
            basis.n_pairs, dtype=dtype, generator=torch.Generator().manual_seed(97)
        )
        diagonal = make_diag_terms_pair_torch(basis, 6, integrals)
        expected = mult_pair_torch(diagonal, vector, basis, helpers, 6, integrals)
        partition = pair_tiles.pair_tile_partition(helpers, world_size, grid=(2, 2))
        bounds = pair_tile_bounds(partition, basis, rank)
        operator = dpt.LocalPairTileOperator(
            diagonal[bounds.pair_index],
            basis,
            helpers,
            6,
            integrals,
            bounds,
            partition,
            rank=rank,
            world_size=world_size,
        )
        torch.testing.assert_close(
            operator(vector[bounds.pair_index]), expected[bounds.pair_index], rtol=1e-12, atol=1e-11
        )
        assert all(stage.dtype == torch.int64 for stage in operator._needed_stages)
        assert all(
            a.data_ptr() == b.data_ptr()
            for a, b in zip(operator._needed_stages, operator._exchange.needed, strict=True)
        )
        reference = _reference_observables(basis, helpers, 6, vector)
        _check_observables(operator, bounds, vector, reference, helpers, f"compact rank={rank}")
        if rank == 0:
            Path(out_file).write_text("ok")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("complex_values", [False, True])
def test_compact_tiled_matvec_and_observables_gloo(tmp_path: Path, complex_values: bool) -> None:
    """Four-rank real and complex Hamiltonians preserve matvecs, RDMs and spin diagnostics."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("Gloo is unavailable")
    _run_spawned(_compact_tile_worker, 4, (complex_values,), tmp_path, "compact_tile")


@pytest.mark.gpu
@pytest.mark.parametrize("complex_values", [False, True])
def test_compact_cuda_matvec_and_connectivity(
    monkeypatch: pytest.MonkeyPatch, complex_values: bool
) -> None:
    """Native move discovery and exact pair connectivity accept compact UID and CSR tables."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    pytest.importorskip("triton")
    from test_connectivity_triton import _oracle
    from torch_sci_solver.torch_impl import connectivity_triton

    reference = _block_index_basis("tier")
    cpu_integrals = _complex_integrals(6) if complex_values else _real_integrals(6)
    cpu_helpers = generate_pair_helpers(reference, 6, block_matvec="off", use_triton=False)
    dtype = torch.complex128 if complex_values else torch.float64
    vector = torch.randn(
        reference.n_pairs, dtype=dtype, generator=torch.Generator().manual_seed(37)
    )
    diagonal = make_diag_terms_pair_torch(reference, 6, cpu_integrals)
    expected = mult_pair_torch(diagonal, vector, reference, cpu_helpers, 6, cpu_integrals)
    monkeypatch.setattr(pairs, "_PAIR_INDEX_MIN_BYTES", 0)
    monkeypatch.setattr(pair_blocks, "_PAIR_SORT_LABEL_BYTES", 0)
    basis = pair_basis_from_arrays(
        reference.alpha_of_pair.numpy(), reference.beta_of_pair.numpy(), n_orb=6, device="cuda"
    )
    helpers = generate_pair_helpers(basis, 6, block_matvec="on", budget_bytes=1 << 20)
    integrals = (
        _complex_integrals(6, device="cuda")
        if complex_values
        else _real_integrals(6, device="cuda")
    )
    actual = mult_pair_torch(
        diagonal.cuda(), vector.cuda(), basis, helpers, 6, integrals, triton_matvec=True
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-11, atol=1e-10)
    parent = connectivity_triton.pair_components(helpers)
    assert parent is not None
    expected_forest = _oracle((reference.alpha_of_pair.tolist(), reference.beta_of_pair.tolist()))
    assert parent.cpu().tolist() == expected_forest


# Davidson workspaces

DTYPES = (torch.float32, torch.float64, torch.complex64, torch.complex128)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("count", [0, 8, 9, 29])
@pytest.mark.parametrize("salt", [0, -17])
@pytest.mark.parametrize("layout", ["strided", "range"])
def test_local_seed_noise_matches_full_hash_with_bounded_chunks(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    count: int,
    salt: int,
    layout: str,
) -> None:
    """Keep exact hash values across chunk boundaries, signs, salts and storage dtypes."""
    device = torch.device("cpu")
    if layout == "range":
        indices = range(2**62, 2**62 + 3 * count, 3)
        full = torch.tensor(list(indices), dtype=torch.int64)
    else:
        storage = torch.tensor([-(2**63), -31, 0, 2**63 - 1] * (count + 1), dtype=torch.int64)
        indices = storage[: 2 * count : 2]
        full = indices.clone()
    original_hash = davidson.hash_uniform
    expected = SEED_NOISE_SCALE * original_hash(full, salt=salt).to(dtype)
    sizes = []

    def checked_hash(index: torch.Tensor, *, salt: int = 0) -> torch.Tensor:
        sizes.append(index.numel())
        return original_hash(index, salt=salt)

    monkeypatch.setattr(davidson, "_SEED_CHUNK_MIN_BYTES", 64)
    monkeypatch.setattr(davidson, "_SEED_CHUNK_ENTRIES", 7)
    monkeypatch.setattr(davidson, "hash_uniform", checked_hash)
    result = davidson._local_seed_noise(
        indices, device=device, dtype=dtype, salt=salt, scale=SEED_NOISE_SCALE
    )
    assert torch.equal(result, expected)
    assert result.dtype == dtype
    assert result.device == device
    expected_sizes = [count] if count <= 8 else [min(7, count - i) for i in range(0, count, 7)]
    assert sizes == expected_sizes


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("index_device", ["cpu", "cuda"])
@pytest.mark.gpu
def test_local_seed_noise_cuda_matches_full_hash(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, index_device: str
) -> None:
    """Bound CUDA hash inputs while preserving both host-index and device-index seeds."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = torch.device("cuda", 0)
    indices = torch.arange(3, 63, dtype=torch.int64, device=index_device)[::2]
    expected = SEED_NOISE_SCALE * davidson.hash_uniform(indices.to(device), salt=11).to(dtype)
    monkeypatch.setattr(davidson, "_SEED_CHUNK_MIN_BYTES", 0)
    monkeypatch.setattr(davidson, "_SEED_CHUNK_ENTRIES", 7)
    result = davidson._local_seed_noise(
        indices, device=device, dtype=dtype, salt=11, scale=SEED_NOISE_SCALE
    )
    assert torch.equal(result, expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("seed", [0, 17])
def test_chunked_pair_seed_preserves_partition_and_normalization(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, tiled: bool, seed: int
) -> None:
    """Match the full normalized seed on every tile/block and reuse the owned large buffer."""
    basis = _full_product(4, 2)
    n = basis.n_pairs
    expected = SEED_NOISE_SCALE * davidson.hash_uniform(torch.arange(n)).to(dtype)
    expected[seed] += 1.0
    norm_sq = torch.vdot(expected, expected).real
    normalized = expected / torch.sqrt(norm_sq)
    module = dpt if tiled else distributed_pairs
    monkeypatch.setattr(davidson, "_SEED_CHUNK_MIN_BYTES", 0)
    monkeypatch.setattr(davidson, "_SEED_CHUNK_ENTRIES", 3)
    monkeypatch.setattr(module, "_SEED_CHUNK_MIN_BYTES", 0)
    monkeypatch.setattr(module.GlobalSum, "all_reduce", lambda self, value: norm_sq)
    # This assembled-vector check supplies the global norm without a process group.
    monkeypatch.setattr(
        module,
        "_resolve_identity",
        lambda rank, world_size, group, bounds: (bounds.rank, bounds.world_size),
    )
    original_noise = module._local_seed_noise
    owned = []

    def capture_noise(*args: Any, **kwargs: Any) -> torch.Tensor:
        result = original_noise(*args, **kwargs)
        owned.append(result)
        return result

    monkeypatch.setattr(module, "_local_seed_noise", capture_noise)
    partition = davidson.partition_tiles(6, 6, 4, grid=(2, 2)) if tiled else None
    for rank in range(4):
        if tiled:
            bounds = pair_tile_bounds(partition, basis, rank)
            index = bounds.pair_index
            result = dpt.pair_tile_init_vector_local(
                basis, bounds, seed_index=seed, device="cpu", dtype=dtype
            )
        else:
            bounds = davidson.partition_vector(n, 4, rank)
            index = torch.arange(bounds.start, bounds.stop)
            result = distributed_pairs.pair_basis_init_vector_local(
                n, bounds, seed_index=seed, device="cpu", dtype=dtype
            )
        assert result is owned[-1]
        assert torch.equal(result, normalized[index])


def _chunked_init_vector_worker(rank: int, world_size: int, init_file: str, out_file: str) -> None:
    """Exercise the bounded seed with real global-norm collectives."""
    davidson._SEED_CHUNK_MIN_BYTES = 0
    davidson._SEED_CHUNK_ENTRIES = 3
    distributed_pairs._SEED_CHUNK_MIN_BYTES = 0
    _init_vector_worker(rank, world_size, init_file, out_file)


def test_chunked_pair_seed_gloo_two_ranks(tmp_path: Path) -> None:
    """Keep seed ownership and unit global norm with chunking and actual reductions."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("Gloo is unavailable")
    _run_spawned(_chunked_init_vector_worker, 2, (), tmp_path, "chunked_pair_init")


def _allocating_cgs2(
    vector: torch.Tensor,
    basis: torch.Tensor,
    reduce: Callable,
) -> torch.Tensor:
    """Retain the original two-pass arithmetic as an independent reference."""
    for _ in range(2):
        coefficients = basis.conj() @ vector
        reduce(coefficients)
        vector = vector - coefficients @ basis
    return vector


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_preconditioner_preserves_regularization_and_bounds_workspace(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, strided: bool, chunked: bool
) -> None:
    """Preserve small-denominator signs, complex values and borrowed inputs exactly."""
    count = 29
    generator = torch.Generator().manual_seed(139)
    storage = torch.randn(count * (2 if strided else 1), dtype=dtype, generator=generator)
    target = storage[::2] if strided else storage
    energy = torch.tensor(0.5, dtype=torch.float64)
    diag = torch.linspace(-1.0, 2.0, count, dtype=dtype)
    eps_reg = 1e-7
    diag[:7] = energy.to(dtype) - torch.tensor(
        [0.0, eps_reg, -eps_reg, eps_reg / 2, -eps_reg / 2, 2 * eps_reg, -2 * eps_reg],
        dtype=dtype,
    )
    if dtype.is_complex:
        diag[7:10] += torch.tensor([0.5e-7j, -1e-7j, 2e-7j], dtype=dtype)
    original_target, original_diag = target.clone(), diag.clone()
    denominator = energy.to(dtype) - diag
    small = (denominator.abs() <= eps_reg).to(dtype)
    expected = target / (denominator - eps_reg * small)
    workspace = (4 * target.element_size() + 1) * 3 if chunked else 1 << 20
    monkeypatch.setattr(davidson, "_PRECONDITION_WORKSPACE_BYTES", workspace)
    sizes = []
    absolute = torch.Tensor.abs

    def checked_abs(vector: torch.Tensor) -> torch.Tensor:
        sizes.append(vector.numel())
        return absolute(vector)

    with patch.object(torch.Tensor, "abs", checked_abs):
        actual = davidson._precondition_local(target, energy, diag, eps_reg)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    assert torch.equal(target, original_target) and torch.equal(diag, original_diag)
    assert sizes and max(sizes) == (3 if chunked else count)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n_roots", [1, 2])
def test_chunked_preconditioner_preserves_davidson_convergence(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, n_roots: int
) -> None:
    """Match complete real/complex solves, including two-slot single-root restarts."""
    count = 8
    diagonal = torch.arange(1, count + 1, dtype=dtype.to_real())
    hamiltonian = torch.diag(diagonal).to(dtype)
    coupling = 0.05j if dtype.is_complex else 0.05
    for i in range(count - 1):
        hamiltonian[i, i + 1] = coupling
        hamiltonian[i + 1, i] = hamiltonian[i, i + 1].conj()
    # The off-diagonal couplings give these seeds a nonzero residual without
    # making convergence depend on random directions or CPU QR round-off.
    seed = torch.eye(count, dtype=dtype)[:n_roots]
    eps = 2e-5 if dtype.to_real() == torch.float32 else 1e-9

    def solve(workspace: int) -> tuple:
        monkeypatch.setattr(davidson, "_PRECONDITION_WORKSPACE_BYTES", workspace)
        return davidson._solve_local_core(
            diagonal,
            seed,
            lambda vector: hamiltonian @ vector,
            n_roots=n_roots,
            block_size=2 if n_roots == 1 else 5,
            max_iters=200,
            eps=eps,
            de_tol=None,
            project_fn=None,
            reduce=lambda x: x,
            context=davidson.DistributedContext(0, 1, "gloo", torch.device("cpu")),
            verbose=False,
        )

    reference, actual = solve(1 << 20), solve(4 * dtype.itemsize + 1)
    assert reference[2]["converged"] and actual[2]["converged"]
    assert actual[2]["history"] == reference[2]["history"]
    assert actual[2]["n_matvecs"] == reference[2]["n_matvecs"]
    assert torch.equal(actual[0], reference[0]) and torch.equal(actual[1], reference[1])
    torch.testing.assert_close(
        actual[0], torch.linalg.eigvalsh(hamiltonian)[:n_roots].to(torch.float64), rtol=0, atol=eps
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("n_basis", [1, 3])
def test_cgs2_reuses_owned_vector(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, strided: bool, n_basis: int
) -> None:
    """Keep both reductions, complex conjugation and basis contents unchanged."""
    generator = torch.Generator().manual_seed(71)
    basis = torch.linalg.qr(torch.randn(24, n_basis, dtype=dtype, generator=generator))[0].mT
    original_basis = basis.clone()
    storage = torch.randn(48 if strided else 24, dtype=dtype, generator=generator)
    vector = storage[::2] if strided else storage
    expected = _allocating_cgs2(vector.clone(), basis, lambda x: x)
    calls = []
    projections = []
    addmv = torch.addmv

    def project(
        input: torch.Tensor, matrix: torch.Tensor, coefficients: torch.Tensor, **kwargs: Any
    ) -> torch.Tensor:
        assert input is vector and kwargs["out"] is vector
        projections.append(coefficients.numel())
        return addmv(input, matrix, coefficients, **kwargs)

    monkeypatch.setattr(torch, "addmv", project)

    def reduce(coefficients: torch.Tensor) -> torch.Tensor:
        calls.append(coefficients.numel())
        return coefficients

    result = davidson._cgs2(vector, basis, reduce)
    assert result is vector
    tolerance = 8 * torch.finfo(dtype.to_real()).eps
    torch.testing.assert_close(result, expected, rtol=tolerance, atol=tolerance)
    assert torch.equal(basis, original_basis)
    assert calls == [n_basis, n_basis] and projections == calls


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("path", ["block", "missed_root"])
def test_owned_corrections_preserve_davidson(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    fallback: bool,
    path: str,
) -> None:
    """Keep converged roots and true residuals through fallback and restarts."""
    generator = torch.Generator().manual_seed(73)
    n = 24
    diagonal = torch.linspace(0.1, 1.0, n, dtype=dtype.to_real()) ** 2
    hamiltonian = torch.diag(diagonal).to(dtype)
    coupling = 0.025j if dtype.is_complex else 0.025
    for i in range(n - 1):
        hamiltonian[i, i + 1] = coupling
        hamiltonian[i + 1, i] = hamiltonian[i, i + 1].conj()
    seed = torch.randn(n, dtype=dtype, generator=generator)
    seed = seed / seed.norm()
    original_seed = seed.clone()
    context = davidson.DistributedContext(0, 1, "gloo", torch.device("cpu"))
    inplace_cgs2 = davidson._cgs2
    eps = 2e-5 if dtype.to_real() == torch.float32 else 1e-9

    def solve(allocate: bool) -> tuple:
        monkeypatch.setattr(
            davidson,
            "_PRECONDITION_WORKSPACE_BYTES",
            1 << 20 if allocate else 4 * dtype.itemsize + 1,
        )
        calls = 0

        def cgs2(vector: torch.Tensor, basis: torch.Tensor, reduce: Callable) -> torch.Tensor:
            nonlocal calls
            calls += 1
            if fallback and calls % 2 == 1:
                # Force the preconditioned trial to break down; the residual
                # fallback must still contain its original values.
                return torch.zeros_like(vector) if allocate else vector.zero_()
            return (_allocating_cgs2 if allocate else inplace_cgs2)(vector, basis, reduce)

        monkeypatch.setattr(davidson, "_cgs2", cgs2)
        if path == "block":
            return davidson._solve_local_core(
                diagonal,
                seed.unsqueeze(0),
                lambda x: hamiltonian @ x,
                n_roots=1,
                block_size=5,
                max_iters=200,
                eps=eps,
                de_tol=None,
                project_fn=None,
                reduce=lambda x: x,
                context=context,
                verbose=False,
            )
        return davidson._davidson_single_local(
            diagonal,
            seed,
            lambda x: hamiltonian @ x,
            200,
            5,
            eps,
            project_fn=None,
            reduce=lambda x: x,
            context=context,
        )

    reference = solve(True)
    actual = solve(False)
    assert actual[2]["converged"] and reference[2]["converged"]
    # GEMV can round differently from a separate product/subtraction, changing
    # individual iterates. Compare converged roots and their true residuals.
    exact = torch.linalg.eigvalsh(hamiltonian)
    gap = (exact[1] - exact[0]).item()
    actual_energies = torch.as_tensor(actual[0]).reshape(-1)
    reference_energies = torch.as_tensor(reference[0]).reshape(-1)
    torch.testing.assert_close(actual_energies, reference_energies, rtol=0, atol=eps)
    torch.testing.assert_close(
        actual_energies, exact[:1].to(actual_energies.dtype), rtol=0, atol=eps
    )
    actual_vectors = actual[1].reshape(1, n)
    reference_vectors = reference[1].reshape(1, n)
    overlap = (reference_vectors.conj() * actual_vectors).sum(dim=1, keepdim=True)
    aligned = actual_vectors * overlap.conj() / overlap.abs()
    torch.testing.assert_close(aligned, reference_vectors, rtol=0, atol=2 * eps / gap)
    for energies, vectors in (
        (actual_energies, actual_vectors),
        (reference_energies, reference_vectors),
    ):
        residuals = vectors @ hamiltonian.T - energies.to(dtype).unsqueeze(1) * vectors
        # Fresh products can differ slightly from the carried Ritz products
        # after a restart, in both the reference and the fused path.
        assert bool((residuals.norm(dim=1) < 2 * eps).all())
    assert torch.equal(seed, original_seed)


@pytest.mark.parametrize("dtype", DTYPES)
def test_correction_does_not_modify_borrowed_projector_buffer(dtype: torch.dtype) -> None:
    """Normalize into the subspace without changing the projector's scratch buffer."""
    n = 24
    diagonal = torch.linspace(0.1, 1.0, n, dtype=dtype.to_real()) ** 2
    hamiltonian = torch.diag(diagonal).to(dtype)
    for i in range(n - 2):
        hamiltonian[i, i + 1] = 0.025
        hamiltonian[i + 1, i] = 0.025
    seed = torch.ones(n, dtype=dtype)
    seed[-1] = 0
    seed /= seed.norm()
    scratch = torch.empty_like(seed)
    previous = None

    def project(vector: torch.Tensor) -> torch.Tensor:
        nonlocal previous
        if previous is not None:
            assert torch.equal(scratch, previous)
        scratch.copy_(vector)
        scratch[-1] = 0
        previous = scratch.clone()
        return scratch

    eps = 2e-5 if dtype.to_real() == torch.float32 else 1e-9
    energy, _, info = davidson._solve_local_core(
        diagonal,
        seed.unsqueeze(0),
        lambda x: hamiltonian @ x,
        n_roots=1,
        block_size=5,
        max_iters=200,
        eps=eps,
        de_tol=None,
        project_fn=project,
        reduce=lambda x: x,
        context=davidson.DistributedContext(0, 1, "gloo", torch.device("cpu")),
        verbose=False,
    )
    assert info["converged"]
    assert torch.equal(scratch, previous)
    assert abs(float(energy[0]) - float(torch.linalg.eigvalsh(hamiltonian[:-1, :-1])[0])) < eps


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cgs2_cuda_peak_memory() -> None:
    """Remove the projection temporary relative to the previous in-place subtraction."""
    n = 1 << 20
    basis = torch.randn(3, n, device="cuda") / n**0.5
    vector = torch.randn(n, device="cuda")
    expected = _allocating_cgs2(vector, basis, lambda x: x)
    owned = vector.clone()
    previous = vector.clone()
    davidson._cgs2(owned.clone(), basis, lambda x: x)  # Warm the fused BLAS path.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        coefficients = basis.conj() @ previous
        previous.sub_(coefficients @ basis)
    torch.cuda.synchronize()
    previous_peak = torch.cuda.max_memory_allocated()
    del coefficients
    torch.cuda.reset_peak_memory_stats()
    result = davidson._cgs2(owned, basis, lambda x: x)
    torch.cuda.synchronize()
    inplace_peak = torch.cuda.max_memory_allocated()
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)
    # Coefficient/BLAS scratch can differ by a few small allocator blocks.
    # Require the full-vector saving within 4 KiB, rather than exact byte equality.
    assert previous_peak - inplace_peak >= vector.numel() * vector.element_size() - (4 << 10)


# Bounded Cartesian block indices


def _block_index_basis(layout: str) -> PairBasis:
    """Cover products, holes, asymmetric axes and exact fingerprint refinement."""
    if layout == "full":
        return _full_product(4, 2)
    if layout == "tier":
        return _tier_blocks(6, 3, 2)
    if layout == "subsampled":
        return _tier_blocks(6, 3, 2, drop_in_beta=0.5)
    if layout == "multilimb":
        return _multilimb_basis(70)
    if layout == "collision":
        alpha = np.array([3, 5, 6, 9], dtype=np.int64)
        beta = np.array([10, 12, 17, 18], dtype=np.int64)
        return pair_basis_from_arrays(
            alpha[[0, 3, 0, 3, 1, 2, 1, 2]],
            beta[[0, 0, 2, 2, 1, 1, 3, 3]],
        )
    full = _full_product(4, 2)
    if layout == "skinny":
        return pair_basis_from_arrays(
            full.unique_alphas.numpy(),
            np.full(6, int(full.unique_betas[1]), dtype=np.int64),
        )
    keep = np.random.default_rng(3).choice(full.n_pairs, 26, replace=False)
    return pair_basis_from_arrays(full.alpha_of_pair.numpy()[keep], full.beta_of_pair.numpy()[keep])


def _assert_uid_grid(basis: PairBasis, groups: pair_blocks.SpinGroups) -> None:
    """Check complete coverage and Cartesian ordering independently of string bit width."""
    indices = torch.cat([group.pair_idx for group in groups.groups])
    assert torch.equal(torch.sort(indices).values, torch.arange(basis.n_pairs))
    for group in groups.groups:
        shape = group.n_rows, group.n_cols
        assert torch.equal(
            basis.alpha_uid_of_pair[group.pair_idx].view(shape),
            group.alpha_uids[:, None].expand(shape),
        )
        assert torch.equal(
            basis.beta_uid_of_pair[group.pair_idx].view(shape),
            group.beta_uids[None, :].expand(shape),
        )


@pytest.mark.parametrize(
    "layout",
    [
        "full",
        "tier",
        "subsampled",
        "irregular",
        "skinny",
        "multilimb",
        "collision",
    ],
)
def test_bounded_block_maps_equal_stable_sort(layout: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every group, uid and pair position matches the original stable sort exactly."""
    basis = _block_index_basis(layout)
    reference = pair_blocks.build_pair_blocks(basis, mode="on")
    assert reference is not None
    monkeypatch.setattr(pair_blocks, "_PAIR_SORT_LABEL_BYTES", 0)
    monkeypatch.setattr(pair_blocks, "_PAIR_INDEX_CHUNK_ELEMENTS", 3)
    bounded = pair_blocks.build_pair_blocks(basis, mode="on")
    assert bounded is not None
    assert bounded.stats == reference.stats
    for got, expected in (
        (bounded.by_alpha, reference.by_alpha),
        (bounded.by_beta, reference.by_beta),
    ):
        assert torch.equal(got.group_of_string, expected.group_of_string)
        assert len(got.groups) == len(expected.groups)
        for left, right in zip(got.groups, expected.groups):
            assert torch.equal(left.alpha_uids, right.alpha_uids)
            assert torch.equal(left.beta_uids, right.beta_uids)
            assert torch.equal(left.pair_idx, right.pair_idx)
            assert left.pair_idx.is_contiguous()
        _assert_uid_grid(basis, got)


def test_large_path_avoids_pair_sort_and_pair_bincount(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bounded path never sorts or counts one group label per pair."""
    basis = _block_index_basis("tier")
    sort, bincount = torch.argsort, torch.bincount

    def checked_sort(value: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        assert value.numel() != basis.n_pairs
        return sort(value, *args, **kwargs)

    def checked_bincount(value: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        assert value.numel() != basis.n_pairs
        return bincount(value, *args, **kwargs)

    monkeypatch.setattr(pair_blocks, "_PAIR_SORT_LABEL_BYTES", 0)
    monkeypatch.setattr(torch, "argsort", checked_sort)
    monkeypatch.setattr(torch, "bincount", checked_bincount)
    blocks = pair_blocks.build_pair_blocks(basis, mode="on")
    assert blocks is not None
    _assert_uid_grid(basis, blocks.by_alpha)
    _assert_uid_grid(basis, blocks.by_beta)


def test_small_path_keeps_original_sort(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 10M policy stays below the switch; small fixtures use the same two pair sorts."""
    assert 10_000_000 * 8 < pair_blocks._PAIR_SORT_LABEL_BYTES
    basis = _block_index_basis("tier")
    sort = torch.argsort
    pair_sorts = []

    def counted_sort(value: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if value.numel() == basis.n_pairs:
            pair_sorts.append(value.numel())
        return sort(value, *args, **kwargs)

    monkeypatch.setattr(torch, "argsort", counted_sort)
    assert pair_blocks.build_pair_blocks(basis, mode="on") is not None
    assert len(pair_sorts) == 2
    monkeypatch.setattr(pair_blocks, "_PAIR_SORT_LABEL_BYTES", basis.n_pairs * 8)
    assert pair_blocks.build_pair_blocks(basis, mode="on") is not None
    assert len(pair_sorts) == 2


def test_chunk_boundary_order_violation_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sorted individual chunks cannot conceal a reversal at their shared boundary."""
    monkeypatch.setattr(pair_blocks, "_PAIR_INDEX_CHUNK_ELEMENTS", 3)
    assert not pair_blocks._fill_group_pair_indices(
        torch.empty(5, dtype=torch.int64),
        torch.tensor([0]),
        torch.tensor([0, 5]),
        torch.tensor([0, 1, 2, 1, 4]),
        5,
        "alpha",
    )


@pytest.mark.parametrize("complex_values", [False, True])
def test_bounded_block_matvec_matches_streamed_reference(
    complex_values: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct block maps reproduce the independent streamed Hamiltonian application."""
    basis = _block_index_basis("tier")
    norb = 6
    integrals = _complex_integrals(norb) if complex_values else _real_integrals(norb)
    monkeypatch.setattr(pair_blocks, "_PAIR_SORT_LABEL_BYTES", 0)
    monkeypatch.setattr(pair_blocks, "_PAIR_INDEX_CHUNK_ELEMENTS", 3)
    bounded = generate_pair_helpers(basis, norb, block_matvec="on", use_triton=False)
    streamed = generate_pair_helpers(basis, norb, block_matvec="off", use_triton=False)
    assert bounded.blocks is not None
    dtype = torch.complex128 if complex_values else torch.float64
    vector = torch.randn(basis.n_pairs, dtype=dtype, generator=torch.Generator().manual_seed(7))
    diagonal = make_diag_terms_pair_torch(basis, norb, integrals)
    expected = mult_pair_torch(diagonal, vector, basis, streamed, norb, integrals)
    got = mult_pair_torch(diagonal, vector, basis, bounded, norb, integrals)
    torch.testing.assert_close(got, expected, atol=1e-11, rtol=1e-12)


def test_bounded_build_still_honors_table_byte_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Direct index generation does not bypass the existing decomposition-size cap."""
    monkeypatch.setattr(pair_blocks, "_PAIR_SORT_LABEL_BYTES", 0)
    assert pair_blocks.build_pair_blocks(_block_index_basis("tier"), mode="on", byte_cap=1) is None


# Adaptive diagonal construction


@pytest.mark.parametrize("n_spinorb", [8, 120, 260])
@pytest.mark.parametrize("free_bytes", [0, 1 << 30, 60 << 30])
def test_diagonal_batch_fits_free_memory_and_keeps_caller_cap(
    n_spinorb: int, free_bytes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tight devices get smaller batches; ample memory retains the original two-million cap."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free_bytes, 80 << 30))
    device = torch.device("cuda")
    chunk = mult_pairs._diagonal_chunk(2_000_000, n_spinorb, device)
    estimated_bytes = 40 * n_spinorb + 32 * ((n_spinorb + 63) // 64) + 32
    assert 1 <= chunk <= 2_000_000
    if free_bytes:
        assert chunk * estimated_bytes <= free_bytes // 2
    if free_bytes == 60 << 30:
        assert chunk == 2_000_000
    assert mult_pairs._diagonal_chunk(7, n_spinorb, device) <= 7


def test_cpu_diagonal_does_not_query_cuda_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Portable CPU batching retains its original behavior and never initializes CUDA."""

    def forbidden(_device: torch.device) -> None:
        raise AssertionError("A CPU diagonal must not query CUDA")

    monkeypatch.setattr(torch.cuda, "mem_get_info", forbidden)
    assert mult_pairs._diagonal_chunk(123, 120, torch.device("cpu")) == 123


@pytest.mark.parametrize("norb", [4, 65])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex128])
@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_adaptive_diagonal_keeps_scalar_energies_and_input_buffers(
    norb: int, dtype: torch.dtype, device_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Short/tail batches match an independent occupied-orbital sum, including wide strings."""
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device(device_name)
    alphas = [3, (1 << (norb - 1)) | 1, (1 << (norb - 1)) | 2]
    betas = [5, 3, (1 << (norb - 1)) | 1]
    basis = pair_basis_from_arrays(alphas, betas, n_orb=norb, device=device)
    n_spinorb = 2 * norb
    generator = torch.Generator().manual_seed(51)
    one = torch.randn(n_spinorb, dtype=torch.float64, generator=generator)
    direct = torch.randn((n_spinorb, n_spinorb), dtype=torch.float64, generator=generator)
    exchange = torch.randn((n_spinorb, n_spinorb), dtype=torch.float64, generator=generator)
    # A diagonal uses only these two-index coefficients, not the four-index ERI tensor.
    integrals = TorchIntegrals(
        I0=0.25,
        I1=torch.diag(one).to(device=device, dtype=dtype),
        I2_eri=torch.empty((0, 0, 0, 0), device=device, dtype=dtype),
        I1_diag=one.to(device=device, dtype=dtype),
        I2_direct=direct.to(device=device, dtype=dtype),
        I2_exchange=exchange.to(device=device, dtype=dtype),
        n_spinorb=n_spinorb,
        device=device,
        dtype=dtype,
    )
    expected_by_pair = {}
    for alpha, beta in zip(alphas, betas, strict=True):
        occupied = [
            p for p in range(n_spinorb) if ((alpha if p % 2 == 0 else beta) >> (p // 2)) & 1
        ]
        energy = 0.25 + sum(float(one[p]) for p in occupied)
        energy += sum(
            float(direct[p, q]) - (float(exchange[p, q]) if p % 2 == q % 2 else 0.0)
            for p in occupied
            for q in occupied
            if p < q
        )
        expected_by_pair[alpha, beta] = energy
    snapshot_a, snapshot_b = basis.alpha_of_pair.clone(), basis.beta_of_pair.clone()
    if device_name == "cuda":
        # Simulate enough free memory for exactly two entries, without allocating a large fixture.
        estimated_bytes = 40 * n_spinorb + 32 * ((n_spinorb + 63) // 64) + 32
        monkeypatch.setattr(
            torch.cuda, "mem_get_info", lambda device: (4 * estimated_bytes, 80 << 30)
        )
    else:
        choose_chunk = mult_pairs._diagonal_chunk
        monkeypatch.setattr(
            mult_pairs, "_diagonal_chunk", lambda *args: min(2, choose_chunk(*args))
        )
    actual = mult_pairs.make_diag_terms_pair_local(
        basis.alpha_of_pair, basis.beta_of_pair, norb, integrals, chunk_size=100
    )
    expected = []
    for a, b in zip(
        snapshot_a.cpu().reshape(3, -1).tolist(),
        snapshot_b.cpu().reshape(3, -1).tolist(),
        strict=True,
    ):
        alpha = sum((word & ((1 << 64) - 1)) << (64 * limb) for limb, word in enumerate(a))
        beta = sum((word & ((1 << 64) - 1)) << (64 * limb) for limb, word in enumerate(b))
        expected.append(expected_by_pair[alpha, beta])
    tolerance = 2e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(
        actual.cpu(), torch.tensor(expected, dtype=actual.dtype), rtol=tolerance, atol=tolerance
    )
    torch.testing.assert_close(basis.alpha_of_pair, snapshot_a, rtol=0, atol=0)
    torch.testing.assert_close(basis.beta_of_pair, snapshot_b, rtol=0, atol=0)


# Bounded exchange metadata

_BASE = 1 << 40


def _owned(rank: int, world_size: int) -> torch.Tensor:
    """Use uneven scattered int64 indices, including an empty final tile."""
    count = 0 if rank == world_size - 1 else 11 + 3 * rank
    return _BASE + rank + torch.arange(count, dtype=torch.int64) * world_size


def _needed(rank: int, world_size: int, mode: str) -> list[torch.Tensor]:
    """Independently specify full, partial and empty requests for each peer."""
    result = [_owned(rank, world_size)]
    for stage in range(1, world_size):
        owner = (rank + stage) % world_size
        indices = _owned(owner, world_size)
        if mode == "empty":
            indices = indices[:0]
        elif mode == "mixed":
            choice = (rank + 2 * stage) % 3
            if choice == 1:
                indices = indices[1::2]
            elif choice == 2:
                indices = indices[:0]
        result.append(indices)
    return result


def _metadata_worker(
    rank: int, world_size: int, backend: str, init_file: str, out_file: str
) -> None:
    """Exercise chunk boundaries, exact sender aliases and repeated matvec payloads."""
    if backend == "nccl":
        torch.cuda.set_device(rank)
        dist.init_process_group(
            backend,
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=60),
        )
    else:
        _init_gloo(rank, world_size, init_file)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    try:
        _prepare_pair_nccl(
            {"backend": backend, "world_size": world_size, "matvec": "local", "tile": [2, 2]},
            mode="gdb",
            rank=rank,
            dev=device,
        )
        local = _owned(rank, world_size)
        batch = dist.batch_isend_irecv
        for mode in ("full", "mixed", "empty"):
            needed = _needed(rank, world_size, mode)
            transferred = {"send": 0, "recv": 0}

            def checked_batch(ops: list[dist.P2POp]) -> list:
                for op in ops:
                    assert op.tensor.dtype == torch.int64
                    assert op.tensor.numel() <= 3
                    assert op.tensor.device == device
                    key = "send" if op.op == dist.isend else "recv"
                    transferred[key] += op.tensor.numel()
                return batch(ops)

            with (
                patch.object(dpt, "_PAIR_REQUEST_CHUNK_BYTES", 24),
                patch.object(dist, "batch_isend_irecv", checked_batch),
                patch.object(
                    dist,
                    "all_gather_object",
                    side_effect=AssertionError(
                        "request metadata must not be gathered as Python objects"
                    ),
                ),
            ):
                exchange = dpt.StagedPairExchange(
                    local,
                    needed,
                    rank=rank,
                    world_size=world_size,
                    tag=100,
                )
            assert transferred["send"] == sum(item.numel() for item in needed[1:])
            incoming = 0
            for stage in range(1, world_size):
                requester = (rank - stage) % world_size
                requested = _needed(requester, world_size, mode)[stage]
                incoming += requested.numel()
                positions = exchange._send_index[stage]
                if torch.equal(requested, local):
                    assert positions is None
                else:
                    assert positions is not None
                    assert torch.equal(local[positions], requested)
            assert transferred["recv"] == incoming
            for dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128):
                for scale in (1, 2):
                    x = ((local - _BASE).to(dtype) * scale).to(device)
                    if dtype.is_complex:
                        x = x * (1 + 2j)
                    for serial in (False, True):
                        exchange._buffers = None
                        with patch.object(
                            exchange, "_single_buffer_required", return_value=serial and rank == 0
                        ):
                            for stage, got in exchange.stages(x):
                                expected = (needed[stage] - _BASE).to(dtype) * scale
                                if dtype.is_complex:
                                    expected = expected * (1 + 2j)
                                assert torch.equal(got.cpu(), expected), (rank, mode, dtype, stage)
                        assert exchange._single_buffer == serial
        if rank == 0:
            Path(out_file).write_text("ok")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_bounded_metadata_gloo(world_size: int, tmp_path: Path) -> None:
    """Multiple real ranks preserve sparse routing with only three indices per chunk."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is required")
    _run_spawned(_metadata_worker, world_size, ("gloo",), tmp_path, f"metadata{world_size}")


@pytest.mark.gpu
@pytest.mark.parametrize("world_size", [2, 8])
def test_bounded_metadata_nccl(world_size: int, tmp_path: Path) -> None:
    """Exercise CUDA staging and exact real/complex payloads on multiple GPUs."""
    if not (
        dist.is_available() and dist.is_nccl_available() and torch.cuda.device_count() >= world_size
    ):
        pytest.skip(f"{world_size} CUDA GPUs and NCCL are required")
    _run_spawned(_metadata_worker, world_size, ("nccl",), tmp_path, f"metadata_nccl{world_size}")


def _subgroup_worker(rank: int, world_size: int, init_file: str, out_file: str) -> None:
    """Request owners use group-local ranks even when their global ranks differ."""
    _init_gloo(rank, world_size, init_file)
    try:
        group = dist.new_group(ranks=[1, 3])
        if rank in (1, 3):
            group_rank = dist.get_rank(group)
            local = _owned(group_rank, 2)
            with patch.object(dpt, "_PAIR_REQUEST_CHUNK_BYTES", 24):
                exchange = dpt.StagedPairExchange(
                    local,
                    _needed(group_rank, 2, "full"),
                    rank=group_rank,
                    world_size=2,
                    group=group,
                )
            assert exchange._send_index[1] is None
        dist.barrier()
        if rank == 0:
            Path(out_file).write_text("ok")
    finally:
        dist.destroy_process_group()


def test_bounded_metadata_noncontiguous_subgroup(tmp_path: Path) -> None:
    """A two-rank subgroup addresses the correct peers within a four-rank world."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is required")
    _run_spawned(_subgroup_worker, 4, (), tmp_path, "metadata_subgroup")


def _invalid_worker(rank: int, world_size: int, init_file: str, out_file: str) -> None:
    """A bad request on one rank is rejected by all peers after draining transfers."""
    _init_gloo(rank, world_size, init_file)
    try:
        local = _owned(rank, world_size)
        needed = _needed(rank, world_size, "full")
        if rank == 0:
            needed[1] = needed[1].clone()
            needed[1][-1] += world_size
        with patch.object(dpt, "_PAIR_REQUEST_CHUNK_BYTES", 24):
            with pytest.raises(RuntimeError, match="does not own"):
                dpt.StagedPairExchange(local, needed, rank=rank, world_size=world_size)
        dist.barrier()
        if rank == 0:
            Path(out_file).write_text("ok")
    finally:
        dist.destroy_process_group()


def test_bounded_metadata_rejects_bad_owner_without_hanging(tmp_path: Path) -> None:
    """An invalid final chunk cannot leave another rank waiting for later requests."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is required")
    _run_spawned(_invalid_worker, 3, (), tmp_path, "metadata_invalid")


def test_request_order_checked_across_chunk_boundaries() -> None:
    """A duplicate crossing the chunk boundary still violates strict ordering."""
    with patch.object(dpt, "_PAIR_REQUEST_CHUNK_BYTES", 24):
        with pytest.raises(ValueError, match="strictly increasing"):
            dpt.StagedPairExchange(
                torch.arange(5), [torch.tensor([0, 1, 2, 3, 3])], rank=0, world_size=1
            )


# Local determinant lifetimes


@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("warm", [False, True])
def test_local_diagonal_gathers_are_released_before_operator_and_matvec(
    tiled: bool,
    warm: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local solves match serial energy and retain bitstrings only during diagonal/warm setup."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is required")
    h1, eri, strings = _synthetic_h4()
    pairs = [(np.repeat(strings, len(strings)), np.tile(strings, len(strings)))]
    kwargs = dict(
        device="cpu",
        mode="gdb",
        matvec_impl="torch",
        apply_ab_projection=False,
        davidson_block_size=8,
        davidson_tolerance=1e-8,
        max_davidson_iters=100,
        verbose=False,
        gdb_kwargs={"block_matvec": "on"},
    )
    reference = make_torch_sci_solver(**kwargs)
    expected = reference(pairs, h1, eri, 4, (2, 2))[0].states[0].energy
    call_kwargs = {}
    if warm:
        probe = reference(pairs, h1, eri, 4, (2, 2), probe_method="warm_start")[1][0]
        call_kwargs = {"probe_method": "warm_start", "probe_state": [probe]}
    solver = make_torch_sci_solver(**kwargs)
    solver._distributed_ctx = DistributedContext(
        rank=0,
        world_size=1,
        backend="gloo",
        device=torch.device("cpu"),
        matvec="local",
        tile=(1, 1) if tiled else None,
    )
    solver._inside_distributed = True
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    started = False
    gather = qiskit_adapter._pair_strings_at
    run = solver._run_davidson_distributed_local
    module = distributed_pairs_tile if tiled else distributed_pairs
    name = "LocalPairTileOperator" if tiled else "LocalPairOperator"
    operator = getattr(module, name)

    def watched_gather(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        result = gather(*args, **kwargs)
        if not started:
            refs.extend(weakref.ref(value) for value in result)
        return result

    def checked_operator(*args: Any, **kwargs: Any) -> Any:
        assert len(refs) == 2 and all(ref() is None for ref in refs)
        return operator(*args, **kwargs)

    def checked_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal started
        assert len(refs) == (4 if warm else 2) and all(ref() is None for ref in refs)
        started = True
        return run(*args, **kwargs)

    monkeypatch.setattr(qiskit_adapter, "_pair_strings_at", watched_gather)
    monkeypatch.setattr(module, name, checked_operator)
    monkeypatch.setattr(solver, "_run_davidson_distributed_local", checked_run)
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        actual = solver(pairs, h1, eri, 4, (2, 2), **call_kwargs)[0].states[0].energy
        assert started and actual == pytest.approx(expected, abs=1e-8)
    finally:
        dist.destroy_process_group()


# Early NCCL peer connections


@pytest.mark.parametrize("world_size", [2, 4, 8])
def test_peer_startup_covers_each_sender_and_receiver_with_scalar_buffers(
    world_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every cyclic peer is warmed and waited on; warmup needs no determinant-sized payload."""
    cfg = {"backend": "nccl", "world_size": world_size, "matvec": "local", "tile": [2, 4]}
    batches: list[list[dist.P2POp]] = []
    waited: list[bool] = []

    class Request:
        def wait(self) -> None:
            waited.append(True)

    def batch(ops: list[dist.P2POp]) -> list[Request]:
        assert all(op.tensor.numel() == 1 and op.tensor.dtype == torch.int64 for op in ops)
        batches.append(ops)
        return [Request() for _ in ops]

    monkeypatch.setattr(dist, "batch_isend_irecv", batch)
    monkeypatch.setattr(
        dist,
        "P2POp",
        lambda op, tensor, peer: SimpleNamespace(op=op, tensor=tensor, peer=peer),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)
    for rank in range(world_size):
        batches.clear()
        waited.clear()
        solver._prepare_pair_nccl(cfg, mode="gdb", rank=rank, dev=torch.device("cpu"))
        assert len(batches) == world_size - 1 and len(waited) == 2 * (world_size - 1)
        for stage, ops in enumerate(batches, start=1):
            assert ops[0].op == dist.isend and ops[0].peer == (rank + stage) % world_size
            assert ops[1].op == dist.irecv and ops[1].peer == (rank - stage) % world_size


@pytest.mark.parametrize(
    "mode,override",
    [
        ("tpb", {}),
        ("gdb", {"backend": "gloo"}),
        ("gdb", {"world_size": 1}),
        ("gdb", {"matvec": "replicated"}),
        ("gdb", {"tile": None}),
    ],
)
def test_other_paths_do_not_initialize_peer_buffers(
    mode: str,
    override: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-GPU and portable solvers do not create CUDA contexts or extra exchanges."""
    cfg = {"backend": "nccl", "world_size": 8, "matvec": "local", "tile": [2, 4]} | override

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("This solver needs no NCCL warmup")

    monkeypatch.setattr(torch, "zeros", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    solver._prepare_pair_nccl(cfg, mode=mode, rank=0, dev=torch.device("cpu"))


# Bounded CSR setup

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(),
            reason="CUDA is unavailable",
        ),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk", [1, 3, 7])
@pytest.mark.parametrize(
    "lengths",
    [
        [],
        [0, 0, 0],
        [1, 1, 1, 1],
        [0, 11, 0, 2, 0, 13, 0],
        [1, *([0] * 30), 1],
        [2, 0, 1, 3, 0, 0, 9, 1],
    ],
)
def test_csr_row_chunks_match_full_expansion(
    lengths: list[int],
    chunk: int,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover empty rows and long rows while bounding both labels and row metadata."""
    counts = torch.tensor(lengths, dtype=torch.int64, device=device)
    offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    expected = torch.repeat_interleave(torch.arange(len(lengths), device=device), counts)
    monkeypatch.setattr(pair_blocks, "_CSR_SETUP_CHUNK_ELEMENTS", chunk)
    repeat = torch.repeat_interleave

    def bounded_repeat(rows: torch.Tensor, repeats: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        assert rows.numel() <= chunk and repeats.numel() <= chunk
        assert kwargs["output_size"] <= chunk
        return repeat(rows, repeats, **kwargs)

    monkeypatch.setattr(torch, "repeat_interleave", bounded_repeat)
    parts = []
    previous = 0
    for start, stop, labels in pair_blocks._csr_row_chunks(offsets):
        assert start == previous and 0 < stop - start <= chunk
        assert labels.dtype == torch.int64 and labels.device == offsets.device
        assert torch.equal(labels, expected[start:stop])
        parts.append(labels)
        previous = stop
    assert previous == expected.numel()
    actual = torch.cat(parts) if parts else expected.new_empty(0)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("chunk", [1, 3, 7])
@pytest.mark.parametrize("empty", [False, True])
def test_chunked_fingerprints_and_collision_refinement(
    device: str,
    chunk: int,
    empty: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve integer fingerprints and split unequal partner sets with identical sums."""
    lists = (
        [[] for _ in range(4)]
        if empty
        else [
            [],
            [0, 3],
            [1, 2],
            [0, 3],
            list(range(29)),
            list(range(29)),
            [],
            [0, 3],
        ]
    )
    lengths = torch.tensor([len(row) for row in lists], dtype=torch.int64, device=device)
    offsets = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
    partners = torch.tensor(
        [value for row in lists for value in row], device=device, dtype=torch.int64
    )
    captured = []
    unique = torch.unique

    def observe_unique(value: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        if value.dim() == 2 and value.shape[1] == 3:
            captured.append(value.clone())
        return unique(value, *args, **kwargs)

    monkeypatch.setattr(torch, "unique", observe_unique)
    reference = pair_blocks._verified_buckets(offsets, partners, len(lists), offsets.device)
    monkeypatch.setattr(pair_blocks, "_CSR_SETUP_MIN_BYTES", 0)
    monkeypatch.setattr(pair_blocks, "_CSR_SETUP_CHUNK_ELEMENTS", chunk)
    actual = pair_blocks._verified_buckets(offsets, partners, len(lists), offsets.device)
    assert reference is not None and actual is not None
    assert len(captured) == 2 and torch.equal(captured[0], captured[1])
    assert torch.equal(actual[0], reference[0]) and torch.equal(actual[1], reference[1])
    if not empty:
        labels = actual[0]
        assert labels[1] == labels[3] == labels[7]
        assert labels[1] != labels[2]
        assert labels[4] == labels[5]
        assert labels[0] == labels[6]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("norb", [4, 8, 70])
def test_chunked_spectator_keys_preserve_basis_and_blocks(
    device: str,
    norb: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Match exact CSR key order, shared alpha lookup and all Cartesian pair maps."""
    basis = _full_product(4, 2) if norb == 4 else _multilimb_basis(norb)
    if device == "cuda":
        from torch_sci_solver.torch_impl.pairs import pair_basis_from_arrays

        basis = pair_basis_from_arrays(
            basis.alpha_of_pair.numpy(),
            basis.beta_of_pair.numpy(),
            n_orb=norb,
            device=device,
        )
    alpha_uid = basis.alpha_uid_of_pair.clone()
    beta_uid = basis.beta_uid_of_pair.clone()
    beta_partners = basis.partners_of_beta_alpha_uid.clone()
    reference = pair_helpers.generate_pair_helpers(basis, norb, block_matvec="on", use_triton=False)
    monkeypatch.setattr(pair_blocks, "_CSR_SETUP_MIN_BYTES", 0)
    monkeypatch.setattr(pair_blocks, "_CSR_SETUP_CHUNK_ELEMENTS", 3)
    actual = pair_helpers.generate_pair_helpers(basis, norb, block_matvec="on", use_triton=False)
    assert torch.equal(actual.partners_b_spectator_key, reference.partners_b_spectator_key)
    order = basis.partners_of_beta_pair_idx
    expected = beta_uid[order] * basis.n_unique_alphas + alpha_uid[order]
    assert torch.equal(actual.partners_b_spectator_key, expected)
    assert actual.partners_a_spectator_key is actual.pair_keys
    assert torch.equal(basis.partners_of_beta_alpha_uid, beta_partners)
    assert torch.equal(basis.alpha_uid_of_pair, alpha_uid)
    assert torch.equal(basis.beta_uid_of_pair, beta_uid)
    assert actual.blocks is not None and reference.blocks is not None
    for left, right in [
        (actual.blocks.by_alpha, reference.blocks.by_alpha),
        (actual.blocks.by_beta, reference.blocks.by_beta),
    ]:
        assert torch.equal(left.group_of_string, right.group_of_string)
        for got, want in zip(left.groups, right.groups, strict=True):
            assert torch.equal(got.alpha_uids, want.alpha_uids)
            assert torch.equal(got.beta_uids, want.beta_uids)
            assert torch.equal(got.pair_idx, want.pair_idx)


def test_small_setup_retains_original_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordinary 10M bases stay below the switch and never copy CSR offsets to the host."""
    assert 10_000_000 * 8 < pair_blocks._CSR_SETUP_MIN_BYTES

    def unexpected_chunks(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Small basis should retain full expansion")

    monkeypatch.setattr(pair_blocks, "_csr_row_chunks", unexpected_chunks)
    assert (
        pair_helpers.generate_pair_helpers(_multilimb_basis(), 8, block_matvec="on").blocks
        is not None
    )


@pytest.mark.parametrize("complex_values", [False, True])
def test_chunked_setup_matvec_matches_streamed(
    complex_values: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the independent streamed matvec after both setup paths are chunked."""
    basis = _tier_blocks(6, 3, 2)
    integrals = _complex_integrals(6) if complex_values else _real_integrals(6)
    reference = pair_helpers.generate_pair_helpers(basis, 6, block_matvec="off", use_triton=False)
    monkeypatch.setattr(pair_blocks, "_CSR_SETUP_MIN_BYTES", 0)
    monkeypatch.setattr(pair_blocks, "_CSR_SETUP_CHUNK_ELEMENTS", 7)
    actual = pair_helpers.generate_pair_helpers(basis, 6, block_matvec="on", use_triton=False)
    dtype = torch.complex128 if complex_values else torch.float64
    vector = torch.tensor(np.random.default_rng(7).normal(size=basis.n_pairs), dtype=dtype)
    if complex_values:
        vector += 1j * torch.tensor(np.random.default_rng(9).normal(size=basis.n_pairs))
    diagonal = make_diag_terms_pair_torch(basis, 6, integrals)
    got = mult_pair_torch(diagonal, vector, basis, actual, 6, integrals)
    want = mult_pair_torch(diagonal, vector, basis, reference, 6, integrals)
    torch.testing.assert_close(got, want, atol=1e-11, rtol=1e-12)


def _lookup_tile(owned: torch.Tensor) -> PairTileBounds:
    """Build bounds for a sparse sorted owned-index list."""
    return PairTileBounds(
        n_pairs=64,
        n_alpha_uids=1,
        n_beta_uids=1,
        rank=0,
        world_size=1,
        row_slab=0,
        col_slab=0,
        alpha_start=0,
        alpha_stop=1,
        beta_start=0,
        beta_stop=1,
        pair_index=owned,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("layout", ["flat", "strided", "transposed", "empty"])
def test_pair_membership_validation_bounds_gathers_and_scalar_checks(
    monkeypatch: pytest.MonkeyPatch, device: str, layout: str
) -> None:
    """Keep exact maps and query shape with bounded gathers and one final scalar read."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    owned = torch.arange(0, 21, 3, dtype=torch.int64, device=device)
    expected = torch.tensor([6, 0, 4, 2, 1, 5, 3, 6, 4, 1, 0, 2], device=device)
    query = owned[expected]
    if layout == "strided":
        query = torch.stack((query, query), dim=1)[:, 0]
    elif layout == "transposed":
        query = query.reshape(3, 4).T
        expected = expected.reshape(3, 4).T
    elif layout == "empty":
        query = query.new_empty((0, 3))
        expected = expected.new_empty((0, 3))
    tile = _lookup_tile(owned)
    assert torch.equal(tile.local_of_global(query), expected)
    monkeypatch.setattr(pair_tiles, "_PAIR_LOOKUP_MIN_BYTES", 0)
    monkeypatch.setattr(pair_tiles, "_PAIR_LOOKUP_CHUNK_ELEMENTS", 3)
    getitem, as_bool, equal = torch.Tensor.__getitem__, torch.Tensor.__bool__, torch.equal
    gathers, checks = [], []

    def checked_getitem(tensor: torch.Tensor, key: Any) -> torch.Tensor:
        if tensor is owned and isinstance(key, torch.Tensor):
            gathers.append(key.numel())
        return getitem(tensor, key)

    def checked_bool(tensor: torch.Tensor) -> bool:
        checks.append(("bool", tensor.numel()))
        return as_bool(tensor)

    def checked_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
        checks.append(("equal", left.numel()))
        return equal(left, right)

    with (
        patch.object(torch.Tensor, "__getitem__", checked_getitem),
        patch.object(torch.Tensor, "__bool__", checked_bool),
        patch.object(torch, "equal", checked_equal),
    ):
        actual = tile.local_of_global(query)
    assert actual.shape == query.shape and actual.dtype == torch.int64
    assert torch.equal(actual, expected)
    assert sum(gathers) == query.numel()
    assert max(gathers, default=0) <= 3
    assert checks == ([("bool", 1)] if query.numel() else [("bool", 1), ("equal", 0)])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bad", [-1, 1, 19])
@pytest.mark.parametrize("position", [0, 5, 11])
def test_pair_membership_rejects_foreign_indices_in_every_chunk(
    monkeypatch: pytest.MonkeyPatch, device: str, bad: int, position: int
) -> None:
    """Retain exact errors for gaps and both bounds, including the final query chunk."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    tile = _lookup_tile(torch.arange(0, 21, 3, dtype=torch.int64, device=device))
    query = torch.zeros(12, dtype=torch.int64, device=device)
    query[position] = bad
    with pytest.raises(ValueError, match="global pair index outside this tile"):
        tile.local_of_global(query)
    monkeypatch.setattr(pair_tiles, "_PAIR_LOOKUP_MIN_BYTES", 0)
    monkeypatch.setattr(pair_tiles, "_PAIR_LOOKUP_CHUNK_ELEMENTS", 3)
    with pytest.raises(ValueError, match="global pair index outside this tile"):
        tile.local_of_global(query)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bounded_pair_membership_empty_tile(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    """Empty tiles accept empty queries and reject nonempty queries without an invalid read."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    monkeypatch.setattr(pair_tiles, "_PAIR_LOOKUP_MIN_BYTES", 0)
    tile = _lookup_tile(torch.empty(0, dtype=torch.int64, device=device))
    empty = torch.empty(0, dtype=torch.int64, device=device)
    assert torch.equal(tile.local_of_global(empty), empty)
    with pytest.raises(ValueError, match="global pair index outside this tile"):
        tile.local_of_global(torch.zeros(4, dtype=torch.int64, device=device))


def test_small_pair_membership_retains_original_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 10M lookup array stays on the existing path."""
    assert 10_000_000 * 8 < pair_tiles._PAIR_LOOKUP_MIN_BYTES

    def unexpected_chunks(*_args: Any, **_kwargs: Any) -> bool:
        raise AssertionError("small lookup used bounded validation")

    monkeypatch.setattr(pair_tiles, "_bounded_pair_membership", unexpected_chunks)
    tile = _lookup_tile(torch.tensor([0, 3, 6]))
    assert torch.equal(tile.local_of_global(torch.tensor([6, 0, 3])), torch.tensor([2, 0, 1]))


# Tiled matvec buffer lifetimes


@pytest.mark.parametrize("layout", ["stored", "compact", "row", "column"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("stage", [0, 1])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bounded_rectangle_gather_preserves_values_and_limits_indices(
    monkeypatch: pytest.MonkeyPatch, layout: str, dtype: torch.dtype, stage: int, device: str
) -> None:
    """Flat batches cross rows without copying a whole grid or changing complex amplitudes."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    alpha = torch.arange(5, device=device)
    beta = torch.arange(6, device=device)
    base = 100 if layout == "compact" else 2**33
    grid = base + (alpha[:, None] * 6 + beta[None, :]) * 3
    if layout in ("stored", "compact"):
        group = pair_blocks._Group(
            alpha,
            beta,
            pair_idx=grid.flatten().to(torch.int32 if layout == "compact" else torch.int64),
        )
    elif layout == "row":
        group = pair_blocks._Group(alpha, beta * 3, row_base=base + alpha * 18)
    else:
        group = pair_blocks._Group(
            alpha, beta, col_base=base + beta * 3, col_stride=torch.full_like(beta, 18)
        )
    rect = dpt._ByBetaRect(0, 1, 5, 1, 6, (), ())
    order = grid.flatten()
    tile = replace(_lookup_tile(order), n_pairs=base + 90)
    operator = object.__new__(dpt.LocalPairTileOperator)
    operator.bounds = tile
    operator._needed_stages = [order.cpu(), order.cpu()]
    source = torch.randn(order.numel(), dtype=dtype, device=device)
    expected = source.reshape(5, 6)[1:5, 1:6].flatten()
    # Five columns exceed the batch cap, exercising partial rows and a tail.
    monkeypatch.setattr(dpt, "_RECT_LOOKUP_MIN_BYTES", 0)
    monkeypatch.setattr(dpt, "_RECT_LOOKUP_CHUNK_ELEMENTS", 3)
    calls: list[int] = []
    original = dpt._rect_pair_index_chunk

    def chunk(*args: Any) -> torch.Tensor:
        indices = original(*args)
        calls.append(indices.numel())
        assert indices.numel() <= 3
        return indices

    def forbidden(*_args: Any) -> torch.Tensor:
        raise AssertionError("bounded gather materialised the whole rectangle")

    monkeypatch.setattr(dpt, "_rect_pair_index_chunk", chunk)
    monkeypatch.setattr(dpt, "_rect_pair_index", forbidden)
    actual = operator._rect_values(stage, source, source, group, rect)
    assert actual.is_contiguous() and actual.dtype == dtype
    assert torch.equal(actual, expected)
    assert sum(calls) == expected.numel() and calls[-1] == 2


@pytest.mark.parametrize("missing", [0, 4, 5])
def test_bounded_rectangle_gather_rejects_foreign_indices(
    monkeypatch: pytest.MonkeyPatch, missing: int
) -> None:
    """Preserve exact membership errors for absent IDs and the final out-of-range ID."""
    group = pair_blocks._Group(torch.arange(2), torch.arange(3), pair_idx=torch.arange(6))
    order = torch.tensor([i for i in range(6) if i != missing])
    operator = object.__new__(dpt.LocalPairTileOperator)
    operator.bounds = _lookup_tile(order)
    source = torch.ones(order.numel())
    rect = dpt._ByBetaRect(0, 0, 2, 0, 3, (), ())
    monkeypatch.setattr(dpt, "_RECT_LOOKUP_MIN_BYTES", 0)
    monkeypatch.setattr(dpt, "_RECT_LOOKUP_CHUNK_ELEMENTS", 2)
    with pytest.raises(ValueError, match="global pair index outside this tile"):
        operator._rect_values(0, source, source, group, rect)


def test_small_rectangle_gather_retains_original_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """The inclusive workspace cutoff keeps the original gather, including empty rectangles."""
    group = pair_blocks._Group(torch.arange(2), torch.arange(3), pair_idx=torch.arange(6))
    operator = object.__new__(dpt.LocalPairTileOperator)
    operator.bounds = _lookup_tile(torch.arange(6))
    source = torch.arange(6, dtype=torch.float32)
    monkeypatch.setattr(dpt, "_RECT_LOOKUP_MIN_BYTES", 6 * 16)

    def forbidden(*_args: Any) -> torch.Tensor:
        raise AssertionError("small rectangle used bounded gathering")

    monkeypatch.setattr(operator, "_rect_values_bounded", forbidden)
    for stop in (0, 2):
        rect = dpt._ByBetaRect(0, 0, stop, 0, 3, (), ())
        assert torch.equal(
            operator._rect_values(0, source, source, group, rect), source[: stop * 3]
        )


@pytest.mark.parametrize("dtype", DTYPES)
def test_bounded_rectangles_tiled_matvec_matches_reference(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """Local and remote rectangle batches preserve every rank's real or complex matvec."""
    basis = _tier_blocks(6, 3, 2)
    helpers = generate_pair_helpers(basis, 6, block_matvec="on", use_triton=False)
    integrals = _complex_integrals(6) if dtype.is_complex else _real_integrals(6)
    partition = davidson.partition_tiles(
        basis.n_unique_alphas, basis.n_unique_betas, 6, grid=(2, 3)
    )
    diagonal = make_diag_terms_pair_torch(basis, 6, integrals)
    vector = torch.randn(basis.n_pairs, dtype=dtype, generator=torch.Generator().manual_seed(73))
    expected = mult_pair_torch(diagonal, vector, basis, helpers, 6, integrals)
    monkeypatch.setattr(dpt, "_RECT_LOOKUP_MIN_BYTES", 0)
    monkeypatch.setattr(dpt, "_RECT_LOOKUP_CHUNK_ELEMENTS", 3)
    monkeypatch.setattr(dpt, "StagedPairExchange", _FullVectorExchange)
    monkeypatch.setattr(_FullVectorExchange, "full_vector", vector)
    for rank in range(6):
        bounds = pair_tile_bounds(partition, basis, rank)
        operator = dpt.LocalPairTileOperator(
            diagonal[bounds.pair_index], basis, helpers, 6, integrals, bounds, partition
        )
        actual = operator(vector[bounds.pair_index])
        torch.testing.assert_close(actual, expected[bounds.pair_index])
        operator.release_move_caches()
        rebuilt = operator(vector[bounds.pair_index])
        torch.testing.assert_close(rebuilt, expected[bounds.pair_index])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("bounded", [False, True])
def test_tile_rectangles_release_before_next_gather_and_diagonal(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, bounded: bool
) -> None:
    """Release rectangle views and defer the promoted diagonal without changing the matvec."""
    if bounded:
        monkeypatch.setattr(dpt, "_RECT_LOOKUP_MIN_BYTES", 0)
        monkeypatch.setattr(dpt, "_RECT_LOOKUP_CHUNK_ELEMENTS", 3)
    basis = _tier_blocks(6, 3, 2)
    integrals = _complex_integrals(6) if dtype.is_complex else _real_integrals(6)
    helpers = generate_pair_helpers(basis, 6, block_matvec="on", use_triton=False)
    partition = davidson.partition_tiles(
        basis.n_unique_alphas, basis.n_unique_betas, 1, grid=(1, 1)
    )
    bounds = pair_tile_bounds(partition, basis, 0)
    diagonal = make_diag_terms_pair_torch(basis, 6, integrals)
    vector = torch.randn(basis.n_pairs, dtype=dtype, generator=torch.Generator().manual_seed(83))
    expected = mult_pair_torch(diagonal, vector, basis, helpers, 6, integrals)
    operator = dpt.LocalPairTileOperator(diagonal, basis, helpers, 6, integrals, bounds, partition)
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    original_gather = operator._rect_values
    original_apply = operator._apply_stage
    original_mul = torch.Tensor.__mul__
    finished = False
    diagonal_calls = 0
    out_dtype = torch.result_type(diagonal, vector)

    def checked_gather(*args: Any, **kwargs: Any) -> torch.Tensor:
        assert all(ref() is None for ref in refs)
        values = original_gather(*args, **kwargs)
        refs.append(weakref.ref(values))
        return values

    def checked_apply(
        stage: int, buffer: torch.Tensor, x: torch.Tensor, alpha: list, beta: list
    ) -> None:
        assert all(value.dtype == out_dtype for value in alpha + beta)
        original_apply(stage, buffer, x, alpha, beta)

    def stages(x: torch.Tensor) -> Any:
        nonlocal finished
        yield 0, x
        assert all(ref() is None for ref in refs)
        finished = True

    def checked_mul(left: torch.Tensor, right: Any) -> torch.Tensor:
        nonlocal diagonal_calls
        if left is diagonal:
            assert finished
            diagonal_calls += 1
        return original_mul(left, right)

    monkeypatch.setattr(operator, "_rect_values", checked_gather)
    monkeypatch.setattr(operator, "_apply_stage", checked_apply)
    monkeypatch.setattr(operator, "_exchange", SimpleNamespace(stages=stages))
    with patch.object(torch.Tensor, "__mul__", checked_mul):
        got = operator(vector)
    assert len(refs) > 1 and diagonal_calls == 1
    assert got.dtype == out_dtype
    torch.testing.assert_close(got, expected, atol=1e-11, rtol=1e-12)


@pytest.mark.parametrize("close_after", [None, 0, 1])
@pytest.mark.parametrize("single", [False, True])
def test_stage_sends_release_after_wait_before_next_post(
    monkeypatch: pytest.MonkeyPatch, close_after: int | None, single: bool
) -> None:
    """Preserve stage overlap and early-close draining without retaining completed sends/work."""
    exchange = object.__new__(dpt.StagedPairExchange)
    vector = torch.arange(4, dtype=torch.float32)
    exchange.local_index = torch.arange(4)
    exchange.world_size = 4
    exchange._single_buffer = single
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    events: list[tuple[str, int]] = []

    class Work:
        """Retain a send allocation until its work handle is released."""

        def __init__(self, payload: torch.Tensor, stage: int) -> None:
            self.payload = payload
            self.stage = stage

        def wait(self) -> None:
            assert refs[-1]() is self.payload
            events.append(("wait", self.stage))

    def post(stage: int, x: torch.Tensor) -> Any:
        assert all(ref() is None for ref in refs)
        events.append(("post", stage))
        # Include a stage with no requests or receives.
        if stage == 2:
            return [], {}, None
        payload = x.clone()
        refs.append(weakref.ref(payload))
        return [Work(payload, stage)], {stage: payload}, torch.full_like(x, stage)

    monkeypatch.setattr(exchange, "_ensure_buffers", lambda _x: None)
    monkeypatch.setattr(exchange, "_post_stage", post)
    iterator = exchange.stages(vector)
    for stage, buffer in iterator:
        events.append(("consume", stage))
        assert (
            torch.equal(buffer, vector)
            if stage == 0
            else (buffer.numel() == 0 if stage == 2 else bool((buffer == stage).all()))
        )
        if stage == close_after:
            break
    iterator.close()
    assert all(ref() is None for ref in refs)
    if single:
        expected = [("post", 1), ("consume", 0)]
        if close_after != 0:
            expected += [("wait", 1), ("consume", 1)]
            if close_after != 1:
                expected += [("post", 2), ("consume", 2), ("post", 3), ("wait", 3), ("consume", 3)]
        else:
            expected += [("wait", 1)]
        assert events == expected
        return
    assert (
        events
        == {
            None: [
                ("post", 1),
                ("consume", 0),
                ("wait", 1),
                ("post", 2),
                ("consume", 1),
                ("post", 3),
                ("consume", 2),
                ("wait", 3),
                ("consume", 3),
            ],
            0: [("post", 1), ("consume", 0), ("wait", 1)],
            1: [("post", 1), ("consume", 0), ("wait", 1), ("post", 2), ("consume", 1)],
        }[close_after]
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.complex128])
@pytest.mark.parametrize("peer_pressure", [False, True])
def test_exchange_receive_capacities_and_common_schedule(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, peer_pressure: bool
) -> None:
    """Alternating stages get exact capacities; one pressured peer selects serial reuse."""
    exchange = object.__new__(dpt.StagedPairExchange)
    exchange.rank, exchange.world_size, exchange.group = 1, 4, None
    exchange.needed = [torch.empty(n) for n in (0, 3, 11, 5)]
    exchange._max_recv = 11
    exchange._buffers = exchange._buffer_key = None
    calls = []

    def reduce(flag: torch.Tensor, **kwargs: Any) -> None:
        assert kwargs["op"] == dist.ReduceOp.MAX
        calls.append(flag.item())
        if peer_pressure:
            flag.fill_(1)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    reference = torch.empty(1, dtype=dtype)
    exchange._ensure_buffers(reference)
    assert exchange._single_buffer == peer_pressure
    width = 2 if dtype.is_complex else 1
    assert [b.numel() for b in exchange._buffers] == (
        [11 * width] if peer_pressure else [11 * width, 5 * width]
    )
    assert (
        sum(b.numel() * b.element_size() for b in exchange._buffers)
        == (11 if peer_pressure else 16) * reference.element_size()
    )
    exchange._ensure_buffers(reference)
    assert len(calls) == 1


def test_exchange_pressure_counts_reusable_cache_and_send_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use GPU bytes, including reusable allocator storage, rather than determinant thresholds."""
    exchange = object.__new__(dpt.StagedPairExchange)
    exchange._max_recv = 100 << 20
    exchange._workspace_elements = 0
    exchange._lookup_index_bytes = 0
    exchange._buffers = None
    exchange._send_index = {1: torch.empty(0, dtype=torch.int64)}
    reference = SimpleNamespace(device=torch.device("cuda", 0), element_size=lambda: 4)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (1 << 30, 8 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 1 << 30)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 1 << 30)
    assert exchange._single_buffer_required(reference, [100 << 20, 100 << 20])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 2 << 30)
    assert not exchange._single_buffer_required(reference, [100 << 20, 100 << 20])


def test_exchange_pressure_reserves_gathers_and_credits_existing_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Account for a full amplitude rectangle without charging live receives twice."""
    exchange = object.__new__(dpt.StagedPairExchange)
    exchange._max_recv = 100 << 20
    exchange._workspace_elements = 0
    exchange._lookup_index_bytes = 0
    exchange._buffers = None
    exchange._send_index = {1: None}
    reference = SimpleNamespace(device=torch.device("cuda", 0), element_size=lambda: 4)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (1 << 30, 8 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 0)
    sizes = [100 << 20, 100 << 20]
    assert exchange._single_buffer_required(reference, sizes)
    # Meta tensors model receive capacities without allocating hundreds of MiB.
    exchange._buffers = [torch.empty(size, device="meta") for size in sizes]
    assert not exchange._single_buffer_required(reference, sizes)
    exchange._workspace_elements = 150 << 20
    assert exchange._single_buffer_required(reference, sizes)


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64, torch.complex128])
@pytest.mark.parametrize("pressure_source", ["local", "peer"])
def test_exchange_reassesses_cuda_and_reuses_largest_buffer(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    dtype: torch.dtype,
    pressure_source: str,
) -> None:
    """Growing local or peer pressure downgrades collectively without a third allocation."""
    exchange = object.__new__(dpt.StagedPairExchange)
    exchange.rank, exchange.world_size, exchange.group = 1, 4, None
    exchange.needed = [torch.empty(n) for n in (0, 3, 11, 5)]
    exchange._max_recv = 11
    exchange._workspace_elements = 0
    exchange._lookup_index_bytes = 0
    exchange._send_index = {1: None}
    exchange._buffers = exchange._buffer_key = None
    element_bytes = torch.empty((), dtype=dtype).element_size()
    reference = SimpleNamespace(
        device=torch.device("cuda", 0),
        dtype=dtype,
        element_size=lambda: element_bytes,
    )
    free_bytes = 1 << 30
    calls, allocations = [], []
    original_empty, original_tensor = torch.empty, torch.tensor

    def cpu_empty(size: int, **kwargs: Any) -> torch.Tensor:
        allocations.append(size)
        return original_empty(size, **(kwargs | {"device": "cpu"}))

    def cpu_tensor(value: Any, **kwargs: Any) -> torch.Tensor:
        return original_tensor(value, **(kwargs | {"device": "cpu"}))

    def reduce(flag: torch.Tensor, **kwargs: Any) -> None:
        assert kwargs["op"] == dist.ReduceOp.MAX
        calls.append(flag.item())
        if pressure_source == "peer" and len(calls) == 3:
            flag.fill_(1)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (free_bytes, 8 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 0)
    monkeypatch.setattr(dist, "all_reduce", reduce)
    exchange._ensure_buffers(reference)
    assert not exchange._single_buffer
    refs = [weakref.ref(buffer) for buffer in exchange._buffers]
    exchange._ensure_buffers(reference)
    assert len(calls) == 2 and len(allocations) == 2
    assert all(ref() is buffer for ref, buffer in zip(refs, exchange._buffers))
    if pressure_source == "local":
        free_bytes = (256 << 20) - (64 << 10)
    exchange._ensure_buffers(reference)
    assert calls == [0, 0, int(pressure_source == "local")]
    assert exchange._single_buffer and len(exchange._buffers) == 1
    assert exchange._buffers[0] is refs[0]() and refs[1]() is None
    assert len(allocations) == 2  # Downgrade reuses storage rather than allocating a third buffer.
    assert "one receive buffer" in caplog.text
    free_bytes = 1 << 30
    exchange._ensure_buffers(reference)
    assert exchange._single_buffer and len(calls) == 3 and len(allocations) == 2


def _serial_tile_operator_worker(
    rank: int, world_size: int, complex_values: bool, init_file: str, out_file: str
) -> None:
    """One pressured peer switches the full tiled matvec to serial receive reuse."""
    with patch.object(dpt.StagedPairExchange, "_single_buffer_required", return_value=rank == 0):
        _tile_operator_worker(rank, world_size, complex_values, init_file, out_file)


@pytest.mark.parametrize("complex_values", [False, True])
def test_single_receive_full_matvec_gloo(complex_values: bool, tmp_path: Path) -> None:
    """Four-rank serial reuse matches the full Hamiltonian for real and complex inputs."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is required")
    _run_spawned(_serial_tile_operator_worker, 4, (complex_values,), tmp_path, "serial_matvec")


@pytest.mark.parametrize("complex_values", [False, True])
def test_ab_slab_releases_previous_chunk_before_next_factors(
    monkeypatch: pytest.MonkeyPatch, complex_values: bool
) -> None:
    """Chunk lifetimes stay bounded without changing real or complex channel sums."""
    basis = _full_product(4, 2)
    helpers = generate_pair_helpers(basis, 4, device="cpu", block_matvec="on")
    integrals = _complex_integrals(4) if complex_values else _real_integrals(4)
    partition = davidson.partition_tiles(
        basis.n_unique_alphas, basis.n_unique_betas, 1, grid=(1, 1)
    )
    bounds = pair_tile_bounds(partition, basis, 0)
    assert helpers.blocks is not None
    frag = next(iter(dpt.pair_tile_fragments(helpers.blocks.by_beta, bounds)))
    group = helpers.blocks.by_beta.groups[frag.group]
    vector = torch.arange(basis.n_pairs, dtype=torch.float64).to(integrals.I2_eri.dtype)
    if complex_values:
        vector = vector * (1 + 2j)
    expected = torch.zeros_like(vector)
    got = torch.zeros_like(vector)
    kwargs = dict(
        src_row_offset=0,
        src_row_stop=group.n_rows,
        src_col_offset=0,
        src_col_stop=group.n_cols,
    )
    mult_pair_blocks.add_ab_slab(
        expected,
        vector,
        helpers,
        integrals,
        helpers.blocks.by_beta,
        frag,
        chunk_size=3,
        **kwargs,
    )
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    factor = mult_pair_blocks._alphabeta_pair_matrix
    scatter = torch.Tensor.index_add_
    calls = 0

    def checked_factor(*args: Any, **kwargs: Any) -> torch.Tensor:
        nonlocal calls
        assert all(ref() is None for ref in refs)
        calls += 1
        result = factor(*args, **kwargs)
        refs.append(weakref.ref(result))
        return result

    def checked_scatter(
        target: torch.Tensor, dim: int, index: torch.Tensor, source: torch.Tensor
    ) -> torch.Tensor:
        if target is got:
            refs.extend([weakref.ref(index._base), weakref.ref(source._base)])
        return scatter(target, dim, index, source)

    monkeypatch.setattr(mult_pair_blocks, "_alphabeta_pair_matrix", checked_factor)
    with patch.object(torch.Tensor, "index_add_", checked_scatter):
        mult_pair_blocks.add_ab_slab(
            got,
            vector,
            helpers,
            integrals,
            helpers.blocks.by_beta,
            frag,
            chunk_size=3,
            **kwargs,
        )
    assert calls > 1 and all(ref() is None for ref in refs)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n_roots", [1, 2])
def test_private_seed_released_before_local_matvec(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, n_roots: int
) -> None:
    """Free normalized seeds before H @ C while preserving starts and convergence."""
    count = 8
    diagonal = torch.arange(1, count + 1, dtype=dtype.to_real())
    hamiltonian = torch.diag(diagonal).to(dtype)
    coupling = 0.05j if dtype.is_complex else 0.05
    for i in range(count - 1):
        hamiltonian[i, i + 1] = coupling
        hamiltonian[i + 1, i] = hamiltonian[i, i + 1].conj()
    start = torch.eye(count, dtype=dtype)[:n_roots].clone()
    original_start, original_diagonal = start.clone(), diagonal.clone()
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    build = davidson._make_local_seed_block

    def tracked_seed(*args: Any, **kwargs: Any) -> torch.Tensor:
        seed = build(*args, **kwargs)
        refs.append(weakref.ref(seed))
        return seed

    calls = 0

    def matvec(vector: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        assert refs and all(ref() is None for ref in refs)
        return hamiltonian @ vector

    monkeypatch.setattr(davidson, "_make_local_seed_block", tracked_seed)
    context = DistributedContext(0, 1, "gloo", torch.device("cpu"))
    block_size = 2 if n_roots == 1 else 5
    eps = 2e-5 if dtype.to_real() == torch.float32 else 1e-9
    actual = davidson.davidson_distributed_local(
        diagonal,
        start,
        matvec,
        davidson.partition_vector(count, 1, 0),
        n=count,
        context=context,
        max_iters=200,
        block_size=block_size,
        eps=eps,
        n_roots=n_roots,
    )
    expected = davidson._solve_local_core(
        diagonal,
        start,
        lambda vector: hamiltonian @ vector,
        n_roots=n_roots,
        block_size=block_size,
        max_iters=200,
        eps=eps,
        de_tol=None,
        project_fn=None,
        reduce=lambda x: x,
        context=context,
        verbose=False,
    )
    assert len(refs) == 1 and calls > n_roots
    assert actual[2]["converged"] and expected[2]["converged"]
    assert actual[2]["history"] == expected[2]["history"]
    assert actual[2]["n_matvecs"] == expected[2]["n_matvecs"]
    torch.testing.assert_close(
        torch.as_tensor(actual[0], dtype=torch.float64).reshape(-1), expected[0], rtol=0, atol=0
    )
    assert torch.equal(actual[1].reshape(n_roots, count), expected[1])
    torch.testing.assert_close(
        expected[0],
        torch.linalg.eigvalsh(hamiltonian)[:n_roots].to(torch.float64),
        rtol=0,
        atol=eps,
    )
    assert torch.equal(start, original_start) and torch.equal(diagonal, original_diagonal)


@pytest.mark.parametrize("dtype", DTYPES)
def test_missed_root_seed_released_before_local_matvec(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    """Free both private seed blocks when a missed root starts another solve."""
    count = 8
    diagonal = torch.arange(1, count + 1, dtype=dtype.to_real())
    start = torch.eye(count, dtype=dtype)[1:3].clone()
    original_start = start.clone()
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    build, cat = davidson._make_local_seed_block, torch.cat
    checks = 0

    def tracked_seed(*args: Any, **kwargs: Any) -> torch.Tensor:
        seed = build(*args, **kwargs)
        refs.append(weakref.ref(seed))
        return seed

    def tracked_cat(*args: Any, **kwargs: Any) -> torch.Tensor:
        seed = cat(*args, **kwargs)
        assert seed.shape == (2, count)
        refs.append(weakref.ref(seed))
        return seed

    def missed_root(*_args: Any, **_kwargs: Any) -> tuple:
        nonlocal checks
        checks += 1
        return checks == 1, torch.eye(count, dtype=dtype)[0], 1.0, 0

    def matvec(vector: torch.Tensor) -> torch.Tensor:
        assert refs and all(ref() is None for ref in refs)
        return diagonal * vector

    monkeypatch.setattr(davidson, "_make_local_seed_block", tracked_seed)
    monkeypatch.setattr(davidson, "_missed_root_local", missed_root)
    with patch.object(torch, "cat", tracked_cat):
        energies, _, info = davidson.davidson_distributed_local(
            diagonal,
            start,
            matvec,
            davidson.partition_vector(count, 1, 0),
            n=count,
            context=DistributedContext(0, 1, "gloo", torch.device("cpu")),
            max_iters=20,
            block_size=3,
            eps=1e-5,
            n_roots=2,
            missed_root_check=True,
        )
    assert checks == 2 and len(refs) == 2 and all(ref() is None for ref in refs)
    assert info["converged"] and info["n_matvecs"] == 4
    assert [check["found"] for check in info["missed_root_checks"]] == [True, False]
    torch.testing.assert_close(energies, diagonal[:2].to(torch.float64), rtol=0, atol=0)
    assert torch.equal(start, original_start)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n_roots", [1, 2])
def test_initial_ritz_storage_is_deferred(dtype: torch.dtype, n_roots: int) -> None:
    """Real/complex multi-root seeds converge without allocating unused initial Ritz blocks."""
    count = 8
    diagonal = torch.arange(1, count + 1, dtype=dtype.to_real())
    seed = torch.eye(count, dtype=dtype)[:n_roots]
    allocations = []
    calls = 0
    zeros, zeros_like, empty, empty_like = (
        torch.zeros,
        torch.zeros_like,
        torch.empty,
        torch.empty_like,
    )

    def tracked(factory: Callable) -> Callable:
        def allocate(*args: Any, **kwargs: Any) -> torch.Tensor:
            result = factory(*args, **kwargs)
            allocations.append(result.shape)
            return result

        return allocate

    def matvec(vector: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls <= n_roots:
            assert (n_roots, count) not in allocations
        return diagonal * vector

    with (
        patch.object(torch, "zeros", tracked(zeros)),
        patch.object(torch, "zeros_like", tracked(zeros_like)),
        patch.object(torch, "empty", tracked(empty)),
        patch.object(torch, "empty_like", tracked(empty_like)),
    ):
        energies, vectors, info = davidson._solve_local_core(
            diagonal,
            seed,
            matvec,
            n_roots=n_roots,
            block_size=4,
            max_iters=10,
            eps=1e-5,
            de_tol=None,
            project_fn=None,
            reduce=lambda x: x,
            context=davidson.DistributedContext(0, 1, "gloo", torch.device("cpu")),
            verbose=False,
        )
    assert info["converged"] and info["n_matvecs"] == n_roots
    torch.testing.assert_close(energies, diagonal[:n_roots].to(torch.float64))
    torch.testing.assert_close(vectors.abs(), seed.abs())


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("width", [4, 6])
@pytest.mark.parametrize("offset,stop", [(0, 31), (7, 24), (40, 50)])
def test_slab_filter_batches_preserve_order_and_bound_workspace(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, width: int, offset: int, stop: int
) -> None:
    """Bound singles/doubles masks and copies while preserving every survivor and label."""
    moves = tuple((torch.arange(31) + i).to(dtype) for i in range(width))
    originals = tuple(m.clone() for m in moves)
    reference = mult_pair_blocks._slab_moves(moves, offset, stop)
    monkeypatch.setattr(mult_pair_blocks, "_SLAB_MOVE_FILTER_BYTES", 128)
    filter_moves = mult_pair_blocks._slab_moves
    counts = []

    def checked(table: tuple[torch.Tensor, ...], lo: int, hi: int) -> Any:
        counts.append(table[0].numel())
        return filter_moves(table, lo, hi)

    monkeypatch.setattr(mult_pair_blocks, "_slab_moves", checked)
    chunks = list(mult_pair_blocks._slab_move_chunks(moves, offset, stop))
    entry_bytes = 2 + moves[1].element_size() + sum(m.element_size() for m in moves)
    assert max(counts) * entry_bytes <= 128
    if reference is None:
        assert not chunks
    else:
        for i, expected in enumerate(reference):
            assert torch.equal(torch.cat([chunk[i] for chunk in chunks]), expected)
    for actual, original in zip(moves, originals):
        assert torch.equal(actual, original)


def test_small_slab_filter_releases_unfiltered_table() -> None:
    """Small workloads retain no raw table in the iterator while applying survivors."""
    moves = tuple(torch.arange(10) + i for i in range(4))
    refs = [weakref.ref(m) for m in moves]
    chunks = mult_pair_blocks._slab_move_chunks(moves, 3, 7)
    del moves
    assert all(ref() is None for ref in refs)
    assert len(list(chunks)) == 1


def _bounded_filter_tile_worker(
    rank: int, world_size: int, complex_values: bool, init_file: str, out_file: str
) -> None:
    """Force multiple filter batches in the four-rank Hamiltonian reference check."""
    with patch.object(mult_pair_blocks, "_SLAB_MOVE_FILTER_BYTES", 128):
        _tile_operator_worker(rank, world_size, complex_values, init_file, out_file)


@pytest.mark.parametrize("complex_values", [False, True])
def test_bounded_slab_filter_full_matvec_gloo(complex_values: bool, tmp_path: Path) -> None:
    """Both spin channels preserve the full-space real/complex matvec across bounded batches."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is required")
    _run_spawned(_bounded_filter_tile_worker, 4, (complex_values,), tmp_path, "bounded_filter")


@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_release_receive_buffers_preserves_plan(dtype: torch.dtype) -> None:
    """Release values and their key while leaving routing metadata available for reuse."""
    exchange = SimpleNamespace(
        _buffers=[torch.empty(3, dtype=dtype), torch.empty(5, dtype=dtype)],
        _buffer_key=(dtype, torch.device("cpu")),
        needed=[torch.arange(3)],
    )
    refs = [weakref.ref(buffer) for buffer in exchange._buffers]
    plan = exchange.needed
    operator = object.__new__(dpt.LocalPairTileOperator)
    operator._exchange = exchange
    assert operator.release_receive_buffers() == 8 * torch.empty(0, dtype=dtype).element_size()
    assert all(ref() is None for ref in refs)
    assert exchange._buffers is None and exchange._buffer_key is None
    assert exchange.needed is plan
    assert operator.release_receive_buffers() == 0


def _rebuild_receive_worker(
    rank: int,
    world_size: int,
    complex_values: bool,
    serial: bool,
    init_file: str,
    out_file: str,
) -> None:
    """A second matvec rebuilds released buffers collectively using a changing vector."""
    original = dpt.LocalPairTileOperator.__call__

    def checked(operator: dpt.LocalPairTileOperator, vector: torch.Tensor) -> torch.Tensor:
        result = original(operator, vector)
        refs = [weakref.ref(buffer) for buffer in operator._exchange._buffers]
        plan = operator._exchange.needed
        assert operator.release_receive_buffers() > 0
        assert all(ref() is None for ref in refs)
        repeated = original(operator, vector * 2)
        assert operator._exchange.needed is plan
        assert operator._exchange._buffers is not None
        torch.testing.assert_close(repeated, 2 * result, rtol=1e-12, atol=1e-12)
        return result

    with (
        patch.object(dpt.LocalPairTileOperator, "__call__", checked),
        patch.object(
            dpt.StagedPairExchange, "_single_buffer_required", return_value=serial and rank == 0
        ),
    ):
        _tile_operator_worker(rank, world_size, complex_values, init_file, out_file)


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("serial", [False, True])
def test_released_receive_buffers_rebuild_gloo(
    complex_values: bool, serial: bool, tmp_path: Path
) -> None:
    """Real/complex four-rank matvecs retain correctness after either schedule releases values."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is required")
    _run_spawned(_rebuild_receive_worker, 4, (complex_values, serial), tmp_path, "rebuild_receive")


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("n_roots", [1, 2])
@pytest.mark.parametrize("pressure", [False, True])
def test_receive_buffers_release_before_connectivity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    complex_values: bool,
    n_roots: int,
    pressure: bool,
) -> None:
    """Retire receives and pressured caches without changing real/complex multiroot energies."""
    if not (dist.is_available() and dist.is_gloo_available()):
        pytest.skip("gloo is required")
    h1, eri, strings = _synthetic_h4()
    if complex_values:
        h1 = h1.astype(np.complex128)
        h1[0, 1] += 0.02j
        h1[1, 0] -= 0.02j
    basis = [(np.repeat(strings, len(strings)), np.tile(strings, len(strings)))]
    kwargs = dict(
        device="cpu",
        mode="gdb",
        matvec_impl="torch",
        n_roots=n_roots,
        dtype=torch.complex128 if complex_values else torch.float64,
        apply_ab_projection=False,
        davidson_block_size=8,
        davidson_tolerance=1e-8,
        max_davidson_iters=100,
        gdb_kwargs={"block_matvec": "on"},
        verbose=False,
    )
    reference = make_torch_sci_solver(**kwargs)(basis, h1, eri, 4, (2, 2))
    engine = make_torch_sci_solver(**kwargs)
    engine._distributed_ctx = DistributedContext(
        rank=0,
        world_size=1,
        backend="gloo",
        device=torch.device("cpu"),
        matvec="local",
        tile=(1, 1),
    )
    engine._inside_distributed = True
    operators = []
    refs = []
    move_refs = []
    checked = False
    constructor = dpt.LocalPairTileOperator
    run = engine._run_davidson_distributed_local
    components = engine._pair_blocks

    def capture(*args: Any, **kw: Any) -> dpt.LocalPairTileOperator:
        operator = constructor(*args, **kw)
        operators.append(operator)
        return operator

    def seed_buffers(*args: Any, **kw: Any) -> Any:
        result = run(*args, **kw)
        exchange = operators[-1]._exchange
        exchange._buffers = [torch.empty(3), torch.empty(7)]
        exchange._buffer_key = (torch.float32, torch.device("cpu"))
        refs.extend(weakref.ref(buffer) for buffer in exchange._buffers)
        for cache in (operators[-1]._ss_move_cache, operators[-1]._ab_move_cache):
            assert cache is not None
            payload = torch.empty(7)
            cache.entries[("lifetime",)] = (payload,)
            cache.used_bytes += payload.numel() * payload.element_size()
            cache.full = True
            move_refs.append(weakref.ref(payload))
        return result

    def check_components(*args: Any, **kw: Any) -> Any:
        nonlocal checked
        assert refs and all(ref() is None for ref in refs)
        assert operators[-1]._exchange._buffers is None
        assert all((ref() is None) == pressure for ref in move_refs)
        if pressure:
            assert all(
                not cache.full and cache.used_bytes == 0
                for cache in (operators[-1]._ss_move_cache, operators[-1]._ab_move_cache)
            )
        checked = True
        return components(*args, **kw)

    monkeypatch.setattr(dpt, "LocalPairTileOperator", capture)
    monkeypatch.setattr(engine, "_run_davidson_distributed_local", seed_buffers)
    monkeypatch.setattr(engine, "_pair_blocks", check_components)
    if pressure:
        monkeypatch.setattr(
            qiskit_adapter,
            "_pair_connectivity_budget",
            lambda _n, budget, _device, _context: min(budget, 32 << 10),
        )
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1)
    try:
        actual = engine(basis, h1, eri, 4, (2, 2))
        assert checked
        assert [root.energy for root in actual[0].states] == pytest.approx(
            [root.energy for root in reference[0].states], abs=1e-8
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "count,expected",
    [
        (10_000_000, torch.int64),
        (16_777_216, torch.int32),
        (1_100_000_000, torch.int32),
        (2**31 - 1, torch.int32),
        (2**31, torch.int64),
        (3_000_000_000, torch.int64),
    ],
)
def test_remote_order_narrows_before_upload_without_overflow(
    count: int, expected: torch.dtype
) -> None:
    """Virtual large bases retain terminal IDs and never upload a wide intermediate."""
    ids = torch.tensor([0, count // 2, count - 1], dtype=torch.int64)
    operator = object.__new__(dpt.LocalPairTileOperator)
    operator.bounds = SimpleNamespace(n_pairs=count)
    operator._needed_stages = [ids, ids]
    uploads = []
    original_to = torch.Tensor.to

    def to(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if args and args[0] == torch.device("cuda", 0):
            uploads.append((tensor.dtype, tensor.numel()))
            return tensor
        return original_to(tensor, *args, **kwargs)

    with patch.object(torch.Tensor, "to", to):
        got = operator._stage_order(1, SimpleNamespace(device=torch.device("cuda", 0)))
    assert uploads == [(expected, 3)] and got.dtype == expected
    assert torch.equal(got.to(torch.int64), ids) and ids.dtype == torch.int64
    assert operator._stage_order(1, torch.empty(0)).data_ptr() == ids.data_ptr()


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_remote_rectangle_uses_matching_narrow_ids(
    monkeypatch: pytest.MonkeyPatch, bounded: bool, dtype: torch.dtype
) -> None:
    """Both gather paths keep exact complex amplitudes with IDs near the int32 bound."""
    grid = 2**31 - 100 + torch.arange(12, dtype=torch.int64)
    group = pair_blocks._Group(torch.arange(3), torch.arange(4), pair_idx=grid)
    rect = dpt._ByBetaRect(0, 1, 3, 1, 4, (), ())
    operator = object.__new__(dpt.LocalPairTileOperator)
    source = torch.randn(12, dtype=dtype)
    monkeypatch.setattr(operator, "_stage_order", lambda _stage, _buffer: grid.to(torch.int32))
    monkeypatch.setattr(dpt, "_RECT_LOOKUP_MIN_BYTES", 0 if bounded else 1 << 30)
    monkeypatch.setattr(dpt, "_RECT_LOOKUP_CHUNK_ELEMENTS", 2)
    searchsorted = torch.searchsorted
    seen = []

    def search(order: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        assert order.dtype == query.dtype == torch.int32
        seen.append(query.numel())
        return searchsorted(order, query)

    monkeypatch.setattr(torch, "searchsorted", search)
    got = operator._rect_values(1, source, source, group, rect)
    assert torch.equal(got, source.reshape(3, 4)[1:3, 1:4].flatten())
    assert seen and (max(seen) <= 2 if bounded else seen == [6])


def test_exchange_pressure_includes_full_remote_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """A whole ordering upload can require one receive even when query batches are small."""
    exchange = object.__new__(dpt.StagedPairExchange)
    exchange._max_recv = 100 << 20
    exchange._workspace_elements = 1
    exchange._buffers = None
    exchange._send_index = {1: None}
    reference = SimpleNamespace(device=torch.device("cuda", 0), element_size=lambda: 4)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (1400 << 20, 8 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 0)
    sizes = [100 << 20, 100 << 20]
    exchange._lookup_index_bytes = 0
    assert not exchange._single_buffer_required(reference, sizes)
    for width in (4, 8):
        exchange._lookup_index_bytes = width
        assert exchange._single_buffer_required(reference, sizes)


@pytest.mark.parametrize("count", [10_000_000, 1_000_000_000, 2**31])
def test_connectivity_budget_preserves_forest_headroom_and_peer_minimum(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    """The budget tracks free/reusable GPU bytes and the exact distributed ID width."""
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
    assert qiskit_adapter._pair_connectivity_budget(count, 8 << 30, device, context) == peer
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda _device: (count * 16 + (512 << 20), 80 << 30)
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 2 << 30)
    peer = 8 << 30
    budget = qiskit_adapter._pair_connectivity_budget(count, 8 << 30, device, context)
    forest_bytes = count * (16 if count < 2**31 else 24)
    if count < 2**31:
        assert 2 * budget + forest_bytes + (128 << 20) <= count * 16 + (512 << 20)
        assert budget < 8 << 30
    else:
        assert budget == 32 << 10
    assert qiskit_adapter._pair_connectivity_budget(count, 8 << 30, torch.device("cpu")) == 8 << 30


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
