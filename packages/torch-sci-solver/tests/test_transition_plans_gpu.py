"""Compare changing-vector cached GDB matvecs with the independent batched CUDA path."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import os

import pytest
import torch

pytest.importorskip("triton")

from test_mult_pair_blocks_triton import (  # noqa: E402
    _basis,
    _cuda,
    _FullVectorExchange,
    _helpers,
    _integrals,
    _randn,
    _tile_output,
)
from torch_sci_solver.torch_impl import distributed_pairs_tile as dpt  # noqa: E402
from torch_sci_solver.torch_impl.distributed_davidson import (  # noqa: E402
    partition_tiles,
    partition_vector,
)
from torch_sci_solver.torch_impl.distributed_pairs import LocalPairOperator  # noqa: E402
from torch_sci_solver.torch_impl.mult_pair_blocks_triton import (  # noqa: E402
    _launch_transition_plan,
)
from torch_sci_solver.torch_impl.mult_pairs import (  # noqa: E402
    make_diag_terms_pair_local,
    make_diag_terms_pair_torch,
    mult_pair_torch,
)
from torch_sci_solver.torch_impl.pair_tiles import pair_tile_bounds  # noqa: E402
from torch_sci_solver.torch_impl.pairs import StructuralPairBasis  # noqa: E402
from torch_sci_solver.torch_impl.transition_plans import _TransitionPlanCache  # noqa: E402

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("is_alpha", [True, False])
@pytest.mark.parametrize("n_limbs", [1, 2, 3])
def test_plan_sign_matches_integer_popcount(
    dtype: torch.dtype, is_alpha: bool, n_limbs: int
) -> None:
    """Odd counts stay negative; TRITON_INTERPRET=1 also exercises the CPU SWAR path."""
    device = torch.device("cpu") if os.environ.get("TRITON_INTERPRET", "0") == "1" else _cuda()
    values = [0, 1, 2, 3, 1 << 63, (1 << 63) | 1, (1 << 64) - 1]
    if n_limbs > 1:
        values += [1 << 64, (1 << 63) | (1 << 64), 1 << (64 * n_limbs - 1)]
    values += [(1 << (64 * n_limbs)) - 1]
    rows = []
    for value in values:
        words = [(value >> (64 * limb)) & ((1 << 64) - 1) for limb in range(n_limbs)]
        rows.append([word - (1 << 64) if word >= 1 << 63 else word for word in words])
    spectator = torch.tensor(rows, dtype=torch.int64, device=device)
    moving = torch.zeros((1, n_limbs), dtype=torch.int64, device=device)
    adets, bdets = (moving, spectator) if is_alpha else (spectator, moving)
    x = torch.arange(1, len(values) + 1, dtype=dtype, device=device)
    out = torch.full_like(x, 0.25)
    plan = (
        torch.tensor([0, 1], dtype=torch.int64, device=device),
        torch.tensor([0], dtype=torch.int64, device=device),
        torch.ones(1, dtype=dtype, device=device),
        torch.full((1, n_limbs), -1, dtype=torch.int64, device=device),
    )
    m_b = len(values) if is_alpha else 1
    _launch_transition_plan(
        plan, adets, bdets, x, out, m_b, len(values), m_b, is_alpha, n_limbs, 16
    )
    expected_sign = torch.tensor(
        [(-1) ** value.bit_count() for value in values], dtype=dtype, device=device
    )
    torch.testing.assert_close(out, 0.25 + expected_sign * x, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("basis_name", ["full_product", "tier", "structural"])
@pytest.mark.parametrize("cpu_bytes,fused_plan", [(1 << 20, False), (1 << 20, True), (0, True)])
def test_changing_vectors_full_and_local(
    dtype: torch.dtype, basis_name: str, cpu_bytes: int, fused_plan: bool
) -> None:
    """Full, structural and owned-row plans reuse exact factors for fresh vectors."""
    device = _cuda()
    basis, norb = _basis(basis_name, device)
    helpers = _helpers(basis, norb, device)
    integrals = _integrals(norb, device, dtype)
    if isinstance(basis, StructuralPairBasis):
        alpha, beta = basis.pair_strings(torch.arange(basis.n_pairs, device=device))
        hii = make_diag_terms_pair_local(alpha, beta, norb, integrals)
    else:
        hii = make_diag_terms_pair_torch(basis, norb, integrals)
    bounds = partition_vector(basis.n_pairs, 1, 0)
    local = LocalPairOperator(
        hii,
        basis,
        helpers,
        norb,
        integrals,
        bounds,
        triton_matvec=True,
        transition_cache_bytes=cpu_bytes,
        transition_workspace_bytes=128,
        fused_plan_construction=fused_plan,
        fused_singles=True,
    )
    cache = _TransitionPlanCache(cpu_bytes, 128, fused_plan_construction=fused_plan)
    tolerance = 2e-5 if dtype == torch.float32 else 1e-12
    for seed in (0, 1, 2):
        x = _randn(basis.n_pairs, dtype, device, seed)
        expected = mult_pair_torch(hii, x, basis, helpers, norb, integrals)
        actual = mult_pair_torch(
            hii,
            x,
            basis,
            helpers,
            norb,
            integrals,
            triton_matvec=True,
            plan_cache=cache,
            fused_singles=True,
        )
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(local(x), expected, atol=tolerance, rtol=tolerance)
    if cpu_bytes:
        assert cache.hits > 0 and local._transition_cache.hits > 0
    else:
        for state in (cache, local._transition_cache):
            assert state.hits == state.misses == state.uploaded_bytes == state.used_bytes == 0
            assert not state.entries and state.controller is None
    assert cache.used_bytes <= cache.budget_bytes
    if fused_plan:
        assert cache.fused_construction_moves > 0
        assert cache.peak_construction_bytes <= 128
    assert all(value.device.type == "cpu" for plan in cache.entries.values() for value in plan)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cpu_bytes,fused_plan", [(1 << 20, False), (1 << 20, True), (0, True)])
def test_changing_vectors_staged_tiles(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch, cpu_bytes: int, fused_plan: bool
) -> None:
    """Simulated peer stages preserve source strides and rank-local cache ownership."""
    device = _cuda()
    basis, norb = _basis("full_product", device)
    helpers = _helpers(basis, norb, device)
    integrals = _integrals(norb, device, dtype)
    partition = partition_tiles(basis.n_unique_alphas, basis.n_unique_betas, 4, grid=(2, 2))
    monkeypatch.setattr(dpt, "StagedPairExchange", _FullVectorExchange)
    operators = []
    for rank in range(4):
        bounds = pair_tile_bounds(partition, basis, rank)
        operators.append(
            dpt.LocalPairTileOperator(
                torch.zeros(bounds.local_size, dtype=dtype, device=device),
                basis,
                helpers,
                norb,
                integrals,
                bounds,
                partition,
                rank=rank,
                world_size=4,
                triton_matvec=True,
                transition_cache_bytes=cpu_bytes,
                transition_workspace_bytes=128,
                fused_plan_construction=fused_plan,
                fused_singles=True,
            )
        )
    tolerance = 2e-5 if dtype == torch.float32 else 1e-12
    for seed in (0, 1, 2):
        x = _randn(basis.n_pairs, dtype, device, seed)
        _FullVectorExchange.full = x
        for rank, operator in enumerate(operators):
            expected = _tile_output(
                basis,
                helpers,
                integrals,
                partition,
                x,
                rank,
                triton_matvec=False,
                monkeypatch=monkeypatch,
            )
            actual = operator(x[operator.bounds.pair_index])
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert len({id(op._transition_cache) for op in operators}) == len(operators)
    if cpu_bytes:
        assert sum(op._transition_cache.hits for op in operators) > 0
    else:
        assert all(not op._transition_cache.entries for op in operators)
        assert sum(op._transition_cache.uploaded_bytes for op in operators) == 0
    if fused_plan:
        assert sum(op._transition_cache.fused_construction_moves for op in operators) > 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("is_alpha", [True, False])
@pytest.mark.parametrize("limbs", [1, 2, 3])
def test_chunked_long_rows_and_source_stride(
    dtype: torch.dtype, is_alpha: bool, limbs: int
) -> None:
    """Split a long row repeatedly, preserving full output coordinates, signs and source strides."""
    from torch_sci_solver.torch_impl.mult_pair_blocks_triton import _apply_cpu_transition_plan

    device = _cuda()
    spectator = torch.tensor(
        [[0] * limbs, [-1] * limbs, [-(1 << 63)] * limbs, [3] * limbs],
        dtype=torch.int64,
        device=device,
    )
    moving = torch.zeros((3, limbs), dtype=torch.int64, device=device)
    a, b = (moving, spectator) if is_alpha else (spectator, moving)
    stride, width = 7, 4 if is_alpha else 3
    x = torch.arange(28, dtype=dtype, device=device)
    out = torch.full((12,), 0.25, dtype=dtype, device=device)
    masks = torch.tensor(
        [[-1 if k % 2 else -(1 << 63)] * limbs for k in range(20)], dtype=torch.int64
    )
    plan = (
        torch.tensor([0, 0, 17, 20]),
        torch.arange(20) % 3,
        torch.full((20,), 0.125, dtype=dtype),
        masks,
    )
    cache = _TransitionPlanCache(4096, 80)
    cache.store(b"plan", plan)
    _apply_cpu_transition_plan(
        cache, cache.get(b"plan"), a, b, x, out, width, 12, stride, is_alpha, limbs, 16
    )
    expected = torch.full((12,), 0.25, dtype=dtype)
    for row in range(3):
        for spec in range(4):
            output = row * width + spec if is_alpha else spec * width + row
            for move in range(int(plan[0][row]), int(plan[0][row + 1])):
                count = sum(
                    (int(word) & int(mask) & ((1 << 64) - 1)).bit_count()
                    for word, mask in zip(spectator[spec].cpu(), masks[move], strict=True)
                )
                address = (
                    int(plan[1][move]) * stride + spec
                    if is_alpha
                    else spec * stride + int(plan[1][move])
                )
                expected[output] += 0.125 * (-1 if count & 1 else 1) * float(x[address].item())
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
    assert cache.stats()["gpu_peak_plan_bytes"] <= 80
