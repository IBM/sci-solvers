"""Compare default fused GDB matvecs with independent batched CUDA arithmetic."""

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
    _launch_factor_batch,
)
from torch_sci_solver.torch_impl.mult_pairs import (  # noqa: E402
    make_diag_terms_pair_local,
    make_diag_terms_pair_torch,
    mult_pair_torch,
)
from torch_sci_solver.torch_impl.pair_tiles import pair_tile_bounds  # noqa: E402
from torch_sci_solver.torch_impl.pairs import StructuralPairBasis  # noqa: E402

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_singles_arithmetic_matches_selected_precision(
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled singles use FP32 arithmetic for FP32 inputs and FP64 for FP64 inputs."""
    from torch_sci_solver.torch_impl import mult_pair_singles_triton as singles

    device = _cuda()
    basis, norb = _basis("full_product", device)
    helpers = _helpers(basis, norb, device)
    integrals = _integrals(norb, device, dtype)
    hii = make_diag_terms_pair_torch(basis, norb, integrals)
    kernel = singles._block_singles_kernel
    assembly = []

    class Capture:
        """Forward actual CUDA launches and retain the generated PTX."""

        def __getitem__(self, grid: tuple) -> object:
            def launch(*args: object, **kwargs: object) -> object:
                compiled = kernel[grid](*args, **kwargs)
                assembly.append(compiled.asm["ptx"])
                return compiled

            return launch

    monkeypatch.setattr(singles, "_block_singles_kernel", Capture())
    vector = _randn(basis.n_pairs, dtype, device, 0)
    expected = mult_pair_torch(hii, vector, basis, helpers, norb, integrals)
    actual = mult_pair_torch(
        hii,
        vector,
        basis,
        helpers,
        norb,
        integrals,
        triton_matvec=True,
    )
    tolerance = 2e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert assembly
    assert all((".f64" in ptx) == (dtype == torch.float64) for ptx in assembly)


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
    _launch_factor_batch(plan, adets, bdets, x, out, m_b, len(values), m_b, is_alpha, n_limbs, 16)
    expected_sign = torch.tensor(
        [(-1) ** value.bit_count() for value in values], dtype=dtype, device=device
    )
    torch.testing.assert_close(out, 0.25 + expected_sign * x, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("basis_name", ["full_product", "tier", "structural"])
@pytest.mark.parametrize("strided", [False, True])
def test_changing_vectors_full_and_local(
    dtype: torch.dtype, basis_name: str, strided: bool
) -> None:
    """Default fused full, structural and owned-row operators agree for changing vectors."""
    device = _cuda()
    basis, norb = _basis(basis_name, device)
    helpers = _helpers(basis, norb, device)
    integrals = _integrals(norb, device, dtype)
    if strided:
        integrals.I1 = integrals.I1.transpose(0, 1)
        eri = getattr(integrals.I2_eri, "_spatial", integrals.I2_eri)
        if integrals.eri_compact:
            from torch_sci_solver.torch_impl.integrals import CompactEri

            integrals.I2_eri = CompactEri(eri.transpose(0, 3))
        else:
            integrals.I2_eri = eri.transpose(0, 3)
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
    )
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
        )
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(local(x), expected, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_changing_vectors_staged_tiles(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulated peer stages preserve source strides with both fused kernels."""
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
