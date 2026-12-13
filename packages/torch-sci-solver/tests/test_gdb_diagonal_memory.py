"""Memory-policy and result tests for GDB diagonal construction."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import pytest
import torch
from torch_sci_solver.torch_impl import mult_pairs
from torch_sci_solver.torch_impl.integrals import TorchIntegrals
from torch_sci_solver.torch_impl.pairs import pair_basis_from_arrays


@pytest.mark.parametrize("n_spinorb", [8, 120, 260])
@pytest.mark.parametrize("free_bytes", [1 << 30, 60 << 30])
def test_diagonal_batch_fits_available_memory_and_keeps_caller_cap(
    n_spinorb: int, free_bytes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tight devices get smaller batches; ample memory retains the original two-million cap."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free_bytes, 80 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    device = torch.device("cuda")
    chunk = mult_pairs._diagonal_chunk(2_000_000, n_spinorb, device, 2_000_000)
    estimated_bytes = 40 * n_spinorb + 32 * ((n_spinorb + 63) // 64) + 32
    assert 1 <= chunk <= 2_000_000
    assert chunk * estimated_bytes <= free_bytes // 2
    if free_bytes == 60 << 30:
        assert chunk == 2_000_000
    assert mult_pairs._diagonal_chunk(7, n_spinorb, device, 2_000_000) <= 7


def test_diagonal_batch_counts_reusable_allocator_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cached CUDA blocks remain usable even when the driver reports no free bytes."""
    n_spinorb = 120
    estimated_bytes = 40 * n_spinorb + 32 * ((n_spinorb + 63) // 64) + 32
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 80 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 10 << 20)
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", lambda device: (10 << 20) + 4 * estimated_bytes
    )
    assert mult_pairs._diagonal_chunk(10, n_spinorb, torch.device("cuda"), 2) == 2


def test_diagonal_batch_rejects_pathological_cuda_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Large diagonal setup fails instead of reducing to one-pair CUDA batches."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 80 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    with pytest.raises(RuntimeError, match="GDB diagonal setup"):
        mult_pairs._diagonal_chunk(2_000_000, 120, torch.device("cuda"), 2_000_000)


def test_cpu_diagonal_does_not_query_cuda_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Portable CPU batching retains its original behavior and never initializes CUDA."""

    def forbidden(_device: torch.device) -> None:
        raise AssertionError("A CPU diagonal must not query CUDA")

    monkeypatch.setattr(torch.cuda, "mem_get_info", forbidden)
    assert mult_pairs._diagonal_chunk(123, 120, torch.device("cpu"), 123) == 123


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
