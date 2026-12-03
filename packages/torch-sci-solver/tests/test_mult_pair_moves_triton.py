"""Verify both GPU discovery algorithms against portable move enumeration."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import builtins
import itertools
import os
import runpy
from pathlib import Path
from typing import Any

import pytest
import torch
from torch_sci_solver.torch_impl import mult_pair_blocks as blocks
from torch_sci_solver.torch_impl import mult_pair_moves_triton as moves


@pytest.mark.parametrize("order", [1, 2])
def test_discovery_layout_counts_and_bounds(order: int) -> None:
    """Discovery chooses work by target size and bounds its positions/count workspace."""
    expected = 779 if order == 1 else 140_220
    for n_dst in (8, expected, expected + 1):
        n_per, pairwise, rows = moves._layout(60, 41, order, n_dst)
        assert n_per == expected and pairwise == (n_dst <= expected)
        tiles = ((n_dst if pairwise else expected) + moves._BLOCK - 1) // moves._BLOCK
        assert rows * (4 * 60 + 16 * tiles) <= moves._WORKSPACE_BYTES


def test_optional_discovery_preserves_cpu_import() -> None:
    """A CPU tensor never dispatches to the optional GPU enumerators."""
    assert not moves.moves_available(torch.tensor([3, 5]), 4)


@pytest.mark.parametrize(
    "module", ["mult_pair_moves_triton", "connectivity_triton", "connectivity"]
)
def test_optional_kernels_handle_broken_triton_import(
    module: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broken optional imports leave discovery and connectivity on their portable paths."""
    original_import = builtins.__import__

    def broken_triton_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "triton":
            raise OSError("Broken Triton installation")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_triton_import)
    namespace = runpy.run_path(str(Path(moves.__file__).with_name(f"{module}.py")))
    assert not namespace["_HAVE_TRITON"]


def _device() -> torch.device:
    """Use the interpreter when requested, otherwise require a real NVIDIA GPU."""
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA CUDA is required")
    return torch.device("cuda")


def _fixture(norb: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Include signed high limbs, cross-limb moves and deliberately permuted uid lists."""
    orbitals = (
        list(range(8))
        if norb == 8
        else (
            [0, 1, 2, 60, 61, 62, 63] if norb == 64 else [0, 1, 62, 63, 64, 65, 126, 127, 128, 129]
        )
    )
    values = [sum(1 << i for i in occ) for occ in itertools.combinations(orbitals, 3)]
    limbs = (norb + 63) // 64
    rows = []
    for value in values:
        words = [(value >> (64 * k)) & ((1 << 64) - 1) for k in range(limbs)]
        rows.append([w - (1 << 64) if w >= 1 << 63 else w for w in words])
    unique = torch.tensor(rows, dtype=torch.int64, device=device)
    if limbs == 1:
        unique = unique[:, 0]
    generator = torch.Generator().manual_seed(4)
    target = torch.randperm(len(values), generator=generator)[:24].to(device)
    source = torch.randperm(len(values), generator=generator)[:3].to(device)
    return unique, source, target


def _compare(
    unique: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
    norb: int,
    order: int,
    spin: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the unchanged PyTorch GPU path as an exact ordering/label oracle."""
    if os.environ.get("TRITON_INTERPRET") == "1" and moves._BLOCK == 256:
        # Larger interpreter tiles reduce Python loop overhead; GPU tests use the production width.
        monkeypatch.setattr(moves, "_BLOCK", 4096)
    monkeypatch.setattr(moves, "moves_available", lambda *_args: False)
    reference = blocks._single_moves if order == 1 else blocks._double_moves
    expected = reference(source, target, unique, n_orb=norb, n_particles=3, spin_offset=spin)
    got = moves.enumerate_moves(
        source,
        target,
        unique,
        n_orb=norb,
        n_particles=3,
        spin_offset=spin,
        order=order,
    )
    assert (got is None) == (expected is None)
    if got is not None:
        assert len(got) == 2 + 2 * order
        for actual, wanted in zip(got, expected, strict=True):
            assert actual.dtype == torch.int64 and actual.is_contiguous()
            torch.testing.assert_close(actual, wanted, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("norb", [8, 64, 130])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("spin", [0, 1])
@pytest.mark.parametrize("pairwise", [False, True])
def test_discovery_matches_portable_moves(
    norb: int,
    order: int,
    spin: int,
    pairwise: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both strategies preserve all moves and their exact portable order across limb boundaries."""
    device = _device()
    unique, source, target = _fixture(norb, device)
    original = moves._layout

    def layout(n_orb: int, n_particles: int, excitation_order: int, n_dst: int) -> tuple:
        n_per, _, rows = original(n_orb, n_particles, excitation_order, n_dst)
        return n_per, pairwise, rows

    monkeypatch.setattr(moves, "_layout", layout)
    _compare(unique, source, target, norb, order, spin, monkeypatch)


@pytest.mark.gpu
@pytest.mark.parametrize("order", [1, 2])
def test_discovery_handles_empty_and_duplicate_targets(
    order: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty/full sectors return no moves; duplicate target values use the first sorted match."""
    device = _device()
    unique, source, target = _fixture(8, device)
    target = torch.cat((target, target[:4]))
    _compare(unique, source, target, 8, order, 0, monkeypatch)
    for src, dst, particles in (
        (source[:0], target, 3),
        (source, target[:0], 3),
        (source, target, 0),
        (source, target, 8),
    ):
        assert (
            moves.enumerate_moves(
                src,
                dst,
                unique,
                n_orb=8,
                n_particles=particles,
                spin_offset=0,
                order=order,
            )
            is None
        )
    assert (
        moves.enumerate_moves(
            source[:1],
            source[:1],
            unique,
            n_orb=8,
            n_particles=3,
            spin_offset=0,
            order=order,
        )
        is None
    )


@pytest.mark.gpu
@pytest.mark.parametrize("order", [1, 2])
def test_discovery_batches_preserve_order(order: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tiny scratch budgets force multiple source batches without omissions or reordered moves."""
    device = _device()
    unique, source, target = _fixture(8, device)
    monkeypatch.setattr(moves, "_WORKSPACE_BYTES", 96)
    _compare(unique, source, target, 8, order, 1, monkeypatch)


@pytest.mark.gpu
@pytest.mark.parametrize("order", [1, 2])
def test_discovery_splits_one_source_count_workspace(
    order: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source with many candidate tiles still fits the cap and retains global move order."""
    device = _device()
    unique, source, target = _fixture(8, device)
    monkeypatch.setattr(moves, "_WORKSPACE_BYTES", 48)
    monkeypatch.setattr(moves, "_BLOCK", 8)
    _compare(unique, source, target, 8, order, 0, monkeypatch)


@pytest.mark.gpu
def test_discovery_uses_native_popcount(monkeypatch: pytest.MonkeyPatch) -> None:
    """The direct NVIDIA discovery pass compiles native 64-bit population count instructions."""
    device = _device()
    if device.type != "cuda":
        pytest.skip("The interpreter cannot execute or inspect PTX")
    unique, source, target = _fixture(8, device)
    target = target[:4]
    kernel = moves._move_tile_kernel
    assembly = []

    class Capture:
        def __getitem__(self, grid: tuple) -> object:
            def launch(*args: object, **kwargs: object) -> object:
                compiled = kernel[grid](*args, **kwargs)
                assembly.append(compiled.asm["ptx"])
                return compiled

            return launch

    monkeypatch.setattr(moves, "_move_tile_kernel", Capture())
    _compare(unique, source, target, 8, 2, 0, monkeypatch)
    assert assembly and all("popc.b64" in ptx for ptx in assembly)
