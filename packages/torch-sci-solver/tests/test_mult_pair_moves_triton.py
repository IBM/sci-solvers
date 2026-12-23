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
from torch_sci_solver.torch_impl.spinless_helpers import (
    generate_spinless_helpers,
    spinless_basis_from_array,
)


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


def test_pair_entry_rejects_unchecked_flat_dispatch() -> None:
    """Raw flat inputs cannot bypass the helper's checks through pair discovery."""
    with pytest.raises(ValueError, match="requires target UIDs"):
        moves.enumerate_moves(
            torch.tensor([0]),
            None,
            torch.tensor([[1]]),
            n_orb=5,
            n_particles=2,
            spin_offset=0,
            order=1,
        )


@pytest.mark.parametrize(
    ("sources", "targets", "overrides", "error"),
    [
        (range(2), torch.tensor([0]), {}, "no target UIDs"),
        (torch.tensor([0]), None, {}, "source range"),
        (range(-1, 1), None, {}, "within the basis"),
        (range(1, 4), None, {}, "within the basis"),
        (range(0, 3, 2), None, {}, "contiguous"),
        (range(2), None, {"n_particles": 2}, "sector parameters"),
    ],
)
def test_flat_entry_rejects_mismatched_inputs(
    sources: range | torch.Tensor, targets: torch.Tensor | None, overrides: dict, error: str
) -> None:
    """Reject mismatches before dispatch even when no GPU is available."""
    basis = spinless_basis_from_array([1, 2, 4], 3, 1)
    with pytest.raises(ValueError, match=error):
        moves.enumerate_moves(
            sources, targets, generate_spinless_helpers(basis), order=1, **overrides
        )


def test_flat_entry_searches_all_rows_for_partial_source_range() -> None:
    """Source indices in the output are chunk-local; target indices span the entire basis."""
    device = _device()
    basis = spinless_basis_from_array([1, 2, 4], 3, 1, device=device)
    helpers = generate_spinless_helpers(basis, parity_labels=(1, 1, 1))
    result = moves.enumerate_moves(range(1, 2), None, helpers, order=1)
    assert result is not None
    assert [field.tolist() for field in result] == [[0, 0], [0, 2], [0, 2], [1, 1]]


@pytest.mark.parametrize(
    "case", ["slice", "permuted", "sparse", "negative", "strided", "unordered-values", "duplicates"]
)
def test_large_target_views_preserve_actual_values_and_alias_only_exact_slices(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An endpoint span alone cannot prove that an arbitrary UID list is a slice."""
    unique = torch.arange(12, dtype=torch.int64) * 3 - 10
    target = {
        "slice": torch.tensor([2, 3, 4, 5]),
        "permuted": torch.tensor([2, 4, 3, 5]),
        "sparse": torch.tensor([2, 4, 6, 8]),
        "negative": torch.tensor([-4, -3, -2, -1]),
        "strided": torch.arange(12)[::2],
        "unordered-values": torch.tensor([2, 3, 4, 5]),
        "duplicates": torch.tensor([2, 2, 4, 5]),
    }[case]
    if case == "unordered-values":
        unique[3], unique[4] = unique[4].clone(), unique[3].clone()
    monkeypatch.setattr(moves, "_SORT_TARGET_MIN_BYTES", 0)

    def ordered_values(values: torch.Tensor, indices: torch.Tensor | None = None) -> bool:
        if indices is not None:
            values = values[indices]
        return bool((values[1:] > values[:-1]).all())

    monkeypatch.setattr(moves, "_targets_are_sorted", ordered_values)
    actual, ordered, indexed = moves._target_values(unique, target)
    if indexed:
        assert actual is unique
        actual = actual[target]
    torch.testing.assert_close(actual, unique[target], rtol=0, atol=0)
    assert ordered == bool((actual[1:] > actual[:-1]).all())
    aliases = actual.untyped_storage().data_ptr() == unique.untyped_storage().data_ptr()
    assert aliases == (not indexed and case in ("slice", "unordered-values"))
    assert indexed == (case in ("sparse", "negative", "strided"))


def test_small_target_tables_keep_the_original_gather_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Small bases incur no new GPU ordering checks."""

    def forbidden(_strings: torch.Tensor) -> bool:
        raise AssertionError("Small target tables must keep their original path")

    unique = torch.arange(10, dtype=torch.int64)
    monkeypatch.setattr(moves, "_targets_are_sorted", forbidden)
    actual, ordered, indexed = moves._target_values(unique, torch.arange(2, 6))
    assert not ordered and not indexed
    assert actual.untyped_storage().data_ptr() != unique.untyped_storage().data_ptr()


@pytest.mark.parametrize(
    "module",
    [
        "mult_pair_moves_triton",
        "connectivity_triton",
        "connectivity",
        "multilimb_lookup_triton",
    ],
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
    if module == "multilimb_lookup_triton":
        assert namespace["triton"] is None
    else:
        assert not namespace["_HAVE_TRITON"]


def _device() -> torch.device:
    """Use the interpreter when requested, otherwise require a real NVIDIA GPU."""
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("NVIDIA CUDA is required")
    return torch.device("cuda")


if moves._HAVE_TRITON:
    import triton
    import triton.language as tl

    from sci_solvers.torch.impl.mult_pair_moves_triton import _plane_offset

    @triton.jit
    def _record_offsets(output, total):
        planes = tl.arange(0, 8)
        tl.store(output + planes, _plane_offset(total, planes))


@pytest.mark.parametrize("total", [1, 429_496_729, 429_496_730])
def test_move_plane_offsets_are_int64(total: int) -> None:
    """Cover the specialized single move and int32 overflow without allocating the full table."""
    device = _device()
    offsets = torch.empty(8, dtype=torch.int64, device=device)
    _record_offsets[(1,)](offsets, total)
    assert offsets.tolist() == [plane * total for plane in range(8)]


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

    def layout(
        n_orb: int, n_particles: int, excitation_order: int, n_dst: int, *, allow_pairwise: bool
    ) -> tuple:
        assert allow_pairwise
        n_per, _, rows = original(n_orb, n_particles, excitation_order, n_dst)
        return n_per, pairwise, rows

    monkeypatch.setattr(moves, "_layout", layout)
    _compare(unique, source, target, norb, order, spin, monkeypatch)


@pytest.mark.gpu
@pytest.mark.parametrize("norb", [8, 64, 130])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("pairwise", [False, True])
@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("negative_indices", [False, True])
def test_ordered_targets_skip_sort_and_keep_exact_move_order(
    norb: int,
    order: int,
    pairwise: bool,
    contiguous: bool,
    negative_indices: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sorted target values need neither a sorted copy nor a target permutation."""
    device = _device()
    unique, source, _ = _fixture(norb, device)
    _, uid_order = blocks._sort_strings(unique)
    target = uid_order[::2]  # noncontiguous subset, with nonidentity global uids
    if contiguous:
        unique = unique[uid_order]
        target = torch.arange(1, unique.shape[0] - 1, dtype=torch.int64, device=device)
    if negative_indices:
        target = target - unique.shape[0]
    monkeypatch.setattr(moves, "_SORT_TARGET_MIN_BYTES", 0)
    dst, ordered, indexed = moves._target_values(unique, target)
    assert ordered and indexed == (not contiguous or negative_indices)
    assert dst.untyped_storage().data_ptr() == unique.untyped_storage().data_ptr()
    if indexed:
        assert dst is unique
    assert moves._targets_are_sorted(unique[target])
    original = moves._layout

    def layout(
        n_orb: int, particles: int, excitation_order: int, n_dst: int, *, allow_pairwise: bool
    ) -> tuple:
        assert allow_pairwise
        n_per, _, rows = original(n_orb, particles, excitation_order, n_dst)
        return n_per, pairwise, rows

    def forbidden_sort(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("An ordered target table must not allocate sorting scratch")

    monkeypatch.setattr(moves, "_layout", layout)
    monkeypatch.setattr(moves, "_sort_strings", forbidden_sort)
    _compare(unique, source, target, norb, order, 1, monkeypatch)


@pytest.mark.gpu
@pytest.mark.parametrize("limbs", [1, 2])
def test_indexed_order_proof_rejects_duplicates_and_out_of_range_uids(limbs: int) -> None:
    """Strict indexed membership checks strided/tail tiles without dereferencing invalid UIDs."""
    device = _device()
    n = 2 * moves._BLOCK + 5
    unique = torch.arange(n, dtype=torch.int64, device=device) - n // 2
    if limbs == 2:
        unique = torch.stack([torch.zeros_like(unique), unique], dim=1)
    selected = torch.arange(n, device=device)[::2]
    assert moves._targets_are_sorted(unique, selected)
    assert moves._targets_are_sorted(unique, selected - n)
    assert not moves._targets_are_sorted(unique, selected.flip(0))
    for invalid in (0, n, -n - 1):
        bad = selected.clone()
        bad[-1] = invalid
        assert not moves._targets_are_sorted(unique, bad)
    assert not moves._targets_are_sorted(unique, torch.tensor([n], device=device))


@pytest.mark.gpu
@pytest.mark.parametrize("limbs", [1, 2])
def test_strict_target_order_proof_keeps_duplicates_and_tile_boundaries(limbs: int) -> None:
    """Check actual signed lexicographic values, including equal rows across tiles."""
    device = _device()
    if limbs == 1:
        values = torch.arange(513, dtype=torch.int64, device=device) - 300
    else:
        rows = torch.arange(513, dtype=torch.int64, device=device)
        values = torch.stack((rows // 3 - 100, rows % 3 - 1), dim=1)
    assert moves._targets_are_sorted(values)
    assert not moves._targets_are_sorted(values.flip(0))
    values[256] = values[255]  # duplicate at a tile boundary must retain the old tie behavior
    assert not moves._targets_are_sorted(values)
    assert moves._targets_are_sorted(values[:0])
    assert moves._targets_are_sorted(values[:1])


@pytest.mark.gpu
@pytest.mark.parametrize("order", [1, 2])
def test_discovery_handles_empty_and_duplicate_targets(
    order: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty/full sectors return no moves; duplicate target values use the first sorted match."""
    device = _device()
    monkeypatch.setattr(moves, "_SORT_TARGET_MIN_BYTES", 0)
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
