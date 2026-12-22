"""Check optional move discovery against the ordinary spinless stream."""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

from itertools import combinations

import pytest
import torch
from torch_sci_solver.torch_impl import spinless_helpers
from torch_sci_solver.torch_impl.spinless_helpers import (
    SpinlessBasis,
    generate_spinless_helpers,
    moves_available,
    spinless_basis_from_array,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("width", [66, 130, 194])
def test_flat_move_streams(device: str, mixed: bool, fused: bool, width: int) -> None:
    """Compare every endpoint across source chunks, limb boundaries and parity changes."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    labels = tuple(int(index in (1, 63, width - 1)) for index in range(width))
    rows = [
        (1 << left) | (1 << right)
        for left, right in combinations((0, 1, 62, 63, width - 2, width - 1), 2)
        if mixed or labels[left] == labels[right]
    ]
    basis = spinless_basis_from_array(rows, width, 2, device=device)
    original = generate_spinless_helpers(basis, budget_bytes=100_000, fused_moves=False)
    altered = generate_spinless_helpers(
        basis, parity_labels=labels, fused_moves=fused, budget_bytes=100_000
    )
    assert (altered._verified_labels is None) == mixed
    assert altered._use_fused_moves == (fused and moves_available(basis.dets, width))
    for name in ("singles", "doubles"):
        expected = list(getattr(original, name)())
        actual = list(getattr(altered, name)(triton_lookup=True))
        assert expected and len(expected) == len(actual)
        for left, right in zip(expected, actual, strict=True):
            assert left.keys() == right.keys()
            assert all(torch.equal(left[key], right[key]) for key in left)


@pytest.mark.parametrize(
    ("norb", "size", "policy", "supported", "expected"),
    [
        (64, 99_999, "auto", True, False),
        (64, 100_000, "auto", True, True),
        (65, 99_999, "auto", True, False),
        (65, 100_000, "auto", True, True),
        (64, 100_000, "auto", False, False),
        (64, 100_000, False, True, False),
        (105, 300_000, "auto", True, True),
        (129, 300_000, "auto", True, False),
        (105, 300_000, "auto", False, False),
        (105, 300_000, False, True, False),
        (105, 300_000, "off", True, False),
        (105, 3, True, True, True),
        (105, 3, "on", False, False),
    ],
)
def test_move_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    norb: int,
    size: int,
    policy: str | bool,
    supported: bool,
    expected: bool,
) -> None:
    """Check the basis-size gate separately from accelerator availability."""
    monkeypatch.setattr(spinless_helpers, "moves_available", lambda rows, width: supported)
    basis = SpinlessBasis(torch.empty(size, (norb + 63) // 64, device="meta"), norb, 23)
    options = {} if policy == "auto" else {"fused_moves": policy}
    assert generate_spinless_helpers(basis, **options)._use_fused_moves is expected


@pytest.mark.parametrize(
    ("rows", "norb", "error"),
    [
        ([[3]], 66, "column"),
        ([[1], [7]], 5, "particle"),
        ([[1, 4]], 66, "orbital"),
        ([[1, 2], [1, 1]], 66, "sorted"),
        ([[3], [3]], 5, "sorted"),
    ],
)
def test_fused_basis_rejects_invalid_rows_before_launch(
    rows: list[list[int]], norb: int, error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject malformed packed rows before the first raw device access."""
    monkeypatch.setattr(spinless_helpers, "moves_available", lambda *_: True)
    basis = SpinlessBasis(torch.tensor(rows), norb, 2)
    with pytest.raises(ValueError, match=error):
        next(generate_spinless_helpers(basis, fused_moves=True).singles())


def test_fused_stream_restores_device_before_yield() -> None:
    """A suspended stream must not change the device used by its consumer."""
    if torch.cuda.device_count() < 2:
        pytest.skip("two CUDA devices required")
    with torch.cuda.device(0):
        basis = spinless_basis_from_array([1, 2], 2, 1, device="cuda:1")
        if not moves_available(basis.dets, 2):
            pytest.skip("requires supported Triton move kernels")
        stream = generate_spinless_helpers(basis, fused_moves=True).singles()
        next(stream)
        assert torch.cuda.current_device() == 0
        stream.close()
        assert torch.cuda.current_device() == 0
