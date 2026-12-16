"""Share exact pair lookups and release setup-only workspace before later stages."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import weakref
from typing import Any

import numpy as np
import pytest
import torch
from torch_sci_solver.torch_impl import pair_blocks, pair_helpers
from torch_sci_solver.torch_impl.pairs import PairBasis, pair_basis_from_arrays


def _basis(norb: int = 8, device: str = "cpu") -> PairBasis:
    """Shuffled, duplicated pairs with unequal alpha and beta partner sets."""
    occupations = (
        [(0, 1, 2), (0, 1, 4), (1, 2, 5)] if norb <= 64 else [(0, 32, 65), (0, 33, 65), (1, 32, 68)]
    )
    strings = np.array([sum(1 << p for p in occupied) for occupied in occupations], dtype=object)
    return pair_basis_from_arrays(
        strings[[1, 0, 2, 1, 0, 2, 0]],
        strings[[2, 1, 0, 0, 1, 2, 0]],
        n_orb=norb,
        device=device,
    )


@pytest.mark.parametrize("norb", [8, 70])
@pytest.mark.parametrize("block_matvec", ["off", "on"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(),
                reason="CUDA is required",
            ),
        ),
    ],
)
def test_pair_lookup_storage_is_shared(norb: int, block_matvec: str, device: str) -> None:
    """Shared buffers preserve both CSR lookup orders on narrow and multilimb bases."""
    basis = _basis(norb, device)
    helpers = pair_helpers.generate_pair_helpers(
        basis,
        norb,
        block_matvec=block_matvec,
        use_triton=False,
    )
    assert basis.partners_of_alpha_beta_uid is basis.beta_uid_of_pair
    assert helpers.partners_a_spectator_key is helpers.pair_keys
    torch.testing.assert_close(
        basis.partners_of_alpha_beta_uid,
        basis.beta_uid_of_pair[basis.partners_of_alpha_pair_idx],
    )
    torch.testing.assert_close(
        helpers.partners_a_spectator_key,
        basis.alpha_uid_of_pair * basis.n_unique_betas + basis.beta_uid_of_pair,
    )
    beta_order = basis.partners_of_beta_pair_idx
    torch.testing.assert_close(
        helpers.partners_b_spectator_key,
        basis.beta_uid_of_pair[beta_order] * basis.n_unique_alphas
        + basis.alpha_uid_of_pair[beta_order],
    )


@pytest.mark.parametrize("bounded", [False, True])
def test_helper_workspace_is_released_before_block_build(
    monkeypatch: pytest.MonkeyPatch,
    bounded: bool,
) -> None:
    """Partner-key expansion is dead before block construction allocates workspace."""
    basis = _basis()
    if bounded:
        monkeypatch.setattr(pair_blocks, "_CSR_SETUP_MIN_BYTES", 0)
        monkeypatch.setattr(pair_blocks, "_CSR_SETUP_CHUNK_ELEMENTS", 3)
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    repeat = torch.repeat_interleave
    build = pair_helpers.build_pair_blocks

    def observe_repeat(*args: Any, **kwargs: Any) -> torch.Tensor:
        result = repeat(*args, **kwargs)
        refs.append(weakref.ref(result))
        return result

    def observe_build(*args: Any, **kwargs: Any) -> Any:
        assert refs and all(ref() is None for ref in refs)
        return build(*args, **kwargs)

    monkeypatch.setattr(torch, "repeat_interleave", observe_repeat)
    monkeypatch.setattr(pair_helpers, "build_pair_blocks", observe_build)
    helpers = pair_helpers.generate_pair_helpers(basis, 8, block_matvec="on", use_triton=False)
    assert helpers.blocks is not None


@pytest.mark.parametrize("bounded", [False, True])
def test_fingerprint_workspace_is_released_before_sorting(
    monkeypatch: pytest.MonkeyPatch,
    bounded: bool,
) -> None:
    """Fingerprint row indices are dead before sorting and exact bucket checks."""
    basis = _basis()
    if bounded:
        monkeypatch.setattr(pair_blocks, "_CSR_SETUP_MIN_BYTES", 0)
        monkeypatch.setattr(pair_blocks, "_CSR_SETUP_CHUNK_ELEMENTS", 3)
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    repeat = torch.repeat_interleave
    unique = torch.unique

    def observe_repeat(*args: Any, **kwargs: Any) -> torch.Tensor:
        result = repeat(*args, **kwargs)
        refs.append(weakref.ref(result))
        return result

    def observe_unique(*args: Any, **kwargs: Any) -> Any:
        assert refs and all(ref() is None for ref in refs)
        return unique(*args, **kwargs)

    monkeypatch.setattr(torch, "repeat_interleave", observe_repeat)
    monkeypatch.setattr(torch, "unique", observe_unique)
    result = pair_blocks._verified_buckets(
        basis.partners_of_alpha_offsets,
        basis.partners_of_alpha_beta_uid,
        basis.n_unique_alphas,
        basis.device,
    )
    assert result is not None
    assert int(result[1].sum()) == basis.n_unique_alphas
