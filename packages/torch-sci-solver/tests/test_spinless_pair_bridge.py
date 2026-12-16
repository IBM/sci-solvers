"""Unit tests for the collinear flat-spinless -> pair-engine bridge helpers."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import itertools

import numpy as np
import pytest
import torch
from torch_sci_solver.torch_impl import spinless_pair_bridge as bridge
from torch_sci_solver.torch_impl.integrals import TorchIntegrals
from torch_sci_solver.torch_impl.rdm_pairs import _inter_to_block_signs_pair
from torch_sci_solver.torch_impl.spinless_helpers import dets_to_limb_rows
from torch_sci_solver.torch_impl.spinless_pair_bridge import (
    collinear_split,
    flat_to_pair_arrays,
    flat_to_pair_vector,
    flat_vector_to_pair,
    inter_to_block_signs,
    is_spin_conserving,
    pair_basis_flat_index,
    pair_basis_strings,
    pair_strings_to_limbs,
    pair_to_flat_vector,
    pair_vector_to_flat,
    pairs_to_flat_dets,
    permute_block_to_interleaved,
)


def _dets_tensor(values: list[int], nmo: int) -> torch.Tensor:
    return torch.from_numpy(dets_to_limb_rows(values, nmo).astype(np.int64))


def _strings(half: int, n: int) -> list[int]:
    return [sum(1 << i for i in combo) for combo in itertools.combinations(range(half), n)]


def _bundle(n_spinorb: int, *, seed: int = 0) -> TorchIntegrals:
    gen = torch.Generator().manual_seed(seed)
    L = n_spinorb
    eri = torch.randn((L, L, L, L), generator=gen, dtype=torch.float64)
    I1 = torch.randn((L, L), generator=gen, dtype=torch.float64)
    return TorchIntegrals(
        I0=0.0,
        I1=I1,
        I2_eri=eri,
        I1_diag=torch.randn(L, generator=gen, dtype=torch.float64),
        I2_direct=torch.randn((L, L), generator=gen, dtype=torch.float64),
        I2_exchange=torch.randn((L, L), generator=gen, dtype=torch.float64),
        n_spinorb=L,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )


@pytest.mark.parametrize("size", [4, 5])
def test_max_abs_uses_the_same_bounded_scan_at_chunk_boundary(
    monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    """One and multiple bounded chunks agree with NumPy's exact maximum."""
    monkeypatch.setattr(bridge, "_MAX_ABS_CHUNK", 4)
    values = np.arange(-2, size - 2, dtype=np.float64)
    assert bridge._max_abs(values) == float(np.max(np.abs(values)))


def test_collinear_split_product_sector() -> None:
    """A fixed (n_up, n_down) sector is detected from a limb matrix, list and array."""
    half = 4
    dets = [a | (b << half) for a in _strings(half, 2) for b in _strings(half, 1)]
    split = collinear_split(_dets_tensor(dets, 2 * half), 2 * half, n_particles=3)
    assert split is not None
    assert (split.split, split.n_up, split.n_down) == (4, 2, 1)
    assert split.n_orb == 4
    # The same set works from a plain list / numpy array.
    assert collinear_split(dets, 2 * half) == split
    assert collinear_split(np.array(dets, dtype=object), 2 * half) == split


def test_collinear_split_rejects_mixed_counts() -> None:
    """A determinant outside the fixed half occupations defeats detection."""
    half = 4
    dets = [a | (b << half) for a in _strings(half, 2) for b in _strings(half, 1)]
    dets.append(_strings(half, 3)[0] | (_strings(half, 1)[0] << half))
    assert collinear_split(dets, 2 * half) is None


def test_collinear_split_rejects_odd_or_out_of_range() -> None:
    """Odd nmo, out-of-range bits and an empty set are all rejected."""
    assert collinear_split([0b101], 5) is None
    half = 3
    assert collinear_split([1 << (2 * half)], 2 * half) is None
    assert collinear_split([], 2 * half) is None


def test_permute_block_to_interleaved_moves_every_field() -> None:
    """Every index-bearing integral field is re-indexed onto the interleaved layout."""
    split = 3
    bundle = _bundle(2 * split)
    perm = permute_block_to_interleaved(bundle, split)
    assert perm.n_spinorb == 2 * split
    assert perm.eri_compact is False
    for i in range(split):
        assert torch.equal(perm.I1[2 * i, 0::2], bundle.I1[i, 0:split])
        assert torch.equal(perm.I1[2 * i, 1::2], bundle.I1[i, split:])
        assert torch.equal(perm.I1[2 * i + 1, 0::2], bundle.I1[split + i, 0:split])
        assert perm.I1_diag[2 * i] == bundle.I1_diag[i]
        assert perm.I1_diag[2 * i + 1] == bundle.I1_diag[split + i]
    for i, j, k, m in itertools.product(range(split), repeat=4):
        for si, sj, sk, sm in itertools.product((0, 1), repeat=4):
            bi = i if si == 0 else split + i
            bj = j if sj == 0 else split + j
            bk = k if sk == 0 else split + k
            bm = m if sm == 0 else split + m
            assert (
                perm.I2_eri[2 * i + si, 2 * j + sj, 2 * k + sk, 2 * m + sm]
                == bundle.I2_eri[bi, bj, bk, bm]
            )
    for i in range(split):
        for j in range(split):
            assert torch.equal(perm.I2_direct[2 * i, 2 * j + 1], bundle.I2_direct[i, split + j])
            assert torch.equal(perm.I2_exchange[2 * i + 1, 2 * j], bundle.I2_exchange[split + i, j])


def test_flat_to_pair_roundtrip() -> None:
    """Splitting into halves and recombining preserves every determinant."""
    half = 4
    nmo = 2 * half
    dets = [a | (b << half) for a in _strings(half, 2) for b in _strings(half, 2)]
    tensor = _dets_tensor(dets, nmo)
    alpha, beta = flat_to_pair_arrays(tensor, half)
    assert [int(v) for v in pairs_to_flat_dets(alpha, beta, half)] == dets


def test_flat_to_pair_roundtrip_multilimb() -> None:
    """A basis wider than 64+64 bits survives the split/recombine round-trip."""
    nmo = 130
    half = nmo // 2
    up = sum(1 << i for i in (0, 5, 70))
    down = sum(1 << i for i in (3, 40, 60))
    dets = [up | (down << half), (up | (1 << 9)) | (down << half)]
    tensor = _dets_tensor(dets, nmo)
    alpha, beta = flat_to_pair_arrays(tensor, half)
    assert [int(v) for v in pairs_to_flat_dets(alpha, beta, half)] == dets


def test_inter_to_block_signs_matches_reference() -> None:
    """The sign wrapper matches the pair engine's own bridge on hand cases."""
    half = 4
    alpha = torch.tensor([0, 1, 0b1010], dtype=torch.int64)
    beta = torch.tensor([0, 0b0010, 0b0101], dtype=torch.int64)
    assert torch.equal(
        inter_to_block_signs(alpha, beta, half),
        _inter_to_block_signs_pair(alpha, beta, half),
    )
    # No alpha occupation -> no reordering -> +1.
    assert inter_to_block_signs(alpha[:1], beta[:1], half)[0] == 1.0
    # alpha occupied at j=1 with beta occupied at bit 0: one transposition -> -1.
    assert inter_to_block_signs(torch.tensor([0b10]), torch.tensor([0b01]), half)[0] == -1.0


def _zero_forbidden_blocks(nmo: int, *, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    L = nmo // 2
    gen = np.random.default_rng(seed)
    h = gen.standard_normal((nmo, nmo))
    e = gen.standard_normal((nmo, nmo, nmo, nmo))
    up, down = slice(0, L), slice(L, nmo)
    h[up, down] = 0.0
    h[down, up] = 0.0
    halves = (up, down)
    for p, q, r, s in itertools.product((0, 1), repeat=4):
        if p != q or r != s:
            e[halves[p], halves[q], halves[r], halves[s]] = 0.0
    return h, e


def test_is_spin_conserving_accepts_allowed_blocks() -> None:
    """Only same-half one-body and spin-conserving ERI quads is accepted."""
    h, e = _zero_forbidden_blocks(8)
    assert is_spin_conserving(h, e, 4)


def test_is_spin_conserving_rejects_cross_terms() -> None:
    """A cross-half one-body or mixed-spin ERI term defeats the check."""
    h, e = _zero_forbidden_blocks(8)
    L = 4
    h_bad = h.copy()
    h_bad[0, L] = 1e-3
    assert not is_spin_conserving(h_bad, e, L)
    e_bad = e.copy()
    e_bad[0, L + 1, 2, L + 3] = 1e-3
    assert not is_spin_conserving(h, e_bad, L)


def test_is_spin_conserving_ignores_roundoff() -> None:
    """A sub-tolerance spin-mixing entry is treated as numerical round-off."""
    h, e = _zero_forbidden_blocks(8)
    e_noisy = e.copy()
    e_noisy[0, 5, 2, 7] = 1e-13
    assert is_spin_conserving(h, e_noisy, 4)


def test_pair_index_and_vector_conversion() -> None:
    """Pair indices, gather and sign-scatter agree with a reversed pair order."""
    half = 3
    nmo = 2 * half
    dets = [a | (b << half) for a in _strings(half, 1) for b in _strings(half, 1)]
    tensor = _dets_tensor(dets, nmo)
    alpha, beta = flat_to_pair_arrays(tensor, half)
    # Emulate a pair basis whose rows are the same set in reverse order.
    pair_alpha = alpha.flip(0)
    pair_beta = beta.flip(0)
    flat_index = pair_basis_flat_index(pair_alpha, pair_beta, tensor, half)
    assert np.array_equal(flat_index, np.arange(len(dets))[::-1])

    flat_vec = torch.arange(len(dets), dtype=torch.float64)
    pair_vec = flat_vector_to_pair(flat_vec, flat_index)
    assert torch.equal(pair_vec, flat_vec.flip(0))

    sigma = inter_to_block_signs(pair_alpha, pair_beta, half)
    back = pair_vector_to_flat(pair_vec, sigma, flat_index, len(dets))
    index = torch.as_tensor(flat_index, dtype=torch.int64)
    assert torch.equal(back[index], sigma * pair_vec)


def test_flat_pair_vector_roundtrip_with_signs() -> None:
    """Flat-to-pair and back is the identity, and an extra superset row is dropped."""
    half = 3
    nmo = 2 * half
    dets = [a | (b << half) for a in _strings(half, 1) for b in _strings(half, 1)]
    tensor = _dets_tensor(dets, nmo)
    alpha, beta = flat_to_pair_arrays(tensor, half)
    flat_vec = torch.arange(len(dets), dtype=torch.float64) + 1.0
    pair_vec = flat_to_pair_vector(flat_vec, alpha, beta, tensor, half)
    back = pair_to_flat_vector(alpha, beta, pair_vec.numpy(), tensor, half, n_flat=len(dets))
    assert np.allclose(back, flat_vec.numpy())
    # A pair list carrying one extra (superset) row drops it without shifting others.
    extra_a = torch.cat([alpha, alpha[:1]])
    extra_b = torch.cat([beta, (beta[:1] ^ 1)])
    padded = torch.cat([pair_vec, torch.tensor([99.0])])
    dropped = pair_to_flat_vector(extra_a, extra_b, padded.numpy(), tensor, half, n_flat=len(dets))
    assert np.allclose(dropped, flat_vec.numpy())


def test_pair_string_helpers() -> None:
    """String representation helpers preserve values, including uint64 bit 63."""
    half = 3
    alpha = torch.tensor([0b001, 0b010], dtype=torch.int64)
    beta = torch.tensor([0b100, 0b001], dtype=torch.int64)
    a_np, b_np = pair_basis_strings(alpha, beta, half)
    assert a_np.shape == (2,) and a_np.dtype == np.int64
    assert torch.equal(pair_strings_to_limbs(a_np), alpha.reshape(-1, 1))
    # uint64 words are reinterpreted as their int64 bit pattern.
    wide = np.array([2**63 + 5], dtype=np.uint64)
    assert int(pair_strings_to_limbs(wide)[0, 0]) == -(2**63) + 5
    # 1-D pair words recombine directly.
    assert [int(v) for v in pairs_to_flat_dets(alpha, beta, half)] == [
        (1 | (4 << half)),
        (2 | (1 << half)),
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
