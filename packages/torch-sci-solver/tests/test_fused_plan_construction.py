"""Check fused factors against fermionic operators and bounded GPU construction."""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import os
import random
from types import SimpleNamespace

import pytest
import torch
from torch_sci_solver.torch_impl import mult_pair_blocks_triton as mpt
from torch_sci_solver.torch_impl.integrals import CompactEri


def _expected_masks(
    cr0: torch.Tensor,
    cr1: torch.Tensor,
    an0: torch.Tensor,
    an1: torch.Tensor,
    limbs: int,
    alpha: bool,
) -> torch.Tensor:
    """Build parity intervals with unbounded Python integers, then split signed limbs."""
    result = []
    shift = 0 if alpha else 1
    for c0, c1, i0, i1 in zip(cr0.tolist(), cr1.tolist(), an0.tolist(), an1.tolist(), strict=True):
        i, j = sorted((i0 // 2, i1 // 2))
        a, b = sorted((c0 // 2, c1 // 2))
        mask = (1 << (max(i, a) + shift)) - (1 << (min(i, a) + shift))
        mask ^= (1 << (max(j, b) + shift)) - (1 << (min(j, b) + shift))
        words = [(mask >> (64 * k)) & ((1 << 64) - 1) for k in range(limbs)]
        result.append([w - (1 << 64) if w >= 1 << 63 else w for w in words])
    return torch.tensor(result, dtype=torch.int64, device=cr0.device)


def _factor_case(
    norb: int, dtype: torch.dtype, device: torch.device, alpha: bool, compact: bool
) -> tuple:
    """Exercise disjoint/nested moves, top bits, strided ERIs and a partial kernel block."""
    rng = random.Random(19)
    moves = [(0, 1, 2, 3), (2, 3, 0, 1), (0, 3, 1, 2), (1, 2, 0, 3)]
    moves += [(norb - 1, 0, norb - 2, 1), (0, norb - 1, 1, norb - 2)]
    if norb > 64:
        moves += [(63, 64, 0, 1), (64, 0, 63, 1)]
    moves += [tuple(rng.sample(range(norb), 4)) for _ in range(137 - len(moves))]
    rows, signs = [], []
    for c0, c1, i0, i1 in moves:
        rest = [k for k in range(norb) if k not in (c0, c1, i0, i1)]
        bra = {c0, c1} | set(rng.sample(rest, min(11, len(rest))))
        # Apply c†_A c†_B c_J c_I to the ket directly, counting occupied lower
        # orbitals. This oracle does not use the range-parity implementation.
        occupied = (bra - {c0, c1}) | {i0, i1}
        sign = 1
        for orbital, create in (
            (min(i0, i1), False),
            (max(i0, i1), False),
            (max(c0, c1), True),
            (min(c0, c1), True),
        ):
            sign *= (-1) ** sum(k < orbital for k in occupied)
            if create:
                occupied.add(orbital)
            else:
                occupied.remove(orbital)
        assert occupied == bra
        signs.append(sign)
        word = sum(1 << k for k in bra)
        limbs = [(word >> (64 * k)) & ((1 << 64) - 1) for k in range((norb + 63) // 64)]
        rows.append([w - (1 << 64) if w >= 1 << 63 else w for w in limbs])
    strings = torch.tensor(rows, dtype=torch.int64, device=device)
    if norb <= 64:
        strings = strings[:, 0].contiguous()
    columns = torch.tensor(moves, dtype=torch.int64, device=device).T.contiguous()
    cr0, cr1, an0, an1 = (2 * col + (0 if alpha else 1) for col in columns)
    bra = torch.arange(len(moves), dtype=torch.int64, device=device)
    side = norb if compact else 2 * norb
    if norb == 8:
        generator = torch.Generator(device=device).manual_seed(7)
        eri = torch.randn((side,) * 4, dtype=dtype, device=device, generator=generator).transpose(
            0, 3
        )
    else:
        # Zero strides cover arbitrarily wide strings without an L**4 allocation.
        eri = torch.arange(side, dtype=dtype, device=device).view(1, 1, 1, side).expand((side,) * 4)
    integrals = SimpleNamespace(I2_eri=CompactEri(eri) if compact else eri, eri_compact=compact)
    return (
        bra,
        an0,
        an1,
        cr0,
        cr1,
        strings,
        integrals,
        torch.tensor(signs, dtype=dtype, device=device),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("alpha", [True, False])
@pytest.mark.parametrize("norb", [8, 64, 65, 130])
@pytest.mark.parametrize("compact", [False, True])
def test_factor_convention_matches_fermionic_operators(
    dtype: torch.dtype, alpha: bool, norb: int, compact: bool
) -> None:
    """The moving-spin formula agrees with direct operator application in both spin channels."""
    bra, an0, an1, cr0, cr1, strings, ints, signs = _factor_case(
        norb, dtype, torch.device("cpu"), alpha, compact
    )
    i, j = torch.minimum(an0, an1), torch.maximum(an0, an1)
    a, b = torch.minimum(cr0, cr1), torch.maximum(cr0, cr1)
    expected = signs * (ints.I2_eri[a, i, b, j] - ints.I2_eri[a, j, b, i])
    actual = mpt._move_element_factor(bra, an0, an1, cr0, cr1, strings, norb, ints, is_alpha=alpha)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    moving_masks = _expected_masks(cr0, cr1, an0, an1, (norb + 63) // 64, True)
    for row in range(bra.numel()):
        words = strings[row].reshape(-1).tolist()
        bits = sum((w & ((1 << 64) - 1)) << (64 * k) for k, w in enumerate(words))
        parity = sum(
            (w & int(mask) & ((1 << 64) - 1)).bit_count()
            for w, mask in zip(words, moving_masks[row], strict=True)
        )
        lo1, lo2 = min(int(i[row]), int(a[row])) // 2, min(int(j[row]), int(b[row])) // 2
        parity += ((bits >> lo1) & 1) + ((bits >> lo2) & 1)
        parity += int(a[row] > j[row] or b[row] < i[row])
        assert (1 - 2 * (parity & 1)) == int(signs[row])


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("alpha", [True, False])
@pytest.mark.parametrize("norb", [8, 64, 65, 130])
@pytest.mark.parametrize("compact", [False, True])
def test_fused_factor_masks_match_reference(
    dtype: torch.dtype, alpha: bool, norb: int, compact: bool
) -> None:
    """Actual Triton outputs match PyTorch factors and masks exactly, including strided ERIs."""
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET", "0") == "1":
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            pytest.skip("CUDA is required")
        device = torch.device("cuda")
    bra, an0, an1, cr0, cr1, strings, ints, _ = _factor_case(norb, dtype, device, alpha, compact)
    expected = mpt._move_element_factor(
        bra, an0, an1, cr0, cr1, strings, norb, ints, is_alpha=alpha
    )
    factors, masks = mpt._build_fused_factor_masks(
        bra, an0, an1, cr0, cr1, strings, ints, is_alpha=alpha
    )
    torch.testing.assert_close(factors, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        masks, _expected_masks(cr0, cr1, an0, an1, (norb + 63) // 64, alpha), atol=0, rtol=0
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("alpha", [True, False])
@pytest.mark.parametrize("limbs", [1, 2, 3])
def test_factor_batches_split_sparse_rows(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, alpha: bool, limbs: int
) -> None:
    """Bound batches and accumulate repeated sparse rows with an independent scalar oracle."""
    monkeypatch.setattr(mpt, "same_spin_doubles_available", lambda *_: True)
    monkeypatch.setattr(mpt, "_string_n_limbs", lambda *_: limbs, raising=False)
    bra = torch.tensor([2] * 7 + [0] * 2 + [2] * 2)
    ket = torch.arange(bra.numel()) % (3 if alpha else 4)
    factors = torch.arange(1, bra.numel() + 1)
    a = torch.tensor([[0] * limbs, [-1] * limbs, [3] * limbs])
    b = torch.tensor([[0] * limbs, [-1] * limbs, [3] * limbs, [-(1 << 63)] * limbs])
    ints = SimpleNamespace(I2_eri=torch.ones(1, dtype=dtype))
    budget = 8 + 3 * (torch.tensor([], dtype=dtype).element_size() + 8 * limbs + 24)
    monkeypatch.setattr(mpt, "_FACTOR_WORKSPACE_BYTES", budget)
    batch_bytes = []

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("The real path must always use fused factor construction")

    def build(
        rows: torch.Tensor,
        _an0: torch.Tensor,
        _an1: torch.Tensor,
        cr0: torch.Tensor,
        *_args: object,
        **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cr0.to(dtype=dtype), torch.full((rows.numel(), limbs), -1, dtype=torch.int64)

    def launch(
        plan: tuple,
        adets: torch.Tensor,
        bdets: torch.Tensor,
        vector: torch.Tensor,
        output: torch.Tensor,
        width: int,
        _n: int,
        stride: int,
        is_alpha: bool,
        _limbs: int,
        _block: int,
        *,
        destinations: torch.Tensor,
    ) -> None:
        offsets, sources, elements, _masks = plan
        batch_bytes.append(sum(t.numel() * t.element_size() for t in (*plan, destinations)))
        spectator = bdets if is_alpha else adets
        for row, destination in enumerate(destinations.tolist()):
            for spec, words in enumerate(spectator.tolist()):
                sign = (-1) ** sum((w & ((1 << 64) - 1)).bit_count() for w in words)
                for move in range(int(offsets[row]), int(offsets[row + 1])):
                    ia, ib = (destination, spec) if is_alpha else (spec, destination)
                    src = (
                        int(sources[move]) * stride + ib
                        if is_alpha
                        else ia * stride + int(sources[move])
                    )
                    output[ia * width + ib] += elements[move] * sign * vector[src]

    monkeypatch.setattr(mpt, "_move_element_factor", unexpected)
    monkeypatch.setattr(mpt, "_build_fused_factor_masks", build)
    monkeypatch.setattr(mpt, "_launch_factor_batch", launch)
    for offset in (0, 5):
        vector = torch.arange(21, dtype=dtype) + offset
        expected = torch.full((12,), 0.25, dtype=dtype)
        actual = expected.clone()
        for move, destination in enumerate(bra.tolist()):
            spectator = b if alpha else a
            for spec, words in enumerate(spectator.tolist()):
                sign = (-1) ** sum((w & ((1 << 64) - 1)).bit_count() for w in words)
                ia, ib = (destination, spec) if alpha else (spec, destination)
                src = int(ket[move]) * 7 + ib if alpha else ia * 7 + int(ket[move])
                expected[ia * 4 + ib] += factors[move] * sign * vector[src]
        mpt.apply_same_spin_doubles(
            actual,
            vector,
            a,
            b,
            64 * limbs,
            ints,
            bra=bra,
            ket=ket,
            cr0=factors,
            cr1=factors,
            an0=factors,
            an1=factors,
            M_a=3,
            M_b=4,
            is_alpha=alpha,
            T_stride=7,
            bra_sorted=False,
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert batch_bytes and max(batch_bytes) <= budget
