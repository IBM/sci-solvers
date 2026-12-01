"""Check fused factors against fermionic operators and bounded cache construction."""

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
from torch_sci_solver.torch_impl.transition_plans import _TransitionPlanCache, _xor_parity_masks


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
    moving_masks = _xor_parity_masks(cr0, cr1, an0, an1, (norb + 63) // 64, True)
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
        masks, _xor_parity_masks(cr0, cr1, an0, an1, (norb + 63) // 64, alpha), atol=0, rtol=0
    )


def test_fused_cold_chunks_are_bounded_and_warm_calls_reuse_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold construction never calls the old builder; cached calls do no factor/mask construction."""
    monkeypatch.setattr(mpt, "same_spin_doubles_available", lambda *_: True)
    monkeypatch.setattr(mpt, "_string_n_limbs", lambda *_: 1, raising=False)
    chunks = []

    def build(
        bra: torch.Tensor, *_args: object, **_kwargs: object
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunks.append(bra.numel())
        return torch.ones(bra.numel()), torch.zeros((bra.numel(), 1), dtype=torch.int64)

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("The unfused constructor must not run")

    monkeypatch.setattr(mpt, "_build_fused_factor_masks", build)
    monkeypatch.setattr(mpt, "_move_element_factor", unexpected)
    monkeypatch.setattr(mpt, "_xor_parity_masks", unexpected)
    monkeypatch.setattr(mpt, "_launch_transition_plan", lambda *_args, **_kwargs: None)
    cache = _TransitionPlanCache(4096, 3200, fused_plan_construction=True)
    integrals = SimpleNamespace(I2_eri=torch.ones(1))
    for _ in range(2):
        mpt.apply_same_spin_doubles(
            torch.zeros(9),
            torch.ones(9),
            torch.tensor([3, 5, 6]),
            torch.tensor([3, 5, 6]),
            4,
            integrals,
            bra=torch.tensor([0] * 5 + [1] * 5 + [2] * 3),
            ket=torch.arange(13) % 3,
            cr0=torch.full((13,), 4),
            cr1=torch.full((13,), 6),
            an0=torch.zeros(13, dtype=torch.int64),
            an1=torch.full((13,), 2),
            M_a=3,
            M_b=3,
            is_alpha=True,
            T_stride=3,
            plan_cache=cache,
        )
    assert chunks == [5, 5, 3]
    assert cache.stats()["gpu_peak_construction_bytes"] == 60
    assert cache.fused_construction_moves == 13
    assert cache.hits == 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("alpha", [True, False])
@pytest.mark.parametrize("limbs", [1, 2, 3])
def test_transient_plans_split_sparse_rows_without_cpu_cache(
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
    state = _TransitionPlanCache(
        0, 8 + 3 * (torch.tensor([], dtype=dtype).element_size() + 8 * limbs + 24),
        fused_plan_construction=True,
    )

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Transient GPU plans must not use a CPU cache or the old factor builder")

    def build(
        rows: torch.Tensor, _an0: torch.Tensor, _an1: torch.Tensor, cr0: torch.Tensor,
        *_args: object, **_kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cr0.to(dtype=dtype), torch.full((rows.numel(), limbs), -1, dtype=torch.int64)

    def launch(
        plan: tuple, adets: torch.Tensor, bdets: torch.Tensor, vector: torch.Tensor,
        output: torch.Tensor, width: int, _n: int, stride: int, is_alpha: bool,
        _limbs: int, _block: int, *, destinations: torch.Tensor,
    ) -> None:
        offsets, sources, elements, _masks = plan
        spectator = bdets if is_alpha else adets
        for row, destination in enumerate(destinations.tolist()):
            for spec, words in enumerate(spectator.tolist()):
                sign = (-1) ** sum((w & ((1 << 64) - 1)).bit_count() for w in words)
                for move in range(int(offsets[row]), int(offsets[row + 1])):
                    ia, ib = (destination, spec) if is_alpha else (spec, destination)
                    src = int(sources[move]) * stride + ib if is_alpha else ia * stride + int(sources[move])
                    output[ia * width + ib] += elements[move] * sign * vector[src]

    monkeypatch.setattr(state, "key", unexpected)
    monkeypatch.setattr(state, "store", unexpected)
    monkeypatch.setattr(state, "upload", unexpected)
    monkeypatch.setattr(mpt, "_move_element_factor", unexpected)
    monkeypatch.setattr(mpt, "_build_fused_factor_masks", build)
    monkeypatch.setattr(mpt, "_launch_transition_plan", launch)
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
            actual, vector, a, b, 64 * limbs, ints, bra=bra, ket=ket, cr0=factors,
            cr1=factors, an0=factors, an1=factors, M_a=3, M_b=4, is_alpha=alpha,
            T_stride=7, bra_sorted=False, plan_cache=state,
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert state.fused_construction_moves == 2 * bra.numel()
    assert state.peak_construction_bytes <= state.gpu_budget_bytes
    assert not state.entries and state.used_bytes == state.uploaded_bytes == 0
    assert state.hits == state.misses == state.skipped == 0
