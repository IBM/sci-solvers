"""Check CPU plan ownership, bounded admission and exact spectator masks."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import gc
import weakref

import pytest
import torch
from torch_sci_solver.torch_impl import mult_pair_blocks_triton as mpt
from torch_sci_solver.torch_impl.qiskit_adapter import _validate_gdb_kwargs
from torch_sci_solver.torch_impl.transition_plans import (
    _make_transition_cache,
    _TransitionPlanCache,
    _xor_parity_masks,
)


def _plan() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return a minimal two-move plan with independent source and factor arrays."""
    return (
        torch.tensor([0, 2]),
        torch.tensor([1, 0]),
        torch.tensor([0.5, -0.25]),
        torch.tensor([[7], [-1]]),
    )


def _key(cache: _TransitionPlanCache, eri: torch.Tensor, bra: torch.Tensor) -> bytes:
    """Supply content-identical regenerated tensors rather than reusable addresses."""
    return cache.key(
        (bra.clone(), torch.tensor([1, 0])),
        torch.tensor([3]),
        eri,
        n_orb=4,
        is_alpha=True,
        n_dest=1,
    )


def test_cache_snapshot_and_integral_invalidation() -> None:
    """Mutating source tensors, modifying ERIs or replacing their owner cannot yield stale plans."""
    cache = _TransitionPlanCache(1024, 1024)
    eri = torch.ones(2)
    bra = torch.tensor([0, 0])
    key = _key(cache, eri, bra)
    plan = _plan()
    cache.store(key, plan)
    original = [value.clone() for value in plan]
    for value in plan:
        value.zero_()
    stored = cache.get(_key(cache, eri, bra))
    assert stored is not None
    for value, expected in zip(stored, original, strict=True):
        torch.testing.assert_close(value, expected, atol=0, rtol=0)
        assert value.device.type == "cpu"
    assert cache.get(_key(cache, eri, bra + 1)) is None
    eri.add_(1)
    assert cache.get(_key(cache, eri, bra)) is None
    assert cache.used_bytes == 0 and cache.invalidations == 1
    cache.store(_key(cache, eri, bra), _plan())
    assert cache.get(_key(cache, eri.clone(), bra)) is None
    assert cache.invalidations == 2


def test_cache_does_not_keep_integral_tensor_alive() -> None:
    """CPU plans must not extend the lifetime of a potentially large GPU ERI allocation."""
    cache = _TransitionPlanCache(1024)
    eri = torch.ones(2)
    ref = weakref.ref(eri)
    cache.store(_key(cache, eri, torch.zeros(2, dtype=torch.int64)), _plan())
    del eri
    gc.collect()
    assert ref() is None


def test_partial_cache_survives_cyclic_working_set() -> None:
    """A repeating oversized pass keeps useful entries instead of evicting its own tail."""
    plan = _plan()
    nbytes = sum(t.numel() * t.element_size() for t in plan)
    cache = _TransitionPlanCache(2 * nbytes, nbytes)
    for _ in range(3):
        for key in (b"a", b"b", b"c", b"d"):
            if cache.get(key) is None:
                cache.store(key, plan)
    assert set(cache.entries) == {b"a", b"b"}
    assert cache.used_bytes == 2 * nbytes
    assert cache.hits == 4
    assert cache.stats()["skipped"] == 6
    with pytest.raises(ValueError, match="GPU byte budget"):
        tiny = _TransitionPlanCache(1024, nbytes - 1)
        tiny.upload(plan, torch.device("cpu"))


@pytest.mark.parametrize("alpha", [True, False])
@pytest.mark.parametrize("n_limbs", [1, 2, 3])
def test_xor_masks_match_independent_occupied_sets(alpha: bool, n_limbs: int) -> None:
    """Signed top bits, overlapping intervals and limb boundaries obey the Wick parity equation."""
    generator = torch.Generator().manual_seed(16)
    n_orb = 64 * n_limbs
    orbitals = torch.randint(0, n_orb, (40, 4), generator=generator)
    orbitals[:4] = torch.tensor([
        [0, 63, 1, 62],
        [63, 0, 62, 1],
        [n_orb - 1, 0, 1, n_orb - 2],
        [0, 0, n_orb - 1, n_orb - 1],
    ])
    cr0, cr1, an0, an1 = (2 * orbitals[:, k] + (0 if alpha else 1) for k in range(4))
    masks = _xor_parity_masks(cr0, cr1, an0, an1, n_limbs, alpha)
    occupied = {0, 1, 62, 63, n_orb - 1, n_orb // 2}
    for row, (c0, c1, i0, i1) in enumerate(orbitals.tolist()):
        a, b = sorted((c0, c1))
        i, j = sorted((i0, i1))
        shift = 0 if alpha else 1
        interval1 = set(range(min(i, a) + shift, max(i, a) + shift))
        interval2 = set(range(min(j, b) + shift, max(j, b) + shift))
        expected = interval1 ^ interval2
        actual = {bit for bit in range(n_orb) if (int(masks[row, bit // 64]) >> (bit % 64)) & 1}
        assert actual == expected
        assert (
            len(actual & occupied) % 2
            == (len(interval1 & occupied) + len(interval2 & occupied)) % 2
        )


@pytest.mark.parametrize("alpha", [True, False])
@pytest.mark.parametrize("n_limbs", [1, 2, 3])
def test_xor_sign_matches_fermionic_operators(alpha: bool, n_limbs: int) -> None:
    """Compare compiled signs with sequential creation/annihilation in interleaved order."""
    n_orb = 64 * n_limbs
    generator = torch.Generator().manual_seed(27)
    orbitals = [torch.randperm(n_orb, generator=generator)[:4].tolist() for _ in range(40)]
    orbitals += [[0, 63, 1, 62], [n_orb - 1, 0, 1, n_orb - 2]]
    if n_limbs > 1:
        orbitals += [[62, 64, 63, 65]]
    spin = 0 if alpha else 1
    signs = set()
    for c0, c1, i0, i1 in orbitals:
        cr0, cr1, an0, an1 = [torch.tensor([2 * orbital + spin]) for orbital in (c0, c1, i0, i1)]
        masks = _xor_parity_masks(cr0, cr1, an0, an1, n_limbs, alpha)
        spectator = set(torch.randperm(n_orb, generator=generator)[: n_orb // 2].tolist())
        moving = {2 * i0 + spin, 2 * i1 + spin}

        def excitation_sign(occupied: set[int]) -> int:
            """Apply the four fermionic operators directly, counting occupied lower orbitals."""
            occupied = occupied.copy()
            sign = 1
            for orbital, create in ((i0, False), (i1, False), (c1, True), (c0, True)):
                position = 2 * orbital + spin
                sign *= (-1) ** sum(index < position for index in occupied)
                if create:
                    occupied.add(position)
                else:
                    occupied.remove(position)
            return sign

        full = moving | {2 * orbital + 1 - spin for orbital in spectator}
        expected = excitation_sign(full) * excitation_sign(moving)
        count = sum((int(masks[0, orbital // 64]) >> (orbital % 64)) & 1 for orbital in spectator)
        actual = (-1) ** count
        assert actual == expected
        signs.add(actual)
    assert signs == {-1, 1}


def test_host_launch_reuses_plan_for_new_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    """The warm host path skips factor construction while forwarding each new input vector."""
    from types import SimpleNamespace

    monkeypatch.setattr(mpt, "same_spin_doubles_available", lambda *_: True)
    monkeypatch.setattr(mpt, "_string_n_limbs", lambda *_: 1, raising=False)
    factors = []
    launches = []

    def factor(*args: object, **kwargs: object) -> torch.Tensor:
        """Record the only part of this host test replaced by synthetic factors."""
        factors.append((args, kwargs))
        return torch.tensor([0.25, -0.5])

    monkeypatch.setattr(mpt, "_move_element_factor", factor)
    monkeypatch.setattr(
        mpt, "_launch_transition_plan", lambda *args, **_kwargs: launches.append(args)
    )
    cache = _TransitionPlanCache(1024)
    integrals = SimpleNamespace(I2_eri=torch.ones(2))
    adets, bdets = torch.tensor([3, 5]), torch.tensor([3, 6])
    kwargs = dict(
        bra=torch.tensor([1, 0]),
        ket=torch.tensor([0, 1]),
        cr0=torch.tensor([4, 2]),
        cr1=torch.tensor([6, 6]),
        an0=torch.tensor([0, 0]),
        an1=torch.tensor([2, 4]),
        M_a=2,
        M_b=2,
        is_alpha=True,
        T_stride=2,
        bra_sorted=False,
        plan_cache=cache,
    )
    x1, x2 = torch.ones(4), torch.arange(4, dtype=torch.float32)
    for x in (x1, x2):
        mpt.apply_same_spin_doubles(torch.zeros(4), x, adets, bdets, 4, integrals, **kwargs)
    assert len(factors) == 1 and len(launches) == 2
    assert launches[0][3] is x1 and launches[1][3] is x2
    assert cache.hits == 1 and cache.misses == 1
    assert len(cache.entries[next(iter(cache.entries))]) == 4
    integrals.I2_eri.add_(1)
    mpt.apply_same_spin_doubles(torch.zeros(4), x2, adets, bdets, 4, integrals, **kwargs)
    assert len(factors) == 2 and cache.invalidations == 1


@pytest.mark.parametrize(
    "options",
    [
        {"transition_cache_bytes": -1},
        {"transition_workspace_bytes": 16},
        {"transition_cache_bytes": 16, "transition_workspace_bytes": 0},
        {"transition_cache_bytes": 16, "block_matvec": "off"},
        {"fused_plan_construction": True, "block_matvec": "off"},
        {"fused_plan_construction": True, "transition_workspace_bytes": 0},
        {"transition_cache_bytes": 16, "fused_plan_construction": "yes"},
    ],
)
def test_configuration_rejects_ignored_or_invalid_budgets(options: dict) -> None:
    """Explicit cache options cannot silently target the streamed matvec or a disabled cache."""
    with pytest.raises(ValueError):
        _validate_gdb_kwargs(options, mode="gdb")


def test_cache_factory_keeps_default_off_and_rejects_other_backends() -> None:
    """The CPU cache is an explicit real-Triton opt-in, independent of GPU move-table memos."""
    assert _make_transition_cache(None, None, triton_matvec=False, dtype=torch.float64) is None
    assert _make_transition_cache(0, None, triton_matvec=False, dtype=torch.complex128) is None
    state = _make_transition_cache(
        None, None, triton_matvec=True, dtype=torch.float64, fused_plan_construction=True
    )
    assert state is not None and state.budget_bytes == 0 and state.controller is None
    assert not state.entries and state.fused_plan_construction
    for triton, dtype in ((False, torch.float64), (True, torch.complex128)):
        with pytest.raises(ValueError, match="real fp32/fp64"):
            _make_transition_cache(1024, None, triton_matvec=triton, dtype=dtype)
        with pytest.raises(ValueError, match="real fp32/fp64"):
            _make_transition_cache(
                0, None, triton_matvec=triton, dtype=dtype, fused_plan_construction=True
            )


@pytest.mark.parametrize("cast_input", [False, True])
@pytest.mark.parametrize("full,narrow", [(torch.float64, torch.float32), (torch.complex128, torch.complex64)])
def test_narrow_gdb_matvec_casts_before_operator_and_preserves_shift(
    cast_input: bool, full: torch.dtype, narrow: torch.dtype,
) -> None:
    """A strict full-precision operator accepts narrow vectors in both GDB layouts."""
    from torch_sci_solver.torch_impl.qiskit_adapter import TorchSCISolver

    solver = object.__new__(TorchSCISolver)
    solver.dtype, solver.mode, solver.matvec_impl = full, "gdb", "triton"
    matrix = torch.tensor([[2, -1], [-1, 3]], dtype=full)
    vector = torch.tensor([0.125, -0.75], dtype=narrow)
    original = vector.clone()

    def operator(x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == full
        return matrix @ x

    actual = solver._narrow_matvec(operator, 1.25, narrow, cast_input=cast_input)(vector)
    expected = (matrix @ vector.to(full) - 1.25 * vector.to(full)).to(narrow)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(vector, original, atol=0, rtol=0)


def test_solver_rejects_cpu_cache_request_before_solving() -> None:
    """The public solver must reject an explicit unsupported option at construction."""
    from torch_sci_solver.torch_impl.qiskit_adapter import TorchSCISolver

    with pytest.raises(ValueError, match="real CUDA Triton GDB"):
        TorchSCISolver(
            device="cpu",
            mode="gdb",
            matvec_impl="triton",
            gdb_kwargs={"block_matvec": "on", "transition_cache_bytes": 1024},
        )
    opts = _validate_gdb_kwargs(
        {
            "transition_cache_bytes": 1024,
            "transition_workspace_bytes": 128,
            "fused_plan_construction": True,
        },
        mode="gdb",
    )
    assert opts["transition_cache_bytes"] == 1024 and opts["transition_workspace_bytes"] == 128
    assert opts["fused_plan_construction"] is True
    with pytest.raises(ValueError, match="no effect"):
        _validate_gdb_kwargs({"transition_cache_bytes": 1024}, mode="tpb")


def test_gpu_budget_declines_plan_before_building_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A one-byte active-plan cap executes the existing kernel without caching or mask storage."""
    from types import SimpleNamespace

    monkeypatch.setattr(mpt, "same_spin_doubles_available", lambda *_: True)
    monkeypatch.setattr(mpt, "_string_n_limbs", lambda *_: 1, raising=False)
    monkeypatch.setattr(mpt, "_move_element_factor", lambda *_args, **_kwargs: torch.ones(1))
    launches = []
    monkeypatch.setattr(
        mpt, "_launch_same_spin_doubles", lambda *_args, **_kwargs: launches.append(1)
    )

    def unexpected_mask(*args: object) -> None:
        """Any mask construction would contradict the admission preflight."""
        pytest.fail(f"mask construction should have been skipped ({len(args)} arguments)")

    monkeypatch.setattr(mpt, "_xor_parity_masks", unexpected_mask)
    cache = _TransitionPlanCache(1024, 1)
    mpt.apply_same_spin_doubles(
        torch.zeros(1),
        torch.ones(1),
        torch.tensor([3]),
        torch.tensor([3]),
        4,
        SimpleNamespace(I2_eri=torch.ones(1)),
        bra=torch.tensor([0]),
        ket=torch.tensor([0]),
        cr0=torch.tensor([4]),
        cr1=torch.tensor([6]),
        an0=torch.tensor([0]),
        an1=torch.tensor([2]),
        M_a=1,
        M_b=1,
        is_alpha=True,
        T_stride=1,
        plan_cache=cache,
    )
    assert len(launches) == 1 and cache.used_bytes == 0 and cache.skipped == 1


@pytest.mark.parametrize("workspace", [48, 80, 128])
def test_large_cpu_plan_chunks_cover_rows(workspace: int) -> None:
    """Independent CSR reconstruction covers oversized rows exactly under tiny GPU budgets."""
    offsets = torch.tensor([0, 0, 11, 13, 13, 14])
    ket = torch.arange(14, dtype=torch.int64)
    elements = torch.arange(14, dtype=torch.float32)
    masks = torch.zeros((14, 1), dtype=torch.int64)
    cache = _TransitionPlanCache(4096, workspace)
    cache.store(b"large", (offsets, ket, elements, masks))
    assert cache.used_bytes > workspace and cache.get(b"large") is not None
    rebuilt = [[] for _ in range(5)]
    for row, plan in cache.chunks(cache.get(b"large")):
        assert sum(t.numel() * t.element_size() for t in plan) <= workspace
        off, k, _, _ = plan
        for i in range(len(off) - 1):
            rebuilt[row + i].extend(k[off[i] : off[i + 1]].tolist())
    assert rebuilt == [ket[offsets[i] : offsets[i + 1]].tolist() for i in range(5)]


def test_auto_budget_grows_and_shrinks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Portable host observations expand beyond a tiny default and evict on actual pressure."""
    from torch_sci_solver.torch_impl import host_memory

    monkeypatch.setattr(host_memory.dist, "is_initialized", lambda: False)
    snapshot = {"available_bytes": 900, "limit_bytes": 1000, "current_bytes": 100, "rss_bytes": 100}
    monkeypatch.setattr(host_memory, "host_memory_snapshot", lambda: snapshot)
    cache = _TransitionPlanCache("auto", 128)
    cache.refresh()
    assert cache.budget_bytes == 700
    cache.store(b"a", _plan())
    cache.store(b"b", _plan())
    snapshot["available_bytes"] = 0
    cache.refresh()
    assert cache.used_bytes <= cache.budget_bytes and cache.evictions > 0


def test_shared_host_budget_never_multiplies_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four ranks divide one node pool in proportion to demand rather than each taking it."""
    from torch_sci_solver.torch_impl import host_memory as hm

    records = [[900, 1000, 100, 25, 0, demand, 0] for demand in (10, 20, 30, 40)]
    monkeypatch.setattr(
        hm,
        "host_memory_snapshot",
        lambda: {
            "available_bytes": 900,
            "limit_bytes": 1000,
            "current_bytes": 100,
            "rss_bytes": 25,
        },
    )
    monkeypatch.setattr(hm.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(hm.dist, "get_world_size", lambda _g: 4)
    monkeypatch.setattr(hm.dist, "get_backend", lambda _g: "gloo")

    def gather(outputs: list, _value: torch.Tensor, group=None) -> None:
        del group
        for output, value in zip(outputs, records, strict=True):
            output.copy_(torch.tensor(value))

    monkeypatch.setattr(hm.dist, "all_gather", gather)
    shares = []
    for rank in range(4):
        monkeypatch.setattr(hm.dist, "get_rank", lambda _g, r=rank: r)
        controller = hm.HostCacheBudget()
        controller.hosts = ["same-node"] * 4
        shares.append(controller.allowance(0, records[rank][5]))
    assert shares == [70, 140, 210, 280] and sum(shares) == 700
