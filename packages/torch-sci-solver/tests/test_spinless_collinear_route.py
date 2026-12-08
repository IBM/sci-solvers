"""Parity tests for routing a collinear flat-spinless problem through the pair engine.

The flat spinless matvec and the converted ``(alpha, beta)`` pair matvec must
describe the same operator up to the interleaved/block sign bridge. The
Hamiltonian here is spin-conserving but has *different* up and down orbitals
(GHF-like), so it is a genuine spin-orbital operator that the pair engine only
reaches because the two halves are re-indexed onto the interleaved layout.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import itertools
import logging

import numpy as np
import pytest
import torch
from torch_sci_solver.torch_impl.integrals import to_torch_integrals_spinless
from torch_sci_solver.torch_impl.mult_pairs import (
    make_diag_terms_pair_torch,
    mult_pair_torch,
)
from torch_sci_solver.torch_impl.mult_spinless import (
    make_diag_terms_spinless_torch,
    mult_spinless_torch,
)
from torch_sci_solver.torch_impl.pair_helpers import generate_pair_helpers
from torch_sci_solver.torch_impl.pairs import pair_basis_from_arrays
from torch_sci_solver.torch_impl.probe_spinless import _embed_eigvec_spinless
from torch_sci_solver.torch_impl.spinless_helpers import (
    generate_spinless_helpers,
    spinless_basis_from_array,
)
from torch_sci_solver.torch_impl.spinless_pair_bridge import (
    flat_to_pair_arrays,
    flat_to_pair_vector,
    pair_basis_flat_index,
    pair_basis_strings,
    pair_to_flat_vector,
    permute_block_to_interleaved,
)


def _spin_conserving_hermitian(nmo: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Real Hermitian H with different up/down orbitals and zero spin-flip terms."""
    half = nmo // 2
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((nmo, nmo))
    h = h + h.T
    h[:half, half:] = 0.0
    h[half:, :half] = 0.0
    e = rng.standard_normal((nmo, nmo, nmo, nmo))
    up, down = slice(0, half), slice(half, nmo)
    halves = (up, down)
    for p, q, r, s in itertools.product((0, 1), repeat=4):
        if p != q or r != s:
            e[halves[p], halves[q], halves[r], halves[s]] = 0.0
    e = 0.5 * (e + e.transpose(2, 3, 0, 1))
    e = 0.5 * (e + e.transpose(1, 0, 3, 2))
    return h, e


def _sector_dets(half: int, n_up: int, n_down: int) -> list[int]:
    up = [sum(1 << i for i in combo) for combo in itertools.combinations(range(half), n_up)]
    down = [sum(1 << i for i in combo) for combo in itertools.combinations(range(half), n_down)]
    return [a | (b << half) for a in up for b in down]


@pytest.mark.parametrize("product", [True, False])
def test_collinear_matvec_matches_flat(product: bool) -> None:
    """Converted pair diagonal and matvec match the flat operator, product or not."""
    nmo, half, n_up, n_down = 8, 4, 2, 2
    h, e = _spin_conserving_hermitian(nmo, seed=7)
    integrals = to_torch_integrals_spinless(
        h, e, core_energy=0.0, device="cpu", dtype=torch.float64
    )
    dets = _sector_dets(half, n_up, n_down)
    if not product:
        # Drop a few determinants so the set is not a Cartesian product.
        dets = [d for i, d in enumerate(dets) if i % 7 != 3]
    basis = spinless_basis_from_array(dets, nmo, n_up + n_down, device="cpu")
    alpha, beta = flat_to_pair_arrays(basis.dets, half)
    pair_basis = pair_basis_from_arrays(
        *pair_basis_strings(alpha, beta, half), n_orb=half, device="cpu"
    )
    pair_integrals = permute_block_to_interleaved(integrals, half)
    pair_helpers = generate_pair_helpers(
        pair_basis, half, device="cpu", block_matvec="off", use_triton=False
    )

    # Diagonal matches after reordering within the pair basis.
    hii_flat = make_diag_terms_spinless_torch(basis, integrals)
    hii_pair = make_diag_terms_pair_torch(pair_basis, half, pair_integrals)
    index = pair_basis_flat_index(
        pair_basis.alpha_of_pair, pair_basis.beta_of_pair, basis.dets, half
    )
    assert np.allclose(hii_pair.numpy(), hii_flat.numpy()[index], atol=1e-10)

    # Off-diagonal matvec matches up to the sign bridge.
    gen = torch.Generator().manual_seed(3)
    v_flat = torch.randn(basis.dim, generator=gen, dtype=torch.float64)
    w_flat = mult_spinless_torch(
        hii_flat, v_flat, basis, generate_spinless_helpers(basis), integrals
    )
    v_pair = flat_to_pair_vector(
        v_flat, pair_basis.alpha_of_pair, pair_basis.beta_of_pair, basis.dets, half
    )
    w_pair = mult_pair_torch(hii_pair, v_pair, pair_basis, pair_helpers, half, pair_integrals)
    w_flat_from_pair = pair_to_flat_vector(
        pair_basis.alpha_of_pair,
        pair_basis.beta_of_pair,
        w_pair.numpy(),
        basis.dets,
        half,
        n_flat=basis.dim,
    )
    assert np.allclose(w_flat_from_pair, w_flat.numpy(), atol=1e-10)


def test_collinear_detection_rejects_spin_flip() -> None:
    """A nonzero spin-flip ERI entry turns the routing gate off."""
    from torch_sci_solver.torch_impl.spinless_pair_bridge import is_spin_conserving

    nmo = 8
    h, e = _spin_conserving_hermitian(nmo, seed=11)
    assert is_spin_conserving(h, e, 4)
    e_bad = e.copy()
    e_bad[0, 4, 1, 5] = 1e-2
    assert not is_spin_conserving(h, e_bad, 4)


def test_end_to_end_route_matches_flat_solver() -> None:
    """The solver's collinear route reproduces the flat energy and actually engages."""
    from torch_sci_solver.torch_impl.qiskit_adapter import make_torch_sci_solver

    nmo, n_up, n_down = 8, 2, 2
    h, e = _spin_conserving_hermitian(nmo, seed=13)
    dets = _sector_dets(nmo // 2, n_up, n_down)
    dets = [d for i, d in enumerate(dets) if i % 7 != 3]
    strs = np.array(dets, dtype=object)

    def _solve(knob: str):
        solver = make_torch_sci_solver(
            device="cpu",
            dtype=torch.float64,
            davidson_tolerance=1e-8,
        )
        solver._spinless_collinear = knob
        result = solver(
            ci_strings=[strs],
            one_body_tensor=h,
            two_body_tensor=e,
            norb=nmo,
            nelec=n_up + n_down,
        )
        return solver, result

    _, flat = _solve("off")
    routed_solver, routed = _solve("auto")
    assert np.isclose(flat[0].states[0].energy, routed[0].states[0].energy, atol=1e-8)
    # The routed solve must have actually taken the pair engine.
    assert routed_solver._spinless_collinear_routes >= 1


def _check_gloo_collinear_route(world_size: int) -> None:
    """The routed collinear solve reproduces the flat energy/RDM on gloo ranks."""
    from torch_sci_solver.torch_impl.qiskit_adapter import make_torch_sci_solver

    nmo, n_up, n_down = 8, 2, 2
    h, e = _spin_conserving_hermitian(nmo, seed=17)
    dets = [d for i, d in enumerate(_sector_dets(nmo // 2, n_up, n_down)) if i % 5 != 2]
    strs = np.array(dets, dtype=object)
    base = dict(
        device="cpu",
        dtype=torch.float64,
        davidson_tolerance=1e-8,
        davidson_block_size=8,
        max_davidson_iters=100,
        n_roots=1,
        davidson_missed_root_check=False,
    )
    dist_cfg = {
        "world_size": world_size,
        "backend": "gloo",
        "timeout": 120,
        "persistent": False,
    }
    reference = make_torch_sci_solver(**base)
    reference._spinless_collinear = "off"
    cold = reference([strs], h, e, nmo, n_up + n_down)[0].states[0]
    e_ref = float(cold.energy)
    ci = np.asarray(cold.sci_state.ci_strs, dtype=object)
    amps = np.asarray(cold.sci_state.amplitudes)

    routed = make_torch_sci_solver(**{**base, "distributed": dist_cfg})
    cold_dist = routed([strs], h, e, nmo, n_up + n_down)[0].states[0]
    assert float(cold_dist.energy) == pytest.approx(e_ref, abs=1e-8)
    assert cold_dist.spinless_collinear_pair is True

    warm_dist = routed([ci], h, e, nmo, n_up + n_down, init_vectors=[amps])[0].states[0]
    assert float(warm_dist.energy) == pytest.approx(e_ref, abs=1e-8)
    assert warm_dist.spinless_collinear_pair is True

    full_base = {**base, "compute_full_rdm": True}
    full_ref_solver = make_torch_sci_solver(**full_base)
    full_ref_solver._spinless_collinear = "off"
    full_ref = full_ref_solver([strs], h, e, nmo, n_up + n_down)[0].states[0]
    assert full_ref.rdm1 is not None and full_ref.rdm2 is not None

    full_dist_solver = make_torch_sci_solver(**{**full_base, "distributed": dist_cfg})
    full_dist = full_dist_solver([strs], h, e, nmo, n_up + n_down)[0].states[0]
    assert full_dist.spinless_collinear_pair is True
    assert full_dist_solver.stats["rdm_accumulation"] == "replicated"
    np.testing.assert_allclose(full_dist.rdm1, full_ref.rdm1, atol=1e-10)
    np.testing.assert_allclose(full_dist.rdm2, full_ref.rdm2, atol=1e-10)

    # A one-byte replication cap forces the output-partitioned RDM builder.
    part_solver = make_torch_sci_solver(**{
        **full_base,
        "memory_budget_bytes": 1,
        "distributed": dist_cfg,
    })
    part = part_solver([strs], h, e, nmo, n_up + n_down)[0].states[0]
    assert part.spinless_collinear_pair is True
    assert part_solver.stats["rdm_accumulation"] == "partitioned"
    np.testing.assert_allclose(part.rdm1, full_ref.rdm1, atol=1e-10)
    np.testing.assert_allclose(part.rdm2, full_ref.rdm2, atol=1e-10)


def _skip_without_gloo() -> None:
    if not (torch.distributed.is_available() and torch.distributed.is_gloo_available()):
        pytest.skip("torch.distributed with the gloo backend is required")


def test_two_rank_gloo_collinear_route_matches_flat() -> None:
    """The routed collinear solve reproduces the flat energy/RDM on two gloo ranks."""
    _skip_without_gloo()
    _check_gloo_collinear_route(2)


def test_four_rank_gloo_collinear_route_matches_flat() -> None:
    """The same route/RDM checks hold at four gloo ranks."""
    _skip_without_gloo()
    _check_gloo_collinear_route(4)


def _spin_conserving_complex_hermitian(nmo: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Complex Hermitian H with zero spin-flip terms and nonzero imaginary parts."""
    half = nmo // 2
    rng = np.random.default_rng(seed)
    h = rng.standard_normal((nmo, nmo)) + 1j * rng.standard_normal((nmo, nmo))
    h = h + h.conj().T
    h[:half, half:] = 0.0
    h[half:, :half] = 0.0
    e = rng.standard_normal((nmo,) * 4) + 1j * rng.standard_normal((nmo,) * 4)
    up, down = slice(0, half), slice(half, nmo)
    halves = (up, down)
    for p, q, r, s in itertools.product((0, 1), repeat=4):
        if p != q or r != s:
            e[halves[p], halves[q], halves[r], halves[s]] = 0.0
    # The two Hermitian chemist symmetries commute, so averaging in sequence
    # yields a tensor invariant under both; forbidden quads map to forbidden quads.
    e = 0.5 * (e + np.conj(e.transpose(1, 0, 3, 2)))
    e = 0.5 * (e + e.transpose(2, 3, 0, 1))
    return h, e


def test_complex_collinear_matvec_matches_flat() -> None:
    """The sign/permutation bridge is correct for complex Hermitian integrals."""
    nmo, half, n_up, n_down = 8, 4, 2, 2
    h, e = _spin_conserving_complex_hermitian(nmo, seed=21)
    integrals = to_torch_integrals_spinless(
        h, e, core_energy=0.0, device="cpu", dtype=torch.complex128
    )
    dets = [d for i, d in enumerate(_sector_dets(half, n_up, n_down)) if i % 7 != 3]
    basis = spinless_basis_from_array(dets, nmo, n_up + n_down, device="cpu")
    alpha, beta = flat_to_pair_arrays(basis.dets, half)
    pair_basis = pair_basis_from_arrays(
        *pair_basis_strings(alpha, beta, half), n_orb=half, device="cpu"
    )
    pair_integrals = permute_block_to_interleaved(integrals, half)
    pair_helpers = generate_pair_helpers(
        pair_basis, half, device="cpu", block_matvec="off", use_triton=False
    )

    hii_flat = make_diag_terms_spinless_torch(basis, integrals)
    hii_pair = make_diag_terms_pair_torch(pair_basis, half, pair_integrals)
    index = pair_basis_flat_index(
        pair_basis.alpha_of_pair, pair_basis.beta_of_pair, basis.dets, half
    )
    assert np.allclose(hii_pair.numpy(), hii_flat.numpy()[index], atol=1e-10)

    gen = torch.Generator().manual_seed(5)
    v_flat = torch.randn(basis.dim, generator=gen, dtype=torch.float64) + 1j * torch.randn(
        basis.dim, generator=gen, dtype=torch.float64
    )
    w_flat = mult_spinless_torch(
        hii_flat, v_flat, basis, generate_spinless_helpers(basis), integrals
    )
    v_pair = flat_to_pair_vector(
        v_flat, pair_basis.alpha_of_pair, pair_basis.beta_of_pair, basis.dets, half
    )
    w_pair = mult_pair_torch(hii_pair, v_pair, pair_basis, pair_helpers, half, pair_integrals)
    w_flat_from_pair = pair_to_flat_vector(
        pair_basis.alpha_of_pair,
        pair_basis.beta_of_pair,
        w_pair.numpy(),
        basis.dets,
        half,
        n_flat=basis.dim,
    )
    assert np.allclose(w_flat_from_pair, w_flat.numpy(), atol=1e-10)


def test_end_to_end_complex_route_matches_flat_solver() -> None:
    """A complex collinear solve takes the route and reproduces the flat energy."""
    from torch_sci_solver.torch_impl.qiskit_adapter import make_torch_sci_solver

    nmo, n_up, n_down = 8, 2, 2
    h, e = _spin_conserving_complex_hermitian(nmo, seed=23)
    dets = [d for i, d in enumerate(_sector_dets(nmo // 2, n_up, n_down)) if i % 7 != 3]
    strs = np.array(dets, dtype=object)

    def _solve(knob: str):
        solver = make_torch_sci_solver(
            device="cpu",
            dtype=torch.complex128,
            davidson_tolerance=1e-8,
        )
        solver._spinless_collinear = knob
        result = solver(
            ci_strings=[strs],
            one_body_tensor=h,
            two_body_tensor=e,
            norb=nmo,
            nelec=n_up + n_down,
        )
        return solver, result

    _, flat = _solve("off")
    routed_solver, routed = _solve("auto")
    assert np.isclose(flat[0].states[0].energy, routed[0].states[0].energy, atol=1e-8)
    assert routed_solver._spinless_collinear_routes >= 1


# --------------------------------------------------------------------------- #
# Warm starts, full RDMs and observability                                     #
# --------------------------------------------------------------------------- #
def _small_collinear_problem():
    """nmo=8, (2, 2), a non-product basis where flat order is not pair order."""
    nmo, n_up, n_down = 8, 2, 2
    h, e = _spin_conserving_hermitian(nmo, seed=13)
    dets = [d for i, d in enumerate(_sector_dets(nmo // 2, n_up, n_down)) if i % 7 != 3]
    return h, e, np.array(dets, dtype=object), nmo, n_up + n_down


def _solver_with_init_spy(knob: str = "auto", **kwargs):
    """A CPU solver plus the init vectors passed to ``_solve_one_subspace_pair``."""
    from torch_sci_solver.torch_impl.qiskit_adapter import make_torch_sci_solver

    solver = make_torch_sci_solver(
        device="cpu", dtype=torch.float64, davidson_tolerance=1e-8, **kwargs
    )
    solver._spinless_collinear = knob
    captured: list = []
    original = solver._solve_one_subspace_pair

    def spy(**kw):
        captured.append(kw.get("init_vector"))
        return original(**kw)

    solver._solve_one_subspace_pair = spy
    return solver, captured


def _pair_init_in_flat_order(vector, strs, nmo: int, nelec: int) -> np.ndarray:
    """The bridge's expected pair-order init vector for a flat caller vector."""
    basis = spinless_basis_from_array(strs, nmo, nelec)
    alpha, beta = flat_to_pair_arrays(basis.dets, nmo // 2)
    return flat_to_pair_vector(
        torch.as_tensor(vector, dtype=torch.float64), alpha, beta, basis.dets, nmo // 2
    ).numpy()


def test_init_vectors_warm_start_takes_the_route() -> None:
    """A caller init vector is mapped onto the pair basis and warm-starts exactly."""
    h, e, strs, nmo, nelec = _small_collinear_problem()
    ref_solver, _ = _solver_with_init_spy("off")
    cold = ref_solver([strs], h, e, nmo, nelec)[0].states[0]
    ci = np.asarray(cold.sci_state.ci_strs, dtype=object)
    amps = np.asarray(cold.sci_state.amplitudes)

    solver, captured = _solver_with_init_spy("auto")
    result, states = solver([ci], h, e, nmo, nelec, init_vectors=[amps], probe_method="warm_start")
    assert solver._spinless_collinear_routes == 1
    assert states[0].n_matvecs == 1
    assert result[0].states[0].energy == pytest.approx(cold.energy, abs=1e-9)
    assert result[0].states[0].spinless_collinear_pair is True
    np.testing.assert_allclose(
        captured[-1], _pair_init_in_flat_order(amps, ci, nmo, nelec), atol=1e-12
    )


def test_probe_state_warm_start_takes_the_route() -> None:
    """The cached probe vector is mapped onto the pair basis and warm-starts exactly."""
    from torch_sci_solver.torch_impl.qiskit_adapter import _first_index, _gather_or_zero
    from torch_sci_solver.torch_impl.spinless_helpers import _split_to_limbs

    h, e, strs, nmo, nelec = _small_collinear_problem()
    cold_solver, _ = _solver_with_init_spy("auto")
    _cold, cold_states = cold_solver([strs], h, e, nmo, nelec, probe_method="warm_start")
    state = cold_states[0]

    solver, captured = _solver_with_init_spy("auto")
    result, states = solver(
        [strs],
        h,
        e,
        nmo,
        nelec,
        probe_method="warm_start",
        probe_state=[state],
        probe_kwargs={"build_output_state": True},
    )
    assert solver._spinless_collinear_routes == 1
    assert states[0].n_matvecs == 1
    assert result[0].states[0].energy == pytest.approx(state.energy, abs=1e-9)
    assert result[0].states[0].spinless_collinear_pair is True

    basis = spinless_basis_from_array(strs, nmo, nelec)
    n_limbs = int(basis.dets.shape[1])
    caller_rows = np.array(
        [_split_to_limbs(int(x), n_limbs) for x in strs], dtype=np.int64
    ).reshape(-1, n_limbs)
    k = _first_index(caller_rows, basis.dets, device=torch.device("cpu"))
    W = _embed_eigvec_spinless(
        state.eigvec_inter,
        state.dets,
        strs,
        nmo,
        device=torch.device("cpu"),
        dtype=torch.float64,
    )
    alpha, beta = flat_to_pair_arrays(basis.dets, nmo // 2)
    expected = flat_to_pair_vector(_gather_or_zero(W, k), alpha, beta, basis.dets, nmo // 2).numpy()
    np.testing.assert_allclose(captured[-1], expected, atol=1e-10)


def test_multi_root_init_vectors_take_the_route() -> None:
    """A ``(k, N)`` init vector maps every root row onto the pair basis."""
    h, e, strs, nmo, nelec = _small_collinear_problem()
    ref_solver, _ = _solver_with_init_spy("off", n_roots=2)
    ref_states = ref_solver([strs], h, e, nmo, nelec)[0].states
    ci = np.asarray(ref_states[0].sci_state.ci_strs, dtype=object)
    rows = np.stack([np.asarray(s.sci_state.amplitudes) for s in ref_states])

    solver, captured = _solver_with_init_spy("auto", n_roots=2)
    got = solver([ci], h, e, nmo, nelec, init_vectors=[rows])[0].states
    assert solver._spinless_collinear_routes == 1
    assert got[0].spinless_collinear_pair is True
    assert captured[-1].shape == (len(ref_states), len(ci))
    for expected, actual in zip(ref_states, got):
        assert actual.energy == pytest.approx(expected.energy, abs=1e-6)


def test_full_rdm_request_takes_the_route() -> None:
    """A compute_full_rdm solve routes and rebuilds the flat RDM from the pair vector."""
    h, e, strs, nmo, nelec = _small_collinear_problem()
    flat_solver, _ = _solver_with_init_spy("off", compute_full_rdm=True)
    ref = flat_solver([strs], h, e, nmo, nelec)[0].states[0]
    routed, _ = _solver_with_init_spy("auto", compute_full_rdm=True)
    got = routed([strs], h, e, nmo, nelec)[0].states[0]

    assert routed._spinless_collinear_routes == 1
    assert got.spinless_collinear_pair is True
    assert ref.rdm1 is not None and ref.rdm2 is not None
    np.testing.assert_allclose(got.rdm1, ref.rdm1, atol=1e-10)
    np.testing.assert_allclose(got.rdm2, ref.rdm2, atol=1e-10)
    np.testing.assert_allclose(got.orbital_occupancies[0], ref.orbital_occupancies[0], atol=1e-10)

    # Warm start and full RDM together: the SQD iteration's usual combination.
    ci = np.asarray(ref.sci_state.ci_strs, dtype=object)
    amps = np.asarray(ref.sci_state.amplitudes)
    warm = routed([ci], h, e, nmo, nelec, init_vectors=[amps])[0].states[0]
    assert warm.spinless_collinear_pair is True
    np.testing.assert_allclose(warm.rdm1, ref.rdm1, atol=1e-10)
    np.testing.assert_allclose(warm.rdm2, ref.rdm2, atol=1e-10)


def test_route_decision_is_logged(caplog) -> None:
    """The INFO log names the route taken, or the flat fallback reason."""
    h, e, strs, nmo, nelec = _small_collinear_problem()
    caplog.set_level(logging.INFO, logger="torch_sci_solver.torch_impl.qiskit_adapter")

    routed, _ = _solver_with_init_spy("auto")
    result = routed([strs], h, e, nmo, nelec)[0].states[0]
    assert "collinear pair route" in caplog.text
    assert result.spinless_collinear_pair is True

    caplog.clear()
    flat, _ = _solver_with_init_spy("off")
    flat_result = flat([strs], h, e, nmo, nelec)[0].states[0]
    assert "flat path" in caplog.text
    assert "route disabled" in caplog.text
    assert flat_result.spinless_collinear_pair is False


def test_spin_flip_fallback_is_logged(caplog) -> None:
    """A non-spin-conserving Hamiltonian is named in the fallback line."""
    h, e, strs, nmo, nelec = _small_collinear_problem()
    e_bad = e.copy()
    # A Hermitian spin-flip quad: all four chemist-symmetry partners carry v.
    v = 1e-2
    e_bad[0, 4, 1, 5] = v
    e_bad[4, 0, 5, 1] = v
    e_bad[1, 5, 0, 4] = v
    e_bad[5, 1, 4, 0] = v
    caplog.set_level(logging.INFO, logger="torch_sci_solver.torch_impl.qiskit_adapter")

    solver, _ = _solver_with_init_spy("auto")
    result = solver([strs], h, e_bad, nmo, nelec)[0].states[0]
    assert "does not conserve up/down counts" in caplog.text
    assert result.spinless_collinear_pair is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
