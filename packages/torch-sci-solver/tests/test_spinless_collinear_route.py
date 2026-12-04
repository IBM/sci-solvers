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


def test_two_rank_gloo_collinear_route_matches_flat() -> None:
    """The routed collinear solve reproduces the flat energy on two gloo ranks."""
    if not (torch.distributed.is_available() and torch.distributed.is_gloo_available()):
        pytest.skip("torch.distributed with the gloo backend is required")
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
    reference = make_torch_sci_solver(**base)
    reference._spinless_collinear = "off"
    e_ref = float(reference([strs], h, e, nmo, n_up + n_down)[0].states[0].energy)

    routed = make_torch_sci_solver(**{
        **base,
        "distributed": {
            "world_size": 2,
            "backend": "gloo",
            "timeout": 120,
            "persistent": False,
        },
    })
    e_dist = float(routed([strs], h, e, nmo, n_up + n_down)[0].states[0].energy)
    assert e_dist == pytest.approx(e_ref, abs=1e-8)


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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
