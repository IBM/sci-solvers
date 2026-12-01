"""Tests for the product-mode selected-CI complex RDM path (``complex_rdm.py``).

Before this module, ``make_rdm1_complex``/``make_rdm12_complex`` supported only:
  * the full-canonical path (no row_map), and
  * the spinless ``(N, 0)`` sector (``row_map_a`` alone, ``nelec[1] == 0``).

A genuine **product-mode** selected CI subspace -- two independently-truncated
``(strs_a, strs_b)`` string sets, exactly what
``build_selected_complex_ci_problem`` builds and the SQD pipeline always
passes -- raised ``NotImplementedError`` ("mixed alpha/beta product subspace
... not currently used by any caller"). It *is* used, by every real-world
complex ``arpack``/``lobpcg``/``davidson``/``primme`` solve on a genuinely
selected (not full-CAS) subspace, and previously crashed with an
``IndexError`` inside ``_apply_excitations_a`` instead (the RDM extraction
call site in ``general_algebra_base.py`` never passed ``row_map_a``/
``row_map_b`` at all, so it always took the full-canonical path regardless of
the problem's actual selected basis).

These tests exercise the new ``_connected_link_and_embed_product`` joint
two-axis embedding directly (via ``make_rdm1_complex``/``make_rdm12_complex``)
and the full ``create_solver("arpack", ...)`` -> ``sci_solver_callable``
integration path that previously crashed.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import numpy as np
import pytest

from sci_solvers.complex_ci_problem import build_selected_complex_ci_problem
from sci_solvers.complex_rdm import (
    SparseAddressMap,
    energy_from_rdm,
    make_rdm1_complex,
    make_rdm12_complex,
)
from sci_solvers.energy_solvers.factory import create_solver


def _random_complex_hermitian_integrals(norb: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Complex ``hcore`` and a physically valid complex chemist-order ``eri``.

    Same construction as ``tests/test_complex_hermitian.py``'s helper of the
    same name (kept in sync deliberately: both describe one physical family
    of complex Hermitian CI Hamiltonians).
    """
    rng = np.random.default_rng(seed)
    hc = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
    hcore = hc + hc.conj().T
    naux = norb + 2
    eri = np.zeros((norb, norb, norb, norb), dtype=np.complex128)
    for _ in range(naux):
        g = rng.standard_normal((norb, norb)) + 1j * rng.standard_normal((norb, norb))
        L = g + g.conj().T
        eri += np.einsum("pq,rs->pqrs", L, L.conj())
    eri = 0.5 * (eri + np.transpose(eri, (2, 3, 0, 1)))
    return hcore, eri


def _selected_strings(norb: int, n_elec: int, picks: tuple[int, ...]) -> np.ndarray:
    """A strict subset of the canonical ``(norb, n_elec)`` CI strings, sorted ascending."""
    from pyscf.fci import cistring

    canon = np.asarray(cistring.make_strings(range(norb), n_elec), dtype=np.int64)
    return np.sort(canon[list(picks)])


def _det(*orbs: int) -> int:
    """Arbitrary-precision bitmask of the spatial orbitals in ``orbs``."""
    mask = 0
    for orb in orbs:
        mask |= 1 << int(orb)
    return mask


def _embed_into_full_canonical(
    C_sel: np.ndarray, strs_a: np.ndarray, strs_b: np.ndarray, norb: int, nelec: tuple[int, int]
) -> np.ndarray:
    """Zero-pad ``C_sel`` (shape ``(len(strs_a), len(strs_b))``) onto the full
    canonical ``(Na, Nb)`` grid, at the rows/columns ``strs_a``/``strs_b`` name.

    The reference oracle for the product-mode selected path: since RDMs are
    linear/bilinear functionals of the amplitude vector, the full-canonical
    formula applied to this zero-padded embedding must reduce *exactly* to
    the selected-CI formula applied to ``C_sel`` directly -- this is the
    strongest available cross-check because it reuses the already-proven
    full-canonical code path as ground truth, rather than a second
    hand-written implementation that could share the same bug.
    """
    from pyscf.fci import cistring

    n_a, n_b = int(nelec[0]), int(nelec[1])
    canon_a = np.asarray(cistring.make_strings(range(norb), n_a), dtype=np.int64)
    canon_b = np.asarray(cistring.make_strings(range(norb), n_b), dtype=np.int64)
    idx_a = np.searchsorted(canon_a, strs_a)
    idx_b = np.searchsorted(canon_b, strs_b)
    C_full = np.zeros((len(canon_a), len(canon_b)), dtype=C_sel.dtype)
    C_full[np.ix_(idx_a, idx_b)] = C_sel
    return C_full


@pytest.mark.parametrize("norb,n_a,n_b", [(5, 2, 2), (4, 2, 1)])
def test_product_mode_rdm_matches_zero_padded_full_canonical(norb, n_a, n_b):
    """The product-mode selected-CI 1-/2-RDM matches the zero-padded full-canonical oracle."""
    hcore, eri = _random_complex_hermitian_integrals(norb, seed=1)
    sel_a = _selected_strings(norb, n_a, (0, 2, 4, 6) if norb == 5 else (0, 2))
    sel_b = _selected_strings(norb, n_b, (1, 3, 5, 7) if norb == 5 else (0,))

    prob = build_selected_complex_ci_problem(
        sel_a, sel_b, hcore, eri, norb, (n_a, n_b), device="cpu"
    )
    w, v = np.linalg.eigh(prob.sparse().toarray())
    C_sel = v[:, 0].reshape(len(sel_a), len(sel_b))

    row_map_a = SparseAddressMap(sel_a, np.arange(len(sel_a)))
    row_map_b = SparseAddressMap(sel_b, np.arange(len(sel_b)))
    dm1_sel, (dma_sel, dmb_sel) = make_rdm1_complex(
        C_sel,
        norb,
        (n_a, n_b),
        row_map_a=row_map_a,
        row_map_b=row_map_b,
        strs_a=sel_a,
        strs_b=sel_b,
    )
    dm1_sel2, dm2_sel, gab_sel = make_rdm12_complex(
        C_sel,
        norb,
        (n_a, n_b),
        row_map_a=row_map_a,
        row_map_b=row_map_b,
        strs_a=sel_a,
        strs_b=sel_b,
    )

    C_full = _embed_into_full_canonical(C_sel, sel_a, sel_b, norb, (n_a, n_b))
    dm1_full, (dma_full, dmb_full) = make_rdm1_complex(C_full, norb, (n_a, n_b))
    dm1_full2, dm2_full, gab_full = make_rdm12_complex(C_full, norb, (n_a, n_b))

    np.testing.assert_allclose(dm1_sel, dm1_full, atol=1e-9)
    np.testing.assert_allclose(dma_sel, dma_full, atol=1e-9)
    np.testing.assert_allclose(dmb_sel, dmb_full, atol=1e-9)
    np.testing.assert_allclose(dm1_sel2, dm1_full2, atol=1e-9)
    np.testing.assert_allclose(dm2_sel, dm2_full, atol=1e-9)
    np.testing.assert_allclose(gab_sel, gab_full, atol=1e-9)

    # Hermiticity and electron-count conservation.
    np.testing.assert_allclose(dm1_sel, dm1_sel.conj().T, atol=1e-9)
    assert np.isclose(dma_sel.trace().real, n_a, atol=1e-8)
    assert np.isclose(dmb_sel.trace().real, n_b, atol=1e-8)

    # Energy reconstructed from the selected-CI RDMs equals the exact selected
    # ground-state eigenvalue.
    e = energy_from_rdm(dm1_sel2, dm2_sel, hcore, eri)
    assert np.isclose(e.real if np.iscomplexobj(e) else e, w[0], atol=1e-8)


def test_product_mode_rdm_full_canonical_bit_identical():
    """Passing the full canonical (strs_a, strs_b) is byte-identical to omitting row maps.

    Guards the ``row_map_a=row_map_b=None`` regression: the selected-CI row
    maps are a no-op on the full canonical product, so the RDMs must match to
    the bit -- mirrors
    ``test_spinless_complex_ci.py::test_spinless_selected_subspace_full_canonical_bit_identical``.
    """
    from pyscf.fci import cistring

    norb, n_a, n_b = 4, 2, 2
    hcore, eri = _random_complex_hermitian_integrals(norb, seed=2)
    strs_a = np.asarray(cistring.make_strings(range(norb), n_a), dtype=np.int64)
    strs_b = np.asarray(cistring.make_strings(range(norb), n_b), dtype=np.int64)

    prob = build_selected_complex_ci_problem(
        strs_a, strs_b, hcore, eri, norb, (n_a, n_b), device="cpu"
    )
    _, v = np.linalg.eigh(prob.sparse().toarray())
    C = v[:, 0].reshape(len(strs_a), len(strs_b))

    row_map_a = SparseAddressMap(strs_a, np.arange(len(strs_a)))
    row_map_b = SparseAddressMap(strs_b, np.arange(len(strs_b)))

    dm1_none, dm2_none, gab_none = make_rdm12_complex(C, norb, (n_a, n_b))
    dm1_full, dm2_full, gab_full = make_rdm12_complex(
        C, norb, (n_a, n_b), row_map_a=row_map_a, row_map_b=row_map_b, strs_a=strs_a, strs_b=strs_b
    )
    np.testing.assert_allclose(dm1_none, dm1_full, atol=1e-12)
    np.testing.assert_allclose(dm2_none, dm2_full, atol=1e-12)
    np.testing.assert_allclose(gab_none, gab_full, atol=1e-12)


@pytest.mark.parametrize("chunk", [1, 2, 5, 1_000_000])
def test_product_mode_rdm_chunked_matches_unchunked(chunk):
    """The chunked product-mode RDM path reproduces the unchunked RDMs exactly.

    Chunking blocks Ba/Bb over the flattened (p, q) operator-index axis to cap
    peak Ba/Bb residency (see ``_make_rdm12_complex_product_chunked``); it
    must not change the result for any block size, from ``chunk=1`` (one
    (p, q) row at a time) to a block larger than norb**2 (a single block,
    i.e. equivalent to unchunked). Mirrors
    ``test_spinless_complex_ci.py::test_spinless_rdm12_chunked_matches_unchunked``.
    """
    norb, n_a, n_b = 5, 2, 2
    hcore, eri = _random_complex_hermitian_integrals(norb, seed=21)
    sel_a = _selected_strings(norb, n_a, (0, 2, 4, 6))
    sel_b = _selected_strings(norb, n_b, (1, 3, 5, 7))

    prob = build_selected_complex_ci_problem(
        sel_a, sel_b, hcore, eri, norb, (n_a, n_b), device="cpu"
    )
    _, v = np.linalg.eigh(prob.sparse().toarray())
    C = v[:, 0].reshape(len(sel_a), len(sel_b))

    row_map_a = SparseAddressMap(sel_a, np.arange(len(sel_a)))
    row_map_b = SparseAddressMap(sel_b, np.arange(len(sel_b)))

    dm1_ref, dm2_ref, gab_ref = make_rdm12_complex(
        C,
        norb,
        (n_a, n_b),
        row_map_a=row_map_a,
        row_map_b=row_map_b,
        strs_a=sel_a,
        strs_b=sel_b,
        chunk=-1,
    )
    dm1, dm2, gab = make_rdm12_complex(
        C,
        norb,
        (n_a, n_b),
        row_map_a=row_map_a,
        row_map_b=row_map_b,
        strs_a=sel_a,
        strs_b=sel_b,
        chunk=chunk,
    )
    np.testing.assert_allclose(dm1, dm1_ref, atol=1e-9)
    np.testing.assert_allclose(dm2, dm2_ref, atol=1e-9)
    np.testing.assert_allclose(gab, gab_ref, atol=1e-9)

    dm1a_ref, (dma_ref, dmb_ref) = make_rdm1_complex(
        C,
        norb,
        (n_a, n_b),
        row_map_a=row_map_a,
        row_map_b=row_map_b,
        strs_a=sel_a,
        strs_b=sel_b,
        chunk=-1,
    )
    dm1a, (dma, dmb) = make_rdm1_complex(
        C,
        norb,
        (n_a, n_b),
        row_map_a=row_map_a,
        row_map_b=row_map_b,
        strs_a=sel_a,
        strs_b=sel_b,
        chunk=chunk,
    )
    np.testing.assert_allclose(dm1a, dm1a_ref, atol=1e-9)
    np.testing.assert_allclose(dma, dma_ref, atol=1e-9)
    np.testing.assert_allclose(dmb, dmb_ref, atol=1e-9)


def test_arpack_solves_selected_product_subspace_end_to_end():
    """create_solver('arpack', ...).sci_solver_callable on a genuinely selected
    (strs_a, strs_b) no longer raises -- the exact shape that previously
    crashed with ``IndexError`` inside ``_apply_excitations_a`` (the RDM
    extraction call site dropped the selected-subspace row maps entirely).
    """
    norb, n_a, n_b = 5, 2, 2
    hcore, eri = _random_complex_hermitian_integrals(norb, seed=3)
    sel_a = _selected_strings(norb, n_a, (0, 2, 4, 6))
    sel_b = _selected_strings(norb, n_b, (1, 3, 5, 7))

    prob = build_selected_complex_ci_problem(
        sel_a, sel_b, hcore, eri, norb, (n_a, n_b), device="cpu"
    )
    w = np.linalg.eigvalsh(prob.sparse().toarray())

    solver = create_solver("arpack", symmetrize_spin=False)
    results = solver.sci_solver_callable([(sel_a, sel_b)], hcore, eri, norb, (n_a, n_b))

    assert np.isclose(results[0].energy, w[0], atol=1e-6)
    np.testing.assert_allclose(results[0].rdm1, results[0].rdm1.conj().T, atol=1e-8)
    assert np.isclose(results[0].rdm1.trace().real, n_a + n_b, atol=1e-6)


@pytest.mark.parametrize("name", ["arpack", "lobpcg", "davidson"])
def test_complex_capable_solvers_agree_on_selected_product_subspace(name):
    """Every complex_capable general-algebra solver agrees on the same selected subspace."""
    norb, n_a, n_b = 5, 2, 2
    hcore, eri = _random_complex_hermitian_integrals(norb, seed=4)
    sel_a = _selected_strings(norb, n_a, (0, 2, 4, 6))
    sel_b = _selected_strings(norb, n_b, (1, 3, 5, 7))

    prob = build_selected_complex_ci_problem(
        sel_a, sel_b, hcore, eri, norb, (n_a, n_b), device="cpu"
    )
    w = np.linalg.eigvalsh(prob.sparse().toarray())

    solver = create_solver(name, symmetrize_spin=False)
    results = solver.sci_solver_callable([(sel_a, sel_b)], hcore, eri, norb, (n_a, n_b))
    assert np.isclose(results[0].energy, w[0], atol=1e-6), name


# ---------------------------------------------------------------------------
# selected product subspaces past the 63-bit signed-int64 string limit
# ---------------------------------------------------------------------------
def _wide_product_strings() -> tuple[np.ndarray, np.ndarray]:
    """4 alpha / 3 beta strings at 70 orbitals, with bits 63, 64, 65 and 69 set."""
    sel_a = np.array(sorted([_det(64, 0), _det(65, 2), _det(69, 1), _det(63, 5)]), dtype=object)
    sel_b = np.array(sorted([_det(64, 3), _det(66, 4), _det(69, 0)]), dtype=object)
    return sel_a, sel_b


def test_selected_problem_limb_rows_match_single_word():
    """A one-limb matrix at ``norb <= 63`` is normalized to the single-word path.

    The limb-row form is the ``norb > 63`` representation; below that the
    builder must hand the rest of the stack (RDM row maps, link tables) the
    same 1-D strings as the bitmask input, so both forms produce a bit-identical
    operator and a working solver/RDM path.
    """
    norb, n_a, n_b = 5, 2, 2
    hcore, eri = _random_complex_hermitian_integrals(norb, seed=5)
    sel_a = _selected_strings(norb, n_a, (0, 2, 4, 6))
    sel_b = _selected_strings(norb, n_b, (1, 3, 5, 7))

    p_word = build_selected_complex_ci_problem(sel_a, sel_b, hcore, eri, norb, (n_a, n_b))
    p_limb = build_selected_complex_ci_problem(
        sel_a[:, None], sel_b[:, None], hcore, eri, norb, (n_a, n_b)
    )
    assert p_limb.strs_a.ndim == 1 and p_limb.strs_b.ndim == 1
    H_word = p_word.sparse().toarray()
    H_limb = p_limb.sparse().toarray()
    np.testing.assert_array_equal(H_limb, H_word)
    np.testing.assert_allclose(H_limb, H_limb.conj().T, atol=1e-12)

    # A matrix that does not match the one-limb width is rejected rather than
    # silently taking the wrong representation, and the RDM link builder
    # refuses the multi-limb form below the width that needs it.
    from sci_solvers.complex_rdm import _link_arrays_selected

    with pytest.raises(ValueError, match="expected 1"):
        build_selected_complex_ci_problem(
            np.repeat(sel_a[:, None], 2, axis=1), sel_b, hcore, eri, norb, (n_a, n_b)
        )
    with pytest.raises(ValueError, match="norb > 63"):
        _link_arrays_selected(norb, n_a, sel_a[:, None])

    # End to end: the solver consumes the (M, 1) batches, builds the normalized
    # problem, and its RDM path sees the 1-D strings.
    w = np.linalg.eigvalsh(H_word)
    solver = create_solver("arpack", symmetrize_spin=False)
    results = solver.sci_solver_callable(
        [(sel_a[:, None], sel_b[:, None])], hcore, eri, norb, (n_a, n_b)
    )
    assert np.isclose(results[0].energy, w[0], atol=1e-6)
    np.testing.assert_allclose(results[0].rdm1, results[0].rdm1.conj().T, atol=1e-8)
    assert np.isclose(np.real(results[0].rdm1.trace()), n_a + n_b, atol=1e-6)


def test_product_mode_rdm1_beyond_63_orbitals_matches_limb_reference():
    """Selected product 1-RDMs at 70 orbitals match the torch limb RDM builders.

    The strings set bit 63 and the second limb (64/65/69), so the address maps
    and link tables are keyed on low-limb-first int64 rows rather than a
    signed bitmask.
    """
    import torch
    from torch_sci_solver.torch_impl.helpers import generate_all_torch_helpers
    from torch_sci_solver.torch_impl.rdm import make_one_rdm_torch

    from sci_solvers.complex_rdm import _dets_to_limb_rows, make_rdm1_complex
    from sci_solvers.energy_solvers.general_algebra_base import _selected_row_maps_for_product

    norb, n_a, n_b = 70, 2, 2
    sel_a, sel_b = _wide_product_strings()
    rng = np.random.default_rng(70)
    C = rng.standard_normal((len(sel_a), len(sel_b))) + 1j * rng.standard_normal((
        len(sel_a),
        len(sel_b),
    ))
    C = (C / np.linalg.norm(C)).astype(np.complex128)

    row_map_a, row_map_b = _selected_row_maps_for_product(sel_a, sel_b, norb, (n_a, n_b))
    assert row_map_a.present_addrs().ndim == 2  # limb-row keyed

    dm1, (dma, dmb) = make_rdm1_complex(
        C,
        norb,
        (n_a, n_b),
        row_map_a=row_map_a,
        row_map_b=row_map_b,
        strs_a=sel_a,
        strs_b=sel_b,
    )

    a_rows = _dets_to_limb_rows(sel_a, norb)
    b_rows = _dets_to_limb_rows(sel_b, norb)
    # A plain Python list of wide ints is inferred as float64 by numpy; the
    # packing helper must recover the exact ints rather than their float image.
    np.testing.assert_array_equal(_dets_to_limb_rows(list(sel_a), norb), a_rows)

    helpers = generate_all_torch_helpers(a_rows, b_rows, norb)
    eigvec = torch.tensor(C.reshape(-1), dtype=torch.complex128)
    dma_ref, dmb_ref = make_one_rdm_torch(
        eigvec,
        torch.from_numpy(a_rows),
        torch.from_numpy(b_rows),
        norb,
        helpers,
        eigvec_in_interleaved_wick=False,
    )
    np.testing.assert_allclose(dma, dma_ref.numpy(), atol=1e-12)
    np.testing.assert_allclose(dmb, dmb_ref.numpy(), atol=1e-12)
    np.testing.assert_allclose(dm1, dma + dmb, atol=1e-12)
    assert np.isclose(dma.trace().real, n_a, atol=1e-10)
    assert np.isclose(dmb.trace().real, n_b, atol=1e-10)


@pytest.mark.slow
def test_product_mode_rdm12_beyond_63_orbitals_matches_limb_reference():
    """Selected product 1-/2-RDMs and the alpha-beta block at 70 orbitals.

    Cross-checked against the torch limb RDM builders (themselves validated
    against an arbitrary-precision reference at 70/130 orbitals). The connected
    grid is large enough that the RDM build takes its chunked path.
    """
    import torch
    from torch_sci_solver.torch_impl.helpers import generate_all_torch_helpers
    from torch_sci_solver.torch_impl.rdm import make_one_rdm_torch, make_two_rdm_torch

    from sci_solvers.complex_rdm import _dets_to_limb_rows, make_rdm12_complex
    from sci_solvers.energy_solvers.general_algebra_base import _selected_row_maps_for_product

    norb, n_a, n_b = 70, 2, 2
    sel_a, sel_b = _wide_product_strings()
    rng = np.random.default_rng(71)
    C = rng.standard_normal((len(sel_a), len(sel_b))) + 1j * rng.standard_normal((
        len(sel_a),
        len(sel_b),
    ))
    C = (C / np.linalg.norm(C)).astype(np.complex128)

    row_map_a, row_map_b = _selected_row_maps_for_product(sel_a, sel_b, norb, (n_a, n_b))
    dm1, dm2, gab = make_rdm12_complex(
        C,
        norb,
        (n_a, n_b),
        row_map_a=row_map_a,
        row_map_b=row_map_b,
        strs_a=sel_a,
        strs_b=sel_b,
    )

    a_rows = _dets_to_limb_rows(sel_a, norb)
    b_rows = _dets_to_limb_rows(sel_b, norb)
    helpers = generate_all_torch_helpers(a_rows, b_rows, norb)
    adets_t = torch.from_numpy(a_rows)
    bdets_t = torch.from_numpy(b_rows)
    eigvec = torch.tensor(C.reshape(-1), dtype=torch.complex128)
    dma_ref, dmb_ref = make_one_rdm_torch(
        eigvec, adets_t, bdets_t, norb, helpers, eigvec_in_interleaved_wick=False
    )
    gaa, gab_ref, gbb = make_two_rdm_torch(
        eigvec, adets_t, bdets_t, norb, helpers, eigvec_in_interleaved_wick=False
    )
    dm2_ref = gaa + gab_ref + gab_ref.permute(2, 3, 0, 1) + gbb

    np.testing.assert_allclose(dm1, (dma_ref + dmb_ref).numpy(), atol=1e-12)
    np.testing.assert_allclose(dm2, dm2_ref.numpy(), atol=1e-12)
    np.testing.assert_allclose(gab, gab_ref.numpy(), atol=1e-12)
    assert np.isclose(np.einsum("pprr->", dm2).real, (n_a + n_b) * (n_a + n_b - 1), atol=1e-10)


@pytest.mark.slow
def test_solver_selected_product_subspace_beyond_63_orbitals():
    """The solver path solves a product basis whose strings set bit 63.

    Covers ``build_selected_complex_ci_problem``'s limb normalization, the
    Davidson solve, and the RDM/energy extraction through limb-row maps.
    """
    norb, n_a, n_b = 64, 2, 2
    hcore, eri = _random_complex_hermitian_integrals(norb, seed=6)
    sel_a = np.array(sorted([_det(63, 0), _det(62, 2)]), dtype=object)
    sel_b = np.array(sorted([_det(63, 1), _det(62, 3)]), dtype=object)

    prob = build_selected_complex_ci_problem(
        sel_a, sel_b, hcore, eri, norb, (n_a, n_b), device="cpu"
    )
    w = np.linalg.eigvalsh(prob.sparse().toarray())

    solver = create_solver(
        "davidson", symmetrize_spin=False, compute_rdm2=True, max_cycle=300, tol=1e-10
    )
    out = solver.sci_solver_callable_eigen_states([(sel_a, sel_b)], hcore, eri, norb, (n_a, n_b))
    gs = out[0].states[0]

    assert np.isclose(gs.energy, w[0], atol=1e-8)
    assert np.isclose(np.real(gs.rdm1.trace()), n_a + n_b, atol=1e-8)
    assert np.isclose(np.einsum("pprr->", gs.rdm2).real, (n_a + n_b) * (n_a + n_b - 1), atol=1e-8)
    np.testing.assert_allclose(gs.rdm1, gs.rdm1.conj().T, atol=1e-8)
