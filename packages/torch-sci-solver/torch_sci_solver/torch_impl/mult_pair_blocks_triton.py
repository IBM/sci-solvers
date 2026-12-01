"""Output-stationary Triton kernel for the GDB same-spin doubles matvec.

The batched GDB kernels of :mod:`~torch_sci_solver.torch_impl.mult_pair_blocks`
lift every surviving move over the group's spectator axis and materialise a
``(excitation x spectator)`` grid per survivor slice, then scatter it with
``index_add_``. This module replaces that lift for the two same-spin doubles
channels with one lane per output, accumulating its own move list in a
register --- the structure of the product-mode output-stationary kernels of
:mod:`~torch_sci_solver.torch_impl.mult_triton`, applied to an explicit move
table instead of a CSR excitation table.

Only the same-spin **doubles** channels are tiled. Their matrix element
factorises into an integral times same-spin sign factor per move ---
computable on the host with ordinary :class:`TorchIntegrals` indexing, exactly
as the batched product kernel computes it --- times a spectator-string parity
evaluated in the kernel; the ERI is therefore never read inside the kernel.
An opt-in construction kernel computes the real factors and spectator masks
directly from moving-spin strings before cached-plan application, without
interleaving determinants or expanding a compact ERI.
The cross-spin (:math:`\\alpha\\beta`) element couples the two moves through
the integral indices and has no per-move factor, so it stays batched, as do
the singles channels.

Complex dtypes (``complex64``/``complex128``) run through the same kernel.
Triton has no complex scalar type, so the kernel's complex operands are
passed as their interleaved ``(re, im)`` real views --- exactly torch's
complex memory layout --- and an ``IS_COMPLEX`` constexpr selects the pair
arithmetic, as in :mod:`~torch_sci_solver.torch_impl.mult_triton`: the two
parts are loaded separately and multiplied with the usual four-multiply rule,
arithmetic accumulates in ``float64`` for both complex precisions, and only
the loads and the final store use the storage precision.

Dispatch is explicit: :func:`same_spin_doubles_available` gates on Triton,
CUDA and a ``float32``/``float64``/``complex64``/``complex128`` dtype shared
by the output, input and ERI, and :func:`apply_same_spin_doubles` raises when
it cannot run rather than silently falling back.

Notes
-----
A same-spin double move of one spin takes a source string to a target (bra)
string. With ``I = min(an0, an1) // 2``, ``J = max(an0, an1) // 2``,
``A = min(cr0, cr1) // 2`` and ``B = max(cr0, cr1) // 2`` in spectator-orbital
units, and with :math:`\\sigma` the spectator string, the move's element is

.. math::

    H_m = e_m \\, (-1)^{p_{[\\min(I, A), \\max(I, A))}(\\sigma)
        + p_{[\\min(J, B), \\max(J, B))}(\\sigma)},

where :math:`e_m` is the integral times same-spin-sign factor evaluated on
the bra determinant and :math:`p` is a string popcount. For α doubles
:math:`\\sigma` is the β string at the output column and the ranges are not
shifted; for β doubles :math:`\\sigma` is the α string at the output row and
the ranges are shifted by one orbital (the interleaved-Wick encoding). The
output update is

.. math::

    W[\\mathrm{bra}, c] \\mathrel{+}= H_m T[\\mathrm{ket}, c]

for α doubles and the mirrored ``W[r, bra] += H_m T[r, ket]`` for β doubles.

The enumerators emit moves grouped by their first output position. The
inverse (owner-computes) enumerators walk bra positions, so their table is
already grouped by destination and one ``bincount`` + ``cumsum`` yields the
CSR offsets the kernel walks; the forward full-vector enumerators group by
ket position instead, and the launcher stable-sorts those slices first.
Nothing in the kernel depends on the ERI's storage layout, so a compact ERI
is accepted unchanged.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import torch
from torch import Tensor

from torch_sci_solver.torch_impl.determinants import det_from_alpha_beta_batch, two_excite_batch
from torch_sci_solver.torch_impl.integrals import TorchIntegrals
from torch_sci_solver.torch_impl.mult_triton import _kernel_complex_args
from torch_sci_solver.torch_impl.transition_plans import _TransitionPlanCache, _xor_parity_masks

try:  # Triton is optional and CUDA-only; the package must import without it.
    import triton
    import triton.language as tl

    from torch_sci_solver.torch_impl.mult_triton import (
        _mask_below64,
        _popc64,
        _string_n_limbs,
        _string_range_popcount,
    )

    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False

# Outputs per program. A block of consecutive outputs usually shares one
# destination row (α) or spans two output rows (β), so the per-move loads on
# its lanes are broadcast or nearly so.
_BLOCK = 128


def same_spin_doubles_available(out: Tensor, T: Tensor, integrals: TorchIntegrals) -> bool:
    """Whether the Triton same-spin doubles kernel can run this call.

    Args:
        out: fragment-local output block the kernel would accumulate into.
        T: staged input buffer the kernel would read.
        integrals: integral bundle holding the ERI the host-side factor reads.

    Returns:
        ``True`` when Triton is importable, both tensors and the ERI live on
        one CUDA device, and the arithmetic dtype is one of ``float32``,
        ``float64``, ``complex64`` or ``complex128`` shared by ``out``, ``T``
        and the ERI.
    """
    if not _HAVE_TRITON:
        return False
    if not (out.is_cuda and T.is_cuda):
        return False
    if out.device != T.device or integrals.I2_eri.device != out.device:
        return False
    if out.dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        return False
    return T.dtype == out.dtype and integrals.I2_eri.dtype == out.dtype


if _HAVE_TRITON:

    @triton.jit
    def _same_spin_factor_masks_kernel(
        strings_ptr,
        bra_ptr,
        an0_ptr,
        an1_ptr,
        cr0_ptr,
        cr1_ptr,
        eri_ptr,
        factors_ptr,
        masks_ptr,
        N,
        S0: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        IS_ALPHA: tl.constexpr,
        COMPACT: tl.constexpr,
        N_LIMBS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Construct real Slater--Condon factors and spectator XOR masks per move.

        With sorted spatial endpoints i < j, a < b, moving-spin parity is
        popcount(s & (range(i,a) XOR range(j,b))) plus both lower-endpoint
        occupations and the disjoint-interval correction. This evaluates the
        determinant-order sign without constructing an interleaved determinant.
        See J. C. Slater, Phys. Rev. 34, 1293 (1929), doi:10.1103/PhysRev.34.1293.
        """
        move = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = move < N
        row = tl.load(bra_ptr + move, active, other=0).to(tl.int64)
        an0 = tl.load(an0_ptr + move, active, other=0).to(tl.int64)
        an1 = tl.load(an1_ptr + move, active, other=0).to(tl.int64)
        cr0 = tl.load(cr0_ptr + move, active, other=0).to(tl.int64)
        cr1 = tl.load(cr1_ptr + move, active, other=0).to(tl.int64)
        i, j = tl.minimum(an0, an1), tl.maximum(an0, an1)
        a, b = tl.minimum(cr0, cr1), tl.maximum(cr0, cr1)
        lo1, hi1 = tl.minimum(i, a) // 2, tl.maximum(i, a) // 2
        lo2, hi2 = tl.minimum(j, b) // 2, tl.maximum(j, b) // 2
        shift = 0 if IS_ALPHA else 1
        parity = tl.full((BLOCK,), 0, tl.int64)
        for limb in tl.static_range(N_LIMBS):
            mask = (
                _mask_below64(lo1 - 64 * limb)
                ^ _mask_below64(hi1 - 64 * limb)
                ^ _mask_below64(lo2 - 64 * limb)
                ^ _mask_below64(hi2 - 64 * limb)
            )
            word = tl.load(strings_ptr + row * N_LIMBS + limb, active, other=0).to(tl.uint64)
            parity += _popc64(word & mask.to(tl.uint64)).to(tl.int64)
            spectator_mask = (
                _mask_below64(lo1 + shift - 64 * limb)
                ^ _mask_below64(hi1 + shift - 64 * limb)
                ^ _mask_below64(lo2 + shift - 64 * limb)
                ^ _mask_below64(hi2 + shift - 64 * limb)
            )
            tl.store(masks_ptr + move * N_LIMBS + limb, spectator_mask, active)
        word1 = tl.load(strings_ptr + row * N_LIMBS + lo1 // 64, active, other=0).to(tl.uint64)
        word2 = tl.load(strings_ptr + row * N_LIMBS + lo2 // 64, active, other=0).to(tl.uint64)
        parity += ((word1 >> (lo1 & 63)) & 1).to(tl.int64)
        parity += ((word2 >> (lo2 & 63)) & 1).to(tl.int64)
        parity += ((a > j) | (b < i)).to(tl.int64)
        if COMPACT:
            direct_on = active & (((a ^ i) & 1) == 0) & (((b ^ j) & 1) == 0)
            exchange_on = active & (((a ^ j) & 1) == 0) & (((b ^ i) & 1) == 0)
            a, b, i, j = a // 2, b // 2, i // 2, j // 2
        else:
            direct_on, exchange_on = active, active
        direct = tl.load(eri_ptr + a * S0 + i * S1 + b * S2 + j * S3, direct_on, other=0.0)
        exchange = tl.load(eri_ptr + a * S0 + j * S1 + b * S2 + i * S3, exchange_on, other=0.0)
        sign = (1 - 2 * (parity & 1)).to(direct.dtype)
        tl.store(factors_ptr + move, sign * (direct - exchange), active)

    @triton.jit
    def _same_spin_plan_kernel(
        adets_ptr,
        bdets_ptr,
        off_ptr,
        ket_ptr,
        eij_ptr,
        masks_ptr,
        destinations_ptr,
        T_ptr,
        Wb_ptr,
        M_b,
        N,
        T_stride,
        ROW_START,
        ROWS,
        INDIRECT_ROWS: tl.constexpr,
        IS_ALPHA: tl.constexpr,
        N_LIMBS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Accumulate exact real doubles using compiled spectator parity masks."""
        out = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = out < N
        key = out // M_b if IS_ALPHA else out % ROWS
        destination = (
            tl.load(destinations_ptr + key, active, other=0)
            if INDIRECT_ROWS else ROW_START + key
        )
        ia = destination if IS_ALPHA else out // ROWS
        ib = out % M_b if IS_ALPHA else destination
        out = ia * M_b + ib
        spectator = ib if IS_ALPHA else ia
        sign_ptr = bdets_ptr if IS_ALPHA else adets_ptr
        lo = tl.load(off_ptr + key, active, other=0)
        hi = tl.load(off_ptr + key + 1, active, other=0)
        count = tl.where(active, hi - lo, 0)
        acc = tl.load(Wb_ptr + out, active, other=0.0)
        for j in range(tl.max(count)):
            on = active & (j < count)
            move = tl.where(on, lo + j, 0)
            parity = tl.full((BLOCK,), 0, tl.int64)
            for limb in tl.static_range(N_LIMBS):
                word = tl.load(sign_ptr + spectator * N_LIMBS + limb, active, other=0)
                mask = tl.load(masks_ptr + move * N_LIMBS + limb, on, other=0)
                # SWAR preserves unsigned input types; keep the sign arithmetic signed.
                parity += _popc64(word.to(tl.uint64) & mask.to(tl.uint64)).to(tl.int64)
            ket = tl.load(ket_ptr + move, on, other=0).to(tl.int64)
            address = ket * T_stride + ib if IS_ALPHA else ia * T_stride + ket
            value = tl.load(T_ptr + address, on, other=0.0)
            element = tl.load(eij_ptr + move, on, other=0.0)
            sign = (1 - 2 * (parity & 1)).to(acc.dtype)
            acc += element * sign * value
        tl.store(Wb_ptr + out, acc, active)

    @triton.jit
    def _same_spin_doubles_kernel(
        adets_ptr,
        bdets_ptr,
        off_ptr,
        to_ptr,
        cr0_ptr,
        cr1_ptr,
        an0_ptr,
        an1_ptr,
        eij_ptr,
        T_ptr,
        Wb_ptr,
        M_b,
        N,
        T_stride,
        IS_ALPHA: tl.constexpr,
        RANGE_OFF: tl.constexpr,
        IS_FP64: tl.constexpr,
        IS_COMPLEX: tl.constexpr,
        N_LIMBS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Accumulate one survivor slice, one lane per output.

        ``M_b`` is the output width; ``T_stride`` is the row width of the ``T``
        buffer, which differs from ``M_b`` for a β slab (the buffer holds only
        the source columns) and for an owner-computes α slice (the buffer holds
        the whole ket group). ``off_ptr`` holds the CSR offsets of the move
        table over destination positions. ``N_LIMBS`` sizes the per-string limb
        axis (``1`` for a 1-D string tensor). ``IS_FP64`` selects the
        ``float64`` accumulator; ``IS_COMPLEX`` reads ``eij``/``T``/``Wb`` as
        interleaved ``(re, im)`` real pairs and accumulates the pair
        arithmetic.
        """
        out = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        active = out < N
        ia = out // M_b
        ib = out % M_b

        if IS_ALPHA:
            key = ia  # walk the moves whose α-bra is this output row
            sign_ptr = bdets_ptr  # the β string carries the parity sign
            sign_rows = ib
        else:
            key = ib  # walk the moves whose β-bra is this output column
            sign_ptr = adets_ptr  # the α string carries the parity sign
            sign_rows = ia

        if N_LIMBS == 1:
            sign_str = tl.load(sign_ptr + sign_rows, mask=active, other=0)
        else:
            sign_str = sign_rows

        lo = tl.load(off_ptr + key, mask=active, other=0)
        hi = tl.load(off_ptr + key + 1, mask=active, other=0)
        cnt = tl.where(active, hi - lo, 0)
        max_c = tl.max(cnt)

        if IS_COMPLEX:
            # Complex operands arrive as interleaved (re, im) real pairs.
            out2 = out * 2
            acc_re = tl.load(Wb_ptr + out2, mask=active, other=0.0).to(tl.float64)
            acc_im = tl.load(Wb_ptr + out2 + 1, mask=active, other=0.0).to(tl.float64)
        else:
            acc = tl.load(Wb_ptr + out, mask=active, other=0.0)

        for jj in range(0, max_c):
            on = active & (jj < cnt)
            idx = tl.where(on, lo + jj, 0)
            ket = tl.load(to_ptr + idx, mask=on, other=0).to(tl.int64)
            cr0 = tl.load(cr0_ptr + idx, mask=on, other=0).to(tl.int64)
            cr1 = tl.load(cr1_ptr + idx, mask=on, other=0).to(tl.int64)
            an0 = tl.load(an0_ptr + idx, mask=on, other=0).to(tl.int64)
            an1 = tl.load(an1_ptr + idx, mask=on, other=0).to(tl.int64)
            if IS_COMPLEX:
                # idx is a complex-element offset into the (re, im) view.
                idx2 = idx.to(tl.int64) * 2
                e_re = tl.load(eij_ptr + idx2, mask=on, other=0.0).to(tl.float64)
                e_im = tl.load(eij_ptr + idx2 + 1, mask=on, other=0.0).to(tl.float64)
            else:
                eij = tl.load(eij_ptr + idx, mask=on, other=0.0)

            # Spectator parity over the two orbital ranges of the move.
            i_lo = tl.minimum(an0, an1) // 2
            j_hi = tl.maximum(an0, an1) // 2
            a_lo = tl.minimum(cr0, cr1) // 2
            b_hi = tl.maximum(cr0, cr1) // 2
            r1_lo = tl.minimum(i_lo, a_lo) + RANGE_OFF
            r1_hi = tl.maximum(i_lo, a_lo) + RANGE_OFF
            r2_lo = tl.minimum(j_hi, b_hi) + RANGE_OFF
            r2_hi = tl.maximum(j_hi, b_hi) + RANGE_OFF
            pop = _string_range_popcount(
                sign_str, sign_ptr, sign_rows, r1_lo, r1_hi, active, N_LIMBS
            ) + _string_range_popcount(sign_str, sign_ptr, sign_rows, r2_lo, r2_hi, active, N_LIMBS)
            if IS_FP64:
                sgn = (1 - 2 * (pop & 1)).to(tl.float64)
            else:
                sgn = (1 - 2 * (pop & 1)).to(tl.float32)

            if IS_COMPLEX:
                if IS_ALPHA:
                    t2 = (ket * T_stride + ib) * 2
                else:
                    t2 = (ia * T_stride + ket) * 2
                t_re = tl.load(T_ptr + t2, mask=on, other=0.0).to(tl.float64)
                t_im = tl.load(T_ptr + t2 + 1, mask=on, other=0.0).to(tl.float64)
                acc_re += tl.where(on, sgn * (e_re * t_re - e_im * t_im), 0.0)
                acc_im += tl.where(on, sgn * (e_re * t_im + e_im * t_re), 0.0)
            else:
                if IS_ALPHA:
                    t_val = tl.load(T_ptr + ket * T_stride + ib, mask=on, other=0.0)
                else:
                    t_val = tl.load(T_ptr + ia * T_stride + ket, mask=on, other=0.0)
                acc += tl.where(on, eij * sgn * t_val, 0.0)

        if IS_COMPLEX:
            tl.store(Wb_ptr + out2, acc_re.to(Wb_ptr.dtype.element_ty), mask=active)
            tl.store(Wb_ptr + out2 + 1, acc_im.to(Wb_ptr.dtype.element_ty), mask=active)
        else:
            tl.store(Wb_ptr + out, acc, mask=active)


def _launch_same_spin_doubles(
    adets: Tensor,
    bdets: Tensor,
    offsets: Tensor,
    ket: Tensor,
    cr0: Tensor,
    cr1: Tensor,
    an0: Tensor,
    an1: Tensor,
    eij: Tensor,
    T: Tensor,
    out: Tensor,
    M_b: int,
    N: int,
    T_stride: int,
    *,
    is_alpha: bool,
    n_limbs: int,
    BLOCK: int,
) -> None:
    """Launch the same-spin doubles kernel on explicit tables.

    ``eij`` is the host-side integral times same-spin-sign factor,
    ``IS_ALPHA`` / ``RANGE_OFF`` are the kernel's constexpr selectors (α:
    ``1`` / ``0``, β: ``0`` / ``1``), and ``N`` is the number of outputs this
    launch owns. A complex ``eij``/``T``/``out`` triple is launched through
    its interleaved real views with ``IS_COMPLEX`` set; any mix of complex and
    real operands is rejected because the single flag governs every load and
    store. ``IS_FP64`` selects the ``float64`` accumulator --- always on for
    complex, whose real parts are upcast before the pair arithmetic.
    """
    is_complex, (eij_arg, T_arg, out_arg) = _kernel_complex_args(eij, T, out)
    grid = (triton.cdiv(N, int(BLOCK)),)
    _same_spin_doubles_kernel[grid](
        adets,
        bdets,
        offsets,
        ket,
        cr0,
        cr1,
        an0,
        an1,
        eij_arg,
        T_arg,
        out_arg,
        M_b,
        N,
        T_stride,
        IS_ALPHA=1 if is_alpha else 0,
        RANGE_OFF=0 if is_alpha else 1,
        IS_FP64=1 if (is_complex or out.dtype == torch.float64) else 0,
        IS_COMPLEX=1 if is_complex else 0,
        N_LIMBS=n_limbs,
        BLOCK=int(BLOCK),
    )


def _move_element_factor(
    bra: Tensor,
    an0: Tensor,
    an1: Tensor,
    cr0: Tensor,
    cr1: Tensor,
    strings: Tensor,
    n_orb: int,
    integrals: TorchIntegrals,
    *,
    is_alpha: bool,
) -> Tensor:
    """Integral times same-spin-sign factor for every move of one slice.

    This is the expression the batched same-spin doubles product kernels
    evaluate (``two_excite_batch`` on the bra determinant with the move's
    annihilation and creation orbitals), specialised to the kernel's
    spectator-parity split. The bra determinant is built from the bra string
    of the destination position, so the sign factor is exact for both the
    full-vector and the inverse (owner-computes) enumeration directions.
    """
    bra_strings = strings[bra]
    zero = torch.zeros_like(bra_strings)
    if is_alpha:
        bra_det = det_from_alpha_beta_batch(bra_strings, zero, n_orb)
    else:
        bra_det = det_from_alpha_beta_batch(zero, bra_strings, n_orb)
    return two_excite_batch(bra_det, None, an0, an1, cr0, cr1, integrals.I2_eri)


def _build_fused_factor_masks(
    bra: Tensor,
    an0: Tensor,
    an1: Tensor,
    cr0: Tensor,
    cr1: Tensor,
    strings: Tensor,
    integrals: TorchIntegrals,
    *,
    is_alpha: bool,
) -> tuple[Tensor, Tensor]:
    """Allocate only the factor/mask outputs of one bounded construction chunk.

    Read compact spatial or dense spin-orbital ERIs directly with their actual
    strides. No determinant interleaving, ERI expansion or per-orbital tensors
    are materialised. The caller bounds chunk length and releases these outputs
    before constructing the next chunk.
    """
    if not _HAVE_TRITON:
        raise RuntimeError("Fused GDB plan construction requires Triton")
    if integrals.I2_eri.dtype not in (torch.float32, torch.float64):
        raise ValueError("Fused GDB plan construction requires real fp32/fp64 integrals")
    eri = getattr(integrals.I2_eri, "_spatial", integrals.I2_eri)
    n_limbs = 1 if strings.ndim == 1 else strings.shape[1]
    factors = torch.empty(bra.numel(), dtype=eri.dtype, device=eri.device)
    masks = torch.empty((bra.numel(), n_limbs), dtype=torch.int64, device=eri.device)
    if bra.numel():
        _same_spin_factor_masks_kernel[(triton.cdiv(bra.numel(), _BLOCK),)](
            strings,
            bra,
            an0,
            an1,
            cr0,
            cr1,
            eri,
            factors,
            masks,
            bra.numel(),
            *eri.stride(),
            IS_ALPHA=is_alpha,
            COMPACT=bool(integrals.eri_compact),
            N_LIMBS=n_limbs,
            BLOCK=_BLOCK,
        )
    return factors, masks


def apply_same_spin_doubles(
    out: Tensor,
    T: Tensor,
    adets: Tensor,
    bdets: Tensor,
    n_orb: int,
    integrals: TorchIntegrals,
    *,
    bra: Tensor,
    ket: Tensor,
    cr0: Tensor,
    cr1: Tensor,
    an0: Tensor,
    an1: Tensor,
    M_a: int,
    M_b: int,
    is_alpha: bool,
    T_stride: int,
    bra_sorted: bool = True,
    BLOCK: int = _BLOCK,
    plan_cache: _TransitionPlanCache | None = None,
) -> None:
    """Add one same-spin doubles survivor slice with the Triton kernel.

    The output block is ``(M_a, M_b)`` row-major; ``bra`` holds each move's
    destination position --- a row for α doubles, a column for β doubles ---
    and ``ket`` holds its source position (a ket row for α, a ket column for
    β). ``T`` is the input buffer with row width ``T_stride``: an α move reads
    ``T[ket_row, column]`` and a β move reads ``T[row, ket_column]``. The
    spectator-string parity is evaluated on ``bdets`` (α doubles) or ``adets``
    (β doubles). The inverse (owner-computes) enumerators emit moves grouped
    by destination position, so ``bra`` is already non-decreasing there;
    ``bra_sorted=False`` stable-sorts the slice first, which the forward
    full-vector enumerators need because they emit moves grouped by source
    position.

    Args:
        out: ``(M_a * M_b,)`` output block, accumulated in place. May be
            complex.
        T: input buffer, 1-D row-major with width ``T_stride``. May be
            complex.
        adets: α strings of the output rows, ``(M_a,)`` or ``(M_a, n_limbs)``.
        bdets: β strings of the output columns, ``(M_b,)`` or ``(M_b, n_limbs)``.
        n_orb: spatial orbital count.
        integrals: integral bundle on ``out``'s device.
        bra: ``(m,)`` destination positions.
        ket: ``(m,)`` source positions along the moving spin's axis.
        cr0, cr1, an0, an1: ``(m,)`` creation and annihilation spin-orbital
            indices of each move.
        M_a, M_b: output block dimensions.
        is_alpha: ``True`` for an α-doubles move (β spectator), ``False``
            for β doubles.
        T_stride: row width of ``T``.
        bra_sorted: whether ``bra`` is already non-decreasing.
        BLOCK: outputs per Triton program.
        plan_cache: opt-in CPU cache of compiled real transition plans. Only
            the active plan is uploaded. Cold factor/mask construction is
            chunked and can use the fused Triton builder. Move enumeration
            retains its original GPU workspace requirements. A zero CPU budget
            with fused construction builds and consumes temporary GPU batches
            without CPU storage or plan transfers.

    Raises:
        RuntimeError: Triton is unavailable, the tensors are not on one CUDA
            device, or the arithmetic dtype is not a shared
            ``float32``/``float64``/``complex64``/``complex128``.
        ValueError: the spectator string tensors do not share one limb layout.
    """
    if not same_spin_doubles_available(out, T, integrals):
        raise RuntimeError(
            "same-spin Triton matvec requires Triton, one CUDA device, and one "
            "float32/float64/complex64/complex128 dtype shared by out/T/ERI; "
            f"got out={out.dtype} on {out.device}, T={T.dtype} on {T.device}, "
            f"ERI={integrals.I2_eri.dtype} on {integrals.I2_eri.device}"
        )
    if int(bra.numel()) == 0:
        return

    device = out.device
    bra = bra.to(device=device, dtype=torch.int64).contiguous()
    ket = ket.to(device=device, dtype=torch.int64).contiguous()
    cr0 = cr0.to(device=device, dtype=torch.int64).contiguous()
    cr1 = cr1.to(device=device, dtype=torch.int64).contiguous()
    an0 = an0.to(device=device, dtype=torch.int64).contiguous()
    an1 = an1.to(device=device, dtype=torch.int64).contiguous()
    adets = adets.contiguous()
    bdets = bdets.contiguous()
    n_limbs = _string_n_limbs(adets, bdets)
    n_dest = int(M_a) if is_alpha else int(M_b)
    n_outputs = int(M_a) * int(M_b)
    if n_outputs == 0:
        return
    if plan_cache is not None and out.is_complex():
        raise ValueError("transition plan caching supports real fp32/fp64 tensors only")
    transient = (
        plan_cache is not None and plan_cache.fused_plan_construction
        and plan_cache.controller is None and plan_cache.budget_bytes == 0
    )
    plan_key = None
    if (
        plan_cache is not None and not transient
        and plan_cache.gpu_budget_bytes >= 16 + 8 + out.element_size() + 8 * n_limbs
    ):
        nbytes = 8 * (n_dest + 1) + bra.numel() * (8 + out.element_size() + 8 * n_limbs)
        eri = getattr(integrals.I2_eri, "_spatial", integrals.I2_eri)
        key = plan_cache.key(
            (bra, ket, cr0, cr1, an0, an1),
            adets if is_alpha else bdets,
            eri,
            n_orb=int(n_orb),
            is_alpha=is_alpha,
            n_dest=n_dest,
        )
        plan_cache.demand[key] = nbytes
        plan = plan_cache.get(key)
        if plan is not None:
            _apply_cpu_transition_plan(
                plan_cache,
                plan,
                adets,
                bdets,
                T.contiguous(),
                out,
                int(M_b),
                n_outputs,
                int(T_stride),
                is_alpha,
                n_limbs,
                BLOCK,
            )
            return
        if plan_cache.can_store(nbytes):
            plan_key = key
        else:
            plan_cache.skipped += 1
    elif plan_cache is not None and not transient:
        plan_cache.skipped += 1

    if not bra_sorted:
        order = torch.argsort(bra, stable=True)
        bra = bra[order]
        ket = ket[order]
        cr0 = cr0[order]
        cr1 = cr1[order]
        an0 = an0[order]
        an1 = an1[order]

    if transient:
        _apply_transient_transition_plans(
            plan_cache, bra, ket, an0, an1, cr0, cr1, adets, bdets,
            T.contiguous(), out, integrals, int(M_b), n_outputs, int(T_stride),
            is_alpha, n_limbs, BLOCK,
        )
        return

    counts = torch.bincount(bra, minlength=n_dest)
    offsets = torch.empty(int(counts.numel()) + 1, dtype=torch.int64, device=device)
    offsets[0] = 0
    torch.cumsum(counts, 0, out=offsets[1:])

    T = T.contiguous()
    if plan_key is not None:
        cpu_offsets, cpu_ket = offsets.cpu(), ket.to("cpu", copy=True)
        cpu_eij = torch.empty(ket.numel(), dtype=out.dtype)
        cpu_masks = torch.empty((ket.numel(), n_limbs), dtype=torch.int64)
        # Keep the same move batch size for both builders: fusion removes the
        # determinant/per-orbital temporaries without increasing moves in flight.
        per_move = out.element_size() + 8 * n_limbs
        chunk = max(1, plan_cache.gpu_budget_bytes // (640 * n_limbs))
        for start in range(0, ket.numel(), chunk):
            stop = min(start + chunk, ket.numel())
            if plan_cache.fused_plan_construction:
                factors, masks = _build_fused_factor_masks(
                    bra[start:stop],
                    an0[start:stop],
                    an1[start:stop],
                    cr0[start:stop],
                    cr1[start:stop],
                    adets if is_alpha else bdets,
                    integrals,
                    is_alpha=is_alpha,
                )
                cpu_eij[start:stop].copy_(factors)
                cpu_masks[start:stop].copy_(masks)
                plan_cache.fused_construction_chunks += 1
                plan_cache.fused_construction_moves += stop - start
                plan_cache.peak_construction_bytes = max(
                    plan_cache.peak_construction_bytes, (stop - start) * per_move
                )
                del factors, masks
                continue
            cpu_eij[start:stop].copy_(
                _move_element_factor(
                    bra[start:stop],
                    an0[start:stop],
                    an1[start:stop],
                    cr0[start:stop],
                    cr1[start:stop],
                    adets if is_alpha else bdets,
                    int(n_orb),
                    integrals,
                    is_alpha=is_alpha,
                )
            )
            cpu_masks[start:stop].copy_(
                _xor_parity_masks(
                    cr0[start:stop],
                    cr1[start:stop],
                    an0[start:stop],
                    an1[start:stop],
                    n_limbs,
                    is_alpha,
                )
            )
        plan = (cpu_offsets, cpu_ket, cpu_eij, cpu_masks)
        plan_cache.store(plan_key, plan, owned_cpu=True)
        _apply_cpu_transition_plan(
            plan_cache,
            plan,
            adets,
            bdets,
            T,
            out,
            int(M_b),
            n_outputs,
            int(T_stride),
            is_alpha,
            n_limbs,
            BLOCK,
        )
        return
    eij = _move_element_factor(
        bra,
        an0,
        an1,
        cr0,
        cr1,
        adets if is_alpha else bdets,
        int(n_orb),
        integrals,
        is_alpha=is_alpha,
    ).contiguous()
    _launch_same_spin_doubles(
        adets,
        bdets,
        offsets,
        ket,
        cr0,
        cr1,
        an0,
        an1,
        eij,
        T,
        out,
        int(M_b),
        n_outputs,
        int(T_stride),
        is_alpha=is_alpha,
        n_limbs=n_limbs,
        BLOCK=BLOCK,
    )


def _launch_transition_plan(
    plan: tuple[Tensor, Tensor, Tensor, Tensor],
    adets: Tensor,
    bdets: Tensor,
    T: Tensor,
    out: Tensor,
    M_b: int,
    N: int,
    T_stride: int,
    is_alpha: bool,
    n_limbs: int,
    BLOCK: int,
    row_start: int = 0,
    destinations: Tensor | None = None,
) -> None:
    """Launch one real plan with no persistent GPU cache or output retention."""
    offsets, ket, eij, masks = plan
    rows = offsets.numel() - 1
    outputs = rows * M_b if is_alpha else (N // M_b) * rows
    _same_spin_plan_kernel[(triton.cdiv(outputs, int(BLOCK)),)](
        adets,
        bdets,
        offsets,
        ket,
        eij,
        masks,
        offsets if destinations is None else destinations,
        T,
        out,
        M_b,
        outputs,
        T_stride,
        row_start,
        rows,
        INDIRECT_ROWS=destinations is not None,
        IS_ALPHA=is_alpha,
        N_LIMBS=n_limbs,
        BLOCK=int(BLOCK),
    )


def _apply_transient_transition_plans(
    state: _TransitionPlanCache,
    bra: Tensor,
    ket: Tensor,
    an0: Tensor,
    an1: Tensor,
    cr0: Tensor,
    cr1: Tensor,
    adets: Tensor,
    bdets: Tensor,
    T: Tensor,
    out: Tensor,
    integrals: TorchIntegrals,
    M_b: int,
    N: int,
    T_stride: int,
    is_alpha: bool,
    n_limbs: int,
    BLOCK: int,
) -> None:
    """Build and consume bounded GPU batches, including sparse and split destination rows.

    Sorted moves use a compact row map so empty destination rows require no
    workspace or output lanes. Chunks accumulate in order on the caller's CUDA
    stream, including when one destination spans chunks. No plan tensors are
    copied to CPU. The cap covers factors, masks, row IDs, counts and offsets;
    input move tables and library scratch allocations are separate.
    """
    per_move = out.element_size() + 8 * n_limbs + 24
    capacity = (state.gpu_budget_bytes - 8) // per_move
    if capacity < 1:
        raise ValueError("GPU workspace cannot fit one fused move and its row metadata")
    for start in range(0, bra.numel(), capacity):
        stop = min(start + capacity, bra.numel())
        destinations, counts = torch.unique_consecutive(bra[start:stop], return_counts=True)
        offsets = torch.empty(counts.numel() + 1, dtype=torch.int64, device=out.device)
        offsets[0] = 0
        torch.cumsum(counts, 0, out=offsets[1:])
        factors, masks = _build_fused_factor_masks(
            bra[start:stop], an0[start:stop], an1[start:stop], cr0[start:stop],
            cr1[start:stop], adets if is_alpha else bdets, integrals, is_alpha=is_alpha,
        )
        tensors = (destinations, counts, offsets, factors, masks)
        state.peak_construction_bytes = max(
            state.peak_construction_bytes, sum(t.numel() * t.element_size() for t in tensors)
        )
        state.fused_construction_chunks += 1
        state.fused_construction_moves += stop - start
        _launch_transition_plan(
            (offsets, ket[start:stop], factors, masks), adets, bdets, T, out,
            M_b, N, T_stride, is_alpha, n_limbs, BLOCK, destinations=destinations,
        )
        del tensors, destinations, counts, offsets, factors, masks


def _apply_cpu_transition_plan(
    cache: _TransitionPlanCache,
    plan: tuple[Tensor, Tensor, Tensor, Tensor],
    adets: Tensor,
    bdets: Tensor,
    T: Tensor,
    out: Tensor,
    M_b: int,
    N: int,
    T_stride: int,
    is_alpha: bool,
    n_limbs: int,
    BLOCK: int,
) -> None:
    """Release each active GPU plan before allocating the next chunk."""
    for row, chunk in cache.chunks(plan):
        gpu = cache.upload(chunk, out.device)
        _launch_transition_plan(
            gpu, adets, bdets, T, out, M_b, N, T_stride, is_alpha, n_limbs, BLOCK, row_start=row
        )
        del gpu
