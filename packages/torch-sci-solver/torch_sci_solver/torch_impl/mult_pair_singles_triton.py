"""Fuse real block singles into output-owned occupied-orbital contractions."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import inspect
from collections.abc import Callable

import torch
import triton
import triton.language as tl

from torch_sci_solver.torch_impl.mult_triton import _mask_below64, _popc64


@triton.jit
def pair_range(
    lo: tl.tensor,
    hi: tl.tensor,
    ap: tl.tensor,
    ar: tl.tensor,
    bp: tl.tensor,
    br: tl.tensor,
    active: tl.tensor,
    limbs: tl.constexpr,
) -> tl.tensor:
    """Count the interleaved interval and its first occupation without signed overflow."""
    parity = tl.full((16,), 0, tl.int64)
    for k in tl.static_range(limbs):
        a = tl.load(ap + ar * limbs + k, active, other=0)
        b = tl.load(bp + br * limbs + k, active, other=0)
        am = _mask_below64((hi + 1) // 2 - 64 * k) ^ _mask_below64((lo + 1) // 2 - 64 * k)
        bm = _mask_below64(hi // 2 - 64 * k) ^ _mask_below64(lo // 2 - 64 * k)
        parity += _popc64(a.to(tl.uint64) & am.to(tl.uint64)).to(tl.int64)
        parity += _popc64(b.to(tl.uint64) & bm.to(tl.uint64)).to(tl.int64)
    first = lo // 2
    a = tl.load(ap + ar * limbs + first // 64, active, other=0).to(tl.uint64)
    b = tl.load(bp + br * limbs + first // 64, active, other=0).to(tl.uint64)
    return parity + tl.where((lo & 1) == 0, (a >> (first & 63)) & 1, (b >> (first & 63)) & 1).to(
        tl.int64
    )


@triton.jit
def _block_singles_kernel(
    A: tl.tensor,
    B: tl.tensor,
    Off: tl.tensor,
    Ket: tl.tensor,
    Cr: tl.tensor,
    An: tl.tensor,
    H1: tl.tensor,
    ERI: tl.tensor,
    H0: tl.tensor,
    H1_stride: tl.tensor,
    E0: tl.tensor,
    E1: tl.tensor,
    E2: tl.tensor,
    E3: tl.tensor,
    X: tl.tensor,
    Y: tl.tensor,
    width: tl.tensor,
    stride: tl.tensor,
    norb: tl.tensor,
    n: tl.tensor,
    ALPHA: tl.constexpr,
    LIMBS: tl.constexpr,
    COMPACT: tl.constexpr,
    SPECTATORS: tl.constexpr = 16,
    ORBITALS: tl.constexpr = 64,
) -> None:
    """Own each output and cooperatively sum occupied orbitals without global temporaries."""
    key = tl.program_id(0).to(tl.int64)
    spec = tl.program_id(1).to(tl.int64) * SPECTATORS + tl.arange(0, SPECTATORS)
    output = key * width + spec if ALPHA else spec * width + key
    valid = (spec < (width if ALPHA else tl.cdiv(n, width))) & (output < n)
    keys = tl.full((SPECTATORS,), key, tl.int64)
    ar, br = (keys, spec) if ALPHA else (spec, keys)
    lo, hi = tl.load(Off + key), tl.load(Off + key + 1)
    acc = tl.load(Y + output, valid, other=0).to(tl.float64)
    jlane = tl.arange(0, ORBITALS).to(tl.int64)
    for move in range(lo, hi):
        cr, an = tl.load(Cr + move).to(tl.int64), tl.load(An + move).to(tl.int64)
        ket = tl.load(Ket + move).to(tl.int64)
        p = pair_range(tl.minimum(cr, an), tl.maximum(cr, an), A, ar, B, br, valid, LIMBS)
        element = tl.full((SPECTATORS,), 0, tl.float64)
        for start in range(0, 2 * norb, ORBITALS):
            j = start + jlane
            on = valid[:, None] & (j[None, :] < 2 * norb)
            a = tl.load(A + ar[:, None] * LIMBS + (j[None, :] // 2) // 64, on, other=0).to(
                tl.uint64
            )
            b = tl.load(B + br[:, None] * LIMBS + (j[None, :] // 2) // 64, on, other=0).to(
                tl.uint64
            )
            occ = tl.where(
                (j[None, :] & 1) == 0,
                (a >> ((j[None, :] // 2) & 63)) & 1,
                (b >> ((j[None, :] // 2) & 63)) & 1,
            )
            if COMPACT:
                c, i, q = cr // 2, an // 2, j // 2
                d = c * E0 + i * E1 + q * E2 + q * E3
                ex = c * E0 + q * E1 + q * E2 + i * E3
                dm = on & (((cr ^ an) & 1) == 0)
                em = on & (((cr ^ j[None, :]) & 1) == 0) & (((an ^ j[None, :]) & 1) == 0)
            else:
                d = cr * E0 + an * E1 + j * E2 + j * E3
                ex = cr * E0 + j * E1 + j * E2 + an * E3
                dm, em = on, on
            direct = tl.load(ERI + d[None, :], dm, other=0).to(tl.float64)
            exchange = tl.load(ERI + ex[None, :], em, other=0).to(tl.float64)
            element += tl.sum((direct - exchange) * occ.to(tl.float64), axis=1)
        element += tl.load(H1 + cr * H0 + an * H1_stride).to(tl.float64)
        address = ket * stride + spec if ALPHA else spec * stride + ket
        value = tl.load(X + address, valid, other=0).to(tl.float64)
        acc += element * (1 - 2 * (p & 1)).to(tl.float64) * value
    tl.store(Y + output, acc.to(Y.dtype.element_ty), valid)


def apply_singles(original: Callable, alpha: bool, *args: object, **kwargs: object) -> None:
    """Retain caller-specific strides and source vectors while replacing only real arithmetic."""
    bound = inspect.signature(original).bind(*args, **kwargs)
    bound.apply_defaults()
    p = bound.arguments
    y, x = p["Wb"], p["T"]
    if y.dtype not in (torch.float32, torch.float64) or not y.is_cuda:
        raise ValueError("Fused GDB singles require real fp32/fp64 CUDA tensors")
    bra = p["bra_alpha_per_exc" if alpha else "bra_beta_per_exc"]
    if not bra.numel() or not y.numel():
        return
    ket = p["ket_alpha_per_exc" if alpha else "ket_beta_per_exc"]
    order = torch.argsort(bra, stable=True)
    bra = bra[order].to(torch.int64)
    ket, cr, an = (v[order].to(torch.int64).contiguous() for v in (ket, p["cr"], p["an"]))
    nkeys = p["M_a"] if alpha else p["M_b"]
    off = torch.cat((bra.new_zeros(1), torch.bincount(bra, minlength=nkeys).cumsum(0)))
    a, b = p["adets_t"].contiguous(), p["bdets_t"].contiguous()
    limbs = 1 if a.ndim == 1 else a.shape[1]
    if (1 if b.ndim == 1 else b.shape[1]) != limbs:
        raise ValueError("Alpha and beta string limb counts differ")
    if alpha and p.get("T_full") is not None:
        x = p["T_full"]
    stride = p.get("T_stride") or p["M_b"]
    ints = p["integrals"]
    eri = getattr(ints.I2_eri, "_spatial", ints.I2_eri)
    nspec = p["M_b"] if alpha else p["M_a"]
    _block_singles_kernel[(nkeys, triton.cdiv(nspec, 16))](
        a,
        b,
        off,
        ket,
        cr,
        an,
        ints.I1,
        eri,
        *ints.I1.stride(),
        *eri.stride(),
        x,
        y,
        p["M_b"],
        stride,
        p["n_orb"],
        y.numel(),
        ALPHA=alpha,
        LIMBS=limbs,
        COMPACT=bool(ints.eri_compact),
    )
