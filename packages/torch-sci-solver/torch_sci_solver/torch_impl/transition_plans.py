"""Bound exact same-spin transition plans in CPU RAM for repeated GDB matvecs."""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import hashlib
import weakref
from collections.abc import Iterator

import torch
from torch import Tensor

from torch_sci_solver.torch_impl.host_memory import HostCacheBudget

_DEFAULT_GPU_BYTES = 16 << 20
_Plan = tuple[Tensor, Tensor, Tensor, Tensor]


def _make_transition_cache(
    budget_bytes: int | str | None,
    gpu_budget_bytes: int | str | None,
    *,
    triton_matvec: bool,
    dtype: torch.dtype,
    fused_plan_construction: bool = False,
) -> _TransitionPlanCache | None:
    """Create CPU cache or transient GPU-plan state only for explicit kernel opt-ins."""
    cpu_bytes = 1 if budget_bytes == "auto" else (0 if budget_bytes is None else int(budget_bytes))
    if not isinstance(fused_plan_construction, bool):
        raise ValueError("fused_plan_construction must be a bool")
    if cpu_bytes < 0:
        raise ValueError("transition_cache_bytes must be >= 0 or None")
    if gpu_budget_bytes is not None and (
        (cpu_bytes == 0 and not fused_plan_construction) or int(gpu_budget_bytes) <= 0
    ):
        raise ValueError("transition_workspace_bytes requires caching or fused construction")
    if cpu_bytes == 0 and not fused_plan_construction:
        return None
    if not triton_matvec or dtype not in (torch.float32, torch.float64):
        raise ValueError("transition caching requires the real fp32/fp64 Triton block matvec")
    return _TransitionPlanCache(
        budget_bytes if budget_bytes == "auto" else cpu_bytes,
        _DEFAULT_GPU_BYTES if gpu_budget_bytes is None else int(gpu_budget_bytes),
        fused_plan_construction=fused_plan_construction,
    )


class _TransitionPlanCache:
    """Retain CPU CSR indices, exact factors and XOR parity masks under byte caps.

    A zero CPU budget with fused construction enabled retains only execution
    counters: plans are built and consumed on GPU without hashing or CPU copies.
    Entries belong to one fixed-basis operator. Content hashes validate moving
    strings and excitation tables; replacing or modifying the underlying ERI
    clears the cache. Input vectors, output vectors and GPU tensors are never
    retained. Admission preserves entries that fit rather than evicting a
    cyclic working set on every matvec. The GPU cap limits one uploaded plan,
    not enumeration, construction or total solver memory.
    """

    def __init__(
        self,
        budget_bytes: int | str,
        gpu_budget_bytes: int = _DEFAULT_GPU_BYTES,
        *,
        fused_plan_construction: bool = False,
    ) -> None:
        """Configure independent CPU residency and active GPU plan limits."""
        if (budget_bytes != "auto" and int(budget_bytes) < 0) or int(gpu_budget_bytes) <= 0:
            raise ValueError("transition cache bytes must be >= 0 and GPU bytes must be > 0")
        self.budget_bytes = 0 if budget_bytes == "auto" else int(budget_bytes)
        self.controller = HostCacheBudget() if budget_bytes == "auto" else None
        self.demand: dict[bytes, int] = {}
        self.peak_bytes = self.peak_upload_bytes = self.evictions = 0
        self.gpu_budget_bytes = int(gpu_budget_bytes)
        self.fused_plan_construction = fused_plan_construction
        self.fused_construction_chunks = self.fused_construction_moves = 0
        self.peak_construction_bytes = 0
        self.entries: dict[bytes, _Plan] = {}
        self.used_bytes = 0
        self.hits = self.misses = self.skipped = self.invalidations = 0
        self.uploaded_bytes = 0
        self._eri: weakref.ReferenceType[Tensor] | None = None
        self._eri_version: int | None = None

    def key(
        self,
        tables: tuple[Tensor, ...],
        strings: Tensor,
        eri: Tensor,
        *,
        n_orb: int,
        is_alpha: bool,
        n_dest: int,
    ) -> bytes:
        """Validate integral lifetime and hash the vector-independent plan inputs."""
        version = eri._version
        if self._eri is not None and (self._eri() is not eri or self._eri_version != version):
            self.entries.clear()
            self.used_bytes = 0
            self.invalidations += 1
        self._eri = weakref.ref(eri)
        self._eri_version = version
        digest = hashlib.sha256(str((n_orb, is_alpha, n_dest, eri.dtype, eri.device)).encode())
        for value in (*tables, strings):
            cpu = value.detach().to(device="cpu").contiguous()
            digest.update(str((cpu.shape, cpu.dtype)).encode())
            digest.update(cpu.numpy().tobytes())
        return digest.digest()

    def get(self, key: bytes) -> _Plan | None:
        """Return a resident CPU plan and count actual lookups."""
        plan = self.entries.get(key)
        if plan is None:
            self.misses += 1
        else:
            self.hits += 1
        return plan

    def can_store(self, nbytes: int) -> bool:
        """Decline oversized plans before copying tensors into CPU cache storage."""
        return self.used_bytes + nbytes <= self.budget_bytes and (
            self.controller is None or self.controller.can_admit(nbytes)
        )

    def store(self, key: bytes, plan: _Plan, *, owned_cpu: bool = False) -> None:
        """Retain independent CPU copies when both byte budgets permit admission."""
        nbytes = sum(t.numel() * t.element_size() for t in plan)
        if key in self.entries:
            return
        if self.used_bytes + nbytes > self.budget_bytes or (
            not owned_cpu and not self.can_store(nbytes)
        ):
            self.skipped += 1
            return
        if owned_cpu and any(t.device.type != "cpu" for t in plan):
            raise ValueError("owned_cpu requires independent CPU tensors")
        offsets, ket, elements, masks = (
            t if owned_cpu else t.detach().to(device="cpu", copy=True) for t in plan
        )
        self.entries[key] = offsets, ket, elements, masks
        self.used_bytes += nbytes
        self.peak_bytes = max(self.peak_bytes, self.used_bytes)

    def upload(self, plan: _Plan, device: torch.device) -> _Plan:
        """Upload only one active plan, leaving cached payloads in CPU memory."""
        nbytes = sum(t.numel() * t.element_size() for t in plan)
        if nbytes > self.gpu_budget_bytes:
            raise ValueError("transition plan exceeds the active GPU byte budget")
        self.uploaded_bytes += nbytes
        self.peak_upload_bytes = max(self.peak_upload_bytes, nbytes)
        offsets, ket, elements, masks = (t.to(device=device) for t in plan)
        return offsets, ket, elements, masks

    def refresh(self, group: torch.distributed.ProcessGroup | None = None) -> None:
        """Grow or shrink an automatic pool once per collectively called matvec."""
        if self.controller is None:
            return
        self.budget_bytes = self.controller.allowance(
            self.used_bytes, sum(self.demand.values()), group
        )
        while self.entries and self.used_bytes > self.budget_bytes:
            plan = self.entries.pop(next(reversed(self.entries)))
            self.used_bytes -= sum(t.numel() * t.element_size() for t in plan)
            self.evictions += 1

    def chunks(self, plan: _Plan) -> Iterator[tuple[int, _Plan]]:
        """Partition CPU CSR by destination rows, splitting even a single oversized row.

        Offsets are rebased per chunk. Ket indices keep their original source
        layout. Chunks apply sequentially to the same output without atomics.
        No uploaded chunk exceeds gpu_budget_bytes, including its CSR offsets.
        """
        offsets, ket, elements, masks = plan
        if any(t.device.type != "cpu" for t in plan):
            raise ValueError("Chunking requires a CPU plan")
        per_move = (
            ket.element_size() + elements.element_size() + masks.shape[1] * masks.element_size()
        )
        capacity = (self.gpu_budget_bytes - 16) // per_move
        if capacity < 1:
            raise ValueError("GPU workspace cannot fit one move and two offsets")
        row, rows = 0, offsets.numel() - 1
        while row < rows:
            first, last = int(offsets[row]), int(offsets[row + 1])
            if last - first > capacity:
                for start in range(first, last, capacity):
                    stop = min(start + capacity, last)
                    yield (
                        row,
                        (
                            offsets.new_tensor([0, stop - start]),
                            ket[start:stop],
                            elements[start:stop],
                            masks[start:stop],
                        ),
                    )
                row += 1
                continue
            lo, hi = row + 1, min(rows, row + (self.gpu_budget_bytes - 8) // 8)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                size = 8 * (mid - row + 1) + (int(offsets[mid]) - first) * per_move
                if size <= self.gpu_budget_bytes:
                    lo = mid
                else:
                    hi = mid - 1
            stop = int(offsets[lo])
            yield (
                row,
                (
                    offsets[row : lo + 1] - first,
                    ket[first:stop],
                    elements[first:stop],
                    masks[first:stop],
                ),
            )
            row = lo

    def stats(self) -> dict[str, int]:
        """Expose cache effectiveness and resident payload separately from process RSS."""
        return {
            "cpu_resident_bytes": self.used_bytes,
            "cpu_peak_bytes": self.peak_bytes,
            "gpu_peak_plan_bytes": self.peak_upload_bytes,
            "working_set_bytes": sum(self.demand.values()),
            "evictions": self.evictions,
            "cpu_budget_bytes": self.budget_bytes,
            "gpu_budget_bytes": self.gpu_budget_bytes,
            "entries": len(self.entries),
            "hits": self.hits,
            "misses": self.misses,
            "skipped": self.skipped,
            "invalidations": self.invalidations,
            "uploaded_bytes": self.uploaded_bytes,
            "fused_plan_construction": int(self.fused_plan_construction),
            "fused_construction_chunks": self.fused_construction_chunks,
            "fused_construction_moves": self.fused_construction_moves,
            "gpu_peak_construction_bytes": self.peak_construction_bytes,
        }


def _xor_parity_masks(
    cr0: Tensor, cr1: Tensor, an0: Tensor, an1: Tensor, n_limbs: int, is_alpha: bool
) -> Tensor:
    """Compile two spectator intervals into their symmetric difference, limb by limb.

    Notes
    -----
    For spectator string s and interval masks m1, m2, the exact sign is
    (-1)**popcount(s & (m1 XOR m2)). Alpha moves use unshifted spatial
    intervals; beta moves shift both endpoints by one in creation order.
    """
    i, j = torch.minimum(an0, an1) // 2, torch.maximum(an0, an1) // 2
    a, b = torch.minimum(cr0, cr1) // 2, torch.maximum(cr0, cr1) // 2
    shift = 0 if is_alpha else 1
    endpoints = (
        torch.minimum(i, a) + shift,
        torch.maximum(i, a) + shift,
        torch.minimum(j, b) + shift,
        torch.maximum(j, b) + shift,
    )
    masks = []
    for limb in range(n_limbs):
        words = []
        for endpoint in endpoints:
            n = (endpoint - 64 * limb).clamp(0, 64)
            words.append(torch.where(n == 64, -1, (torch.ones_like(n) << n) - 1))
        masks.append(words[0] ^ words[1] ^ words[2] ^ words[3])
    return torch.stack(masks, dim=1).contiguous()
