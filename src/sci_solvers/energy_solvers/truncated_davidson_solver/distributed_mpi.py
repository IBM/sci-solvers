"""MPI-distributed sparse state vectors for the CPU truncated Davidson backends.

The global flat determinant index ``[0, dim)`` is partitioned contiguously
across ``MPI.COMM_WORLD`` ranks; every rank stores only keys in its
``[start, stop)`` block and keys stay global and sorted. Connection chunks are
enumerated locally with the selected CPU backend's single/same-spin-double/
cross-spin-double kernels and routed to the owning rank in one variable-size
``Alltoallv`` exchange per component. The subspace matrices and the
generalized eigenproblem are replicated, while the basis vectors, the Ritz
vectors and the PCR residuals stay distributed until the final ``Allgather``,
so every rank returns the same full result.

The transport mirrors the torch backend's distributed sparse state without
sharing any of its code. Unlike the single-process PCR kernels, which apply
the diagonal denominator while generating a sorted integral table, the MPI
path routes raw matrix elements and has each owner apply its local
preconditioner afterwards. That trades the single-process magnitude
short-circuit for one routed exchange and still converges to the same roots.

``mpi4py`` is imported lazily: importing this module costs nothing on a machine
without MPI, and only a solve that requests ``distributed="mpi"`` raises the
actionable ``ImportError`` naming the package and the launch command.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import math
import time
from typing import TYPE_CHECKING

import numpy as np
from pyscf import ao2mo
from scipy.optimize import linear_sum_assignment

import sci_solvers.energy_solvers.truncated_davidson_solver.sparse_vector as spv
from sci_solvers.energy_solvers.truncated_davidson_solver.hamiltonian import Hamiltonian
from sci_solvers.energy_solvers.truncated_davidson_solver.numba_diag import hii_batch
from sci_solvers.energy_solvers.truncated_davidson_solver.subspace_hamiltonian import (
    _load_backend,
)

if TYPE_CHECKING:
    from mpi4py import MPI as _MPIModule

#: Diagonal-shift floor for the preconditioner, matching the torch backend.
_PCR_FLOOR = 1e-10
#: Norm below which a distributed vector is left unnormalized.
_NORMALIZE_TOL = 1e-14

#: Observability mirror of the torch backend's ``last_stats``: the largest
#: sparse vector support or exchange buffer seen, never a dense CI allocation.
last_stats: dict[str, int | str] = {
    "dim": 0,
    "max_sparse_elems": 0,
    "rank": 0,
    "world_size": 1,
    "backend": "mpi",
}


def _note_elems(count: int) -> None:
    """Record a sparse vector or exchange buffer of ``count`` entries."""
    count = int(count)
    last_stats["max_sparse_elems"] = max(count, int(last_stats["max_sparse_elems"]))


def _import_mpi():
    """Import ``mpi4py.MPI`` or raise the actionable distributed-MPI error."""
    try:
        from mpi4py import MPI  # noqa: PLC0415
    except (ImportError, RuntimeError, OSError, AttributeError) as exc:
        raise ImportError(
            "distributed={'backend': 'mpi'} requires the mpi4py package and a "
            "working MPI runtime, which are not available in this environment. "
            "Install the `mpi` extra (`uv sync --extra mpi` in a clone, or "
            '`pip install "sci-solvers[mpi]"`), which needs an MPI library, and launch the '
            "solver with an MPI "
            "launcher, e.g. `mpiexec -n 2 python script.py` or "
            "`srun -n 2 python script.py`."
        ) from exc
    return MPI


def _mpi_available() -> bool:
    """Whether ``mpi4py`` and its MPI runtime can be imported."""
    try:
        from mpi4py import MPI  # noqa: F401, PLC0415
    except (ImportError, RuntimeError, OSError, AttributeError):
        return False
    return True


def parse_mpi_config(distributed: bool | dict | str | None) -> tuple[int, int]:
    """Resolve the MPI communicator, rank and world size for a request.

    ``distributed`` is ``"mpi"`` or a dict with ``"backend": "mpi"``. The dict
    may carry ``world_size`` as a consistency check only (it must equal
    ``MPI.COMM_WORLD``'s size); any other key is rejected rather than ignored
    because there is no in-process pool to configure.
    """
    if isinstance(distributed, dict):
        allowed = {"backend", "world_size"}
        unknown = sorted(set(distributed) - allowed)
        if unknown:
            raise ValueError(
                "distributed MPI accepts only the keys 'backend' and 'world_size'; "
                f"got unknown key(s) {unknown}."
            )
    mpi = _import_mpi()
    comm = mpi.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if isinstance(distributed, dict):
        if "world_size" in distributed and int(distributed["world_size"]) != size:
            raise ValueError(
                f"distributed requested world_size={distributed['world_size']}, but "
                f"MPI.COMM_WORLD has {size} rank(s). Launch with `mpiexec -n "
                f"{distributed['world_size']}` or drop the world_size check."
            )
    return rank, size


def _partition_bounds(dim: int, size: int, rank: int) -> tuple[int, int]:
    """Contiguous block ``[start, stop)`` owned by ``rank`` (first ranks get extras)."""
    base, remainder = divmod(int(dim), int(size))
    start = rank * base + min(rank, remainder)
    stop = start + base + (1 if rank < remainder else 0)
    return start, stop


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray]], dtype: np.dtype) -> tuple:
    """Sum compact ``(idx, val)`` parts that may share indices.

    Returns a sorted, hole-free vector. This is the local analog of the torch
    backend's ``_merge_add``; it never allocates a ``dim``-sized array.
    """
    if parts:
        idx = np.concatenate([np.asarray(p[0], dtype=np.int64) for p in parts])
        val = np.concatenate([np.asarray(p[1], dtype=dtype) for p in parts])
    else:
        idx = np.empty(0, dtype=np.int64)
        val = np.empty(0, dtype=dtype)
    if idx.size == 0:
        return idx, val
    _note_elems(idx.size)
    order = np.argsort(idx, kind="stable")
    idx = idx[order]
    val = val[order]
    uniq, inverse = np.unique(idx, return_inverse=True)
    out = np.zeros(uniq.size, dtype=dtype)
    np.add.at(out, inverse, val)
    _note_elems(uniq.size)
    return uniq, out


class MPIDistributedSparse:
    """Contiguous partition of the flat CI index with sparse MPI routing."""

    def __init__(
        self,
        dim: int,
        *,
        comm: "_MPIModule.Comm",
        dtype: np.dtype | type = np.float64,
    ):
        """Partition ``dim`` across ``comm``'s ranks and cache the layout."""
        self.comm = comm
        self.dim = int(dim)
        self.rank = int(comm.Get_rank())
        self.world_size = int(comm.Get_size())
        self.dtype = np.dtype(dtype)
        self.is_complex = np.issubdtype(self.dtype, np.complexfloating)
        self.mpi = _import_mpi()
        self.start, self.stop = _partition_bounds(self.dim, self.world_size, self.rank)
        interior = [
            _partition_bounds(self.dim, self.world_size, r)[0] for r in range(1, self.world_size)
        ]
        self._interior_starts = np.asarray(interior, dtype=np.int64)

    # -- layout --------------------------------------------------------------

    def empty(self) -> tuple[np.ndarray, np.ndarray]:
        """An empty local compact vector in the transport dtype."""
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=self.dtype),
        )

    def owns(self, idx: np.ndarray) -> np.ndarray:
        """Boolean mask of global indices in this rank's block."""
        return (idx >= self.start) & (idx < self.stop)

    def local_part(self, vec: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Restrict a global compact vector to this rank's block."""
        idx = np.asarray(vec[0], dtype=np.int64)
        val = np.asarray(vec[1], dtype=self.dtype)
        keep = self.owns(idx)
        _note_elems(int(np.count_nonzero(keep)))
        return idx[keep], val[keep]

    def _owner(self, idx: np.ndarray) -> np.ndarray:
        """Owning rank of each global flat index.

        ``side="right"`` is required: a key equal to a rank's first index (an
        interior partition boundary) belongs to that rank, not the previous one.
        """
        return np.searchsorted(self._interior_starts, idx, side="right")

    # -- exchange ------------------------------------------------------------

    def _exchange_counts(self, counts: np.ndarray) -> list[int]:
        """Exchange the per-destination entry counts."""
        return [int(c) for c in self.comm.alltoall([int(c) for c in counts.tolist()])]

    def _all_to_all(self, idx: np.ndarray, val: np.ndarray, counts: np.ndarray) -> tuple:
        """Variable-size owner exchange of the pre-sorted ``(idx, val)`` entries."""
        mpi = self.mpi
        send_counts = [int(c) for c in counts.tolist()]
        recv_counts = self._exchange_counts(counts)
        send_displs = np.concatenate(([0], np.cumsum(send_counts)[:-1])).astype(np.int64).tolist()
        recv_displs = np.concatenate(([0], np.cumsum(recv_counts)[:-1])).astype(np.int64).tolist()
        total = int(sum(recv_counts))

        send_idx = np.ascontiguousarray(idx, dtype=np.int64)
        recv_idx = np.empty(total, dtype=np.int64)
        self.comm.Alltoallv(
            [send_idx, send_counts, send_displs, mpi.INT64_T],
            [recv_idx, recv_counts, recv_displs, mpi.INT64_T],
        )

        if self.is_complex:
            # Interleaved real/imag view: portable on any MPI that has basic
            # type matching, and safe for zero-length partitions.
            send_val = np.ascontiguousarray(val, dtype=self.dtype).view(np.float64)
            recv_flat = np.empty(2 * total, dtype=np.float64)
            self.comm.Alltoallv(
                [
                    send_val,
                    [2 * c for c in send_counts],
                    [2 * d for d in send_displs],
                    mpi.DOUBLE,
                ],
                [
                    recv_flat,
                    [2 * c for c in recv_counts],
                    [2 * d for d in recv_displs],
                    mpi.DOUBLE,
                ],
            )
            recv_val = recv_flat.view(np.complex128)
        else:
            send_val = np.ascontiguousarray(val, dtype=self.dtype)
            recv_val = np.empty(total, dtype=self.dtype)
            self.comm.Alltoallv(
                [send_val, send_counts, send_displs, mpi.DOUBLE],
                [recv_val, recv_counts, recv_displs, mpi.DOUBLE],
            )
        return recv_idx, recv_val

    def route(self, parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
        """Route locally generated contributions to their owners and merge them.

        Every rank calls the exchange unconditionally, including ranks with no
        contributions (zero-size splits), so the collectives stay in lockstep.
        """
        if parts:
            idx = np.concatenate([np.asarray(p[0], dtype=np.int64) for p in parts])
            val = np.concatenate([np.asarray(p[1], dtype=self.dtype) for p in parts])
        else:
            idx, val = self.empty()
        if idx.size:
            _note_elems(idx.size)
            owner = self._owner(idx)
            order = np.argsort(owner, kind="stable")
            idx = idx[order]
            val = val[order]
            counts = np.bincount(owner, minlength=self.world_size)
        else:
            counts = np.zeros(self.world_size, dtype=np.int64)
        recv_idx, recv_val = self._all_to_all(idx, val, counts)
        keep = self.owns(recv_idx)
        return _merge_parts([(recv_idx[keep], recv_val[keep])], self.dtype)

    def _all_entries(self, idx: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """All-gather padded local vectors and drop the padding."""
        sizes = [int(n) for n in self.comm.allgather(int(idx.size))]
        max_n = max(sizes, default=0)
        if max_n == 0:
            return self.empty()
        keys_pad = np.full(max_n, -1, dtype=np.int64)
        keys_pad[: idx.size] = idx
        keys = np.concatenate(self.comm.allgather(keys_pad))
        _note_elems(keys.size)
        if self.is_complex:
            vals_pad = np.zeros(max_n, dtype=self.dtype)
            vals_pad[: val.size] = val
            vals_flat = np.concatenate(
                self.comm.allgather(np.ascontiguousarray(vals_pad).view(np.float64))
            )
            vals = vals_flat.view(np.complex128)
        else:
            vals_pad = np.zeros(max_n, dtype=self.dtype)
            vals_pad[: val.size] = val
            vals = np.concatenate(self.comm.allgather(vals_pad))
        valid = keys >= 0
        return keys[valid], vals[valid]

    # -- sparse vector operations -------------------------------------------

    def dot(
        self,
        idx1: np.ndarray,
        val1: np.ndarray,
        idx2: np.ndarray,
        val2: np.ndarray,
    ):
        """Conjugate-linear sparse dot ``<v1|v2>`` summed over all ranks."""
        local = complex(spv.compact_dot(idx1, val1, idx2, val2))
        return self.comm.allreduce(local if self.is_complex else local.real)

    def norm(self, val: np.ndarray) -> float:
        """Global Euclidean norm ``sqrt(sum |v|^2)`` of a distributed vector."""
        local = float(np.sum(np.abs(val) ** 2))
        return math.sqrt(float(self.comm.allreduce(local)))

    def normalize_inplace(self, val: np.ndarray) -> None:
        """Normalize by the global norm (no-op for a (near-)zero vector)."""
        norm_sq = float(self.comm.allreduce(float(np.sum(np.abs(val) ** 2))))
        if norm_sq > _NORMALIZE_TOL * _NORMALIZE_TOL:
            val /= math.sqrt(norm_sq)

    def truncate_topk(
        self, idx: np.ndarray, val: np.ndarray, target_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic global top-k by ``(|value| desc, key asc)``, kept locally."""
        target_size = max(int(target_size), 1)
        all_idx, all_val = self._all_entries(idx, val)
        if all_idx.size <= target_size:
            return idx, val
        # Key-ascending order first, then a stable magnitude sort: ties in
        # magnitude therefore break by ascending key on every rank.
        order = np.argsort(all_idx, kind="stable")
        abs_sorted = np.abs(all_val[order])
        order = order[np.argsort(-abs_sorted, kind="stable")]
        chosen = np.sort(all_idx[order[:target_size]])
        pos = np.searchsorted(chosen, idx)
        pos_c = np.minimum(pos, chosen.size - 1)
        keep = (pos < chosen.size) & (chosen[pos_c] == idx)
        return idx[keep], val[keep]

    def gather_vector(self, idx: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """All-gather a distributed sparse vector into the replicated full vector."""
        all_idx, all_val = self._all_entries(idx, val)
        order = np.argsort(all_idx, kind="stable")
        return all_idx[order], all_val[order]

    def local_seed(self, flat: int) -> tuple[np.ndarray, np.ndarray]:
        """Unit seed on the owning rank, empty elsewhere."""
        if self.start <= int(flat) < self.stop:
            _note_elems(1)
            return (
                np.array([int(flat)], dtype=np.int64),
                np.ones(1, dtype=self.dtype),
            )
        return self.empty()

    def global_count(self, idx: np.ndarray) -> int:
        """All-rank total number of support entries (collective)."""
        return int(self.comm.allreduce(int(idx.size)))

    def all_reduce_array(self, arr: np.ndarray) -> np.ndarray:
        """All-rank sum of a small numpy vector (collective)."""
        send = np.ascontiguousarray(arr, dtype=self.dtype)
        out = np.empty_like(send)
        self.comm.Allreduce(send, out, op=self.mpi.SUM)
        return out

    def column_dots(self, local_values: list) -> np.ndarray:
        """One all-reduce for a batch of H/S column dot products."""
        stacked = np.ascontiguousarray(np.asarray(local_values, dtype=self.dtype))
        return self.all_reduce_array(stacked)


class _Connections:
    """Backend-agnostic connection enumeration for one Hamiltonian."""

    def __init__(self, hamiltonian: Hamiltonian, backend: str):
        """Load the selected CPU kernels and prepare the determinant addressing."""
        self.H = hamiltonian
        self.nk = _load_backend(backend)
        self.norb = hamiltonian.norb
        self.nelec_a = hamiltonian.nelec_a
        self.nelec_b = hamiltonian.nelec_b
        self.nb = hamiltonian.nb
        self.gdb = hamiltonian.gdb
        self.value_dtype = hamiltonian.value_dtype
        self.h1e = np.ascontiguousarray(hamiltonian.h1e, dtype=self.value_dtype)
        if np.issubdtype(self.value_dtype, np.complexfloating):
            self.eri = np.ascontiguousarray(hamiltonian.eri, dtype=self.value_dtype)
        else:
            self.eri = np.ascontiguousarray(
                ao2mo.restore(1, hamiltonian.eri, self.norb), dtype=np.float64
            )
        self._pair_positions = hamiltonian._pair_positions if self.gdb else None
        self._decode_a: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._decode_b: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _decode(self, bits: int, cache: dict) -> tuple[np.ndarray, np.ndarray]:
        """Occupied/virtual orbital indices of one spin string (cached)."""
        hit = cache.get(bits)
        if hit is None:
            occupied = (bits >> np.arange(self.norb)) & 1
            occ = np.flatnonzero(occupied).astype(np.int64)
            virt = np.flatnonzero(occupied == 0).astype(np.int64)
            hit = (occ, virt)
            cache[bits] = hit
        return hit

    def _lookup(self, table: np.ndarray, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sorted-string lookup: ``(addresses, found mask)``."""
        n = table.shape[0]
        if n == 0 or bits.size == 0:
            return np.empty(0, dtype=np.int64), np.zeros(bits.shape, dtype=bool)
        pos = np.searchsorted(table, bits)
        pos_c = np.minimum(pos, n - 1)
        found = (pos < n) & (table[pos_c] == bits)
        return pos, found

    def _pair_lookup(self, bits_a: np.ndarray, bits_b: np.ndarray) -> np.ndarray:
        """``(alpha, beta) -> GDB pair index`` lookup (``-1`` when absent).

        The pair map is the Hamiltonian's existing ``(alpha, beta)`` dict, so
        this adds no second O(n_pairs) structure.
        """
        positions = self._pair_positions
        assert positions is not None  # set for GDB pair bases only
        out = np.empty(bits_a.shape[0], dtype=np.int64)
        for k in range(bits_a.shape[0]):
            out[k] = positions.get((int(bits_a[k]), int(bits_b[k])), -1)
        return out

    def diag(self, flat: np.ndarray) -> np.ndarray:
        """H_ii for flat determinant/pair indices, in the integral value dtype."""
        flat = np.asarray(flat, dtype=np.int64).reshape(-1)
        use_dense, hdiag, hdiag1, jdiag, kdiag = self.H.diag_inputs()
        if use_dense:
            return np.asarray(hdiag)[flat]
        if self.gdb:
            bits_a = self.H.strs_a[flat]
            bits_b = self.H.strs_b[flat]
        else:
            ia = flat // self.nb
            ib = flat - ia * self.nb
            bits_a = self.H.strs_a[ia]
            bits_b = self.H.strs_b[ib]
        out = np.empty(flat.shape[0], dtype=np.asarray(hdiag1).dtype)
        hii_batch(
            bits_a,
            bits_b,
            hdiag1,
            jdiag,
            kdiag,
            self.nelec_a,
            self.nelec_b,
            out,
        )
        return out

    def _product_targets_a(self, bits: np.ndarray, ib: int) -> tuple[np.ndarray, np.ndarray]:
        """Resolve alpha targets at fixed beta address ``ib``."""
        addr, found = self._lookup(self.H.strs_a, bits)
        return addr[found] * self.nb + ib, found

    def _product_targets_b(self, bits: np.ndarray, ia: int) -> tuple[np.ndarray, np.ndarray]:
        """Resolve beta targets at fixed alpha address ``ia``."""
        addr, found = self._lookup(self.H.strs_b, bits)
        return ia * self.nb + addr[found], found

    def source_connections(self, flat: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """All off-diagonal connections of one determinant as ``(target, elem)``."""
        if self.gdb:
            bits_a0 = int(self.H.strs_a[flat])
            bits_b0 = int(self.H.strs_b[flat])
            ia = ib = 0
        else:
            ia, ib = divmod(int(flat), self.nb)
            bits_a0 = int(self.H.strs_a[ia])
            bits_b0 = int(self.H.strs_b[ib])
        occ_a, virt_a = self._decode(bits_a0, self._decode_a)
        occ_b, virt_b = self._decode(bits_b0, self._decode_b)

        parts: list[tuple[np.ndarray, np.ndarray]] = []

        def _add_product_a(bits: np.ndarray, elem: np.ndarray) -> None:
            targets, found = self._product_targets_a(bits, ib)
            if np.any(found):
                parts.append((targets, elem[found]))

        def _add_product_b(bits: np.ndarray, elem: np.ndarray) -> None:
            targets, found = self._product_targets_b(bits, ia)
            if np.any(found):
                parts.append((targets, elem[found]))

        def _add_pair(bits_a: np.ndarray, bits_b: np.ndarray, elem: np.ndarray) -> None:
            addr = self._pair_lookup(bits_a, bits_b)
            found = addr >= 0
            if np.any(found):
                parts.append((addr[found], elem[found]))

        # Singles, one spin block at a time with the other held fixed.
        bits, elem, _, _ = self.nk.singles_kernel(occ_a, virt_a, occ_b, bits_a0, self.h1e, self.eri)
        if self.gdb:
            _add_pair(bits, np.full(bits.shape[0], bits_b0, dtype=np.int64), elem)
        else:
            _add_product_a(bits, elem)

        if self.nelec_b > 0:
            bits, elem, _, _ = self.nk.singles_kernel(
                occ_b, virt_b, occ_a, bits_b0, self.h1e, self.eri
            )
            if self.gdb:
                _add_pair(np.full(bits.shape[0], bits_a0, dtype=np.int64), bits, elem)
            else:
                _add_product_b(bits, elem)

        bits, elem = self.nk.doubles_same_spin_kernel(occ_a, virt_a, bits_a0, self.eri)
        if self.gdb:
            _add_pair(bits, np.full(bits.shape[0], bits_b0, dtype=np.int64), elem)
        else:
            _add_product_a(bits, elem)

        if self.nelec_b > 1:
            bits, elem = self.nk.doubles_same_spin_kernel(occ_b, virt_b, bits_b0, self.eri)
            if self.gdb:
                _add_pair(np.full(bits.shape[0], bits_a0, dtype=np.int64), bits, elem)
            else:
                _add_product_b(bits, elem)

        if self.nelec_a > 0 and self.nelec_b > 0:
            bits_a, bits_b, elem = self.nk.doubles_cross_spin_kernel(
                occ_a, virt_a, occ_b, virt_b, bits_a0, bits_b0, self.eri
            )
            if self.gdb:
                _add_pair(bits_a, bits_b, elem)
            else:
                addr_a, found_a = self._lookup(self.H.strs_a, bits_a)
                addr_b, found_b = self._lookup(self.H.strs_b, bits_b)
                found = found_a & found_b
                if np.any(found):
                    parts.append((addr_a[found] * self.nb + addr_b[found], elem[found]))
        return parts

    def connections(self, idx: np.ndarray, val: np.ndarray):
        """Yield ``(target, elem * coefficient)`` chunks over a sparse vector."""
        dtype = np.result_type(val.dtype, self.value_dtype)
        for flat, coeff in zip(idx.tolist(), val.tolist()):
            parts = self.source_connections(int(flat))
            if not parts:
                continue
            targets = np.concatenate([p[0] for p in parts])
            elems = np.concatenate([p[1] for p in parts])
            yield targets, np.ascontiguousarray(elems * coeff, dtype=dtype)


class MPISubspaceHamiltonianBuilder:
    """Distributed analogue of ``SubspaceHamiltonianBuilder``.

    The subspace matrices are replicated; each basis vector is stored as this
    rank's local compact slice, and the registry maps a locally owned
    determinant to ``{basis index: coefficient}``.
    """

    def __init__(self, hamiltonian: Hamiltonian, dist: MPIDistributedSparse, backend: str):
        """Prepare the connection kernel, an empty registry and empty H/S."""
        self.H = hamiltonian
        self.dist = dist
        self.backend = backend
        self.value_dtype = hamiltonian.value_dtype
        self.conn = _Connections(hamiltonian, backend)
        self.registry: dict[int, dict[int, complex]] = {}
        self.basis: list[tuple[np.ndarray, np.ndarray]] = []
        self.Hmat = np.zeros((0, 0), dtype=self.value_dtype)
        self.Smat = np.zeros((0, 0), dtype=self.value_dtype)

    def pcr_residual(
        self,
        idx: np.ndarray,
        val: np.ndarray,
        energy: float,
        delta: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Truncated preconditioned residual ``r = psi + [D-E]^-1 (H-E) psi``.

        Off-diagonal contributions are routed to their owners and merged
        there, then the owner applies its local diagonal shift; the seed
        ``psi`` is merged last. The diagonal part of ``(H-E) psi`` cancels
        against the seed, so only off-diagonal connections are exchanged.
        """
        off_idx, off_val = self.dist.route(list(self.conn.connections(idx, val)))
        if off_idx.size:
            denom = self.conn.diag(off_idx) - float(energy)
            small = np.abs(denom) < _PCR_FLOOR
            sign = np.where(np.real(denom) >= 0.0, 1.0, -1.0)
            denom = np.where(small, sign * _PCR_FLOOR, denom)
            post = off_val / denom
            keep = np.abs(post) > delta
            post_idx, post_val = off_idx[keep], post[keep]
        else:
            post_idx, post_val = self.dist.empty()
        return _merge_parts([(idx, val), (post_idx, post_val)], self.value_dtype)

    def matvec(self, idx: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sparse ``H psi``: the local diagonal plus routed off-diagonal terms."""
        off_idx, off_val = self.dist.route(list(self.conn.connections(idx, val)))
        diag_val = np.ascontiguousarray(self.conn.diag(idx) * val, dtype=self.value_dtype)
        return _merge_parts([(idx, diag_val), (off_idx, off_val)], self.value_dtype)

    def add_basis_vector(
        self, new_vector: tuple[np.ndarray, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Append a distributed basis vector and update the replicated H/S."""
        n_new = len(self.basis)
        new_idx = np.asarray(new_vector[0], dtype=np.int64)
        new_val = np.asarray(new_vector[1], dtype=self.value_dtype)
        self.basis.append((new_idx, new_val))

        # Register this rank's slice first so self-connections are visible to
        # the owner-side accumulation below (the exchange is collective, so
        # every rank has registered before any routed data is consumed).
        for flat, coeff in zip(new_idx.tolist(), new_val.tolist()):
            bucket = self.registry.get(flat)
            if bucket is None:
                self.registry[flat] = {n_new: coeff}
            else:
                bucket[n_new] = coeff

        col = np.zeros(n_new + 1, dtype=self.value_dtype)

        # Diagonal H_ii term at the local source determinants.
        if new_idx.size:
            diag = self.conn.diag(new_idx)
            for flat, coeff, e_diag in zip(new_idx.tolist(), new_val.tolist(), diag.tolist()):
                bucket = self.registry.get(flat)
                if bucket:
                    for i_basis, c_i in bucket.items():
                        col[i_basis] += np.conj(c_i) * coeff * e_diag

        # Off-diagonal term: route raw elements to the target owners, each of
        # which multiplies by the bra coefficients in its local registry.
        off_idx, off_val = self.dist.route(list(self.conn.connections(new_idx, new_val)))
        for flat, contrib in zip(off_idx.tolist(), off_val.tolist()):
            bucket = self.registry.get(flat)
            if bucket:
                for i_basis, c_i in bucket.items():
                    col[i_basis] += np.conj(c_i) * contrib

        col = self.dist.all_reduce_array(col)

        Hnew = np.zeros((n_new + 1, n_new + 1), dtype=self.value_dtype)
        Hnew[:n_new, :n_new] = self.Hmat
        Hnew[:, n_new] = col
        # conj(col) makes the update exactly Hermitian: H[n_new, i] = <b_n|H|b_i>.
        Hnew[n_new, :] = np.conj(col)
        self.Hmat = Hnew

        local_s = [
            spv.compact_dot(bi_idx, bi_val, new_idx, new_val) for bi_idx, bi_val in self.basis
        ]
        s_col = self.dist.column_dots(local_s)
        Snew = np.zeros((n_new + 1, n_new + 1), dtype=self.value_dtype)
        Snew[:n_new, :n_new] = self.Smat
        for i in range(n_new + 1):
            Snew[i, n_new] = s_col[i]
            Snew[n_new, i] = np.conj(s_col[i])
        self.Smat = Snew
        return self.Hmat, self.Smat


def _build_ritz_vectors_mpi(C, basis, dist: MPIDistributedSparse) -> list[tuple]:
    """Construct local Ritz-vector slices from replicated coefficients ``C``."""
    dtype = np.result_type(C.dtype, dist.dtype)
    psi = []
    for r in range(C.shape[1]):
        parts = []
        for coeff, (bi_idx, bi_val) in zip(C[:, r], basis):
            if coeff != 0:
                parts.append((bi_idx, bi_val * coeff))
        psi.append(_merge_parts(parts, dtype))
    return psi


def _sort_roots_by_similarity_mpi(E_new, psi_new, psi_prev, dist: MPIDistributedSparse):
    """Reorder roots to best match the previous iteration via global overlaps."""
    if psi_prev is None or len(psi_new) == 1:
        return E_new, psi_new
    n_new = len(psi_new)
    n_prev = len(psi_prev)
    if n_new != n_prev:
        return E_new, psi_new

    cost = np.zeros((n_new, n_prev))
    for a in range(n_new):
        for b in range(n_prev):
            ak, av = psi_new[a]
            bk, bv = psi_prev[b]
            cost[a, b] = -(abs(dist.dot(ak, av, bk, bv)) ** 2)

    row_idx, col_idx = linear_sum_assignment(cost)
    order = np.argsort(col_idx)
    perm = row_idx[order]
    return E_new[perm], [psi_new[i] for i in perm]


def _restart_subspace_mpi(
    H: Hamiltonian,
    dist: MPIDistributedSparse,
    backend: str,
    psi_all,
    k_full: int,
    accepted,
) -> MPISubspaceHamiltonianBuilder:
    """Collapse the subspace into a fresh distributed builder."""
    builder = MPISubspaceHamiltonianBuilder(H, dist, backend)
    for r in range(k_full):
        vk, vv = psi_all[r]
        dist.normalize_inplace(vv)
        builder.add_basis_vector((vk, vv))
    for _slot_idx, vec in accepted:
        builder.add_basis_vector(vec)
    return builder


def _filter_seed(vec: tuple[np.ndarray, np.ndarray], dist: MPIDistributedSparse) -> tuple:
    """Keep only the local slice of a globally named seed determinant."""
    return dist.local_part(vec)


def truncated_davidson_mpi(
    ci_strings: tuple[np.ndarray, np.ndarray] | None,
    one_body_tensor: np.ndarray,
    two_body_tensor: np.ndarray,
    norb: int,
    nelec: tuple[int, int],
    *,
    nroots: int = 1,
    n_extra_roots: int = 1,
    eps: float = 1e-4,
    tol_residual: float | None = None,
    max_iter: int = 50,
    delta_max: float = 1e-3,
    delta_min: float = 1e-7,
    growth_factor: float = 2.0,
    precomputed_diag: bool = False,
    lindep_cutoff: float = 1e-7,
    plateau_window: int = 3,
    plateau_rel_tol: float = 0.3,
    require_buffer_convergence: bool = True,
    max_space_size: int | None = None,
    ignore_res: bool | None = True,
    verbose: bool = False,
    print_every: int = 5,
    e_nuc: float = 0.0,
    add_reference_determinant: bool = True,
    seed_indices: np.ndarray | None = None,
    distributed: bool | dict | str | None = "mpi",
    mode: str = "tpb",
    backend: str = "numba",
    kernel: str = "auto",
) -> tuple[np.ndarray, list, int, list]:
    """Run one truncated Davidson subspace across MPI ranks on the CPU backends.

    The flat determinant index is partitioned contiguously; the subspace
    matrices and the generalized eigenproblem are replicated, while the basis
    vectors, the Ritz vectors and the PCR residuals stay sparse and
    rank-local until the final all-gather. Every rank returns the same
    ``(E, psi, dim, history)`` tuple.

    Parameters follow :func:`truncated_davidson`; ``backend`` must be
    ``"numba"`` or ``"cpp"``, and ``distributed`` selects the MPI communicator
    (``"mpi"`` or a dict with ``"backend": "mpi"`` and an optional matching
    ``world_size``).
    """
    from sci_solvers.energy_solvers.truncated_davidson_solver.truncated_davidson import (
        _lowest_diagonal_seed_vectors,
        _select_bottom_k,
        _solve_generalized_eigenproblem,
        truncated_davidson,
    )

    _rank, size = parse_mpi_config(distributed)
    if size <= 1:
        # A single rank is exactly the single-process solve; mirror the torch
        # backend, where a world size of one is a no-op.
        return truncated_davidson(
            ci_strings,
            one_body_tensor,
            two_body_tensor,
            norb,
            nelec,
            nroots=nroots,
            n_extra_roots=n_extra_roots,
            eps=eps,
            tol_residual=tol_residual,
            max_iter=max_iter,
            delta_max=delta_max,
            delta_min=delta_min,
            growth_factor=growth_factor,
            precomputed_diag=precomputed_diag,
            lindep_cutoff=lindep_cutoff,
            plateau_window=plateau_window,
            plateau_rel_tol=plateau_rel_tol,
            require_buffer_convergence=require_buffer_convergence,
            max_space_size=max_space_size,
            ignore_res=ignore_res,
            verbose=verbose,
            print_every=print_every,
            e_nuc=e_nuc,
            add_reference_determinant=add_reference_determinant,
            seed_indices=seed_indices,
            distributed=None,
            mode=mode,
            backend=backend,
            kernel=kernel,
        )

    mpi = _import_mpi()
    comm = mpi.COMM_WORLD
    rank = int(comm.Get_rank())
    world_size = int(comm.Get_size())
    last_stats["dim"] = 0
    last_stats["max_sparse_elems"] = 0
    last_stats["rank"] = rank
    last_stats["world_size"] = world_size

    if tol_residual is None:
        tol_residual = math.sqrt(eps)
    if ignore_res is None:
        ignore_res = nroots == 1

    H = Hamiltonian.from_arrays(
        one_body_tensor,
        two_body_tensor,
        norb,
        nelec,
        ci_strs=ci_strings,
        precomputed_diag=precomputed_diag,
        verbose=verbose,
        e_nuc=e_nuc,
        add_reference_determinant=add_reference_determinant,
        mode=mode,
    )
    dim = H.na * H.nb
    last_stats["dim"] = dim
    dist = MPIDistributedSparse(dim, comm=comm, dtype=H.value_dtype)
    builder = MPISubspaceHamiltonianBuilder(H, dist, backend)

    if nroots == 1:
        n_extra_roots = 0
    nroots_total = nroots + n_extra_roots

    space_cap = math.inf if max_space_size is None else max_space_size
    if space_cap < nroots_total:
        raise ValueError(
            f"max_space_size ({space_cap}) must be >= nroots_total "
            f"({nroots_total}) or restart can never retain all tracked/buffer roots."
        )

    t0 = time.perf_counter()
    if nroots == 1:
        if seed_indices is None:
            init_vectors = [_filter_seed(H.hf_vector(), dist)]
        else:
            seeds = np.asarray(seed_indices, dtype=np.int64).reshape(-1)
            if seeds.size == 0:
                raise ValueError("seed_indices must contain at least one determinant index.")
            if np.any(seeds < 0) or np.any(seeds >= dim):
                raise ValueError(f"seed_indices must lie in [0, {dim}); got {seeds.tolist()}.")
            init_vectors = [dist.local_seed(int(i)) for i in seeds]
    else:
        init_vectors = [
            _filter_seed(vec, dist) for vec in _lowest_diagonal_seed_vectors(H, nroots_total)
        ]
    for vec in init_vectors:
        builder.add_basis_vector(vec)
    if verbose:
        print(f"  init distributed subspace: {(time.perf_counter() - t0) * 1e3:.1f}ms")

    E_save = np.full(nroots_total, np.nan)
    converged = np.zeros(nroots_total, dtype=bool)
    last_contrib_size = [1] * nroots_total
    residual_history: dict[int, list[float]] = {r: [] for r in range(nroots_total)}

    psi_ritz_prev = None
    history = []
    n = 1
    t_iter_start = time.perf_counter()
    while True:
        t0 = time.perf_counter()
        Hmat, Smat = builder.Hmat, builder.Smat
        t_hmat = time.perf_counter() - t0

        t0 = time.perf_counter()
        E_all, C, effective_rank = _solve_generalized_eigenproblem(
            Hmat, Smat, nroots=nroots_total, cutoff=lindep_cutoff
        )
        t_eig = time.perf_counter() - t0

        k_avail = E_all.size
        k_tracked = min(nroots, k_avail)
        k_full = min(nroots_total, k_avail)
        if k_avail < nroots and verbose:
            print(
                f"  WARNING: subspace rank only supports {k_avail}/{nroots} "
                f"requested roots this iteration (effective_rank={effective_rank})"
            )

        t0 = time.perf_counter()
        psi_all = _build_ritz_vectors_mpi(C, builder.basis, dist)
        t_ritz = time.perf_counter() - t0

        t0 = time.perf_counter()
        E_all, psi_all = _sort_roots_by_similarity_mpi(E_all, psi_all, psi_ritz_prev, dist)
        t_sort = time.perf_counter() - t0

        E_tracked = E_all[:k_tracked]

        history.append({
            "iteration": n,
            "n_basis": len(builder.basis),
            "basis_sizes": [len(b[0]) for b in builder.basis],
            "E_ritz": E_tracked.copy(),
            "effective_rank": effective_rank,
            "restarted": False,
        })
        if verbose:
            print(
                f"iter {n:3d}   n_basis={len(builder.basis):3d}   "
                f"|b_n|={len(builder.basis[-1][0]):7d}   "
                f"rank={effective_rank:3d}   "
                f"E_ritz={np.array2string(E_tracked, precision=10)}"
            )
            if n % print_every == 0:
                e_elec = float(E_tracked[0])
                e_nuc = H.data.e_nuc
                t_iter = time.perf_counter() - t_iter_start
                sep = "─" * 48
                print(
                    f"  {sep}\n"
                    f"  iter {n}\n"
                    f"  solve time:        {t_iter:.1f} s\n"
                    f"  electronic energy: {e_elec:.10f} Ha\n"
                    f"  total energy:      {e_elec + e_nuc:.10f} Ha\n"
                    f"  {sep}"
                )

        if n > 1:
            de = np.full(k_full, np.inf)
            valid = ~np.isnan(E_save[:k_full])
            de[valid] = np.abs(E_save[:k_full][valid] - E_all[:k_full][valid])
            energy_ok = de < eps
        else:
            energy_ok = np.zeros(k_full, dtype=bool)

        E_save = np.full(nroots_total, np.nan)
        E_save[:k_full] = E_all[:k_full]

        candidates = []
        residual_norms = {}

        for r in range(k_avail):
            is_tracked = r < nroots
            if converged[r]:
                continue

            pk, pv = psi_all[r]
            dist.normalize_inplace(pv)

            T = math.ceil(growth_factor * last_contrib_size[r])
            delta = min(delta_max, max(delta_min, 0.1 / T))

            t0 = time.perf_counter()
            res_keys, res_vals = builder.pcr_residual(pk, pv, E_all[r], delta)
            t_pcr = time.perf_counter() - t0
            if not ignore_res:
                residual_norms[r] = dist.norm(res_vals)

            t0 = time.perf_counter()
            res_keys, res_vals = dist.truncate_topk(res_keys, res_vals, T)
            t_trunc = time.perf_counter() - t0

            dist.normalize_inplace(res_vals)
            candidates.append((r, (res_keys, res_vals)))

            if verbose:
                tag = "buffer" if not is_tracked else "root"
                norm_str = f"|r|_pretrunc={residual_norms[r]:.3e}  " if not ignore_res else ""
                print(
                    f"         {tag} {r}: delta={delta:.2e}  T={T}  "
                    f"{norm_str}"
                    f"t_pcr={t_pcr * 1e3:.1f}ms  t_trunc={t_trunc * 1e3:.1f}ms"
                )

        for r in range(k_full):
            if converged[r]:
                continue
            if ignore_res:
                if energy_ok[r]:
                    converged[r] = True
                continue

            res_norm = residual_norms.get(r)
            if res_norm is None:
                continue

            hist = residual_history[r]
            hist.append(res_norm)
            if len(hist) > plateau_window:
                hist.pop(0)
            plateaued = len(hist) == plateau_window and (
                max(hist) - min(hist) < plateau_rel_tol * max(hist[-1], 1e-300)
            )

            if energy_ok[r] and (res_norm < tol_residual or plateaued):
                converged[r] = True
                if verbose and plateaued and res_norm >= tol_residual:
                    print(
                        f"         slot {r} converged via residual-plateau "
                        f"detection (residual stuck at {res_norm:.3e}, "
                        f"above tol_residual={tol_residual:.3e} but not "
                        f"decreasing -- likely a truncation-induced floor)"
                    )

        if require_buffer_convergence:
            all_done = (
                k_avail >= nroots_total and np.all(converged[:k_full]) and k_full == nroots_total
            )
        else:
            all_done = k_avail >= nroots and np.all(converged[:nroots])

        if all_done or n >= max_iter or not candidates:
            E_out, psi_out = _select_bottom_k(E_all, psi_all, nroots)
            return (
                E_out,
                [dist.gather_vector(k, v) for k, v in psi_out],
                dim,
                history,
            )

        accepted = list(candidates)
        n_basis_after_growth = len(builder.basis) + len(accepted)
        do_restart = n_basis_after_growth > space_cap

        t0 = time.perf_counter()
        if do_restart:
            n_basis_before = len(builder.basis)
            builder = _restart_subspace_mpi(H, dist, backend, psi_all, k_full, accepted)
            for slot_idx, vec in accepted:
                last_contrib_size[slot_idx] = dist.global_count(vec[0])
            history[-1]["restarted"] = True
            if verbose:
                print(
                    f"         ** restart **  n_basis {n_basis_before} -> "
                    f"{len(builder.basis)}  (cap={space_cap})"
                )
        else:
            for slot_idx, vec in accepted:
                builder.add_basis_vector(vec)
                last_contrib_size[slot_idx] = dist.global_count(vec[0])
        t_add_basis = time.perf_counter() - t0

        if verbose:
            print(
                f"         t_add_basis={t_add_basis * 1e3:.1f}ms  "
                f"t_Hmat={t_hmat * 1e3:.1f}ms   t_eig={t_eig * 1e3:.1f}ms   "
                f"t_ritz={t_ritz * 1e3:.1f}ms   t_sort={t_sort * 1e3:.1f}ms"
            )

        if nroots_total > 1:
            psi_ritz_prev = psi_all
        n += 1
