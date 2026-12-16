"""Distributed sparse state-vector support for the truncated Davidson torch backend.

The global flat determinant index ``[0, dim)`` is partitioned contiguously with
torch-sci's :func:`~torch_sci_solver.torch_impl.distributed_davidson.partition_vector`;
every rank stores only keys in its ``[start, stop)`` block. Keys stay global and
sorted, so the per-rank sparse vectors use the same compact representation as
the single-process solver.

Connection chunks are enumerated locally from owned sources and then routed to
the owning rank in one variable-size exchange (``all_to_all_single`` for keys
and real-viewed values; an all-gather + owner-filter fallback is used when the
backend rejects the exchange). Reductions use torch-sci's ``GlobalSum``;
truncation gathers the padded local residual supports and every rank computes
the same deterministic global top-k by ``(|value| descending, key ascending)``,
then keeps its own entries. The final Ritz vectors are all-gathered once at the
end, so every rank returns the same replicated result.

Launch modes mirror torch-sci: an already initialized ``torch.distributed``
group (primary, e.g. Vela/torchrun), an external launcher detected through
``WORLD_SIZE``, or an in-process ``torch.multiprocessing`` spawn with a
``file://`` rendezvous for local multi-process runs.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as ptdist
from torch_sci_solver.torch_impl.distributed_davidson import GlobalSum, partition_vector
from torch_sci_solver.torch_impl.distributed_solver import (
    _rank_device,
    parse_distributed_config,
)

#: torch-sci distributed options this backend does not implement. They are
#: rejected when explicitly requested instead of being silently dropped.
_UNSUPPORTED_OPTIONS = (
    "tile",
    "exchange_bytes",
    "hand_back_bytes",
    "hand_back_dir",
    "checkpoint_dir",
    "checkpoint_every",
    "checkpoint_resume",
    "budget_bytes",
    "worker_startup_timeout_s",
)


def _tb():
    """The torch backend module (lazy: it imports this module at load time)."""
    from sci_solvers.energy_solvers.truncated_davidson_solver import (  # noqa: PLC0415
        torch_backend,
    )

    return torch_backend


def _env_world_size() -> int:
    """World size announced by an external launcher (torchrun/srun)."""
    try:
        return int(os.environ.get("WORLD_SIZE", "1") or 1)
    except ValueError:
        return 1


def _validate_unsupported(raw: dict) -> None:
    """Reject torch-sci distributed options this backend does not implement."""
    if str(raw.get("matvec", "local")).lower() != "local":
        raise NotImplementedError(
            "distributed matvec != 'local' is not implemented by the truncated "
            "Davidson backend; drop the option."
        )
    if raw.get("tile", False) not in (False, None):
        raise NotImplementedError(
            "distributed tile layouts are not implemented by the truncated Davidson "
            "backend; the 1-D contiguous partition is used."
        )
    if str(raw.get("hand_back", "auto")).lower() != "auto":
        raise NotImplementedError(
            "distributed hand_back policies are not implemented by the truncated "
            "Davidson backend; the final sparse vectors are all-gathered instead."
        )
    if raw.get("persistent", True) is not True:
        raise NotImplementedError(
            "distributed persistent worker pools are not implemented by the "
            "truncated Davidson backend."
        )
    for key in _UNSUPPORTED_OPTIONS:
        if key in raw and raw[key] is not None and raw[key] is not False:
            raise NotImplementedError(
                f"distributed option {key!r} is not implemented by the truncated Davidson backend."
            )


def resolve_distributed_config(
    distributed: bool | dict | None,
    *,
    device: torch.device,
    cuda_device_count: int,
) -> dict | None:
    """Normalize ``distributed`` through torch-sci and reject unsupported options.

    ``distributed=True`` auto-selects all visible CUDA devices when at least
    two are present, else the launcher's ``WORLD_SIZE``; a world size of one is
    a no-op (``None``). An already initialized process group is honored even
    when the environment does not advertise a launcher world size.
    """
    raw = dict(distributed) if isinstance(distributed, dict) else {}
    _validate_unsupported(raw)
    cfg = parse_distributed_config(distributed, device=device, cuda_device_count=cuda_device_count)
    if cfg is None and distributed not in (None, False):
        # A manually initialized group (no torchrun env, fewer than two visible
        # GPUs) still selects the distributed path.
        if ptdist.is_available() and ptdist.is_initialized() and ptdist.get_world_size() > 1:
            cfg = parse_distributed_config(
                {"world_size": ptdist.get_world_size()},
                device=device,
                cuda_device_count=cuda_device_count,
            )
    if cfg is None:
        return None
    # A pre-existing group's backend decides the rank device.
    if ptdist.is_available() and ptdist.is_initialized():
        group_backend = str(ptdist.get_backend()).lower()
        if group_backend in ("gloo", "nccl"):
            cfg = dict(cfg)
            cfg["backend"] = group_backend
            if group_backend == "gloo":
                cfg["device_ids"] = None
                cfg["device_ids_explicit"] = False
            elif cfg["device_ids"] is None:
                cfg["device_ids"] = list(range(cfg["world_size"]))
                cfg["device_ids_explicit"] = False
    return cfg


# ---------------------------------------------------------------------------
# Sparse distributed state vector
# ---------------------------------------------------------------------------


class DistributedSparse:
    """Contiguous partition of the flat CI index with sparse routing/reductions."""

    def __init__(
        self,
        dim: int,
        *,
        rank: int,
        world_size: int,
        backend: str,
        device: torch.device,
        dtype: torch.dtype,
        group=None,
    ):
        """Partition ``dim`` across ``world_size`` ranks and probe the exchange."""
        self.dim = int(dim)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.backend = str(backend)
        self.device = torch.device(device)
        self.dtype = dtype
        self.group = group
        self.bounds = partition_vector(self.dim, self.world_size, self.rank)
        self.gsum = GlobalSum(group)
        starts = [
            partition_vector(self.dim, self.world_size, r).start for r in range(1, self.world_size)
        ]
        self._boundaries = torch.tensor(starts, dtype=torch.int64, device=self.device)
        self._use_all_to_all = self._probe_all_to_all()

    # -- helpers -------------------------------------------------------------

    @property
    def start(self) -> int:
        """First global index owned by this rank."""
        return int(self.bounds.start)

    @property
    def stop(self) -> int:
        """One past the last global index owned by this rank."""
        return int(self.bounds.stop)

    def _owner(self, idx: torch.Tensor) -> torch.Tensor:
        """Owning rank of each global flat index."""
        return torch.bucketize(idx, self._boundaries)

    def _all_gather_sizes(self, n_local: int) -> list[int]:
        """All-gather one local entry count from every rank."""
        local = torch.tensor([n_local], dtype=torch.int64, device=self.device)
        out = [
            torch.zeros(1, dtype=torch.int64, device=self.device) for _ in range(self.world_size)
        ]
        ptdist.all_gather(out, local, group=self.group)
        return [int(item.item()) for item in out]

    def _probe_all_to_all(self) -> bool:
        """Whether the backend supports the variable-size sparse exchange."""
        try:
            out = torch.zeros(1, dtype=torch.int64, device=self.device)
            inp = torch.ones(1, dtype=torch.int64, device=self.device)
            ptdist.all_to_all_single(out, inp, group=self.group)
        except Exception:
            return False
        return True

    def _all_entries(self, idx: torch.Tensor, val: torch.Tensor):
        """All-gather padded local sparse vectors and drop the padding."""
        sizes = self._all_gather_sizes(idx.numel())
        max_n = max(sizes)
        if max_n == 0:
            return _tb()._empty_vector(val.dtype, self.device)
        keys_pad = torch.full((max_n,), -1, dtype=torch.int64, device=self.device)
        keys_pad[: idx.numel()] = idx
        gathered_keys = [
            torch.empty(max_n, dtype=torch.int64, device=self.device)
            for _ in range(self.world_size)
        ]
        ptdist.all_gather(gathered_keys, keys_pad, group=self.group)
        keys = torch.cat(gathered_keys)
        _tb()._note_elems(keys.numel())

        if val.is_complex():
            vals_pad = torch.zeros((max_n, 2), dtype=val.real.dtype, device=self.device)
            vals_pad[: val.numel()] = torch.view_as_real(val)
            gathered_vals = [torch.empty_like(vals_pad) for _ in range(self.world_size)]
            ptdist.all_gather(gathered_vals, vals_pad, group=self.group)
            vals_all = torch.cat(gathered_vals)
            valid = keys >= 0
            return keys[valid], torch.view_as_complex(vals_all[valid])
        vals_pad = torch.zeros(max_n, dtype=val.dtype, device=self.device)
        vals_pad[: val.numel()] = val
        gathered_vals = [
            torch.empty(max_n, dtype=val.dtype, device=self.device) for _ in range(self.world_size)
        ]
        ptdist.all_gather(gathered_vals, vals_pad, group=self.group)
        vals_all = torch.cat(gathered_vals)
        valid = keys >= 0
        return keys[valid], vals_all[valid]

    def _route_all_to_all(self, idx: torch.Tensor, val: torch.Tensor):
        """Variable-size owner exchange of ``(tgt, contribution)`` entries."""
        owner = self._owner(idx)
        order = torch.argsort(owner, stable=True)
        idx = idx[order]
        val = val[order]
        counts = torch.bincount(owner, minlength=self.world_size).to(torch.int64)
        recv_counts = torch.empty_like(counts)
        ptdist.all_to_all_single(recv_counts, counts, group=self.group)
        in_sizes = [int(c) for c in counts.tolist()]
        out_sizes = [int(c) for c in recv_counts.tolist()]

        out_idx = torch.empty(sum(out_sizes), dtype=torch.int64, device=self.device)
        ptdist.all_to_all_single(
            out_idx,
            idx,
            output_split_sizes=out_sizes,
            input_split_sizes=in_sizes,
            group=self.group,
        )
        if val.is_complex():
            flat = torch.view_as_real(val).reshape(-1)
            out_flat = torch.empty(2 * sum(out_sizes), dtype=val.real.dtype, device=self.device)
            ptdist.all_to_all_single(
                out_flat,
                flat,
                output_split_sizes=[2 * n for n in out_sizes],
                input_split_sizes=[2 * n for n in in_sizes],
                group=self.group,
            )
            out_val = torch.view_as_complex(out_flat.reshape(-1, 2))
        else:
            out_val = torch.empty(sum(out_sizes), dtype=val.dtype, device=self.device)
            ptdist.all_to_all_single(
                out_val,
                val,
                output_split_sizes=out_sizes,
                input_split_sizes=in_sizes,
                group=self.group,
            )
        return out_idx, out_val

    def _owned_part(self, idx: torch.Tensor, val: torch.Tensor):
        """Keep the entries this rank owns (duplicates still merged later)."""
        keep = (idx >= self.start) & (idx < self.stop)
        return idx[keep], val[keep]

    # -- sparse vector operations -------------------------------------------

    def route(self, parts: list[tuple[torch.Tensor, torch.Tensor]]):
        """Route locally generated contributions to their owners and merge them.

        Every rank calls the exchange unconditionally, including ranks with no
        local contributions (zero-size splits), so the collectives stay in
        lockstep.
        """
        if parts:
            idx = torch.cat([p[0] for p in parts])
            val = torch.cat([p[1] for p in parts])
        else:
            idx = torch.empty(0, dtype=torch.int64, device=self.device)
            val = torch.empty(0, dtype=self.dtype, device=self.device)
        if idx.numel():
            _tb()._note_elems(idx.numel())
        if self._use_all_to_all:
            idx, val = self._route_all_to_all(idx, val)
        else:
            idx, val = self._all_entries(idx, val)
        idx, val = self._owned_part(idx, val)
        return _tb()._merge_add([(idx, val)])

    def dot(
        self,
        idx1: torch.Tensor,
        val1: torch.Tensor,
        idx2: torch.Tensor,
        val2: torch.Tensor,
    ) -> torch.Tensor:
        """Conjugate-linear sparse dot with the all-rank sum."""
        local = _tb()._sparse_dot(idx1, val1, idx2, val2)
        return self.gsum.all_reduce(local)

    def norm(self, val: torch.Tensor) -> torch.Tensor:
        """Global Euclidean norm of a distributed sparse vector."""
        local_sq = (val.abs() ** 2).sum()
        return torch.sqrt(self.gsum.all_reduce(local_sq))

    def normalize_inplace(self, val: torch.Tensor) -> None:
        """Normalize by the global norm (no-op for a (near-)zero vector)."""
        local_sq = (val.abs() ** 2).sum()
        self.gsum.all_reduce(local_sq)
        tol = _tb()._NORMALIZE_TOL
        denom = torch.where(local_sq > tol * tol, torch.sqrt(local_sq), torch.ones_like(local_sq))
        val.div_(denom.to(val.real.dtype))

    def truncate_topk(self, idx: torch.Tensor, val: torch.Tensor, target_size: int):
        """Deterministic global top-k by ``(|value| desc, key asc)``, kept locally."""
        target_size = max(int(target_size), 1)
        all_idx, all_val = self._all_entries(idx, val)
        if all_idx.numel() <= target_size:
            return idx, val
        # Total order: key ascending first, then a stable magnitude sort.
        order = torch.argsort(all_idx)
        abs_sorted = all_val[order].abs()
        order = order[torch.argsort(abs_sorted, descending=True, stable=True)]
        chosen = all_idx[order[:target_size]]
        chosen_sorted = torch.sort(chosen).values
        pos = torch.searchsorted(chosen_sorted, idx)
        pos_c = pos.clamp(max=chosen_sorted.numel() - 1)
        keep = (pos < chosen_sorted.numel()) & (chosen_sorted[pos_c] == idx)
        return idx[keep], val[keep]

    def gather_vector(self, idx: torch.Tensor, val: torch.Tensor):
        """All-gather a distributed sparse vector into the replicated full vector."""
        all_idx, all_val = self._all_entries(idx, val)
        order = torch.argsort(all_idx)
        return all_idx[order], all_val[order]

    def local_seed(self, flat: int):
        """Unit seed on the owning rank, empty elsewhere."""
        if self.start <= flat < self.stop:
            return (
                torch.tensor([flat], dtype=torch.int64, device=self.device),
                torch.ones(1, dtype=self.dtype, device=self.device),
            )
        return _tb()._empty_vector(self.dtype, self.device)

    def global_count(self, idx: torch.Tensor) -> int:
        """All-rank total number of support entries (collective)."""
        count = torch.tensor([int(idx.numel())], dtype=torch.int64, device=self.device)
        self.gsum.all_reduce(count)
        return int(count.item())

    def all_reduce_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """In-place all-rank sum through torch-sci's ``GlobalSum``."""
        return self.gsum.all_reduce(tensor)

    def column_dots(self, local_values: list[torch.Tensor], dtype: torch.dtype):
        """One all-reduce for a batch of H/S column dot products."""
        stacked = torch.stack(local_values).to(dtype)
        self.gsum.all_reduce(stacked)
        return stacked


# ---------------------------------------------------------------------------
# Launch orchestration
# ---------------------------------------------------------------------------


def _init_group(cfg: dict, *, rank: int) -> None:
    """Initialize the process group for one spawned rank."""
    ptdist.init_process_group(
        backend=cfg["backend"],
        init_method=cfg["init_method"],
        rank=rank,
        world_size=cfg["world_size"],
        timeout=timedelta(seconds=float(cfg["timeout"])),
    )


def _spawn_worker(
    rank: int,
    cfg: dict,
    rank_kwargs: dict,
    body_fn,
    result_path: str,
) -> None:
    """One spawned rank: initialize, solve, and have rank 0 save the result."""
    device = _rank_device(cfg, rank)
    if device.type == "cuda":
        # NCCL binds the group to the current device; set it before init.
        torch.cuda.set_device(device)
    _init_group(cfg, rank=rank)
    try:
        result = body_fn(rank, cfg["world_size"], device, cfg, rank_kwargs)
        if rank == 0:
            stats = dict(_tb().last_stats)
            torch.save({"result": result, "stats": stats}, result_path, pickle_protocol=4)
    finally:
        ptdist.destroy_process_group()


def _run_in_process(cfg: dict, rank_kwargs: dict, body_fn):
    """Run the body under the current (initialized or env) group."""
    rank = ptdist.get_rank()
    world_size = ptdist.get_world_size()
    device = _rank_device(cfg, rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return body_fn(rank, world_size, device, cfg, rank_kwargs)


def run_distributed(cfg: dict, rank_kwargs: dict, body_fn):
    """Execute ``body_fn`` on every rank, spawning local workers when needed.

    ``body_fn(rank, world_size, device, cfg, rank_kwargs)`` must be a
    module-level function (it is pickled for in-process spawn) and is called by
    every rank. In spawn mode the parent returns rank 0's saved result and
    merges rank 0's ``last_stats``; in the initialized-group and external
    launcher modes the result is returned in-process.
    """
    if ptdist.is_available() and ptdist.is_initialized():
        world_size = ptdist.get_world_size()
        if world_size <= 1:
            return body_fn(0, 1, _rank_device(cfg, 0), cfg, rank_kwargs)
        if int(cfg["world_size"]) != world_size:
            raise ValueError(
                f"the initialized process group has world_size={world_size}, but "
                f"distributed requested world_size={cfg['world_size']}"
            )
        return _run_in_process(cfg, rank_kwargs, body_fn)

    env_world = _env_world_size()
    if env_world > 1:
        if int(cfg["world_size"]) != env_world:
            raise ValueError(
                f"launcher WORLD_SIZE={env_world} disagrees with distributed "
                f"world_size={cfg['world_size']}"
            )
        env_rank = int(os.environ.get("RANK", "0") or 0)
        env_device = _rank_device(cfg, env_rank)
        if env_device.type == "cuda":
            # NCCL needs the current device before the group is created.
            torch.cuda.set_device(env_device)
        ptdist.init_process_group(
            backend=cfg["backend"],
            init_method="env://",
            timeout=timedelta(seconds=float(cfg["timeout"])),
        )
        try:
            return _run_in_process(cfg, rank_kwargs, body_fn)
        finally:
            ptdist.destroy_process_group()

    spawn_cfg = dict(cfg)
    with tempfile.TemporaryDirectory(prefix="truncated_davidson_dist_") as workdir:
        if spawn_cfg.get("auto_port") or spawn_cfg.get("init_method") is None:
            spawn_cfg["init_method"] = f"file://{Path(workdir) / 'rendezvous'}"
        result_path = str(Path(workdir) / "result.pt")
        torch.multiprocessing.start_processes(
            _spawn_worker,
            args=(spawn_cfg, rank_kwargs, body_fn, result_path),
            nprocs=int(cfg["world_size"]),
            start_method="spawn",
            join=True,
        )
        if not Path(result_path).exists():
            raise RuntimeError(
                "distributed workers exited without writing a result (rank 0 failed)"
            )
        saved = torch.load(result_path, weights_only=False)
    stats = saved.get("stats") or {}
    target = _tb().last_stats
    for key, value in stats.items():
        if key in target:
            target[key] = value
    return saved["result"]
