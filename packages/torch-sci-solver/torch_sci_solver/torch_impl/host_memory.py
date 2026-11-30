"""Observe host memory and coordinate cache budgets across ranks on each host."""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import os
import socket
from pathlib import Path

import psutil
import torch
import torch.distributed as dist


def host_memory_snapshot() -> dict[str, int]:
    """Respect physical availability and Linux cgroup ancestors when present.

    On systems without cgroups, use portable psutil host/process observations.
    No scheduler environment, cluster paths or GPU architecture is required.
    """
    memory = psutil.virtual_memory()
    available, limit, current = int(memory.available), int(memory.total), 0
    directories = [Path("/sys/fs/cgroup")]
    membership = Path("/proc/self/cgroup")
    if membership.exists():
        for line in membership.read_text().splitlines():
            hierarchy, controllers, relative = line.split(":", 2)
            root = Path("/sys/fs/cgroup") if hierarchy == "0" else Path("/sys/fs/cgroup/memory")
            if hierarchy == "0" or "memory" in controllers.split(","):
                directory = root / relative.lstrip("/")
                while directory.is_relative_to(root):
                    directories.append(directory)
                    if directory == root:
                        break
                    directory = directory.parent
    peak = 0
    for directory in set(directories):
        for maximum, usage, high in [
            ("memory.max", "memory.current", "memory.peak"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes", "memory.max_usage_in_bytes"),
        ]:
            max_path, used_path = directory / maximum, directory / usage
            if not max_path.exists() or not used_path.exists():
                continue
            text = max_path.read_text().strip()
            if text == "max":
                continue
            bound, used = int(text), int(used_path.read_text())
            if bound <= limit:
                limit, current = bound, used
                peak_path = directory / high
                peak = int(peak_path.read_text()) if peak_path.exists() else used
            available = min(available, max(0, bound - used))
    affinity = (
        len(psutil.Process().cpu_affinity())
        if hasattr(psutil.Process, "cpu_affinity")
        else (os.cpu_count() or 1)
    )
    for directory in set(directories):
        quota_path = directory / "cpu.max"
        if quota_path.exists():
            quota, period = quota_path.read_text().split()
            if quota != "max":
                affinity = min(affinity, max(1, (int(quota) + int(period) - 1) // int(period)))
    return {
        "available_bytes": available,
        "limit_bytes": limit,
        "current_bytes": current,
        "peak_bytes": peak,
        "rss_bytes": psutil.Process().memory_info().rss,
        "cpu_affinity_count": affinity,
    }


class HostCacheBudget:
    """Share safe host headroom among ranks, rebalancing at collective matvec boundaries."""

    def __init__(self, noncache_peak_bytes: int = 0) -> None:
        """Reserve measured future non-cache growth plus 20% of the effective host limit."""
        self.noncache_peak_bytes = int(noncache_peak_bytes)
        self.hosts: list[str] | None = None

    def can_admit(self, nbytes: int) -> bool:
        """Recheck actual headroom before cold construction between collective updates."""
        snapshot = host_memory_snapshot()
        return snapshot["available_bytes"] - nbytes >= snapshot["limit_bytes"] // 5

    def allowance(self, resident: int, demand: int, group: dist.ProcessGroup | None = None) -> int:
        """Return this rank's share without collectives inside unequal kernel loops."""
        snapshot = host_memory_snapshot()
        values = [
            snapshot["available_bytes"],
            snapshot["limit_bytes"],
            snapshot["current_bytes"],
            snapshot["rss_bytes"],
            resident,
            demand,
            self.noncache_peak_bytes,
        ]
        if not dist.is_initialized():
            records, index = [values], 0
        else:
            count = dist.get_world_size(group)
            index = dist.get_rank(group)
            if self.hosts is None:
                self.hosts = [""] * count
                dist.all_gather_object(self.hosts, socket.gethostname(), group=group)
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if dist.get_backend(group) == "nccl"
                else torch.device("cpu")
            )
            value = torch.tensor(values, dtype=torch.int64, device=device)
            gathered = [torch.empty_like(value) for _ in range(count)]
            dist.all_gather(gathered, value, group=group)
            records = [
                v.cpu().tolist()
                for i, v in enumerate(gathered)
                if self.hosts[i] == self.hosts[index]
            ]
            index = sum(self.hosts[i] == self.hosts[dist.get_rank(group)] for i in range(index))
        used = sum(v[4] for v in records)
        limit = min(v[1] for v in records)
        current = max(v[2] for v in records) or sum(v[3] for v in records)
        future = max(0, max(v[6] for v in records) - max(0, current - used))
        pool = max(0, min(v[0] for v in records) + used - limit // 5 - future)
        wants = [max(v[4], v[5]) for v in records]
        if not sum(wants):
            return pool // len(records)
        # Distribute the whole safe pool in proportion to observed working sets.
        return pool * wants[index] // sum(wants)
