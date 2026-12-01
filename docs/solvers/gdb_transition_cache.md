# Experimental GDB transition-plan cache

Repeated GDB matvecs can reuse same-spin double-excitation destinations, source
indices, exact integral/sign factors and spectator parity masks. The input vector
and matvec output are not cached. Plans live in CPU RAM; only the active slice
is uploaded to the GPU. The feature is disabled by default.

```python
from torch_sci_solver.torch_impl.qiskit_adapter import TorchSCISolver
import torch

solver = TorchSCISolver(
    mode="gdb",
    device="cuda",
    dtype=torch.float64,
    matvec_impl="triton",
    gdb_kwargs={
        "block_matvec": "on",
        "transition_cache_bytes": 256 << 20,
        "transition_workspace_bytes": 16 << 20,
    },
)
```

`transition_cache_bytes` bounds resident cached tensor payloads in CPU RAM;
`None` or `0` disables caching. An integer selects a per-rank byte cap. `"auto"`
uses a coordinated host-memory pool based on portable psutil observations and
standard Linux cgroup limits/usage when present. It reserves 20% of the effective
limit and anticipated non-cache growth; `transition_noncache_peak_bytes` can
supply a measured whole-host baseline peak. Ranks on the same host divide one
pool and rebalance according to observed plan demand at collective matvec
boundaries. Budgets can shrink under pressure, evicting entries as necessary.
There is no Vela, COS or scheduler dependency in the package.

`transition_workspace_bytes` bounds the payload of one uploaded GPU chunk and
defaults to 16 MiB. CPU plans can exceed this cap: upload/application partitions
CSR destination rows, splitting even one oversized row into sequential pieces.
Cold factor/mask construction is also chunked using a conservative temporary
estimate. Neither cap bounds total process/GPU memory. Fixed CPU budgets keep
the retain-what-fits policy; automatic budgets can evict on shrinkage.

`fused_singles=True` is a separate opt-in in `gdb_kwargs`, requiring the same
real CUDA Triton block path. It computes occupied-orbital contractions directly
in an output-owned Triton kernel, avoiding excitation-by-spectator intermediates.
It supports full, owned-row, structural and staged tile layouts. Both options
are disabled by default and can be enabled independently or together.

`fused_plan_construction=True` is another opt-in in `gdb_kwargs`. One Triton kernel reads the
moving-spin strings and ERI and produces the exact same-spin doubles factors
and spectator XOR masks. This replaces determinant interleaving and the
per-orbital PyTorch operations used by the ordinary constructor. It supports
real FP32/FP64, dense or compact ERIs with their actual strides, and strings
spanning multiple 64-bit limbs. NVIDIA builds reuse the native `popc.b64`
primitive. It can be used with or without CPU caching and combines with fused singles.

With `transition_cache_bytes=0` or `None`, bounded batches stay on GPU: the
builder produces factors and masks, a compact CSR row map groups the moves,
and the apply kernel consumes each batch before releasing it. Sparse rows and
rows spanning batches are supported without atomics. No CPU plans, content
hashes or plan transfers are used. `transition_workspace_bytes` defaults to
16 MiB and bounds factors, masks, row IDs, counts and offsets in this path;
input move tables, library scratch space and total solver memory are separate.

```python
gdb_kwargs = {
    "block_matvec": "on",
    "transition_cache_bytes": 0,
    "transition_workspace_bytes": 16 << 20,
    "fused_singles": True,
    "fused_plan_construction": True,
}
```

With CPU caching enabled, the fused builder runs on admitted cold misses:

```python
gdb_kwargs = {
    "block_matvec": "on",
    "transition_cache_bytes": "auto",
    "transition_workspace_bytes": 16 << 20,
    "fused_plan_construction": True,
}
```

The fused builder keeps the ordinary constructor's move batch size. Its
factor/mask output chunks fit within `transition_workspace_bytes` and are
released after copying into the CPU plan. CSR grouping, move enumeration,
cache admission/content checks, CPU payload size and warm plan application
retain their existing behavior. Entries that cannot be admitted use the
ordinary uncached path. This option targets cold construction time and its
temporary GPU allocations; an already-cached plan skips construction entirely.
It is disabled by default. End-to-end performance depends on basis structure,
working-set coverage and transfer costs.

The cache is scoped to one fixed-basis solve. Content hashes validate regenerated
move tables and moving-spin strings. ERI replacement or in-place modification
invalidates cached factors. Full, local, structural and staged-tile block layouts
share the implementation. Complex arithmetic, CPU execution and the streamed
GDB path reject an explicit cache request.

The CPU plan stores only CSR offsets, source indices, factors and parity masks.
It retains no GPU tensors. It is separate from `move_cache_bytes`, which controls
the existing move-table memos; enabling CPU plans does not relocate those memos.
The tiled operator can still retain GPU move tables under its existing policy.

Cache counters are available in `solver.stats["gdb_transition_cache"]` after
Davidson, with one entry per cached subspace on the reporting process. Each
entry reports resident/budget bytes, hits, misses, skipped admissions,
invalidations, evictions, peak resident payload, observed working-set bytes and uploaded bytes. Local operators also expose these counters
through their `_transition_cache.stats()` method. Cache bytes exclude Python
metadata, total process RSS and construction temporaries; uploaded bytes count
the active plans copied on cache hits. Uncached fused construction also reports
its construction counters here, with zero CPU residency, lookups and uploaded
bytes. Its construction peak includes the compact row metadata.
Fused construction additionally reports `fused_construction_chunks`,
`fused_construction_moves` and `gpu_peak_construction_bytes`. The last counter
bounds the factor/mask output payload of one construction chunk, not total GPU
memory.

## Existing prototype evidence

An earlier KernelFoundry-guided prototype was measured on one exclusive
A100-SXM4-80GB, with molecule 751, 60 spatial orbitals, 41+41 electrons,
120 combined bits and 9,678 selected pairs. Results aggregate three random
inputs. These are full instrumented matvecs, not diagonalizations.

| Precision | Warm reference mean | Warm prototype mean | Paired speedup | Maximum CPU plans |
|---|---:|---:|---:|---:|
| FP32 | 7.15 s | 2.57 s | 2.78× | 124.4 MiB |
| FP64 | 7.54 s | 3.59 s | 2.11× | 133.5 MiB |

The first application was slower: reference/prototype means were 7.99/8.74 s
for FP32 and 8.63/10.32 s for FP64. GPU peaks were effectively unchanged.
Both warm implementations excluded snapshot capture; the reference was also
warmed. All plan lookups hit within a 256 MiB CPU cache. The measured warm call
repeated the same vector; content checks and CPU-to-GPU uploads were included.

Those numbers describe the prototype, which also retained raw excitation
indices. This integration compacts the plans, changes admission policy and
scopes state to each solver/operator; its GPU performance has not been measured.
KernelFoundry supplied the canonical task, frozen reference and correctness
fixtures. The explicit CCC runner collected timings and non-root Nsight software
instruction feedback; the full MCP build-and-test/evolution pipeline was not run.

## Memory and performance limits

The active-plan cap is not a bound on total GPU memory. Enumeration and cold
plan construction still use GPU tensors; existing basis helpers, singles,
Davidson vectors and communication buffers can determine the peak. CPU caching
does not establish protection against OOM. A larger working set can produce
many uncached slices, and concurrent rank uploads can compete for host bandwidth.
The 1M/10M full-diagonalization speedup, convergence, CPU/GPU peaks and actual
multi-GPU performance remain unverified.

The first end-to-end grid and submission/report commands are documented in
[triton_gdb](../../triton_gdb/README.md). The first grid uses the ordinary
PyTorch constructor; fused factor/mask construction is available as an explicit
opt-in for subsequent experiments.
