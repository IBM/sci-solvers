# GDB Triton kernels

For real CUDA block GDB calculations, the Triton backend uses fused singles
contractions and fused doubles factor construction automatically. No per-kernel
enable switches are needed. The default `matvec_impl="auto"` selects Triton for
real FP32/FP64 on NVIDIA CUDA, including distributed workers. The existing block
policy starts at exactly 1M pairs and retains its group and byte gates; smaller
or unsuitable explicit bases use the streamed path. Structural bases use blocks.

If Triton is unavailable, automatic GDB selection uses PyTorch batched matvecs
and logs a terminal warning that diagonalization may be substantially slower.
The `matvec_impl` setting controls matvec arithmetic, move discovery and connectivity.
`"torch"` selects the vectorized Torch backend and disables all custom Triton
kernels throughout the solver. `"triton"` enables supported CUDA kernels with the
existing per-channel portable fallbacks. `"auto"` resolves to one of these backends.
`"batched"` is identical to `"torch"` but deprecated.

The singles kernel contracts occupied orbitals directly into owned outputs,
avoiding excitation-by-spectator intermediate tensors. Its floating-point
arithmetic follows the selected solver dtype, including FP32 accumulation for
FP32 inputs. The doubles constructor
reads moving-spin strings and integrals directly, producing exact factors and
spectator parity masks. Bounded batches are applied on GPU and released; empty
destination rows use a compact row map.

The doubles factor workspace is bounded to 16 MiB. This bound covers factors,
masks and row metadata; excitation enumeration, library scratch allocations and
Davidson storage have separate memory requirements. The existing
`gdb_kwargs["budget_bytes"]` controls enumeration budgets.

CPU and complex calculations retain their supported arithmetic paths. The
portable `matvec_impl="torch"` backend remains available. Existing move-table
memoization budgets are independent of these kernels.

With the Triton backend on NVIDIA CUDA, single-spin single and double moves are
also discovered with Triton. Small target sets use exact XOR/popcount comparisons;
larger target sets use fused candidate generation and membership lookup. Both paths share
orbital-position and emission utilities and preserve the portable move order,
including signed and multi-limb bitstrings. Position/count workspace is batched
within 16 MiB; surviving move tables and sorting scratch have separate costs.
Integer discovery is independent of the matvec's floating-point dtype. CPU,
other GPU backends and unavailable Triton retain the portable enumerators.

Explicit CUDA GDB and flat spinless bases with the Triton backend use bounded exact
connectivity analysis. Single-spin singles and doubles use the same position/popcount utilities
as matvec enumeration. Shared-spectator intersections and alpha--beta membership
checks join genuine determinant endpoints directly into an in-place forest.
No excitation labels, integral factors or adjacency graph are stored.
Integer connectivity also applies to complex Hamiltonians when Triton is explicitly selected.

Root-only atomic hooks always attach a higher root to a lower root, with path
shortening and redundant-atomic suppression. Channels process singles first,
then same-spin doubles, then alpha--beta doubles. Each undirected edge is
discovered on one rank; ranks merge the transitive union of their forests at
common checkpoints. A globally connected forest allows immediate termination.
Otherwise every excitation channel is exhausted before component labels are
returned. Per-rank budgets are reduced to a common chunk size so that collective
checkpoints match, including on ranks with no remaining source work.

The forest remains one int64 word per determinant. Distributed merging reuses
two further int64 arrays, released between checkpoints and discovery. Discovery
scratch is capped by the enumeration budget and 16 MiB; no edge-count-dependent
payload is retained. Component labels preserve the portable ordering, swap
projection and singleton flags, using prefix scans instead of sorting. These
bounds do not cap total solver memory. A collective headroom check defers to the
portable bounded path if the native workspace is unavailable.

On CPU and unsupported backends, a bounded positive certificate precedes the
portable full disconnected-component analysis. It starts from the conventional
Hartree--Fock determinant when present, otherwise an existing basis row. This does
not change Davidson's initial vector. A direct-neighbor pass can prove connectivity
immediately; otherwise a frontier search uses exact whole-row popcounts, optionally
screened by five disjoint bit projections. The certificate uses NumPy on CPU and
native NVIDIA probes when the exact native analysis has deferred and the backend
permits Triton. Batched CUDA runs defer directly to the full Torch component analysis.

The search only skips component analysis after proving all rows connected through
existing determinants. Limited work, insufficient memory or an incomplete traversal
retains the full check and its disconnected-block solves. Alpha--beta projector
merging remains exact in both analysis paths. No reference is inserted and no basis is pruned.
Ranks share reached masks and must agree on every skip decision. Scratch is capped
by the enumeration budget and 256 MiB, with a smaller transient index cap and a GPU
headroom check. Structural product bases retain their existing component analysis.
