# Truncated Davidson

Our sparse selected-CI solver applies the Hamiltonian without forming a dense
matrix. Each iteration retains the largest CI amplitudes, and RDMs are built on
the nonzero support. It supports real or complex Hermitian integrals, spatial
and spinless bases, multiple roots and one batch per call, on CPU or GPU.

The algorithm follows the truncated Davidson scheme of
[Cotton, 2022, J. Chem. Phys.](https://doi.org/10.1063/5.0115796).

## Usage

```python
from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.hamiltonian import HamiltonianData

ham = HamiltonianData.from_fcidump("FCIDUMP")
solver = create_solver(
    "truncated_davidson",
    symmetrize_spin=False,
    hamiltonian=ham,
    nroots=1,
    eps=1e-4,
    max_cycle=50,
    growth_factor=2.0,
    backend="numba",
)
results = solver.compute_energy(ci_strs_batches=[(strs_a, strs_b)])
```

`strs_a` and `strs_b` define the input product basis. `delta_min` and `delta_max`
control truncation thresholds; `growth_factor` controls support growth.
`davidson_block_size` enables restarts; `None` leaves the subspace unbounded.

## Settings and discovery

Every constructor setting is accepted by `create_solver(...)`, so a workflow can
pass them through `solver_init_kwargs`. `solver.config` returns the full setting
set as a JSON-friendly dict, `solver.capabilities()` reports the supported bases,
backends, kernels and distributed modes, and `solver.preflight(ci_strs, nelec)`
returns the resolved device/kernel and per-batch dimensions without solving.

The numerical settings can also be overridden for one call:
`n_extra_roots`, `eps`, `tol_residual`, `max_cycle`, `delta_max`, `delta_min`,
`growth_factor`, `precomputed_diag`, `lindep_cutoff`, `plateau_window`,
`plateau_rel_tol`, `require_buffer_convergence`, `davidson_block_size`,
`ignore_res`, `print_every` and `add_reference_determinant`. Structural settings
(`backend`, `device`, `kernel`, `dtype`, `chunk_size`, `distributed`, `nroots`)
are fixed at construction. An unknown per-call keyword raises rather than being
ignored.

## Supported paths

- **Real spatial TPB:** independent alpha/beta strings with real integrals; the
  original path, unchanged.
- **Complex Hermitian spatial TPB:** complex `hcore`/`eri` are detected
  automatically. Amplitudes and RDMs stay complex; reported energies are real.
- **Spinless flat spin-orbital:** a scalar `nelec=N`, flat determinant strings
  and `nmo` spin orbitals with complex Hermitian integrals, covering GHF, SOC
  and generalized-spinor Hamiltonians. Amplitudes are flat and the 1-RDM is
  `(nmo, nmo)`. A scalar `nelec` with real integrals raises `ValueError`.
- **Collinear flat-spinless:** a flat basis whose determinants split at
  `nmo // 2` into fixed up/down half occupations, under a spin-conserving
  Hamiltonian, is solved by the same flat spinless path.
- **GDB pair list:** `mode="gdb"` reads parallel `(strs_a, strs_b)` arrays as
  explicit determinant pairs, deduplicated and lexicographically sorted. This
  path runs on `backend="cpp"` and `"numba"` (CPU, real or complex integrals,
  including the MPI transport) and `backend="torch"` (CPU, CUDA and torch
  distributed). A full Cartesian product fed as pairs reproduces the TPB
  solve. Results are returned as a `PairSCIState` in torch-sci's
  interleaved-Wick pair convention (the CPU solves are converted from their
  spin-block convention when packed); RDMs come from the pair engine and are
  spin-summed the same way as the general-algebra GDB path.

## GDB usage

```python
from sci_solvers.energy_solvers.factory import create_solver

solver = create_solver(
    "truncated_davidson",
    symmetrize_spin=False,
    backend="torch",
    mode="gdb",
    nroots=2,
)
results = solver.sci_solver_callable_eigen_states(
    [(strs_a, strs_b)], hcore, eri, norb, (n_alpha, n_beta)
)
```

`strs_a[i]` and `strs_b[i]` form one determinant; the pair list is deduplicated
and sorted as a pair (do not sort the two arrays independently). Use
`backend="torch"` for GPU solves or the torch `gloo`/`nccl` transport, and
`backend="cpp"` or `"numba"` for the CPU pair kernels (real or complex,
including the MPI transport). Each result carries a `PairSCIState` whose flat
amplitudes align with its `ci_strs_a` / `ci_strs_b`. Under MPI, GDB pair
indices are partitioned across ranks exactly like TPB on both CPU backends.

## Spinless usage

```python
from sci_solvers.energy_solvers.factory import create_solver

solver = create_solver(
    "truncated_davidson",
    symmetrize_spin=False,
    backend="numba",
    nroots=2,
)
results = solver.sci_solver_callable_eigen_states([det_strings], hcore_so, eri_so, nmo, n_elec)
```

`det_strings` are flat int64 occupation bitmasks over the `nmo` spin orbitals
and `n_elec` is the scalar total particle number. Each returned root carries a
`SpinlessSCIState` with flat amplitudes. Spinless solves are called through
`sci_solver_callable_eigen_states`, not `compute_energy`.

The flat basis is used verbatim: there is no alpha/beta Hartree-Fock reference
to inject, so `add_reference_determinant` has no effect here. A single-root
solve starts from the first determinant in the batch, which matters for a
collinear basis whose determinant sectors the Hamiltonian does not couple.

## Backends

`backend="auto"` is the default: it uses the optional C++ extension when it is
built, otherwise numba on the CPU for every path including GDB (torch is
selected explicitly, or automatically for the `gloo`/`nccl` transport). With
MPI it stays on the CPU backends instead of selecting torch. `"cpp"`
uses the C++ extension, built during installation when a compiler is available;
requesting it without a built extension raises `ImportError`. The C++ kernels
support real and complex128 integrals, the spatial/spinless paths, GDB
pair-list mode, and both the single-process and MPI-distributed drivers.
`"numba"` and `"torch"` can be selected explicitly; numba is the CPU fallback
when the extension is unavailable.

`backend="torch"` runs on `device`, which defaults to `"auto"`: CUDA when a GPU
is available, otherwise CPU (`"cpu"`/`"cuda"` are honored; `"mps"` is rejected
because the backend uses float64/complex128):

```python
from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.hamiltonian import HamiltonianData

ham = HamiltonianData.from_fcidump("FCIDUMP")
solver = create_solver(
    "truncated_davidson",
    symmetrize_spin=False,
    hamiltonian=ham,
    backend="torch",
    device="cuda",
)
results = solver.compute_energy(ci_strs_batches=[(strs_a, strs_b)])
```

It is fully sparse: it never allocates a dense CI vector or a dense Hamiltonian,
and it generates determinant connections in chunks. `chunk_size` bounds the
torch backend's scratch memory. The integral bundles, Slater-Condon evaluators,
on-the-fly diagonals and the flat spinless excitation stream come from
`torch_sci_solver`; only the sparse container, connection chunking and Davidson
driver are local.

`kernel` selects the connection kernel for `backend="torch"`. `"auto"` (default)
uses the Triton entry kernels on CUDA when Triton is importable and the batched
torch evaluators otherwise; `"torch"` always uses the batched evaluators. An
explicit `"triton"` without CUDA/Triton raises instead of silently falling back.
The Triton path remaps each connection chunk onto local source/target arrays, so
it stays sparse. `device` and `kernel` apply only to this backend, and its
arithmetic follows the integrals (`float64` or `complex128`); `"numba"` and
`"cpp"` stay on the CPU.

### Distributed sparse state vector

`backend="torch"` can split the flat determinant index across ranks while
keeping every rank's portion sparse: each rank owns a contiguous slice, routes
its connection contributions to the owning rank, and holds only its slice until
the final all-gather. Results are replicated, so every rank returns the same
energies and amplitudes.

Local CPU runs can spawn the ranks in-process (no launcher needed):

```python
solver = create_solver(
    "truncated_davidson",
    symmetrize_spin=False,
    hamiltonian=ham,
    backend="torch",
    distributed={"world_size": 2, "backend": "gloo"},
)
results = solver.compute_energy(ci_strs_batches=[(strs_a, strs_b)])
```

On a cluster (including Vela), launch the same script with torchrun:

```bash
torchrun --standalone --nproc-per-node=2 script.py
```

with `distributed={"backend": "gloo"}` on CPU or
`distributed={"backend": "nccl"}` on one GPU per rank. `distributed=True`
auto-selects all visible CUDA devices when at least two are present, otherwise
the launcher's `WORLD_SIZE` (a world size of one is a no-op). A dict also
accepts `device_ids`, `master_addr`, `master_port`, `init_method` and
`timeout`; other torch-sci distributed options (tile, checkpoint, hand-back,
matvec) are rejected rather than ignored. On gloo, `kernel="auto"` resolves to
the torch evaluators and an explicit `"triton"` raises.

### MPI distributed CPU solve

The CPU `"cpp"` and `"numba"` backends have their own mpi4py transport, which
partitions the flat determinant (or GDB pair) index across `MPI.COMM_WORLD`
with the same sparse state-vector algorithm: each rank enumerates connections
for its own slice, routes them to the owning rank, and keeps only its slice
until the final all-gather. Energies, amplitudes and RDMs are replicated, so
every rank returns the same result. It covers real and complex TPB, the
spinless `(N, 0)` embedding (including collinear bases) and GDB pair lists;
the torch `gloo`/`nccl` transport is unchanged and selected by its own
`"backend"` value.

```python
solver = create_solver(
    "truncated_davidson",
    symmetrize_spin=False,
    hamiltonian=ham,
    backend="auto",
    distributed={"backend": "mpi"},
    nroots=2,
)
results = solver.sci_solver_callable_eigen_states([(strs_a, strs_b)], hcore, eri, norb, nelec)
```

Launch the script with an MPI launcher:

```bash
mpiexec -n 2 python script.py      # or: srun -n 2 python script.py
```

`distributed="mpi"` is the shorthand. Rank and world size always come from
`MPI.COMM_WORLD`; the dict may carry `world_size` as a consistency check (it
must match) and rejects any other key rather than ignoring it. A world size of
one falls back to the ordinary single-process solve.

With `backend="auto"`, an MPI request resolves to `"cpp"` when the optional
extension is built and otherwise to `"numba"` for every path, including GDB.
The torch backend is reserved for the separate `gloo`/`nccl` transport;
requesting MPI with `backend="torch"` raises rather than silently changing
engines. `mpi4py` is imported lazily; if it or a working MPI
runtime is unavailable, only an MPI solve raises an `ImportError` naming
`mpi4py` and the launcher command.

`spin_sq` has no native effect. `symmetrize_spin` performs post-solve amplitude
symmetrization rather than spin projection.

See the [API](../api/sci_solvers/energy_solvers/truncated_davidson_solver/solver.md)
for signatures and the [Davidson paper](https://doi.org/10.1016/0021-9991(75)90065-0)
for the underlying eigensolver.
