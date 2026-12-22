# `sci_solvers.torch`

A native PyTorch/Triton eigensolver for selected configuration interaction (SCI)
and sample-based quantum diagonalization (SQD). It supports CPU, CUDA and Apple
MPS, with TPB, GDB and spinless bases, real or complex integrals, and multiple roots.
The Hamiltonian-vector product builds on RIKEN's
[SBD](https://github.com/r-ccs-cms/sbd) implementation.

**Paper: [Eigensolvers for sample-based quantum diagonalization: a controlled
benchmark](https://arxiv.org/abs/2612.10528).** The paper introduces TorchSCISolver
and compares eight eigensolver backends on fixed subspaces generated from quantum
circuit samples and Hartree–Fock expansions. Please [cite it](#citation) when using
TorchSCISolver.

## Main features

- [Distributed solving: one subspace across GPUs](#feature-distributed)
- [Independent batches on multiple GPUs](#feature-multi-gpu)
- [TPB and GDB bases](#feature-tpb)
- [Complex and spinless Hamiltonians](#feature-complex-integrals)
- [Spin penalties and measurements](#feature-spin-sq-penalty)
- [Excited states](#feature-multi-root), [warm starts](#feature-warm-start)
  and [RDMs](#feature-rdms)

See the [engine API](../../docs/api/sci_solvers/torch/impl/qiskit_adapter.md)
for signatures, types and option defaults, and the
[solver guide](../../docs/solvers/torch_sci.md) for the `sci-solvers` integration.

## Install

`sci_solvers.torch` is part of the `sci-solvers` package. From a clone of the
sci-solvers repository, `uv sync` installs it in editable mode; from PyPI, use
`pip install sci-solvers`.

Import the engine from `sci_solvers.torch`. The former top-level
`torch_sci_solver` import remains a backwards-compatible alias and may be removed in a future
major release.

## Usage

`make_torch_sci_solver` returns a callable engine. The examples below assume
Hamiltonian integrals `hcore`, `eri`, orbital count `norb`, electron counts
`nelec=(n_alpha, n_beta)` and CI-string batches are loaded.

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda")
results = solver([(strs_a, strs_b)], hcore, eri, norb, nelec)
electronic_energy = results[0].states[0].energy
```

Each batch returns an `EigenStates` container with roots in ascending energy.
Energies are electronic; add the nuclear repulsion for total energies.

| Setting | GPU work |
|---|---|
| `device="cuda"` | One GPU per solve. |
| **`distributed={...}`** | **Multiple GPUs cooperate on one subspace.** |
| `devices=["cuda:0", "cuda:1"]` | GPUs diagonalize independent batches. |

<a id="feature-distributed"></a>
### Distributed GPU diagonalization (one subspace across GPUs)

Davidson vectors and matrix-vector work are partitioned across ranks. Integrals
and some lookup data remain replicated. TPB, GDB and spinless bases support this
path with real or complex integrals and single or multiple roots.

Include the following in `solve.py`, alongside your input loading, and launch with
`torchrun --standalone --nproc-per-node=8 solve.py`:

```python
import torch
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(
    mode="tpb",
    dtype=torch.float32,
    davidson_dtype=torch.float32,
    davidson_block_size=4,
    distributed={"world_size": 8, "backend": "nccl"},
)
results = solver([(strs_a, strs_b)], hcore, eri, norb, nelec)
```

The solver uses the launcher's ranks; rank 0 receives the results. For GDB, set
`mode="gdb"` and preserve the alpha/beta pairing of each determinant.
See the [capacity and timing summary](../../README.md#torchscisolver-distributed-diagonalization-one-subspace-across-gpus)
and [distributed guide](../../docs/distributed_state_vector.md) for memory settings
and checkpointing. `distributed` and `devices` are mutually exclusive.

<a id="feature-multi-gpu"></a>
### Multi-GPU independent batches

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(devices=["cuda:0", "cuda:1"])
results = solver(ci_strings, hcore, eri, norb, nelec)
solver.close()
```

Each subspace must fit on one GPU. The worker pool is reused across calls and
released by `close()`. This setting does not increase the capacity of a single solve.

## Precision

`dtype` controls Hamiltonian arithmetic and defaults to `torch.float64`.
`davidson_dtype` controls Davidson storage and defaults to the arithmetic dtype.
Set both to `torch.float32` for full FP32; use `complex128` or `complex64` for
complex Hermitian integrals. Lower precision reduces vector storage but changes
numerical accuracy and attainable residuals.

<a id="feature-fp32-davidson"></a>
To keep FP64 arithmetic with FP32 Davidson storage:

```python
import torch
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda", dtype=torch.float64, davidson_dtype=torch.float32)
```

## Tuning and memory

- `davidson_block_size` limits the Davidson subspace before restarting; `None`
  sizes it automatically. Smaller values reduce vector storage.
- `chunk_size` bounds batched matrix-vector work.
- `gdb_kwargs={"budget_bytes": ...}` bounds GDB enumeration workspace.
- `memory_budget_bytes` guides automatic workspace and Davidson sizing.

These budgets do not cap total GPU or host memory. See the
[distributed guide](../../docs/distributed_state_vector.md#capacity-and-memory)
for memory guidance and benchmark sizes.

`matvec_impl="auto"` selects the supported backend for the device and dtype.
`"triton"` requests CUDA kernels; `"torch"` selects portable PyTorch throughout,
including enumeration and connectivity. 

## Short feature examples

<a id="feature-gpu"></a>
### GPU acceleration

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda")
```

<a id="feature-mps"></a>
### Apple MPS

MPS requires FP32 or complex64 and supports single-device solving.

```python
import torch
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="mps", dtype=torch.float32)
```

<a id="feature-tpb"></a>
### TPB — tensor product basis

Independent alpha and beta string sets define a Cartesian product of dimension
`len(strs_a) * len(strs_b)`.

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda", mode="tpb")
results = solver([(strs_a, strs_b)], hcore, eri, norb, nelec)
```

<a id="feature-gdb"></a>
### GDB — general determinant basis

Parallel arrays define one determinant `(strs_a[i], strs_b[i])` per row. Preserve
this pairing; TPB's `bitstring_matrix_to_ci_strs` conversion is unsuitable for GDB.
GDB amplitudes are flat, with one entry per unique pair.

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda", mode="gdb")
results = solver([(strs_a, strs_b)], hcore, eri, norb, nelec)
```

<a id="feature-complex-integrals"></a>
### Complex integrals

Complex integrals require a complex solver dtype. Non-Hermitian Hamiltonians are
rejected.

```python
import torch
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda", dtype=torch.complex128)
```

<a id="feature-spinless"></a>
### Spinless Hamiltonian

Pass flat determinant arrays, spin-orbital integrals and a scalar particle count.
Spin penalties and S² measurements require an alpha/beta partition and are
unavailable on this path.

```python
import torch
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda", dtype=torch.complex128)
results = solver([strs], hcore, eri, nmo, n_total)
```

On a single GPU, the flat spinless Triton solver uses fused move discovery
by default for one- or two-limb bases with at least 100,000 determinants. Set `fused_moves=False` to opt out.
Standalone Triton lookup uses the same kernel for all widths of two limbs or more.

<a id="feature-spin-sq-penalty"></a>
### ⟨S²⟩ penalty

`spin_sq` targets a spin sector through a penalty. The returned energy excludes
the penalty contribution.

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda")
results = solver(ci_strings, hcore, eri, norb, nelec, spin_sq=0.0)
```

<a id="feature-measure-spin-squared"></a>
### Measure ⟨S²⟩

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda", compute_spin_squared=True)
results = solver(ci_strings, hcore, eri, norb, nelec)
spin_squared = solver.stats["spin_squared"]
```

<a id="feature-multi-root"></a>
### Excited states

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda", n_roots=4, davidson_block_size=20)
results = solver(ci_strings, hcore, eri, norb, nelec)
energies = [root.energy for root in results[0].states]
```

Every root carries amplitudes and occupancies. In TPB/GDB, full RDMs, S² diagnostics
and warm-start snapshots are ground-state only. The default missed-root check
checks warm multi-root solves for lower eigenstates that the initial vectors missed.

<a id="feature-warm-start"></a>
### Warm start

Pass one initial vector per batch, indexed by the determinants in the new basis.
`None` selects a cold start. See the
[warm-start guide](../../docs/solvers/torch_sci.md#warm-start-from-a-previous-state-init_vectors)
for projecting a previous result onto a changed basis.

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda")
results = solver(ci_strings, hcore, eri, norb, nelec, init_vectors=[previous_amplitudes])
```

<a id="feature-rdms"></a>
### 1-RDM and 2-RDM

Full RDMs require additional work and memory and are disabled by default.

```python
from sci_solvers.torch import make_torch_sci_solver

solver = make_torch_sci_solver(device="cuda", compute_full_rdm=True)
results = solver(ci_strings, hcore, eri, norb, nelec)
rdm1, rdm2 = results[0].states[0].rdm1, results[0].states[0].rdm2
```

## Tests

```console
uv run pytest packages/torch-sci-solver/tests
```

GPU tests skip when the device is unavailable. `python -m sci_solvers.torch.scripts.cuda_smoke`
checks CPU/CUDA agreement on the bundled molecular data.

## Citation

**If you use TorchSCISolver in your work, please cite our benchmark paper:**

Alex Golts et al., [*Eigensolvers for sample-based quantum diagonalization: a
controlled benchmark*](https://arxiv.org/abs/2612.10528) (2026).

```bibtex
@article{golts2026eigensolvers,
  title = {Eigensolvers for sample-based quantum diagonalization: a controlled benchmark},
  author = {Golts, Alex and
            Shoshan, Yoel and
            Levine, Yishai and
            Hamri, May and
            Born, Jannis and
            Ruch, Patrick and
            Ratner, Vadim and
            Raboh, Moshiko and
            Van Elst, Anna and
            Zipoli, Federico and
            Cadow-Gossweiler, Joris and
            Kosugi, Akihiro and
            Schaller, Joris and
            Hexter, Efrat and
            Manica, Matteo},
  year = {2026},
  eprint = {2612.10528},
  archivePrefix = {arXiv},
  primaryClass = {cs.MS},
  url = {https://arxiv.org/abs/2612.10528}
}
```
