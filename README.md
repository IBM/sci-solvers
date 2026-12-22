# sci-solvers

[![CI](https://github.com/IBM/sci-solvers/actions/workflows/ci.yml/badge.svg)](https://github.com/IBM/sci-solvers/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-Zensical-blue)](https://ibm.github.io/sci-solvers/)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://github.com/IBM/sci-solvers/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/IBM/sci-solvers/blob/main/LICENSE)

Selected configuration interaction (SCI) eigensolvers behind one interface. Given sampled
electronic configurations (for example from a quantum computer, in
[sample-based quantum diagonalization](https://github.com/Qiskit/qiskit-sqd)), each
solver diagonalizes the molecular Hamiltonian projected onto that subspace. The package
wraps external diagonalizers, provides native CPU/GPU solvers, and ships build recipes for
the external binaries. Every solver plugs into `qiskit-sqd`'s SQD loop as its
`sci_solver`, or can be called standalone on CI-string batches.

**⚡ [TorchSCISolver](https://github.com/IBM/sci-solvers/blob/main/packages/torch-sci-solver/README.md)** is our native PyTorch/Triton
solver for CPU, GPU and distributed diagonalization. Start with its feature examples,
or browse the [documentation](https://ibm.github.io/sci-solvers/) and
[Python API reference](https://ibm.github.io/sci-solvers/api/).
**Please [cite our paper](#citation) if you use the library.**

## Installation

### With uv (recommended)

Dependencies are managed with [uv](https://docs.astral.sh/uv/). From a clone of this
repository:

```console
uv sync
```

Optional backends are extras: `--extra sbd`, `--extra dice`, `--extra mpi` (mpi4py),
`--extra external-solvers` (PRIMME and SLEPc). The `fulqrum` extra is temporarily a placeholder
because upstream fulqrum depends on the vulnerable `orjson`; see the
[guide](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/fulqrum.md) for the manual
patched install. The benchmark is a group:
`uv sync --group benchmark`. `sci_solvers.torch` (code under
`src/sci_solvers/torch`) is part
of the `sci-solvers` package. Solvers that run an external binary (Dice, EVSL) need it built
first; see [`scripts/energy_solvers/README.md`](https://github.com/IBM/sci-solvers/blob/main/scripts/energy_solvers/README.md).

### With pip (from PyPI)

```console
pip install sci-solvers
```

The public API is under `sci_solvers`; its TorchSCI engine is
`sci_solvers.torch`. `torch_sci_solver` remains a backwards-compatible alias but
may be removed in a future major release.

**Extras** (`pip install "sci-solvers[<extra>]"`) install source distributions: PyPI has no
wheels for these packages, so each one builds on your computer and needs the listed
native prerequisites:

| Extra | Notes |
|---|---|
| `primme` | C compiler and BLAS/LAPACK headers (Xcode Command Line Tools on macOS) |
| `slepc` | Builds PETSc and SLEPc; real scalars only. `external-solvers` = `primme` + `slepc` |
| `mpi` | `mpi4py` for MPI runs (truncated Davidson `distributed` MPI backend); needs an MPI library and launcher. Included in `sbd` |
| `sbd` | MPI (`mpicxx`) and BLAS; the GPU build needs the NVIDIA HPC SDK. See the [SBD guide](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/sbd.md) |
| `sbd-gpu` | Prerequisite: install the CUDA 12.6 `torch` first (`pip install torch --index-url https://download.pytorch.org/whl/cu126`), which `sbd` requires. pip cannot select that index for you. The extra then installs the SBD Python bindings |
| `fulqrum` | C++/Cython with OpenMP. See the [fulqrum guide](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/fulqrum.md) (needs `cython` and `clang_omp.sh`) |

For a CPU-only `torch` (smaller than the default PyPI build), install it before `sci-solvers`:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

**Other optional dependencies:**
- **Dice:** installing the wrapper at the tested revision and building the `Dice` binary are
  described in the [Dice guide](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/dice.md).
- **EVSL:** build `libevsl` with `scripts/energy_solvers/build_evsl.sh`
  and set `SCI_SOLVERS_EVSL_LIB` to the path of the built shared library (the script prints it).
- **Benchmark:** `pip install
  "sci-solvers-benchmark @ git+https://github.com/IBM/sci-solvers#subdirectory=benchmark"`. See
  [`benchmark/README.md`](https://github.com/IBM/sci-solvers/blob/main/benchmark/README.md).
- **C++ kernel** (truncated Davidson `backend="cpp"`): the PyPI wheel has no compiled code, so
  the kernel is built by reinstalling `sci-solvers` from its source distribution with a C++
  compiler: `pip install --no-binary sci-solvers --force-reinstall --no-deps sci-solvers`.
  On macOS, `brew install libomp` first to get a multi-threaded build.

## Supported solvers

* **TorchSCISolver** (`torch_sci`) — our native PyTorch/Triton solver for CPU,
  GPU and distributed diagonalization, with TPB and GDB bases; see
  [features](https://github.com/IBM/sci-solvers/blob/main/packages/torch-sci-solver/README.md),
  [API](https://ibm.github.io/sci-solvers/api/sci_solvers/energy_solvers/torch_sci_solver/)
  and [code](https://github.com/IBM/sci-solvers/blob/main/src/sci_solvers/energy_solvers/torch_sci_solver.py).
* **PySCF** (`pyscf`) — the selected-CI reference solver
  ([Sun et al., 2020, J. Chem. Phys.](https://doi.org/10.1063/5.0006074));
  see [code](https://github.com/pyscf/pyscf).
* **SBD** (`sbd`) — RIKEN's selected-basis diagonalizer
  ([Doi et al., 2026, arXiv](https://arxiv.org/abs/2601.16637));
  see [code](https://github.com/r-ccs-cms/sbd) and
  [Python bindings](https://github.com/Qiskit/sbd-eigensolver-python).
* **Dice** (`dice`) — heat-bath CI
  ([Holmes et al., 2016, J. Chem. Theory Comput.](https://doi.org/10.1021/acs.jctc.6b00407);
  [Sharma et al., 2017, J. Chem. Theory Comput.](https://doi.org/10.1021/acs.jctc.6b01028));
  see [code](https://github.com/caleb-johnson/Dice) and
  [Qiskit wrapper](https://github.com/Qiskit/qiskit-addon-dice-solver).
* **Truncated Davidson** (`truncated_davidson`) — our sparse selected-CI implementation
  of the Davidson method ([Davidson, 1975, J. Comput. Phys.](https://doi.org/10.1016/0021-9991(75)90065-0);
  [Cotton, 2022, J. Chem. Phys.](https://doi.org/10.1063/5.0115796))
  for real or complex Hermitian integrals, on spatial, spinless and explicit
  pair (GDB) bases, with an optional fully sparse torch/GPU backend;
  see [code](https://github.com/IBM/sci-solvers/tree/main/src/sci_solvers/energy_solvers/truncated_davidson_solver) and
  [guide](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/truncated_davidson.md).
* **General-algebra solvers** — **ARPACK**, **Davidson**, **LOBPCG**, **PRIMME**,
  **SLEPc**, **EVSL** and **PySCF Davidson**, with a shared Hamiltonian reduction
  and multi-root interface. Method references and code are listed below.
* **Fulqrum** — an alternative CPU Hamiltonian builder for the general-algebra solvers,
  supporting TPB, GDB and spinless systems with real or complex integrals.
  Select it with `hamiltonian_backend="fulqrum"`; the `fulqrum` extra is temporarily a
  placeholder (upstream depends on the vulnerable `orjson`), so install a patched fulqrum
  manually as described in the
  [guide](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/fulqrum.md).
  See [code](https://github.com/qiskit-community/fulqrum).

### General-algebra solvers (multi-root)

Use `create_solver(name, nroots=k, ...)` to request the lowest `k` roots.
Read all roots with `sci_solver_callable_eigen_states(...)`; the SQD convenience
interface returns the ground state of each batch.

* **ARPACK** (`arpack`) — SciPy's matrix-free `eigsh`
  ([Lehoucq et al., 1998, SIAM](https://doi.org/10.1137/1.9780898719628);
  [Virtanen et al., 2020, Nature Methods](https://doi.org/10.1038/s41592-019-0686-2));
  see [code](https://github.com/opencollab/arpack-ng) and
  [SciPy interface](https://github.com/scipy/scipy).
* **Davidson** (`davidson`) — our matrix-free block-Davidson implementation
  ([Davidson, 1975, J. Comput. Phys.](https://doi.org/10.1016/0021-9991(75)90065-0));
  see [code](https://github.com/IBM/sci-solvers/blob/main/src/sci_solvers/energy_solvers/general_algebra_solvers/davidson.py).
* **LOBPCG** (`lobpcg`) — SciPy's block eigensolver with a diagonal preconditioner
  ([Knyazev, 2001, SIAM J. Sci. Comput.](https://doi.org/10.1137/S1064827500366124));
  see [code](https://github.com/scipy/scipy).
* **PySCF Davidson** (`pyscf_davidson`) — PySCF's fixed-space Davidson with native
  multi-root support ([Sun et al., 2020, J. Chem. Phys.](https://doi.org/10.1063/5.0006074));
  see [code](https://github.com/pyscf/pyscf).
* **SLEPc** (`slepc`) — distributed eigensolvers through `slepc4py`
  ([Hernández et al., 2005, ACM Trans. Math. Softw.](https://doi.org/10.1145/1089014.1089019));
  see [code](https://github.com/slepc/slepc). Install with `uv sync --extra slepc`.
  Complex Hermitian problems require PETSc built with complex scalars.
* **PRIMME** (`primme`) — preconditioned Davidson/JDQMR
  ([Stathopoulos and McCombs, 2010, ACM Trans. Math. Softw.](https://doi.org/10.1145/1731022.1731031));
  see [code](https://github.com/primme/primme). Install with `uv sync --extra primme`.
* **EVSL** (`evsl`) — filtered Lanczos for interval eigenvalues
  ([Li et al., 2019, SIAM J. Sci. Comput.](https://doi.org/10.1137/18M1170935));
  see [code](https://github.com/eigs/EVSL). Requires a locally built `libevsl`;
  see [build instructions](https://github.com/IBM/sci-solvers/blob/main/scripts/energy_solvers/README.md).

Install all external backends at once with `uv sync --extra external-solvers`.

The general-algebra solvers share a Hamiltonian interface and support multi-root
solving. See the [guide](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/general_algebra.md) for basis modes,
spin projection and optional backends.

### TorchSCISolver basis modes: TPB vs GDB

- **TPB** (`mode="tpb"`, default): independent alpha and beta string sets define
  their Cartesian product, of dimension `len(strs_a) * len(strs_b)`.
- **GDB** (`mode="gdb"`): parallel arrays define explicit determinant pairs
  `(strs_a[i], strs_b[i])`, of dimension `len(strs_a)` after deduplication.

For GDB, preserve the alpha/beta pairing. `bitstring_matrix_to_ci_strs` deduplicates
spin sets independently and is intended for TPB. Use
`sci_solvers.torch.diagonalize_fermionic_hamiltonian_pairs` for a GDB SQD loop.
See the [solver guide](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/torch_sci.md) for input formats and options.

### TorchSCISolver distributed diagonalization (one subspace across GPUs)

With `distributed=...`, the GPUs cooperate on **one large subspace**: Davidson
vectors and matrix-vector work are partitioned across ranks. This increases the
size of an individual diagonalization. It differs from `devices=[...]`, which
assigns independent batches to separate GPUs.

Largest completed benchmarks (1 or 8 NVIDIA A100):

| GPUs | Basis | Subspace dimension | Runtime | Peak GPU allocated | Peak host memory |
|---|---|---|---|---|---|
| **1** | **TPB** | **700 million** | **1 h** | **68 GiB** | **22 GiB** |
| **1** | **GDB** | **300 million** | **13 h** | **76 GiB** | **41 GiB** |
| **8** | **TPB** | **3 billion** | **1 h** | **70 GiB** | **127 GiB** |
| **8** | **GDB** | **1 billion** | **14 h** | **75 GiB** | **532 GiB** |

All runtimes cover the full run, including input loading, basis generation, solver
setup and result return; queueing and installation are excluded. GPU memory is
the largest PyTorch allocation peak across ranks; host memory is the whole-pod
peak.

**Hardware and system:** one or eight **NVIDIA A100-SXM4-80GB** GPUs, as shown
in the table; ground state of
transition-metal complex **molecule 751** from the
[benchmark dataset](https://zenodo.org/records/23042438): 60 spatial orbitals
(120 bits), a real Hamiltonian and **41α + 41β electrons**. Bases were generated
from Hartree–Fock excitation levels. GDB used FP32 arithmetic and Davidson storage;
TPB used FP64 arithmetic and FP32 Davidson storage. Davidson size was 20 for
single-GPU GDB, 2 for eight-GPU GDB, and 4 for TPB. All runs used residual
tolerance 5e-3.
See the [distributed guide](https://github.com/IBM/sci-solvers/blob/main/docs/distributed_state_vector.md#capacity-and-memory)
for settings and memory guidance.

To distribute one TPB subspace across eight GPUs, save the following as `solve.py`
and launch it with `torchrun --standalone --nproc-per-node=8 solve.py`.
`ci_strings.npz` contains the alpha and beta arrays `strs_a` and `strs_b`.

```python
import numpy as np
import torch

from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.hamiltonian import HamiltonianData

ham = HamiltonianData.from_fcidump("FCIDUMP")
basis = np.load("ci_strings.npz")
solver = create_solver(
    "torch_sci",
    symmetrize_spin=False,
    hamiltonian=ham,
    mode="tpb",
    dtype=torch.float32,
    davidson_dtype=torch.float32,
    davidson_block_size=4,
    distributed={"world_size": 8, "backend": "nccl"},
)
results = solver.compute_energy(ci_strs_batches=[(basis["strs_a"], basis["strs_b"])])
```

The solver uses the launcher's ranks; rank 0 receives the results.

### TorchSCISolver multi-GPU (single node, batch-parallel)

Use `devices` to diagonalize independent batches on separate GPUs:

```python
from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.hamiltonian import HamiltonianData

ham = HamiltonianData.from_fcidump("FCIDUMP")
solver = create_solver(
    "torch_sci", symmetrize_spin=False, devices=["cuda:0", "cuda:1"], hamiltonian=ham
)
```

Each subspace must fit on one GPU. This setting parallelizes batches; use
`distributed` to share a single large subspace across GPUs.

## Example usage

See [`src/examples`](https://github.com/IBM/sci-solvers/tree/main/src/examples) for runnable scripts, and
[`docs/solvers`](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/README.md) for a guide to every solver. A minimal SQD run
with the `torch_sci` solver:

```python
from qiskit_sqd.fermion import diagonalize_fermionic_hamiltonian
from sci_solvers.torch.shots import load_shots_bit_array

from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.hamiltonian import HamiltonianData

ham = HamiltonianData.from_fcidump("path/to/FCIDUMP")
solver = create_solver("torch_sci", symmetrize_spin=True, device="cuda", hamiltonian=ham)
bit_array = load_shots_bit_array("path/to/shots.pkl")

result = diagonalize_fermionic_hamiltonian(
    one_body_tensor=ham.hcore,
    two_body_tensor=ham.eri,
    bit_array=bit_array,
    samples_per_batch=512,
    norb=ham.num_orbitals,
    nelec=(ham.num_elec_a, ham.num_elec_b),
    max_iterations=3,
    sci_solver=solver.sci_solver_callable,
    max_dim=2000,
    num_batches=1,
    symmetrize_spin=True,
)

print(f"electronic energy: {result.energy:.8f} Ha")
print(f"total energy:      {result.energy + ham.e_nuc:.8f} Ha")
```

## Development

Install the dev dependencies and the pre-commit hooks once after cloning:

```console
uv sync
uv run pre-commit install
```

Run the tests (the top-level `tests/` and `packages/torch-sci-solver/tests/`):

```console
uv run pytest -v
# skip slow tests:
uv run pytest -v -m "not slow"
```

Tests that need an external binary, a GPU, or an optional extra skip when it is missing.
The FCIDUMPs and samples of SqDRIFT hardware shots of methane and benzoic acid (IDs 001 and
182 of the [SQD molecules dataset](https://doi.org/10.5281/zenodo.23286514)) used by some
tests are bundled (see
[`src/sci_solvers/torch/data/README.md`](https://github.com/IBM/sci-solvers/blob/main/src/sci_solvers/torch/data/README.md)).

Lint, format, and type-check:

```console
uv run ruff check --fix
uv run ruff format
uv run mypy
```

`scripts/local_ci.sh` runs the same checks and tests as CI (`.github/workflows/ci.yml`);
`scripts/local_ci.sh --gpu` also runs the GPU, sbd and slow tests that CI skips (it needs an
NVIDIA GPU and the NVIDIA HPC SDK).

Preview the documentation locally (only the docs dependencies are installed):

```console
uv run --project docs python scripts/build_docs.py --serve
```

Commit messages follow [conventional commits](https://www.conventionalcommits.org/en/v1.0.0/)
(`feat:`, `fix:`, `test:`, ...). Contributions are accepted under the
[Developer's Certificate of Origin](https://developercertificate.org/): sign off each commit
with `git commit -s`.

## License

[Apache License 2.0](https://github.com/IBM/sci-solvers/blob/main/LICENSE). Every source file carries the header in
[`LICENSE.tmpl`](https://github.com/IBM/sci-solvers/blob/main/LICENSE.tmpl).

Parts of `torch-sci-solver` are modified Python ports of RIKEN's
[SBD](https://github.com/r-ccs-cms/sbd) (Apache-2.0); see [`NOTICE`](https://github.com/IBM/sci-solvers/blob/main/NOTICE) for the
copyright holders. The bundled test data is from the SQD molecules dataset
(CDLA-Permissive-2.0); see
[`src/sci_solvers/torch/data/README.md`](https://github.com/IBM/sci-solvers/blob/main/src/sci_solvers/torch/data/README.md).

## Citation

**If you use sci-solvers in your work, please cite our benchmark paper:**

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

Also cite the external methods you use; their papers and code are linked in
[Supported solvers](#supported-solvers).
