# sci-solvers

[![CI](https://github.com/IBM/sci-solvers/actions/workflows/ci.yml/badge.svg)](https://github.com/IBM/sci-solvers/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-Zensical-blue)](https://ibm.github.io/sci-solvers/)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://github.com/IBM/sci-solvers/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Selected configuration interaction (SCI) eigensolvers behind one interface. Given sampled
electronic configurations (for example from a quantum computer, in
[sample-based quantum diagonalization](https://github.com/Qiskit/qiskit-addon-sqd)), each
solver diagonalizes the molecular Hamiltonian projected onto that subspace. The package
wraps external diagonalizers, provides native CPU/GPU solvers, and ships build recipes for
the external binaries. Every solver plugs into `qiskit-addon-sqd`'s SQD loop as its
`sci_solver`, or can be called standalone on CI-string batches.

**⚡ [TorchSCISolver](packages/torch-sci-solver/README.md)** is our native PyTorch/Triton
solver for CPU, GPU and distributed diagonalization. Start with its feature examples,
or browse the [documentation](https://ibm.github.io/sci-solvers/) and
[Python API reference](https://ibm.github.io/sci-solvers/api/).
**Please [cite our paper](#citation) if you use the library.**

## Installation

Dependencies are managed with [uv](https://docs.astral.sh/uv/), which is the supported
install. From a clone of this repository:

```console
uv sync
```

Optional backends are extras, e.g. `uv sync --extra fulqrum`, `--extra sbd`, or
`--extra external-solvers` (PRIMME and SLEPc). `torch-sci-solver` (under
`packages/torch-sci-solver`) is a workspace member installed by `uv sync`. Solvers that
run an external binary (Dice, EVSL) need it built first; see
[`scripts/energy_solvers/README.md`](scripts/energy_solvers/README.md).

## Supported solvers

* **TorchSCISolver** (`torch_sci`) — our native PyTorch/Triton solver for CPU,
  GPU and distributed diagonalization, with TPB and GDB bases; see
  [features](packages/torch-sci-solver/README.md),
  [API](https://ibm.github.io/sci-solvers/api/sci_solvers/energy_solvers/torch_sci_solver/)
  and [code](src/sci_solvers/energy_solvers/torch_sci_solver.py).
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
  of the Davidson method ([Davidson, 1975, J. Comput. Phys.](https://doi.org/10.1016/0021-9991(75)90065-0));
  see [code](src/sci_solvers/energy_solvers/truncated_davidson_solver) and
  [guide](docs/solvers/truncated_davidson.md).
* **General-algebra solvers** — **ARPACK**, **Davidson**, **LOBPCG**, **PRIMME**,
  **SLEPc**, **EVSL** and **PySCF Davidson**, with a shared Hamiltonian reduction
  and multi-root interface. Method references and code are listed below.
* **Fulqrum** — an alternative CPU Hamiltonian builder for the general-algebra solvers,
  supporting TPB, GDB and spinless systems with real or complex integrals.
  Select it with `hamiltonian_backend="fulqrum"` and install with `uv sync --extra fulqrum`;
  see [code](https://github.com/qiskit-community/fulqrum) and
  [guide](docs/solvers/fulqrum.md). The upstream project does not specify a dedicated method paper.

### General-algebra solvers (multi-root)

Each of `arpack`, `davidson`, `lobpcg`, `primme`, `slepc`, `evsl`, `pyscf_davidson` is a
standalone solver name passed straight to `create_solver(name, nroots=k, ...)` — there is no
separate wrapper solver to select an eigensolver through. Raising `nroots` diagonalizes each
sampled CI subspace for the lowest `k` roots. The standard `sci_solver_callable` hands
qiskit-addon-sqd each batch's ground state; call `sci_solver_callable_eigen_states(...)`
instead to get one `EigenStates` per batch — a list of `SCIResult` roots (ascending energy,
`states[0]` is the ground state) with per-root energies, amplitudes, and occupancies.

* **ARPACK** (`arpack`) — SciPy's matrix-free `eigsh`
  ([Lehoucq et al., 1998, SIAM](https://doi.org/10.1137/1.9780898719628);
  [Virtanen et al., 2020, Nature Methods](https://doi.org/10.1038/s41592-019-0686-2));
  see [code](https://github.com/opencollab/arpack-ng) and
  [SciPy interface](https://github.com/scipy/scipy).
* **Davidson** (`davidson`) — our matrix-free block-Davidson implementation
  ([Davidson, 1975, J. Comput. Phys.](https://doi.org/10.1016/0021-9991(75)90065-0));
  see [code](src/sci_solvers/energy_solvers/general_algebra_solvers/davidson.py).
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
  see [build instructions](scripts/energy_solvers/README.md).

Install all external backends at once with `uv sync --extra external-solvers`.

**Hamiltonian backend.** All of these except `pyscf_davidson` accept
`hamiltonian_backend="fulqrum"`, which builds each batch's projected Hamiltonian with
fulqrum instead of the torch kernel; the eigensolver and everything downstream are
unchanged. It needs `uv sync --extra fulqrum` and runs on CPU only (a GPU `device` warns
and falls back to CPU, or raises with `device_fallback="raise"`). Its tests skip
without the extra (CI included); run them with `uv run --extra fulqrum pytest -rs ...`.
See [docs/solvers/fulqrum.md](docs/solvers/fulqrum.md).

**Spin projection.** Pass `spin_sq=<target>` (e.g. `0.0` for a singlet) to any of these
solvers. `pyscf_davidson` projects natively via PySCF's `fix_spin_`; every other solver is
wrapped automatically in a filter that oversolves and keeps roots whose ⟨S²⟩ matches the
target. Prefer `pyscf_davidson` when the target sector sits deep in the spectrum, where the
filter would need a large oversample to reach it.

See [docs/solvers/general_algebra.md](docs/solvers/general_algebra.md) for the full feature
matrix (complex Hermitian support, RDMs, GDB basis mode) across all seven.


### TorchSCISolver basis modes: TPB vs GDB

`torch_sci` takes `mode="tpb"` (default) or `mode="gdb"`, which decide what subspace a
batch of CI strings defines:

* **TPB** — *tensor product basis*, the historical behaviour. `(strs_a, strs_b)` are two
  independent per-spin sets and the basis is their full **Cartesian product**, of
  dimension `len(strs_a) * len(strs_b)`. Every α string is paired with every β string,
  including combinations never sampled.
* **GDB** — *general determinant basis*. `(strs_a, strs_b)` are **parallel length-N
  lists**: index `i` is the single determinant `(strs_a[i], strs_b[i])`, and the basis
  dimension is N. No expansion.

The same measurement data therefore gives very different subspaces — 1,000 sampled
determinants become ~1e6 under TPB and stay 1,000 under GDB.

See [Example usage](#example-usage) for how to select GDB. Three things to know:

* **Do not feed GDB the output of `bitstring_matrix_to_ci_strs`** (nor
  `compute_energy(bitstring_matrix_batches=...)`, which calls it). That helper dedups each
  spin independently, so GDB would read per-spin-unique arrays as parallel pairs — a
  different, wrong subspace, silently. Extract the α and β halves of each measured
  bitstring yourself and pass those length-N arrays. For the same reason GDB is not a
  drop-in for `qiskit_addon_sqd.fermion.diagonalize_fermionic_hamiltonian`; use
  `torch_sci_solver.diagonalize_fermionic_hamiltonian_pairs` for a GDB outer loop.
* **GDB returns a flat `PairSCIState`**, whose `amplitudes` is `(N,)`. Anything that
  reshapes amplitudes to 2-D needs adjusting.
* **`gdb_kwargs={"budget_bytes": ...}`** caps the scratch memory used while GDB re-derives
  which determinants interact (TPB gets that from index arithmetic and needs no such
  knob). `None` auto-sizes: a slice of free VRAM on CUDA, a small fixed value on CPU.
  Raise it on a large GPU; lower it if memory is tight. On NVIDIA CUDA,
  `matvec_impl="auto"` uses Triton where supported; `matvec_impl="torch"` selects
  the portable PyTorch backend. See the [solver guide](docs/solvers/torch_sci.md)
  for supported precisions and backends.



### TorchSCISolver distributed diagonalization (one subspace across GPUs)

With `distributed=...`, the GPUs cooperate on **one large subspace**: Davidson
vectors and matrix-vector work are partitioned across ranks. This increases the
size of an individual diagonalization. It differs from `devices=[...]`, which
assigns independent batches to separate GPUs.

Measured capacity and wall-clock times for one distributed ground-state solve:

| Basis | Subspace dimension | Wall-clock time |
|---|---|---|
| **TPB** | **3 billion fit**; 5 billion exceed memory | **TODO — eight-GPU timing** |
| **GDB** | **TODO** | **TODO** |

**Shared hardware and precision:** one node with **8 NVIDIA A100-SXM4-80GB GPUs**,
FP32 Hamiltonian arithmetic and Davidson storage, first root. TPB used a Davidson
block size of 4; GDB uses 20. These are not universal size limits.

**Molecule and basis:** the current GDB sweep and the archived TPB timing study
both identify transition-metal complex **molecule 751** from the
[controlled benchmark dataset](https://zenodo.org/records/23042438): 60 spatial
orbitals (120 bits), a real spinful Hamiltonian, and **41α + 41β electrons**.
Those timing studies use synthetic bases built from Hartree–Fock excitation levels (CISDT-style).

GDB times include basis generation, setup, connectivity, Davidson and result
return, at residual tolerance **5e-3**; full RDMs, S² diagnostics and alpha–beta
spin projection are disabled. The older TPB timings use different GPU counts
and settings. See the [distributed guide](docs/distributed_state_vector.md#9-capacity-and-memory)
for those measurements and memory details.

For example, distribute one TPB subspace across eight GPUs:

```python
import torch

solver = create_solver(
    "torch_sci",
    hamiltonian=ham,
    symmetrize_spin=True,
    mode="tpb",
    nroots=1,
    dtype=torch.float32,
    davidson_dtype=torch.float32,
    davidson_block_size=4,
    distributed={
        "world_size": 8,
        "backend": "nccl",
        "device_ids": list(range(8)),
        "matvec": "local",
    },
)
# One TPB subspace of dimension len(strs_a) * len(strs_b).
results = solver.compute_energy(ci_strs_batches=[(strs_a, strs_b)])
print(results[0].energy + ham.e_nuc)
```

### TorchSCISolver multi-GPU (single node, batch-parallel)

`torch_sci` can spread an SQD iteration's subspace batches across multiple GPUs on one
node. Pass a list of CUDA devices as `devices=`:

```python
solver = create_solver(
    "torch_sci", symmetrize_spin=True, devices=["cuda:0", "cuda:1"], hamiltonian=ham
)
# or directly: make_torch_sci_solver(devices=["cuda:0", "cuda:1"])
```

Each subspace (batch) is diagonalized on its own GPU via a persistent process pool; the
subspaces are independent, so no cross-GPU communication is needed. This parallelizes the
**batch** axis only — a single large diagonalization still runs on one GPU.

Speedup is bounded by `min(num_batches, len(devices))` and is near-linear only when
`num_batches >= len(devices)` **and** roughly divisible by it. An awkward remainder leaves
GPUs idle in the final wave (e.g. 5 batches on 4 GPUs ≈ 2.5×, not 5×), and `num_batches=1`
sees no speedup at all. `devices=None` (default) keeps single-device behaviour; `device=`
is ignored when `devices=` is set.


## Example usage

See [`src/examples`](src/examples) for runnable scripts, and
[`docs/solvers`](docs/solvers/README.md) for a guide to every solver. A minimal SQD run
with the `torch_sci` solver:

```python
from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian
from torch_sci_solver.shots import load_shots_bit_array

from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.hamiltonian import HamiltonianData

# 1. Hamiltonian
ham = HamiltonianData.from_fcidump("path/to/FCIDUMP")

# 2. Solver: the factory picks TorchSCISolver and forwards kwargs to its __init__.
# Default mode="tpb". For GDB pass mode="gdb" (and optionally
# gdb_kwargs={"budget_bytes": ...}), then call solver.compute_energy(
# ci_strs_batches=[(strs_a, strs_b)]) with parallel arrays where strs_a[i], strs_b[i]
# form determinant i, or run torch_sci_solver.diagonalize_fermionic_hamiltonian_pairs
# as the outer loop instead of step 4 (see "TPB vs GDB" above).
solver = create_solver("torch_sci", symmetrize_spin=True, device="cuda", hamiltonian=ham)

# 3. Measured bitstrings -> BitArray (a pickled dict of bitstring -> count, or .npz)
bit_array = load_shots_bit_array("path/to/shots.pkl")

# 4. qiskit-addon-sqd's outer SQD loop, with our solver as sci_solver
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
[`packages/torch-sci-solver/torch_sci_solver/data/README.md`](packages/torch-sci-solver/torch_sci_solver/data/README.md)).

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

[Apache License 2.0](LICENSE). Every source file carries the header in
[`LICENSE.tmpl`](LICENSE.tmpl).

Parts of `torch-sci-solver` are modified Python ports of RIKEN's
[SBD](https://github.com/r-ccs-cms/sbd) (Apache-2.0); see [`NOTICE`](NOTICE) for the
copyright holders. The bundled test data is from the SQD molecules dataset
(CDLA-Permissive-2.0); see
[`packages/torch-sci-solver/torch_sci_solver/data/README.md`](packages/torch-sci-solver/torch_sci_solver/data/README.md).

## Citation

**If you use sci-solvers in your work, please cite our benchmark paper:**

Alex Golts et al., *Eigensolvers for sample-based quantum diagonalization: a
controlled benchmark* (2026). Manuscript last updated November 21, 2026.
**arXiv: TODO — link forthcoming.**

```bibtex
@unpublished{golts2026eigensolvers,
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
  note = {Manuscript; arXiv link forthcoming}
}
```

Also cite the external methods you use; their papers and code are linked in
[Supported solvers](#supported-solvers).
