# SBD

RIKEN's selected-basis diagonalizer, called through the in-process
`sbd-eigensolver` Python package. It supports real TPB and GDB inputs and returns
the ground-state energy, CI amplitudes and occupancies. It does not provide full
RDMs or spin projection.
([Doi et al., 2026, arXiv](https://arxiv.org/abs/2601.16637));
see [code](https://github.com/r-ccs-cms/sbd) and
[Python bindings](https://github.com/Qiskit/sbd-eigensolver-python).

## Installation

SBD compiles against local MPI and BLAS libraries. Prepare the toolchain:

```console
bash scripts/energy_solvers/build_sbd.sh
source build/energy_solvers/sbd_env.sh
uv sync --extra sbd
```

On an NVIDIA GPU node, use `uv sync --extra sbd-gpu`. This selects a CUDA-12
PyTorch runtime from the cu126 index, compatible with the SBD GPU backend;
loading CUDA-13 PyTorch first can produce incorrect zero energies. GPU
compilation requires the NVIDIA HPC SDK.

## Usage

```python
from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.hamiltonian import HamiltonianData

ham = HamiltonianData.from_fcidump("FCIDUMP")
solver = create_solver("sbd", symmetrize_spin=False, hamiltonian=ham, mode="tpb", device="gpu")
results = solver.compute_energy(ci_strs_batches=[(strs_a, strs_b)])
```

TPB reads independent alpha/beta sets; GDB reads parallel determinant pairs.
`device="cpu"` is the default; `"gpu"` selects Thrust. `sbd_config` supplies native
solver settings, such as `{"eps": 1e-8, "max_it": 100}`.
`spin_sq` must be `None`; only one root is supported.

A plain Python launch uses single-process MPI. Multi-node execution uses
`mpirun` or `srun`, with shared input files and CUDA-aware MPI for GPU runs.
See the [runnable GPU example](../../src/examples/example_run_sbd_solver_gpu.py)
for launch commands, and the [API](../api/sci_solvers/energy_solvers/sbd_solver.md)
for all options.
