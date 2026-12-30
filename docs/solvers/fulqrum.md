# Fulqrum Hamiltonian backend

[Fulqrum](https://github.com/Qiskit/qiskit-fulqrum) builds the projected
Hamiltonian for general-algebra solvers on CPU. Select it with
`hamiltonian_backend="fulqrum"`; it changes the builder while retaining the
chosen eigensolver and result interface. PySCF Davidson does not support it.
TPB, GDB and spinless bases accept real or complex Hermitian integrals.

## Installation

Fulqrum is an optional extra compiled locally from source.

In a clone of this repository, `uv sync --extra fulqrum` installs fulqrum from the git
revision pinned in `[tool.uv.sources]` of `pyproject.toml`. That revision is upstream
main after the switch from `orjson` to `meteorjson`; the released versions on PyPI
(up to 1.0.0rc1) still depend on and import `orjson`, which has unfixed vulnerabilities.

On Linux:

```console
uv sync --extra fulqrum
```

On macOS, use the compiler wrapper to link against PyTorch's OpenMP runtime:

```console
CXX="$PWD/scripts/energy_solvers/clang_omp.sh" uv sync --extra fulqrum
```

Apple's Command Line Tools are required. If reinstalling a build made without the
wrapper, add `--reinstall-package fulqrum --no-cache`.

uv applies `[tool.uv.sources]` only in the project it runs in, so outside a clone of
this repository install the pinned revision yourself. Cython and a C++ compiler with
OpenMP are required; on Linux the system GCC is enough. In another uv project (on macOS,
set `CXX` to the wrapper and add `fulqrum` to `no-build-isolation-package` as below):

```console
uv add "fulqrum @ git+https://github.com/Qiskit/qiskit-fulqrum@9130976462236aaeadcebd30a3c5c66f8005985f"
```

With pip on macOS: first activate the virtual environment you install `sci-solvers`
into (for example `source .venv/bin/activate`; this is not needed with uv, which uses
the clone's `.venv` itself), because the wrapper runs the environment's `python` from
`PATH` to find `torch`. fulqrum builds without build isolation, so `cython` must be
installed first, and the wrapper script comes from a clone of this repository:

```console
pip install sci-solvers cython
CXX=/path/to/sci-solvers/scripts/energy_solvers/clang_omp.sh \
    pip install --no-build-isolation \
    "fulqrum @ git+https://github.com/Qiskit/qiskit-fulqrum@9130976462236aaeadcebd30a3c5c66f8005985f"
```

On Linux the system GCC is enough:

```console
pip install sci-solvers cython
pip install --no-build-isolation \
    "fulqrum @ git+https://github.com/Qiskit/qiskit-fulqrum@9130976462236aaeadcebd30a3c5c66f8005985f"
```

Once upstream publishes a release that uses `meteorjson`, the pinned revision is no
longer needed and `pip install "sci-solvers[fulqrum]"` installs it directly.

## Usage

```python
from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.hamiltonian import HamiltonianData

ham = HamiltonianData.from_fcidump("FCIDUMP")
solver = create_solver(
    "arpack",
    symmetrize_spin=False,
    hamiltonian=ham,
    hamiltonian_backend="fulqrum",
    fulqrum_mode="csr",
    mode="tpb",
    device="cpu",
)
results = solver.compute_energy(ci_strs_batches=[(strs_a, strs_b)])
```

The input string arrays define the chosen TPB or GDB basis. Fulqrum has no GPU
backend. A non-CPU device falls back to CPU with a warning;
`device_fallback="raise"` rejects it instead.

## Operator storage

| `fulqrum_mode` | Storage and work |
|---|---|
| `"csr"` (default) | Assembles CSR with a counting pass to limit peak memory. |
| `"csr_fast"` | Faster assembly with a larger intermediate allocation. |
| `"matrix_free"` | Regenerates elements for each product, avoiding matrix storage. |

`matrix_free` cannot be combined with `use_operator=False` or SLEPc's
`storage="aij"`. Builds and products use OpenMP; `OMP_NUM_THREADS` sets the thread
count.

Measured full LOBPCG solves on 16 CPU threads, molecule 176, with the same energy
in each mode:

| Determinants | CSR time / memory | Fast CSR time / memory | Matrix-free time / memory |
|---|---|---|---|
| 3.7M | 101 s / 8.4 GB | 70 s / 19.5 GB | 394 s / 1.4 GB |
| 13.7M | 480 s / 82 GB | 333 s / 163 GB | 2519 s / 3.6 GB |

## RAMPS subspace expansion

`ramps_expand` adds determinants connected to a core set whose estimated
second-order energy contribution exceeds `tol`. The output contains the core
followed by the selected additions, preserving particle counts.

```python
from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.fulqrum_ramps import ramps_expand

strs_a, strs_b = ramps_expand(hcore, eri, core_a, core_b, energy, tol=1e-6, max_recursion=1)
solver = create_solver("arpack", mode="gdb", hamiltonian_backend="fulqrum", symmetrize_spin=False)
results = solver.sci_solver_callable([(strs_a, strs_b)], hcore, eri, norb, nelec)
```

Here `core_a` and `core_b` are parallel determinant arrays and `energy` is the
core's ground-state energy. For flat spinless determinants, use
`ramps_expand_spinless` from the same module. See the
[RAMPS API](../api/sci_solvers/fulqrum_ramps.md) for signatures and types.
