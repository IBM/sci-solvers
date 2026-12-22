# Fulqrum Hamiltonian backend

[Fulqrum](https://github.com/qiskit-community/fulqrum) builds the projected
Hamiltonian for general-algebra solvers on CPU. Select it with
`hamiltonian_backend="fulqrum"`; it changes the builder while retaining the
chosen eigensolver and result interface. PySCF Davidson does not support it.
TPB, GDB and spinless bases accept real or complex Hermitian integrals.

## Installation

Fulqrum is compiled locally from source.

**The `fulqrum` extra is temporarily a placeholder and installs nothing.** fulqrum
0.4.5 and 0.5.0 depend on `orjson`, which has unfixed vulnerabilities, and import it
unconditionally from `fulqrum/utils/io.py`. The extra keeps its name so existing
commands (`uv sync --extra fulqrum`, `pip install "sci-solvers[fulqrum]"`) still
resolve, but you must install a patched fulqrum yourself until upstream publishes a
release that uses `meteorjson` instead.

The patch has two parts: in `fulqrum/utils/io.py`, change `import orjson` to
`import meteorjson as orjson`; and in fulqrum's dependency metadata, replace `orjson`
with `meteorjson`. The metadata is `requirements.txt` on the released 0.4.x and 0.5.x
sources and `pyproject.toml` on main (1.0), so check out the revision you intend to
use first. Install the patched source without build isolation:

```console
git clone https://github.com/Qiskit/qiskit-fulqrum
git -C qiskit-fulqrum checkout <release-or-commit>  # e.g. 0.4.5
# apply the two changes above, then:
uv pip install --no-build-isolation ./qiskit-fulqrum
```

A manual install is not in sci-solvers' lock, so a later `uv sync` removes it.
Reinstall it after syncing, or run `uv sync --inexact` to keep packages that are not
in the lock. pip installs are unaffected.

If you accept the orjson risk, the unpatched upstream package works the same way:
`uv pip install --no-build-isolation fulqrum`.

Cython and a C++ compiler with OpenMP are required. On Linux the system GCC is
enough. On macOS, use the compiler wrapper to link against PyTorch's OpenMP runtime
(the wrapper runs the environment's `python` from `PATH` to find `torch`, so activate
the virtual environment first when using pip):

```console
CXX="$PWD/scripts/energy_solvers/clang_omp.sh" \
    uv pip install --no-build-isolation ./qiskit-fulqrum
```

Apple's Command Line Tools are required. fulqrum builds without build isolation, so
`cython` must be installed first. If reinstalling a build made without the wrapper,
add `--force-reinstall --no-cache`.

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
