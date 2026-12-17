# Dice

The Dice heat-bath CI implementation, used here to diagonalize a fixed sampled
subspace without selecting further determinants. It supports real integrals,
multiple roots, CI amplitudes and occupancies; full RDMs are not returned.
([Holmes et al., 2016](https://doi.org/10.1021/acs.jctc.6b00407);
[Sharma et al., 2017](https://doi.org/10.1021/acs.jctc.6b01028), J. Chem. Theory Comput.);
see [code](https://github.com/caleb-johnson/Dice) and
[Qiskit wrapper](https://github.com/Qiskit/qiskit-addon-dice-solver).

## Install

Dice is an optional extra. With uv, `uv sync --extra dice` in a clone installs the wrapper from
the tested git revision (or use `sci-solvers[dice]` as a dependency of your uv project).

With pip, the extra cannot be satisfied, because PyPI has no usable release of
`qiskit-addon-dice-solver`: the release lacks the multi-root option (`n_roots`) that this
package supports, which the tested revision on GitHub has. Install that revision instead. It
builds a Rust extension, so a Rust toolchain must be on `PATH`:

```console
pip install "qiskit-addon-dice-solver @ git+https://github.com/Qiskit/qiskit-addon-dice-solver@58c45f4106396914ce496c09e21dcb2be073dc34"
```

The package does not include the `Dice` executable. Building it needs a C++ compiler, MPI,
Boost and HDF5 (the script uses conda for Boost and HDF5, and the NVIDIA HPC SDK's MPI).
Run `scripts/energy_solvers/build_dice.sh` from a clone of
[IBM/sci-solvers](https://github.com/IBM/sci-solvers); see the
[build scripts](../../scripts/energy_solvers/README.md). In a clone, `uv sync` installs the
wrapper from the same revision.

The binary is found through, in order, the `DICE_BINARY` environment variable (path to
`Dice`), `DICE_BIN_DIR` (directory containing it), then `Dice` on `PATH`, and last the
copy shipped inside the wrapper package, if any.

## Usage

MPI execution requires `mpirun`.

```python
from sci_solvers.energy_solvers.factory import create_solver
from sci_solvers.hamiltonian import HamiltonianData

ham = HamiltonianData.from_fcidump("FCIDUMP")
solver = create_solver(
    "dice", symmetrize_spin=False, hamiltonian=ham, nroots=1, mpirun_options="-n 16"
)
results = solver.compute_energy(ci_strs_batches=[(strs_a, strs_b)])
```

The input arrays specify the sampled subspace. `spin_sq` accepts only `None` or
`0.0`. `temp_dir` selects scratch storage and `clean_temp_dir` controls cleanup.
For multiple roots, use `sci_solver_callable_eigen_states`.

See the [DICESolver API](../api/sci_solvers/energy_solvers/dice_solver.md).
