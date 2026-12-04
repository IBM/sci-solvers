# Python API reference

Signatures, type annotations and docstrings are generated from source. The navigation
follows the package structure; private kernel helpers are omitted.

## `sci_solvers`

Start with [`create_solver`](sci_solvers/energy_solvers/factory.md),
[`HamiltonianData`](sci_solvers/hamiltonian.md) and
[`EnergyCalculatorBase`](sci_solvers/energy_calculation_base.md).
The shared interface returns ground-state `SCIResult` objects through `compute_energy`
or `sci_solver_callable`, and [`EigenStates`](sci_solvers/eigen_states.md) containers
through `sci_solver_callable_eigen_states` when requesting multiple roots.
Energies are electronic; add `HamiltonianData.e_nuc` for total energies.

[`TorchSCISolver`](sci_solvers/energy_solvers/torch_sci_solver.md) is the integration
class returned by `create_solver("torch_sci", ...)`. The other solver classes are
listed under `sci_solvers.energy_solvers` in the navigation.

## `torch_sci_solver`

The standalone engine has its own
[`TorchSCISolver`](torch_sci_solver/torch_impl/qiskit_adapter.md), with the full
constructor signature, `__call__`, `config`, `capabilities` and `preflight`.
[`qiskit`](torch_sci_solver/qiskit.md) exposes its factory and SQD entry points.
State and basis containers are documented in
[`pairs`](torch_sci_solver/torch_impl/pairs.md) and
[`spinless_helpers`](torch_sci_solver/torch_impl/spinless_helpers.md).
