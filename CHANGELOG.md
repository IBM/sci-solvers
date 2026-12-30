# Changelog

All notable changes to `sci-solvers` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] - unreleased

First release on PyPI.

### Changed

- `mpi4py` is no longer a base dependency. It is the new `mpi` extra (`uv sync --extra mpi`,
  `pip install "sci-solvers[mpi]"`), which the `sbd` extra includes. Install it to use the MPI
  backend of the truncated Davidson solver.
- One distribution, `sci-solvers`, now exposes the TorchSCI engine at
  `sci_solvers.torch`. `torch_sci_solver` is retained as a backwards-compatible
  alias and may be removed in a future major release. The separate `torch-sci-solver` project
  no longer exists.
- `sci_solvers.torch.__version__` and the compatibility alias now report the
  `sci-solvers` version.
- The cross-solver benchmark is not part of the PyPI package. It stays the workspace member
  `benchmark/` (distribution `sci-solvers-benchmark`, import name `sci_solvers_benchmark`,
  scripts `sci-bench-*`) and installs on demand: `uv sync --group benchmark` from a clone, or
  `pip install "sci-solvers-benchmark @ git+https://github.com/IBM/sci-solvers#subdirectory=benchmark"`.
  The `benchmark` extra became the dependency group `benchmark`: replace `--extra benchmark`
  with `--group benchmark`.
- The wheel on PyPI is pure Python (`py3-none-any`). The optional C++ kernel
  (`backend="cpp"` of the truncated Davidson solver) is built from the source distribution:
  `pip install --no-binary sci-solvers --force-reinstall --no-deps sci-solvers`.

### Removed

- The `evsl` extra. It installed nothing; EVSL is a native library built with
  `scripts/energy_solvers/build_evsl.sh`, as described in the README.
- Dice is no longer installed with the package, because PyPI has no usable release of
  `qiskit-addon-dice-solver`. It is the new `dice` extra: `uv sync --extra dice` in a
  clone installs the tested git revision. Elsewhere the extra cannot be satisfied: install the
  wrapper from GitHub yourself (`uv add` or `pip install`); see
  [`docs/solvers/dice.md`](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/dice.md).
  Without it, using the Dice solver raises an `ImportError` with the command.

### Fixed

- The source distribution now includes `kernels.cpp`; before, installing from it silently
  skipped the C++ kernel.
- MPS Davidson diagonalizes its small subspace on the CPU, where `torch.linalg.eigh` is
  more accurate than torch 2.16's MPS implementation, so MPS solves reach their
  convergence tolerance again.

### Security

- The `fulqrum` extra is restored and requires `fulqrum>=1.0.0rc1`. In a clone,
  `uv sync --extra fulqrum` installs the git revision pinned in `[tool.uv.sources]` that
  replaced `orjson` with `meteorjson`; the PyPI releases still depend on `orjson`,
  which has unfixed vulnerabilities. Outside a clone, install that revision yourself as
  described in
  [`docs/solvers/fulqrum.md`](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/fulqrum.md).
- The lock files move `nbconvert` to 7.18.0, which drops the `bleach` dependency.

### Upgrading from a git checkout or an older environment

Older environments may have `torch-sci-solver` installed. It owns files that now belong to
`sci-solvers`, so uninstalling it after the upgrade deletes those files. Uninstall it first,
then install:

```console
pip uninstall torch-sci-solver
pip install --upgrade sci-solvers
```

If you already uninstalled it after upgrading and `import torch_sci_solver` fails, repair
with `pip install --force-reinstall --no-deps sci-solvers`.

Projects that depend on this repository through git (for example with uv) lose
`torch-sci-solver` from their lock when they update it, so `uv lock -P torch-sci-solver` no
longer applies; use `uv lock -P sci-solvers`. They also no longer get Dice by default: add
`qiskit-addon-dice-solver` at the tested git revision to their own dependencies, as described in
[`docs/solvers/dice.md`](https://github.com/IBM/sci-solvers/blob/main/docs/solvers/dice.md).
