# Benchmark results

The measurements behind the figures and tables of the paper "Eigensolvers for sample-based
quantum diagonalization: a controlled benchmark" (arXiv:2612.10528), and the scripts that
rebuild them. The measurements are the per-run
result files and scan logs of the benchmark runs, collected into two tables:
`runs.csv` has one row per solver result (its time, energy and memory), and `scans.csv` one row
per job, a solver climbing the subspace-size ladder until it fails or reaches the top, with how
far it got and why it stopped. To measure again, see the [benchmark README](../README.md).

## Data (`data/`)

| File | One row per | Contents |
| --- | --- | --- |
| `runs.csv` | solver result at one subspace size (5,765 rows) | `study`, `dataset`, molecule, solver variant and device, subspace dimension, wall time (mean over the timed repeats, standard deviation, minimum), total energy, ⟨S²⟩, convergence flags, peak host RAM and GPU memory, machine (GPU, CPU), and the SHA-256 of the FCIDUMP and sample file. Failed attempts are kept, with `status` and `error_type`. |
| `scans.csv` | scan: one molecule and one solver climbing the subspace-size ladder (312 rows) | Sizes requested, how many passed and failed, the largest size that passed, why the first failure happened (`timeout`, `host_oom`, `cuda_oom`, `integer_overflow`, ...), and whether the ladder ended at its top. |
| `dataset_samples.csv` | molecule (12 rows) | the number of raw quantum samples drawn per molecule, and the number of distinct bitstrings left after the particle-number filter. |
| `synthetic_manifest.csv` | synthetic subspace (129 rows) | Excitation rank used to build the Hartree-Fock-product subspace of each molecule and `n_alpha`. |

`dataset` is `quantum` (determinants from quantum hardware samples) or `synthetic`
(Hartree-Fock product subspaces); see the [benchmark README](../README.md). `runs.csv` also
has a `study`: `main` for the benchmark itself, and `batched_kernel`, `cpu_hybrids` and
`fulqrum_*` for the extra runs of the kernel and fulqrum comparisons. `dataset_samples.csv`
gives the number of raw samples per molecule: 2,000,000 for Fe4S4, 1,536,000 for the
half-Möbius molecule and 1,500,000 for each of the ten organic molecules.

## Rebuild the figures and tables

Needs Python 3.12+ with `numpy`, `pandas` and `matplotlib`.

```console
uv run --no-project --with numpy --with pandas --with matplotlib python benchmark/results/make_figures.py
```

This writes `output/figures/*.pdf` and `output/tables/*.tex` next to the script (`--out` to
change it) and prints the tables whose numbers the text quotes: the fastest and slowest
configuration per molecule, the median time of each configuration relative to torch-sci on
the GPU, the kernel and fulqrum comparisons.

| Output | Shows |
| --- | --- |
| `time_vs_dim_shots.pdf`, `time_vs_dim_hf.pdf`, `time_vs_dim_agg.pdf` | Wall time against subspace dimension, per molecule and aggregated |
| `reach_shots.pdf`, `reach_hf.pdf` | Largest subspace each configuration reaches, and why it stopped |
| `memory_agg.pdf`, `memory_host_*.pdf`, `memory_vram_*.pdf` | Peak host RAM and GPU memory |
| `accuracy_vs_dim.pdf` | Agreement of the converged energies |
| `datasets_samples.pdf` | How the two datasets are built |
| `kernel_hybrids.pdf` | Triton against the batched matrix-vector kernel in the hybrid solvers |
| `fulqrum_modes.pdf` | fulqrum's Hamiltonian modes against the batched kernel on CPU |
| `molecules.tex` | The twelve molecules: orbitals, electrons, qubits, distinct bitstrings, largest dimension |

Re-running reproduces the paper's figures and tables.

## Second cluster

[`second_cluster/`](second_cluster) holds the replication of a subset of the benchmark on a
second cluster, with its own data and script.
