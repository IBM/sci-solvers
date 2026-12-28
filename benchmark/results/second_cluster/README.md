# Second-cluster replication

A subset of the benchmark (Fe4S4 and the half-Möbius molecule, quantum-sampled data, five
configurations) re-run on a second cluster, to show how much the results vary between
machines and between repeats. It is independent of the rest of the benchmark.

## Data (`data/`)

| File | One row per | Contents |
| --- | --- | --- |
| `second_cluster_runs.csv` | configuration and subsample size (135 rows) | Wall time (mean, min, max, standard deviation), energy, ⟨S²⟩, host RAM and GPU memory (mean, min, max), CPU and GPU model, cores and memory requested, and the SHA-256 of the inputs. `role` says how the run was made (`main`, `next-size`, `second-job`); see the comments in the script. |
| `second_cluster_scans.csv` | scan | Largest size that passed and why the next one stopped. |

## Rebuild

Needs the main benchmark's [`../data/runs.csv`](../data/runs.csv) as well, to compare with.

```console
uv run --no-project --with numpy --with pandas --with matplotlib python benchmark/results/second_cluster/make_second_cluster_figures.py
```

This writes `output/figures/second_cluster_{reach,time_vs_dim,memory_host}.pdf`,
`output/tables/second_cluster_setup.tex` (the two clusters' setups side by side) and
`output/macros/second_cluster_macros.tex` (the numbers the text quotes, as LaTeX macros).
