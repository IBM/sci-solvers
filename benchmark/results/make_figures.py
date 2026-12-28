r"""Build the benchmark's figures and LaTeX tables from the tidy result CSVs.

Reads the CSVs in ``data/`` (``runs.csv``, ``scans.csv`` and two small input tables, see
``README.md``) and writes the figure PDFs to ``<out>/figures`` and the ``.tex`` table
fragments to ``<out>/tables``. It also prints the summary tables whose numbers the text
quotes. Nothing is hard-coded: every plotted or quoted number is computed from the CSVs.

Usage:
    python make_figures.py                      # writes to ./output
    python make_figures.py --data data --out /tmp/out
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import LogLocator  # noqa: E402

# The CSVs hold each configuration's final results. ``dataset`` is ``quantum`` (determinants
# from SqDRIFT hardware samples) or ``synthetic`` (per-spin Hartree-Fock product,
# D = n_alpha^2), and ``study`` is the comparison a row belongs to: ``main`` for the
# benchmark itself, and ``batched_kernel``, ``cpu_hybrids`` and ``fulqrum_*`` for the kernel
# and fulqrum comparisons below. In ``main``, torch-sci on the GPU and sbd on the GPU use the
# newer builds; the hybrids (arpack, lobpcg, primme) use torch-sci's Triton matvec
# (matvec_impl=triton) with primme's absolute residual bound (a_norm=1); sbd on the CPU uses a
# build with the corrected <S^2>; pyscf_davidson uses a 10-vector Davidson subspace, as pyscf
# does. The ten organic molecules' quantum-sampled runs use the SqDRIFT shots with each
# circuit's qubits put back in order (README of the published dataset, Zenodo record
# 23286514); Fe4S4 (LUCJ), half-Moebius and the synthetic dataset are unaffected.
SHOTS = "quantum"
HF = "synthetic"
TAG = {SHOTS: "shots", HF: "hf"}
HYBRIDS = ("arpack_gpu", "lobpcg_gpu", "primme_gpu")


# Stable display order and labels. Keys are variant_id.
VARIANTS = {
    "torch_sci_gpu_spin_sq_null": "torch-sci (GPU)",
    "torch_sci_gpu_spin_sq_0": "torch-sci (GPU) +pen",
    "torch_sci_cpu_spin_sq_null": "torch-sci (CPU)",
    "torch_sci_cpu_spin_sq_0": "torch-sci (CPU) +pen",
    "pyscf_cpu_spin_sq_null": "pyscf",
    "pyscf_cpu_spin_sq_0": "pyscf +pen",
    "pyscf_davidson_cpu_spin_sq_null": "pyscf_davidson",
    "lobpcg_gpu_spin_sq_null": "lobpcg (hybrid)",
    "primme_gpu_spin_sq_null": "primme (hybrid)",
    "arpack_gpu_spin_sq_null": "arpack (hybrid)",
    "dice_cpu_spin_sq_0": "dice",
    "sbd_gpu_spin_sq_null": "sbd (GPU)",
    "sbd_cpu_spin_sq_null": "sbd (CPU)",
}

# Colour by solver family; dashed linestyle marks the spin-penalty twin.
FAMILY_COLOUR = {
    "torch_sci": "#1f77b4",
    "pyscf": "#d62728",
    "pyscf_davidson": "#ff7f0e",
    "lobpcg": "#2ca02c",
    "primme": "#9467bd",
    "arpack": "#8c564b",
    "dice": "#e377c2",
    "sbd": "#7f7f7f",
}
TORCH_SCI_CPU_COLOUR = "#0b2e59"
SBD_CPU_COLOUR = "#3a3a3a"
# The pollers record memory in decimal MB (bytes / 1e6); figures report GiB (2**30 bytes).
MB_PER_GIB = 2**30 / 1e6
CPU_MARKER, GPU_MARKER, HYBRID_MARKER = "s", "o", "^"
# Hybrid: the matvec runs on the GPU but the iteration on the host (the execution modes).
HYBRID = ("arpack", "lobpcg", "primme")
# Legend handles long enough that a dashed line shows its dashes either side of
# the marker; at the default length the marker hides them.
LEGEND_HANDLE = {"handlelength": 3.6, "columnspacing": 1.2}


def family(variant_id: str) -> str:
    """Solver family from a variant id, e.g. torch_sci_gpu_spin_sq_0 -> torch_sci."""
    for name in sorted(FAMILY_COLOUR, key=len, reverse=True):
        if variant_id.startswith(name):
            return name
    return variant_id


def style(variant_id: str, solver: str | None = None, device: object = None) -> dict:
    """Line style for one variant. ``device`` may be NaN for CPU-only solvers."""
    dev = device if isinstance(device, str) else ""
    is_gpu = dev.startswith("cu") or dev == "gpu" or "_gpu" in variant_id
    return {
        # torch-sci on CPU gets a darker shade of the family blue to separate it
        # from the GPU curves by colour as well as marker.
        # (likewise sbd on CPU, a darker grey).
        "color": (
            TORCH_SCI_CPU_COLOUR
            if variant_id.startswith("torch_sci_cpu")
            else SBD_CPU_COLOUR
            if variant_id.startswith("sbd_cpu")
            else FAMILY_COLOUR.get(solver or family(variant_id), "#333333")
        ),
        # dice's variant id carries spin_sq_0, but nothing applies a spin target
        # to it (its wrapper never forwards spin_sq), so it is drawn unpenalised.
        "linestyle": (
            "--" if variant_id.endswith("spin_sq_0") and not variant_id.startswith("dice") else "-"
        ),
        "marker": (
            HYBRID_MARKER
            if is_gpu and variant_id.startswith(HYBRID)
            else GPU_MARKER
            if is_gpu
            else CPU_MARKER
        ),
        "markersize": 4,
        "linewidth": 1.4,
        "alpha": 0.9,
        # torch-sci on GPU is drawn above the other curves.
        "zorder": 3 if variant_id.startswith("torch_sci_gpu") else 2,
    }


DISPLAY_NAME = {"moebius-36e40o": "moebius"}


def mol_label(m: str) -> str:
    """Molecule name as printed in the figures."""
    return {"fe4s4": "Fe$_4$S$_4$", "moebius": "half-Möbius"}.get(m, m.replace("-", "_"))


# sbd's GPU matvec silently drops the alpha-beta term when the number of
# single-excitation string pairs squared reaches 2^40: the CUDA grid of that one
# Thrust launch exceeds 2^31-1 blocks (sbd 93ebabe, vendored by the Python bindings;
# fixed upstream later). Counted exactly from the synthetic inputs; every other cell is
# below it. These results converge by sbd's residual but to the wrong operator, so they are invalid.
SBD_OVERFLOW = {
    ("mol-672", 15000),
    ("mol-672", 18000),
    ("mol-675", 15000),
    ("mol-675", 18000),
    ("mol-176", 18000),
    ("mol-375", 18000),
}


def _sbd_overflow(runs: pd.DataFrame) -> pd.Series:
    # The overflow is in the GPU kernel launch; sbd on CPU is unaffected.
    return (
        runs.variant_id.str.startswith("sbd_gpu")
        & (runs.dataset == HF)
        & pd.Series(list(zip(runs.molecule_short, runs.n_alpha_dets)), index=runs.index).isin(
            SBD_OVERFLOW
        )
    )


def _reach_overflow(runs: pd.DataFrame, scans: pd.DataFrame) -> pd.DataFrame:
    """sbd scans whose ladder runs into SBD_OVERFLOW stop there for that reason."""
    scans = scans.copy()
    bad = runs[runs.overflow].groupby(["dataset", "job_dir"]).subspace_dim.min()
    good = runs[(runs.status == "ok") & ~runs.not_converged & ~runs.overflow]
    for i, sc in scans.iterrows():
        k = (sc.dataset, sc.job_dir)
        if k in bad.index:
            scans.loc[i, ["failure_reason", "failure_status"]] = "integer_overflow"
            scans.loc[i, ["hit_grid_ceiling", "scan_incomplete"]] = False
            below = good[
                (good.dataset == sc.dataset)
                & (good.job_dir == sc.job_dir)
                & (good.subspace_dim < bad[k])
            ]
            scans.loc[i, "max_size_passed"] = below.size_dir.max()
    return scans


def _flag_unconverged(runs: pd.DataFrame) -> pd.Series:
    """True where a result did not converge by its backend's own criterion.

    ``num_runs`` is the number of timed repeats of the same solve, so
    ``n_converged < num_runs`` means a repeat stopped without converging -- not
    that a backend was slower. sbd's count comes from its logged Davidson
    residuals (aggregate.apply_sbd_convergence); torch-sci's -1.0 sentinel is
    counted as well. _valid drops these results from every figure and table.
    """
    ok = (runs.status == "ok") & runs.total_energy_mean.notna()
    sentinel = runs.total_energy_mean == -1.0
    flagged = runs.n_converged.notna() & runs.num_runs.notna() & (runs.n_converged < runs.num_runs)
    return ok & (sentinel | flagged)


def _reach_not_converged(runs: pd.DataFrame, scans: pd.DataFrame) -> pd.DataFrame:
    """Scans whose ladder ends in a non-converged result get that as their reason.

    Reach is the largest converged dimension, so a scan with a non-converged result
    above it stopped being usable there, whatever the log says came next.
    """
    scans = scans.copy()
    good = runs[(runs.status == "ok") & ~runs.not_converged]
    top = good.groupby(["dataset", "job_dir"]).subspace_dim.max()
    bad = runs[runs.not_converged].groupby(["dataset", "job_dir"]).subspace_dim.max()
    for i, sc in scans.iterrows():
        k = (sc.dataset, sc.job_dir)
        if k in bad.index and bad[k] > top.get(k, 0):
            scans.loc[i, ["failure_reason", "failure_status"]] = "not_converged"
            scans.loc[i, ["hit_grid_ceiling", "scan_incomplete"]] = False
    return scans


def load(derived: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the benchmark's results (``study == "main"``) and its scans, and flag unusable rows."""
    runs = pd.read_csv(derived / "runs.csv")
    runs = runs[runs.study == "main"].reset_index(drop=True)
    scans = pd.read_csv(derived / "scans.csv")
    # Display names: the Moebius system is "moebius" in the figures, without the
    # 36e40o active-space suffix its data directory carries.
    runs["molecule_short"] = runs.molecule_short.replace(DISPLAY_NAME)
    runs["not_converged"] = _flag_unconverged(runs)
    runs["overflow"] = _sbd_overflow(runs)
    scans = _reach_not_converged(runs, scans)
    scans = _reach_overflow(runs, scans)
    runs["label"] = runs.variant_id.map(VARIANTS).fillna(runs.variant_id)
    return runs, scans


def _valid(runs: pd.DataFrame) -> pd.DataFrame:
    """Rows with a usable measurement.

    Drops silent failures (status ``ok`` but a zero energy and a ``None`` convergence flag) and every result its
    backend reports as not converged (see _flag_unconverged), so one rule holds
    across all figures and tables.
    """
    ok = runs[(runs.status == "ok") & runs.subspace_dim.notna()].copy()
    if "not_converged" in ok:
        ok = ok[~ok.not_converged]
    if "overflow" in ok:
        ok = ok[~ok.overflow]
    # also torch-sci's non-convergence sentinel: status ok, energy exactly -1.0
    bad = (
        ok.total_energy_mean.isna()
        | (ok.total_energy_mean.abs() < 1e-9)
        | (ok.total_energy_mean == -1.0)
    )
    return ok[~bad]


# --------------------------------------------------------------------------
# fig 1: time vs subspace dimension, per molecule
# --------------------------------------------------------------------------
def fig_time_vs_dim(runs: pd.DataFrame, out: Path, dataset: str, tag: str) -> None:
    """Solver wall time against subspace dimension, one panel per molecule."""
    d = _valid(runs[runs.dataset == dataset])
    mols = sorted(d.molecule_short.unique())
    ncol = 4
    nrow = -(-len(mols) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.5 * nrow), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, mol in zip(axes, mols):
        g = d[d.molecule_short == mol]
        for vid, gg in g.groupby("variant_id"):
            gg = gg.sort_values("subspace_dim")
            agg = gg.groupby("subspace_dim").solver_time_mean_s.min()
            if agg.empty:
                continue
            row = gg.iloc[0]
            ax.plot(agg.index, agg.values, **style(vid, row.solver_name, row.device))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(mol_label(mol), fontsize=9)
        ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(LogLocator(numticks=5))
    for ax in axes[len(mols) :]:
        ax.set_visible(False)

    handles = [plt.Line2D([], [], label=lab, **style(vid)) for vid, lab in VARIANTS.items()]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        **LEGEND_HANDLE,
    )
    fig.supxlabel("subspace dimension (determinants)", fontsize=10, y=0.055)
    fig.supylabel("solver wall time (s)", fontsize=10)
    fig.tight_layout(rect=(0.02, 0.07, 1, 1))
    fig.savefig(out / f"time_vs_dim_{tag}.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# fig 2: reach, annotated by which wall was hit
# --------------------------------------------------------------------------
REASON_STYLE = {
    "cuda_oom": ("#c44e52", "CUDA OOM"),
    "host_oom": ("#8172b2", "host OOM"),
    "timeout": ("#dd8452", "walltime"),
    "not_converged": ("#55a868", "not converged"),
    "integer_overflow": ("#5a5a5a", "integer overflow"),
    "error": ("#937860", "error"),
    "missing": ("#b0b0b0", "missing (OOM-killed)"),
    "incomplete": ("#000000", "scan cut short"),
}


def fig_reach(runs: pd.DataFrame, scans: pd.DataFrame, out: Path, dataset: str, tag: str) -> None:
    """Reach per configuration, faceted by system, coloured by termination reason.

    One panel per system with the configurations named on the y-axis: a single
    grouped bar chart cannot say *which* backend a bar belongs to, and the
    attribution is the point of the figure.
    """
    d = _valid(runs[runs.dataset == dataset])
    d = d[~d.not_converged]  # reach is the largest converged subspace
    reach = d.groupby(["molecule_short", "variant_id", "label"]).subspace_dim.max().reset_index()

    sc = scans[scans.dataset == dataset].copy()
    sc["mol_short"] = (
        sc.molecule.str.rsplit("/", n=1).str[-1].str.replace("_", "-").str.lower()
    ).replace(DISPLAY_NAME)
    # Scans record the solver config id, which omits the spin suffix that runs carry
    # (e.g. scans say "dice_cpu", runs say "dice_cpu_spin_sq_0"). Appending
    # "_spin_sq_null" unconditionally is wrong for any backend whose only
    # configuration carries the _spin_sq_0 suffix (dice), so that mapping produced
    # "dice_cpu_spin_sq_null", matched nothing, and left every dice bar with a NaN
    # failure reason -- i.e. coloured as "grid ceiling" when 9 of its 12 scans in
    # fact died on host memory. Resolve against the variant ids actually present
    # instead of assuming the suffix.
    known = set(reach.variant_id)

    def _align(solver: str) -> str:
        if solver in known:
            return solver
        for suffix in ("_spin_sq_null", "_spin_sq_0"):
            if solver + suffix in known:
                return solver + suffix
        return solver

    sc["variant_id"] = sc.solver.map(_align)
    unmatched = set(sc.variant_id) - known
    if unmatched:  # loud rather than a silently blue bar
        print(f"  [fig_reach/{tag}] WARNING unmatched scan solvers: {sorted(unmatched)}")
    reach = reach.merge(
        sc[["mol_short", "variant_id", "failure_reason"]].rename(
            columns={"mol_short": "molecule_short"}
        ),
        on=["molecule_short", "variant_id"],
        how="left",
    )

    mols = sorted(reach.molecule_short.unique())
    order = [v for v in VARIANTS if v in set(reach.variant_id)]
    ncol = 4
    nrow = -(-len(mols) // ncol)
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(3.3 * ncol, 0.20 * len(order) * nrow + 1.8), sharex=True
    )
    axes = axes.ravel()

    for ax, mol in zip(axes, mols):
        g = reach[reach.molecule_short == mol].set_index("variant_id").reindex(order)
        y = range(len(order))
        colours = [
            REASON_STYLE.get(r, ("#4c72b0", ""))[0] if isinstance(r, str) else "#4c72b0"
            for r in g.failure_reason
        ]
        ax.barh(list(y), g.subspace_dim.fillna(0), color=colours, height=0.75)
        ax.set_yticks(list(y), [VARIANTS[v] for v in order], fontsize=5.5)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_title(mol_label(mol), fontsize=8)
        ax.grid(True, axis="x", alpha=0.25, linewidth=0.5)
        ax.tick_params(axis="x", labelsize=6)
    for ax in axes[len(mols) :]:
        ax.set_visible(False)
    # y labels only on the left column, to keep the panels readable
    for i, ax in enumerate(axes[: len(mols)]):
        if i % ncol:
            ax.set_yticklabels([])

    handles = [plt.Rectangle((0, 0), 1, 1, color="#4c72b0", label="grid ceiling (no failure)")]
    # Only the reasons some bar in this figure actually carries.
    present = set(reach.failure_reason.dropna())
    handles += [
        plt.Rectangle((0, 0), 1, 1, color=c, label=lab)
        for r, (c, lab) in REASON_STYLE.items()
        if r in present
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.015),
    )
    fig.supxlabel("largest subspace dimension reached (determinants)", fontsize=9, y=0.045)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / f"reach_{tag}.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# fig 4: memory scaling
# --------------------------------------------------------------------------
def _agg_bins(d: pd.DataFrame, dataset: str, col: str) -> pd.DataFrame:
    """Median of ``col`` over molecules, per configuration and dimension bin.

    The synthetic dataset needs no binning: D = n_alpha**2 takes the same values on
    every molecule. Quantum-sampled dimensions differ per molecule, so they are
    grouped into half-decade bins centred on 10^(k/2), which keeps each subsample
    rung's molecules together, and each marker sits at the median D of its bin.
    ``n`` is the number of molecules contributing, which the marker area encodes.
    """
    d = d.groupby(["molecule_short", "subspace_dim", "variant_id"], as_index=False)[col].mean()
    if dataset == HF:
        d["bin"] = d.subspace_dim
    else:
        d["bin"] = np.round(np.log10(d.subspace_dim) * 2) / 2
    return (
        d
        .groupby(["variant_id", "bin"])
        .agg(x=("subspace_dim", "median"), y=(col, "median"), n=("molecule_short", "nunique"))
        .reset_index()
    )


AGG_AREA = 7.0  # marker area (pt^2) per contributing molecule
AGG_LINE_MIN = 3  # draw only points pooling at least this many molecules


def fig_time_agg(runs: pd.DataFrame, out: Path) -> None:
    """Median wall time over molecules against subspace dimension, both datasets.

    The single-panel-per-dataset summary of fig_time_vs_dim. A median over
    molecules mixes molecules differently where configurations stop at different
    sizes, so every marker's area is proportional to how many molecules it pools.
    Points pooling fewer than AGG_LINE_MIN molecules are not drawn: a median of one
    or two molecules is not a summary, and a bin edge can isolate a single molecule
    (mol_672 at N=500 on the corrected shots).
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True)
    for ax, (dataset, title) in zip(axes, [(SHOTS, "quantum-sampled"), (HF, "synthetic")]):
        b = _agg_bins(_valid(runs[runs.dataset == dataset]), dataset, "solver_time_mean_s")
        for vid in VARIANTS:
            g = b[b.variant_id == vid].sort_values("x")
            if g.empty:
                continue
            st = style(vid)
            g = g[g.n >= AGG_LINE_MIN]
            ax.plot(
                g.x,
                g.y,
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                alpha=st["alpha"],
                zorder=st["zorder"],
            )
            ax.scatter(
                g.x,
                g.y,
                s=AGG_AREA * g.n,
                marker=st["marker"],
                color=st["color"],
                alpha=st["alpha"],
                linewidths=0,
                zorder=st["zorder"] + 0.5,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("subspace dimension (determinants)")
        ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
    axes[0].set_ylabel("median solver wall time (s)")

    handles = [plt.Line2D([], [], label=lab, **style(vid)) for vid, lab in VARIANTS.items()]
    # One row per marker shape (GPU circles, hybrid triangles, CPU squares). Legends
    # fill column by column, so interleave the three shapes to get them as rows.
    sizes = [
        plt.Line2D(
            [],
            [],
            linestyle="",
            marker=m,
            color="#777777",
            markersize=np.sqrt(AGG_AREA * n),
            label=f"{n}",
        )
        for n in (3, 6, 12)
        for m in (GPU_MARKER, HYBRID_MARKER, CPU_MARKER)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.40, -0.09),
        **LEGEND_HANDLE,
    )
    fig.legend(
        handles=sizes,
        title="molecules",
        title_fontsize=7.5,
        loc="lower right",
        ncol=3,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(1.0, -0.09),
        handletextpad=0.2,
        columnspacing=0.8,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "time_vs_dim_agg.pdf", bbox_inches="tight")
    plt.close(fig)


# arpack, lobpcg and primme share the GPU matvec, so their memory curves coincide
# wherever all three ran and the last one drawn hides the others. Nest them instead:
# widest line and largest marker underneath, narrowest on top, so a coincident
# stretch reads as a three-colour stripe and a split shows each curve on its own.
# groupby draws variants alphabetically, which puts arpack first and primme last.
NESTED = {"arpack": (3.4, 7.0), "lobpcg": (2.0, 5.0), "primme": (0.8, 2.5)}


# Draw the nested families widest first so the narrower lines stay on top; the rest
# keep legend order.
NESTED_ORDER = sorted(VARIANTS, key=lambda v: -NESTED.get(family(v), (0.0, 0.0))[0])


def _nested(st: dict, variant_id: str) -> dict:
    lw_ms = NESTED.get(family(variant_id))
    if lw_ms:
        st = {**st, "linewidth": lw_ms[0], "markersize": lw_ms[1], "alpha": 1.0}
    return st


# Every quantum-sampled configuration's ladder contains these sizes; some configurations
# also have 9000, 11000, 13000 and 14000, which would otherwise show as spurious drops in
# the configuration count.
MAIN_SAMPLED_LADDER = [100, 200, 500, 1000, 2000, 5000, 6000, 7000, 8000, 10000, 12000, 15000]


def fig_datasets(runs: pd.DataFrame, out: Path, data_root: Path) -> None:
    """How the two datasets are built, and how far the configurations get on them.

    Top: quantum-sampled shots surviving the particle-number filter and their
    distinct bitstrings; quantum-sampled dimension per number of bitstrings drawn against the
    (2N)^2 bound; synthetic excitation rank needed per n_alpha. Bottom: number of
    configurations converged at each size, in both datasets. Inputs beyond runs: ``dataset_samples.csv`` (raw sample counts) and
    ``synthetic_manifest.csv`` (excitation rank per synthetic subspace size).
    """
    mols = sorted(runs.molecule_short.unique())
    cmap = plt.get_cmap("tab20")
    colour = {m: cmap(i) for i, m in enumerate(mols)}
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.6))

    # (a) raw samples and distinct bitstrings that survive the particle-number filter
    counts = pd.read_csv(data_root / "dataset_samples.csv").set_index("molecule_short")
    raw = counts.raw_samples
    distinct = counts.distinct_surviving_bitstrings
    x = np.arange(len(mols))
    a0 = ax[0][0]
    # Raw shots are >99.9 % distinct (moebius 92 %) and surviving shots >99 % distinct (moebius 70 %),
    # so shot and distinct-bitstring counts are near-identical; the text says so and
    # the panel shows one bar of each kind.
    a0.bar(x - 0.2, [raw.get(m, np.nan) for m in mols], 0.4, color="#d9dde3", label="raw samples")
    a0.bar(
        x + 0.2,
        [distinct[m] for m in mols],
        0.4,
        color=[colour[m] for m in mols],
        label="distinct after filtering",
    )
    a0.set_yscale("log")
    a0.set_xticks(x, [mol_label(m) for m in mols], rotation=60, ha="right", fontsize=7)
    a0.set_ylabel("count", fontsize=9)
    a0.set_title("quantum-sampled: raw samples and surviving bitstrings", fontsize=10)
    bar_handles, bar_labels = a0.get_legend_handles_labels()

    # (b, d, e) dimension per size and configurations converged per size
    for dataset, ax_dim, ax_cnt, xlab, name in [
        (SHOTS, ax[0][1], ax[1][1], "distinct bitstrings drawn, $N$", "quantum-sampled"),
        (HF, None, ax[1][2], r"$N_\alpha$ (distinct strings per spin)", "synthetic"),
    ]:
        d = _valid(runs[runs.dataset == dataset])
        d = d[d.size_dir.notna() & (d.size_dir > 0)]
        if dataset == SHOTS:
            d = d[d.size_dir.isin(MAIN_SAMPLED_LADDER)]
        for m in mols:
            g = d[d.molecule_short == m]
            if g.empty:
                continue
            dim = g.groupby("size_dir").subspace_dim.first().sort_index()
            ncfg = g.groupby("size_dir").variant_id.nunique().reindex(dim.index)
            if ax_dim is not None:
                ax_dim.plot(dim.index, dim.values, marker="o", ms=3, lw=1.2, color=colour[m])
            ax_cnt.plot(ncfg.index, ncfg.values, marker="o", ms=3, lw=1.2, color=colour[m])
        if ax_dim is not None:
            xs = np.array(MAIN_SAMPLED_LADDER)
            ax_dim.plot(xs, (2 * xs) ** 2, "k--", lw=1, label=r"bound $(2N)^2$")
            ax_dim.set_xscale("log")
            ax_dim.set_yscale("log")
            ax_dim.set_xlabel(xlab, fontsize=9)
            ax_dim.set_ylabel("subspace dimension $D$", fontsize=9)
            ax_dim.set_title(f"{name}: dimension per size", fontsize=10)
            ax_dim.legend(fontsize=7, frameon=False, loc="upper left")
        ax_cnt.set_xscale("log")
        n_cfg = len(VARIANTS)
        ax_cnt.set_ylim(0, n_cfg + 0.8)
        ax_cnt.set_yticks(range(0, n_cfg + 1, 2))
        ax_cnt.set_xlabel(xlab, fontsize=9)
        ax_cnt.set_ylabel(f"configurations converged (of {n_cfg})", fontsize=9)
        ax_cnt.set_title(f"{name}: configurations converged", fontsize=10)

    # (c) synthetic: excitation rank needed for each (molecule, n_alpha) as a grid;
    # a row ends where the molecule's alpha-string pool C(norb, n_occ) is used up
    man = pd.read_csv(data_root / "synthetic_manifest.csv")
    man["molecule_short"] = man.molecule.str.replace("_", "-").str.lower().replace(DISPLAY_NAME)
    a2 = ax[0][2]
    rungs = sorted(man.n_alpha.unique())
    col_of = {n: i for i, n in enumerate(rungs)}
    row_of = {m: i for i, m in enumerate(reversed(mols))}
    ranks = sorted(man.excitation.unique())
    rcmap = plt.get_cmap("viridis", len(ranks))
    for _, c in man.iterrows():
        xi, yi = col_of[c.n_alpha], row_of[c.molecule_short]
        a2.add_patch(
            plt.Rectangle(
                (xi - 0.45, yi - 0.4), 0.9, 0.8, lw=0, color=rcmap(ranks.index(c.excitation))
            )
        )
        a2.text(
            xi,
            yi,
            str(int(c.excitation)),
            ha="center",
            va="center",
            fontsize=6.5,
            color="white" if c.excitation <= ranks[len(ranks) // 2] else "black",
        )
    a2.set_xlim(-0.6, len(rungs) - 0.4)
    a2.set_ylim(-0.6, len(mols) - 0.4)
    a2.set_xticks(
        range(len(rungs)),
        [f"{n // 1000}k" if n >= 1000 else str(n) for n in rungs],
        rotation=60,
        fontsize=7,
    )
    a2.set_yticks(range(len(mols)), [mol_label(m) for m in reversed(mols)], fontsize=7)
    a2.set_xlabel(r"$N_\alpha$ (distinct strings per spin)", fontsize=9)
    a2.set_title("synthetic: excitation rank $r$ per size", fontsize=10)

    for row in ax:
        for a in row:
            a.grid(True, alpha=0.25, linewidth=0.5)
            a.tick_params(labelsize=8)
    ax[0][0].grid(False)
    ax[0][2].grid(False)
    # bottom-left slot holds the molecule legend
    ax[1][0].axis("off")
    leg = ax[1][0].legend(
        handles=[
            plt.Line2D([], [], color=colour[m], marker="o", ms=4, lw=1.2, label=mol_label(m))
            for m in mols
        ],
        loc="lower center",
        ncol=2,
        fontsize=8,
        frameon=False,
        title="molecule",
    )
    ax[1][0].add_artist(leg)
    ax[1][0].legend(
        bar_handles,
        bar_labels,
        loc="upper center",
        fontsize=8,
        frameon=False,
        title="top-left panel",
    )
    fig.tight_layout()
    fig.savefig(out / "datasets_samples.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_memory_agg(runs: pd.DataFrame, out: Path) -> None:
    """Median peak memory over molecules against subspace dimension.

    The summary of fig_memory: host RAM (top) and GPU memory (bottom) for both
    datasets, aggregated as in fig_time_agg. Same exclusions as the per-molecule
    figures: no dice on host memory (its solver process is not measured), GPU
    configurations only and no zero readings on GPU memory.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.2), sharex=True)
    for row, (which, col, ylab) in enumerate([
        ("host", "peak_ram_mb_mean", "median peak host RAM (GiB)"),
        ("vram", "peak_vram_mb_mean", "median peak GPU memory (GiB)"),
    ]):
        for ax, (dataset, title) in zip(axes[row], [(SHOTS, "quantum-sampled"), (HF, "synthetic")]):
            d = _valid(runs[runs.dataset == dataset])
            d = d[d[col].notna()]
            if which == "host":
                d = d[~d.variant_id.str.startswith("dice")]
            else:
                d = d[d.variant_id.str.contains("_gpu") & (d[col] > 0)]
            b = _agg_bins(d, dataset, col)
            for vid in NESTED_ORDER:
                g = b[b.variant_id == vid].sort_values("x")
                if g.empty:
                    continue
                st = _nested(style(vid), vid)
                g = g[g.n >= AGG_LINE_MIN]
                ax.plot(
                    g.x,
                    g.y / MB_PER_GIB,
                    color=st["color"],
                    linestyle=st["linestyle"],
                    linewidth=st["linewidth"],
                    alpha=st["alpha"],
                    zorder=st["zorder"],
                )
                ax.scatter(
                    g.x,
                    g.y / MB_PER_GIB,
                    s=AGG_AREA * g.n,
                    marker=st["marker"],
                    color=st["color"],
                    alpha=st["alpha"],
                    linewidths=0,
                    zorder=st["zorder"] + 0.5,
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(title, fontsize=10)
            ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
            if row == 1:
                ax.set_xlabel("subspace dimension (determinants)")
        axes[row][0].set_ylabel(ylab)

    handles = [
        plt.Line2D([], [], label=lab, **_nested(style(vid), vid))
        for vid, lab in VARIANTS.items()
        if not vid.startswith("dice")
    ]
    sizes = [
        plt.Line2D(
            [],
            [],
            linestyle="",
            marker=m,
            color="#777777",
            markersize=np.sqrt(AGG_AREA * n),
            label=f"{n}",
        )
        for n in (3, 6, 12)
        for m in (GPU_MARKER, HYBRID_MARKER, CPU_MARKER)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.40, -0.05),
        **LEGEND_HANDLE,
    )
    fig.legend(
        handles=sizes,
        title="molecules",
        title_fontsize=7.5,
        loc="lower right",
        ncol=3,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(1.0, -0.05),
        handletextpad=0.2,
        columnspacing=0.8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "memory_agg.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_memory(runs: pd.DataFrame, out: Path, dataset: str, which: str) -> None:
    """Peak memory against subspace dimension, one panel per molecule.

    ``which`` is "host" or "vram". Deliberately the same 4x3 molecule grid as
    fig_time_vs_dim, in the same molecule order, so a reader already oriented in the
    timing figures can read these without re-learning the layout. One quantity per
    figure rather than host and VRAM as alternating rows: four panels of the same
    kind are easier to scan than two interleaved kinds.

    Faceting by molecule is what makes the slopes meaningful: memory per determinant
    depends on orbital count, and these molecules span 16 to 40 orbitals, so a single
    pooled panel would mix that variation into the trend.

    The VRAM figure shows GPU configurations only -- the CPU ones hold a constant
    0.2-0.5 GiB of incidental allocation regardless of subspace, which would be five
    flat lines carrying no information.
    """
    col = "peak_ram_mb_mean" if which == "host" else "peak_vram_mb_mean"
    ylab = "peak host RAM (GiB)" if which == "host" else "peak GPU memory (GiB)"
    d = _valid(runs[runs.dataset == dataset])
    d = d[d[col].notna()]
    if which == "host":
        # Dice solves in an external mpirun process; the host poller reads only
        # the Python process's RSS, so its curve would show the wrapper, not the
        # solver (3-6 GiB plotted against a job that hit its 200 GiB cap).
        d = d[~d.variant_id.str.startswith("dice")]
    if which == "vram":
        # A polled peak of exactly zero is a sub-second solve the poller never
        # sampled (torch's allocator records a real peak for the same run).
        d = d[d.variant_id.str.contains("_gpu") & (d[col] > 0)]
    mols = sorted(d.molecule_short.unique())
    ncol = 4
    nrow = -(-len(mols) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 2.5 * nrow), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, mol in zip(axes, mols):
        g = d[d.molecule_short == mol]
        for vid, gg in g.groupby("variant_id"):
            agg = gg.groupby("subspace_dim")[col].mean().sort_index()
            if agg.empty:
                continue
            r0 = gg.iloc[0]
            ax.plot(
                agg.index,
                agg.values / MB_PER_GIB,
                **_nested(style(vid, r0.solver_name, r0.device), vid),
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(mol_label(mol), fontsize=9)
        ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(LogLocator(numticks=5))
    for ax in axes[len(mols) :]:
        ax.set_visible(False)

    handles = [
        plt.Line2D([], [], label=lab, **_nested(style(vid), vid))
        for vid, lab in VARIANTS.items()
        if (which == "host" and not vid.startswith("dice")) or "_gpu" in vid
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
        **LEGEND_HANDLE,
    )
    fig.supxlabel("subspace dimension (determinants)", fontsize=10, y=0.055)
    fig.supylabel(ylab, fontsize=10)
    fig.tight_layout(rect=(0.02, 0.07, 1, 1))
    fig.savefig(out / f"memory_{which}_{TAG[dataset]}.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# accuracy: energy spread and spin contamination vs dimension, both datasets
# --------------------------------------------------------------------------
def fig_accuracy(runs: pd.DataFrame, out: Path) -> None:
    """Energy deviation and spin contamination against subspace dimension.

    Both rows are per configuration, on the same footing. Energy is shown as the
    deviation from the LOWEST energy obtained in that (molecule, dimension) cell: an
    absolute energy is not comparable between molecules, but a deviation within a
    cell is, every configuration there having solved the same eigenproblem. Spin
    contamination is absolute already -- zero is correct for these closed-shell
    ground states -- so it needs no reference.

    Energy markers are the MEAN over molecules: an energy error confined to a few
    molecules (sbd's six deepest synthetic cells, converged by its own residual but
    64-127 mHa off) would vanish under a median. Spin markers stay the median,
    their message being the typical growth with dimension. The reference energy of
    a cell comes only from converged results (_valid), so a non-converged result
    lying below everyone cannot inflate the others' deviations.
    """
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.0), sharex="col")
    # Log axes cannot show zero, and ~11% of cells are exact ties, so a floor is
    # needed. Set it below the smallest real value (5.7e-11 mHa, 4.2e-12 in S^2)
    # rather than at a round number, so every measured point lands at its own value
    # and only the exact zeros are pinned.
    FLOOR_E, FLOOR_S = 1e-10, 1e-12
    for col, (dataset, title) in enumerate([(SHOTS, "quantum-sampled"), (HF, "synthetic")]):
        d = _valid(runs[runs.dataset == dataset])
        keys = ["molecule_short", "subspace_dim"]
        d = d.sort_values(keys + ["subsample_size"]).drop_duplicates(keys + ["variant_id"])
        # Sentinel energies (torch-sci writes -1.0 on non-convergence) would otherwise
        # become the cell minimum and push every other backend's deviation sky-high.
        # Drop torch-sci's -1.0 non-convergence sentinel entirely: as a cell minimum
        # it would make every other backend's deviation astronomical, and as a
        # member it is not an energy at all.
        d = d[d.total_energy_mean.notna() & (d.total_energy_mean < -1.0 - 1e-9)].copy()
        d["dE"] = (
            d.total_energy_mean - d.groupby(keys).total_energy_mean.transform("min")
        ) * 1000.0
        d["decade"] = np.floor(np.log10(d.subspace_dim))

        for row, (col_name, floor, ylab) in enumerate([
            ("dE", FLOOR_E, "mean energy above best in cell (mHa)"),
            ("spin_squared_mean", FLOOR_S, r"median spin contamination $\langle S^2 \rangle$"),
        ]):
            ax = axes[row][col]
            vlist = [v for v in VARIANTS if v in set(d.variant_id)]
            for vid, g in d[d[col_name].notna()].groupby("variant_id"):
                if vid not in vlist:
                    continue
                agg = g.groupby("decade")[col_name].agg(
                    centre="mean" if col_name == "dE" else "median",
                    n="size",
                )
                agg = agg[agg.n >= 2]
                if agg.empty:
                    continue
                x = g.groupby("decade").subspace_dim.median().reindex(agg.index)
                r0 = g.iloc[0]
                st = style(vid, r0.solver_name, r0.device)
                ax.plot(x, agg["centre"].clip(lower=floor), **st)
                # Medians only. Eleven configurations on one axis cannot carry a
                # spread indicator legibly: filled IQR bands occlude each other,
                # band edges are worse, and error bars need a fake x offset to stay
                # distinguishable, which puts markers where no measurement sits.
                # The typical spread is reported in the text instead.
            if row == 0:
                ax.set_title(f"{title} dataset", fontsize=10)
            else:
                ax.set_xlabel("subspace dimension (determinants)", fontsize=9)
            if col == 0:
                ax.set_ylabel(ylab, fontsize=9)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.25, linewidth=0.5)
            ax.tick_params(labelsize=8)

    handles = [plt.Line2D([], [], label=lab, **style(v)) for v, lab in VARIANTS.items()]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
        **LEGEND_HANDLE,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "accuracy_vs_dim.pdf", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------
def table_equal_subspace(runs: pd.DataFrame) -> pd.DataFrame:
    """Per molecule: fastest/slowest at the largest all-variant subspace.

    The numbers it prints are quoted in the text: which configuration is fastest per
    system, and the fastest-to-slowest range.
    """
    rows = []
    for exp, tag in [(SHOTS, "shots"), (HF, "hf")]:
        d = _valid(runs[(runs.dataset == exp) & (runs.all_converged == True)])  # noqa: E712
        for mol, g in d.groupby("molecule_short"):
            per = g.groupby("variant_id").subspace_dim.apply(set)
            if len(per) < 2:
                continue
            common = set.intersection(*per.values)
            if not common:
                continue
            dim = max(common)
            t = g[g.subspace_dim == dim].groupby("label").solver_time_mean_s.min()
            rows.append({
                "round": tag,
                "molecule": mol,
                "dim": int(dim),
                "n_variants": len(t),
                "fastest": t.idxmin(),
                "t_fast_s": round(t.min(), 1),
                "slowest": t.idxmax(),
                "t_slow_s": round(t.max(), 1),
                "spread": round(t.max() / t.min(), 1),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df


def table_molecules(runs: pd.DataFrame, tabdir: Path) -> None:
    """System table: orbitals, electrons, qubits, and reach in each round."""
    d = _valid(runs)
    shots = d[d.dataset == SHOTS]
    hf = d[d.dataset == HF]
    meta = shots.groupby("molecule_short").agg(
        norb=("n_orbitals", "max"),
        na=("n_electrons_alpha", "max"),
        nb=("n_electrons_beta", "max"),
        nq=("n_qubits", "max"),
        bits=("n_unique_bitstrings", "max"),
        dim_shots=("subspace_dim", "max"),
    )
    meta["dim_hf"] = hf.groupby("molecule_short").subspace_dim.max()
    tabdir.mkdir(parents=True, exist_ok=True)
    # Every system is closed-shell (N_alpha == N_beta), so one column carries both.
    assert (meta.na == meta.nb).all(), "open-shell system: restore the N_alpha/N_beta column"
    body = "\n".join(
        (
            r"\fefours{}"
            if i == "fe4s4"
            else r"\halfmobius{}"
            if i == "moebius"
            else f"\\texttt{{{i.replace('-', chr(92) + '_')}}}"
        )
        + f" & {int(r.norb)} & {int(r.na)} & "
        f"{int(r.nq)} & \\num{{{int(r.bits)}}} & \\num{{{r.dim_shots:.2e}}} & "
        + (f"\\num{{{r.dim_hf:.2e}}}" if pd.notna(r.dim_hf) else "--")
        + " \\\\"
        for i, r in meta.iterrows()
    )
    (tabdir / "molecules.tex").write_text(
        "\\begin{tabular}{lrrrrrr}\n\\toprule\nsystem & $N_{\\mathrm{orb}}$ & "
        "electrons per spin & qubits & distinct bitstrings & "
        "max $D$ (quantum-sampled) & max $D$ (synthetic) \\\\\n"
        f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


def table_time_ratio(runs: pd.DataFrame) -> pd.DataFrame:
    """Median wall time vs the GPU baseline, over matched (system, dim) points.

    Matching on subspace dimension is essential: an unmatched mean would mix
    points at different subspace sizes and conflate speed with reach.
    """
    base = "torch_sci_gpu_spin_sq_null"
    d = _valid(runs[runs.dataset.isin([SHOTS, HF])])
    # One row per (dataset, system, configuration, subspace). Once a system's
    # bitstring pool saturates, successive ladder rungs re-measure the SAME
    # subspace (e.g. mol_672 repeats D=6,517,809 from rung 2000 to 15000), so the
    # merge key below is not unique without this. Left as-is it becomes a
    # many-to-many join -- 8 repeats on both sides yield 64 rows -- which weights
    # saturated systems by the square of their repeat count. Keep the first rung
    # that produced each subspace, sorting by subsample size so "first" means the
    # smallest count that reached it rather than lexicographic glob order.
    keys = ["dataset", "molecule_short", "subspace_dim"]
    d = d.sort_values(keys + ["subsample_size"]).drop_duplicates(keys + ["variant_id"])
    b = d[d.variant_id == base][keys + ["solver_time_mean_s"]].rename(
        columns={"solver_time_mean_s": "t_base"}
    )
    j = d.merge(b, on=keys, validate="many_to_one")
    j["ratio"] = j.solver_time_mean_s / j.t_base
    # Per dataset, not pooled: several configurations differ substantially between
    # the two (sbd is 3.7x on the quantum-sampled data and 0.48x on the synthetic,
    # so a pooled median sits on the wrong side of 1 for one of them), and the text
    # quotes the two orderings separately.
    agg = (
        j
        .groupby(["dataset", "variant_id", "label"])
        .agg(median=("ratio", "median"), n=("ratio", "size"))
        .reset_index()
        .sort_values(["dataset", "median"])
    )
    return agg


def fig_kernel(derived: Path, out: Path) -> pd.DataFrame:
    """Hybrids by kernel and device: GPU Triton, GPU batched, CPU batched; both datasets.

    Top: median wall time over molecules against subspace dimension (half-decade bins),
    solid GPU Triton, dashed GPU batched, dotted CPU batched, torch-sci (GPU) for
    reference. Middle: kernel effect, batched / Triton time on the GPU. Bottom: device
    effect, CPU / GPU time with the same batched kernel. Ratios use converged results at
    subspaces both variants completed, median per bin.
    """
    raw = pd.read_csv(derived / "runs.csv")
    ok = (
        raw.status.eq("ok")
        & raw.total_energy_mean.notna()
        & (raw.total_energy_mean < -1.0 - 1e-9)
        & (raw.n_converged >= raw.num_runs)
    )
    raw = raw[ok]
    keys = ["molecule_short", "subspace_dim"]

    def bins(d: pd.Series) -> pd.Series:
        return np.round(np.log10(d) * 2) / 2

    def binned(t: pd.Series) -> pd.DataFrame:
        g = t.reset_index()
        g["b"] = bins(g.subspace_dim)
        m = g.groupby("b").agg(
            x=("subspace_dim", "median"), y=(t.name, "median"), n=("molecule_short", "nunique")
        )
        return m[m.n >= AGG_LINE_MIN]

    fig, ax = plt.subplots(
        3, 2, figsize=(10, 8.4), sharex="col", gridspec_kw={"height_ratios": [2, 1, 1]}
    )
    rows = []
    for col, exp in enumerate((SHOTS, HF)):
        for solver in HYBRIDS:
            v = f"{solver}_spin_sq_null"
            st = style(v)

            def pick(study: str, var: str, raw: pd.DataFrame = raw, exp: str = exp) -> pd.Series:
                rows = raw[(raw.study == study) & (raw.dataset == exp) & (raw.variant_id == var)]
                return rows.groupby(keys).solver_time_mean_s.min()

            tri = pick("main", v).rename("t")
            bat = pick("batched_kernel", v).rename("t")
            cpu = pick("cpu_hybrids", v.replace("_gpu_", "_cpu_")).rename("t")
            for t, ls in ((tri, "-"), (bat, "--"), (cpu, ":")):
                m = binned(t)
                ax[0][col].plot(
                    m.x,
                    m.y,
                    color=st["color"],
                    linestyle=ls,
                    marker=st["marker"],
                    markersize=3.5,
                    linewidth=1.3,
                )
            for row, (num, den, name) in ((1, (bat, tri, "kernel")), (2, (cpu, bat, "device"))):
                r = (num / den).dropna().rename("r")
                m = binned(r)
                ax[row][col].plot(
                    m.x, m.y, color=st["color"], marker=st["marker"], markersize=3.5, linewidth=1.3
                )
                big = r[r.index.get_level_values("subspace_dim") >= 1e7]
                rows.append({
                    "dataset": exp,
                    "solver": solver,
                    "effect": name,
                    "n": len(r),
                    "median": r.median(),
                    "max": r.max(),
                    "median_above_1e7": big.median(),
                })
        ref = (
            raw[
                (raw.study == "main")
                & (raw.dataset == exp)
                & (raw.variant_id == "torch_sci_gpu_spin_sq_null")
            ]
            .groupby(keys)
            .solver_time_mean_s.min()
            .rename("t")
        )
        m = binned(ref)
        st = style("torch_sci_gpu_spin_sq_null")
        ax[0][col].plot(
            m.x, m.y, color=st["color"], marker=st["marker"], markersize=3.5, linewidth=1.3
        )
        ax[0][col].set_title("quantum-sampled" if exp == SHOTS else "synthetic", fontsize=10)
        for row in (1, 2):
            ax[row][col].axhline(1.0, color="#333333", linewidth=0.8, linestyle=":")
            ax[row][col].set_yscale("log")
        ax[2][col].set_xlabel("subspace dimension (determinants)")
        for a in ax[:, col]:
            a.set_xscale("log")
            a.grid(True, which="major", alpha=0.25, linewidth=0.5)
        ax[0][col].set_yscale("log")
    ax[0][0].set_ylabel("median solver wall time (s)")
    ax[1][0].set_ylabel("kernel effect\nbatched / Triton (GPU)")
    ax[2][0].set_ylabel("device effect\nCPU / GPU (batched)")
    handles = [
        plt.Line2D(
            [],
            [],
            label=VARIANTS[f"{s}_spin_sq_null"].replace(" (hybrid)", ""),
            color=style(f"{s}_spin_sq_null")["color"],
            marker=style(f"{s}_spin_sq_null")["marker"],
        )
        for s in HYBRIDS
    ]
    handles += [
        plt.Line2D(
            [],
            [],
            label="torch-sci (GPU)",
            **{k: style("torch_sci_gpu_spin_sq_null")[k] for k in ("color", "marker")},
        ),
        plt.Line2D([], [], color="#555555", linestyle="-", label="GPU, Triton kernel"),
        plt.Line2D([], [], color="#555555", linestyle="--", label="GPU, batched kernel"),
        plt.Line2D([], [], color="#555555", linestyle=":", label="CPU, batched kernel"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.06),
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out / "kernel_hybrids.pdf", bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


# fulqrum (0.4.5) in place of the batched kernel under the CPU hybrids, in three modes. The
# Each mode is a ``study`` of ``runs.csv``: ``fulqrum_<mode>``.
FULQRUM = {
    "csr": ("_fulqrum_csr_cpu", "fulqrum, CSR", "-"),
    "fast": ("_fulqrum_fast_cpu", "fulqrum, fast CSR", "-"),
    "free": ("_fulqrum_free_cpu", "fulqrum, matrix-free", "-"),
}


def fig_fulqrum(derived: Path, out: Path) -> pd.DataFrame:
    """CPU hybrids with fulqrum's Hamiltonian (three modes) against the batched kernel.

    Columns: quantum-sampled, synthetic. Top: median wall time over molecules and the
    three solvers against subspace dimension (half-decade bins). Bottom: median peak
    host RAM. Returns per-mode ratios to the batched kernel at shared subspaces.
    """
    raw = pd.read_csv(derived / "runs.csv")
    ok = (
        raw.status.eq("ok")
        & raw.total_energy_mean.notna()
        & (raw.total_energy_mean < -1.0 - 1e-9)
        & (raw.n_converged >= raw.num_runs)
    )
    raw = raw[ok]
    keys = ["molecule_short", "subspace_dim"]

    def bins(d: pd.Series) -> pd.Series:
        return np.round(np.log10(d) * 2) / 2

    modes = [("batched", None, "batched kernel", ":")] + [(k, *v) for k, v in FULQRUM.items()]
    colour = {"batched": "#555555", "csr": "#1f77b4", "fast": "#2ca02c", "free": "#d62728"}

    fig, ax = plt.subplots(2, 2, figsize=(10, 6.4), sharex="col")
    rows = []
    for col, exp in enumerate((SHOTS, HF)):
        per = {}
        for key, suffix, label, ls in modes:
            frames = []
            for s in ("arpack", "lobpcg", "primme"):
                study = "cpu_hybrids" if key == "batched" else f"fulqrum_{key}"
                v = f"{s}_cpu_spin_sq_null" if key == "batched" else f"{s}{suffix}_spin_sq_null"
                g = (
                    raw[(raw.study == study) & (raw.dataset == exp) & (raw.variant_id == v)]
                    .groupby(keys)
                    .agg(t=("solver_time_mean_s", "min"), m=("peak_ram_mb_mean", "max"))
                )
                frames.append(g.assign(solver=s).set_index("solver", append=True))
            per[key] = pd.concat(frames)
            g = per[key].reset_index()
            g["b"] = bins(g.subspace_dim)
            m = g.groupby("b").agg(
                x=("subspace_dim", "median"),
                t=("t", "median"),
                mem=("m", "median"),
                n=("molecule_short", "nunique"),
            )
            m = m[m.n >= AGG_LINE_MIN]
            for row, y in ((0, m.t), (1, m.mem / MB_PER_GIB)):
                ax[row][col].plot(
                    m.x,
                    y,
                    color=colour[key],
                    linestyle=ls,
                    marker="s",
                    markersize=3.5,
                    linewidth=1.3,
                    label=label,
                )
        for key in FULQRUM:
            j = per[key].join(per["batched"].add_suffix("_b"), how="inner")
            big = j[j.index.get_level_values("subspace_dim") >= 1e6]
            rows.append({
                "dataset": exp,
                "mode": key,
                "n": len(j),
                "time_ratio": (j.t / j.t_b).median(),
                "mem_ratio": (j.m / j.m_b).median(),
                "time_ratio_ge1e6": (big.t / big.t_b).median(),
                "mem_ratio_ge1e6": (big.m / big.m_b).median(),
                "max_dim": per[key].index.get_level_values("subspace_dim").max(),
                "max_peak_gib": per[key].m.max() / MB_PER_GIB,
            })
        ax[0][col].set_title("quantum-sampled" if exp == SHOTS else "synthetic", fontsize=10)
        ax[1][col].set_xlabel("subspace dimension (determinants)")
        for a in ax[:, col]:
            a.set_xscale("log")
            a.set_yscale("log")
            a.grid(True, which="major", alpha=0.25, linewidth=0.5)
    ax[0][0].set_ylabel("median solver wall time (s)")
    ax[1][0].set_ylabel("median peak host RAM (GiB)")
    handles, labels = ax[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
        **LEGEND_HANDLE,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "fulqrum_modes.pdf", bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


def main() -> None:
    """Write every figure and table to ``--out`` and print the quoted summary tables."""
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--data",
        type=Path,
        default=here / "data",
        help="directory with runs.csv, scans.csv, dataset_samples.csv and synthetic_manifest.csv",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=here / "output",
        help="figures/ and tables/ are written below this directory",
    )
    args = ap.parse_args()

    data = args.data.expanduser()
    figdir, tabdir = args.out.expanduser() / "figures", args.out.expanduser() / "tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir.mkdir(parents=True, exist_ok=True)
    runs, scans = load(data)

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "savefig.dpi": 200,
        "pdf.fonttype": 42,
    })

    fig_time_vs_dim(runs, figdir, SHOTS, "shots")
    fig_time_vs_dim(runs, figdir, HF, "hf")
    fig_time_agg(runs, figdir)
    fig_memory_agg(runs, figdir)
    fig_datasets(runs, figdir, data)
    kr = fig_kernel(data, figdir)
    print("\n=== hybrid kernel speedup (batched / Triton) ===")
    print(kr.to_string(index=False))
    fq = fig_fulqrum(data, figdir)
    print("\n=== fulqrum modes vs batched kernel (CPU hybrids) ===")
    print(fq.to_string(index=False))
    fig_reach(runs, scans, figdir, SHOTS, "shots")
    fig_reach(runs, scans, figdir, HF, "hf")
    fig_accuracy(runs, figdir)
    for _exp in (SHOTS, HF):
        for _which in ("host", "vram"):
            fig_memory(runs, figdir, _exp, _which)

    eq = table_equal_subspace(runs)
    table_molecules(runs, tabdir)
    tr = table_time_ratio(runs)
    print("\n=== median time vs torch-sci GPU (matched points) ===")
    print(tr.to_string(index=False))

    print(f"figures -> {figdir}")
    print("\n=== equal-subspace summary ===")
    print(eq.to_string(index=False))


if __name__ == "__main__":
    main()
