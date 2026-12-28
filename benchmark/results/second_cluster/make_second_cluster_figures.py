"""Table, figures and quoted numbers of the second-cluster replication (Supporting Information).

Reads ``data/second_cluster_runs.csv`` and ``data/second_cluster_scans.csv`` (one row per
configuration and subsample size (by ``role``), and one row per scan: the largest size
passed and why the next one stopped) together with the main benchmark's ``../data/runs.csv``.
Writes ``<out>/tables/second_cluster_setup.tex``,
``<out>/figures/second_cluster_{reach,time_vs_dim,memory_host}.pdf`` and
``<out>/macros/second_cluster_macros.tex`` (the numbers the text quotes).

Fe4S4 and the half-Möbius molecule are a subsample of the benchmark's data: small enough to
scan several times, and enough to show how much the results vary.

Usage:
    python make_second_cluster_figures.py                  # writes to ./output
    python make_second_cluster_figures.py --out /tmp/out
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RUNS_CSV, SCANS_CSV = DATA / "second_cluster_runs.csv", DATA / "second_cluster_scans.csv"
MAIN_RUNS_CSV = HERE.parent / "data" / "runs.csv"  # the main benchmark's results

# The pollers record memory in decimal MB (bytes / 1e6); figures report GiB (2**30 bytes),
# as the main paper's make_figures.py does.
MB_TO_GIB = 1e6 / 2**30

# The runs in second_cluster_runs.csv by ``role``:
#   main        the benchmark scans (one job per molecule x configuration)
#   next-size   later sizes of three scans, one job per size
#   second-job  the same cells run again later, used only for the between-job spread
MOLECULES = {"fe4s4": "fe4s4", "moebius-36e40o": "moebius"}
# Configurations, (solver, Hamiltonian) -> label, in the main paper's naming.
CONFIGS = {
    ("torch_sci", "gpu"): "torch-sci (GPU)",
    ("lobpcg", "gpu"): "lobpcg (hybrid)",
    ("arpack", "gpu"): "arpack (hybrid)",
    ("lobpcg", "batched"): "lobpcg (CPU)",
    ("arpack", "batched"): "arpack (CPU)",
}
# The configurations the supplement shows: those of the main paper's figures (GPU and hybrid) plus the
# CPU runs with the batched kernel (which carry the comparison of the CPU jobs' resources). The reach
# figure has the three of the main paper's reach figure.
SHOWN = [
    ("torch_sci", "gpu"),
    ("lobpcg", "gpu"),
    ("arpack", "gpu"),
    ("lobpcg", "batched"),
    ("arpack", "batched"),
]
REACH = SHOWN[:3]

# The main benchmark's rows for each configuration (``study`` and variant in runs.csv).
MAIN_SOURCES = {
    ("torch_sci", "gpu"): ("main", "torch_sci_gpu"),
    ("lobpcg", "gpu"): ("main", "lobpcg_gpu"),
    ("arpack", "gpu"): ("main", "arpack_gpu"),
    ("lobpcg", "batched"): ("cpu_hybrids", "lobpcg_cpu"),
    ("arpack", "batched"): ("cpu_hybrids", "arpack_cpu"),
}
# Colours, markers and line widths as in the main paper's make_figures.py: one colour per
# solver family, GPU circle, hybrid triangle, CPU square; a CPU variant in a darker shade of
# its family's colour, as the paper draws torch-sci on CPU.
FAMILY_COLOUR = {"torch_sci": "#1f77b4", "lobpcg": "#2ca02c", "arpack": "#8c564b"}
MOL_LABEL = {"fe4s4": "Fe$_4$S$_4$", "moebius": "half-Möbius"}

# Why a scan stopped: our reason -> (colour, label), in the main paper's REASON_STYLE.
REASON = {
    "done": ("#4c72b0", "grid ceiling (no failure)"),
    "cuda-oom": ("#c44e52", "CUDA OOM"),
    "int32": ("#5a5a5a", "integer overflow"),
    "not-run": ("#000000", "scan cut short"),
}
SIZES = [100, 200, 500, 1000, 2000, 5000, 6000, 7000, 8000, 10000, 12000, 15000]


def _main_runs() -> pd.DataFrame:
    """The main paper's results for the supplementary molecules and configurations."""
    p = pd.read_csv(MAIN_RUNS_CSV, low_memory=False)
    p = p[
        p.molecule_short.isin(MOLECULES)
        & (p.status == "ok")
        & p.subspace_dim.notna()
        & (p.n_converged >= p.num_runs)
        & (p.total_energy_mean < -1)
    ]
    rows = []
    for (solver, mode), (study, vid) in MAIN_SOURCES.items():
        q = p[
            (p.study == study) & (p.dataset == "quantum") & (p.variant_id == f"{vid}_spin_sq_null")
        ]
        g = q.groupby(["molecule_short", "subspace_dim"]).agg(
            t_mean=("solver_time_mean_s", "min"),
            e_mean=("total_energy_mean", "mean"),
            ram_mean_mb=("peak_ram_mb_mean", "mean"),
            vram_mean_mb=("peak_vram_mb_mean", "mean"),
        )
        rows.append(g.reset_index().assign(solver=solver, mode=mode))
    m = pd.concat(rows).rename(columns={"molecule_short": "molecule"})
    m["molecule"] = m.molecule.map(MOLECULES)
    return m.sort_values(["solver", "mode", "molecule", "subspace_dim"])


# --------------------------------------------------------------------------- build
def _view(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (molecule, configuration, size): the scans and their continuations."""
    return runs[runs.role.isin(["main", "next-size"])].sort_values("size")


def _reach(scans: pd.DataFrame, view: pd.DataFrame) -> pd.DataFrame:
    """Largest subspace per configuration and why the next size was not reached.

    A continuation job's outcome replaces the scan's earlier stop.
    """
    keys = ["molecule", "solver", "mode"]
    sc = scans[scans.role.isin(["main", "next-size"])]
    last = (
        sc.assign(o=sc.role.map({"main": 0, "next-size": 1})).sort_values("o").groupby(keys).last()
    )
    stop = last.stop.where((last.stop != "done") | (last.last_pass == SIZES[-1]), "not-run")
    g = view.groupby(keys)
    reach = pd.DataFrame({"dim": g.subspace_dim.max(), "stop": stop}).reset_index()
    unknown = set(reach.stop) - set(REASON)
    assert not unknown, f"stop reasons without a style: {unknown}"
    return reach


def fig_reach(reach: pd.DataFrame, main: pd.DataFrame, out: Path) -> None:
    """Sup. Figure 1: largest subspace per configuration, coloured by why it stopped."""
    order = REACH
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.6), sharex=True)
    for ax, mol in zip(axes, MOLECULES.values()):
        g = reach[reach.molecule == mol].set_index(["solver", "mode"]).reindex(order)
        y = np.arange(len(order))
        ax.barh(
            y,
            g.dim.fillna(0),
            color=[REASON[s][0] for s in g.stop],
            height=0.72,
            edgecolor="white",
            linewidth=0,
        )
        mreach = main[main.molecule == mol].groupby(["solver", "mode"]).subspace_dim.max()
        for i, cfg in enumerate(order):
            if cfg in mreach.index:
                ax.plot(
                    mreach[cfg],
                    i,
                    marker="D",
                    color="black",
                    markersize=4,
                    markerfacecolor="white",
                    zorder=3,
                )
        ax.set_yticks(y, [CONFIGS[c] for c in order], fontsize=7)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(4.5e5, 1.5e9)  # as the main paper's reach figure: bars start at the left edge
        ax.set_title(MOL_LABEL[mol], fontsize=10)
        ax.grid(True, axis="x", alpha=0.25, linewidth=0.5)
        ax.tick_params(axis="x", labelsize=7)
    axes[1].set_yticklabels([])
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=lab)
        for k, (c, lab) in REASON.items()
        if k in set(reach[[(s, m) in REACH for s, m in zip(reach.solver, reach["mode"])]].stop)
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="D",
            color="black",
            markerfacecolor="white",
            linestyle="",
            label="main paper",
        )
    )
    fig.supxlabel("largest subspace dimension reached (determinants)", fontsize=9, y=0.15)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(out / "second_cluster_reach.pdf", bbox_inches="tight")
    plt.close(fig)


def _style(solver: str, mode: str) -> dict:
    """Line style of one configuration, as the main paper's style()."""
    colour = FAMILY_COLOUR[solver]
    if mode == "batched":  # CPU variant: a darker shade of the family colour
        colour = mcolors.to_hex(np.array(mcolors.to_rgb(colour)) * 0.55)
    marker = "o" if solver == "torch_sci" else "^" if mode == "gpu" else "s"
    return {
        "color": colour,
        "marker": marker,
        "linestyle": "-",
        "markersize": 4,
        "linewidth": 1.4,
        "alpha": 0.9,
        "zorder": 3 if solver == "torch_sci" else 2,
    }


def _curves(
    view: pd.DataFrame,
    main: pd.DataFrame,
    col: str,
    lo: str,
    hi: str,
    ylabel: str,
    fname: str,
    out: Path,
    scale: float = 1.0,
) -> None:
    """Sup. Figures 2 and 3: one quantity against dimension, per molecule, with the main
    paper's curve for each configuration in open markers."""
    configs = [c for c in CONFIGS if c[1] in ("gpu", "batched")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, mol in zip(axes, MOLECULES.values()):
        for cfg in configs:
            st_ = _style(*cfg)
            m = main[(main.molecule == mol) & (main.solver == cfg[0]) & (main["mode"] == cfg[1])]
            m = m[m[col] > 0]
            if len(m):
                ax.plot(
                    m.subspace_dim,
                    m[col] * scale,
                    **{**st_, "markerfacecolor": "white", "linewidth": 0.8, "alpha": 0.7},
                )
            g = view[(view.molecule == mol) & (view.solver == cfg[0]) & (view["mode"] == cfg[1])]
            g = g.dropna(subset=[col])
            if g.empty:
                continue
            ax.plot(g.subspace_dim, g[col] * scale, label=CONFIGS[cfg], **st_)
            ax.fill_between(
                g.subspace_dim,
                g[lo] * scale,
                g[hi] * scale,
                color=st_["color"],
                alpha=0.15,
                linewidth=0,
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(MOL_LABEL[mol], fontsize=10)
        ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel(ylabel)
    handles = [plt.Line2D([], [], label=CONFIGS[c], **_style(*c)) for c in configs]
    handles.append(
        plt.Line2D(
            [],
            [],
            color="black",
            marker="o",
            markerfacecolor="white",
            linewidth=0.8,
            label="main paper (open markers)",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.06),
        handlelength=3.2,
    )
    fig.supxlabel("subspace dimension (determinants)", fontsize=9, y=0.1)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(out / fname, bbox_inches="tight")
    plt.close(fig)


def _setup_table(runs: pd.DataFrame, tabdir: Path) -> None:
    """Sup. Table 1: the supplementary setup next to the main paper's (its run configuration).

    "GPU" and "CPU" are the nodes' hardware; the two "configuration" rows are what one job was
    given. The scheduler's MB are binary (2**20 bytes), so slots x MB / 1024 is GiB.
    """
    gpu, cpu = runs[runs["mode"] == "gpu"], runs[runs["mode"] != "gpu"]

    def one(s: pd.Series) -> str:
        return "/".join(f"{v:g}" if isinstance(v, float) else str(v) for v in sorted(set(s)))

    def job(d: pd.DataFrame) -> str:
        gib = sorted({round(v) for v in d.slots * d.slot_mb / 1024})
        mem = (
            rf"\SI{{{gib[0]}}}{{\gibi\byte}}"
            if len(gib) == 1
            else rf"\SIrange{{{gib[0]}}}{{{gib[-1]}}}{{\gibi\byte}}"
        )
        return f"{one(d.slots)} cores, {mem} host RAM"

    cpus = sorted({
        c.replace(" Processor", "").replace("64-Core", "").strip() for c in runs.cpu_model
    })
    rows = [
        ("CPU", "Intel Xeon (Cascade Lake)", " / ".join(cpus)),
        (
            "GPU",
            r"NVIDIA A100-SXM4, \SI{80}{\giga\byte} GPU memory",
            one(gpu.gpu_name).replace(
                "NVIDIA A100-SXM4-80GB", r"NVIDIA A100-SXM4, \SI{80}{\giga\byte} GPU memory"
            ),
        ),
        ("GPU job config", r"1 GPU, 8 cores, \SI{100}{\gibi\byte} host RAM", "1 GPU, " + job(gpu)),
        ("CPU job config", r"16 cores, \SI{200}{\gibi\byte} host RAM", job(cpu)),
        ("time per solve", r"\SI{6}{\hour}", rf"\SI{{{one(runs.run_timeout_s // 3600)}}}{{\hour}}"),
        ("dataset", "quantum-sampled, synthetic", "quantum-sampled only"),
        ("molecules", "12", r"2 (\fefours{}, \halfmobius{})"),
        ("repeats", "3", "3"),
    ]
    body = "\n".join(f"{a} & {b} & {c} \\\\" for a, b, c in rows)
    (tabdir / "second_cluster_setup.tex").write_text(
        "\\begin{tabular}{lll}\n\\toprule\n & main paper & second cluster \\\\\n"
        f"\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
    )


def _spread(view: pd.DataFrame, runs: pd.DataFrame) -> dict:
    """Within-job (3 repeats) and between-job spreads of wall time and energy."""
    m = view.assign(cv=view.t_std / view.t_mean)
    a = runs[runs.role == "main"]
    j = a.merge(
        runs[runs.role == "second-job"],
        on=["molecule", "solver", "mode", "size"],
        suffixes=("_a", "_b"),
    )
    j["ratio"] = np.maximum(j.t_mean_a, j.t_mean_b) / np.minimum(j.t_mean_a, j.t_mean_b)
    j["de"] = (j.e_mean_a - j.e_mean_b).abs()
    return {
        "cv_median": m.cv.median(),
        "cv_p90": m.cv.quantile(0.9),
        "cv_small_max": m[m.t_mean < 1].cv.max(),
        "e_within_arpack": (m.e_max - m.e_min)[m.solver == "arpack"].max(),
        "e_within_other": (m.e_max - m.e_min)[m.solver != "arpack"].max(),
        "pairs": len(j),
        "ratio_median": j.ratio.median(),
        "ratio_max": j.ratio.max(),
        "pairs_long": int((np.minimum(j.t_mean_a, j.t_mean_b) >= 1).sum()),
        "ratio_long_median": j[np.minimum(j.t_mean_a, j.t_mean_b) >= 1].ratio.median(),
        "pairs_de_max": j.de.max(),
        "band_t": ((m.t_max - m.t_min) / m.t_mean).median(),
        "band_ram": ((m.ram_max_mb - m.ram_min_mb) / m.ram_mean_mb).median(),
    }


def _vs_main(view: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """Supplementary over main paper, per configuration and molecule, at shared subspaces.
    Time only where both solves took at least a second."""
    j = view.merge(main, on=["molecule", "solver", "mode", "subspace_dim"], suffixes=("", "_m"))
    rows = []
    for (solver, mode, mol), h in j.groupby(["solver", "mode", "molecule"]):
        t = h[(h.t_mean >= 1) & (h.t_mean_m >= 1)]
        rows.append({
            "solver": solver,
            "mode": mode,
            "molecule": mol,
            "n": len(h),
            "t": (t.t_mean / t.t_mean_m).median(),
            "ram": (h.ram_mean_mb / h.ram_mean_mb_m).median(),
            "vram": (h.vram_mean_mb / h.vram_mean_mb_m).median() if mode == "gpu" else np.nan,
            "de": (h.e_mean - h.e_mean_m).abs().max(),
        })
    return pd.DataFrame(rows)


def _pooled_vs_main(view: pd.DataFrame, main: pd.DataFrame) -> dict:
    """Supplementary over main paper time, pooled over cells, for the GPU and hybrid jobs
    (same resources on both clusters) and the CPU jobs (batched kernel; 2x the cores here).
    Shared subspaces where both solves took at least a second."""
    j = view.merge(main, on=["molecule", "solver", "mode", "subspace_dim"], suffixes=("", "_m"))
    j = j[(j.t_mean >= 1) & (j.t_mean_m >= 1) & j["mode"].isin(["gpu", "batched"])]
    r = j.t_mean / j.t_mean_m
    gpu, cpu = r[j["mode"] == "gpu"].median(), r[j["mode"] == "batched"].median()
    return {"gpu": gpu, "cpu": cpu, "core": cpu / gpu}


def _lead(view: pd.DataFrame) -> pd.Series:
    """Per molecule, median over subspaces of the fastest other configuration's time over
    torch-sci (GPU)'s. Asserts torch-sci is the fastest wherever both ran."""
    v = view[
        view.solver.isin(["torch_sci", "lobpcg", "arpack"]) & view["mode"].isin(["gpu", "batched"])
    ]
    p = v.pivot_table(
        index=["molecule", "subspace_dim"],
        columns=["solver", "mode"],
        values="t_mean",
        aggfunc="min",
    )
    r = (p.drop(columns=[("torch_sci", "gpu")]).min(axis=1) / p[("torch_sci", "gpu")]).dropna()
    assert (r > 1).all(), "torch-sci (GPU) is not the fastest at every shared subspace"
    return r.groupby(level="molecule").median()


def _macros(
    runs: pd.DataFrame,
    view: pd.DataFrame,
    reach: pd.DataFrame,
    main: pd.DataFrame,
    sp: dict,
    vs: pd.DataFrame,
    pool: dict,
    lead: pd.Series,
    out: Path,
) -> None:
    """second_cluster_macros.tex: every number the text quotes."""
    # The text states that every run of a molecule used the same inputs; check it here.
    inputs = runs.groupby("molecule")[["shots_sha256", "fcidump_sha256"]].nunique()
    assert (inputs == 1).all().all(), f"runs of a molecule used different inputs:\n{inputs}"

    def num(x: float, fmt: str) -> str:
        return f"\\num{{{x:{fmt}}}}"

    def pct(x: float) -> str:
        return f"\\SI{{{100 * x:.1f}}}{{\\percent}}"

    def rng(s: pd.Series) -> str:
        return f"\\num{{{s.min():.2f}}}--\\num{{{s.max():.2f}}}"

    # Largest subspace of the GPU and hybrid configurations, against the main paper's.
    mreach = main.groupby(["molecule", "solver", "mode"]).subspace_dim.max()
    match, diff = 0, []
    for mol in MOLECULES.values():
        for cfg in REACH:
            ours = reach[
                (reach.molecule == mol) & (reach.solver == cfg[0]) & (reach["mode"] == cfg[1])
            ].dim.iloc[0]
            theirs = mreach[(mol, *cfg)]
            if ours == theirs:
                match += 1
            else:  # the next dimension on this ladder, which this scan failed
                nxt = min(d for d in set(view[view.molecule == mol].subspace_dim) if d > ours)
                diff.append((ours, theirs, nxt))
    cpu_peak_gib = runs[runs["mode"] == "batched"].ram_max_mb.max() * MB_TO_GIB
    mac = {
        "xcConfigs": f"{len(SHOWN)}",
        "xcReachMatch": f"{match}",
        "xcReachTotal": f"{match + len(diff)}",
        "xcTorchFeOurs": num(diff[0][0], ".2e") if diff else "",
        "xcTorchFePaper": num(diff[0][1], ".2e") if diff else "",
        "xcTorchFeNext": num(diff[0][2], ".2e") if diff else "",
        # against the main paper
        "xcVsCells": f"{int(vs.n.sum())}",
        "xcVsRam": rng(vs.ram.dropna()),
        "xcVsDeMilli": f"\\SI{{{1e3 * vs.de.max():.0e}}}{{\\milli\\hartree}}",
        "xcVsGpuPool": num(pool["gpu"], ".2f"),
        "xcVsCpuPool": num(pool["cpu"], ".2f"),
        "xcCoreFactor": num(pool["core"], ".2f"),
        "xcLeadFe": num(lead["fe4s4"], ".0f"),
        "xcLeadMoe": num(lead["moebius"], ".1f"),
        "xcCpuPeakRam": f"\\SI{{{cpu_peak_gib:.0f}}}{{\\gibi\\byte}}",
        # variation
        "xcBandT": pct(sp["band_t"]),
        "xcPairs": f"{sp['pairs']}",
        "xcRatioMedian": num(sp["ratio_median"], ".2f"),
        "xcPairsLong": f"{sp['pairs_long']}",
        "xcRatioLong": num(sp["ratio_long_median"], ".2f"),
    }
    text = "% Generated by results/second_cluster/make_second_cluster_figures.py -- do not edit.\n"
    text += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items())
    out.write_text(text)


def build(out: Path) -> None:
    """Regenerate every output from data/ (second_cluster_*.csv) and ../data/runs.csv.

    The configurations are those of the main paper's figures (GPU and hybrid), plus the CPU runs
    with the batched kernel.
    """
    runs = pd.read_csv(RUNS_CSV)
    scans = pd.read_csv(SCANS_CSV)
    main = _main_runs()
    figdir, tabdir, gendir = out / "figures", out / "tables", out / "macros"
    for d in (figdir, tabdir, gendir):
        d.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "savefig.dpi": 200,
        "pdf.fonttype": 42,
    })

    view = _view(runs)
    reach = _reach(scans, view)
    fig_reach(reach, main, figdir)
    _curves(
        view,
        main,
        "t_mean",
        "t_min",
        "t_max",
        "solver wall time (s)",
        "second_cluster_time_vs_dim.pdf",
        figdir,
    )
    _curves(
        view,
        main,
        "ram_mean_mb",
        "ram_min_mb",
        "ram_max_mb",
        "peak host RAM (GiB)",
        "second_cluster_memory_host.pdf",
        figdir,
        scale=MB_TO_GIB,
    )
    _setup_table(runs, tabdir)
    _macros(
        runs,
        view,
        reach,
        main,
        _spread(view, runs),
        _vs_main(view, main),
        _pooled_vs_main(view, main),
        _lead(view),
        gendir / "second_cluster_macros.tex",
    )
    print(reach.stop.value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--out",
        type=Path,
        default=HERE / "output",
        help="figures/, tables/ and macros/ are written below this directory",
    )
    build(ap.parse_args().out.expanduser())
