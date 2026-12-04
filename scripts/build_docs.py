"""Stage selected public guides and build or preview the Zensical site."""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "build/docs-src"
SITE_URL = "https://ibm.github.io/sci-solvers/"
PAGES = {
    "README.md": "index.md",
    "packages/torch-sci-solver/README.md": "torch-sci-solver.md",
    "docs/distributed_state_vector.md": "distributed_state_vector.md",
    "docs/solvers/README.md": "solvers/index.md",
    "docs/solvers/torch_sci.md": "solvers/torch_sci.md",
    "docs/solvers/pyscf.md": "solvers/pyscf.md",
    "docs/solvers/sbd.md": "solvers/sbd.md",
    "docs/solvers/dice.md": "solvers/dice.md",
    "docs/solvers/general_algebra.md": "solvers/general_algebra.md",
    "docs/solvers/fulqrum.md": "solvers/fulqrum.md",
    "docs/solvers/truncated_davidson.md": "solvers/truncated_davidson.md",
    "scripts/energy_solvers/README.md": "external-solvers.md",
    "docs/references.md": "references.md",
    "docs/api/index.md": "api/index.md",
}
API = {
    "sci_solvers.hamiltonian": ["HamiltonianData"],
    "sci_solvers.eigen_states": ["EigenStates", "SCIResultWithConvergence"],
    "sci_solvers.eigen_problem": [
        "EigenProblem",
        "EigenResult",
        "SymmetrizedEigenProblem",
        "HermitianOperator",
        "PairCIProblem",
    ],
    "sci_solvers.energy_calculation_base": ["EnergyCalculatorBase", "project_init_vector"],
    "sci_solvers.fulqrum_ramps": ["ramps_expand", "ramps_expand_spinless"],
    "sci_solvers.energy_solvers.factory": [
        "create_solver",
        "solver_class",
        "is_complex_capable",
        "supports_multiroot",
        "is_general_algebra",
        "supports_spinless",
        "supports_init_vectors",
        "AVAILABLE_SOLVERS",
    ],
    "sci_solvers.energy_solvers.torch_sci_solver": ["TorchSCISolver"],
    "sci_solvers.energy_solvers.pyscf_solver": ["PySCFSolver"],
    "sci_solvers.energy_solvers.sbd_solver": ["SBDSolver"],
    "sci_solvers.energy_solvers.dice_solver": ["DICESolver"],
    "sci_solvers.energy_solvers.general_algebra_base": ["GeneralAlgebraSolverBase"],
    "sci_solvers.energy_solvers.truncated_davidson_solver.solver": ["TruncatedDavidsonSolver"],
    "sci_solvers.energy_solvers.general_algebra_solvers.arpack": ["ArpackSolver"],
    "sci_solvers.energy_solvers.general_algebra_solvers.davidson": ["MultiRootDavidsonSolver"],
    "sci_solvers.energy_solvers.general_algebra_solvers.lobpcg": ["LobpcgSolver"],
    "sci_solvers.energy_solvers.general_algebra_solvers.primme": ["PrimmeSolver"],
    "sci_solvers.energy_solvers.general_algebra_solvers.slepc": ["SlepcSolver"],
    "sci_solvers.energy_solvers.general_algebra_solvers.evsl": ["EvslSolver"],
    "sci_solvers.energy_solvers.general_algebra_solvers.pyscf_davidson": ["PyscfDavidsonSolver"],
    "torch_sci_solver.qiskit": [
        "make_torch_sci_solver",
        "solve_fermion",
        "solve_sci_batch",
        "solve_fermion_from_bit_array_pairs",
        "diagonalize_fermionic_hamiltonian_pairs",
    ],
    "torch_sci_solver.shots": ["load_shots", "shots_to_bit_array", "load_shots_bit_array"],
    "torch_sci_solver.torch_impl.qiskit_adapter": [
        "TorchSCISolver",
        "EigenStates",
        "SCIResultWithConvergence",
    ],
    "torch_sci_solver.torch_impl.pairs": [
        "PairSCIState",
        "PairBasis",
        "StructuralPairBlock",
        "StructuralPairBasis",
        "pair_basis_from_arrays",
        "structural_pair_basis_from_blocks",
    ],
    "torch_sci_solver.torch_impl.spinless_helpers": ["SpinlessSCIState", "SpinlessBasis"],
    "torch_sci_solver.torch_impl.sbdiag": ["diag_torch"],
}
API_PAGES = {
    f"docs/api/{module.replace('.', '/')}.md": f"api/{module.replace('.', '/')}.md"
    for module in API
}
LINK = re.compile(r"(!?\[(?:[^\[\]\n]|\[[^\]\n]*\])+\])\(([^\s)]+)\)")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def rewrite_links(text: str, source: Path, destination: Path, ref: str) -> str:
    """Keep links valid when README pages move into the site navigation."""

    def replace(match: re.Match[str]) -> str:
        label, url = match.groups()
        parts = urlsplit(url)
        pages = PAGES | API_PAGES
        if url.startswith(SITE_URL):
            section = parts.path.removeprefix("/sci-solvers/").rstrip("/")
            candidates = [f"{section}.md", f"{section}/index.md"] if section else ["index.md"]
            for page in candidates:
                if page in pages.values():
                    path = (STAGING / page).relative_to(destination.parent, walk_up=True).as_posix()
                    return f"{label}({urlunsplit(('', '', path, parts.query, parts.fragment))})"
        if parts.scheme or parts.netloc or not parts.path:
            return match.group(0)
        target = (source.parent / unquote(parts.path)).resolve()
        relative = target.relative_to(ROOT).as_posix()
        if relative in pages:
            path = (
                (STAGING / pages[relative]).relative_to(destination.parent, walk_up=True).as_posix()
            )
        else:
            if not target.exists():
                raise ValueError(f"Broken documentation link in {source.relative_to(ROOT)}: {url}")
            kind = "tree" if target.is_dir() else "blob"
            path = (
                f"https://github.com/IBM/sci-solvers/{kind}/{quote(ref, safe='')}/{quote(relative)}"
            )
        return f"{label}({urlunsplit(('', '', path, parts.query, parts.fragment))})"

    lines = []
    fence = ""
    for line in text.splitlines(keepends=True):
        marker = FENCE.match(line)
        if marker:
            token = marker.group(1)
            if not fence:
                fence = token
            elif token[0] == fence[0] and len(token) >= len(fence):
                fence = ""
            lines.append(line)
        else:
            lines.append(line if fence else LINK.sub(replace, line))
    return "".join(lines)


def main() -> None:
    """Build only the explicit public documentation pages, or preview them locally."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="Preview at http://127.0.0.1:8000")
    args = parser.parse_args()
    ref = os.environ.get("DOCS_REF", "main")
    if STAGING.exists():
        shutil.rmtree(STAGING)
    for original, page in PAGES.items():
        source = ROOT / original
        destination = STAGING / page
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            rewrite_links(source.read_text(encoding="utf-8"), source, destination, ref),
            encoding="utf-8",
        )
    for module, members in API.items():
        destination = STAGING / f"api/{module.replace('.', '/')}.md"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            f"# `{module}`\n\n::: {module}\n    options:\n"
            f"      members: [{', '.join(members)}]\n"
            f"      extra:\n        source_ref: {quote(ref, safe='')}\n",
            encoding="utf-8",
        )
    command = ["zensical", "serve"] if args.serve else ["zensical", "build", "--strict"]
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
