"""Dependency direction between the three import packages shipped by ``sci-solvers``.

The direction is one way: ``sci_solvers_benchmark`` -> ``sci_solvers`` -> ``torch_sci_solver``.
``torch_sci_solver`` must import neither of the others, and ``sci_solvers`` must not import
``sci_solvers_benchmark``. Every ``import`` statement counts, wherever it sits (module level,
inside a function, inside ``if TYPE_CHECKING:``); strings and docstrings do not. The test also
checks that the installed distribution does not require the benchmark or the separate
``torch-sci-solver`` distribution.
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import ast
import importlib.metadata
import importlib.util
from collections.abc import Iterator
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

FORBIDDEN = {
    "torch_sci_solver": ("sci_solvers", "sci_solvers_benchmark"),
    "sci_solvers": ("sci_solvers_benchmark",),
}


def _is_package(name: str, imported: str) -> bool:
    """Whether the dotted module name ``imported`` is ``name`` or inside it."""
    return imported == name or imported.startswith(name + ".")


def imported_modules(path: Path, package: str) -> Iterator[tuple[str, int]]:
    """Yield ``(module name, line)`` for every import statement in a source file.

    Relative imports are resolved against ``package``, the dotted name of the package that
    holds the file (the module name itself for an ``__init__.py``).
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1])
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module or ""
            yield module, node.lineno
            for alias in node.names:
                yield f"{module}.{alias.name}", node.lineno


def offending_imports(package_root: Path, forbidden: tuple[str, ...]) -> list[str]:
    """List ``file:line: module`` for each import of a forbidden package under ``package_root``."""
    found = []
    for path in sorted(package_root.rglob("*.py")):
        relative = path.relative_to(package_root.parent)
        holder = list(relative.with_suffix("").parts)[:-1]
        holder_name = ".".join(holder)
        seen = set()
        for module, line in imported_modules(path, holder_name):
            for name in forbidden:
                if _is_package(name, module) and (line, name) not in seen:
                    seen.add((line, name))
                    found.append(f"{relative}:{line}: {module}")
    return found


def _package_root(name: str) -> Path:
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        pytest.skip(f"{name} is not installed")
    return Path(next(iter(spec.submodule_search_locations)))


@pytest.mark.parametrize("package", sorted(FORBIDDEN))
def test_no_reverse_imports(package: str) -> None:
    """A package never imports a package that sits above it."""
    offenders = offending_imports(_package_root(package), FORBIDDEN[package])
    assert not offenders, f"{package} imports upward:\n" + "\n".join(offenders)


def test_scanner_reports_function_level_import(tmp_path: Path) -> None:
    """Self-test: an import inside a function is reported with its line."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "mod.py").write_text(
        "def f():\n    from sci_solvers.eigen_problem import EigenProblem\n"
    )
    found = offending_imports(root, ("sci_solvers",))
    assert found and found[0].endswith("mod.py:2: sci_solvers.eigen_problem")


def test_scanner_reports_import_under_type_checking(tmp_path: Path) -> None:
    """Self-test: an import under ``if TYPE_CHECKING`` and a relative import both count."""
    root = tmp_path / "pkg"
    (root / "sub").mkdir(parents=True)
    (root / "mod.py").write_text(
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import sci_solvers\n"
    )
    (root / "sub" / "rel.py").write_text("from .. import mod\n")
    assert offending_imports(root, ("sci_solvers",))
    # The relative import `from .. import mod` in pkg/sub/rel.py resolves to pkg.mod.
    found = offending_imports(root, ("pkg.mod",))
    assert found and found[0].endswith("rel.py:1: pkg.mod")


def test_scanner_ignores_docstrings_and_strings(tmp_path: Path) -> None:
    """Self-test: the same text inside a docstring or a string is not an import."""
    root = tmp_path / "pkg"
    root.mkdir()
    (root / "mod.py").write_text(
        '"""Recipe:\n\n    from sci_solvers.eigen_problem import EigenProblem\n"""\n'
        'TEXT = "import sci_solvers"\n'
    )
    assert offending_imports(root, ("sci_solvers",)) == []


def test_distribution_requirements_have_no_cycle() -> None:
    """The installed metadata requires neither the benchmark nor ``torch-sci-solver``."""
    try:
        requires = importlib.metadata.distribution("sci-solvers").requires or []
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sci-solvers is not installed as a distribution")
    banned = {canonicalize_name(n) for n in ("torch-sci-solver", "sci-solvers-benchmark")}
    names = {canonicalize_name(Requirement(r).name) for r in requires}
    assert not names & banned, f"forbidden requirements: {sorted(names & banned)}"
