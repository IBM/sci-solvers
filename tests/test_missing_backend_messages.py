"""Error messages when an optional solver backend is not installed.

Each message must name the extra (``sci-solvers[<extra>]``), so a user of either uv or pip
knows what to install. The backends are hidden with ``sys.modules[...] =
None``, which makes ``import`` raise ``ImportError`` whether or not they are installed.
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import sys

import pytest

from sci_solvers.energy_solvers.factory import create_solver


def _hide(monkeypatch: pytest.MonkeyPatch, *modules: str) -> None:
    for name in modules:
        monkeypatch.setitem(sys.modules, name, None)


def test_primme_missing_message(monkeypatch):
    """PrimmeSolver names the primme extra when ``primme`` cannot be imported."""
    _hide(monkeypatch, "primme")
    solver = create_solver("primme", symmetrize_spin=True)
    with pytest.raises(ImportError, match=r"sci-solvers\[primme\]"):
        solver._diagonalize(None, 1)


def test_slepc_missing_message(monkeypatch):
    """SlepcSolver names the slepc extra when ``slepc4py`` cannot be imported."""
    _hide(monkeypatch, "slepc4py", "petsc4py")
    solver = create_solver("slepc", symmetrize_spin=True)
    with pytest.raises(ImportError, match=r"sci-solvers\[slepc\]"):
        solver._diagonalize(None, 1)


def test_sbd_missing_message(monkeypatch):
    """SBDSolver names the sbd extra and its docs when ``sbd`` cannot be imported."""
    _hide(monkeypatch, "sbd", "sbd.device_config")
    with pytest.raises(ImportError, match=r"sci-solvers\[sbd\]"):
        create_solver("sbd", symmetrize_spin=True)
