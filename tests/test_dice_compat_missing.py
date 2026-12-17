"""``_dice_compat`` when upstream qiskit-addon-dice-solver is absent or too old.

Neither case needs the real package: stub modules stand in for it, and a fresh copy of the
module is executed under each stub, so the real module is never reloaded or modified.
"""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import importlib.util
import sys
import types

import pytest

from sci_solvers.energy_solvers import _dice_compat

GIT_URL = "github.com/Qiskit/qiskit-addon-dice-solver"


def _load_fresh_copy():
    """Execute ``_dice_compat`` as a separate module under the current ``sys.modules``.

    The real module is not reloaded: it patches upstream functions at import, and running
    it twice in one namespace would make its writer wrap itself.
    """
    spec = importlib.util.spec_from_file_location("_dice_compat_probe", _dice_compat.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_upstream_without_n_roots_is_unusable(monkeypatch):
    """An upstream whose ``solve_hci`` has no ``n_roots`` counts as not installed."""
    package = types.ModuleType("qiskit_addon_dice_solver")
    module = types.ModuleType("qiskit_addon_dice_solver.dice_solver")
    module.solve_hci = lambda *args, nroots=1: None  # type: ignore[attr-defined]
    package.dice_solver = module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qiskit_addon_dice_solver", package)
    monkeypatch.setitem(sys.modules, "qiskit_addon_dice_solver.dice_solver", module)
    compat = _load_fresh_copy()
    assert compat.upstream_available() is False
    with pytest.raises(ImportError) as info:
        compat._require_upstream()
    text = str(info.value)
    assert "n_roots" in text or "multi-root" in text
    assert GIT_URL in text
    assert not hasattr(module, "_call_dice")  # the stub was not patched


def test_missing_upstream_message_has_install_command(monkeypatch):
    """With the package absent, the error carries the git install command."""
    monkeypatch.setitem(sys.modules, "qiskit_addon_dice_solver", None)
    monkeypatch.setitem(sys.modules, "qiskit_addon_dice_solver.dice_solver", None)
    compat = _load_fresh_copy()
    assert compat.upstream_available() is False
    with pytest.raises(ImportError) as info:
        compat._require_upstream()
    assert GIT_URL in str(info.value)
