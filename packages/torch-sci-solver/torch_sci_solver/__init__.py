"""Backward-compatible alias for :mod:`sci_solvers.torch`.

New code should import TorchSCI functionality from ``sci_solvers.torch``.
This top-level namespace is retained for existing users and may be removed in a
future major release.
"""

from __future__ import annotations

import sys
from importlib import abc, import_module, util
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


_canonical = import_module("sci_solvers.torch")

# Retain legacy deep imports without loading a second copy of their modules.
# A shared module object is important for monkeypatches, classes and module-level
# state used by the distributed solver.
__path__ = _canonical.__path__
__all__ = _canonical.__all__
__version__ = _canonical.__version__


class _CanonicalModuleLoader(abc.Loader):
    """Load a legacy submodule name as its canonical module object."""

    def __init__(self, canonical_name: str, legacy_name: str) -> None:
        self.canonical_name = canonical_name
        self.legacy_name = legacy_name

    def create_module(self, _spec: ModuleSpec) -> ModuleType:
        """Return the already-canonical module rather than a duplicate."""
        return import_module(self.canonical_name)

    def exec_module(self, _module: ModuleType) -> None:
        """Register child aliases that would otherwise shadow package exports."""
        if self.canonical_name == "sci_solvers.torch.sbd_ref":
            for child in ("davidson", "mult"):
                sys.modules[f"{self.legacy_name}.{child}"] = import_module(
                    f"{self.canonical_name}.{child}"
                )


class _CanonicalModuleFinder(abc.MetaPathFinder):
    """Map legacy TorchSCI submodules to the canonical namespace."""

    _torch_sci_solver_alias = True

    def find_spec(
        self,
        fullname: str,
        _path: list[str] | None = None,
        _target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        """Return a loader that forwards legacy submodule imports."""
        prefix = f"{__name__}."
        if not fullname.startswith(prefix):
            return None
        suffix = fullname.removeprefix(prefix)
        if suffix == "torch_impl":
            suffix = "impl"
        elif suffix.startswith("torch_impl."):
            suffix = f"impl.{suffix.removeprefix('torch_impl.')}"
        canonical_name = f"{_canonical.__name__}.{suffix}"
        canonical_spec = util.find_spec(canonical_name)
        if canonical_spec is None:
            return None
        return util.spec_from_loader(
            fullname,
            _CanonicalModuleLoader(canonical_name, fullname),
            is_package=canonical_spec.submodule_search_locations is not None,
        )


if not any(getattr(finder, "_torch_sci_solver_alias", False) for finder in sys.meta_path):
    sys.meta_path.insert(0, _CanonicalModuleFinder())


def __getattr__(name: str) -> Any:
    """Forward public attributes to the canonical TorchSCI package."""
    return getattr(_canonical, name)


def __dir__() -> list[str]:
    """Return the canonical package's attributes for interactive discovery."""
    return dir(_canonical)
