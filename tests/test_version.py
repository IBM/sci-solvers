"""Both import packages report the version of the installed ``sci-solvers`` distribution."""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import importlib.metadata

import pytest
import torch_sci_solver

import sci_solvers


def test_import_packages_report_the_distribution_version() -> None:
    """``__version__`` of both import packages equals the installed distribution version."""
    try:
        expected = importlib.metadata.version("sci-solvers")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sci-solvers is not installed as a distribution")
    assert sci_solvers.__version__ == expected
    assert torch_sci_solver.__version__ == expected
