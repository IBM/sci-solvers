"""CPU tests for the selectable matvec backend (Triton path validated on A100)."""

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import pytest
import torch
from torch_sci_solver import make_torch_sci_solver
from torch_sci_solver.torch_impl.matvec_dispatch import MATVEC_IMPLS
from torch_sci_solver.torch_impl.validate_matvec import _h4_system, compare_matvec_impls


def test_default_impl_is_torch():
    # Default is "auto"; on CPU it must resolve to the portable Torch path
    # (never hard-error for lack of CUDA/Triton).
    """The default resolves to the portable Torch backend on CPU."""
    assert make_torch_sci_solver(device="cpu").matvec_impl == "torch"


def test_auto_resolves_to_torch_on_cpu(caplog: pytest.LogCaptureFixture) -> None:
    """Automatic Torch selection does not warn about the legacy alias."""
    assert make_torch_sci_solver(device="cpu", matvec_impl="auto").matvec_impl == "torch"
    assert not caplog.records


def test_auto_resolves_to_triton_on_cuda(monkeypatch):
    """Test auto resolves to triton on cuda."""
    import torch_sci_solver.torch_impl.mult_triton as mt

    monkeypatch.setattr(mt, "_HAVE_TRITON", True)
    assert make_torch_sci_solver(device="cuda", matvec_impl="auto").matvec_impl == "triton"


def test_auto_raises_on_cuda_without_triton(monkeypatch):
    """Test auto raises on cuda without triton."""
    import torch_sci_solver.torch_impl.mult_triton as mt

    monkeypatch.setattr(mt, "_HAVE_TRITON", False)
    with pytest.raises(RuntimeError):
        make_torch_sci_solver(device="cuda", matvec_impl="auto")


def test_explicit_batched_accepted(caplog: pytest.LogCaptureFixture) -> None:
    """The legacy name warns once and preserves the requested name in metadata."""
    solver = make_torch_sci_solver(device="cpu", matvec_impl="batched")
    assert solver.matvec_impl == "torch"
    assert solver.config["requested"]["matvec_impl"] == "batched"
    assert solver.config["resolved"]["matvec_impl_requested"] == "batched"
    assert solver.config["resolved"]["matvec_impl"] == "torch"
    assert len(caplog.records) == 1 and caplog.records[0].levelname == "WARNING"
    assert "will be removed" in caplog.text
    assert "matvec_impl='torch' for identical behavior" in caplog.text
    assert "recommend matvec_impl='auto'" in caplog.text
    assert "Triton when available" in caplog.text


@pytest.mark.parametrize("mode", ["tpb", "gdb"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.complex128])
def test_explicit_torch_accepted_without_warning(
    mode: str,
    device: str,
    dtype: torch.dtype,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The explicit Torch backend needs no CUDA allocation or Triton installation."""
    solver = make_torch_sci_solver(mode=mode, device=device, dtype=dtype, matvec_impl="torch")
    assert solver.matvec_impl == "torch"
    assert solver.config["requested"]["matvec_impl"] == "torch"
    assert "torch" in solver.capabilities()["matvec_impls"]
    assert not caplog.records


def test_invalid_impl_rejected():
    """Test invalid impl rejected."""
    with pytest.raises(ValueError):
        make_torch_sci_solver(device="cpu", matvec_impl="not-a-kernel")


def test_known_impls():
    """Test known impls."""
    assert set(MATVEC_IMPLS) == {"torch", "triton", "batched"}


def test_validation_gate_reference_is_self_consistent():
    """Test validation gate reference is self consistent."""
    adets, bdets, n_orb, I0, I1, I2 = _h4_system()  # noqa: N806
    diffs = compare_matvec_impls(
        adets,
        bdets,
        n_orb,
        I0,
        I1,
        I2,
        impls=("torch", "batched"),
        device="cpu",
    )
    assert diffs == {"torch": 0.0, "batched": 0.0}


def test_triton_requires_cuda():
    """Test triton requires cuda."""
    from torch_sci_solver.torch_impl.mult_triton import mult_triton

    with pytest.raises(RuntimeError):
        mult_triton(
            torch.zeros(4, dtype=torch.float64),
            torch.zeros(4, dtype=torch.float64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            2,
            None,
            [],
        )
