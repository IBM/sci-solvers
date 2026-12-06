"""
Truncated-Davidson sci_solver implementation.

Thin wrapper around ``truncated_davidson``, called with the raw Hamiltonian
data ``(ci_strings, one_body_tensor, two_body_tensor, norb, nelec)`` for each
batch. Each requested root's result is wrapped as a separate
:class:`SCIResult`, and all of them are packed into a single
:class:`~sci_solvers.eigen_states.EigenStates`, following the same convention
as the rest of this package.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""


import os
import time
from typing import Any, List, Tuple, cast

import numpy as np
import torch
from loguru import logger
from pyscf.fci import selected_ci
from pyscf.fci.cistring import make_strings
from qiskit_addon_sqd.fermion import SCIResult, SCIState

from sci_solvers.eigen_states import EigenStates
from sci_solvers.energy_calculation_base import (
    EnergyCalculatorBase,
    is_spinless_request,
    reject_init_vectors,
)
from sci_solvers.energy_solvers.spin_filter_mixin import SpinFilterMixin
from sci_solvers.energy_solvers.truncated_davidson_solver.hamiltonian import (
    insert_reference_strings,
)
from sci_solvers.energy_solvers.truncated_davidson_solver.truncated_davidson import (
    is_mpi_distributed,
    resolve_backend,
    truncated_davidson,
)
from sci_solvers.hamiltonian import HamiltonianData

_WARMUP_DONE = False

#: Constructor settings that may be overridden for one call through
#: ``sci_solver_callable_eigen_states``. Structural settings (``backend``,
#: ``device``, ``kernel``, ``dtype``, ``chunk_size``, ``distributed``,
#: ``nroots``) are fixed at construction because they select the engine layout.
_CALL_SETTING_NAMES = (
    "n_extra_roots",
    "eps",
    "tol_residual",
    "max_cycle",
    "delta_max",
    "delta_min",
    "growth_factor",
    "precomputed_diag",
    "lindep_cutoff",
    "plateau_window",
    "plateau_rel_tol",
    "require_buffer_convergence",
    "davidson_block_size",
    "ignore_res",
    "print_every",
    "add_reference_determinant",
)


def _warmup_numba() -> None:
    """Force numba JIT compilation for both addr-table specializations (dense array and NumbaDict) before the real solve."""
    global _WARMUP_DONE
    if _WARMUP_DONE:
        return

    # Dense addr-table path (norb <= 24): tiny 4-orbital system.
    norb_w, nelec_w = 4, (2, 2)
    h1e_w = np.diag([-1.0, -0.5, 0.5, 1.0])
    eri_w = np.zeros((norb_w,) * 4)
    eri_w[0, 0, 0, 0] = 0.5
    strs_w = make_strings(range(norb_w), 2)
    truncated_davidson(
        (strs_w, strs_w),
        h1e_w,
        eri_w,
        norb_w,
        nelec_w,
        nroots=1,
        eps=1.0,
        max_iter=2,
        verbose=False,
    )

    # Dict addr-table path (norb > 24): norb=25 with 2 electrons gives only
    # C(25,2)=300 strings but forces the NumbaDict specialization of
    # _addr_get, compiling add_basis_vector_fused and calc_trunc_pcr_fused
    # with dict-typed addr tables so the first real large-system call
    # doesn't pay JIT cost.
    norb_d, nelec_d = 25, (2, 2)
    h1e_d = np.zeros((norb_d, norb_d))
    np.fill_diagonal(h1e_d, np.linspace(-1.0, 1.0, norb_d))
    eri_d = np.zeros((norb_d,) * 4)
    strs_d = make_strings(range(norb_d), 2)
    truncated_davidson(
        (strs_d, strs_d),
        h1e_d,
        eri_d,
        norb_d,
        nelec_d,
        nroots=1,
        eps=1.0,
        max_iter=2,
        verbose=False,
    )

    _WARMUP_DONE = True


def _to_dense(psi, dim: int) -> np.ndarray:
    """Convert a compact (idx, val) sparse vector to a dense float64 array of length `dim`."""
    vec = np.zeros(dim, dtype=np.float64)
    keys, vals = psi
    vec[keys] = vals
    return vec


def _make_symmetric(c):
    """Symmetrize CI amplitudes in-place: ``c = (c + c.T) / 2``, then renormalize.

    No-op for non-square arrays (open-shell systems where nelec_a != nelec_b).
    Logs a warning if the symmetrized state deviates from a singlet.
    """
    if c.shape[0] != c.shape[1]:
        logger.warning(
            "symmetrize_spin skipped: amplitude array is non-square %s "
            "(open-shell system with nelec_a != nelec_b)",
            c.shape,
        )
        return
    c += c.T
    c *= 0.5
    norm = np.linalg.norm(c)
    if abs(norm - 1) > 1e-6:
        logger.warning("State not singlet %g" % (norm - 1))
    c /= norm


def make_sci_result_from_amps(
    energy: float,
    amps: np.ndarray,
    strs_a: np.ndarray,
    strs_b: np.ndarray,
    norb: int,
    nelec: Tuple[int, int],
    *,
    compute_rdm1: bool = False,
    compute_rdm2: bool = False,
    symmetrize_spin: bool = False,
) -> SCIResult:
    """Wrap a pre-shaped ``(na, nb)`` amplitude array as an :class:`SCIResult`.

    Parameters
    ----------
    energy : float
        Electronic energy of this root (no nuclear repulsion).
    amps : (na, nb) float64
        CI amplitude matrix over the provided CI strings.
    strs_a, strs_b : int64 ndarray
        Alpha/beta CI strings for the determinant space (must match amps shape).
        Each must be strictly ascending (sorted, unique): PySCF's ``selected_ci``
        RDM code assumes it and is silently wrong otherwise.
    norb : int
        Number of spatial orbitals.
    nelec : (nelec_a, nelec_b)
    compute_rdm1 : bool
        If True, compute the 1-RDM and orbital occupancies.
    compute_rdm2 : bool
        If True, also compute the 2-RDM (expensive for large spaces).
    """
    amps = np.ascontiguousarray(amps, dtype=np.float64)
    if symmetrize_spin:
        _make_symmetric(amps)
    sci_state = SCIState(
        amplitudes=amps,
        ci_strs_a=strs_a,
        ci_strs_b=strs_b,
        norb=norb,
        nelec=nelec,
    )
    if compute_rdm1 or compute_rdm2:
        vec_sci = selected_ci._as_SCIvector(amps, (strs_a, strs_b))
    if compute_rdm1:
        dma, dmb = selected_ci.make_rdm1s(vec_sci, norb, nelec)
        dm1 = dma + dmb
        orbital_occupancies = (np.diagonal(dma), np.diagonal(dmb))
    else:
        dm1 = None
        orbital_occupancies = None
    dm2 = selected_ci.make_rdm2(vec_sci, norb, nelec) if compute_rdm2 else None
    return SCIResult(
        energy=float(energy),
        sci_state=sci_state,
        orbital_occupancies=orbital_occupancies,
        rdm1=dm1,
        rdm2=dm2,
    )


def make_sci_result(
    energy: float,
    vec: np.ndarray,
    strs_a: np.ndarray,
    strs_b: np.ndarray,
    norb: int,
    nelec: Tuple[int, int],
    *,
    compute_rdm1: bool = False,
    compute_rdm2: bool = False,
    symmetrize_spin: bool = False,
) -> SCIResult:
    """Wrap a flat CI vector as an :class:`SCIResult` (reshapes to ``(na, nb)``)."""
    amps = vec.reshape(len(strs_a), len(strs_b))
    return make_sci_result_from_amps(
        energy,
        amps,
        strs_a,
        strs_b,
        norb,
        nelec,
        compute_rdm1=compute_rdm1,
        compute_rdm2=compute_rdm2,
        symmetrize_spin=symmetrize_spin,
    )


def make_sci_result_from_complex_amps(
    energy: float,
    amps: np.ndarray,
    strs_a: np.ndarray,
    strs_b: np.ndarray,
    norb: int,
    nelec: Tuple[int, int],
    hcore: np.ndarray,
    eri: np.ndarray,
    *,
    compute_rdm1: bool = False,
    compute_rdm2: bool = False,
    symmetrize_spin: bool = False,
) -> SCIResult:
    """Wrap complex ``(na, nb)`` amplitudes as an :class:`SCIResult`.

    The complex Hermitian counterpart of :func:`make_sci_result_from_amps`: the
    amplitudes stay complex in the returned :class:`SCIState`, and the RDMs are
    built with the conjugate-correct builders in :mod:`sci_solvers.complex_rdm`
    (the real PySCF ``selected_ci`` builders would drop the imaginary
    cross-terms). Selected-CI row maps are derived from the (possibly
    active-support-restricted) string lists, so an arbitrary determinant subset
    is handled. Energies are real; when ``compute_rdm2`` is True the reported
    energy is rebuilt from the RDMs as ``<dm1, hcore> + 1/2 <dm2, eri>``,
    matching the real path.
    """
    from sci_solvers.complex_rdm import (
        energy_from_rdm,
        make_rdm1_complex,
        make_rdm12_complex,
    )
    from sci_solvers.energy_solvers.general_algebra_base import (
        _selected_row_maps_for_product,
    )

    amps = np.ascontiguousarray(amps, dtype=np.complex128)
    if symmetrize_spin:
        _make_symmetric(amps)
    dm1 = None
    dm2 = None
    orbital_occupancies = None
    if compute_rdm1 or compute_rdm2:
        row_map_a, row_map_b = _selected_row_maps_for_product(strs_a, strs_b, norb, nelec)
        # The selected-source link builders take the bitmasks the row maps were keyed
        # on; the full-canonical path passes None to stay byte-identical to before.
        strs_a_arg = strs_a if row_map_a is not None else None
        strs_b_arg = strs_b if row_map_b is not None else None
        if compute_rdm1:
            dm1, (dma, dmb) = make_rdm1_complex(
                amps,
                norb,
                nelec,
                row_map_a=row_map_a,
                row_map_b=row_map_b,
                strs_a=strs_a_arg,
                strs_b=strs_b_arg,
            )
            orbital_occupancies = (np.real(np.diagonal(dma)), np.real(np.diagonal(dmb)))
        if compute_rdm2:
            dm1, dm2, _ = make_rdm12_complex(
                amps,
                norb,
                nelec,
                row_map_a=row_map_a,
                row_map_b=row_map_b,
                strs_a=strs_a_arg,
                strs_b=strs_b_arg,
            )
            energy = float(np.real(energy_from_rdm(dm1, dm2, hcore, eri)))
    sci_state = SCIState(
        amplitudes=amps,
        ci_strs_a=strs_a,
        ci_strs_b=strs_b,
        norb=norb,
        nelec=nelec,
    )
    return SCIResult(
        energy=float(np.real(energy)),
        sci_state=sci_state,
        orbital_occupancies=orbital_occupancies,
        rdm1=dm1 if compute_rdm1 else None,
        rdm2=dm2,
    )


def make_spinless_sci_result(
    energy: float,
    amps: np.ndarray,
    strs: np.ndarray,
    nmo: int,
    n_particles: int,
    hcore: np.ndarray,
    eri: np.ndarray,
    *,
    compute_rdm1: bool = False,
    compute_rdm2: bool = False,
) -> SCIResult:
    """Wrap a flat spinless CI vector as an :class:`SCIResult`.

    The spinless analog of :func:`make_sci_result_from_amps`: the basis is a
    single flat list of ``N``-particle spin-orbital determinants, so the state is
    a :class:`~sci_solvers.spinless_ci_problem.SpinlessSCIState` (a plain
    :class:`SCIState` requires a 2-D alpha/beta product) and the RDMs come from
    the spinless ``(N, 0)``-sector helpers. ``strs`` is the active-support subset
    the amplitudes live on, which the RDM builders handle exactly. Occupancies
    are the real diagonal of the single spin-orbital 1-RDM; when
    ``compute_rdm2`` is True the reported energy is rebuilt from the RDMs.
    """
    from sci_solvers.spinless_ci_problem import (
        SpinlessSCIState,
        spinless_rdm1,
        spinless_rdm12,
    )

    amps = np.ascontiguousarray(amps, dtype=np.complex128).reshape(-1)
    dm1 = None
    dm2 = None
    orbital_occupancies = None
    if compute_rdm1:
        dm1, (dma, _dmb) = spinless_rdm1(amps, nmo, n_particles, strs=strs)
        orbital_occupancies = (np.real(np.diagonal(dma)),)
    if compute_rdm2:
        dm1, dm2 = spinless_rdm12(amps, nmo, n_particles, strs=strs)
        energy = float(
            np.real(np.einsum("pr,pr->", dm1, hcore) + 0.5 * np.einsum("prqs,prqs->", dm2, eri))
        )
    sci_state = SpinlessSCIState(
        amplitudes=amps,
        ci_strs=strs,
        norb=nmo,
        nelec=(n_particles, 0),
    )
    return SCIResult(
        energy=float(np.real(energy)),
        sci_state=sci_state,
        orbital_occupancies=orbital_occupancies,
        rdm1=dm1 if compute_rdm1 else None,
        rdm2=dm2,
    )


class TruncatedDavidsonSolver(EnergyCalculatorBase):
    """
    sci_solver wrapping the truncated Davidson diagonalizer.

    Passes raw Hamiltonian data directly to :func:`truncated_davidson`; no
    dense matrix or linear operator is ever formed. Truncation thresholds and
    convergence parameters are fixed at construction time.

    Supports real and complex Hermitian integrals on the spatial
    ``(n_alpha, n_beta)`` path, and the flat spinless spin-orbital path (a
    scalar ``nelec``, which is complex Hermitian by construction). Complex
    integrals are auto-detected on all CPU/GPU backends.
    NOTE: ``symmetrize_spin`` performs post-solve CI-vector symmetrization
    (``c = (c + c.T) / 2``) and singlet validation, applied independently to
    each returned root. It is a no-op for open-shell systems (non-square
    amplitude array).
    NOTE: restart is not currently supported by the underlying
    ``truncated_davidson`` solver, single-root or multi-root.
    """

    complex_capable = True  # complex Hermitian integrals, auto-detected
    supports_spinless = True  # scalar nelec: flat spin-orbital (GHF / SOC) path

    def __init__(
        self,
        *,
        symmetrize_spin: bool,
        hamiltonian: HamiltonianData | str | os.PathLike[str] | None = None,
        verbose: bool = False,
        nroots: int = 1,
        n_extra_roots: int = 1,
        eps: float = 1e-4,
        tol_residual: float | None = None,
        max_cycle: int = 50,
        delta_max: float = 1e-3,
        delta_min: float = 1e-7,
        growth_factor: float = 2.0,
        precomputed_diag: bool | None = None,
        lindep_cutoff: float = 1e-7,
        plateau_window: int = 3,
        plateau_rel_tol: float = 0.3,
        require_buffer_convergence: bool = True,
        davidson_block_size: int | None = None,
        ignore_res: bool | None = True,
        print_every: int = 5,
        add_reference_determinant: bool = True,
        backend: str = "auto",
        device: "str | torch.device" = "auto",
        kernel: str = "auto",
        distributed: bool | dict | str | None = None,
        mode: str = "tpb",
        dtype: torch.dtype = torch.float64,
        chunk_size: int = 2_000_000,
        **kwargs: Any,
    ):
        """
        Parameters
        ----------
        symmetrize_spin : bool
            If True, symmetrize the CI vector after solving
            (``c = (c + c.T) / 2``) and warn if the result deviates from a
            singlet, applied independently to each returned root. No-op for
            open-shell systems (non-square amplitude array).
        hamiltonian : HamiltonianData or path, optional
            Pre-built Hamiltonian data or a path to load one from disk.
            If ``None``, must be supplied per call.
        verbose : bool
            Print per-iteration diagnostics from the inner Davidson loop.
        nroots : int
            Number of lowest eigenstates to solve for. ``nroots=1`` recovers
            the original ground-state-only behavior.
        n_extra_roots : int
            Buffer roots solved alongside ``nroots`` (GD+k). Improves subspace
            resolving power near degeneracies; output is always the true lowest
            ``nroots`` by energy.
        eps : float
            Energy-change convergence threshold (Hartree), applied per root.
        tol_residual : float or None
            Per-root residual-norm threshold. Both ``eps`` and ``tol_residual``
            must be satisfied. Defaults to ``sqrt(eps)``.
        max_cycle : int
            Flat cap on Davidson iterations per batch — the loop here is flat
            (a restart collapses the subspace in place rather than starting an
            outer iteration), so this is a total budget, matching ``max_cycle``
            on ``PySCFSolver`` / ``DavidsonSolver`` rather than the nested
            solvers' ``max_davidson_iters``. Note an iteration here is *not* one
            matvec: this algorithm builds truncated residuals via PCR instead of
            forming H·x, so the cross-solver rule of thumb
            ``max_cycle ~= max_davidson_iters * davidson_block_size`` does not
            carry over — equal ``max_cycle`` means equal iteration counts, not
            equal work.
        delta_max : float
            Initial truncation threshold for the PCR step.
        delta_min : float
            Minimum truncation threshold; never lowered below this value.
        growth_factor : float
            Multiplier applied to each root's previous basis-vector size to
            set that root's target truncation size T each iteration.
        precomputed_diag : bool or None
            If True, precompute and cache the Hamiltonian diagonal. ``None``
            auto-selects based on ``norb`` (True if ``norb <= 18``). Supported for
            complex Hermitian integrals as well as real ones.
        lindep_cutoff : float
            Relative S-eigenvalue cutoff inside the generalized eigensolver.
        plateau_window : int
            Residual-norm history length for stagnation detection.
        plateau_rel_tol : float
            Converge a root if its last ``plateau_window`` residual norms vary
            by less than this fraction (truncation-induced residual floor).
        require_buffer_convergence : bool
            If True, wait for all ``nroots_total`` slots to converge before stopping.
        davidson_block_size : int or None
            Davidson subspace size — basis vectors accumulated before the
            subspace is collapsed (restarted). Same role as
            ``davidson_block_size`` on the other solvers, but note two
            differences here: ``None`` (the default) disables restart entirely
            rather than selecting a default size, and the value maps straight
            through with no ``(nroots-1)*4`` widening correction (that is a
            PySCF-``davidson1`` quirk this kernel does not share). Must be
            ``>= nroots + n_extra_roots``, which the kernel validates.
        ignore_res : bool or None
            If True, skip the residual-norm check and converge on energy change alone.
            Defaults to True when ``nroots=1``, False otherwise.
        print_every : int
            Print a detailed energy summary every this many iterations (verbose only).
        add_reference_determinant : bool
            If True (default), inject the Hartree-Fock reference determinant into a selected-CI
            space that lacks it, so seeding never fails when the space happens to exclude the
            reference. If False, the space is used verbatim and solving raises if the reference
            is needed but absent. No effect on a full FCI space. Also no effect on the spinless
            flat path, which has no alpha/beta reference to inject and uses the batch verbatim
            (a single-root solve is seeded from its first determinant).
        backend : str
            ``"auto"`` (default) selects the C++ kernels when the optional
            extension is built, otherwise numba on the CPU for every path.
            Explicit values are ``"numba"``, ``"cpp"`` and ``"torch"``.
            ``"torch"`` runs the sparse Davidson on ``device`` with
            ``chunk_size``-sized connection chunks; ``"numba"`` and ``"cpp"`` are
            CPU-only and ignore ``device`` / ``chunk_size``. Complex Hermitian
            integrals are auto-detected on all backends. The numba and cpp
            backends support TPB, spinless and GDB pair-list bases.
        device : str or torch.device
            Torch device for ``backend="torch"``: ``"auto"`` (default) selects
            CUDA when available, otherwise CPU; an explicit ``"cpu"``/``"cuda"``
            is honored. Ignored by the CPU numba/cpp backends.
        kernel : str
            Connection kernel for ``backend="torch"``: ``"auto"`` (default)
            selects the Triton entry kernels on CUDA when importable, otherwise
            the batched torch path; an explicit ``"triton"`` without
            CUDA/Triton raises. The CPU numba/cpp backends reject anything but
            ``"auto"`` rather than silently ignoring it.
        distributed : bool, dict, str or None
            Distributed sparse state vector. ``"mpi"`` (or a dict with
            ``"backend": "mpi"``) runs the CPU ``"cpp"``/``"numba"`` backends
            across ``MPI.COMM_WORLD``; the dict may carry ``world_size`` as a
            consistency check only. For ``backend="torch"``, ``True``
            auto-selects all visible CUDA devices when at least two are
            present, else the launcher's ``WORLD_SIZE``; a dict accepts
            ``world_size``, ``backend`` (``"gloo"``/``"nccl"``),
            ``device_ids``, ``master_addr``, ``master_port``, ``init_method``
            and ``timeout``. Every rank returns the same replicated result.
            Other non-``None`` values with a non-torch backend raise rather
            than being ignored.
        mode : str
            ``"tpb"`` (default, Cartesian alpha/beta product) or ``"gdb"``
            (explicit parallel ``(alpha_i, beta_i)`` pair-list batches).
            ``"gdb"`` runs on ``backend="cpp"`` and ``"numba"`` (CPU) and
            ``backend="torch"`` (CPU/GPU/distributed). Amplitudes are returned
            as a ``PairSCIState`` in torch-sci's interleaved-Wick pair
            convention on every backend (the CPU solves are converted when
            packed), and RDMs are built with the pair-engine helpers.
        dtype : torch.dtype
            Accepted for API parity with the torch-backed solvers. The
            truncated Davidson follows the integral dtype (``float64`` or
            ``complex128``), and complex integrals are auto-detected, so this
            value is currently unused.
        chunk_size : int
            Connection-generation chunk size for ``backend="torch"``. Ignored by
            the CPU numba/cpp backends.
        """
        super().__init__(
            hamiltonian=hamiltonian,
            symmetrize_spin=symmetrize_spin,
            verbose=verbose,
            nroots=nroots,
            **kwargs,
        )
        if backend not in ("auto", "numba", "cpp", "torch"):
            raise ValueError(f"backend must be 'auto', 'numba', 'cpp' or 'torch', got {backend!r}.")
        if kernel not in ("auto", "torch", "triton"):
            raise ValueError(f"kernel must be 'auto', 'torch' or 'triton', got {kernel!r}.")
        if mode not in ("tpb", "gdb"):
            raise ValueError(f"mode must be 'tpb' or 'gdb', got {mode!r}.")
        if isinstance(distributed, str) and not is_mpi_distributed(distributed):
            raise ValueError(
                f"Unknown distributed request {distributed!r}; expected the string "
                "'mpi', a dict, a bool, or None."
            )
        mpi_requested = is_mpi_distributed(distributed)
        backend_requested = backend
        backend = resolve_backend(backend, distributed=distributed, kernel=kernel)
        if backend != "torch" and kernel != "auto":
            # Rejected rather than ignored: only the torch backend has selectable
            # connection kernels, so accepting this would silently drop it.
            raise ValueError(
                f"kernel={kernel!r} applies only to backend='torch'; the {backend!r} "
                "backend is fixed. Pass kernel='auto' (the default) or use backend='torch'."
            )
        if mpi_requested:
            if backend == "torch":
                raise ValueError(
                    "distributed={'backend': 'mpi'} runs the CPU 'cpp'/'numba' "
                    "backends; backend='torch' selects the separate gloo/nccl "
                    "transport instead."
                )
        elif distributed is not None and backend != "torch":
            raise ValueError(
                f"distributed is only supported with backend='torch' or the MPI "
                f"transport; got backend={backend!r}."
            )
        self.n_extra_roots = n_extra_roots
        self.eps = eps
        self.tol_residual = tol_residual
        self.max_cycle = max_cycle
        self.delta_max = delta_max
        self.delta_min = delta_min
        self.growth_factor = growth_factor
        self.precomputed_diag = precomputed_diag
        self.lindep_cutoff = lindep_cutoff
        self.plateau_window = plateau_window
        self.plateau_rel_tol = plateau_rel_tol
        self.require_buffer_convergence = require_buffer_convergence
        self.davidson_block_size = davidson_block_size
        self.ignore_res = ignore_res
        self.print_every = print_every
        self.add_reference_determinant = add_reference_determinant
        self.backend = backend
        self.backend_requested = backend_requested
        self.device = device
        self.kernel = kernel
        self.distributed = distributed
        self.mode = mode
        self.dtype = dtype
        self.chunk_size = chunk_size

        # Only the numba backend uses the JIT kernels.
        if self.backend == "numba":
            _warmup_numba()

    def _call_settings(self, **overrides: Any) -> dict[str, Any]:
        """Resolve constructor settings with optional per-call overrides.

        ``None`` means "keep the constructor value". Unknown names raise, so a
        workflow typo cannot silently fail to apply.
        """
        settings = {name: getattr(self, name) for name in _CALL_SETTING_NAMES}
        unknown = sorted(set(overrides) - set(_CALL_SETTING_NAMES))
        if unknown:
            raise TypeError(
                f"{type(self).__name__}.sci_solver_callable_eigen_states got "
                f"unexpected keyword(s) {unknown}; accepted per-call settings: "
                f"{list(_CALL_SETTING_NAMES)}."
            )
        for name, value in overrides.items():
            if value is not None:
                settings[name] = value
        return settings

    def _run_truncated_davidson(
        self,
        *,
        ci_strings: Tuple[np.ndarray, np.ndarray],
        hcore: np.ndarray,
        eri: np.ndarray,
        norb: int,
        nelec: Tuple[int, int],
        settings: dict[str, Any],
        seed_indices: np.ndarray | None,
        e_nuc: float,
    ) -> tuple[np.ndarray, list, int, list]:
        """Call the shared driver with the effective settings for this call.

        Both the spatial and the spinless embedding paths use the same knobs; the
        caller resolves reference injection and single-root seeding first.
        """
        return truncated_davidson(
            ci_strings=ci_strings,
            one_body_tensor=hcore,
            two_body_tensor=eri,
            norb=norb,
            nelec=nelec,
            nroots=self.nroots,
            n_extra_roots=settings["n_extra_roots"],
            eps=settings["eps"],
            tol_residual=settings["tol_residual"],
            max_iter=settings["max_cycle"],
            delta_max=settings["delta_max"],
            delta_min=settings["delta_min"],
            growth_factor=settings["growth_factor"],
            precomputed_diag=settings["precomputed_diag"],
            lindep_cutoff=settings["lindep_cutoff"],
            plateau_window=settings["plateau_window"],
            plateau_rel_tol=settings["plateau_rel_tol"],
            require_buffer_convergence=settings["require_buffer_convergence"],
            max_space_size=settings["davidson_block_size"],
            ignore_res=settings["ignore_res"],
            print_every=settings["print_every"],
            verbose=self.verbose,
            e_nuc=e_nuc,
            add_reference_determinant=False,
            seed_indices=seed_indices,
            backend=self.backend,
            device=self.device,
            kernel=self.kernel,
            distributed=self.distributed,
            mode=self.mode,
            chunk_size=self.chunk_size,
        )

    @property
    def config(self) -> dict[str, Any]:
        """JSON-friendly settings for workflow metadata and solver discovery."""
        distributed = self.distributed
        if isinstance(distributed, dict):
            distributed = dict(distributed)
        return {
            "solver": "truncated_davidson",
            "backend": self.backend,
            "backend_requested": self.backend_requested,
            "device": str(self.device),
            "kernel": self.kernel,
            "dtype": str(self.dtype),
            "chunk_size": self.chunk_size,
            "distributed": distributed,
            "mode": self.mode,
            "nroots": self.nroots,
            "n_extra_roots": self.n_extra_roots,
            "eps": self.eps,
            "tol_residual": self.tol_residual,
            "max_cycle": self.max_cycle,
            "delta_max": self.delta_max,
            "delta_min": self.delta_min,
            "growth_factor": self.growth_factor,
            "precomputed_diag": self.precomputed_diag,
            "lindep_cutoff": self.lindep_cutoff,
            "plateau_window": self.plateau_window,
            "plateau_rel_tol": self.plateau_rel_tol,
            "require_buffer_convergence": self.require_buffer_convergence,
            "davidson_block_size": self.davidson_block_size,
            "ignore_res": self.ignore_res,
            "print_every": self.print_every,
            "add_reference_determinant": self.add_reference_determinant,
            "symmetrize_spin": self.symmetrize_spin,
            "verbose": self.verbose,
            "call_settings": list(_CALL_SETTING_NAMES),
        }

    def capabilities(self) -> dict[str, Any]:
        """Per-path support map, mirroring the torch-sci wrapper's interface."""
        return {
            "solver": "truncated_davidson",
            "spatial": True,
            "spinless": True,
            "complex": True,
            "gdb": True,
            "gdb_backends": ["cpp", "numba", "torch"],
            "multiroot": True,
            "init_vectors": False,
            "rdm1": True,
            "rdm2": True,
            "sparse": True,
            "backends": ["auto", "numba", "cpp", "torch"],
            "gpu": {"torch": True, "numba": False, "cpp": False},
            "distributed": {"cpu": "gloo", "gpu": "nccl", "mpi": ["cpp", "numba"]},
            "kernels": ["auto", "torch", "triton"],
        }

    def preflight(
        self,
        ci_strs_batches: List[Tuple[np.ndarray, np.ndarray]] | List[np.ndarray],
        nelec: Tuple[int, int] | int,
        **call_kwargs: Any,
    ) -> dict[str, Any]:
        """Return the resolved call plan without solving.

        Validates per-call settings and reports the basis mode, dimensions,
        requested engine and the backend's resolved device/kernel so a workflow
        can inspect a call before running it.
        """
        overrides = {
            key: value
            for key, value in call_kwargs.items()
            if key not in ("spin_sq", "compute_rdm1", "compute_rdm2")
        }
        settings = self._call_settings(**overrides)
        spinless = is_spinless_request(nelec)
        if self.mode == "gdb":
            batches = [
                {"n_pairs": int(len(batch[0])), "dim": int(len(batch[0]))}
                for batch in cast(List[Tuple[np.ndarray, np.ndarray]], ci_strs_batches)
            ]
            mode = "gdb"
        elif spinless:
            batches = [{"n_det": int(len(b))} for b in ci_strs_batches]
            mode = "spinless"
        else:
            batches = [
                {
                    "na": int(len(batch[0])),
                    "nb": int(len(batch[1])),
                    "dim": int(len(batch[0]) * len(batch[1])),
                }
                for batch in cast(List[Tuple[np.ndarray, np.ndarray]], ci_strs_batches)
            ]
            mode = "spatial"
        device = str(self.device)
        kernel: str | None = self.kernel if self.backend == "torch" else None
        if self.backend == "torch":
            from sci_solvers.energy_solvers.truncated_davidson_solver import (  # noqa: PLC0415
                torch_backend,
            )

            resolved = torch_backend._resolve_device(self.device)
            device = str(resolved)
            kernel = torch_backend._resolve_kernel(self.kernel, resolved)
        return {
            "solver": "truncated_davidson",
            "mode": mode,
            "backend": self.backend,
            "device": device,
            "kernel": kernel,
            "distributed": self.distributed,
            "nroots": self.nroots,
            "batches": batches,
            "settings": settings,
        }

    def sci_solver_callable_eigen_states(
        self,
        ci_strs_batches: List[Tuple[np.ndarray, np.ndarray]] | List[np.ndarray],
        hcore: np.ndarray,
        eri: np.ndarray,
        norb: int,
        nelec: Tuple[int, int] | int,
        *,
        spin_sq: float | None = None,
        max_cycle: int | None = None,
        compute_rdm1: bool = True,
        compute_rdm2: bool = True,
        n_extra_roots: int | None = None,
        eps: float | None = None,
        tol_residual: float | None = None,
        delta_max: float | None = None,
        delta_min: float | None = None,
        growth_factor: float | None = None,
        precomputed_diag: bool | None = None,
        lindep_cutoff: float | None = None,
        plateau_window: int | None = None,
        plateau_rel_tol: float | None = None,
        require_buffer_convergence: bool | None = None,
        davidson_block_size: int | None = None,
        ignore_res: bool | None = None,
        print_every: int | None = None,
        add_reference_determinant: bool | None = None,
        **kwargs: Any,
    ) -> List[EigenStates]:
        """
        Diagonalize the (single) batch via truncated Davidson.

        Calls ``truncated_davidson`` on the first (and only supported) batch
        requesting ``self.nroots`` eigenpairs, then reshapes each returned
        root's vector to ``(na, nb)`` amplitudes and wraps it as an
        :class:`SCIState` / :class:`SCIResult`. All solver hyperparameters
        (``nroots``, ``eps``, ``max_iter``, ``delta_max``, ``delta_min``,
        ``growth_factor``, ``dedup_overlap_threshold``) are read from the
        constructor.

        .. note::
            Only a single batch is supported. Passing more than one batch raises
            a ``ValueError``.

        Args:
            ci_strs_batches: List containing exactly one ``(strs_a, strs_b)``
                int64-array tuple for the spatial path, or one flat ``strs``
                int64 array per batch on the spinless path.
            hcore: One-electron integrals, shape ``(norb, norb)`` (may be
                complex Hermitian).
            eri: Two-electron repulsion integrals, shape ``(norb,)*4`` (may be
                complex Hermitian).
            norb: Number of spatial orbitals (spin-orbitals ``nmo`` on the
                spinless path).
            nelec: ``(n_alpha, n_beta)`` for the spatial path, or a scalar total
                ``N`` for the spinless flat spin-orbital path. The spinless path
                requires complex Hermitian integrals.
            spin_sq: Accepted for API parity with other solvers; ignored.
            max_cycle: Flat cap on Davidson iterations for this call. ``None``
                (default) uses the solver's own ``max_cycle`` set at construction.
            n_extra_roots, eps, tol_residual, delta_max, delta_min,
            growth_factor, precomputed_diag, lindep_cutoff, plateau_window,
            plateau_rel_tol, require_buffer_convergence, davidson_block_size,
            ignore_res, print_every, add_reference_determinant:
                Per-call overrides of the corresponding constructor settings
                (``davidson_block_size`` maps to the driver's
                ``max_space_size``). ``None`` keeps the constructor value; an
                unknown keyword raises instead of being ignored.
            **kwargs: Reserved for the ``init_vectors`` rejection guard; any
                other keyword is rejected.

        Returns:
            A list with one :class:`~sci_solvers.eigen_states.EigenStates`
            holding ``self.nroots`` :class:`SCIResult` objects (fewer if the
            solver's subspace could not support the full request), ordered
            by ascending energy. Energies are electronic only (no nuclear
            repulsion). On the spinless path each state carries a
            :class:`~sci_solvers.spinless_ci_problem.SpinlessSCIState` with flat
            amplitudes.
        """
        reject_init_vectors(type(self).__name__, kwargs)
        if kwargs:
            # Reject rather than ignore: a workflow typo must not silently leave a
            # setting at its constructor value.
            self._call_settings(**kwargs)
        settings = self._call_settings(
            max_cycle=max_cycle,
            n_extra_roots=n_extra_roots,
            eps=eps,
            tol_residual=tol_residual,
            delta_max=delta_max,
            delta_min=delta_min,
            growth_factor=growth_factor,
            precomputed_diag=precomputed_diag,
            lindep_cutoff=lindep_cutoff,
            plateau_window=plateau_window,
            plateau_rel_tol=plateau_rel_tol,
            require_buffer_convergence=require_buffer_convergence,
            davidson_block_size=davidson_block_size,
            ignore_res=ignore_res,
            print_every=print_every,
            add_reference_determinant=add_reference_determinant,
        )
        super().sci_solver_callable_eigen_states(
            ci_strs_batches,
            hcore,
            eri,
            norb,
            nelec,
            spin_sq=spin_sq,
            max_cycle=settings["max_cycle"],
        )
        is_complex = np.iscomplexobj(hcore) or np.iscomplexobj(eri)
        if self.mode == "gdb":
            return self._solve_pair_batches(
                cast(List[Tuple[np.ndarray, np.ndarray]], ci_strs_batches),
                hcore,
                eri,
                norb,
                cast(Tuple[int, int], nelec),
                is_complex=is_complex,
                settings=settings,
                compute_rdm1=compute_rdm1,
                compute_rdm2=compute_rdm2,
            )
        if is_spinless_request(nelec):
            return self._solve_spinless_batches(
                cast(List[np.ndarray], ci_strs_batches),
                hcore,
                eri,
                norb,
                int(cast(int, nelec)),
                is_complex=is_complex,
                settings=settings,
                compute_rdm1=compute_rdm1,
                compute_rdm2=compute_rdm2,
            )
        # Spatial path from here on.
        nelec = cast(Tuple[int, int], nelec)
        ci_strs_batches = cast(List[Tuple[np.ndarray, np.ndarray]], ci_strs_batches)

        if self.verbose:
            print(
                f"[TruncatedDavidson] hcore.shape={hcore.shape}, eri.shape={eri.shape}, "
                f"len(batches)={len(ci_strs_batches)}, nroots={self.nroots}, "
                f"complex={is_complex}, "
                f"per-batch sizes={[(len(b[0]), len(b[1])) for b in ci_strs_batches]}"
            )

        self.last_history: list = []
        results = []
        for strs_a, strs_b in ci_strs_batches:
            t0 = time.perf_counter()
            e_nuc = self.hamiltonian.e_nuc if self.hamiltonian is not None else 0.0
            # Resolve the HF-injected space up front so the strings used to
            # reshape and label the result stay consistent with the space the
            # inner solve actually runs on (injection changes na/nb).
            if settings["add_reference_determinant"]:
                strs_a, strs_b = insert_reference_strings(
                    strs_a, strs_b, nelec, verbose=self.verbose
                )
            E, psi_ritz_list, dim, history = self._run_truncated_davidson(
                ci_strings=(strs_a, strs_b),
                hcore=hcore,
                eri=eri,
                norb=norb,
                nelec=nelec,
                settings=settings,
                seed_indices=None,
                e_nuc=e_nuc,
            )
            self.last_history.extend(history)
            if self.verbose:
                print(
                    f"[TruncatedDavidson] truncated_davidson runtime: {time.perf_counter() - t0:.3f}s "
                    f"({len(psi_ritz_list)}/{self.nroots} roots returned)"
                )

            order = np.argsort(E[: len(psi_ritz_list)])
            E = E[order]
            psi_ritz_list = [psi_ritz_list[i] for i in order]

            nb_full = len(strs_b)
            sci_results = []
            for root_idx, (energy, psi_ritz) in enumerate(zip(E, psi_ritz_list)):
                t0 = time.perf_counter()
                keys, vals = psi_ritz
                # Map flat indices to (alpha, beta) positions in the full (na, nb) grid
                row_idx = keys // nb_full
                col_idx = keys % nb_full
                # Restrict strs_a/strs_b to strings that actually appear (nnz only)
                uniq_rows, inv_rows = np.unique(row_idx, return_inverse=True)
                uniq_cols, inv_cols = np.unique(col_idx, return_inverse=True)
                amps_dtype = vals.dtype if is_complex else np.float64
                amps_sparse = np.zeros((len(uniq_rows), len(uniq_cols)), dtype=amps_dtype)
                amps_sparse[inv_rows, inv_cols] = vals
                active_strs_a = strs_a[uniq_rows]
                active_strs_b = strs_b[uniq_cols]
                if self.verbose:
                    print(
                        f"[TruncatedDavidson] root {root_idx} sparse subset runtime: "
                        f"{time.perf_counter() - t0:.3f}s "
                        f"(nnz={len(keys)}, na={len(active_strs_a)}, nb={len(active_strs_b)})"
                    )

                t0 = time.perf_counter()
                if is_complex:
                    sci_result = make_sci_result_from_complex_amps(
                        energy,
                        amps_sparse,
                        active_strs_a,
                        active_strs_b,
                        norb,
                        nelec,
                        hcore,
                        eri,
                        compute_rdm1=compute_rdm1,
                        compute_rdm2=compute_rdm2,
                        symmetrize_spin=self.symmetrize_spin,
                    )
                else:
                    sci_result = make_sci_result_from_amps(
                        energy,
                        amps_sparse,
                        active_strs_a,
                        active_strs_b,
                        norb,
                        nelec,
                        compute_rdm1=compute_rdm1,
                        compute_rdm2=compute_rdm2,
                        symmetrize_spin=self.symmetrize_spin,
                    )
                if self.verbose:
                    print(
                        f"[TruncatedDavidson] root {root_idx} make_sci_result runtime: "
                        f"{time.perf_counter() - t0:.3f}s"
                    )
                sci_results.append(sci_result)

            results.append(EigenStates(states=sci_results))
        return results

    def _solve_pair_batches(
        self,
        ci_strs_batches: List[Tuple[np.ndarray, np.ndarray]],
        hcore: np.ndarray,
        eri: np.ndarray,
        norb: int,
        nelec: Tuple[int, int],
        *,
        is_complex: bool,
        settings: dict[str, Any],
        compute_rdm1: bool,
        compute_rdm2: bool,
    ) -> List[EigenStates]:
        """Solve explicit ``(alpha_i, beta_i)`` pair-list batches (``mode="gdb"``).

        Each batch is deduplicated and lexicographically sorted by torch-sci's
        ``pair_basis_from_arrays``; the Hartree-Fock pair is injected first when
        requested. The solver returns a sparse vector over pair indices in that
        basis. The torch engine returns torch-sci's interleaved-Wick amplitudes;
        the cpp engine works in the spin-block convention and is converted with
        the per-pair similarity sign during packing. Each root is packed as a
        ``PairSCIState`` with interleaved amplitudes. RDMs use the pair-engine
        helpers, mirroring ``general_algebra_base._get_pair_eigen_states``.
        """
        from torch_sci_solver.torch_impl.pair_helpers import (  # noqa: PLC0415
            generate_pair_helpers,
        )
        from torch_sci_solver.torch_impl.pairs import (  # noqa: PLC0415
            PairSCIState,
            pair_basis_from_arrays,
        )
        from torch_sci_solver.torch_impl.rdm_pairs import (  # noqa: PLC0415
            _inter_to_block_signs_pair,
            make_one_rdm_pair_torch,
            make_two_rdm_pair_torch,
        )

        from sci_solvers.energy_solvers.truncated_davidson_solver import (  # noqa: PLC0415
            torch_backend,
        )

        e_nuc = self.hamiltonian.e_nuc if self.hamiltonian is not None else 0.0
        # The torch engine runs on the configured device; the CPU cpp backend
        # ignores `device`, so its pair RDMs stay on the CPU too.
        rdm_device = (
            torch_backend._resolve_device(self.device)
            if self.backend == "torch"
            else torch.device("cpu")
        )
        amp_dtype = torch.complex128 if is_complex else torch.float64
        np_dtype = np.complex128 if is_complex else np.float64

        self.last_history = []
        all_results: List[EigenStates] = []
        for strs_a, strs_b in ci_strs_batches:
            strs_a = np.asarray(strs_a, dtype=np.int64)
            strs_b = np.asarray(strs_b, dtype=np.int64)
            if strs_a.shape != strs_b.shape:
                raise ValueError(
                    "mode='gdb' batches must be parallel (strs_a, strs_b) pair "
                    f"lists; got shapes {strs_a.shape} and {strs_b.shape}."
                )
            rows = np.unique(np.stack([strs_a, strs_b], axis=1), axis=0)
            if settings["add_reference_determinant"]:
                hf_a = (1 << int(nelec[0])) - 1
                hf_b = (1 << int(nelec[1])) - 1
                if not np.any((rows[:, 0] == hf_a) & (rows[:, 1] == hf_b)):
                    rows = np.unique(np.vstack([rows, [hf_a, hf_b]]), axis=0)
                    if self.verbose:
                        print("  injecting missing HF pair into the GDB pair list")
            basis_cpu = pair_basis_from_arrays(rows[:, 0], rows[:, 1], n_orb=norb, device="cpu")
            alpha_np = basis_cpu.alpha_of_pair.numpy().astype(np.int64, copy=False)
            beta_np = basis_cpu.beta_of_pair.numpy().astype(np.int64, copy=False)

            t0 = time.perf_counter()
            E, psi_ritz_list, dim, history = self._run_truncated_davidson(
                ci_strings=(alpha_np, beta_np),
                hcore=hcore,
                eri=eri,
                norb=norb,
                nelec=nelec,
                settings=settings,
                seed_indices=None,
                e_nuc=e_nuc,
            )
            self.last_history.extend(history)
            if self.verbose:
                print(
                    f"[TruncatedDavidson/gdb] runtime: {time.perf_counter() - t0:.3f}s "
                    f"({len(psi_ritz_list)}/{self.nroots} roots, dim={dim})"
                )

            order = np.argsort(E[: len(psi_ritz_list)])
            E = E[order]
            psi_ritz_list = [psi_ritz_list[i] for i in order]
            sci_results = []
            for root_idx, (energy, psi_ritz) in enumerate(zip(E, psi_ritz_list)):
                keys, vals = psi_ritz
                active_a = alpha_np[keys]
                active_b = beta_np[keys]
                if self.backend == "torch":
                    # The torch engine already returns interleaved-Wick
                    # amplitudes.
                    amps = np.ascontiguousarray(vals, dtype=np_dtype).reshape(-1)
                else:
                    # The C++ pair kernels use the spin-block convention; apply
                    # C_interleaved = sigma * C_block before packing / RDMs.
                    active_a_t = torch.as_tensor(active_a, dtype=torch.int64)
                    active_b_t = torch.as_tensor(active_b, dtype=torch.int64)
                    sigma = _inter_to_block_signs_pair(active_a_t, active_b_t, norb)
                    amps = np.ascontiguousarray(vals * sigma.cpu().numpy(), dtype=np_dtype).reshape(
                        -1
                    )
                active_basis = pair_basis_from_arrays(
                    active_a, active_b, n_orb=norb, device=rdm_device
                )
                if active_basis.n_pairs != amps.size:
                    raise RuntimeError(
                        "the active GDB pair basis does not match the sparse "
                        "amplitudes; cannot build RDMs."
                    )
                helpers = generate_pair_helpers(active_basis, norb, device=rdm_device)
                eigvec = torch.as_tensor(amps, dtype=amp_dtype, device=rdm_device)
                ga, gb = make_one_rdm_pair_torch(
                    eigvec, active_basis, helpers, norb, chunk_size=self.chunk_size
                )
                dma = ga.detach().cpu().numpy()
                dmb = gb.detach().cpu().numpy()
                dm1 = dma + dmb
                if compute_rdm2:
                    Gaa, Gab, Gbb = make_two_rdm_pair_torch(
                        eigvec, active_basis, helpers, norb, chunk_size=self.chunk_size
                    )
                    dm2 = (Gaa + Gab + Gab.permute(2, 3, 0, 1) + Gbb).detach().cpu().numpy()
                    energy = float(
                        np.real(
                            np.einsum("pr,pr->", dm1, hcore)
                            + 0.5 * np.einsum("prqs,prqs->", dm2, eri)
                        )
                    )
                else:
                    dm2 = None
                    energy = float(np.real(energy))
                state = PairSCIState(
                    amplitudes=amps,
                    ci_strs_a=active_a,
                    ci_strs_b=active_b,
                    norb=norb,
                    nelec=nelec,
                )
                sci_results.append(
                    SCIResult(
                        energy=energy,
                        sci_state=state,
                        orbital_occupancies=(
                            np.real(np.diagonal(dma)),
                            np.real(np.diagonal(dmb)),
                        ),
                        rdm1=dm1 if compute_rdm1 else None,
                        rdm2=dm2,
                    )
                )
                if self.verbose:
                    print(
                        f"[TruncatedDavidson/gdb] root {root_idx}: "
                        f"nnz={amps.size} energy={energy:.10f}"
                    )
            all_results.append(EigenStates(states=sci_results))
        return all_results

    def _solve_spinless_batches(
        self,
        ci_strs_batches: List[np.ndarray],
        hcore: np.ndarray,
        eri: np.ndarray,
        nmo: int,
        n_particles: int,
        *,
        is_complex: bool,
        settings: dict[str, Any],
        compute_rdm1: bool,
        compute_rdm2: bool,
    ) -> List[EigenStates]:
        """Diagonalize each flat spinless batch through the ``(N, 0)`` embedding.

        A spinless problem is a single flat block of ``nmo`` spin-orbitals with
        total particle number ``N``, which is exactly a one-spin-species
        ``(n_alpha, n_beta) = (N, 0)`` product problem on those orbitals. Each
        flat ``strs`` batch is therefore paired with a single trivial beta string
        and handed to the same driver, with ``norb = nmo``; ``keys // 1`` then
        maps a flat Ritz vector index straight onto its selected determinant.
        The flat basis is used verbatim: there is no alpha/beta reference to
        inject, and a single-root solve is seeded from the batch's first
        determinant rather than the flat lowest-N-bit string, which in a
        collinear basis can lie in another up/down sector and would leave the
        solver in a disconnected one-determinant subspace.

        The integrals must be complex Hermitian, matching
        :func:`~sci_solvers.spinless_ci_problem.build_spinless_complex_ci_problem`;
        a real Hamiltonian in this shape has no spin structure and belongs on the
        real spatial path.
        """
        if not is_complex:
            raise ValueError(
                "A scalar nelec selects the spinless (spinor / GHF / SOC) path, "
                "which is complex Hermitian by construction, but the integrals are "
                "real. Pass complex integrals, or use an (n_alpha, n_beta) tuple "
                "for the real spatial-orbital path."
            )

        if self.verbose:
            print(
                f"[TruncatedDavidson/spinless] hcore.shape={hcore.shape}, "
                f"eri.shape={eri.shape}, N={n_particles}, nmo={nmo}, "
                f"len(batches)={len(ci_strs_batches)}, nroots={self.nroots}, "
                f"per-batch sizes={[len(b) for b in ci_strs_batches]}"
            )

        self.last_history = []
        results = []
        e_nuc = self.hamiltonian.e_nuc if self.hamiltonian is not None else 0.0
        for strs in ci_strs_batches:
            strs = np.asarray(strs, dtype=np.int64)
            # The flat space is used verbatim: there is no alpha/beta HF reference
            # to inject, and in a collinear basis the lowest-N-bit determinant can
            # sit in another up/down sector, so injecting it would enlarge the
            # space with a disconnected determinant. Single-root seeding starts
            # from the first determinant already in the batch instead.
            seed_indices = np.array([0], dtype=np.int64) if self.nroots == 1 else None
            t0 = time.perf_counter()
            E, psi_ritz_list, dim, history = self._run_truncated_davidson(
                ci_strings=(strs, np.zeros(1, dtype=np.int64)),
                hcore=hcore,
                eri=eri,
                norb=nmo,
                nelec=(n_particles, 0),
                settings=settings,
                seed_indices=seed_indices,
                e_nuc=e_nuc,
            )
            self.last_history.extend(history)
            if self.verbose:
                print(
                    f"[TruncatedDavidson/spinless] truncated_davidson runtime: "
                    f"{time.perf_counter() - t0:.3f}s "
                    f"({len(psi_ritz_list)}/{self.nroots} roots returned)"
                )

            order = np.argsort(E[: len(psi_ritz_list)])
            E = E[order]
            psi_ritz_list = [psi_ritz_list[i] for i in order]

            sci_results = []
            for root_idx, (energy, psi_ritz) in enumerate(zip(E, psi_ritz_list)):
                keys, vals = psi_ritz
                # The beta axis of the (N, 0) embedding is a singleton, so a flat
                # index is already the active alpha-row position.
                uniq_rows, inv_rows = np.unique(keys, return_inverse=True)
                active_strs = strs[uniq_rows]
                amps_sparse = np.zeros(len(uniq_rows), dtype=np.complex128)
                amps_sparse[inv_rows] = vals
                if self.verbose:
                    print(
                        f"[TruncatedDavidson/spinless] root {root_idx} active support: "
                        f"nnz={len(keys)}, n_det={len(active_strs)}"
                    )

                sci_results.append(
                    make_spinless_sci_result(
                        energy,
                        amps_sparse,
                        active_strs,
                        nmo,
                        n_particles,
                        hcore,
                        eri,
                        compute_rdm1=compute_rdm1,
                        compute_rdm2=compute_rdm2,
                    )
                )

            results.append(EigenStates(states=sci_results))
        return results


class TruncatedDavidsonSolverSpinFilterMixin(SpinFilterMixin, TruncatedDavidsonSolver):
    """:class:`TruncatedDavidsonSolver` with post-hoc ``<S^2>`` projection via the mixin.
    Filters the solver's returned roots by ``<S^2>`` against a ``spin_sq`` target.
    """
