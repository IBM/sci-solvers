"""Benchmark the collinear flat-spinless route against the flat path on Vela.

Builds a synthetic 100-spin-orbital (nmo=100) collinear, spin-conserving
Hamiltonian with **different up and down orbitals** (a GHF-like operator) and a
product determinant subspace of ``--max-dim`` determinants in a fixed
``(N_up, N_down)`` sector. It then solves the same subspace with the flat
spinless engine (``solver._spinless_collinear = "off"``) and with the pair-engine route
(``"auto"``) at ``world_size`` in ``[--min-gpus, --max-gpus]``.

The eigensolve budget is deliberately small (one Davidson outer iteration) so
the wall time is dominated by the matvec/enumeration, which is the quantity the
pair route changes. Both arms must agree on the energy.

Run it through ``sci-solvers-vela/run_scaling.sh --worktree`` (which ships this
script in the pod); it is not part of the package.
"""

from __future__ import annotations

__copyright__ = """
(C) Copyright IBM Corp. 2026

SPDX-License-Identifier: Apache-2.0
"""

import argparse
import cProfile
import gc
import io
import math
import pstats
import time

import numpy as np
import torch


def _random_symmetric(n: int, rng: np.random.Generator, dtype=np.float32) -> np.ndarray:
    """A random symmetric ``(n, n)`` matrix."""
    a = rng.standard_normal((n, n)).astype(dtype)
    return 0.5 * (a + a.T)


def _sample_half_strings(
    n_modes: int, n_elec: int, count: int, rng: np.random.Generator
) -> list[int]:
    """``count`` distinct ``n_elec``-of-``n_modes`` determinant bitmasks."""
    if int(count) > math.comb(int(n_modes), int(n_elec)):
        raise ValueError(
            f"cannot sample {count} distinct {n_elec}-of-{n_modes} strings "
            f"(only {math.comb(int(n_modes), int(n_elec))} exist)"
        )
    seen: set[int] = set()
    out: list[int] = []
    while len(out) < count:
        orbitals = rng.choice(n_modes, n_elec, replace=False)
        value = int(sum(1 << int(i) for i in orbitals))
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _synthetic_system(
    nmo: int, n_up: int, n_down: int, n_dets: int, seed: int, pairing: str = "product"
):
    """A spin-conserving GHF-like Hamiltonian and a collinear determinant list.

    The ERI is rank-1 in a same-half-symmetric factor ``B``: ``(pq|rs) =
    B[p, q] B[r, s]`` with ``B`` block-diagonal in the two halves. It is
    Hermitian, satisfies the chemist symmetries, and vanishes outside the four
    spin-conserving quads. The one-body matrix is block-diagonal with distinct
    up/down blocks, so the halves are genuinely different orbitals.

    ``pairing="product"`` crosses the unique up and down strings (a regular
    pair list). ``pairing="random"`` zips independently sampled up/down strings
    into an irregular selected list of ``n_dets`` pairs, closer to an SQD
    measurement basis.
    """
    split = nmo // 2
    rng = np.random.default_rng(seed)
    hcore = np.zeros((nmo, nmo), dtype=np.float32)
    hcore[:split, :split] = _random_symmetric(split, rng)
    hcore[split:, split:] = _random_symmetric(split, rng)
    factor = np.zeros((nmo, nmo), dtype=np.float32)
    factor[:split, :split] = _random_symmetric(split, rng)
    factor[split:, split:] = _random_symmetric(split, rng)
    eri = factor[:, :, None, None] * factor[None, None, :, :]

    if pairing == "random":
        ups = _sample_half_strings(split, n_up, int(n_dets), rng)
        downs = _sample_half_strings(split, n_down, int(n_dets), rng)
        dets = [u | (d << split) for u, d in zip(ups, downs)]
    else:
        m_up = max(2, int(round(np.sqrt(n_dets))))
        m_down = max(2, n_dets // m_up)
        ups = _sample_half_strings(split, n_up, m_up, rng)
        downs = _sample_half_strings(split, n_down, m_down, rng)
        dets = [u | (d << split) for u in ups for d in downs]
    strs = np.array(dets, dtype=object)
    return hcore, eri, strs


def _solver_kwargs(args) -> dict:
    """Shared solver settings for both arms."""
    dtype = torch.float32 if args.davidson_dtype.startswith("fp32") else torch.float64
    return dict(
        device=args.device,
        dtype=dtype,
        davidson_dtype=dtype,
        davidson_tolerance=args.eps,
        davidson_block_size=args.davidson_block_size,
        max_davidson_iters=1,
        n_roots=1,
        davidson_missed_root_check=False,
        verbose=False,
    )


def _time_solve(
    solver, strs, hcore, eri, nmo: int, nelec: int, *, init_vectors=None
) -> tuple[float, float, object]:
    """Return ``(energy, seconds, result)`` for one solver call."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = solver([strs], hcore, eri, nmo, nelec, init_vectors=init_vectors)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return float(result[0].states[0].energy), elapsed, result


def main(argv: list[str] | None = None) -> int:
    """Run the flat-versus-routed comparison for each distributed world size."""
    from torch_sci_solver import make_torch_sci_solver

    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", default="spinless_collinear")
    parser.add_argument("--min-gpus", type=int, default=1)
    parser.add_argument("--max-gpus", type=int, default=1)
    parser.add_argument("--max-dim", type=float, default=1e6)
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument("--davidson-dtype", default="fp32")
    parser.add_argument("--davidson-block-size", type=int, default=2)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--multi-node", action="store_true")
    parser.add_argument("--tile", nargs="?", const="auto", default=None)
    parser.add_argument(
        "--pairing",
        choices=("product", "random"),
        default="product",
        help="product: Cartesian up x down; random: irregular zipped selected list",
    )
    parser.add_argument(
        "--warm",
        action="store_true",
        help="pass each call's flat amplitudes as init_vectors on the next call",
    )
    parser.add_argument("--account-tables", action="store_true")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--arms", default="flat,routed")
    parser.add_argument("--profile", action="store_true", help="cProfile the warm solve")
    parser.add_argument(
        "--worlds", default=None, help="comma-separated world sizes; default min..max"
    )
    parser.add_argument("--nmo", type=int, default=100)
    parser.add_argument("--n-up", type=int, default=27)
    parser.add_argument("--n-down", type=int, default=25)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--backend", default="nccl" if torch.cuda.is_available() else "gloo")
    args, _unknown = parser.parse_known_args(argv)

    nmo = args.nmo
    split = nmo // 2
    n_up, n_down = args.n_up, args.n_down
    n_dets = int(args.max_dim)
    hcore, eri, strs = _synthetic_system(nmo, n_up, n_down, n_dets, seed=1234, pairing=args.pairing)
    nelec = n_up + n_down
    print(
        f"system: nmo={nmo} split={split} sector=({n_up},{n_down}) "
        f"N={len(strs)} pairing={args.pairing} dtype={args.davidson_dtype} "
        f"device={args.device} cuda={torch.cuda.device_count()} devices"
    )

    base = _solver_kwargs(args)
    arms = [a for a in ("flat", "routed") if a in args.arms.split(",")]
    if args.worlds:
        worlds = [int(entry) for entry in args.worlds.split(",")]
    else:
        worlds = list(range(max(1, args.min_gpus), args.max_gpus + 1))
    for world in worlds:
        tile = None
        if args.tile:
            tile = (
                "auto" if args.tile == "auto" else tuple(int(part) for part in args.tile.split("x"))
            )
        distributed = None
        if world > 1:
            # The default persistent session keeps the worker pool alive across
            # SQD iterations; forcing persistent=False pays the spawn/payload
            # startup on every call and understates distributed performance.
            distributed = {"world_size": world, "backend": args.backend}
            if tile is not None:
                distributed["tile"] = tile
        for label, knob in (("flat", "off"), ("routed", "auto")):
            if label not in arms:
                continue
            solver = make_torch_sci_solver(**base, distributed=distributed)
            solver._spinless_collinear = knob
            try:

                def _timings(current_solver) -> dict[str, float]:
                    """Cumulative subsystem timings from the merged solver stats."""
                    return {
                        key: float(value)
                        for key, value in current_solver.stats.items()
                        if key.startswith("t_") and isinstance(value, (int, float))
                    }

                times: list[float] = []
                call_timings: list[dict[str, float]] = []
                route_flags: list[object] = []
                previous = _timings(solver)
                profile_text = None
                solve_strs = strs
                amps = None
                n_calls = 2 if args.profile else max(1, args.repeats + 1)
                for call_index in range(n_calls):
                    init_vectors = [amps] if args.warm and call_index > 0 else None
                    if args.profile and call_index == n_calls - 1:
                        profiler = cProfile.Profile()
                        profiler.enable()
                        energy, elapsed, result = _time_solve(
                            solver, solve_strs, hcore, eri, nmo, nelec, init_vectors=init_vectors
                        )
                        profiler.disable()
                        stream = io.StringIO()
                        pstats.Stats(profiler, stream=stream).sort_stats("cumulative").print_stats(
                            50
                        )
                        profile_text = stream.getvalue()
                    else:
                        energy, elapsed, result = _time_solve(
                            solver, solve_strs, hcore, eri, nmo, nelec, init_vectors=init_vectors
                        )
                    gs = result[0].states[0]
                    route_flags.append(getattr(gs, "spinless_collinear_pair", None))
                    # The next warm call starts from this call's state; ci_strs is
                    # the basis order the amplitudes are parallel to.
                    amps = np.asarray(gs.sci_state.amplitudes).reshape(-1)
                    solve_strs = np.asarray(gs.sci_state.ci_strs, dtype=object)
                    current = _timings(solver)
                    call_timings.append({
                        key: round(current.get(key, 0.0) - previous.get(key, 0.0), 2)
                        for key in set(current) | set(previous)
                    })
                    previous = current
                    times.append(elapsed)
                routes = getattr(solver, "_spinless_collinear_routes", 0)
                print(
                    f"RESULT world_size={world} arm={label} energy={energy:.8f} "
                    f"seconds={times[0]:.2f} warm_seconds={times[-1]:.2f} "
                    f"routed_subspaces={routes} route_flags={route_flags} "
                    f"cold_timings={call_timings[0]} warm_timings={call_timings[-1]}"
                )
                if profile_text is not None:
                    print("PROFILE_BEGIN")
                    print(profile_text)
                    print("PROFILE_END")
            except Exception as exc:  # noqa: BLE001 - report and continue the sweep
                print(f"RESULT world_size={world} arm={label} FAILED {type(exc).__name__}: {exc}")
            finally:
                # Release this config's GPU footprint before the next world size:
                # a 1e7 single-process solve leaves ~tens of GiB in the CUDA
                # caching allocator, which then starves the first spawned worker.
                session = getattr(solver, "_distributed_session", None)
                if session is not None:
                    try:
                        session.close()
                    except Exception:  # noqa: BLE001 - best-effort teardown
                        pass
                del solver
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
