"""Benchmark adapter for the wound-dressing FEniCSx model."""

import math
import time
from pathlib import Path
from typing import cast

from mpi4py import MPI

from ...benchmark_result import get_ts_converged_reason_str
from ...problem import Problem, ProblemKind
from .model import WoundDressingProblem, WoundDressingSolver
from .parameters import (
    ConstitutiveModel,
    get_char_scales,
    get_default_adaptive_params,
    get_default_physical_params,
    get_nondim_params,
)


class WoundDressingBenchProblem(Problem):
    """Wrap the wound-dressing transient solver as a benchmark problem."""

    @property
    def name(self) -> str:
        return "wound_dressing"

    @property
    def kind(self) -> ProblemKind:
        return ProblemKind.TRANSIENT

    def __init__(self) -> None:
        self._params = get_default_physical_params()
        self._adaptive_params = get_default_adaptive_params()
        self._problem = None

    def run_transient_benchmark(self, opts, result) -> None:
        params = dict(self._params)
        params["S_init"] = opts.getReal("S_init", 0.06)
        params["Q0"] = opts.getReal("Q0", params["Q0"])
        params["Q_inf"] = opts.getReal("Q_inf", params["Q_inf"])
        params["tau"] = opts.getReal("tau", params["tau"])
        params["h_m"] = opts.getReal("h_m", params["h_m"])
        params["S_eq"] = opts.getReal("S_eq", params["S_eq"])
        params["wound_size"] = opts.getReal("wound_size", params["wound_size"])
        params["H"] = opts.getReal("H", params["H"])
        params["L"] = opts.getReal("L", params["L"])
        params["W"] = opts.getReal("W", params["W"])

        nx = opts.getInt("nx", 40)
        ny = opts.getInt("ny", 40)
        nz = opts.getInt("nz", 6)
        dimension = opts.getInt("dimension", 3)
        model_name = opts.getString("constitutive_model", "smooth_exponential")
        if model_name not in ("van_genuchten_mualem", "exponential", "smooth_exponential"):
            raise ValueError(f"Unknown constitutive model: {model_name}")
        constitutive_model = cast(ConstitutiveModel, model_name)
        save_vtx = bool(opts.getBool("wd_save_vtx", False))

        scales = get_char_scales(params)
        if opts.hasName("T_hours"):
            if opts.hasName("T_tilde") or opts.hasName("t_star"):
                raise ValueError("T_hours cannot be combined with T_tilde or t_star")
            hours = opts.getReal("T_hours")
            if not math.isfinite(hours) or hours <= 0:
                raise ValueError("T_hours must be finite and positive")
            t_tilde_final = hours * 3600.0 / scales["t_star"]
            t_star = scales["t_star"]
        else:
            t_tilde_final = opts.getReal("T_tilde", 0.5)
            t_star = opts.getReal("t_star", 1.0)
        nd = get_nondim_params(params, scales, constitutive_model=constitutive_model)
        self._problem = WoundDressingProblem(
            nd, nx=nx, ny=ny, nz=nz, dimension=dimension, constitutive_model=constitutive_model
        )

        output_path = None
        if save_vtx:
            out_dir = Path(__file__).resolve().parents[3] / "results" / "vtx"
            out_dir.mkdir(parents=True, exist_ok=True)
            output_path = out_dir / f"wound_dressing_{int(time.time() * 1000)}"
            output_path.mkdir(parents=True, exist_ok=True)

        t1 = MPI.Wtime()
        solver = WoundDressingSolver(
            self._problem,
            dict(self._adaptive_params),
            output_path,
            T_tilde=float(t_tilde_final),
            t_star=float(t_star),
            verb=0,
            collect_diagnostics=False,
        )
        solver.run()
        t2 = MPI.Wtime()

        # Global DOF count -- `.x.array` is the *local* (per-rank) slice
        # and silently under-reports under MPI; `.x.petsc_vec.getSize()`
        # is the global PETSc Vec size, same convention as poisson.py and
        # solve_transient_ts() in runner.py. Verify this against a serial
        # run before trusting parallel numbers, per the project's usual
        # serial-vs-parallel MPI-correctness check.
        result.dofs = self._problem.p.x.petsc_vec.getSize()
        result.setup_time = 0.0
        result.solve_time = float(t2 - t1)

        # Real solver stats pulled off the TS after solve(), mirroring
        # solve_transient_ts() in runner.py -- previously hardcoded to 0,
        # which threw away the entire point of sweeping ts/ksp/pc types.
        result.n_timesteps = solver.n_timesteps
        result.n_ksp_iterations_total = solver.n_ksp_iterations_total
        result.n_snes_iterations_total = solver.n_snes_iterations_total
        result.iterations = solver.n_ksp_iterations_total
        result.final_time = solver.final_time
        result.converged_reason = solver.converged_reason
        result.converged_reason_string = get_ts_converged_reason_str(
            solver.converged_reason
        )
        result.success = (
            solver.converged_reason > 0
            and solver.final_time >= t_tilde_final - 1e-12 * abs(t_tilde_final)
        )
        result.residual = self._problem.p.x.petsc_vec.norm()
        result.details["constitutive_model"] = constitutive_model
        result.details["effective_solver"] = solver.effective_solver
        result.details["time_scale_seconds"] = scales["t_star"]
        result.details["target_time_hours"] = t_tilde_final * scales["t_star"] / 3600.0
        result.details["final_time_hours"] = solver.final_time * scales["t_star"] / 3600.0
