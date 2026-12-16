import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from python_backend.benchmark_result import BenchmarkResult
from python_backend.problems.wound_dressing.benchmark import WoundDressingBenchProblem
from python_backend.problems.wound_dressing.model import WoundDressingSolver
from python_backend.problems.wound_dressing.parameters import get_default_adaptive_params


ROOT = Path(__file__).resolve().parents[1]


class Options:
    def __init__(self, values):
        self.values = values

    def hasName(self, name):
        return name in self.values

    def getReal(self, name, default=None):
        return self.values.get(name, default)

    def getInt(self, name, default):
        return self.values.get(name, default)

    def getBool(self, name, default):
        return self.values.get(name, default)

    def getString(self, name, default):
        return self.values.get(name, default)


class StubSolver:
    def __init__(self, *args, **kwargs):
        self.n_timesteps = 1
        self.n_ksp_iterations_total = 1
        self.n_snes_iterations_total = 1
        self.final_time = kwargs["T_tilde"]
        self.converged_reason = 1
        self.effective_solver = {}

    def run(self):
        pass


class WoundDressingBenchmarkTests(unittest.TestCase):
    def test_adapter_applies_case_parameters_and_initial_saturation(self):
        for dimension in (2, 3):
            for saturation in (0.06, 0.9):
                with self.subTest(dimension=dimension, saturation=saturation):
                    options = Options({
                        "dimension": dimension,
                        "nx": 4,
                        "ny": 4,
                        "nz": 2,
                        "S_init": saturation,
                        "Q0": 1e-7,
                        "Q_inf": 1e-7,
                        "h_m": 0.0,
                    })
                    benchmark = WoundDressingBenchProblem()
                    with patch(
                        "python_backend.problems.wound_dressing.benchmark.WoundDressingSolver",
                        StubSolver,
                    ):
                        benchmark.run_transient_benchmark(options, BenchmarkResult())
                    problem = benchmark._problem
                    self.assertEqual(problem.constitutive_model, "smooth_exponential")
                    self.assertEqual(problem.nd["S_init"], saturation)
                    self.assertEqual(problem.nd["S_s"], 1e-3)
                    self.assertEqual(problem.nd["Q0_tilde"], problem.nd["Q_inf_tilde"])
                    self.assertEqual(problem.nd["h_tilde"], 0.0)
                    problem.S_out.interpolate(problem.S_expr)
                    np.testing.assert_allclose(problem.S_out.x.array, saturation, atol=1e-12)

    def test_constitutive_selection_and_invalid_name(self):
        benchmark = WoundDressingBenchProblem()
        with patch(
            "python_backend.problems.wound_dressing.benchmark.WoundDressingSolver", StubSolver
        ):
            benchmark.run_transient_benchmark(
                Options({
                    "dimension": 2, "nx": 4, "nz": 2,
                    "S_init": 0.9, "constitutive_model": "exponential",
                }),
                BenchmarkResult(),
            )
            benchmark._problem.S_out.interpolate(benchmark._problem.S_expr)
            np.testing.assert_allclose(benchmark._problem.S_out.x.array, 0.9, atol=1e-12)
            with self.assertRaisesRegex(ValueError, "Unknown constitutive model"):
                benchmark.run_transient_benchmark(
                    Options({"constitutive_model": "not_a_model"}), BenchmarkResult()
                )

    def test_stopping_before_final_time_is_not_success(self):
        class EarlyStopSolver(StubSolver):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.final_time *= 0.5

        result = BenchmarkResult()
        with patch(
            "python_backend.problems.wound_dressing.benchmark.WoundDressingSolver",
            EarlyStopSolver,
        ):
            WoundDressingBenchProblem().run_transient_benchmark(
                Options({"dimension": 2, "nx": 4, "nz": 2}), result
            )
        self.assertFalse(result.success)

    def test_physical_duration_tracks_characteristic_scale(self):
        for thickness in (0.005, 0.01):
            with self.subTest(thickness=thickness):
                result = BenchmarkResult()
                with patch(
                    "python_backend.problems.wound_dressing.benchmark.WoundDressingSolver",
                    side_effect=StubSolver,
                ) as solver:
                    WoundDressingBenchProblem().run_transient_benchmark(
                        Options({"dimension": 2, "nx": 4, "nz": 2,
                                 "H": thickness, "T_hours": 24.0}), result
                    )
                scale = 1062.5 * (thickness / 0.005) ** 2
                self.assertAlmostEqual(solver.call_args.kwargs["T_tilde"], 86400 / scale)
                self.assertAlmostEqual(solver.call_args.kwargs["t_star"], scale)
                self.assertAlmostEqual(result.details["final_time_hours"], 24.0)
                self.assertTrue(result.success)

    def test_physical_duration_rejects_conflicting_or_invalid_options(self):
        for extra in ({"T_tilde": 1.0}, {"t_star": 1.0}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "cannot be combined"):
                WoundDressingBenchProblem().run_transient_benchmark(
                    Options({"T_hours": 24.0, **extra}), BenchmarkResult()
                )
        for hours in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(hours=hours), self.assertRaisesRegex(ValueError, "finite and positive"):
                WoundDressingBenchProblem().run_transient_benchmark(
                    Options({"T_hours": hours}), BenchmarkResult()
                )

    def test_real_runs_honor_solver_options_and_report_stats(self):
        for dimension, saturation, ksp, pc in (
            (2, "0.9", "gmres", "jacobi"),
            (3, "0.06", "fgmres", "bjacobi"),
        ):
            with self.subTest(dimension=dimension):
                command = [
                    sys.executable, "-m", "python_backend.runner",
                    "-problem", "wound_dressing", "-assembly_mode", "ufl_highlevel",
                    "-dimension", str(dimension), "-nx", "6", "-ny", "6", "-nz", "2",
                    "-T_tilde", "1e-5", "-S_init", saturation,
                    "-ksp_type", ksp, "-pc_type", pc, "-ts_type", "bdf",
                ]
                process = subprocess.run(
                    command, cwd=ROOT, capture_output=True, text=True, timeout=120, check=True
                )
                result = json.loads(next(
                    line for line in process.stdout.splitlines() if line.startswith('{"problem"')
                ))
                self.assertTrue(result["success"])
                self.assertAlmostEqual(result["final_time"], 1e-5)
                self.assertGreater(result["n_timesteps"], 0)
                self.assertGreater(result["n_snes_iterations_total"], 0)
                self.assertEqual(result["details"]["constitutive_model"], "smooth_exponential")
                self.assertEqual(result["details"]["effective_solver"], {
                    "ts_type": "bdf", "ksp_type": ksp, "pc_type": pc,
                })

    def test_optional_vtx_output(self):
        benchmark = WoundDressingBenchProblem()
        with patch(
            "python_backend.problems.wound_dressing.benchmark.WoundDressingSolver", StubSolver
        ):
            benchmark.run_transient_benchmark(
                Options({"dimension": 2, "nx": 4, "nz": 2}), BenchmarkResult()
            )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "saturation.bp"
            output.mkdir()
            solver = WoundDressingSolver(
                benchmark._problem, get_default_adaptive_params(), output,
                T_tilde=1e-5, t_star=1.0, collect_diagnostics=False,
            )
            solver.run()
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
