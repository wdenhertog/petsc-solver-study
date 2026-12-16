"""
Wound dressing model
Nondimensional governing equation:

    dS(p)/dt_tilde - div(K_tilde * k_r(p) * grad(p + Bo * z_tilde)) = 0

Boundary conditions (all Neumann):

    Gamma_wound   : flux =  Q_tilde(t_tilde) - L_w * (p - p_pond)_+
                    [inward exudate source, capped by a backflow ("spillway")
                    condition: the wound face cannot take up more than the exudate
                    supply, and a flooded contact face leaks the surplus back out
                    of the dressing -- strike-through / pooling]
    Gamma_healthy : flux =  0                   [impermeable healthy skin]
    Gamma_top     : flux =  h_tilde*(S - S_eq)  [Robin evaporation]
    Gamma_sides   : flux =  0                   [sealed dressing edges]

The dressing is a stack of horizontal layers, each with its own anisotropy; see
``Layer``, ``single_layer`` and ``TRILAYER``. A single homogeneous layer is the
default -- the layer stack is a design choice, not a modelling constraint, and
one layer is the right starting point for parameter studies.

Usage:
    problem = WoundDressingProblem(nd)                     # homogeneous dressing
    problem = WoundDressingProblem(nd, layers=TRILAYER)    # layered dressing
    problem = WoundDressingProblem.from_dimensional(p)

    solver  = WoundDressingSolver(problem, ap, output_path, T_tilde, t_star)
    diag    = solver.run()          # returns DressingDiagnostics
    print(diag.finalise())          # the performance metrics

Outputs (performance metrics for dressing design) are collected by
``DressingDiagnostics`` -- see ``diagnostics.py``.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dolfinx import fem, io, log, mesh
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, create_matrix, create_vector
from mpi4py import MPI
from numpy.typing import NDArray
from petsc4py import PETSc
from scipy.optimize import brentq
from ufl import (
    Measure,
    SpatialCoordinate,
    TestFunction,
    TrialFunction,
    as_vector,
    conditional,
    derivative,
    dx,
    exp,
    grad,
    gt,
    inner,
    lt,
    sqrt,
)

from .diagnostics import DressingDiagnostics
from .parameters import ConstitutiveModel, get_char_scales, get_default_physical_params, get_nondim_params

# Facet tag constants
TAG_WOUND = 1
TAG_HEALTHY = 2
TAG_TOP = 3
# Sides are untagged — zero flux by default (homogeneous Neumann)


@dataclass(frozen=True)
class Layer:
    """A horizontal layer of the dressing.

    Attributes:
        z_top: nondimensional height of the layer's upper surface (0 < z_top <= 1).
        anisotropy: ratio k_lateral / k_vertical of the layer's permeability tensor.
            ``< 1`` channels fluid vertically (wicking); ``> 1`` spreads fluid
            laterally (distribution / low-profile storage).
    """

    z_top: float
    anisotropy: float


def single_layer(nd: dict[str, float]) -> list[Layer]:
    """A homogeneous dressing whose anisotropy comes from the physical parameters."""
    return [Layer(1.0, nd["anisotropy"])]


# The original three-layer design: a resistive contact layer, a vertical-wicking
# transfer layer, and a lateral-spreading superstrate.
TRILAYER = [Layer(0.1, 0.1), Layer(0.5, 0.05), Layer(1.0, 10.0)]


def _softplus(x, eps: float):
    """Smoothed positive part x_+ ~ max(x, 0), with transition width ``eps``.

    Uses the hyperbolic-regularisation 0.5*(x + sqrt(x^2 + eps^2)), which is
    C-infinity in x (so Newton converges cleanly across the flooding threshold)
    and cannot overflow, unlike a logistic/``ln(1+exp(.))`` softplus.
    ``x_+ -> max(x, 0)`` as ``eps -> 0``, recovering the hard free-boundary limit.
    """
    return 0.5 * (x + sqrt(x * x + eps * eps))


class WoundDressingProblem:
    def __init__(
        self,
        nd: dict[str, float],
        nx: int = 40,
        ny: int = 40,
        nz: int = 6,
        layers: list[Layer] | None = None,
        dimension: int = 3,
        constitutive_model: ConstitutiveModel = "smooth_exponential",
    ):
        if dimension not in (2, 3):
            raise ValueError("dimension must be 2 or 3")
        if constitutive_model not in ("van_genuchten_mualem", "exponential", "smooth_exponential"):
            raise ValueError(f"Unknown constitutive model: {constitutive_model}")
        if constitutive_model in ("exponential", "smooth_exponential"):
            for name in ("p0_tilde", "kr_exponent"):
                if name not in nd or not np.isfinite(nd[name]) or nd[name] <= 0.0:
                    raise ValueError(f"Exponential model requires finite positive {name}")
            if "S_init" not in nd or not np.isfinite(nd["S_init"]) or not 0.0 < nd["S_init"] <= 1.0:
                raise ValueError("Exponential model requires 0 < S_init <= 1")
        elif "n_vG" not in nd or "S_wr" not in nd:
            raise ValueError("van Genuchten model requires n_vG and S_wr")
        self.nd = nd
        self.constitutive_model = constitutive_model
        self.dimension = dimension
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.rank

        # Default: one homogeneous layer (see module docstring).
        self.layers = single_layer(nd) if layers is None else list(layers)

        # Facet tags, exposed so that the diagnostics module can reuse them.
        self.TAG_WOUND = TAG_WOUND
        self.TAG_HEALTHY = TAG_HEALTHY
        self.TAG_TOP = TAG_TOP

        self._build_mesh(nx, ny, nz)
        self._build_function_spaces()
        self._tag_boundaries()
        self._tag_cells()
        self._set_initial_condition()
        self._build_weak_form()

    @classmethod
    def from_dimensional(
        cls,
        p: dict[str, float],
        nx: int = 40,
        ny: int = 40,
        nz: int = 6,
        layers: list[Layer] | None = None,
        dimension: int = 3,
        constitutive_model: ConstitutiveModel = "smooth_exponential",
    ) -> "WoundDressingProblem":
        s = get_char_scales(p)
        nd = get_nondim_params(p, s, constitutive_model=constitutive_model)
        return cls(nd, nx, ny, nz, layers=layers, dimension=dimension, constitutive_model=constitutive_model)

    def _build_mesh(self, nx: int, ny: int, nz: int) -> None:
        nd = self.nd
        if self.dimension == 2:
            self.domain = mesh.create_rectangle(
                self.comm,
                [np.array([0.0, 0.0]), np.array([nd["L_tilde"], 1.0])],
                [nx, nz],
                mesh.CellType.triangle,
            )
        else:
            self.domain = mesh.create_box(
                self.comm,
                [np.array([0.0, 0.0, 0.0]), np.array([nd["L_tilde"], nd["W_tilde"], 1.0])],
                [nx, ny, nz],
                mesh.CellType.tetrahedron,
            )

    def _build_function_spaces(self) -> None:
        self.V = fem.functionspace(self.domain, ("Lagrange", 1))
        self.p = fem.Function(self.V, name="Pressure")  # current timestep
        self.p_dot = fem.Function(self.V, name="PressureDot")
        self.dp = TrialFunction(self.V)
        self.S_out = fem.Function(self.V, name="Saturation")
        self.v = TestFunction(self.V)
        self.alpha_const = fem.Constant(self.domain, PETSc.ScalarType(1.0))

        self.V_DG0 = fem.functionspace(self.domain, ("DG", 0))  # piecewise constant permeability
        self.anisotropy_field = fem.Function(self.V_DG0, name="anisotropy")

    def _tag_boundaries(self) -> None:
        nd = self.nd
        EPS = 1e-10
        fdim = self.domain.topology.dim - 1
        vertical_axis = self.dimension - 1
        self.domain.topology.create_connectivity(fdim, self.domain.topology.dim)

        # Get bounds of wounded area
        lw = nd["lw_tilde"]
        Lx = nd["L_tilde"]
        Ly = nd["W_tilde"]
        xmin = (Lx - lw) / 2
        xmax = (Lx + lw) / 2
        ymin = (Ly - lw) / 2
        ymax = (Ly + lw) / 2

        def bottom(x: NDArray[np.float64]) -> NDArray[np.bool_]:
            """The whole skin-facing bottom surface."""
            return np.isclose(x[vertical_axis], 0.0, atol=EPS)

        def top_surface(x: NDArray[np.float64]) -> NDArray[np.bool_]:
            """The top of the box is the dressing surface."""
            return np.isclose(x[vertical_axis], 1.0, atol=EPS)

        fi_top = mesh.locate_entities_boundary(self.domain, fdim, top_surface)

        # Split the bottom face into wound / healthy by FACET CENTROID. Testing whether
        # all three vertices lie inside the wound square (the obvious formulation) drops
        # every facet that straddles the wound edge: such a facet fails the wound test
        # and also fails a vertexwise "outside the wound" test, so it ends up untagged and
        # silently gets the default zero-flux condition -- losing part of both the exudate
        # inlet and the impermeable-skin boundary. Partitioning on the centroid instead
        # assigns each bottom facet exactly one tag, so wound + healthy is the whole face.
        fi_bottom = mesh.locate_entities_boundary(self.domain, fdim, bottom)
        mid = mesh.compute_midpoints(self.domain, fdim, fi_bottom)
        in_wound = (
            (mid[:, 0] >= xmin - EPS)
            & (mid[:, 0] <= xmax + EPS)
        )
        if self.dimension == 3:
            in_wound &= (mid[:, 1] >= ymin - EPS) & (mid[:, 1] <= ymax + EPS)
        fi_wound = fi_bottom[in_wound]
        fi_healthy = fi_bottom[~in_wound]

        all_indices = np.concatenate([fi_wound, fi_healthy, fi_top])
        all_tags = np.concatenate(
            [
                np.full(len(fi_wound), TAG_WOUND, dtype=np.int32),
                np.full(len(fi_healthy), TAG_HEALTHY, dtype=np.int32),
                np.full(len(fi_top), TAG_TOP, dtype=np.int32),
            ]
        )

        sort_idx = np.argsort(all_indices)
        self.facet_tags = mesh.meshtags(self.domain, fdim, all_indices[sort_idx], all_tags[sort_idx])

        self.ds = Measure("ds", domain=self.domain, subdomain_data=self.facet_tags)

    def _tag_cells(self) -> None:
        """Assign each layer's anisotropy to the cells it contains."""
        tdim = self.domain.topology.dim
        # A DG0 function carries a DoF for every *owned and ghost* cell, since a rank
        # integrating a form over its own cells also needs the coefficient value on
        # the ghost layer of its partition. Restricting to ``size_local`` would
        # silently truncate the array (and in parallel give a length mismatch).
        im = self.domain.topology.index_map(tdim)
        num_cells = im.size_local + im.num_ghosts
        midpoints = mesh.compute_midpoints(self.domain, tdim, np.arange(num_cells, dtype=np.int32))
        z_cells = midpoints[:, self.dimension - 1]

        anisotropy = np.zeros(num_cells)
        z_lower = 0.0
        self.layer_bounds: list[tuple[float, float, float]] = []
        for layer in self.layers:
            mask = (z_cells > z_lower - 1e-10) & (z_cells <= layer.z_top + 1e-10)
            anisotropy[mask] = layer.anisotropy
            self.layer_bounds.append((z_lower, layer.z_top, layer.anisotropy))
            z_lower = layer.z_top

        if np.any(anisotropy == 0.0):
            raise ValueError("The layer stack must cover the full thickness 0 < z <= 1.")

        # Because DG0 DoFs map 1:1 with cell indices (owned then ghost), we can assign directly:
        self.anisotropy_field.x.array[:] = anisotropy

    def _set_initial_condition(self) -> None:
        if self.constitutive_model == "exponential":
            p_init = self.nd["p0_tilde"] * np.log(self.nd["S_init"])
        elif self.constitutive_model == "smooth_exponential":
            suction = -np.log(self.nd["S_init"])
            x = brentq(lambda value: value**3 / (1.0 + value**2) - suction, 0.0, suction + 1.0)
            p_init = -self.nd["p0_tilde"] * x
        else:
            S_init = self.nd.get("S_init", self.nd["S_wr"] + 0.01)
            n = self.nd["n_vG"]
            m = 1.0 - 1.0 / n
            Se_init = (S_init - self.nd["S_wr"]) / (1 - self.nd["S_wr"])
            p_init = -((Se_init ** (-1.0 / m) - 1.0) ** (1.0 / n))
        self.p.x.array[:] = p_init

    def _build_weak_form(self) -> None:
        nd = self.nd
        p, p_dot, v = self.p, self.p_dot, self.v
        S_s = nd.get("S_s", 0.0)  # specific storage: keeps dS/dt capacity > 0 when flooded
        # Lower bound on capillary-pressure magnitude (see S_vG / k_r). Must be > 0.
        p_floor = 1e-6

        self.Q_w = fem.Constant(self.domain, PETSc.ScalarType(nd["Q0_tilde"]))
        h_tilde = fem.Constant(self.domain, PETSc.ScalarType(nd["h_tilde"]))
        S_eq = fem.Constant(self.domain, PETSc.ScalarType(nd["S_eq"]))
        Bo = nd["Bo"]
        anisotropy_field = self.anisotropy_field
        coordinates = SpatialCoordinate(self.domain)
        z_coord = coordinates[self.dimension - 1]

        # Backflow ("spillway") parameters. L_w is an interface leakage conductance:
        # L_w -> inf sharpens the cap into a hard free-boundary (variational
        # inequality) condition p <= p_pond on the wound face; the default keeps a
        # moderate value so that Newton stays smooth.
        self.L_w = fem.Constant(self.domain, PETSc.ScalarType(nd["L_backflow_tilde"]))
        self.p_pond = fem.Constant(self.domain, PETSc.ScalarType(nd["p_pond_tilde"]))
        self.eps_backflow = nd["eps_backflow"]

        def S_vG(p_expr):
            n_vG = nd["n_vG"]
            m_vG = 1.0 - 1.0 / n_vG
            S_wr = nd["S_wr"]
            # Capillary pressure magnitude. Floored at a small POSITIVE value rather
            # than 0 so that the fractional-power derivatives that Newton needs stay
            # finite: d2S/dp2 ~ p_mag**(n_vG-2) with n_vG-2 < 0, so p_mag = 0 gives
            # inf and the chain rule then produces inf * 0 = NaN in the Jacobian.
            # The backflow condition pins p ~ p_pond (= 0) exactly on that point, so
            # this floor is what makes the flooded regime solvable at all. The floor
            # is tiny relative to the pressure scale and does not distort the curve.
            p_mag = conditional(lt(p_expr, 0.0), -p_expr, p_floor)
            Se = (1.0 + p_mag**n_vG) ** (-m_vG)
            return S_wr + (1.0 - S_wr) * Se

        def k_r_vG(p_expr):
            """Calculates relative permeability."""
            n_vG = nd["n_vG"]
            m_vG = 1.0 - 1.0 / n_vG
            p_mag = conditional(lt(p_expr, 0.0), -p_expr, p_floor)
            Se_raw = (1.0 + p_mag**n_vG) ** (-m_vG)
            eps = 1e-4
            Se = conditional(lt(Se_raw, eps), eps, conditional(gt(Se_raw, 1.0 - eps), 1.0 - eps, Se_raw))
            return sqrt(Se) * (1.0 - (1.0 - Se ** (1.0 / m_vG)) ** m_vG) ** 2

        if self.constitutive_model == "smooth_exponential":
            def smooth_suction(p_expr):
                x = conditional(lt(p_expr, 0.0), -p_expr / nd["p0_tilde"], 0.0)
                return x**3 / (1.0 + x**2)

            def S_law(p_expr):
                return exp(-smooth_suction(p_expr))

            def k_r(p_expr):
                return exp(-nd["kr_exponent"] * smooth_suction(p_expr))
        elif self.constitutive_model == "exponential":
            def S_law(p_expr):
                return exp(conditional(lt(p_expr, 0.0), p_expr, 0.0) / nd["p0_tilde"])

            def k_r(p_expr):
                return exp(nd["kr_exponent"] * conditional(lt(p_expr, 0.0), p_expr, 0.0) / nd["p0_tilde"])
        else:
            S_law = S_vG
            k_r = k_r_vG

        def darcy_flux(p_expr):
            """
            Nondimensional Darcy flux vector (Pressure-Based).
            u_tilde = K_tilde * k_r(p) * grad(p + Bo * z_tilde)
            K_tilde is diagonal (anisotropy, anisotropy, 1)
            """
            head = p_expr + Bo * z_coord
            g_h = grad(head)
            kr = k_r(p_expr)

            if self.dimension == 2:
                return kr * as_vector([anisotropy_field * g_h[0], g_h[1]])
            return kr * as_vector([anisotropy_field * g_h[0], anisotropy_field * g_h[1], g_h[2]])

        # --- Boundary fluxes -------------------------------------------------
        S = S_law(p)
        evap = conditional(gt(S, S_eq), h_tilde * (S - S_eq), 0.0)

        # Outward flux density through the wound face when the contact face floods.
        q_back = self.L_w * _softplus(p - self.p_pond, self.eps_backflow)

        # --- Weak form -------------------------------------------------------
        # dS/dt_tilde - div(u_tilde) = 0
        # With a specific-storage term the conserved water content is
        # theta = S(p) + S_s * p, so dtheta/dt = dS/dp * dp/dt + S_s * dp/dt.
        # S_s keeps the lumped capacity nonzero in flooded regions. Without it,
        # those rows become algebraic and the full system may be harder to solve.
        #
        # Integration by parts and backward Euler in time gives:
        # (1/dt)*(S - S_n)*v dx + u_tilde . grad(v) dx - BC terms = 0
        #
        # BC terms are all Neumann conditions:
        # Wound: u . n = Q_tilde - q_back -> -(Q_w - q_back) * v * ds(wound)
        # Top:   u . n = h_tilde*(S-S_eq) -> -evap * v * ds(top)
        # Healthy and sides: u . n = 0    -> no contribution

        dS_dt = derivative(S, p, p_dot) + S_s * p_dot

        ds_c = self.ds(metadata={"quadrature_degree": 4})
        # The default van Genuchten-Mualem k_r can span many decades across a front;
        # use the existing nodal quadrature for all constitutive models.
        dx_lumped = dx(metadata={"quadrature_rule": "vertex"})

        self.S_ufl = S
        self.kr_ufl = k_r(p)
        self.evap_ufl = evap
        self.q_back_ufl = q_back
        self.flux_ufl = darcy_flux(p)
        # Conserved water content (saturation + elastic storage), used by the mass
        # balance so that "stored" is measured on the same footing as the fluxes.
        self.theta_ufl = S + S_s * p

        self.S_expr = fem.Expression(S, self.V.element.interpolation_points)
        self.q_back_expr = fem.Expression(q_back, self.V.element.interpolation_points)
        self.flux_expr = fem.Expression(self.flux_ufl, self.V_DG0.element.interpolation_points)

        self.F = (
            dS_dt * v * dx_lumped
            + inner(self.flux_ufl, grad(v)) * dx_lumped
            - self.Q_w * v * ds_c(TAG_WOUND)
            + q_back * v * ds_c(TAG_WOUND)
            + evap * v * ds_c(TAG_TOP)
        )
        self.J = derivative(self.F, p, self.dp) + self.alpha_const * derivative(self.F, p_dot, self.dp)
        self.F_compiled = fem.form(self.F)
        self.J_compiled = fem.form(self.J)
        self.bcs: list[fem.DirichletBC] = []

    def update_flux(self, t_tilde: float) -> None:
        """
        Update the time-dependent wound flux Q_tilde(t_tilde)
        Exponential decay from Q0_tilde to Q_inf_tilde with timescale tau_tilde.
        """
        nd = self.nd
        Q = (nd["Q0_tilde"] - nd["Q_inf_tilde"]) * np.exp(-t_tilde / nd["tau_tilde"]) + nd["Q_inf_tilde"]
        self.Q_w.value = Q

    def diagnostics(self, physical_params: dict[str, float] | None = None) -> DressingDiagnostics:
        """Build a metrics accumulator for this problem."""
        p = physical_params or get_default_physical_params()
        return DressingDiagnostics(
            self,
            scales=get_char_scales(p),
            phi=p["phi"],
            rho=p["rho"],
        )


class _DressingTSContext:
    def __init__(self, problem: WoundDressingProblem):
        self.problem = problem

    def evalIFunction(self, ts, t, U, U_dot, F_vec):
        U.copy(self.problem.p.x.petsc_vec)
        U_dot.copy(self.problem.p_dot.x.petsc_vec)
        self.problem.p.x.scatter_forward()
        self.problem.p_dot.x.scatter_forward()
        self.problem.update_flux(t)

        with F_vec.localForm() as loc:
            loc.set(0.0)

        assemble_vector(F_vec, self.problem.F_compiled)
        F_vec.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)

    def evalIJacobian(self, ts, t, U, U_dot, shift, J_mat, P_mat):
        self.problem.alpha_const.value = shift
        J_mat.zeroEntries()

        assemble_matrix(J_mat, self.problem.J_compiled, bcs=self.problem.bcs)
        J_mat.assemble()


class WoundDressingSolver:
    def __init__(
        self,
        problem: WoundDressingProblem,
        ap: dict[str, float],
        output_path: Path | None,
        T_tilde: float,
        t_star: float,  # time scale
        verb: int = 0,
        collect_diagnostics: bool = True,
        physical_params: dict[str, float] | None = None,
    ):
        self.problem = problem
        self.ap = ap
        self.output_path = output_path
        self.T_tilde = T_tilde
        self.t_star = t_star
        self.verb = verb
        self.collect_diagnostics = collect_diagnostics
        self.physical_params = physical_params
        self.diagnostics: DressingDiagnostics | None = None
        self.n_timesteps = 0
        self.n_ksp_iterations_total = 0
        self.n_snes_iterations_total = 0
        self.final_time = 0.0
        self.converged_reason = 0
        self.effective_solver: dict[str, str] = {}

        if problem.rank != 0:
            log.set_log_level(log.LogLevel.WARNING)

    def run(self) -> DressingDiagnostics | None:
        """Run the adaptive time loop, write VTX output, and collect the performance metrics."""
        prob = self.problem
        rank = prob.rank
        verb = self.verb

        diag = prob.diagnostics(self.physical_params) if self.collect_diagnostics else None
        self.diagnostics = diag
        appctx = _DressingTSContext(prob)

        F_vec = create_vector(prob.V)
        J_mat = create_matrix(prob.J_compiled)

        ts = PETSc.TS().create(prob.comm)
        ts.setProblemType(PETSc.TS.ProblemType.NONLINEAR)
        ts.setEquationType(PETSc.TS.EquationType.IMPLICIT)
        ts.setIFunction(appctx.evalIFunction, F_vec)
        ts.setIJacobian(appctx.evalIJacobian, J_mat)

        snes = ts.getSNES()
        # Newton tolerances are read from the adaptive-params dict so they can be
        # loosened for the stiff near-flooded states (tight atol forces Newton to
        # overshoot into overflowed iterates once the dressing floods).
        snes.setTolerances(
            atol=self.ap.get("snes_atol", 1e-6),
            rtol=self.ap.get("snes_rtol", 1e-5),
            stol=self.ap.get("snes_stol", 1e-8),
            max_it=self.ap.get("snes_max_it", 15),
        )
        petsc_options = PETSc.Options()
        defaults = {
            "ksp_type": "fgmres",
            "pc_type": "jacobi",
            "ts_type": "bdf",
            "ts_bdf_order": 2,
            "ts_adapt_type": "basic",
            "ts_adapt_dt_min": self.ap["dt_min"],
            "ts_adapt_dt_max": self.ap["dt_max"],
        }
        for name, value in defaults.items():
            if not petsc_options.hasName(name):
                petsc_options.setValue(name, value)
        if petsc_options.getString("ksp_type") in ("gmres", "fgmres"):
            if not petsc_options.hasName("ksp_gmres_restart"):
                petsc_options.setValue("ksp_gmres_restart", 60)
        if petsc_options.getString("pc_type") == "jacobi":
            if not petsc_options.hasName("pc_jacobi_type"):
                petsc_options.setValue("pc_jacobi_type", "diagonal")
        ts.setTimeStep(self.ap["initial_dt"])
        ts.setMaxSNESFailures(-1)
        ts.setMaxTime(self.T_tilde)
        ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)

        if verb == 1:
            petsc_options.setValue("-ts_monitor", None)
            petsc_options.setValue("-snes_monitor", None)
            petsc_options.setValue("-snes_converged_reason", None)
            petsc_options.setValue("-ts_view", None)

        ts.setFromOptions()
        ksp = snes.getKSP()
        self.effective_solver = {
            "ts_type": ts.getType(),
            "ksp_type": ksp.getType(),
            "pc_type": ksp.getPC().getType(),
        }

        local_num_cells = prob.domain.topology.index_map(prob.domain.topology.dim).size_global
        local_num_vertices = prob.domain.topology.index_map(0).size_global

        if rank == 0:
            print("=========================================")
            print("Mesh Topography Metrics:")
            print(f"  Total Elements: {local_num_cells:,}")
            print(f"  Total Nodes: {local_num_vertices:,}")
            layer_desc = ", ".join(f"z<={lay.z_top:g} a={lay.anisotropy:g}" for lay in prob.layers)
            print(f"  Layers: {len(prob.layers)} -> {layer_desc}")
            print("=========================================")

        writer = (
            io.VTXWriter(prob.comm, self.output_path, [prob.S_out], engine="BP5")
            if self.output_path is not None
            else nullcontext()
        )
        with writer as vtx:
            if vtx is not None:
                prob.S_out.interpolate(prob.S_expr)
                vtx.write(0.0)
            if diag is not None:
                diag.record(0.0)

            if rank == 0 and verb == 1:
                print(f"Starting simulation: T_tilde={self.T_tilde:.4e}", flush=True)

            def monitor(ts, step, t, U):
                U.copy(prob.p.x.petsc_vec)
                prob.p.x.scatter_forward()
                is_final = t >= self.T_tilde - 1e-12
                if step % self.ap["write_every"] == 0 or is_final:
                    if vtx is not None:
                        prob.S_out.interpolate(prob.S_expr)
                        vtx.write(t * self.t_star)
                    if diag is not None:
                        diag.record(t)

                if rank == 0 and step % 50 == 0:
                    pct = 100 * t / self.T_tilde
                    print(f"[{pct:6.2f}%] step={step} t={t:.4e} dt={ts.getTimeStep():.2e}", flush=True)

            ts.setMonitor(monitor)
            ts.solve(prob.p.x.petsc_vec)
            self.n_timesteps = ts.getStepNumber()
            self.n_ksp_iterations_total = ts.getKSPIterations()
            self.n_snes_iterations_total = ts.getSNESIterations()
            self.final_time = ts.getTime()
            self.converged_reason = int(ts.getConvergedReason())

        if rank == 0 and diag is not None:
            diag.summarise()

        return diag
