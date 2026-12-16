"""
Performance metrics ("model outputs") for a wound dressing simulation.
=======================================================================

The dressing model exists so that a clinician/engineer can *choose material
parameters*, therefore a run must return more than a saturation field: it must
return numbers that say whether a dressing performed well over its wear time.

Everything here is a post-hoc functional of the pressure solution, evaluated at
every recorded time so that both instantaneous rates and cumulative
(time-integrated) doses are available.

For 2D cross-sections, integrated amounts are reported per metre of omitted
out-of-plane depth (keys end in ``_uL_per_m_depth``); rates use
``_uL_per_m_depth_per_h``, and the periwound wet measure is a length in cm.
These are not totals for a dressing of any assumed width. Dimensionless metrics
and MVT retain the same meaning in 2D and 3D.

--------------------------------------------------------------------------
Exudate handling
--------------------------------------------------------------------------
``exudate_supplied_uL``    total volume the wound produced
``exudate_absorbed_uL``    total volume that entered the dressing
``backflow_total_uL``      total volume that left the dressing again through the
                           wound face (strike-through / pooling)
``backflow_fraction``      backflow_total / exudate_supplied        [-]
``backflow_peak_uL_h``     largest instantaneous backflow rate      [µL/h]
``t_backflow_onset_h``     first time backflow starts               [h]

--------------------------------------------------------------------------
Skin maceration / hydration (moisture balance at the skin interface)
--------------------------------------------------------------------------
``contact_sat_mean/min/max``    time mean and sampled extrema of mean wound-face saturation
``maceration_index``            mean over-hydration of healthy periwound skin
                                under the dressing,
                                (1/T) ∫ (S_healthy - S_mac)_+ dt   [S excess]
``desiccation_index``           mean under-hydration of the wound bed,
                                (1/T) ∫ (S_dry - S_contact)_+ dt   [same units]
``periwound_wet_area_cm2``      time-mean healthy skin area with S > S_mac
``periwound_wet_frac``          time-mean fraction of healthy skin with S > S_mac

A good dressing keeps the wound bed in the sweet spot S_dry < S < S_mac: too wet
and the periwound skin macerates, too dry and the bed desiccates (cell death,
adherent dressing, trauma on change). These two indices are the trade-off.

--------------------------------------------------------------------------
Outer surface / management
--------------------------------------------------------------------------
``top_sat_mean``           time mean of mean saturation at the dressing exterior
``top_wet_frac``           time mean of the fraction of exterior area with S > S_mac
``evaporated_uL``          total moisture lost through the top surface
``MVT_g_m2_day``           moisture vapour transmission rate, the standard
                           commercial specification
``retained_final_uL``      liquid held in the dressing at the end of wear
``sat_mean_final``         mean saturation (= fraction of pore volume filled)
``sat_max_final``          hottest spot: the most saturated point in the dressing
``sat_uniformity``         time mean of the spatial coefficient of variation of S,
                           std(S)/mean(S). ZERO means perfectly uniform; it grows
                           as a localised wet patch develops.

--------------------------------------------------------------------------
Validation
--------------------------------------------------------------------------
``balance_residual``       |stored_gain - (absorbed - evaporated)| / supplied.
                           Must be ~0, otherwise the metric set is meaningless.

--------------------------------------------------------------------------
Composite objective
--------------------------------------------------------------------------
``score()`` folds the raw metrics into a single dimensionless number to
*minimise*. The weights are an explicit design decision (a multi-criteria
optimisation would return the Pareto front instead of collapsing it), so they are
returned alongside the value and can be sampled in a sensitivity study.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import ufl
from dolfinx import fem
from mpi4py import MPI
from ufl import conditional, gt, lt

if TYPE_CHECKING:  # pragma: no cover
    from .model import WoundDressingProblem

# Thresholds for the "too wet / too dry" classification of the skin-facing surfaces.
# These are clinical judgement calls, not model constants, hence arguments rather
# than values buried in the physics.
S_MAC_DEFAULT = 0.90  # contact saturation above which skin macerates
S_DRY_DEFAULT = 0.40  # wound-bed saturation below which the bed desiccates

# Defaults for the composite objective: all four failure modes matter about equally.
DEFAULT_WEIGHTS = {
    "backflow": 1.0,
    "maceration": 1.0,
    "desiccation": 1.0,
    "top_wet": 1.0,
}

_SECONDS_PER_HOUR = 3600.0
_HOURS_PER_DAY = 24.0


@dataclass
class DressingDiagnostics:
    """Accumulates dressing performance metrics during a time integration.

    Args:
        problem: the constructed :class:`WoundDressingProblem` whose forms are reused.
        scales: dimensional scales, i.e. ``get_char_scales(p)``, plus ``"H"``.
        phi: porosity [-], to turn a pore volume into a liquid volume.
        rho: fluid density [kg/m^3], for the MVT.
        S_mac: contact saturation above which skin macerates.
        S_dry: wound-bed contact saturation below which the bed desiccates.
    """

    problem: "WoundDressingProblem"
    scales: dict[str, float]
    phi: float = 0.85
    rho: float = 1000.0
    S_mac: float = S_MAC_DEFAULT
    S_dry: float = S_DRY_DEFAULT

    # recorded time series (nondimensional time, nondimensional rates)
    time_nd: list[float] = field(default_factory=list)
    backflow_rate: list[float] = field(default_factory=list)
    absorbed_rate: list[float] = field(default_factory=list)
    supplied_rate: list[float] = field(default_factory=list)
    evap_rate: list[float] = field(default_factory=list)
    contact_sat: list[float] = field(default_factory=list)
    periwound_sat: list[float] = field(default_factory=list)
    top_sat: list[float] = field(default_factory=list)
    stored_sat: list[float] = field(default_factory=list)
    stored_sat_plain: list[float] = field(default_factory=list)
    stored_theta: list[float] = field(default_factory=list)
    sat_std: list[float] = field(default_factory=list)
    sat_max: list[float] = field(default_factory=list)
    periwound_wet_frac: list[float] = field(default_factory=list)
    top_wet_frac: list[float] = field(default_factory=list)
    maceration_rate: list[float] = field(default_factory=list)
    desiccation_rate: list[float] = field(default_factory=list)

    _finalised: dict[str, float] | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ setup
    def __post_init__(self) -> None:
        prob = self.problem
        self.comm = prob.comm

        # Constant integrands carry no argument to infer the mesh from, so bind the
        # volume measure to the domain explicitly. Use the SAME vertex-lumped rule as
        # the solver's mass matrix so the discrete balance can close exactly.
        dx = ufl.dx(domain=prob.domain)
        dx_lumped = ufl.dx(domain=prob.domain, metadata={"quadrature_rule": "vertex"})
        S = prob.S_ufl
        theta = prob.theta_ufl  # conserved water content S + S_s*p
        q_back = prob.q_back_ufl
        evap = prob.evap_ufl
        ds_tag = prob.ds

        self._forms = {
            "backflow": fem.form(q_back * ds_tag(prob.TAG_WOUND)),
            "absorbed": fem.form((prob.Q_w - q_back) * ds_tag(prob.TAG_WOUND)),
            "evap": fem.form(evap * ds_tag(prob.TAG_TOP)),
            "S_wound": fem.form(S * ds_tag(prob.TAG_WOUND)),
            "S_healthy": fem.form(S * ds_tag(prob.TAG_HEALTHY)),
            "S_top": fem.form(S * ds_tag(prob.TAG_TOP)),
            "S_domain": fem.form(S * dx_lumped),
            "theta_domain": fem.form(theta * dx_lumped),
            # The variance needs <S> and <S^2> from the SAME quadrature rule. ``S_domain``
            # is deliberately vertex-lumped (it is what makes ``stored_gain_uL`` close
            # against the solver's lumped mass matrix), so pairing it with ``S2_domain``
            # computed on ``dx`` makes <S^2> - <S>^2 go NEGATIVE -- the two means differ by
            # O(h^2) -- and the max(..., 0) clamp then silently reports zero spread for a
            # field that is anything but uniform. Hence a second, plain-rule mean used
            # only by ``sat_std``.
            "S_domain_plain": fem.form(S * dx),
            "S2_domain": fem.form(S * S * dx),
            "wet_healthy": fem.form(conditional(gt(S, self.S_mac), 1.0, 0.0) * ds_tag(prob.TAG_HEALTHY)),
            "wet_top": fem.form(conditional(gt(S, self.S_mac), 1.0, 0.0) * ds_tag(prob.TAG_TOP)),
            "over_mac": fem.form(conditional(gt(S, self.S_mac), S - self.S_mac, 0.0) * ds_tag(prob.TAG_HEALTHY)),
            "under_dry": fem.form(conditional(lt(S, self.S_dry), self.S_dry - S, 0.0) * ds_tag(prob.TAG_WOUND)),
        }
        # These are the DENOMINATORS of the area/volume averages below, and the
        # multiplicand of ``supplied_rate``. The numerators come from ``scal()``, which
        # allreduces, so the denominators must be global too -- otherwise every mean is
        # inflated by roughly the rank count and the wet fractions exceed 1.
        self._area = {
            name: self.comm.allreduce(fem.assemble_scalar(fem.form(1.0 * ds_tag(tag))), op=MPI.SUM)
            for name, tag in (
                ("wound", prob.TAG_WOUND),
                ("healthy", prob.TAG_HEALTHY),
                ("top", prob.TAG_TOP),
            )
        }
        self._volume = self.comm.allreduce(fem.assemble_scalar(fem.form(1.0 * dx)), op=MPI.SUM)

        # Nodal maximum of S (an area/volume average is not a "hot spot").
        self._S_field = fem.Function(prob.V)
        self._S_expr = fem.Expression(S, prob.V.element.interpolation_points)

        H = self.scales["H"]
        t_star = self.scales["t_star"]
        u_star = self.scales["u_star"]
        # In 2D, integrals are per unit out-of-plane depth: rates and stored amounts
        # are reported per metre of depth, and boundary measures are lengths.
        measure_power = prob.dimension - 1
        self._vol_uL = u_star * H**measure_power * t_star * 1e9
        self._time_h = t_star / _SECONDS_PER_HOUR
        # Dimensional rate measure per hour: volume in 3D, volume/depth in 2D.
        self._rate_uL_h = self._vol_uL / self._time_h
        self._amount_suffix = "_uL" if prob.dimension == 3 else "_uL_per_m_depth"
        self._rate_suffix = "_uL_h" if prob.dimension == 3 else "_uL_per_m_depth_per_h"
        self._wet_measure_key = "area_cm2" if prob.dimension == 3 else "length_cm"

        # Boundary measures are physical areas in 3D and physical lengths in 2D.
        self._area_m2 = {name: a * H**measure_power for name, a in self._area.items()}
        # Domain measures are physical volumes in 3D and cross-sectional areas in 2D.
        self._volume_m3 = self._volume * H**prob.dimension
        # Pore-liquid measure is µL in 3D and µL per metre of depth in 2D.
        self._pore_uL = self._volume_m3 * self.phi * 1e9

    # --------------------------------------------------------- per timestep
    def record(self, t_nd: float) -> None:
        """Evaluate every metric at the current state. Call after each accepted step."""
        prob = self.problem
        a_all = self.comm.allreduce

        def scal(name: str) -> float:
            return float(a_all(fem.assemble_scalar(self._forms[name]), op=MPI.SUM))

        self._S_field.interpolate(self._S_expr)
        self._S_field.x.scatter_forward()

        self.time_nd.append(t_nd)
        self.backflow_rate.append(scal("backflow"))
        self.absorbed_rate.append(scal("absorbed"))
        self.evap_rate.append(scal("evap"))
        self.supplied_rate.append(float(prob.Q_w.value) * self._area["wound"])
        self.contact_sat.append(scal("S_wound") / self._area["wound"])
        self.periwound_sat.append(scal("S_healthy") / self._area["healthy"])
        self.top_sat.append(scal("S_top") / self._area["top"])
        self.maceration_rate.append(scal("over_mac") / self._area["healthy"])
        self.desiccation_rate.append(scal("under_dry") / self._area["wound"])
        self.periwound_wet_frac.append(scal("wet_healthy") / self._area["healthy"])
        self.top_wet_frac.append(scal("wet_top") / self._area["top"])
        # Nodal maximum over the WHOLE dressing. ``x.array`` holds only this rank's
        # owned+ghost DoFs, so the local max is not the global hot spot; ghost DoFs
        # also make a plain max double-count shared nodes, hence allreduce.
        self.sat_max.append(float(self.comm.allreduce(np.max(self._S_field.x.array), op=MPI.MAX)))

        mean_S = scal("S_domain") / self._volume
        mean_S2 = scal("S2_domain") / self._volume
        self.stored_sat.append(mean_S)
        self.stored_theta.append(scal("theta_domain") / self._volume)
        # Variance from a matched pair of plain-rule moments, and its own mean for the
        # coefficient of variation -- see the note on ``S_domain_plain`` above.
        mean_S_plain = scal("S_domain_plain") / self._volume
        self.stored_sat_plain.append(mean_S_plain)
        self.sat_std.append(float(np.sqrt(max(mean_S2 - mean_S_plain**2, 0.0))))

    # --------------------------------------------------------- post-process
    def _integrate_h(self, rates: list[float]) -> float:
        """Integrate rate history to volume (3D) or volume per depth (2D)."""
        if len(rates) < 2:
            return 0.0
        return float(np.trapezoid(np.asarray(rates), np.asarray(self.time_nd))) * self._vol_uL

    def _integrate_dimless(self, rates: list[float]) -> float:
        """Cumulative nd-time integral of a per-area nd dose, expressed in hours."""
        if len(rates) < 2:
            return 0.0
        return float(np.trapezoid(np.asarray(rates), np.asarray(self.time_nd))) * self._time_h

    def _time_average(self, values: list[float] | np.ndarray) -> float:
        """Trapezoidal time average, or the latest value when no time has elapsed."""
        span = self.time_nd[-1] - self.time_nd[0]
        if span == 0.0:
            return float(values[-1])
        return float(np.trapezoid(values, self.time_nd) / span)

    def finalise(self) -> dict[str, float]:
        """Reduce the time series to the scalar metric set. Safe to call repeatedly."""
        if not self.time_nd:
            return {}

        t_h = np.asarray(self.time_nd) * self._time_h
        wear_h = float(t_h[-1] - t_h[0])
        bf_uL_h = np.asarray(self.backflow_rate) * self._rate_uL_h

        supplied = self._integrate_h(self.supplied_rate)
        absorbed = self._integrate_h(self.absorbed_rate)
        backflow = self._integrate_h(self.backflow_rate)
        evaporated = self._integrate_h(self.evap_rate)

        # Onset = first time the backflow rate crosses 1% of its own peak, but only
        # when backflow is actually significant (the smoothed spillway otherwise
        # leaves a negligible non-zero tail that would report a spurious t=0).
        peak = float(bf_uL_h.max()) if len(bf_uL_h) else 0.0
        onset_h = float("nan")
        significant = supplied > 0 and backflow / supplied > 1e-3
        if significant and peak > 0:
            wet = bf_uL_h > 0.01 * peak
            onset_h = float(t_h[np.argmax(wet)])

        periwound_wet_frac = self._time_average(self.periwound_wet_frac)
        metrics: dict[str, float] = {
            "wear_time_h": wear_h,
            # --- exudate handling
            f"exudate_supplied{self._amount_suffix}": supplied,
            f"exudate_absorbed{self._amount_suffix}": absorbed,
            f"backflow_total{self._amount_suffix}": backflow,
            "backflow_fraction": backflow / supplied if supplied > 0 else 0.0,
            f"backflow_peak{self._rate_suffix}": float(bf_uL_h.max()) if len(bf_uL_h) else 0.0,
            "t_backflow_onset_h": onset_h,
            # --- maceration / hydration
            "contact_sat_mean": self._time_average(self.contact_sat),
            "contact_sat_min": float(np.min(self.contact_sat)),
            "contact_sat_max": float(np.max(self.contact_sat)),
            "maceration_index": self._integrate_dimless(self.maceration_rate) / wear_h if wear_h > 0 else 0.0,
            "desiccation_index": self._integrate_dimless(self.desiccation_rate) / wear_h if wear_h > 0 else 0.0,
            "periwound_wet_frac": periwound_wet_frac,
            f"periwound_wet_{self._wet_measure_key}": (
                periwound_wet_frac * self._area_m2["healthy"] * 100 ** (self.problem.dimension - 1)
            ),
            # --- outer surface
            "top_sat_mean": self._time_average(self.top_sat),
            "top_wet_frac": self._time_average(self.top_wet_frac),
            f"evaporated{self._amount_suffix}": evaporated,
            "MVT_g_m2_day": self._mvt(evaporated, wear_h),
            # --- storage
            f"retained_final{self._amount_suffix}": self.stored_sat[-1] * self._pore_uL,
            "sat_mean_final": self.stored_sat[-1],
            "sat_max_final": self.sat_max[-1],
            "sat_uniformity": self._time_average(
                np.asarray(self.sat_std) / np.maximum(np.asarray(self.stored_sat_plain), 1e-12)
            ),
        }

        # --- validation: everything absorbed must be stored, evaporated, or spilled.
        # The conserved water content is theta = S + S_s*p (the PDE is d(theta)/dt =
        # -div u), so the storage change is measured on theta, not S.
        stored_gain = (self.stored_theta[-1] - self.stored_theta[0]) * self._pore_uL
        metrics[f"stored_gain{self._amount_suffix}"] = stored_gain
        metrics["balance_residual"] = abs(stored_gain - (absorbed - evaporated)) / supplied if supplied > 0 else 0.0

        self._finalised = metrics
        return metrics

    def _mvt(self, evaporated_uL: float, wear_h: float) -> float:
        """Moisture vapour transmission rate in g m^-2 day^-1."""
        if wear_h <= 0 or self._area_m2["top"] <= 0:
            return 0.0
        # In 2D both evaporated amount and top measure are per unit depth, which
        # cancels in the ratio just as volume and area do in 3D.
        mass_g = evaporated_uL * 1e-9 * self.rho * 1e3
        wear_days = wear_h / _HOURS_PER_DAY
        return mass_g / self._area_m2["top"] / wear_days

    # ------------------------------------------------------- composite score
    def score(self, weights: dict[str, float] | None = None) -> tuple[float, dict[str, float]]:
        """Weighted sum of the normalised failure modes. Lower is better.

        Each contribution is scaled to be O(1) when that failure mode is *total*,
        so the weights are directly comparable.
        """
        w = {**DEFAULT_WEIGHTS, **(weights or {})}
        m = self._finalised if self._finalised is not None else self.finalise()
        contributions = {
            "backflow": w["backflow"] * m["backflow_fraction"],
            "maceration": w["maceration"] * min(m["maceration_index"], 1.0),
            "desiccation": w["desiccation"] * min(m["desiccation_index"], 1.0),
            "top_wet": w["top_wet"] * m["top_wet_frac"],
        }
        return float(sum(contributions.values())), contributions

    # ------------------------------------------------------------- reporting
    def summarise(self) -> None:
        m = self.finalise()
        print("-------------- Dressing performance --------------")
        for key, value in m.items():
            if isinstance(value, float):
                print(f"  {key:>24s} = {value:12.5g}")
        s, parts = self.score()
        print("  " + "-" * 44)
        print("  composite score        = " + "        ".join(f"{k}={v:.3f}" for k, v in parts.items()))
        print(f"  {'TOTAL (lower=better)':>24s} = {s:12.5g}")
        print("--------------------------------------------------")

    def time_series(self) -> dict[str, list[float]]:
        """Return dimensional rates, per unit depth for a 2D problem."""
        t_h = list(np.asarray(self.time_nd) * self._time_h)
        uL_h = self._rate_uL_h
        rate_suffix = "uL_h" if self.problem.dimension == 3 else "uL_per_m_depth_per_h"
        return {
            "t_h": t_h,
            f"backflow_{rate_suffix}": [r * uL_h for r in self.backflow_rate],
            f"absorbed_{rate_suffix}": [r * uL_h for r in self.absorbed_rate],
            f"supplied_{rate_suffix}": [r * uL_h for r in self.supplied_rate],
            f"evap_{rate_suffix}": [r * uL_h for r in self.evap_rate],
            "contact_sat": self.contact_sat,
            "periwound_sat": self.periwound_sat,
            "top_sat": self.top_sat,
            "sat_mean": self.stored_sat,
            "sat_std": self.sat_std,
            "sat_max": self.sat_max,
            "periwound_wet_frac": self.periwound_wet_frac,
            "top_wet_frac": self.top_wet_frac,
        }

    def write(self, stem: str | Path) -> None:
        """Dump the metric set (JSON) and the time series (CSV) next to the VTX output."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        with open(stem.with_suffix(".json"), "w") as f:
            json.dump(self.finalise(), f, indent=2, default=_json_default)

        series = self.time_series()
        with open(stem.with_suffix(".csv"), "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(list(series))
            for row in zip(*series.values()):
                writer.writerow(list(row))


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")
