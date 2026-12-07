"""Charge-preserving two-site DMRG with measured convergence and resumable sweeps.

The solver consumes an MPS and MPO, never an ED matrix or enumerated basis.
Convergence means local sweep stability; it does not certify the global minimum
or recovery of disconnected components absent from a truncated initial state.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
from tenpy.algorithms.dmrg import TwoSiteDMRGEngine
from tenpy.models.lattice import TrivialLattice
from tenpy.models.model import MPOModel
from tenpy.networks.mps import MPS

from ..configurations import _integer
from ..constraints import VertexConstraints
from ..observables.mps import energy, gauss_squared, norm_squared, validate_state
from .dmrg_config import DMRGConfig
from .sites import LinkSiteSet


class ConstraintViolationError(RuntimeError):
    """An optimized state left its prescribed exact vertex-number sector."""


@dataclass(frozen=True)
class DMRGResult:
    psi: MPS
    initial_energy: float
    energy: float
    converged: bool
    stop_reason: str
    history: tuple[dict, ...]
    stage_reports: tuple[dict, ...]
    progress: dict


def _canonical_snapshot(psi: MPS, config: DMRGConfig) -> tuple[MPS, float]:
    snapshot = psi.copy()
    snapshot.canonical_form(renormalize=True, cutoff=0.0)
    split_error = 0.0
    if snapshot.grouped > 1:
        # No artificial chi cap inside an optimized supersite. Record any tiny
        # SVD loss from undoing the grouping, separately from the DMRG update.
        split_error = float(snapshot.group_split({"chi_max": None, "svd_min": config.svd_min,
                                                  "trunc_cut": config.trunc_cut}).eps)
        snapshot.canonical_form(renormalize=True, cutoff=0.0)
    snapshot.norm = 1.0
    return snapshot, split_error


def _diagnostics(psi, mpo, sites, constraints, config):
    validate_state(psi, sites)
    if not np.array_equal(psi.get_total_charge(only_physical_legs=True), sites.target_charge(constraints)):
        raise ConstraintViolationError("DMRG state has the wrong total vertex charge")
    gauss = gauss_squared(psi, sites, constraints)
    maximum = float(np.max(np.abs(gauss))) if len(gauss) else 0.
    if maximum > config.gauss_tolerance:
        raise ConstraintViolationError(f"max |<G_x²>|={maximum:g} exceeds {config.gauss_tolerance:g}")
    return {"energy": energy(psi, mpo), "norm_squared": norm_squared(psi),
            "gauss_error": float(np.mean(gauss)) if len(gauss) else 0.,
            "max_abs_gauss_error": maximum,
            "mean_entropy": float(np.mean(psi.entanglement_entropy())),
            "max_chi": int(max(psi.chi))}


def _stable(rows, config):
    n = config.convergence_sweeps
    if len(rows) < n + 1:
        return False
    recent = rows[-(n + 1):]
    # Require several actual optimization sweeps with the mixer switched off.
    if any(row["mixer_active"] for row in recent[-n:]):
        return False
    if any(row["max_truncation_error"] > config.truncation_tolerance for row in recent[-n:]):
        return False
    return all(abs(right["energy"] - left["energy"]) <=
               config.energy_tolerance * max(1., abs(right["energy"]))
               and abs(right["mean_entropy"] - left["mean_entropy"]) <= config.entropy_tolerance
               for left, right in zip(recent, recent[1:]))


def _options(config, chi, completed, length):
    mixer = {"density_matrix": "DensityMatrixMixer", "subspace_expansion": "SubspaceExpansion",
             "none": False}[config.mixer]
    if completed >= config.mixer_sweeps:
        mixer = False
    options = {"mixer": mixer,
            "mixer_params": {"amplitude": config.mixer_amplitude / config.mixer_decay ** completed,
                             "decay": config.mixer_decay,
                             "disable_after": max(1, config.mixer_sweeps - completed)},
            "trunc_params": {"chi_max": chi, "svd_min": config.svd_min, "trunc_cut": config.trunc_cut},
            "diag_method": config.diag_method, "N_sweeps_check": 1,
            "lanczos_params": {"N_min": 2, "N_max": config.lanczos_max_iterations,
                               "E_tol": config.lanczos_tolerance},
            "E_tol_to_trunc": None, "P_tol_to_trunc": None,
            # TrivialLattice is just an adapter for heterogeneous link sites;
            # its single unit cell is not a physical transverse cylinder ring.
            "max_N_sites_per_ring": length,
            # Coarse chi stages may intentionally discard substantial weight.
            # Our measured convergence test treats this as unconverged and lets
            # the next stage refine it instead of aborting the whole schedule.
            "max_trunc_err": 2.0}
    if config.diag_method == "ED_block":
        # Full local diagonalization never uses Lanczos controls. Passing them
        # anyway produces an unused-option warning in TeNPy 1.1.1.
        options.pop("lanczos_params")
    elif config.lanczos_probability_tolerance is not None:
        # This is TeNPy's native Ritz-residual/gap stopping control. Energy
        # stability alone can leave a sensitive near-degenerate vector unresolved.
        options["lanczos_params"]["P_tol"] = config.lanczos_probability_tolerance
    if config.diag_method != "ED_block" and config.lanczos_reorthogonalize:
        options["lanczos_params"]["reortho"] = True
    return options


class _MeasuredEngine(TwoSiteDMRGEngine):
    def __init__(self, *args, config, rows, observe, **kwargs):
        self.control = config
        self.measured_rows = rows
        self.observe = observe
        super().__init__(*args, **kwargs)
        # Account for this control even when a checkpoint callback interrupts
        # run() before TeNPy's final consistency check consumes the option.
        self.options.get("max_trunc_err", 2.0)

    def run_iteration(self):
        mixer_active = self.mixer is not None
        result = super().run_iteration()
        self.observe(self, mixer_active)
        return result

    def stopping_criterion(self, iteration_start_time):
        # TeNPy 1.1.1's stock bound uses >max_sweeps. Here max_sweeps is an
        # exact count, and convergence uses measured post-truncation energies.
        if self.sweeps >= self.control.max_sweeps:
            return True
        return self.sweeps >= self.control.min_sweeps and _stable(self.measured_rows, self.control)


def optimize_mps(
    psi: MPS, mpo, link_sites: LinkSiteSet, constraints: VertexConstraints,
    config: DMRGConfig | None = None, *, resume_progress: dict | None = None, on_checkpoint=None,
) -> DMRGResult:
    """Optimize a copy of psi through an increasing chi schedule.

    on_checkpoint receives a canonical snapshot and JSON-ready progress after
    each sweep and stage. It may persist them without serializing live engine
    environments. Resume rebuilds those environments and continues the stage's
    remaining sweeps, preserving the mixing schedule and measurement history.
    Exceptions from the callback propagate; the previous checkpoint stays usable.
    """
    config = config or DMRGConfig()
    constraints.validate_graph(link_sites.ordering.graph)
    validate_state(psi, link_sites)
    if psi.L < 2:
        raise ValueError("two-site DMRG requires at least two physical links")
    if psi.L <= config.group_size:
        raise ValueError("group_size must leave at least two supersites for two-site DMRG")
    if mpo.bc != "finite" or mpo.L != psi.L:
        raise ValueError("DMRG requires a matching finite MPO")
    for site, operator_site in zip(link_sites.sites, mpo.sites):
        site.leg.test_equal(operator_site.leg)
    current = psi.copy()
    initial = _diagnostics(current, mpo, link_sites, constraints, config)
    if resume_progress is None:
        history, reports, initial_energy = [], [], initial["energy"]
        start_stage, completed = 0, 0
    else:
        progress = deepcopy(resume_progress)
        if DMRGConfig.from_dict(progress["solver_config"]).to_dict() != config.to_dict():
            raise ValueError("resume DMRG configuration does not match the saved progress")
        history, reports, initial_energy = progress["history"], progress["stage_reports"], progress["initial_energy"]
        start_stage = _integer(progress["stage_index"], "stage_index")
        completed = _integer(progress["sweeps_in_stage"], "sweeps_in_stage")
        if (start_stage > len(config.chi_schedule) or len(reports) != start_stage
                or completed > config.max_sweeps or not isfinite(initial_energy)
                or (start_stage == len(config.chi_schedule) and completed != 0)):
            raise ValueError("invalid DMRG resume progress")
        if history and abs(history[-1]["energy"] - initial["energy"]) > 1.e-8 * max(1., abs(initial["energy"])):
            raise ValueError("resume energy history disagrees with the saved MPS")
    start = perf_counter()

    def progress_record(stage_index, sweeps):
        return {"solver_config": config.to_dict(), "stage_index": stage_index,
                "sweeps_in_stage": sweeps, "initial_energy": initial_energy,
                "history": deepcopy(history), "stage_reports": deepcopy(reports)}

    for index in range(start_stage, len(config.chi_schedule)):
        chi = config.chi_schedule[index]
        rows = [row for row in history if row["stage_index"] == index]
        if index != start_stage:
            completed = 0
        if len(rows) != completed or any(row["sweep"] != p + 1 for p, row in enumerate(rows)):
            raise ValueError("resume sweep history is incomplete or inconsistent")

        def observe(engine, mixer_active):
            snapshot, split_error = _canonical_snapshot(engine.psi, config)
            record = _diagnostics(snapshot, mpo, link_sites, constraints, config)
            previous = rows[-1]["energy"] if rows else initial["energy"]
            record.update(stage_index=index, sweep=int(engine.sweeps), chi_max=chi,
                          mixer_active=mixer_active, energy_change=record["energy"] - previous,
                          engine_energy=float(engine.sweep_stats["E"][-1]),
                          max_truncation_error=max(float(engine.sweep_stats["max_trunc_err"][-1]), split_error),
                          splitting_truncation_error=split_error, group_size=config.group_size,
                          max_group_bond_dimension=int(max(engine.psi.chi)),
                          elapsed_seconds_this_call=perf_counter() - start)
            rows.append(record)
            history.append(record)
            if on_checkpoint is not None:
                on_checkpoint(snapshot, progress_record(index, engine.sweeps))

        if completed < config.max_sweeps and not (completed >= config.min_sweeps and _stable(rows, config)):
            working, working_mpo = current, mpo
            if config.group_size > 1:
                working, working_mpo = current.copy(), mpo.copy()
                working.group_sites(config.group_size)
                working_mpo.group_sites(config.group_size, grouped_sites=working.sites)
            model = MPOModel(TrivialLattice(list(working_mpo.sites), bc="open", bc_MPS="finite"), working_mpo)
            engine = _MeasuredEngine(working, model, _options(config, chi, completed, working.L),
                                     config=config, rows=rows, observe=observe,
                                     resume_data={"sweeps": completed})
            engine.run()
            current, _ = _canonical_snapshot(engine.psi, config)
        final = _diagnostics(current, mpo, link_sites, constraints, config)
        converged = len(rows) >= config.min_sweeps and _stable(rows, config)
        report = {"stage_index": index, "chi_max": chi, "sweeps": len(rows),
                  "group_size": config.group_size,
                  "max_group_bond_dimension": rows[-1].get("max_group_bond_dimension", rows[-1]["max_chi"]),
                  "converged": converged, "stop_reason": "converged" if converged else "max_sweeps",
                  "energy": final["energy"], "max_chi": final["max_chi"],
                  "max_abs_gauss_error": final["max_abs_gauss_error"]}
        reports.append(report)
        initial = final
        if on_checkpoint is not None:
            on_checkpoint(current.copy(), progress_record(index + 1, 0))
    progress = progress_record(len(config.chi_schedule), 0)
    final = _diagnostics(current, mpo, link_sites, constraints, config)
    return DMRGResult(current, initial_energy, final["energy"], reports[-1]["converged"],
                       reports[-1]["stop_reason"], tuple(history), tuple(reports), progress)
