"""Configured finite-QDM DMRG runs with a recoverable checkpoint each sweep."""

from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from ..automaton import build_constraint_automaton
from ..models.qdm import hamiltonian_terms
from ..observables.mps import measure_qdm
from ..tn.dmrg import optimize_mps
from ..tn.dmrg_config import DMRGConfig
from ..tn.mpo import build_mpo
from ..tn.states import make_constraint_mps
from .checkpoints import file_sha256, load_checkpoint, save_checkpoint, terms_to_dict, write_json
from .config import ExperimentConfig
from .runtime import environment_metadata, runtime_metadata


def run_dmrg(experiment: ExperimentConfig, solver: DMRGConfig, output, *, resume=None,
             overwrite=False, restart_solver=False, on_progress=None) -> dict:
    """Initialize or continue a saved state and run the requested DMRG stages.

    Initialization checkpoints can seed any solver configuration. DMRG progress
    checkpoints require the same solver configuration so sweep limits and the
    annealed mixer retain their meaning. Environments are rebuilt on resumption;
    the optimizer does not claim bitwise continuation of an interrupted engine.
    """
    output = Path(output)
    if restart_solver and resume is None:
        raise ValueError("restart_solver requires a saved MPS supplied via resume")
    state_path, summary_path = output / "state.h5", output / "summary.json"
    for path in (state_path, summary_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite {path}; choose a new output directory")
    start = perf_counter()
    ordering, constraints = experiment.make_problem()
    terms = hamiltonian_terms(ordering.graph, t=experiment.t, v=experiment.v,
                              constraints=constraints if experiment.loop_parities else None)
    with threadpool_limits(limits=experiment.threads):
        if resume is None:
            options = experiment.initialization
            automaton = build_constraint_automaton(ordering, constraints,
                                                   seam_sign=experiment.seam_sign,
                                                   loop_parities=experiment.loop_parities,
                                                   max_states_per_cut=options.max_states_per_cut,
                                                   max_transitions=options.max_transitions)
            initial = make_constraint_mps(automaton, chi_max=options.chi_max, svd_min=options.svd_min,
                                          weight_strength=options.weight_strength, seed=experiment.seed)
            psi, sites = initial.psi, initial.link_sites
            initialization = {"kind": "weighted_counter_automaton" if options.weight_strength else "equal_weight_counter_automaton",
                              "weight_strength": options.weight_strength, "seed": experiment.seed,
                              "automaton": automaton.to_dict(),
                              "truncation_error": initial.truncation_error}
            progress, resumed_from = None, None
        else:
            saved = load_checkpoint(resume)
            if (ExperimentConfig.from_dict(saved.metadata["config"]).to_dict() != experiment.to_dict()
                    or saved.link_sites.ordering != ordering or saved.constraints != constraints
                    or saved.link_sites.seam_sign != experiment.seam_sign or saved.link_sites.loop_parities != experiment.loop_parities
                    or terms_to_dict(saved.terms) != terms_to_dict(terms)):
                raise ValueError("resume checkpoint does not match the experiment configuration/problem")
            psi, sites = saved.psi, saved.link_sites
            initialization = saved.metadata["initialization"]
            progress = None if restart_solver else saved.metadata.get("dmrg_progress")
            if progress is not None and DMRGConfig.from_dict(progress["solver_config"]).to_dict() != solver.to_dict():
                raise ValueError("resume checkpoint has a different DMRG configuration")
            resumed_from = {"path": str(Path(resume).resolve()), "sha256": file_sha256(resume)}
        mpo = build_mpo(sites, terms)
        environment = environment_metadata()
        base = {"stage": "dmrg", "config": experiment.to_dict(), "solver_config": solver.to_dict(),
                "initialization": initialization, "resumed_from": resumed_from,
                "restart_solver": restart_solver,
                "environment": environment, "mpo_bond_dimensions": list(map(int, mpo.chi)),
                "convergence_kind": "post_truncation_energy_and_entropy_sweep_stability"}
        published = False

        def checkpoint(snapshot, current_progress):
            nonlocal published
            metadata = dict(base, status="running", dmrg_progress=current_progress,
                            **runtime_metadata(start))
            save_checkpoint(state_path, snapshot, sites, constraints, terms, metadata=metadata,
                            overwrite=overwrite or published)
            published = True
            if on_progress is not None:
                on_progress(current_progress)

        result = optimize_mps(psi, mpo, sites, constraints, solver,
                              resume_progress=progress, on_checkpoint=checkpoint)
        measurements = measure_qdm(result.psi, sites, constraints, mpo, t=experiment.t, v=experiment.v)
        metadata = dict(base, status="converged" if result.converged else "unconverged",
                        converged=result.converged, stop_reason=result.stop_reason,
                        dmrg_progress=result.progress, measurements=measurements,
                        **runtime_metadata(start))
        save_checkpoint(state_path, result.psi, sites, constraints, terms, metadata=metadata,
                        overwrite=overwrite or published)
        summary = dict(metadata, schema_version=1,
                       checkpoint={"file": "state.h5", "sha256": file_sha256(state_path)})
        write_json(summary_path, summary, overwrite=overwrite)
    return summary
