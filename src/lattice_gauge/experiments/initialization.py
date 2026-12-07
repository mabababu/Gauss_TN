"""Reproducible preparation/measurement runs; DMRG is a separate later stage."""

from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from ..automaton import build_constraint_automaton
from ..models.qdm import hamiltonian_terms
from ..observables.mps import measure_qdm
from ..tn.mpo import build_mpo
from ..tn.states import make_constraint_mps
from .checkpoints import file_sha256, load_checkpoint, save_checkpoint, terms_to_dict, write_json
from .config import ExperimentConfig
from .runtime import environment_metadata, runtime_metadata


def run_initialization(config: ExperimentConfig, output, *, resume=None, overwrite=False) -> dict:
    """Prepare or reload, measure and checkpoint an initial state.

    Resume loads the actual saved MPS and checks the full experiment config,
    graph, ordering, targets and explicit Hamiltonian. It never silently starts
    again. This runner performs no variational optimization. The deterministic
    initializer uses the seed only for explicitly requested nonuniform weights.
    """
    output = Path(output)
    checkpoint_path, summary_path = output / "state.h5", output / "summary.json"
    for path in (checkpoint_path, summary_path):
        if path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite {path}; choose a new output directory")
    start = perf_counter()
    ordering, constraints = config.make_problem()
    terms = hamiltonian_terms(ordering.graph, t=config.t, v=config.v,
                              constraints=constraints if config.loop_parities else None)
    with threadpool_limits(limits=config.threads):
        if resume is None:
            options = config.initialization
            automaton = build_constraint_automaton(
                ordering, constraints, seam_sign=config.seam_sign, loop_parities=config.loop_parities, max_states_per_cut=options.max_states_per_cut,
                max_transitions=options.max_transitions)
            initial = make_constraint_mps(automaton, chi_max=options.chi_max, svd_min=options.svd_min,
                                          weight_strength=options.weight_strength, seed=config.seed)
            psi, sites = initial.psi, initial.link_sites
            initialization = {"kind": "weighted_counter_automaton" if options.weight_strength else "equal_weight_counter_automaton",
                              "weight_strength": options.weight_strength, "seed": config.seed,
                              "automaton": automaton.to_dict(),
                              "truncation_error": initial.truncation_error}
            resume_record = None
        else:
            checkpoint = load_checkpoint(resume)
            if (ExperimentConfig.from_dict(checkpoint.metadata["config"]).to_dict() != config.to_dict()
                    or checkpoint.link_sites.ordering != ordering
                    or checkpoint.link_sites.seam_sign != config.seam_sign or checkpoint.link_sites.loop_parities != config.loop_parities
                    or checkpoint.constraints != constraints
                    or terms_to_dict(checkpoint.terms) != terms_to_dict(terms)):
                raise ValueError("resume checkpoint does not match this experiment configuration/problem")
            psi, sites = checkpoint.psi, checkpoint.link_sites
            initialization = checkpoint.metadata["initialization"]
            resume_record = {"path": str(Path(resume).resolve()), "sha256": file_sha256(resume)}
        mpo = build_mpo(sites, terms)
        measurements = measure_qdm(psi, sites, constraints, mpo, t=config.t, v=config.v)
        environment = environment_metadata()
    metadata = {"stage": "initialization", "config": config.to_dict(),
                "initialization": initialization, "measurements": measurements,
                "mpo_bond_dimensions": list(map(int, mpo.chi)),
                "environment": environment, "resumed_from": resume_record,
                **runtime_metadata(start)}
    save_checkpoint(checkpoint_path, psi, sites, constraints, terms, metadata=metadata, overwrite=overwrite)
    summary = dict(metadata, schema_version=1,
                   checkpoint={"file": "state.h5", "sha256": file_sha256(checkpoint_path)})
    write_json(summary_path, summary, overwrite=overwrite)
    return summary
