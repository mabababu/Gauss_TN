"""Run the final report calculations and scientific validations; no plotting."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import warnings

from threadpoolctl import threadpool_limits

from lattice_gauge.ed import (
    build_qdm_hamiltonian, enumerate_dimer_basis, solve_ground_state,
)
from lattice_gauge.automaton import build_constraint_automaton, InfeasibleConstraintsError
from lattice_gauge.binary_sectors import independent_binary_loops
from lattice_gauge.experiments.analysis import assess_result, convergence_report
from lattice_gauge.experiments.checkpoints import file_sha256, write_json
from lattice_gauge.experiments.config import ExperimentConfig
from lattice_gauge.experiments.dmrg import run_dmrg
from lattice_gauge.experiments.initialization import run_initialization
from lattice_gauge.experiments.sectors import project_checkpoint_sectors
from lattice_gauge.experiments.validation import compare_checkpoint_to_ed
from lattice_gauge.tn.dmrg_config import DMRGConfig

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def destination(name):
    path = (ROOT / "output" / name).resolve()
    if not path.is_relative_to(ROOT / "output") or path == ROOT / "output":
        raise ValueError("Use a named output directory inside this submission")
    return path


def run_job(spec, directory, parent=None):
    """Resume only compatible local checkpoints; never overwrite input archives."""
    directory = directory.resolve()
    if not directory.is_relative_to(ROOT / "output"):
        raise ValueError("Simulation outputs must remain inside output/")
    experiment = ExperimentConfig.from_dict(spec["experiment"])
    solver = DMRGConfig.from_dict(spec["solver"])
    path = directory / "state.h5"
    if (directory / "summary.json").exists():
        summary = read(directory / "summary.json")
        if (summary["config"] != experiment.to_dict()
                or summary["solver_config"] != solver.to_dict()
                or file_sha256(path) != summary["checkpoint"]["sha256"]):
            raise ValueError(f"Incompatible completed result in {directory}")
        return summary
    own_checkpoint = path.exists()
    resume = path if own_checkpoint else parent
    restart = False if own_checkpoint else spec.get("restart_solver", bool(parent))
    print(f"RUN {directory.relative_to(ROOT)}", flush=True)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        summary = run_dmrg(
            experiment, solver, directory, resume=resume,
            restart_solver=restart and resume is not None,
            overwrite=own_checkpoint,
            on_progress=lambda p: print(
                f"  chi={p['history'][-1]['chi_max']} "
                f"sweep={p['history'][-1]['sweep']} "
                f"E={p['history'][-1]['energy']:.14g}", flush=True),
        )
    conditioning = [
        str(w.message) for w in captured
        if any(term in str(w.message).lower()
               for term in ("poorly conditioned", "ill-conditioned"))
    ]
    summary["conditioning_warnings"] = conditioning
    write_json(directory / "summary.json", summary, overwrite=True)
    return summary


def acceptance(summary):
    job = {"experiment": summary["config"], "ed_max_states": None}
    assessment = assess_result(
        summary, job, energy_tolerance=1.e-6, gauss_tolerance=1.e-9,
    )
    assessment["checks"]["krylov_conditioning"] = not summary.get(
        "conditioning_warnings", []
    )
    assessment["eligible"] = all(assessment["checks"].values())
    return assessment


def benchmark_rk():
    spec = read(ROOT / "configs/rk_4x4.json")
    initial = destination("benchmarks/rk/initial")
    if not (initial / "summary.json").exists():
        run_initialization(ExperimentConfig.from_dict(spec["experiment"]), initial)
    optimized = destination("benchmarks/rk/optimized")
    summary = run_job(spec, optimized, parent=initial / "state.h5")
    validation = compare_checkpoint_to_ed(optimized / "state.h5")
    result = {
        "initial_energy": read(initial / "summary.json")["measurements"]["energy"],
        "optimized_energy": summary["measurements"]["energy"],
        "validation": validation,
        "passed": validation["matches_ed"] and
        abs(summary["measurements"]["energy"]) < 1.e-12,
    }
    write_json(destination("benchmarks/rk/result.json"), result, overwrite=True)
    if not result["passed"]:
        raise RuntimeError("RK validation failed")
    print(json.dumps(result, indent=2))


def benchmark_ed(args):
    from lattice_gauge.constraints import VertexConstraints
    from lattice_gauge.geometry import triangular_lattice

    graph = triangular_lattice(args.lx, args.ly)
    rows = []
    with threadpool_limits(limits=1):
        for r in [0, *args.distances]:
            if not 0 <= r < args.lx:
                raise ValueError("The axial distance must be smaller than Lx")
            first = (args.lx - 1 - r) // 2
            monomers = () if r == 0 else (first * args.ly, (first + r) * args.ly)
            basis = enumerate_dimer_basis(
                graph, VertexConstraints.with_monomers(graph, monomers),
                max_states=args.max_states,
            )
            hamiltonian = build_qdm_hamiltonian(basis)
            for g in args.couplings:
                exact = solve_ground_state(hamiltonian, v=g, tol=1.e-13)
                row = {
                    "lx": args.lx, "ly": args.ly, "g": g, "R": r,
                    "monomers": list(monomers), "dimension": len(basis),
                    "components": len(hamiltonian.components),
                    "energy": exact.energy, "residual": exact.residual_norm,
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    if args.mps_index:
        from lattice_gauge.experiments.checkpoints import load_checkpoint
        from lattice_gauge.observables.mps import energy
        from lattice_gauge.tn.mpo import build_mpo

        index = read(args.mps_index)
        for row in rows:
            coupling = format(row["g"], "g").replace("-", "minus").replace(".", "p")
            source = f"r{row['R']}" if row["R"] else "neutral"
            alias = f"{args.lx}x{args.ly}_g{coupling}_{source}"
            saved = load_checkpoint(ROOT / index[alias])
            config = saved.metadata["config"]
            if (config["geometry"] != {"lx": args.lx, "ly": args.ly, "periodic_y": True}
                    or config["monomers"] != row["monomers"]
                    or config["t"] != 1. or config["v"] != row["g"]):
                raise ValueError(f"MPS belongs to a different physical problem: {alias}")
            if not acceptance(saved.metadata)["eligible"]:
                raise ValueError(f"MPS fails physical or convergence checks: {alias}")
            row["mps_energy"] = energy(saved.psi, build_mpo(saved.link_sites, saved.terms))
        for row in rows:
            neutral = next(r for r in rows if r["g"] == row["g"] and r["R"] == 0)
            row["delta_ed"] = row["energy"] - neutral["energy"]
            row["delta_mps"] = row["mps_energy"] - neutral["mps_energy"]
            row["delta_error"] = abs(row["delta_mps"] - row["delta_ed"])
            row["passed"] = (abs(row["mps_energy"] - row["energy"]) <= 1.e-8
                             and row["delta_error"] <= 1.e-8)
    write_json(destination(f"benchmarks/ed_{args.lx}x{args.ly}.json"),
               rows, overwrite=True)
    if args.mps_index and not all(row["passed"] for row in rows):
        raise RuntimeError("Complete-basis ED/MPS benchmark needs review; results were retained")


def replay(args):
    """Follow archived warm-start and projection dependencies from parameters."""
    archive = read(ROOT / "configs/replay.json")
    selected = list(archive["aliases"]) if args.state == "all" else [args.state]
    if any(name not in archive["aliases"] for name in selected):
        raise ValueError("Unknown state; inspect configs/replay.json")
    completed = {}
    index_path = destination("replay/index.json")
    index = read(index_path) if index_path.exists() else {}

    def execute(key):
        if key in completed:
            return completed[key]
        spec = dict(archive["runs"][key])
        if "experiment" in spec:
            spec["experiment"] = archive["experiments"][spec["experiment"]]
        if "solver" in spec:
            spec["solver"] = archive["solvers"][spec["solver"]]
        parent = execute(spec["parent"]) if "parent" in spec else None
        token = hashlib.sha256(key.encode()).hexdigest()[:16]
        directory = destination(f"replay/runs/{token}")
        if args.dry_run:
            completed[key] = directory / "state.h5"
            return completed[key]
        if spec["kind"] == "projection":
            project_checkpoint_sectors(parent, directory)
            branch = "plus" if spec["sign"] == 1 else "minus"
            path = directory / branch / "state.h5"
            if not path.exists():
                raise RuntimeError(f"Recorded parity branch has no support: {key}")
        else:
            summary = run_job(spec, directory, parent)
            if not acceptance(summary)["eligible"]:
                raise RuntimeError(f"Replay state needs review: {key}")
            path = directory / "state.h5"
        completed[key] = path
        return path

    for name in selected:
        path = execute(archive["aliases"][name])
        index[name] = str(path.relative_to(ROOT))
        if not args.dry_run:
            write_json(index_path, index, overwrite=True)
    print(f"{len(selected)} states require {len(completed)} unique runs")
    if args.dry_run:
        print("Plan only; no states were initialized or optimized.")


def scan_case(case, policy, prepare_only=False):
    """Scan all recorded feasible binary sectors, then refine selected candidates."""
    root = destination(f"scans/{case['name']}")
    base = case["experiment"]
    experiment = ExperimentConfig.from_dict(base)
    ordering, constraints = experiment.make_problem()
    supports = independent_binary_loops(ordering.graph, constraints)
    feasible, sectors = {}, []
    for signs in product((-1, 1), repeat=len(supports)):
        loops = tuple(zip(supports[1:], signs[1:]))
        try:
            automaton = build_constraint_automaton(
                ordering, constraints, seam_sign=signs[0], loop_parities=loops,
            )
        except InfeasibleConstraintsError:
            continue
        label = "s" + "".join("p" if s == 1 else "m" for s in signs)
        feasible[label] = str(automaton.num_configurations)
        config = dict(base, seam_sign=signs[0],
                      loop_parities=[[list(links), sign] for links, sign in loops])
        sectors.append({"id": label, "experiment": config})
    if set(feasible) != set(case["expected_sectors"]):
        raise ValueError("Feasible sectors differ from the report configuration")
    write_json(root / "inventory.json", {
        **case, "configuration_counts": feasible,
        "binary_supports": [list(s) for s in supports],
    }, overwrite=True)
    if prepare_only:
        print(f"{case['name']}: {len(sectors)} feasible sectors; no DMRG")
        return
    candidates, controls = [], []
    jobs = {}

    def job(sector, cap, start, parent=None):
        experiment = dict(sector["experiment"])
        experiment["initialization"] = dict(experiment["initialization"])
        experiment["seed"] = 17 if start == "weighted" else 0
        experiment["initialization"]["weight_strength"] = .25 if start == "weighted" else 0.
        solver = dict(case["solver"], chi_schedule=[cap],
                      mixer="none" if parent else "density_matrix")
        spec = {"experiment": experiment, "solver": solver}
        directory = root / sector["id"] / f"chi{cap}_{start}"
        summary = run_job(spec, directory, parent)
        assessment = acceptance(summary)
        row = {
            "id": str(directory.relative_to(ROOT)),
            "energy": summary["measurements"]["energy"],
            "eligible": assessment["eligible"], "checks": assessment["checks"],
            "chi_limit": cap, "solver_name": f"chi{cap}", "start_name": start,
            "checkpoint": str((directory / "state.h5").relative_to(ROOT)),
            "last_energy_change": abs(summary["dmrg_progress"]["history"][-1]["energy_change"]),
            "link_densities": summary["measurements"]["link_densities"],
            "rhombus_energies": [r["energy"] for r in summary["measurements"]["rhombi"]],
        }
        jobs[row["id"]] = row
        return row

    for sector in sectors:
        row = job(sector, 1024, "uniform")
        if row["eligible"]:
            candidates.append((sector, row))
    candidates.sort(key=lambda pair: pair[1]["energy"])
    if not candidates:
        raise RuntimeError("No eligible scan candidate")
    cutoff = candidates[0][1]["energy"] + policy["near_tie_window"]
    chosen = [
        pair for i, pair in enumerate(candidates)
        if i < policy["top_candidates"] or pair[1]["energy"] <= cutoff
        or pair[0]["id"] in case.get("required_refinements", [])
    ]
    for sector, base in chosen:
        uniform = job(sector, 1536, "uniform", ROOT / base["checkpoint"])
        weighted = job(sector, 1024, "weighted")
        weighted_fine = job(sector, 1536, "weighted", ROOT / weighted["checkpoint"])
        rows = [base, uniform, weighted, weighted_fine]
        def compare():
            return convergence_report(
                rows, expected_count=len(rows),
                energy_tolerance=policy["energy_tolerance"],
                density_tolerance=policy["density_tolerance"],
                local_energy_tolerance=policy["local_energy_tolerance"],
            )
        control = compare()
        if (not control["controlled"] or not control["observables_controlled"]) and all(
                r["eligible"] for r in (uniform, weighted_fine)):
            rows.extend([
                job(sector, 2048, "uniform", ROOT / uniform["checkpoint"]),
                job(sector, 2048, "weighted", ROOT / weighted_fine["checkpoint"]),
            ])
            control = compare()
        control["sector"] = sector["id"]
        controls.append(control)
    valid = [c for c in controls if c["controlled"] and c["observables_controlled"]]
    best = min(valid, key=lambda c: c["energy"]) if valid else None
    result = {
        "case": case["name"], "controls": controls, "jobs": jobs,
        "best": best, "passed": bool(best) and len(candidates) == len(sectors)
        and all(c["controlled"] and c["observables_controlled"] for c in controls),
    }
    write_json(root / "review.json", result, overwrite=True)
    if not result["passed"]:
        raise RuntimeError(f"{case['name']} needs review; all results were retained")


def measure(args):
    """Contract one saved state; the input checkpoint is read-only."""
    from lattice_gauge.experiments.checkpoints import load_checkpoint
    from lattice_gauge.observables.entanglement import geometry_selection, measure_state
    from lattice_gauge.observables.mps import measure_qdm
    from lattice_gauge.tn.mpo import build_mpo

    checkpoint = args.checkpoint or ROOT / read(ROOT / "output/replay/index.json")[args.state]
    saved = load_checkpoint(checkpoint)
    config = saved.metadata["config"]
    measured = measure_qdm(saved.psi, saved.link_sites, saved.constraints,
                          build_mpo(saved.link_sites, saved.terms), t=config["t"], v=config["v"])
    summary = dict(saved.metadata, measurements=measured)
    checks = acceptance(summary)
    if not checks["eligible"]:
        raise RuntimeError(f"Input fails physical or convergence checks: {checks}")
    selection = geometry_selection(saved.link_sites.ordering)
    result = {"config": config, "checks": checks, "measurements": measured,
              "selection": selection,
              "entanglement_and_correlations": measure_state(saved.psi, saved.link_sites, selection),
              "validation_scope": "Single-state checks only; start/chi controls are separate."}
    write_json(destination(args.name) / "measurements.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("rk", help="Recompute the separate 4x4 analytic RK validation")
    single = sub.add_parser("single")
    single.add_argument("--config", type=Path, default=ROOT / "configs/smoke_2x4.json")
    single.add_argument("--name", default="smoke")
    single.add_argument("--validate-ed", action="store_true")
    ed = sub.add_parser("ed", help="Independent complete-basis ED")
    ed.add_argument("--lx", type=int, default=8)
    ed.add_argument("--ly", type=int, default=4)
    ed.add_argument("--distances", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ed.add_argument("--couplings", type=float, nargs="+", default=[.9, -2.])
    ed.add_argument("--max-states", type=int, default=1_000_000)
    ed.add_argument("--mps-index", type=Path, help="Compare saved MPS with global complete-basis ED")
    repeat = sub.add_parser("replay", help="Potentially expensive recorded-state recalculation")
    repeat.add_argument("--state", required=True)
    repeat.add_argument("--dry-run", action="store_true")
    measurement = sub.add_parser("measure", help="Density, correlations, entropy and full central spectrum")
    source = measurement.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--state", help="A state alias already recalculated with replay")
    measurement.add_argument("--name", default="measurements")
    scan = sub.add_parser("scan", help="Full binary-sector search and start/chi controls")
    scan.add_argument("--case", required=True)
    scan.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.command == "rk":
            benchmark_rk()
        elif args.command == "ed":
            benchmark_ed(args)
        elif args.command == "replay":
            replay(args)
        elif args.command == "measure":
            measure(args)
        elif args.command == "scan":
            plan = read(ROOT / "configs/scans.json")
            cases = [c for c in plan["cases"] if args.case in ("all", c["name"])]
            if not cases:
                parser.error("Unknown case; inspect configs/scans.json")
            for case in cases:
                scan_case(case, plan["policy"], args.prepare_only)
        else:
            directory = destination(args.name)
            summary = run_job(read(args.config), directory)
            if not acceptance(summary)["eligible"]:
                raise RuntimeError("Run failed the physical or convergence checks")
            if args.validate_ed:
                check = compare_checkpoint_to_ed(directory / "state.h5")
                write_json(directory / "ed_validation.json", check, overwrite=True)
                if not check["matches_ed"]:
                    raise RuntimeError("Independent ED validation failed")


if __name__ == "__main__":
    main()
