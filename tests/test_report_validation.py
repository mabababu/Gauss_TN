"""Only scientific validations used in the final report.

Small 2x4 calculations exercise the ED benchmark and source sum rules quickly;
the report's full 8x4 benchmark is available separately through scripts/run.py.
"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from lattice_gauge.automaton import build_constraint_automaton, InfeasibleConstraintsError
from lattice_gauge.binary_sectors import independent_binary_loops
from lattice_gauge.experiments.analysis import assess_result
from lattice_gauge.experiments.config import ExperimentConfig
from lattice_gauge.experiments.dmrg import run_dmrg
from lattice_gauge.experiments.initialization import run_initialization
from lattice_gauge.experiments.validation import compare_checkpoint_to_ed
from lattice_gauge.models.qdm import hamiltonian_terms
from lattice_gauge.observables.mps import measure_qdm
from lattice_gauge.tn.dmrg_config import DMRGConfig
from lattice_gauge.tn.mpo import build_mpo
from lattice_gauge.tn.states import make_constraint_mps

ROOT = Path(__file__).resolve().parents[1]


class ReportValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="qdm_validation_")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.results = {}
        spec = json.loads((ROOT / "configs/smoke_2x4.json").read_text())
        with threadpool_limits(limits=1):
            for g in (.9, -2.):
                for monomers in ((), (0, 4)):
                    config = replace(ExperimentConfig.from_dict(spec["experiment"]),
                                     v=g, monomers=monomers)
                    solver = replace(DMRGConfig.from_dict(spec["solver"]),
                                     group_size=3 if g == .9 else 4)
                    folder = Path(cls.temporary.name) / f"g{g}_m{len(monomers)}"
                    summary = run_dmrg(config, solver, folder)
                    cls.results[g, bool(monomers)] = (folder, summary)

    def test_ed_benchmark(self):
        """Actual grouped-site MPS energies and residuals against complete-basis ED."""
        for key, (folder, summary) in self.results.items():
            with self.subTest(g=key[0], pair=key[1]), threadpool_limits(limits=1):
                self.assertTrue(summary["converged"])
                self.assertTrue(compare_checkpoint_to_ed(folder / "state.h5")["matches_ed"])
        for g in (.9, -2.):
            checks = [compare_checkpoint_to_ed(self.results[g, pair][0] / "state.h5")
                      for pair in (False, True)]
            delta_mps = checks[1]["mps_energy"] - checks[0]["mps_energy"]
            delta_ed = checks[1]["ed_ground_energy"] - checks[0]["ed_ground_energy"]
            self.assertLess(abs(delta_mps - delta_ed), 1.e-8)

    def test_physical_subspace(self):
        """Independent Gauss variance, norm, dimer number, stars and local energy sum."""
        for key, (_, summary) in self.results.items():
            with self.subTest(case=key):
                result = assess_result(summary, {"experiment": summary["config"], "ed_max_states": None},
                                       energy_tolerance=1.e-6, gauss_tolerance=1.e-9)
                self.assertTrue(result["eligible"], result)
        # Also contract a weighted state with explicitly conserved binary labels.
        config = ExperimentConfig(v=.9, seam_sign=-1)
        ordering, constraints = config.make_problem()
        supports = independent_binary_loops(ordering.graph, constraints)
        from itertools import product
        for signs in product((-1, 1), repeat=len(supports) - 1):
            loops = tuple(zip(supports[1:], signs))
            try:
                automaton = build_constraint_automaton(ordering, constraints,
                                                      seam_sign=-1, loop_parities=loops)
                break
            except InfeasibleConstraintsError:
                continue
        else:
            self.fail("No feasible negative-seam sector")
        initial = make_constraint_mps(automaton, weight_strength=.25, seed=17)
        terms = hamiltonian_terms(ordering.graph, v=.9, constraints=constraints)
        measured = measure_qdm(initial.psi, initial.link_sites, constraints,
                               build_mpo(initial.link_sites, terms), v=.9)
        self.assertLess(measured["max_abs_gauss_error"], 1.e-9)
        self.assertLess(abs(measured["norm_squared"] - 1), 1.e-8)
        self.assertAlmostEqual(measured["gauge"]["seam"]["expectation"], -1, delta=1.e-9)
        for loop in measured["gauge"].get("fixed_loop_parities", []):
            self.assertAlmostEqual(loop["expectation"], loop["target"], delta=1.e-9)

    def test_source_sum_rules(self):
        """A pair removes one dimer; local energy changes sum to the total change."""
        for g in (.9, -2.):
            neutral, pair = [self.results[g, p][1]["measurements"] for p in (False, True)]
            response = np.asarray(pair["link_densities"]) - neutral["link_densities"]
            self.assertAlmostEqual(float(response.sum()), -1., delta=1.e-8)
            local = sum(r["energy"] for r in pair["rhombi"]) - sum(r["energy"] for r in neutral["rhombi"])
            self.assertAlmostEqual(local, pair["energy"] - neutral["energy"], delta=1.e-6)

    def test_rk_reference(self):
        """The neutral 4x4 equal-amplitude state remains a zero-energy eigenstate."""
        spec = json.loads((ROOT / "configs/rk_4x4.json").read_text())
        config = ExperimentConfig.from_dict(spec["experiment"])
        root = Path(self.temporary.name) / "rk"
        with threadpool_limits(limits=1):
            initial = run_initialization(config, root / "initial")
            summary = run_dmrg(config, DMRGConfig.from_dict(spec["solver"]), root / "optimized",
                               resume=root / "initial/state.h5", restart_solver=True)
            exact = compare_checkpoint_to_ed(root / "optimized/state.h5")
        self.assertLess(abs(initial["measurements"]["energy"]), 1.e-12)
        self.assertLess(abs(summary["measurements"]["energy"]), 1.e-12)
        self.assertLess(exact["ed_eigenstate_residual"], 1.e-12)
        self.assertTrue(exact["matches_ed"])


if __name__ == "__main__":
    unittest.main()
