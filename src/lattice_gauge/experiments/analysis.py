"""Physical-state acceptance, convergence controls and source responses."""

import numpy as np


def assess_result(summary, job, *, energy_tolerance, gauss_tolerance, validation=None):
    """Fail closed for unconverged, nonfinite, inconsistent or unvalidated data."""
    m = summary["measurements"]
    numbers = [m["energy"], m["local_energy_sum"], m["max_abs_gauss_error"], m["norm_squared"]]
    numbers += m["link_densities"] + m["gauss_squared"]
    finite = bool(np.isfinite(numbers).all())
    targets = [0 if v in job["experiment"]["monomers"] else 1
               for v in range(job["experiment"]["geometry"]["lx"] * job["experiment"]["geometry"]["ly"])]
    checks = {"finite": finite, "sweep_converged": summary.get("converged") is True,
              "sweep_history": bool(summary.get("dmrg_progress", {}).get("history")),
              "gauss": finite and len(m["gauss_squared"]) == len(targets)
              and max(map(abs, m["gauss_squared"]), default=0.) <= gauss_tolerance
              and m["max_abs_gauss_error"] <= gauss_tolerance,
              "normalization": finite and abs(m["norm_squared"] - 1.) <= 1.e-8,
              "local_energy_sum": finite and abs(m["energy"] - m["local_energy_sum"]) <= energy_tolerance,
              "target_charge": m["total_vertex_charge"] == targets,
              "dimer_count": finite and abs(sum(m["link_densities"]) - sum(targets) / 2) <= 1.e-8}
    if "gauge" in m:
        gauge = m["gauge"]
        parity = gauge["parity_violation_probabilities"]
        checks["z2_stars"] = bool(np.isfinite(parity).all() and max(map(abs, parity), default=0.) <= gauss_tolerance)
    else:
        checks["z2_stars"] = False
    if job.get("seam_projection", "none") != "none":
        projection = summary.get("projection", {})
        checks["seam_projection"] = (projection.get("sign") in (-1, 1)
                                      and abs(m.get("gauge", {}).get("seam", {}).get("expectation", 0.)
                                              - projection.get("sign", 0)) <= 1.e-9
                                      and summary.get("parent_sweep_converged") == summary.get("converged"))
    if job["experiment"].get("seam_sign") is not None:
        sign = job["experiment"]["seam_sign"]
        checks["conserved_seam"] = (m.get("conserved_seam_sign") == sign
                                    and abs(m.get("gauge", {}).get("seam", {}).get("expectation", 0.) - sign) <= 1.e-9)
    if job["experiment"].get("loop_parities"):
        loops = m.get("gauge", {}).get("fixed_loop_parities", [])
        targets = job["experiment"]["loop_parities"]
        checks["conserved_loops"] = (len(loops) == len(targets)
                                      and all(row["links"] == links and row["target"] == sign
                                              and abs(row["expectation"] - sign) <= 1.e-9
                                              for row, (links, sign) in zip(loops, targets)))
    if job["ed_max_states"] is not None:
        checks["ed"] = (validation is not None and validation.get("matches_ed") is True
                        and validation.get("checkpoint_sha256") == summary["checkpoint"]["sha256"])
    return {"checks": checks, "eligible": all(checks.values())}


def convergence_report(rows, *, expected_count, energy_tolerance,
                       density_tolerance=None, local_energy_tolerance=None):
    """Compare independent starts and the two largest available chi limits.

    Group/mixer/sweep variants remain explicit rows. All configured jobs must
    pass before a placement is called controlled. This is deliberately stricter
    than selecting the smallest reported energy and ignoring missing controls.
    """
    eligible = [r for r in rows if r["eligible"]]
    report = {"available_runs": len(rows), "expected_runs": expected_count,
              "eligible_runs": len(eligible), "controlled": False,
              "empirical_energy_sensitivity": None, "issues": []}
    if density_tolerance is not None:
        report.update(observables_controlled=False, observable_issues=[],
                      density_tolerance=density_tolerance, local_energy_tolerance=local_energy_tolerance)
    if not eligible:
        report["issues"].append("no eligible optimized state")
        return report
    best = min(eligible, key=lambda r: r["energy"])
    report.update(best_job=best["id"], energy=best["energy"])
    if len(eligible) != expected_count:
        report["issues"].append("missing, failed or unconverged configured runs")
    chis = sorted({r["chi_limit"] for r in eligible})
    finest = [r for r in eligible if r["chi_limit"] == chis[-1]]
    if len(chis) < 2:
        report["issues"].append("need at least two distinct chi limits")
        chi_change = None
    else:
        previous = min(r["energy"] for r in eligible if r["chi_limit"] == chis[-2])
        current = min(r["energy"] for r in finest)
        chi_change = abs(current - previous)
        if chi_change > energy_tolerance:
            report["issues"].append("energy changes between the two finest chi limits")
    by_solver = {}
    for r in finest:
        by_solver.setdefault(r["solver_name"], []).append(r)
    start_spreads = []
    for name, group in by_solver.items():
        if len({r["start_name"] for r in group}) < 2:
            report["issues"].append(f"independent starts missing for {name}")
        spread = max(r["energy"] for r in group) - min(r["energy"] for r in group)
        start_spreads.append(spread)
        if spread > energy_tolerance:
            report["issues"].append(f"start-dependent energy for {name}")
    solver_minima = [min(r["energy"] for r in group) for group in by_solver.values()]
    variant_spread = max(solver_minima) - min(solver_minima)
    if variant_spread > energy_tolerance:
        report["issues"].append("finest solver variants disagree")
    sweep_drift = max(r["last_energy_change"] for r in finest)
    if sweep_drift > energy_tolerance:
        report["issues"].append("last sweep energy change exceeds the absolute analysis tolerance")
    sensitivity = max([chi_change or 0., variant_spread, sweep_drift] + start_spreads)
    if best["chi_limit"] < chis[-1] and best["energy"] < min(solver_minima) - energy_tolerance:
        report["issues"].append("a coarser chi run has lower energy than every finest run")
    report.update(chi_energy_change=chi_change, start_energy_spread=max(start_spreads),
                  solver_variant_spread=variant_spread, last_sweep_energy_change=sweep_drift,
                  empirical_energy_sensitivity=sensitivity,
                  controlled=not report["issues"])
    if density_tolerance is not None:
        comparison = [r for r in eligible if r["chi_limit"] in chis[-2:]]
        observable_issues = report["observable_issues"]
        if not report["controlled"]:
            observable_issues.append("energy/start/sweep controls unresolved")
        if any("link_densities" not in r or "rhombus_energies" not in r for r in comparison):
            observable_issues.append("spatial measurements missing")
        else:
            density_spread = float(np.ptp(np.asarray([r["link_densities"] for r in comparison]), axis=0).max())
            energies = np.asarray([r["rhombus_energies"] for r in comparison])
            local_spread = float(np.ptp(energies, axis=0).max()) if energies.size else 0.
            report.update(max_density_spread=density_spread, max_local_energy_spread=local_spread)
            if density_spread > density_tolerance:
                observable_issues.append("link densities depend on chi/start")
            if local_spread > local_energy_tolerance:
                observable_issues.append("local energies depend on chi/start")
        report["observables_controlled"] = not observable_issues
    return report
