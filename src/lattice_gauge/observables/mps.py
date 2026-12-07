"""Normalized finite-MPS measurements in geometric link/vertex/cycle IDs."""

from itertools import combinations

import numpy as np
from tenpy.linalg import np_conserved as npc

from ..constraints import VertexConstraints
from ..gauge import parity_term, seam_links, star_term
from ..models.qdm import flippability_terms, resonance_terms
from ..operators import ProductTerm
from ..tn.mpo import ordered_factors
from ..tn.sites import LinkSiteSet


def _check_canonical(psi) -> None:
    if psi.bc != "finite":
        raise ValueError("expected a finite MPS")
    psi.test_sanity()
    if any(form is None for form in psi.form):
        raise ValueError("canonicalize the MPS before measuring")
    if not np.isfinite(psi.norm) or abs(psi.norm) == 0:
        raise ValueError("MPS must have finite, nonzero norm")
    if np.max(np.abs(psi.norm_test())) > 1.e-8:
        raise ValueError("MPS is not in canonical form; canonicalize before measuring")


def validate_state(psi, link_sites: LinkSiteSet) -> None:
    """Reject mismatched physical legs and states without a valid canonical form.

    No target-sector requirement is imposed here: Gauss diagnostics must also
    detect a state in the wrong sector, rather than assume the desired answer.
    """
    if psi.bc != "finite" or psi.L != len(link_sites):
        raise ValueError("expected a finite MPS on this link chain")
    _check_canonical(psi)
    for actual, expected in zip(psi.sites, link_sites.sites):
        if (getattr(actual, "link_id", None) != expected.link_id
                or actual.leg.chinfo != expected.leg.chinfo
                or not np.array_equal(actual.leg.to_qflat(), expected.leg.to_qflat())):
            raise ValueError("MPS sites do not match the geometric link ordering/charges")


def _real(value, name: str) -> float:
    value = complex(value)
    if not np.isfinite(value) or abs(value.imag) > 1.e-9 * max(1.0, abs(value.real)):
        raise ValueError(f"{name} must have a finite real expectation value")
    return float(value.real)


def norm_squared(psi) -> float:
    return _real(psi.overlap(psi), "norm squared")


def _tensor_norm_squared(psi) -> float:
    if not np.isfinite(psi.norm) or abs(psi.norm) == 0:
        raise ValueError("MPS must have finite, nonzero norm")
    norm = norm_squared(psi) / abs(psi.norm) ** 2
    if norm <= 0:
        raise ValueError("MPS must have nonzero norm")
    return norm


def energy(psi, mpo) -> float:
    """Measure the final state's <H>/<1>, independent of psi.norm's scale.

    TeNPy finite MPO contractions ignore the global psi.norm. Its factor must
    therefore also be removed from the denominator supplied by MPS.overlap.
    The state must already have a valid canonical form.
    """
    if psi.bc != "finite" or mpo.bc != "finite" or psi.L != mpo.L:
        raise ValueError("energy requires matching finite MPS and MPO")
    _check_canonical(psi)
    for actual, expected in zip(psi.sites, mpo.sites):
        actual.leg.test_equal(expected.leg)
    return _real(mpo.expectation_value(psi) / _tensor_norm_squared(psi), "energy")


def _term_value(psi, link_sites, term):
    factors = ordered_factors(link_sites, term)
    if not factors:
        return term.coefficient * _tensor_norm_squared(psi)
    return term.coefficient * psi.expectation_value_term(factors, autoJW=False)


def configuration_amplitudes(psi, link_sites: LinkSiteSet, configurations) -> np.ndarray:
    """Contract selected geometric masks without materializing a dense wavefunction.

    Includes the global psi.norm factor. Intended for small ED comparisons;
    the optimizer never enumerates configurations or calls this function.
    Sparse conserved contractions avoid dense chi-by-chi tensor expansions.
    """
    validate_state(psi, link_sites)
    tensors = [psi.get_B(i, form="B") for i in range(psi.L)]
    values = []
    for mask in configurations:
        indices = link_sites.site_indices(mask)
        row = tensors[0].take_slice([0, indices[0]], ["vL", "p"])
        for tensor, index in zip(tensors[1:], indices[1:]):
            row = npc.tensordot(row, tensor.take_slice(index, "p"), axes=["vR", "vL"])
        values.append(complex(row[0]) * psi.norm)
    return np.asarray(values, dtype=complex)


def link_densities(psi, link_sites: LinkSiteSet) -> np.ndarray:
    """Return <n_e> in geometric link-ID order, regardless of MPS ordering."""
    validate_state(psi, link_sites)
    values = np.asarray(psi.expectation_value("n")) / _tensor_norm_squared(psi)
    return np.array([_real(values[p], "density") for p in link_sites.ordering.link_to_mps])


def gauss_squared(psi, link_sites: LinkSiteSet, constraints: VertexConstraints) -> np.ndarray:
    """Return <(N_x-b_x)^2>, including all distinct incident-link correlations.

    Uses n_e^2=n_e and N_x^2=sum_e n_e+2 sum_{e<f} n_e n_f. Does not substitute
    an exact sector identity, so it also diagnoses wrong-sector inputs. Values
    at rounding scale can have either sign; they are not silently clipped.
    """
    constraints.validate_graph(link_sites.ordering.graph)
    densities = link_densities(psi, link_sites)
    tensor_norm = _tensor_norm_squared(psi)
    values = []
    for vertex, target in enumerate(constraints.targets):
        incident = link_sites.ordering.graph.incident_links(vertex)
        value = target ** 2 + (1 - 2 * target) * sum(densities[e] for e in incident)
        for e, f in combinations(incident, 2):
            value += 2 * _real(_term_value(psi, link_sites, ProductTerm(1.0, ((e, "n"), (f, "n"))))
                               / tensor_norm, "number correlation")
        values.append(value)
    return np.asarray(values, dtype=float)


def rhombus_expectations(psi, link_sites: LinkSiteSet, *, t: float = 1.0, v: float = 0.0) -> dict:
    """F, P and local energy for every rhombus, with explicit cycle IDs."""
    # Validate the physical couplings also on graphs without rhombi.
    from ..models.qdm import _coupling
    t, v = _coupling(t, "t"), _coupling(v, "v")
    validate_state(psi, link_sites)
    tensor_norm = _tensor_norm_squared(psi)
    records = []
    for cycle in link_sites.ordering.graph.rhombi:
        resonance = _real(sum(_term_value(psi, link_sites, term)
                              for term in resonance_terms(cycle.links)) / tensor_norm, "resonance")
        flippability = _real(sum(_term_value(psi, link_sites, term)
                                 for term in flippability_terms(cycle.links)) / tensor_norm, "flippability")
        records.append({"cycle_id": cycle.id, "resonance": resonance,
                        "flippability": flippability, "energy": -t * resonance + v * flippability})
    return {"rhombi": records}


def measure_qdm(psi, link_sites: LinkSiteSet, constraints: VertexConstraints, mpo,
                *, t: float = 1.0, v: float = 0.0) -> dict:
    """JSON-ready final-state measurements; no DMRG energy is accepted as input."""
    densities = link_densities(psi, link_sites)
    gauss = gauss_squared(psi, link_sites, constraints)
    local = rhombus_expectations(psi, link_sites, t=t, v=v)["rhombi"]
    measured_energy = energy(psi, mpo)
    return {"norm_squared": norm_squared(psi), "energy": measured_energy,
            "link_densities": densities.tolist(), "gauss_squared": gauss.tolist(),
            "gauss_error": float(np.mean(gauss)) if len(gauss) else 0.0,
            "max_abs_gauss_error": float(np.max(np.abs(gauss))) if len(gauss) else 0.0,
            "rhombi": local, "local_energy_sum": sum(row["energy"] for row in local),
            "bond_dimensions": list(map(int, psi.chi)),
            "total_vertex_charge": psi.get_total_charge(only_physical_legs=True)[:len(constraints.targets)].tolist(),
            "total_conserved_charge": psi.get_total_charge(only_physical_legs=True).tolist(),
            "conserved_seam_sign": link_sites.seam_sign,
            "gauge": gauge_observables(psi, link_sites, constraints)}


def gauge_observables(psi, link_sites: LinkSiteSet, constraints: VertexConstraints) -> dict:
    """Measure Z2 stars and cylinder seam parity rather than assume their values.

    Stars detect parity errors, whereas gauss_squared also detects N=3 instead
    of N=1. Seam weights describe the actual state; they do not prove its energy
    is minimal or exhaust the disconnected resonance components.
    """
    constraints.validate_graph(link_sites.ordering.graph)
    validate_state(psi, link_sites)
    graph = link_sites.ordering.graph
    tensor_norm = _tensor_norm_squared(psi)
    stars = [_real(_term_value(psi, link_sites, star_term(graph, x)) / tensor_norm, "Z2 star")
             for x in range(len(graph.vertices))]
    target = [(-1) ** b for b in constraints.targets]
    result = {"star_expectations": stars, "target_stars": target,
              "parity_violation_probabilities": [(1 - a * b) / 2 for a, b in zip(stars, target)]}
    if graph.periods[0] is None and graph.periods[1] is not None:
        links = seam_links(graph)
        value = _real(_term_value(psi, link_sites, parity_term(graph, links)) / tensor_norm, "seam parity")
        result["seam"] = {"links": list(links), "expectation": value,
                          "weight_plus": (1 + value) / 2, "weight_minus": (1 - value) / 2}
    if link_sites.loop_parities:
        result["fixed_loop_parities"] = [
            {"links": list(links), "target": sign,
             "expectation": _real(_term_value(psi, link_sites, parity_term(graph, links)) / tensor_norm, "binary invariant")}
            for links, sign in link_sites.loop_parities]
    return result
