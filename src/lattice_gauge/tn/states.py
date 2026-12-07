"""Exact-constraint initial states from counter automata, without ED enumeration."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from tenpy.linalg import np_conserved as npc
from tenpy.networks.mps import MPS

from ..automaton import ConstraintAutomaton
from ..configurations import _integer
from .sites import LinkSiteSet, make_link_sites


@dataclass(frozen=True)
class InitialMPS:
    psi: MPS
    link_sites: LinkSiteSet
    automaton: ConstraintAutomaton
    truncation_error: float


def make_constraint_mps(
    automaton: ConstraintAutomaton, *, link_sites: LinkSiteSet | None = None,
    chi_max: int | None = None, svd_min: float = 0.0,
    weight_strength: float = 0.0, seed: int = 0,
) -> InitialMPS:
    """Normalize a counter state, optionally weighting links and truncating sectors.

    With weight_strength=0 every configuration has path amplitude one before
    normalization. Otherwise a seeded positive link filter changes amplitudes.
    Compression can remove configurations/sectors and changes
    amplitudes, but never the exact target counts. The reported truncation
    error is TeNPy's accumulated SVD discarded weight, not an energy error bar.
    Empty chains are supported by the automaton but cannot be TeNPy MPS.
    """
    if chi_max is not None:
        chi_max = _integer(chi_max, "chi_max")
        if not chi_max:
            raise ValueError("chi_max must be positive")
    if isinstance(svd_min, (bool, np.bool_)) or not isfinite(svd_min) or svd_min < 0:
        raise ValueError("svd_min must be finite and non-negative")
    if isinstance(weight_strength, (bool, np.bool_)) or not isfinite(weight_strength) or not 0 <= weight_strength <= 1:
        raise ValueError("weight_strength must be finite and in [0, 1]")
    seed = _integer(seed, "seed")
    if not len(automaton.ordering):
        raise ValueError("TeNPy MPS require at least one physical link")
    if link_sites is None:
        link_sites = make_link_sites(automaton.ordering, seam_sign=automaton.seam_sign, loop_parities=automaton.loop_parities)
    if (link_sites.ordering != automaton.ordering or link_sites.seam_sign != automaton.seam_sign
            or link_sites.loop_parities != automaton.loop_parities):
        raise ValueError("site set and automaton must use the same graph and ordering")
    virtual = [npc.LegCharge.from_qflat(link_sites.chinfo, np.asarray(layer, dtype=np.int64))
               for layer in automaton.states]
    tensors = []
    # Positive diagonal link filters produce reproducible, nonuniform starts
    # with full support before truncation and exactly the same Gauss targets.
    biases = np.random.default_rng(seed).uniform(-1., 1., len(link_sites)) * weight_strength
    for p, site in enumerate(link_sites.sites):
        # Sparse block insertion avoids a dense width_left * 2 * width_right array.
        tensor = npc.zeros([virtual[p], site.leg, virtual[p + 1].conj()],
                           labels=["vL", "p", "vR"])
        for edge in automaton.transitions[p]:
            tensor[edge.left, site.state_index(str(edge.occupation)), edge.right] = np.exp(biases[p] * edge.occupation)
        tensors.append(tensor)
    psi = MPS(list(link_sites.sites), tensors,
              [np.ones(len(layer)) for layer in automaton.states], form=None,
              bc="finite", unit_cell_width=len(link_sites))
    if psi.L > 1:
        psi.canonical_form(renormalize=True, cutoff=0.0)
    else:
        # With distinct endpoints a feasible one-link problem has one path.
        psi.form = [(0.0, 1.0)]
    psi.norm = 1.0
    discarded = 0.0
    if psi.L > 1 and (chi_max is not None or svd_min > 0):
        truncation = {"svd_min": float(svd_min) if svd_min > 0 else None,
                      "chi_max": chi_max, "trunc_cut": None}
        discarded = float(psi.compress_svd(truncation).eps)
        # Strong truncation changes left environments. Restore canonical form
        # before exposing the state to expectation-value routines.
        psi.canonical_form(renormalize=True, cutoff=0.0)
        psi.norm = 1.0
    psi.test_sanity()
    np.testing.assert_array_equal(psi.get_total_charge(only_physical_legs=True),
                                  link_sites.target_charge(automaton.constraints))
    return InitialMPS(psi, link_sites, automaton, discarded)
