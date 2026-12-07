"""Exact conserved-cylinder-parity projections of finite link MPS."""

import numpy as np

from ..gauge import seam_links
from ..observables.mps import gauge_observables


def project_seam(psi, sites, constraints, sign):
    """Return normalized P_sign psi and its probability, P=(I+sign W)/2.

    The input is never mutated. No rank cap or SVD cutoff is introduced;
    physical bond dimensions can increase. An absent sector is not invented.
    """
    if type(sign) is not int or sign not in (-1, 1):
        raise ValueError("seam eigenvalue must be +1 or -1")
    graph = sites.ordering.graph
    if graph.periods[0] is not None or graph.periods[1] is None:
        raise ValueError("seam projection requires a cylinder open in x and periodic in y")
    observed = gauge_observables(psi, sites, constraints)["seam"]["expectation"]
    weight = (1. + sign * observed) / 2
    if not np.isfinite(weight) or weight < 1.e-12:
        raise ValueError("requested seam sector has negligible support in the input state")
    original = psi.copy()
    original.norm = 1.
    twisted = original.copy()
    for link in seam_links(graph):
        twisted.apply_local_op(sites.ordering.position_of(link), "Z", unitary=True, cutoff=0.)
    projected = original.add(twisted, .5, .5 * sign, cutoff=0.)
    projected.canonical_form(renormalize=True, cutoff=0.)
    projected.norm = 1.
    measured = gauge_observables(projected, sites, constraints)["seam"]["expectation"]
    if abs(measured - sign) > 1.e-9:
        raise RuntimeError("seam projection failed its independent parity measurement")
    return projected, weight
