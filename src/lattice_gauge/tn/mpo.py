"""Translate geometric ProductTerms to finite, charge-neutral TeNPy MPOs."""

import numpy as np
from tenpy.networks.mpo import MPO, MPOGraph
from tenpy.networks.terms import TermList

from ..operators import ProductTerm
from .sites import LinkSiteSet


def ordered_factors(link_sites: LinkSiteSet, term: ProductTerm) -> list[tuple[str, int]]:
    """Sort operators together with their sites; retain original geometric IDs."""
    factors = []
    for link_id, name in term.factors:
        position = link_sites.ordering.position_of(link_id)
        if name == "X":
            raise ValueError("expand X=d+d_dag into definite-charge ProductTerms first")
        link_sites.sites[position].get_op(name)  # validate backend operator
        factors.append((name, position))
    return sorted(factors, key=lambda factor: factor[1])


def build_mpo(link_sites: LinkSiteSet, terms) -> MPO:
    """Build a sum once, without adding implicit Hermitian conjugates.

    Every nonzero ProductTerm must have zero net vertex charge. Constants and
    the zero Hamiltonian are supported. This adapter does not assume QDM, or
    project away invalid configurations; the MPS supplies the physical sector.
    The geometry metadata for this adapter uses abstract link-chain positions.
    """
    if not len(link_sites):
        raise ValueError("an MPO needs at least one physical link")
    products, strengths = [], []
    for term in terms:
        factors = ordered_factors(link_sites, term)
        if term.coefficient == 0:
            continue
        delta = np.zeros(link_sites.chinfo.qnumber, dtype=np.int64)
        for name, position in factors:
            delta += link_sites.sites[position].get_op(name).qtotal
        if np.any(link_sites.chinfo.make_valid(delta)):
            raise ValueError("each MPO product term must conserve every vertex charge")
        products.append(factors or [("Id", 0)])
        strengths.append(term.coefficient)
    is_zero = not products
    if is_zero:
        products, strengths = [[("Id", 0)]], [1.0]
    graph = MPOGraph.from_term_list(TermList(products, strengths), list(link_sites.sites),
                                    bc="finite", unit_cell_width=len(link_sites))
    mpo = graph.build_MPO()
    if is_zero:
        # Keep the well-defined neutral virtual legs even for an empty sum.
        first = mpo.get_W(0)
        first *= 0.0
    mpo.test_sanity()
    return mpo
