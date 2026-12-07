"""Gauge operators in the hard-core dimer link space, independent of TeNPy.

The exact number constraint is stronger than its Z2 parity consequence. The
seam operator labels one conserved cylinder parity, not every flip component.
"""

from .operators import ProductTerm, _validate_link_ids


def star_term(graph, vertex: int) -> ProductTerm:
    """A_x = product_{links incident x} Z_l = (-1)**N_x."""
    return parity_term(graph, graph.incident_links(vertex))


def parity_term(graph, links) -> ProductTerm:
    links = _validate_link_ids(tuple(links))
    if any(e >= len(graph.links) for e in links):
        raise ValueError("parity support outside graph")
    return ProductTerm(1., tuple((e, "Z") for e in links))


def seam_links(graph) -> tuple[int, ...]:
    """Links crossing the chosen transverse periodic seam of an open cylinder.

    The dual cut runs between the two open ends. A contractible rhombus meets
    this cut an even number of times. No analogous sector is claimed on a patch.
    """
    if graph.periods[0] is not None or graph.periods[1] is None:
        raise ValueError("seam parity requires an open-x, periodic-y cylinder")
    return tuple(e.id for e in graph.links if e.image_shift[1] != 0)
