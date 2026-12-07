"""Full vertex-number charge vectors, with no tensor-network backend dependency."""

from numbers import Integral

import numpy as np

from ..constraints import VertexConstraints
from ..geometry import LatticeGraph


def vertex_charge_names(graph: LatticeGraph) -> tuple[str, ...]:
    """One fixed U(1) number label per geometric vertex, including isolated ones."""
    return tuple(f"N_{vertex.id}" for vertex in graph.vertices)


def link_state_charges(graph: LatticeGraph, link_id: int) -> np.ndarray:
    """Return the 2 x Nv table q(|0>)=0, q(|1>)=e_x+e_y.

    Rows are occupations 0,1; columns are geometric vertex IDs. Each call returns
    an independent integer array. Link image shifts do not add extra endpoints.
    """
    if isinstance(link_id, (bool, np.bool_)) or not isinstance(link_id, Integral):
        raise ValueError("link ID must be an integer")
    if not 0 <= link_id < len(graph.links):
        raise IndexError("link ID out of range")
    charges = np.zeros((2, len(graph.vertices)), dtype=np.int64)
    charges[1, list(graph.links[int(link_id)].vertices)] = 1
    return charges


def target_charge_vector(graph: LatticeGraph, constraints: VertexConstraints) -> np.ndarray:
    """Return b in the same vertex basis, without claiming that a covering exists.

    The charge vector is not reduced modulo two. Monomers change b, not the
    physical link basis. Feasibility belongs to the constrained state builder.
    """
    constraints.validate_graph(graph)
    return np.array(constraints.targets, dtype=np.int64)
