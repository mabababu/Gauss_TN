"""Local triangular-QDM terms on four cyclically ordered rhombus links.

F = |1010><0101| + |0101><1010|
P = |1010><1010| + |0101><0101|
h = -t*F + v*P

The explicit P is defined on the entire four-link Hilbert space. It must not be
replaced by n0*n2+n1*n3 there: that expression also counts forbidden patterns.
No Gauss projection, global Hamiltonian or sector choice is performed here.
"""

from collections.abc import Sequence
from math import isfinite
from numbers import Real

import numpy as np

from ..operators import ProductTerm, _validate_link_ids
from ..geometry import LatticeGraph

_LOCAL_LINKS = (0, 1, 2, 3)


def _rhombus_links(link_ids: Sequence[int]) -> tuple[int, ...]:
    links = _validate_link_ids(link_ids)
    if len(links) != 4:
        raise ValueError("a rhombus requires four distinct links in cyclic order")
    return links


def _coupling(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def resonance_terms(link_ids: Sequence[int] = _LOCAL_LINKS) -> tuple[ProductTerm, ...]:
    """Product representation of F; pass graph.rhombi[p].links without sorting."""
    links = _rhombus_links(link_ids)
    return tuple(ProductTerm(1.0, tuple(zip(links, names))) for names in (
        ("d_dag", "d", "d_dag", "d"),
        ("d", "d_dag", "d", "d_dag"),
    ))


def flippability_terms(link_ids: Sequence[int] = _LOCAL_LINKS) -> tuple[ProductTerm, ...]:
    """Product representation of P, including explicit empty-link projectors."""
    links = _rhombus_links(link_ids)
    return tuple(ProductTerm(1.0, tuple(zip(links, names))) for names in (
        ("n", "vacancy", "n", "vacancy"),
        ("vacancy", "n", "vacancy", "n"),
    ))


def rhombus_terms(
    link_ids: Sequence[int] = _LOCAL_LINKS, *, t: float = 1.0, v: float = 0.0,
) -> tuple[ProductTerm, ...]:
    """Return the four product terms of -t*F+v*P on geometric link IDs.

    The intended QDM convention is t>0; t=0 also permits classical-limit checks.
    Finite real couplings are accepted without rescaling or taking absolute values.
    """
    t, v = _coupling(t, "t"), _coupling(v, "v")
    return tuple(ProductTerm(-t * term.coefficient, term.factors)
                 for term in resonance_terms(link_ids)) + tuple(
        ProductTerm(v * term.coefficient, term.factors)
        for term in flippability_terms(link_ids)
    )


def hamiltonian_terms(graph: LatticeGraph, *, t: float = 1.0, v: float = 0.0, constraints=None) -> tuple[ProductTerm, ...]:
    """All QDM terms on geometric link IDs; no ordering or solver dependency."""
    t, v = _coupling(t, "t"), _coupling(v, "v")
    if constraints is not None:
        constraints.validate_graph(graph)
    # Every term of a rhombus touching N_x=0 annihilates the exact physical
    # space. Removing these zero terms exposes its additional binary invariants.
    return tuple(term for cycle in graph.rhombi
                 if constraints is None or all(constraints.targets[x] != 0 for x in cycle.vertices)
                 for term in rhombus_terms(cycle.links, t=t, v=v))
