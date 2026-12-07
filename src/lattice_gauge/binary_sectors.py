"""Binary invariants of the physically allowed local rhombus flips.

Gaussian elimination over GF(2) uses only geometry and exact N_x=0 constraints.
It does not enumerate coverings, diagonalize a Hamiltonian or infer eigenstates.
Nonlinear fragmentation inside one binary sector can still remain.
"""

from .gauge import seam_links


def _insert(pivots, vector):
    while vector:
        index = vector.bit_length() - 1
        if index not in pivots:
            pivots[index] = vector
            return True
        vector ^= pivots[index]
    return False


def independent_binary_loops(graph, constraints):
    """Independent variable Z2 charges, modulo fixed vertex/monomer parities.

    The first returned support is the conventional cylinder seam. Each further
    support is a conserved binary product in the same exact physical space.
    They need not be simple geometric loops and need not label every component.
    """
    constraints.validate_graph(graph)
    if graph.periods[0] is not None or graph.periods[1] is None:
        raise ValueError("binary cylinder sectors require openx/periodicy")
    zero_vertices = {x for x, target in enumerate(constraints.targets) if target == 0}
    rows = {}
    for cycle in graph.rhombi:
        if not zero_vertices.intersection(cycle.vertices):
            _insert(rows, sum(1 << e for e in cycle.links))
    nullspace = []
    for free in range(len(graph.links)):
        if free in rows:
            continue
        support = 1 << free
        for pivot, row in sorted(rows.items()):
            if (support & row).bit_count() % 2:
                support |= 1 << pivot
        if any((support & row).bit_count() % 2 for row in rows.values()):
            raise RuntimeError("invalid flip-nullspace basis")
        nullspace.append(support)
    known = {}
    for vertex in graph.vertices:
        _insert(known, sum(1 << e for e in graph.incident_links(vertex.id)))
    for vertex in zero_vertices:
        for edge in graph.incident_links(vertex):
            _insert(known, 1 << edge)
    seam = sum(1 << e for e in seam_links(graph))
    selected = []
    for support in [seam] + nullspace:
        if _insert(known, support):
            selected.append(tuple(e for e in range(len(graph.links)) if support & (1 << e)))
    if not selected or selected[0] != tuple(seam_links(graph)):
        raise RuntimeError("cylinder seam is not an independent variable charge")
    return tuple(selected)
