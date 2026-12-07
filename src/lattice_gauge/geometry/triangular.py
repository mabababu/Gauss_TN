"""Triangular patches and cylinders with all elementary rhombus orientations."""

from itertools import combinations
from math import sqrt

from .graph import Coordinate, Cycle, LatticeGraph, Link, Vertex

_DIRECTIONS = (("a1", (1, 0)), ("a2", (0, 1)), ("a1-a2", (1, -1)))
_BASIS = ((1.0, 0.0), (0.5, sqrt(3) / 2))


def triangular_lattice(lx: int, ly: int, *, periodic_y: bool = True) -> LatticeGraph:
    """Build a lattice open in x and optionally periodic in y.

    Vertex ID = i*ly+j. Links are sorted by canonical endpoint IDs; cycles are
    sorted by their boundary-link sets. These conventions are deterministic and
    independent of a later MPS ordering. Periodic ly<4 is deliberately excluded:
    small circumferences require separate treatment of coincident edges/cycles.
    Open patches accept any positive sizes, including a single row or column.
    """
    if any(type(n) is not int or n <= 0 for n in (lx, ly)):
        raise ValueError("lx and ly must be positive integers")
    if type(periodic_y) is not bool:
        raise ValueError("periodic_y must be a boolean")
    if periodic_y and ly < 4:
        raise ValueError("periodic cylinders require ly >= 4")

    vertices = tuple(
        Vertex(i * ly + j, (i, j), (i + j / 2, j * sqrt(3) / 2))
        for i in range(lx) for j in range(ly)
    )

    def resolve(i: int, j: int) -> tuple[int, Coordinate] | None:
        if not 0 <= i < lx or (not periodic_y and not 0 <= j < ly):
            return None
        wrapped_j = j % ly if periodic_y else j
        return i * ly + wrapped_j, (0, j - wrapped_j)

    edges: dict[tuple[int, int], tuple[Coordinate, str]] = {}
    for vertex in vertices:
        i, j = vertex.coordinate
        for direction, (di, dj) in _DIRECTIONS:
            target = resolve(i + di, j + dj)
            if target is None:
                continue
            v, shift = target
            u = vertex.id
            if u > v:
                u, v = v, u
                shift = (-shift[0], -shift[1])
            if (u, v) in edges:
                raise ValueError("geometry contains coincident nearest-neighbor links")
            edges[u, v] = (shift, direction)

    links = tuple(
        Link(k, endpoints, *edges[endpoints])
        for k, endpoints in enumerate(sorted(edges))
    )
    link_ids = {link.vertices: link.id for link in links}
    boundaries: dict[tuple[int, ...], Cycle] = {}
    for vertex in vertices:
        i, j = vertex.coordinate
        for (name_u, u), (name_v, v) in combinations(_DIRECTIONS, 2):
            # The same cyclic order is used for vertices, links and image shifts.
            corners = (resolve(i, j), resolve(i + u[0], j + u[1]),
                       resolve(i + u[0] + v[0], j + u[1] + v[1]),
                       resolve(i + v[0], j + v[1]))
            if any(corner is None for corner in corners):
                continue
            ids = tuple(corner[0] for corner in corners)
            if len(set(ids)) != 4:
                continue
            edge_keys = tuple(tuple(sorted((ids[k], ids[(k + 1) % 4])))
                              for k in range(4))
            if any(key not in link_ids for key in edge_keys):
                continue
            boundary = tuple(link_ids[key] for key in edge_keys)
            key = tuple(sorted(boundary))
            if key in boundaries:
                raise ValueError("duplicate rhombus generated")
            boundaries[key] = Cycle(
                id=0, vertices=ids, links=boundary,
                image_shifts=tuple(corner[1] for corner in corners),
                kind="rhombus", orientation=f"{name_u}, {name_v}",
            )

    cycles = tuple(
        Cycle(k, c.vertices, c.links, c.image_shifts, c.kind, c.orientation)
        for k, key in enumerate(sorted(boundaries)) for c in (boundaries[key],)
    )
    return LatticeGraph(vertices, links, cycles, _BASIS,
                        (None, ly if periodic_y else None), "triangular")
