"""Immutable lattice records with explicit periodic images.

IDs are dense indices into the corresponding tuples. Link endpoints are sorted
by vertex ID. ``image_shift`` translates the *second* endpoint in integer lattice
coordinates, not in Cartesian coordinates and not in numbers of windings.
For example, (0, -Ly) is one negative transverse winding on a cylinder.
"""

from dataclasses import dataclass, field
from math import isfinite
from types import MappingProxyType
from typing import Mapping

Coordinate = tuple[int, int]
Position = tuple[float, float]


def _integer_pair(value: Coordinate) -> bool:
    return len(value) == 2 and all(type(x) is int for x in value)


@dataclass(frozen=True)
class Vertex:
    id: int
    coordinate: Coordinate
    position: Position


@dataclass(frozen=True)
class Link:
    id: int
    vertices: tuple[int, int]
    image_shift: Coordinate = (0, 0)
    direction: str = ""


@dataclass(frozen=True)
class Cycle:
    """A simple, contractible cycle in boundary order.

    Link k joins vertex k to vertex (k+1) modulo the cycle length.
    ``image_shifts`` unwraps each vertex into the same geometric polygon.
    ``kind`` and ``orientation`` are geometric labels, not Hamiltonian terms.
    """

    id: int
    vertices: tuple[int, ...]
    links: tuple[int, ...]
    image_shifts: tuple[Coordinate, ...]
    kind: str = ""
    orientation: str = ""


@dataclass(frozen=True)
class LatticeGraph:
    vertices: tuple[Vertex, ...]
    links: tuple[Link, ...]
    cycles: tuple[Cycle, ...] = ()
    basis_vectors: tuple[Position, Position] = ((1.0, 0.0), (0.0, 1.0))
    periods: tuple[int | None, int | None] = (None, None)
    name: str = ""
    _incidence: tuple[tuple[int, ...], ...] = field(init=False, repr=False)
    _coordinate_ids: Mapping[Coordinate, int] = field(init=False, repr=False,
                                                   compare=False)

    def __post_init__(self) -> None:
        for records, label in ((self.vertices, "vertex"), (self.links, "link"),
                               (self.cycles, "cycle")):
            if tuple(r.id for r in records) != tuple(range(len(records))):
                raise ValueError(f"{label} IDs must be ordered and contiguous from zero")
        if len(self.periods) != 2 or any(
            p is not None and (type(p) is not int or p <= 0) for p in self.periods
        ):
            raise ValueError("periods must contain two positive integers or None")
        if len(self.basis_vectors) != 2 or any(
            len(v) != 2 or not all(isfinite(x) for x in v)
            for v in self.basis_vectors
        ):
            raise ValueError("basis_vectors must contain two finite 2D vectors")
        a, b = self.basis_vectors
        if a[0] * b[1] - a[1] * b[0] == 0:
            raise ValueError("basis vectors must be linearly independent")

        coordinate_ids: dict[Coordinate, int] = {}
        for vertex in self.vertices:
            if not _integer_pair(vertex.coordinate):
                raise ValueError("vertex coordinates must be integer pairs")
            if vertex.coordinate in coordinate_ids:
                raise ValueError("vertex coordinates must be unique")
            if len(vertex.position) != 2 or not all(isfinite(x) for x in vertex.position):
                raise ValueError("vertex positions must be finite 2D coordinates")
            coordinate_ids[vertex.coordinate] = vertex.id

        incidence: list[list[int]] = [[] for _ in self.vertices]
        link_keys = set()
        for link in self.links:
            if len(link.vertices) != 2:
                raise ValueError("a link must have two endpoints")
            u, v = link.vertices
            if not (0 <= u < v < len(self.vertices)):
                raise ValueError("link endpoints must be valid, distinct and sorted")
            self._validate_shift(link.image_shift)
            key = (link.vertices, link.image_shift)
            if key in link_keys:
                raise ValueError("duplicate link")
            link_keys.add(key)
            incidence[u].append(link.id)
            incidence[v].append(link.id)

        cycle_keys = set()
        for cycle in self.cycles:
            n = len(cycle.vertices)
            if n < 3 or len(cycle.links) != n or len(cycle.image_shifts) != n:
                raise ValueError("cycle vertices, links and image shifts must match")
            if len(set(cycle.vertices)) != n or len(set(cycle.links)) != n:
                raise ValueError("a simple cycle cannot repeat vertices or links")
            if any(v < 0 or v >= len(self.vertices) for v in cycle.vertices):
                raise ValueError("invalid cycle vertex")
            if any(e < 0 or e >= len(self.links) for e in cycle.links):
                raise ValueError("invalid cycle link")
            for shift in cycle.image_shifts:
                self._validate_shift(shift)
            for k, edge_id in enumerate(cycle.links):
                j = (k + 1) % n
                u, v = cycle.vertices[k], cycle.vertices[j]
                link = self.links[edge_id]
                if link.vertices != tuple(sorted((u, v))):
                    raise ValueError("cycle links must follow cyclic vertex order")
                sign = 1 if u < v else -1
                shift = tuple(sign * (cycle.image_shifts[j][d]
                                      - cycle.image_shifts[k][d]) for d in range(2))
                if shift != link.image_shift:
                    raise ValueError("cycle images disagree with link images")
            key = tuple(sorted(cycle.links))
            if key in cycle_keys:
                raise ValueError("duplicate cycle boundary")
            cycle_keys.add(key)

        object.__setattr__(self, "_incidence", tuple(tuple(es) for es in incidence))
        object.__setattr__(self, "_coordinate_ids", MappingProxyType(coordinate_ids))

    def _validate_shift(self, shift: Coordinate) -> None:
        if not _integer_pair(shift):
            raise ValueError("image shifts must be integer pairs")
        for value, period in zip(shift, self.periods):
            if (period is None and value != 0) or (period is not None and value % period):
                raise ValueError("image shift must be a multiple of the corresponding period")

    @property
    def rhombi(self) -> tuple[Cycle, ...]:
        return tuple(cycle for cycle in self.cycles if cycle.kind == "rhombus")

    def vertex_id(self, coordinate: Coordinate) -> int:
        """Look up an actual stored vertex; does not wrap coordinates implicitly."""
        return self._coordinate_ids[coordinate]

    def incident_links(self, vertex_id: int) -> tuple[int, ...]:
        if not 0 <= vertex_id < len(self.vertices):
            raise IndexError("vertex ID out of range")
        return self._incidence[vertex_id]
