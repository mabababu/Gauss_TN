"""Exact local number constraints N_x=b_x, independent of solvers and geometry construction."""

from collections.abc import Iterable
from dataclasses import dataclass

from .configurations import _integer, occupied_links
from .geometry import LatticeGraph


def vertex_occupations(graph: LatticeGraph, configuration: int) -> tuple[int, ...]:
    """Count occupied incident links, including the actual links at open boundaries."""
    counts = [0] * len(graph.vertices)
    for link_id in occupied_links(configuration, num_links=len(graph.links)):
        u, v = graph.links[link_id].vertices
        counts[u] += 1
        counts[v] += 1
    return tuple(counts)


@dataclass(frozen=True)
class VertexConstraints:
    """A prescribed exact occupation at every vertex, indexed by geometric ID.

    Targets are non-negative integers; parity-only constraints are a different
    rule and are not represented by this class. A well-defined target pattern
    may have no configurations on a particular graph. The matching enumerator
    currently implements targets 0/1, while number checks also work for larger b.
    """

    targets: tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", tuple(_integer(b, "target occupation")
                                                 for b in self.targets))

    @classmethod
    def fully_packed(cls, graph: LatticeGraph) -> "VertexConstraints":
        return cls((1,) * len(graph.vertices))

    @classmethod
    def with_monomers(
        cls, graph: LatticeGraph, vertices: Iterable[int],
    ) -> "VertexConstraints":
        """Set b=0 at specified vertex IDs, b=1 elsewhere.

        Any number of fixed monomers may be specified. Feasibility is decided by
        the matching problem; odd uncovered counts are not malformed input.
        """
        ids = tuple(_integer(v, "monomer vertex ID") for v in vertices)
        if len(set(ids)) != len(ids):
            raise ValueError("monomer vertex IDs must be distinct")
        if any(v >= len(graph.vertices) for v in ids):
            raise ValueError("monomer vertex ID outside the graph")
        targets = [1] * len(graph.vertices)
        for vertex_id in ids:
            targets[vertex_id] = 0
        return cls(tuple(targets))


    def validate_graph(self, graph: LatticeGraph) -> None:
        if len(self.targets) != len(graph.vertices):
            raise ValueError("constraint targets must match the number of graph vertices")

    def gauss_values(self, graph: LatticeGraph, configuration: int) -> tuple[int, ...]:
        """Return N_x-b_x for a basis configuration; malformed masks raise ValueError."""
        self.validate_graph(graph)
        return tuple(n - b for n, b in zip(vertex_occupations(graph, configuration),
                                           self.targets))

    def is_satisfied(self, graph: LatticeGraph, configuration: int) -> bool:
        return all(g == 0 for g in self.gauss_values(graph, configuration))
