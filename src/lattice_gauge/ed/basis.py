"""Enumerate fully packed dimers as perfect matchings after removing monomers.

This combinatorial algorithm uses graph incidence and exact number targets. It
does not use the QDM operator-product implementation, rhombus connectivity, or a
tensor-network backend, and retains frozen and disconnected flip components.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from ..configurations import _integer, validate_configuration
from ..constraints import VertexConstraints
from ..geometry import LatticeGraph


class BasisSizeLimitExceeded(RuntimeError):
    """Enumeration was stopped before a complete ED basis could be collected."""


def iter_dimer_configurations(
    graph: LatticeGraph, constraints: VertexConstraints | None = None,
) -> Iterator[int]:
    """Yield each matching once, in deterministic recursive order.

    The first unmatched vertex is paired with each available neighbor in turn.
    Monomer vertices are absent from this matching problem. An impossible sector
    yields no configurations; no exception or unphysical fallback is introduced.
    This lazy iterator has no size cap. Validation occurs when iteration starts.
    """
    constraints = constraints if constraints is not None else VertexConstraints.fully_packed(graph)
    constraints.validate_graph(graph)
    if any(b not in (0, 1) for b in constraints.targets):
        raise NotImplementedError("perfect-matching enumeration requires targets 0 or 1")
    unmatched = sum(1 << v for v, b in enumerate(constraints.targets) if b == 1)
    if unmatched.bit_count() % 2:
        return
    neighbors = tuple(tuple((link_id, graph.links[link_id].vertices[1]
                            if graph.links[link_id].vertices[0] == vertex.id
                            else graph.links[link_id].vertices[0])
                           for link_id in graph.incident_links(vertex.id))
                      for vertex in graph.vertices)

    def search(remaining: int, configuration: int) -> Iterator[int]:
        if remaining == 0:
            yield configuration
            return
        first_bit = remaining & -remaining
        vertex_id = first_bit.bit_length() - 1
        rest = remaining ^ first_bit
        for link_id, neighbor_id in neighbors[vertex_id]:
            neighbor_bit = 1 << neighbor_id
            if rest & neighbor_bit:
                yield from search(rest ^ neighbor_bit, configuration | (1 << link_id))

    yield from search(unmatched, 0)


@dataclass(frozen=True)
class DimerBasis:
    """Validated configurations and a read-only map from masks to basis indices.

    Configurations are sorted by numeric mask. Direct construction validates
    supplied states but does not establish completeness; use enumerate_dimer_basis
    for a complete basis of the specified exact-number sector.
    """

    graph: LatticeGraph
    constraints: VertexConstraints
    configurations: tuple[int, ...]
    index_by_mask: Mapping[int, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.constraints.validate_graph(self.graph)
        states = tuple(validate_configuration(c, num_links=len(self.graph.links))
                       for c in self.configurations)
        if len(set(states)) != len(states):
            raise ValueError("basis contains duplicate configurations")
        if any(not self.constraints.is_satisfied(self.graph, c) for c in states):
            raise ValueError("basis contains a configuration that violates its constraints")
        states = tuple(sorted(states))
        object.__setattr__(self, "configurations", states)
        object.__setattr__(self, "index_by_mask", MappingProxyType(
            {mask: index for index, mask in enumerate(states)}))

    def __len__(self) -> int:
        return len(self.configurations)

    def __iter__(self) -> Iterator[int]:
        return iter(self.configurations)

    def state_index(self, configuration: int) -> int:
        """Return the basis index; a well-formed absent configuration raises KeyError."""
        mask = validate_configuration(configuration, num_links=len(self.graph.links))
        return self.index_by_mask[mask]


def enumerate_dimer_basis(
    graph: LatticeGraph, constraints: VertexConstraints | None = None,
    *, max_states: int | None = 1_000_000,
) -> DimerBasis:
    """Collect a complete matching basis, including every flip component.

    Exceeding max_states raises BasisSizeLimitExceeded rather than returning a
    truncated basis. Set max_states=None explicitly for an unlimited collection.
    The limit counts stored states, not search nodes or elapsed time.
    """
    if max_states is not None:
        max_states = _integer(max_states, "max_states")
        if max_states == 0:
            raise ValueError("max_states must be positive or None")
    constraints = constraints if constraints is not None else VertexConstraints.fully_packed(graph)
    states = []
    for state in iter_dimer_configurations(graph, constraints):
        if max_states is not None and len(states) >= max_states:
            raise BasisSizeLimitExceeded(
                f"physical basis exceeds max_states={max_states}; no complete basis returned")
        states.append(state)
    return DimerBasis(graph, constraints, tuple(states))
