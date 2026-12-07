"""Trimmed finite counter automata for exact vertex-number constraints.

No ED basis is enumerated: prefixes with identical count vectors share a state.
Cut k is after k physical links, as in LinkOrdering. All Nv components are
retained in this first implementation, including fixed completed components.
"""

from dataclasses import dataclass

from .configurations import _integer
from .constraints import VertexConstraints
from .ordering import LinkOrdering


class InfeasibleConstraintsError(ValueError):
    """There is no link occupation pattern with the requested vertex counts."""


class AutomatonSizeLimitExceeded(RuntimeError):
    """A resource limit was reached; no incomplete automaton is returned."""


@dataclass(frozen=True)
class CounterTransition:
    left: int
    occupation: int
    right: int


@dataclass(frozen=True)
class ConstraintAutomaton:
    ordering: LinkOrdering
    constraints: VertexConstraints
    states: tuple[tuple[tuple[int, ...], ...], ...]
    transitions: tuple[tuple[CounterTransition, ...], ...]
    forward_widths: tuple[int, ...]
    num_configurations: int
    seam_sign: int | None = None
    loop_parities: tuple = ()

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(len(layer) for layer in self.states)

    def to_dict(self) -> dict:
        result = {"representation": "full_vertex_counts", "widths": list(self.widths),
                "forward_widths": list(self.forward_widths),
                "transition_counts": [len(layer) for layer in self.transitions],
                # Decimal text avoids loss of precision in downstream JSON readers.
                "num_configurations": str(self.num_configurations)}
        if self.seam_sign is not None:
            result.update(representation="vertex_counts_plus_seam_parity", seam_sign=self.seam_sign)
        if self.loop_parities:
            result.update(representation="vertex_counts_plus_binary_invariants",
                          loop_parities=[[list(links), sign] for links, sign in self.loop_parities])
        return result


def build_constraint_automaton(
    ordering: LinkOrdering, constraints: VertexConstraints | None = None, *,
    max_states_per_cut: int = 100_000, max_transitions: int = 2_000_000,
    seam_sign: int | None = None,
    loop_parities: tuple = (),
) -> ConstraintAutomaton:
    """Build all reachable prefixes, then remove paths without a valid suffix.

    Limits apply to the forward search, before backward trimming. Counts b may
    exceed one; each individual link still has occupation 0/1. An impossible
    target raises InfeasibleConstraintsError, including isolated vertices with
    positive b. The empty graph with empty/zero targets has one vacuum path.
    """
    if seam_sign is not None or loop_parities:
        if seam_sign is not None and (type(seam_sign) is not int or seam_sign not in (-1, 1)):
            raise ValueError("seam_sign must be+1,-1 orNone")
        base = build_constraint_automaton(ordering, constraints, max_states_per_cut=max_states_per_cut,
                                           max_transitions=max_transitions)
        return _with_seam_parity(base, seam_sign, max_states_per_cut, max_transitions, loop_parities)
    graph = ordering.graph
    if constraints is None:
        constraints = VertexConstraints.fully_packed(graph)
    constraints.validate_graph(graph)
    max_states_per_cut = _integer(max_states_per_cut, "max_states_per_cut")
    max_transitions = _integer(max_transitions, "max_transitions")
    if not max_states_per_cut or not max_transitions:
        raise ValueError("automaton limits must be positive")
    target = constraints.targets
    remaining = [len(graph.incident_links(v.id)) for v in graph.vertices]
    if sum(target) % 2 or any(b > degree for b, degree in zip(target, remaining)):
        raise InfeasibleConstraintsError("vertex targets cannot be satisfied on this graph")
    zero = (0,) * len(target)
    layers = [(zero,)]
    edges = []
    transition_count = 0
    for position, link_id in enumerate(ordering.mps_to_link):
        endpoints = graph.links[link_id].vertices
        for vertex in endpoints:
            remaining[vertex] -= 1
        successors = set()
        raw_edges = []
        for left, counts in enumerate(layers[-1]):
            for n in (0, 1):
                nxt = list(counts)
                for vertex in endpoints:
                    nxt[vertex] += n
                if any(not nxt[v] <= target[v] <= nxt[v] + remaining[v] for v in endpoints):
                    continue
                successor = tuple(nxt)
                successors.add(successor)
                transition_count += 1
                if len(successors) > max_states_per_cut or transition_count > max_transitions:
                    raise AutomatonSizeLimitExceeded(
                        f"forward automaton limit exceeded after link position {position}; "
                        "increase limits or choose a narrower geometry/different ordering")
                raw_edges.append((left, n, successor))
        if not successors:
            raise InfeasibleConstraintsError("no complete configuration satisfies the vertex targets")
        layer = tuple(sorted(successors))
        lookup = {state: i for i, state in enumerate(layer)}
        edges.append(tuple(CounterTransition(left, n, lookup[right])
                           for left, n, right in raw_edges))
        layers.append(layer)
    # The degree bounds force the last layer to consist of the target vector.
    if layers[-1] != (target,):
        raise InfeasibleConstraintsError("target charge is unreachable")
    keep = [set() for _ in layers]
    keep[-1] = {0}
    for p in range(len(edges) - 1, -1, -1):
        keep[p] = {edge.left for edge in edges[p] if edge.right in keep[p + 1]}
    maps = [{old: new for new, old in enumerate(sorted(indices))} for indices in keep]
    trimmed_states = tuple(tuple(layer[i] for i in sorted(indices))
                           for layer, indices in zip(layers, keep))
    trimmed_edges = tuple(tuple(CounterTransition(maps[p][edge.left], edge.occupation,
                                                   maps[p + 1][edge.right])
                                for edge in layer if edge.right in keep[p + 1])
                          for p, layer in enumerate(edges))
    paths = [1]
    for p, layer in enumerate(trimmed_edges):
        next_paths = [0] * len(trimmed_states[p + 1])
        for edge in layer:
            next_paths[edge.right] += paths[edge.left]
        paths = next_paths
    return ConstraintAutomaton(ordering, constraints, trimmed_states, trimmed_edges,
                               tuple(map(len, layers)), paths[0])


def _with_seam_parity(base, sign, max_states, max_transitions, loop_parities=()):
    """Product of the counter automaton with an exact mod2 seam counter."""
    from .gauge import seam_links
    graph = base.ordering.graph
    if graph.periods[0] is not None or graph.periods[1] is None:
        raise ValueError("seam parity requires an open/periodic cylinder")
    loops = ([(tuple(seam_links(graph)), sign)] if sign is not None else []) + list(loop_parities)
    for links, target in loops:
        if type(target) is not int or target not in (-1, 1) or any(e < 0 or e >= len(graph.links) for e in links):
            raise ValueError("invalid binary invariant")
    layers, edges, count = [((0, (0,) * len(loops)),)], [], 0
    for p, transitions in enumerate(base.transitions):
        successors, raw = set(), []
        for left, (index, parity) in enumerate(layers[-1]):
            for edge in transitions:
                if edge.left != index:
                    continue
                nxt = (edge.right, tuple((bit + edge.occupation * (base.ordering.mps_to_link[p] in links)) % 2
                                        for bit, (links, _) in zip(parity, loops)))
                successors.add(nxt); raw.append((left, edge.occupation, nxt)); count += 1
        if len(successors) > max_states or count > max_transitions:
            raise AutomatonSizeLimitExceeded("seam-constrained automaton exceeds limits")
        layer = tuple(sorted(successors)); lookup = {v: i for i, v in enumerate(layer)}
        layers.append(layer)
        edges.append(tuple(CounterTransition(left, n, lookup[right]) for left, n, right in raw))
    target = (0, tuple((1 - target) // 2 for _, target in loops))
    if target not in layers[-1]:
        raise InfeasibleConstraintsError("requested seam sector is empty")
    keep = [set() for _ in layers]; keep[-1] = {layers[-1].index(target)}
    for p in range(len(edges) - 1, -1, -1):
        keep[p] = {e.left for e in edges[p] if e.right in keep[p + 1]}
    maps = [{old: new for new, old in enumerate(sorted(indices))} for indices in keep]
    states = tuple(tuple(base.states[p][layers[p][i][0]] + layers[p][i][1] for i in sorted(indices))
                   for p, indices in enumerate(keep))
    trimmed = tuple(tuple(CounterTransition(maps[p][e.left], e.occupation, maps[p + 1][e.right])
                          for e in layer if e.right in keep[p + 1]) for p, layer in enumerate(edges))
    paths = [1]
    for p, layer in enumerate(trimmed):
        following = [0] * len(states[p + 1])
        for edge in layer:
            following[edge.right] += paths[edge.left]
        paths = following
    return ConstraintAutomaton(base.ordering, base.constraints, states, trimmed,
                               tuple(map(len, layers)), paths[0], sign, tuple(loop_parities))
