"""The report's link_id order: canonical endpoint IDs in ascending order.

Cut k partitions the first k links from all remaining links. Geometric IDs
and MPS positions coincide; other permutations are deliberately unsupported.
"""

from dataclasses import dataclass, field
from numbers import Integral

from .configurations import validate_configuration
from .geometry import LatticeGraph

ORDERING_STRATEGIES = ("link_id",)


@dataclass(frozen=True)
class LinkOrdering:
    graph: LatticeGraph
    mps_to_link: tuple[int, ...]
    name: str = "link_id"
    link_to_mps: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        order = tuple(self.mps_to_link)
        if (self.name != "link_id" or order != tuple(range(len(self.graph.links)))
                or any(isinstance(e, bool) or not isinstance(e, Integral) for e in order)):
            raise ValueError("Only the report's link_id ordering is supported")
        object.__setattr__(self, "mps_to_link", order)
        object.__setattr__(self, "link_to_mps", order)

    def __len__(self):
        return len(self.mps_to_link)

    def position_of(self, link_id):
        if (isinstance(link_id, bool) or not isinstance(link_id, Integral)
                or not 0 <= link_id < len(self)):
            raise ValueError("Invalid geometric link ID")
        return int(link_id)

    def to_mps_occupations(self, configuration):
        mask = validate_configuration(configuration, num_links=len(self))
        return tuple((mask >> e) & 1 for e in self.mps_to_link)

    def to_dict(self):
        return {"name": self.name, "mps_to_link": list(self.mps_to_link)}


def make_link_ordering(graph, strategy="link_id"):
    return LinkOrdering(graph, tuple(range(len(graph.links))), strategy)
