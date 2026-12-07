"""Validated JSON configuration for the initial triangular-QDM experiments."""

from dataclasses import asdict, dataclass, field
from math import isfinite

from ..configurations import _integer
from ..constraints import VertexConstraints
from ..geometry import triangular_lattice
from ..models.qdm import _coupling
from ..ordering import ORDERING_STRATEGIES, make_link_ordering


@dataclass(frozen=True)
class GeometryConfig:
    lx: int = 4
    ly: int = 4
    periodic_y: bool = True

    def __post_init__(self):
        if type(self.periodic_y) is not bool:
            raise ValueError("periodic_y must be a boolean")
        triangular_lattice(self.lx, self.ly, periodic_y=self.periodic_y)

    def build(self):
        return triangular_lattice(self.lx, self.ly, periodic_y=self.periodic_y)


@dataclass(frozen=True)
class InitializationConfig:
    chi_max: int | None = None
    svd_min: float = 0.0
    max_states_per_cut: int = 100_000
    max_transitions: int = 2_000_000
    weight_strength: float = 0.0

    def __post_init__(self):
        for key in ("chi_max", "max_states_per_cut", "max_transitions"):
            value = getattr(self, key)
            if value is None and key == "chi_max":
                continue
            if not _integer(value, key):
                raise ValueError(f"{key} must be positive")
        if isinstance(self.svd_min, bool) or not isfinite(self.svd_min) or self.svd_min < 0:
            raise ValueError("svd_min must be finite and non-negative")
        if (isinstance(self.weight_strength, bool) or not isfinite(self.weight_strength)
                or not 0 <= self.weight_strength <= 1):
            raise ValueError("weight_strength must be finite and in [0, 1]")


@dataclass(frozen=True)
class ExperimentConfig:
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    initialization: InitializationConfig = field(default_factory=InitializationConfig)
    ordering: str = "link_id"
    monomers: tuple[int, ...] = ()
    t: float = 1.0
    v: float = 1.0
    threads: int = 1
    seed: int = 0
    seam_sign: int | None = None
    loop_parities: tuple = ()

    def __post_init__(self):
        if not isinstance(self.geometry, GeometryConfig) or not isinstance(self.initialization, InitializationConfig):
            raise ValueError("geometry and initialization must be configuration objects")
        if self.ordering not in ORDERING_STRATEGIES:
            raise ValueError(f"unknown ordering {self.ordering!r}")
        if self.seam_sign is not None:
            if type(self.seam_sign) is not int or self.seam_sign not in (-1, 1) or not self.geometry.periodic_y:
                raise ValueError("seam_sign must be+1/-1 on a cylinder orNone")
        loops = []
        for links, sign in self.loop_parities:
            links = tuple(sorted(_integer(e, "parity link") for e in links))
            if (not links or len(set(links)) != len(links) or max(links) >= len(self.geometry.build().links)
                    or type(sign) is not int or sign not in (-1, 1)):
                raise ValueError("invalid loop parity constraint")
            loops.append((links, sign))
        if len({links for links, _ in loops}) != len(loops):
            raise ValueError("duplicate loop parity constraints")
        object.__setattr__(self, "loop_parities", tuple(loops))
        monomers = tuple(_integer(v, "monomer vertex") for v in self.monomers)
        VertexConstraints.with_monomers(self.geometry.build(), monomers)
        object.__setattr__(self, "monomers", tuple(sorted(monomers)))
        object.__setattr__(self, "t", _coupling(self.t, "t"))
        object.__setattr__(self, "v", _coupling(self.v, "v"))
        if not _integer(self.threads, "threads"):
            raise ValueError("threads must be positive")
        _integer(self.seed, "seed")

    def make_problem(self):
        graph = self.geometry.build()
        return make_link_ordering(graph, self.ordering), VertexConstraints.with_monomers(graph, self.monomers)

    def to_dict(self) -> dict:
        record = asdict(self)
        record["monomers"] = list(self.monomers)
        if self.seam_sign is None:
            record.pop("seam_sign")
        if not self.loop_parities:
            record.pop("loop_parities")
        else:
            record["loop_parities"] = [[list(links), sign] for links, sign in self.loop_parities]
        return record

    @classmethod
    def from_dict(cls, record: dict):
        data = dict(record)
        data["geometry"] = GeometryConfig(**data.get("geometry", {}))
        data["initialization"] = InitializationConfig(**data.get("initialization", {}))
        return cls(**data)
