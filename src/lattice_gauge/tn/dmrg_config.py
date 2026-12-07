"""Backend-independent, serializable controls for finite two-site DMRG."""

from dataclasses import asdict, dataclass
from math import isfinite
from numbers import Real

from ..configurations import _integer


@dataclass(frozen=True)
class DMRGConfig:
    chi_schedule: tuple[int, ...] = (32, 64)
    group_size: int = 1
    max_sweeps: int = 24
    min_sweeps: int = 3
    convergence_sweeps: int = 2
    energy_tolerance: float = 1.e-10
    entropy_tolerance: float = 1.e-8
    gauss_tolerance: float = 1.e-9
    truncation_tolerance: float = 1.e-8
    svd_min: float = 1.e-12
    trunc_cut: float = 1.e-12
    mixer: str = "density_matrix"
    mixer_amplitude: float = 1.e-2
    mixer_decay: float = 1.3
    mixer_sweeps: int = 12
    diag_method: str = "lanczos"
    lanczos_max_iterations: int = 40
    lanczos_tolerance: float = 1.e-12
    lanczos_probability_tolerance: float | None = None
    lanczos_reorthogonalize: bool = False

    def __post_init__(self):
        schedule = tuple(_integer(chi, "chi") for chi in self.chi_schedule)
        if not schedule or not all(schedule) or tuple(sorted(set(schedule))) != schedule:
            raise ValueError("chi_schedule must contain strictly increasing positive integers")
        object.__setattr__(self, "chi_schedule", schedule)
        for key in ("group_size", "max_sweeps", "min_sweeps", "convergence_sweeps", "mixer_sweeps",
                    "lanczos_max_iterations"):
            value = _integer(getattr(self, key), key)
            if not value:
                raise ValueError(f"{key} must be positive")
            object.__setattr__(self, key, value)
        if self.min_sweeps > self.max_sweeps:
            raise ValueError("min_sweeps cannot exceed max_sweeps")
        if self.group_size > 4:
            raise ValueError("group_size is limited to 1..4 to bound local physical dimensions")
        if self.lanczos_max_iterations < 2:
            raise ValueError("Lanczos requires at least two iterations")
        for key in ("energy_tolerance", "entropy_tolerance", "gauss_tolerance", "truncation_tolerance", "svd_min",
                    "trunc_cut", "mixer_amplitude", "mixer_decay", "lanczos_tolerance"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be a finite positive number")
            object.__setattr__(self, key, float(value))
        if self.svd_min >= 1 or self.trunc_cut >= 1 or self.mixer_amplitude > 1 or self.mixer_decay < 1:
            raise ValueError("SVD thresholds must be <1; mixer amplitude <=1 and decay >=1")
        if self.mixer not in ("density_matrix", "subspace_expansion", "none"):
            raise ValueError("mixer must be density_matrix, subspace_expansion or none")
        if self.diag_method not in ("lanczos", "default", "ED_block"):
            raise ValueError("diag_method must preserve charges: lanczos, default or ED_block")
        value = self.lanczos_probability_tolerance
        if value is not None and (isinstance(value, bool) or not isinstance(value, Real)
                                  or not isfinite(value) or not 0 < value < 1):
            raise ValueError("lanczos_probability_tolerance must be in (0,1) or null")
        if type(self.lanczos_reorthogonalize) is not bool:
            raise ValueError("lanczos_reorthogonalize must be boolean")

    def to_dict(self) -> dict:
        record = asdict(self)
        record["chi_schedule"] = list(self.chi_schedule)
        if self.lanczos_probability_tolerance is None:
            record.pop("lanczos_probability_tolerance")
        if not self.lanczos_reorthogonalize:
            record.pop("lanczos_reorthogonalize")
        return record

    @classmethod
    def from_dict(cls, record: dict):
        return cls(**record)
