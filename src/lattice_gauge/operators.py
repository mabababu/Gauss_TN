"""Hard-core link operators and backend-independent operator product terms.

The single-link basis is |0>, |1>. In a tensor product the first specified link
is the most significant bit: |n0 n1 ...> has index sum(nk * 2**(N-1-k)).
Matrices use rows for output and columns for input. The MPO consumes product terms.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Complex, Integral

import numpy as np
from numpy.typing import NDArray

_LINK_OPERATORS = {
    "I": ((1.0, 0.0), (0.0, 1.0)),
    "d": ((0.0, 1.0), (0.0, 0.0)),
    "d_dag": ((0.0, 0.0), (1.0, 0.0)),
    "n": ((0.0, 0.0), (0.0, 1.0)),
    "vacancy": ((1.0, 0.0), (0.0, 0.0)),
    "X": ((0.0, 1.0), (1.0, 0.0)),
    "Z": ((1.0, 0.0), (0.0, -1.0)),
}


def link_operator(name: str) -> NDArray[np.float64]:
    """Return a fresh matrix for I, d, d_dag, n, vacancy=I-n, X or Z.

    Here d_dag=|1><0| and d=|0><1| are hard-core operators, not Pauli
    matrices divided by an additional factor. Z=I-2*n measures occupation parity.
    """
    if name not in _LINK_OPERATORS:
        raise ValueError(f"unknown link operator {name!r}; choose from {tuple(_LINK_OPERATORS)}")
    return np.array(_LINK_OPERATORS[name], dtype=float)


def _validate_link_ids(link_ids: Sequence[int]) -> tuple[int, ...]:
    ids = tuple(link_ids)
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or i < 0
           for i in ids):
        raise ValueError("link IDs must be non-negative integers")
    if len(set(ids)) != len(ids):
        raise ValueError("link IDs must be distinct")
    return tuple(int(i) for i in ids)


@dataclass(frozen=True)
class ProductTerm:
    """A coefficient times operators on distinct geometric link IDs.

    ``factors`` contains (link_id, operator_name) pairs. Unlisted links carry I.
    Geometric IDs are kept verbatim; a later MPS ordering is a separate mapping.
    Products on the same link should first be simplified to a local operator.
    """

    coefficient: complex
    factors: tuple[tuple[int, str], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.coefficient, Complex) or not (
            isfinite(self.coefficient.real) and isfinite(self.coefficient.imag)
        ):
            raise ValueError("coefficient must be a finite real or complex number")
        factors = tuple(tuple(factor) for factor in self.factors)
        if any(len(factor) != 2 for factor in factors):
            raise ValueError("each factor must contain a link ID and operator name")
        ids = _validate_link_ids(tuple(factor[0] for factor in factors))
        for _, name in factors:
            if name not in _LINK_OPERATORS:
                raise ValueError(f"unknown link operator {name!r}")
        object.__setattr__(self, "factors", tuple((i, factor[1])
                                                for i, factor in zip(ids, factors)))
