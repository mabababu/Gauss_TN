"""Independent QDM matrix construction by testing and flipping occupation bits.

No local operator products or dense rhombus matrices are imported here. Each
source configuration contributes each flippable rhombus once; the reverse
transition is generated when its target is visited, not added a second time.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components

from .basis import DimerBasis


class IncompleteFlipBasisError(ValueError):
    """A permitted flip leaves the supplied basis; silently projecting is unsafe."""


def _real_coupling(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


@dataclass(frozen=True)
class QDMHamiltonian:
    """Reusable sparse F and diagonal P=sum(flippability) for a specified basis.

    ``resonance`` is sum_p F_p with positive matrix elements. ``components``
    contains indices into the original basis, including one-state frozen pieces.
    These are flip components, not automatically topological sectors. They are
    defined structurally and remain available when the chosen coupling t is zero.
    """

    basis: DimerBasis
    resonance: csr_matrix
    flippable_counts: np.ndarray
    components: tuple[tuple[int, ...], ...]

    def matrix(self, *, t: float = 1.0, v: float = 0.0) -> csr_matrix:
        t, v = _real_coupling(t, "t"), _real_coupling(v, "v")
        result = -t * self.resonance + diags(v * self.flippable_counts, format="csr")
        result.eliminate_zeros()
        result.sort_indices()
        return result


def build_qdm_hamiltonian(basis: DimerBasis) -> QDMHamiltonian:
    """Build the exact QDM within a flip-closed basis using global geometric IDs.

    A missing flip target raises IncompleteFlipBasisError, even if t might later
    be set to zero. Closure does not certify that all disconnected components
    were supplied: use enumerate_dimer_basis for a complete number sector.
    """
    boundaries = []
    for cycle in basis.graph.rhombi:
        if len(cycle.links) != 4:
            raise ValueError("QDM rhombi must have four cyclically ordered boundary links")
        a = (1 << cycle.links[0]) | (1 << cycle.links[2])
        b = (1 << cycle.links[1]) | (1 << cycle.links[3])
        boundaries.append((a, b, a | b))

    rows, columns = [], []
    counts = np.zeros(len(basis), dtype=np.int64)
    for source, configuration in enumerate(basis):
        for a, b, boundary in boundaries:
            pattern = configuration & boundary
            if pattern != a and pattern != b:
                continue
            counts[source] += 1
            target = configuration ^ boundary
            if target not in basis.index_by_mask:
                raise IncompleteFlipBasisError(
                    f"flip from basis index {source} produces missing mask {target}")
            rows.append(basis.index_by_mask[target])
            columns.append(source)

    resonance = coo_matrix((np.ones(len(rows)), (rows, columns)),
                           shape=(len(basis), len(basis))).tocsr()
    resonance.sum_duplicates()
    resonance.sort_indices()
    if len(basis):
        number, labels = connected_components(resonance, directed=False)
        components = tuple(tuple(np.flatnonzero(labels == label).tolist())
                           for label in range(number))
    else:
        components = ()
    counts.setflags(write=False)
    return QDMHamiltonian(basis, resonance, counts, components)
