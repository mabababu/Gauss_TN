"""Hermitian eigensolvers and comparison of all QDM flip components."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import eigsh

from .hamiltonian import QDMHamiltonian


def _positive_real(value: float, name: str, *, allow_zero: bool = False) -> float:
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not isfinite(value) or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError(f"{name} must be a finite {'non-negative' if allow_zero else 'positive'} real")
    return float(value)


def _integer(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class Eigenpairs:
    energies: np.ndarray
    states: np.ndarray
    residual_norms: np.ndarray
    method: str


def lowest_eigenpairs(
    matrix, *, k: int = 1, method: str = "auto", dense_threshold: int = 128,
    tol: float = 1e-11, maxiter: int | None = None, seed: int = 0,
) -> Eigenpairs:
    """Compute low eigenpairs of a finite Hermitian matrix.

    States are columns. Energies are recomputed from the normalized returned
    states, and residuals are checked. Auto uses dense diagonalization for small
    matrices, otherwise eigsh(which='SA') on H-s*I, with s=1+the maximum absolute
    row sum. The shift keeps the target away from zero; a regression test covers
    an RK block where an unshifted call missed its exact nullstate. All
    energies/residuals use the original H.
    Requests k>=N-1 fall back to dense,
    including in sparse mode (also safe for complex Hermitian ARPACK inputs).
    An iterative failure propagates; partial unconverged eigenpairs are not used.
    Degenerate eigenvectors need not be unique despite a fixed starting seed.
    """
    if method not in ("auto", "dense", "sparse"):
        raise ValueError("method must be auto, dense or sparse")
    k = _integer(k, "k", minimum=1)
    dense_threshold = _integer(dense_threshold, "dense_threshold")
    tol = _positive_real(tol, "tol")
    seed = _integer(seed, "seed")
    if maxiter is not None:
        maxiter = _integer(maxiter, "maxiter", minimum=1)
    h = csr_matrix(matrix)
    if h.shape[0] != h.shape[1] or h.shape[0] == 0:
        raise ValueError("eigensolver requires a nonempty square matrix")
    if k > h.shape[0]:
        raise ValueError("k cannot exceed the Hilbert-space dimension")
    if not np.isfinite(h.data).all():
        raise ValueError("matrix elements must be finite")
    h = h.astype(np.result_type(h.dtype, np.float64))
    h.sum_duplicates()
    difference = h - h.getH()
    entry_scale = max(1.0, float(np.max(np.abs(h.data))) if h.nnz else 0.0)
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-12 * entry_scale:
        raise ValueError("matrix must be Hermitian")
    scale = max(1.0, float(np.asarray(abs(h).sum(axis=1)).max()))
    if not np.isfinite(scale):
        raise ValueError("matrix norm bound exceeds floating-point range")
    n = h.shape[0]
    use_dense = method == "dense" or k >= n - 1 or (method == "auto" and n <= dense_threshold)
    if use_dense:
        _, states = np.linalg.eigh(h.toarray())
        states = states[:, :k]
        used_method = "dense"
    else:
        rng = np.random.default_rng(seed)
        start = rng.normal(size=n)
        if np.iscomplexobj(h.data):
            start = start + 1j * rng.normal(size=n)
        shifted = h - (scale + 1.0) * eye(n, format="csr", dtype=h.dtype)
        _, states = eigsh(shifted, k=k, which="SA", tol=tol, maxiter=maxiter, v0=start)
        used_method = "sparse"

    states /= np.linalg.norm(states, axis=0)
    energies = np.array([np.vdot(states[:, j], h @ states[:, j]).real for j in range(k)])
    order = np.argsort(energies)
    energies, states = energies[order], states[:, order]
    # Fix an arbitrary overall phase; degeneracy rotations remain unconstrained.
    for j in range(k):
        pivot = states[np.argmax(np.abs(states[:, j])), j]
        states[:, j] *= np.conjugate(pivot) / abs(pivot)
    residuals = np.array([np.linalg.norm(h @ states[:, j] - energies[j] * states[:, j])
                          for j in range(k)])
    if np.any(residuals > max(100 * tol, 1e-12) * scale):
        raise RuntimeError("eigenpair residual exceeds the requested numerical accuracy")
    for array in (energies, states, residuals):
        array.setflags(write=False)
    return Eigenpairs(energies, states, residuals, used_method)


@dataclass(frozen=True)
class GroundState:
    energy: float
    state: np.ndarray
    selected_component: int
    component_energies: tuple[float, ...]
    ground_components: tuple[int, ...]
    component_residuals: tuple[float, ...]
    component_methods: tuple[str, ...]
    residual_norm: float
    energy_atol: float


def solve_ground_state(
    hamiltonian: QDMHamiltonian, *, t: float = 1.0, v: float = 0.0,
    method: str = "auto", dense_threshold: int = 128, tol: float = 1e-11,
    energy_atol: float = 1e-9, maxiter: int | None = None, seed: int = 0,
) -> GroundState:
    """Solve every structural component and return its global minimum in this basis.

    One minimizing state is returned, supported in one component. ground_components
    lists components whose minima agree within the explicit absolute tolerance;
    it is not the total degeneracy (which can also occur within a component).
    Completeness with respect to a number sector depends on the supplied basis.
    """
    energy_atol = _positive_real(energy_atol, "energy_atol", allow_zero=True)
    if not len(hamiltonian.basis):
        raise ValueError("the physical basis is empty; no ground-state energy exists")
    h = hamiltonian.matrix(t=t, v=v)
    energies, residuals, methods = [], [], []
    best_energy = np.inf
    best_indices, best_state = None, None
    selected = 0
    for component_id, indices in enumerate(hamiltonian.components):
        selection = np.array(indices, dtype=int)
        block = h[selection][:, selection]
        result = lowest_eigenpairs(block, method=method, dense_threshold=dense_threshold,
                                   tol=tol, maxiter=maxiter, seed=seed)
        # For t>0 this real QDM block is irreducible and stoquastic. Its unique
        # lowest vector can be chosen positive; a sign-changing candidate cannot
        # be certified as its ground state merely by a small eigenpair residual.
        candidate = result.states[:, 0]
        if t > 0 and np.min(candidate.real) < -max(100 * tol, 1e-12) * np.max(abs(candidate)):
            raise RuntimeError("QDM component candidate changes sign; ground state not established")
        energy = float(result.energies[0])
        energies.append(energy)
        residuals.append(float(result.residual_norms[0]))
        methods.append(result.method)
        if energy < best_energy:
            best_energy, best_indices, best_state = energy, selection, result.states[:, 0]
            selected = component_id
    state = np.zeros(len(hamiltonian.basis), dtype=best_state.dtype)
    state[best_indices] = best_state
    energy = float(np.vdot(state, h @ state).real)
    residual = float(np.linalg.norm(h @ state - energy * state))
    state.setflags(write=False)
    tied = tuple(i for i, value in enumerate(energies) if abs(value - best_energy) <= energy_atol)
    return GroundState(energy, state, selected, tuple(energies), tied,
                       tuple(residuals), tuple(methods), residual, energy_atol)
