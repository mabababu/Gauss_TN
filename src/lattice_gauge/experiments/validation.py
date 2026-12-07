"""Independent small-system ED checks of actual saved tensor-network states."""

from pathlib import Path

import numpy as np

from ..ed import build_qdm_hamiltonian, enumerate_dimer_basis, solve_ground_state
from ..observables.mps import configuration_amplitudes, energy, gauss_squared, norm_squared
from ..tn.mpo import build_mpo
from .checkpoints import file_sha256, load_checkpoint


def compare_checkpoint_to_ed(path, *, max_states=10_000, energy_tolerance=1.e-8,
                              residual_tolerance=1.e-7) -> dict:
    """Compare a saved QDM state with all ED flip components on the same graph.

    This is a validation tool, not a solver fallback or ED initialization. No
    arbitrary ED ground-state density is compared in a degenerate ground space.
    The ED size guard raises explicitly rather than using an incomplete basis.
    """
    for tolerance in (energy_tolerance, residual_tolerance):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("validation tolerances must be finite and positive")
    saved = load_checkpoint(path)
    config = saved.metadata["config"]
    basis = enumerate_dimer_basis(saved.link_sites.ordering.graph, saved.constraints, max_states=max_states)
    sign = config.get("seam_sign")
    if sign is not None or config.get("loop_parities"):
        from ..ed import DimerBasis
        from ..gauge import seam_links
        seam = sum(1 << e for e in seam_links(basis.graph))
        loops = [(sum(1 << e for e in links), target) for links, target in config.get("loop_parities", ())]
        basis = DimerBasis(basis.graph, basis.constraints,
                           tuple(c for c in basis if (sign is None or (-1) ** ((c & seam).bit_count()) == sign)
                                 and all((-1) ** ((c & mask).bit_count()) == target for mask, target in loops)))
    hamiltonian = build_qdm_hamiltonian(basis)
    exact = solve_ground_state(hamiltonian, t=config["t"], v=config["v"])
    vector = configuration_amplitudes(saved.psi, saved.link_sites, basis.configurations)
    weight = float(np.vdot(vector, vector).real)
    if weight <= 0:
        raise ValueError("saved state has no weight in the independently enumerated physical space")
    space_weight = weight / norm_squared(saved.psi)
    vector /= np.sqrt(weight)
    mpo_energy = energy(saved.psi, build_mpo(saved.link_sites, saved.terms))
    action = hamiltonian.matrix(t=config["t"], v=config["v"]) @ vector
    rayleigh = float(np.vdot(vector, action).real)
    residual = float(np.linalg.norm(action - mpo_energy * vector))
    error = mpo_energy - exact.energy
    gauss = gauss_squared(saved.psi, saved.link_sites, saved.constraints)
    gauss_max = float(np.max(np.abs(gauss))) if len(gauss) else 0.
    matches = (abs(error) <= energy_tolerance and residual <= residual_tolerance
               and abs(space_weight - 1.) <= 1.e-9 and gauss_max <= 1.e-9)
    return {"schema_version": 1, "checkpoint": str(Path(path).resolve()),
            "ed_scope": "complete_vertex_sector" if sign is None else "fixed_seam_sector", "seam_sign": sign,
            "checkpoint_sha256": file_sha256(path), "ed_dimension": len(basis),
            "mps_energy": mpo_energy, "ed_ground_energy": exact.energy,
            "energy_error": error, "ed_rayleigh_energy_of_mps": rayleigh,
            "ed_eigenstate_residual": residual, "ed_space_weight": space_weight,
            "max_abs_gauss_error": gauss_max,
            "energy_tolerance": energy_tolerance, "residual_tolerance": residual_tolerance,
            "sweep_converged": saved.metadata.get("converged"), "matches_ed": bool(matches)}
