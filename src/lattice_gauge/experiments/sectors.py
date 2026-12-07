"""Checkpointed parity postprocessing, separate from DMRG convergence.

The input and both supported branches remain available. Selecting a branch
uses measured variational energies only, never an ED state or target sector.
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from ..observables.mps import measure_qdm
from ..tn.mpo import build_mpo
from ..tn.sectors import project_seam
from .checkpoints import file_sha256, load_checkpoint, save_checkpoint, write_json
from .runtime import environment_metadata


def load_sector_result(parent, output):
    """Return the verified selected summary and directory, or None if unfinished."""
    parent, output = Path(parent), Path(output)
    path = output / "projection.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    if record.get("schema_version") != 1:
        raise ValueError("historical or unsupported projection index; use a fresh output directory")
    if record["parent_checkpoint_sha256"] != file_sha256(parent):
        raise ValueError("parity projection belongs to a different parent checkpoint")
    selected = None
    supported = [branch for branch in record["sectors"] if "energy" in branch]
    if not supported or min(supported, key=lambda r: r["energy"])["sign"] != record["selected_by_variational_energy"]:
        raise ValueError("projection selection is not the lowest measured supported energy")
    for branch in record["sectors"]:
        if "energy" not in branch:
            continue
        directory = output / ("plus" if branch["sign"] == 1 else "minus")
        summary_path, state = directory / "summary.json", directory / "state.h5"
        if (file_sha256(state) != branch["checkpoint_sha256"]
                or file_sha256(summary_path) != branch["summary_sha256"]):
            raise ValueError("projected checkpoint or summary checksum mismatch")
        summary = json.loads(summary_path.read_text())
        if (summary["checkpoint"]["sha256"] != branch["checkpoint_sha256"]
                or summary["projection"]["parent_checkpoint_sha256"] != record["parent_checkpoint_sha256"]
                or summary["projection"]["sign"] != branch["sign"]
                or summary["measurements"]["energy"] != branch["energy"]):
            raise ValueError("inconsistent projected result provenance")
        if branch["sign"] == record["selected_by_variational_energy"]:
            selected = summary, directory
    if selected is None:
        raise ValueError("projection has no selected supported sector")
    return selected


def project_checkpoint_sectors(parent, output):
    """Publish both supported parity branches atomically, then a final index.

    Partial postprocessing may be repeated from the original checkpoint. A
    completed index is immutable and verified before reusing its results.
    The parent DMRG history, status and original code fingerprint are preserved.
    """
    parent, output = Path(parent), Path(output)
    existing = load_sector_result(parent, output)
    if existing is not None:
        return json.loads((output / "projection.json").read_text())
    start = perf_counter()
    saved = load_checkpoint(parent)
    metadata = saved.metadata
    config = metadata["config"]
    parent_hash = file_sha256(parent)
    with threadpool_limits(limits=config.get("threads", 1)):
        mpo = build_mpo(saved.link_sites, saved.terms)
        original = measure_qdm(saved.psi, saved.link_sites, saved.constraints, mpo,
                               t=config["t"], v=config["v"])
        records = []
        for sign in (1, -1):
            weight = (1. + sign * original["gauge"]["seam"]["expectation"]) / 2
            if weight < 1.e-12:
                records.append({"sign": sign, "weight": max(0., weight), "skipped": "negligible support"})
                continue
            psi, weight = project_seam(saved.psi, saved.link_sites, saved.constraints, sign)
            measured = measure_qdm(psi, saved.link_sites, saved.constraints, mpo,
                                   t=config["t"], v=config["v"])
            if (not np.isfinite(measured["energy"]) or abs(measured["norm_squared"] - 1.) > 1.e-8
                    or measured["max_abs_gauss_error"] > 1.e-9
                    or abs(measured["local_energy_sum"] - measured["energy"]) > 1.e-8):
                raise RuntimeError("projected state failed energy, normalization or Gauss checks")
            directory = output / ("plus" if sign == 1 else "minus")
            projection = {"operator": "(I+sign*W_seam)/2", "sign": sign, "weight_before": weight,
                          "parent_checkpoint": str(parent.resolve()), "parent_checkpoint_sha256": parent_hash}
            result = dict(metadata, stage="gauge_sector_projection", projection=projection,
                          measurements=measured, parent_sweep_converged=metadata.get("converged"),
                          postprocessing_environment=environment_metadata(),
                          projection_runtime_seconds=perf_counter() - start)
            state = directory / "state.h5"
            save_checkpoint(state, psi, saved.link_sites, saved.constraints, saved.terms,
                            metadata=result, overwrite=True)
            summary = dict(result, schema_version=1,
                           checkpoint={"file": "state.h5", "sha256": file_sha256(state)})
            summary_path = directory / "summary.json"
            write_json(summary_path, summary, overwrite=True)
            records.append({"sign": sign, "weight": weight, "energy": measured["energy"],
                            "max_physical_bond_dimension": max(measured["bond_dimensions"]),
                            "checkpoint_sha256": file_sha256(state), "summary_sha256": file_sha256(summary_path)})
        reconstructed = sum(r["weight"] * r["energy"] for r in records if "energy" in r)
        if abs(reconstructed - original["energy"]) > 1.e-9:
            raise RuntimeError("sector-weighted energies do not reconstruct the parent energy")
    record = {"schema_version": 1, "parent_checkpoint": str(parent.resolve()),
              "parent_checkpoint_sha256": parent_hash, "input_energy": original["energy"],
              "reconstructed_energy": reconstructed, "sectors": records,
              "selected_by_variational_energy": min((r for r in records if "energy" in r), key=lambda r: r["energy"])["sign"],
              "parent_sweep_converged": metadata.get("converged"),
              "note": "Exact postprocessing; parent convergence unchanged; no ED input. Bond dimensions may increase."}
    write_json(output / "projection.json", record)
    return record
