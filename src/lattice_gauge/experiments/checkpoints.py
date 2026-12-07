"""Atomic HDF5 state checkpoints with a complete backend-independent manifest."""

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from tenpy.tools import hdf5_io

from ..constraints import VertexConstraints
from ..geometry.graph import Cycle, LatticeGraph, Link, Vertex
from ..observables.mps import validate_state
from ..operators import ProductTerm
from ..ordering import LinkOrdering
from ..tn.sites import LinkSiteSet, make_link_sites


def graph_to_dict(graph: LatticeGraph) -> dict:
    """Store the exact graph, including custom geometries and boundary images."""
    return {"name": graph.name, "basis_vectors": graph.basis_vectors, "periods": graph.periods,
            "vertices": [asdict(v) for v in graph.vertices],
            "links": [asdict(e) for e in graph.links], "cycles": [asdict(c) for c in graph.cycles]}


def graph_from_dict(record: dict) -> LatticeGraph:
    return LatticeGraph(
        tuple(Vertex(v["id"], tuple(v["coordinate"]), tuple(v["position"])) for v in record["vertices"]),
        tuple(Link(e["id"], tuple(e["vertices"]), tuple(e["image_shift"]), e["direction"])
              for e in record["links"]),
        tuple(Cycle(c["id"], tuple(c["vertices"]), tuple(c["links"]),
                    tuple(tuple(s) for s in c["image_shifts"]), c["kind"], c["orientation"])
              for c in record["cycles"]),
        tuple(tuple(v) for v in record["basis_vectors"]), tuple(record["periods"]), record["name"])


def terms_to_dict(terms) -> list[dict]:
    return [{"coefficient": [float(complex(term.coefficient).real), float(complex(term.coefficient).imag)],
             "factors": list(term.factors)} for term in terms]


def terms_from_dict(records) -> tuple[ProductTerm, ...]:
    return tuple(ProductTerm(complex(*row["coefficient"]), tuple(tuple(f) for f in row["factors"]))
                 for row in records)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write(path: Path, writer, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".h5", dir=path.parent)
    os.close(descriptor)
    try:
        writer(temporary)
        if overwrite:
            os.replace(temporary, path)
        else:
            # Atomic no-clobber publication; another process cannot win a race
            # between an existence check and os.replace and lose its result.
            os.link(temporary, path)
            os.unlink(temporary)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@dataclass(frozen=True)
class Checkpoint:
    psi: object
    link_sites: LinkSiteSet
    constraints: VertexConstraints
    terms: tuple[ProductTerm, ...]
    metadata: dict


def save_checkpoint(path, psi, link_sites: LinkSiteSet, constraints: VertexConstraints,
                    terms, *, metadata: dict | None = None, overwrite: bool = False) -> Path:
    """Save the actual state and its problem, not merely a recipe to initialize it.

    The HDF5 is authoritative: it includes all JSON metadata, so an interrupted
    optional sidecar write cannot separate a state from its provenance.
    Terms are stored explicitly, allowing models beyond QDM without changing
    this format. Optimizer progress can be recorded in metadata by later runners.
    """
    validate_state(psi, link_sites)
    constraints.validate_graph(link_sites.ordering.graph)
    if not np.array_equal(psi.get_total_charge(only_physical_legs=True), link_sites.target_charge(constraints)):
        raise ValueError("checkpoint state has the wrong target charge")
    manifest = {"schema_version": 1, "graph": graph_to_dict(link_sites.ordering.graph),
                "ordering": link_sites.ordering.to_dict(), "targets": list(constraints.targets),
                "terms": terms_to_dict(tuple(terms)), "metadata": metadata or {}}
    if link_sites.seam_sign is not None:
        manifest["conserved_seam_sign"] = link_sites.seam_sign
    if link_sites.loop_parities:
        manifest["loop_parities"] = [[list(links), sign] for links, sign in link_sites.loop_parities]
    encoded = json.dumps(manifest, allow_nan=False, sort_keys=True)
    path = Path(path)
    _atomic_write(path, lambda temporary: hdf5_io.save({"manifest_json": encoded, "psi": psi}, temporary),
                  overwrite)
    return path


def load_checkpoint(path) -> Checkpoint:
    payload = hdf5_io.load(str(path))
    manifest = json.loads(payload["manifest_json"])
    if manifest["schema_version"] != 1:
        raise ValueError("unsupported checkpoint schema version")
    graph = graph_from_dict(manifest["graph"])
    record = manifest["ordering"]
    ordering = LinkOrdering(graph, tuple(record["mps_to_link"]), record["name"])
    constraints = VertexConstraints(tuple(manifest["targets"]))
    constraints.validate_graph(graph)
    psi = payload["psi"]
    loops = tuple((tuple(links), sign) for links, sign in manifest.get("loop_parities", ()))
    expected = make_link_sites(ordering, seam_sign=manifest.get("conserved_seam_sign"), loop_parities=loops)
    validate_state(psi, expected)
    if not np.array_equal(psi.get_total_charge(only_physical_legs=True), expected.target_charge(constraints)):
        raise ValueError("stored MPS disagrees with checkpoint target charge")
    sites = LinkSiteSet(ordering, psi.sites[0].leg.chinfo, tuple(psi.sites), expected.seam_sign, expected.loop_parities)
    return Checkpoint(psi, sites, constraints, terms_from_dict(manifest["terms"]), manifest["metadata"])


def write_json(path, record: dict, *, overwrite: bool = False):
    encoded = json.dumps(record, indent=2, allow_nan=False, sort_keys=True) + "\n"
    _atomic_write(Path(path), lambda temporary: Path(temporary).write_text(encoded), overwrite)
