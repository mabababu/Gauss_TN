"""Shared provenance and process resource measurements for experiment runners."""

from datetime import datetime, timezone
import hashlib
import importlib.metadata
from pathlib import Path
import sys
from time import perf_counter

from threadpoolctl import threadpool_info

try:
    import resource
except ImportError:
    resource = None


def source_sha256() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment_metadata() -> dict:
    return {"python": sys.version.split()[0],
            "packages": {name: importlib.metadata.version(name)
                         for name in ("physics-tenpy", "numpy", "scipy", "h5py", "threadpoolctl")},
            "threadpools": threadpool_info(), "source_sha256": source_sha256()}


def runtime_metadata(start: float) -> dict:
    # Unsupported memory accounting remains explicit, rather than reporting zero.
    peak_bytes = None
    if resource is not None:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = int(peak if sys.platform == "darwin" else peak * 1024)
    return {"created_at_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds_before_save": perf_counter() - start,
            "peak_rss_process_bytes": peak_bytes}
