import io
import json
import platform
import re
import zipfile
from datetime import datetime, timezone

import numpy as np
import torch


NOTES = {
    "V": "rows are the normal vectors nu_i, i.e. V = nu^T",
    "Q": "Q = V L_diag V^T = nu^T L_d nu, L_diag = diag(1, ..., 1, -1)",
    "D": "certified lower bound",
    "r1": "certified upper bound",
    "reproducibility": (
        "Re-running the search from `search.seed` reproduces this V only on "
        "the same device, torch build and CPU/GPU architecture. The "
        "certificate does not depend on any of that: V.npy can be re-verified "
        "on any machine."
    ),
}


def _environment(device):
    try:
        import flint
        flint_version = getattr(flint, "__version__", "unknown")
    except Exception:
        flint_version = "unavailable"

    return {
        "device": str(device),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python_flint": flint_version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def sanitize_name(name):
    safe = re.sub(r"[^0-9A-Za-z._-]+", "_", str(name).strip()).strip("._-")
    return safe or "graph"


def _npy_bytes(arr):
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def _txt_bytes(arr):
    buf = io.StringIO()
    np.savetxt(buf, arr, fmt="%.17g")
    return buf.getvalue().encode("utf-8")


def build_archive(name, graph_text, vertices, d, num_edges,
                  V_np, Q_np, verification, search, device):
    """
    Bundle one certified run into a single zip.

    Returns (filename, data). The UTC time is stamped once here, so the zip
    name, the entry names and certificate.json can never disagree.
    """

    safe_name = sanitize_name(name)
    now = datetime.now(timezone.utc)
    stem = f"{safe_name}_d{int(d)}_{now.strftime('%Y%m%dT%H%M%SZ')}"

    V_np = np.asarray(V_np, dtype=np.float64)
    Q_np = np.asarray(Q_np, dtype=np.float64)

    certificate = {
        "name": safe_name,
        "stem": stem,
        "created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "d": int(d),
        "N": int(V_np.shape[0]),
        "num_edges": int(num_edges),
        "vertices": [str(v) for v in vertices],
        "verification": dict(verification),
        "search": dict(search),
        "environment": _environment(device),
        "notes": NOTES,
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stem}_V.npy", _npy_bytes(V_np))
        z.writestr(f"{stem}_Q.npy", _npy_bytes(Q_np))
        z.writestr(f"{stem}_V.txt", _txt_bytes(V_np))
        z.writestr(f"{stem}_graph.txt", graph_text)
        z.writestr(f"{stem}_certificate.json", json.dumps(certificate, indent=2))

    return f"{stem}.zip", buf.getvalue()
