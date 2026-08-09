import io
import json
import platform
import re
import zipfile
from datetime import datetime, timezone

import numpy as np
import torch


NOTES = {
    "V": (
        "rows are the normal vectors nu_i, i.e. V = nu^T; the global sign is "
        "chosen so the last coordinates are positive, which leaves Q and the "
        "certificate unchanged"
    ),
    "V_normalized": (
        "the rows of V, each divided by its own last coordinate, so every row "
        "ends in 1 and keeps its direction; a convenience view, not a normal "
        "matrix -- the certificate applies to V"
    ),
    "Q": "Q = V L_diag V^T = nu^T L_d nu, L_diag = diag(1, ..., 1, -1)",
    "D": "certified lower bound",
    "r1": "certified upper bound",
    "search": (
        "seed_index is 0-based within the num_seeds seeds drawn from "
        "master_seed; core.random_start(N, d, seed) rebuilds the starting "
        "point from search.seed alone"
    ),
    "reproducibility": (
        "Re-running the search from `search.seed` reproduces this V only on "
        "the same device, thread count, torch build and CPU/GPU architecture. "
        "The certificate does not depend on any of that: V.npy can be "
        "re-verified on any machine."
    ),
}


def format_schedule(ops):
    """
    Run-length encode an ordered [(stage, iters), ...] log into e.g.
    "ro 5000x3 -> admm 1000x2 -> ro 2000x1".

    The block structure matters: each admm() call restarts from U = 0, so
    1000 iterations three times is not the same as 3000 at once, and an ro()
    call that starts without the previous optimizer state restarts Adam.
    """

    runs = []
    for stage, iters in ops:
        if runs and runs[-1][0] == stage and runs[-1][1] == iters:
            runs[-1][2] += 1
        else:
            runs.append([stage, iters, 1])
    return " -> ".join(f"{s} {n}x{c}" for s, n, c in runs)


def _environment(ro_device, admm_device, threads):
    try:
        import flint
        flint_version = getattr(flint, "__version__", "unknown")
    except Exception:
        flint_version = "unavailable"

    return {
        "ro_device": str(ro_device),
        "admm_device": str(admm_device),
        # The thread count changes how OpenMP splits the reductions, so the
        # search path is only reproducible at the same value.
        "torch_threads": int(threads),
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
                  V_np, Q_np, verification, search, ro_device, admm_device,
                  threads):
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

    if V_np[:, -1].mean() < 0:
        V_np = -V_np

    V_normalized = V_np / V_np[:, -1:]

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
        "environment": _environment(ro_device, admm_device, threads),
        "notes": NOTES,
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{stem}_V.npy", _npy_bytes(V_np))
        z.writestr(f"{stem}_Q.npy", _npy_bytes(Q_np))
        z.writestr(f"{stem}_V_normalized.npy", _npy_bytes(V_normalized))
        z.writestr(f"{stem}_V.txt", _txt_bytes(V_np))
        z.writestr(f"{stem}_V_normalized.txt", _txt_bytes(V_normalized))
        z.writestr(f"{stem}_graph.txt", graph_text)
        z.writestr(f"{stem}_certificate.json", json.dumps(certificate, indent=2))

    return f"{stem}.zip", buf.getvalue()
