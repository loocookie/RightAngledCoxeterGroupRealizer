import time

import numpy as np
import torch
from core import Optimize, random_start
from export import format_schedule
from verify import verify


def format_elapsed(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{seconds:.1f}s"


class AutoOptimize:
    def __init__(self, G, d):
        self.G = G
        self.n = G.n
        self.d = d
        self.r = d + 1

        self.L_diag_np = np.ones(self.r, dtype=np.float64)
        self.L_diag_np[-1] = -1.0

        adj = np.zeros((self.n, self.n), dtype=bool)

        for i in G.graph:
            for j in G.graph[i]:
                adj[i, j] = True

        adj = adj | adj.T

        diag = np.eye(self.n, dtype=bool)

        self.adj_mask_np = adj & ~diag
        self.not_adj_mask_np = (~adj) & ~diag

    def get_starting_rnd(self, num_seeds=20, seed=None):
        g = torch.Generator()
        if seed is not None:
            g.manual_seed(int(seed))

        seeds = [int(torch.randint(0, 2**32 - 1, (1,), generator=g).item()) for _ in range(num_seeds)]

        # RO runs in float32; admm() promotes to float64.
        V_starts = [random_start(self.n, self.d, s)[0] for s in seeds]

        return V_starts, seeds

    def check(self, num_seeds, seed=None, device="cpu",
              chunk=5000, max_chunks=20, tol=1e-4,
              edge_tol=0.001,
              admm_iters=1000, max_attempts=10,
              prec=256, on_status=None, on_timing=None):

        def status(msg):
            if on_status is not None:
                on_status(msg)

        run_start = time.perf_counter()

        config = {
            "num_seeds": num_seeds,
            "chunk": chunk,
            "max_chunks": max_chunks,
            "tol": tol,
            "edge_tol": edge_tol,
            "admm_iters": admm_iters,
            "max_attempts": max_attempts,
            "prec": prec,
        }

        status("Generating starting points...")
        V_starts, v_seeds = self.get_starting_rnd(num_seeds, seed=seed)

        e = int(np.triu(self.adj_mask_np, k=1).sum())
        if e + self.n > self.n * self.r:
            return None

        total = len(V_starts)

        for i, (V_init, v_seed) in enumerate(zip(V_starts, v_seeds)):
            O = Optimize(self.G, self.d, V_init, device)
            seed_start = time.perf_counter()
            ops = []
            admm_count = 0
            init_edge, init_nonedge = O.evaluate()
            status(f"[{i+1}/{total}: seed {v_seed}] chunk 0/{max_chunks} | edge={init_edge:.10f}, nonedge={init_nonedge:.10f}")
            opt_state = None
            prev_loss = None
            ro_chunks = 0

            for chunk_idx in range(max_chunks):
                opt_state = O.ro(chunk, opt_state=opt_state)
                ops.append(("ro", chunk))
                ro_chunks += 1

                edge_err, nonedge_max = O.evaluate()
                status(f"[{i+1}/{total}: seed {v_seed}] chunk {chunk_idx+1}/{max_chunks} | edge={edge_err:.10f}, nonedge={nonedge_max:.10f}")
                if edge_err <= edge_tol and nonedge_max < -1.0:
                    break

                with torch.no_grad():
                    loss = O.loss_ftn().item()

                if prev_loss is not None:
                    if abs(prev_loss - loss) / max(abs(prev_loss), 1e-12) < tol:
                        break
                prev_loss = loss

            if edge_err > edge_tol or nonedge_max >= -1.0:
                status(f"[{i+1}/{total}] Conditions not met (edge={edge_err:.10f}, nonedge={nonedge_max:.10f}), skipping.")
                continue

            for attempt_idx in range(max_attempts):
                status(f"[{i+1}/{total}] Verifying (attempt {attempt_idx+1}/{max_attempts})...")
                V_np = O.V.detach().cpu().double().numpy()
                result = verify(V_np, O.adj_mask.cpu().numpy(), self.n, self.d, prec=prec)

                if result["result"] == "Verified":
                    Q_np = (V_np * self.L_diag_np) @ V_np.T
                    Q_np = 0.5 * (Q_np + Q_np.T)
                    stats = {
                        "master_seed": seed,
                        "seed": v_seed,
                        "seed_index": i,
                        "ro_iters": ro_chunks * chunk,
                        "admm_iters": admm_count * admm_iters,
                        "schedule": format_schedule(ops),
                        "config": config,
                    }

                    if on_timing is not None:
                        now = time.perf_counter()
                        on_timing({
                            "seed_seconds": now - seed_start,
                            "total_seconds": now - run_start,
                        })

                    return V_np, Q_np, result, stats

                if result.get("message") == "The Jacobian submatrix DF_B is rank-deficient.":
                    status(f"[{i+1}/{total}] Jacobian rank-deficient, skipping.")
                    break

                # The last attempt is a verification only: refining after it
                # would never be verified, since the next seed starts over.
                if attempt_idx < max_attempts - 1:
                    status(f"[{i+1}/{total}] ADMM refine {attempt_idx+1}/{max_attempts-1}...")
                    O.admm(admm_iters, dtype=torch.float64)
                    ops.append(("admm", admm_iters))
                    admm_count += 1

        return None
