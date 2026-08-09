import time

import numpy as np
import torch
from core import Optimize, random_start
from export import format_schedule
from verify import verify


POLISH_MIN_ITERS = 5000
POLISH_FRACTION = 0.15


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

    def check(self, num_seeds, seed=None, ro_device="cpu", admm_device=None,
              chunk=5000, max_chunks=20, tol=1e-4, max_stalls=3,
              edge_tol=0.001, prelude=0,
              admm_iters=250, verify_every=4, max_attempts=10,
              prec=256, on_status=None):

        def status(msg):
            if on_status is not None:
                on_status(msg)

        run_start = time.perf_counter()

        config = {
            "num_seeds": num_seeds,
            "chunk": chunk,
            "max_chunks": max_chunks,
            "tol": tol,
            "max_stalls": max_stalls,
            "edge_tol": edge_tol,
            "prelude": prelude,
            "admm_iters": admm_iters,
            "verify_every": verify_every,
            "max_attempts": max_attempts,
            "prec": prec,
        }

        status("generating starting points...")
        V_starts, v_seeds = self.get_starting_rnd(num_seeds, seed=seed)

        e = int(np.triu(self.adj_mask_np, k=1).sum())
        if e + self.n > self.n * self.r:
            return None, None, None, {"ro_failed": 0, "admm_failed": 0,
                                      "admm_failed_seeds": []}

        total = len(V_starts)
        ro_failed = 0
        admm_failed = 0
        admm_failed_seeds = []

        for i, (V_init, v_seed) in enumerate(zip(V_starts, v_seeds)):
            O = Optimize(self.G, self.d, V_init, ro_device)
            seed_start = time.perf_counter()
            ops = []
            admm_count = 0

            for b in range(prelude):
                status(f"[{i+1}/{total}: seed {v_seed}] prelude {b+1}/{prelude}")
                O.admm(admm_iters, dtype=torch.float32, device=admm_device)
                ops.append(("admm", admm_iters))

            edge_err, nonedge_max = O.evaluate()
            status(f"[{i+1}/{total}: seed {v_seed}] ro 0/{max_chunks} | edge: {edge_err:.10f}, nonedge: {nonedge_max:.10f}")
            opt_state = None
            best_loss = float("inf")
            stalls = 0
            ro_chunks = 0
            qualified = edge_err <= edge_tol and nonedge_max < -1.0

            while not qualified and ro_chunks < max_chunks:
                opt_state = O.ro(chunk, opt_state=opt_state)
                ops.append(("ro", chunk))
                ro_chunks += 1

                edge_err, nonedge_max = O.evaluate()
                status(f"[{i+1}/{total}: seed {v_seed}] ro {ro_chunks}/{max_chunks} | edge: {edge_err:.10f}, nonedge: {nonedge_max:.10f}")
                if edge_err <= edge_tol and nonedge_max < -1.0:
                    qualified = True
                    break

                with torch.no_grad():
                    loss = O.loss_ftn().item()

                if loss < best_loss * (1 - tol):
                    best_loss = loss
                else:
                    stalls += 1
                    if stalls >= max_stalls:
                        break

            if not qualified:
                status(f"[{i+1}/{total}: seed {v_seed}] ro {ro_chunks}/{max_chunks} | edge: {edge_err:.10f}, nonedge: {nonedge_max:.10f} | skipped")
                ro_failed += 1
                continue

            entry_edge = edge_err
            best_V = O.V.detach().clone()
            best_nonedge = nonedge_max

            polish_iters = max(POLISH_MIN_ITERS, int(-(-POLISH_FRACTION * ro_chunks * chunk // 1)))
            polish_steps = int(-(-polish_iters // chunk))
            for step in range(polish_steps):
                opt_state = O.ro(chunk, opt_state=opt_state)
                ops.append(("ro", chunk))
                ro_chunks += 1

                edge_err, nonedge_max = O.evaluate()
                keep = edge_err <= entry_edge and nonedge_max < best_nonedge
                if keep:
                    best_V = O.V.detach().clone()
                    best_nonedge = nonedge_max
                status(f"[{i+1}/{total}: seed {v_seed}] polish {step+1}/{polish_steps} | "
                       f"edge: {edge_err:.10f}, nonedge: {nonedge_max:.10f}{' | kept' if keep else ''}")

            O.V.data.copy_(best_V)

            for attempt_idx in range(max_attempts):
                edge_now, nonedge_now = O.evaluate()
                status(f"[{i+1}/{total}: seed {v_seed}] verify {attempt_idx+1}/{max_attempts} | "
                       f"edge: {edge_now:.10f}, nonedge: {nonedge_now:.10f}")
                V_np = O.V.detach().cpu().double().numpy()
                result = verify(V_np, O.adj_mask.cpu().numpy(), self.n, self.d, prec=prec)

                if result["result"] == "Verified":
                    now = time.perf_counter()
                    Q_np = (V_np * self.L_diag_np) @ V_np.T
                    Q_np = 0.5 * (Q_np + Q_np.T)
                    stats = {
                        "master_seed": seed,
                        "seed": v_seed,
                        "seed_index": i,
                        "ro_iters": ro_chunks * chunk,
                        "admm_iters": admm_count * admm_iters,
                        "schedule": format_schedule(ops),
                        "seed_seconds": round(now - seed_start, 3),
                        "total_seconds": round(now - run_start, 3),
                        "config": config,
                    }

                    return V_np, Q_np, result, stats

                d_txt = f"{result['D']:.6g}" if "D" in result else result.get("message", "n/a")

                # The last attempt is a verification only: refining after it
                # would never be verified, since the next seed starts over.
                if attempt_idx < max_attempts - 1:
                    for b in range(verify_every):
                        status(f"[{i+1}/{total}: seed {v_seed}] admm {b+1}/{verify_every} "
                               f"| D: {d_txt}")
                        O.admm(admm_iters, dtype=torch.float64, device=admm_device)
                        ops.append(("admm", admm_iters))
                        admm_count += 1

            admm_failed += 1
            admm_failed_seeds.append(v_seed)
            status(f"[{i+1}/{total}: seed {v_seed}] verify {max_attempts}/{max_attempts} | D: {d_txt} | skipped")

        return None, None, None, {"ro_failed": ro_failed, "admm_failed": admm_failed,
                                  "admm_failed_seeds": admm_failed_seeds}
