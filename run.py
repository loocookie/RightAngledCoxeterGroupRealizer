"""
Run the automated search from the command line.

Same pipeline, same defaults and same archive as app_auto.py. What it adds is
that a long search survives a closed browser, that its progress is a log
rather than a widget, and that the thread count is set before torch is
imported, which the apps cannot do. Several of these run independently of one
another: each draws its own master seed unless --master is given, and the one
used is printed on the first line and recorded in the certificate.

    python run.py Nerves/Pontryagin9.txt -d 5 --prelude 3

Status goes to stderr and the outcome to stdout, so the two can be redirected
apart. Exits 0 when a certificate was produced, 1 otherwise.
"""

import argparse
import os
import random
import sys
import time


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    p.add_argument("graph", help="path to an adjacency-list text file")
    p.add_argument("-d", "--dim", type=int, required=True)
    # torch's CPU generator keeps only the low 32 bits of a seed, so a wider
    # range would alias onto this one and make two records of the same run
    # look like independent attempts.
    p.add_argument("--master", type=int, default=random.randint(0, 2**32 - 1),
                   help="master seed (default: a fresh random one)")
    p.add_argument("--seeds", type=int, default=10, help="starting points to try")
    p.add_argument("--threads", type=int, default=4, help="CPU threads (0 leaves torch alone)")
    p.add_argument("--ro-device", default="cpu")
    p.add_argument("--admm-device", default="cpu")
    p.add_argument("--chunk", type=int, default=1000)
    p.add_argument("--max-chunks", type=int, default=20)
    p.add_argument("--tol", type=float, default=5e-4)
    p.add_argument("--max-stalls", type=int, default=3)
    p.add_argument("--edge-tol", type=float, default=1e-3)
    p.add_argument("--prelude", type=int, default=0, help="ADMM blocks before RO")
    p.add_argument("--admm-iters", type=int, default=250,
                   help="ADMM iterations per block")
    p.add_argument("--verify-every", type=int, default=4,
                   help="ADMM blocks between verifications")
    p.add_argument("--max-attempts", type=int, default=10,
                   help="verifications before giving up on a seed")
    p.add_argument("--prec", type=int, default=256)
    p.add_argument("--name", default=None, help="archive name (default: graph filename)")
    p.add_argument("--out", default=".", help="directory to write the archive into")
    p.add_argument("--quiet", action="store_true", help="suppress the status log")
    return p.parse_args()


args = parse_args()

# Before torch is imported: the pools are sized once, and capping them here
# is measurably better than calling set_num_threads afterwards.
if args.threads > 0:
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)

import torch
from auto_optimize import AutoOptimize, format_elapsed
from core import graph_from_text
from export import build_archive, sanitize_name

if args.threads > 0:
    torch.set_num_threads(args.threads)


def main():
    with open(args.graph, encoding="utf-8") as f:
        graph_text = f.read()

    G, vertices = graph_from_text(graph_text)
    num_edges = sum(len(nb) for nb in G.graph.values()) // 2
    name = args.name or os.path.splitext(os.path.basename(args.graph))[0]

    start = time.perf_counter()

    def status(msg):
        if not args.quiet:
            print(f"[{format_elapsed(time.perf_counter() - start)}] {msg}",
                  file=sys.stderr, flush=True)

    print(f"{name}: N = {G.n}, |E| = {num_edges}, d = {args.dim}, "
          f"master {args.master}, {args.seeds} seeds, "
          f"{torch.get_num_threads()} threads", flush=True)

    V_np, Q_np, verification, stats = AutoOptimize(G, args.dim).check(
        num_seeds=args.seeds,
        seed=args.master,
        ro_device=args.ro_device,
        admm_device=args.admm_device,
        chunk=args.chunk,
        max_chunks=args.max_chunks,
        tol=args.tol,
        max_stalls=args.max_stalls,
        edge_tol=args.edge_tol,
        prelude=args.prelude,
        admm_iters=args.admm_iters,
        verify_every=args.verify_every,
        max_attempts=args.max_attempts,
        prec=args.prec,
        on_status=status,
    )

    if V_np is None:
        msg = (f"No solution found: {stats['ro_failed']} in RO, "
               f"{stats['admm_failed']} in ADMM")
        if stats["admm_failed_seeds"]:
            msg += " (seeds " + ", ".join(str(x) for x in stats["admm_failed_seeds"]) + ")"
        print(msg, flush=True)
        print(f"Time: {format_elapsed(time.perf_counter() - start)}", flush=True)
        return 1

    fname, data = build_archive(
        name=sanitize_name(name),
        graph_text=graph_text,
        vertices=vertices,
        d=args.dim,
        num_edges=num_edges,
        V_np=V_np,
        Q_np=Q_np,
        verification=verification,
        search={"mode": "auto", **stats},
        ro_device=args.ro_device,
        admm_device=args.admm_device,
        threads=torch.get_num_threads(),
    )

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, fname)
    with open(path, "wb") as f:
        f.write(data)

    print(f"Verified. D = {verification['D']:.6g}, r1 = {verification['r1']:.6g}", flush=True)
    print(f"Seed: {stats['seed']} (#{stats['seed_index']} of {args.seeds}) | "
          f"schedule: {stats['schedule']}", flush=True)
    print(f"Time: {format_elapsed(stats['seed_seconds'])} on this seed, "
          f"{format_elapsed(stats['total_seconds'])} in total", flush=True)
    print(path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
