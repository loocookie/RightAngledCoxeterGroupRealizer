# RACG Realizer

An implementation of the **RACG hyperbolic realization-and-certification procedure (RACG-HRCP)**: given the defining graph $\mathcal G$ of a right-angled Coxeter group $W_{\mathcal G}$ and a target dimension $d$, it searches for a $d$-dimensional normal matrix of $\mathcal G$, then certifies by rigorous numerics that an exact normal matrix exists near the computed approximate one. On success the output is a certified discrete convex cocompact hyperbolic reflection realization of $W_{\mathcal G}$ in $\mathbb H^d$; otherwise the output is **inconclusive**, and does *not* imply that no such realization exists.

The definitions, the optimization objective and the certification theorem are stated and proved in the accompanying paper. This file only describes what the code does and how to run it.

## Problem

For a finite graph $\mathcal G$ with $N$ vertices,

$$
W_{\mathcal G} = \langle a_1,\dots,a_N \mid a_i^2 = 1,\ [a_i,a_j] = 1 \text{ whenever } \lbrace i,j \rbrace \in E(\mathcal G) \rangle .
$$

A **$d$-dimensional normal matrix** of $\mathcal G$ is a matrix $\nu = [\nu_1 \cdots \nu_N] \in \mathrm{Mat}_{(d+1)\times N}(\mathbb R)$ whose columns are spacelike unit vectors in $\mathbb R^{d,1}$ with

$$
\begin{cases}
\nu_i^\top L_d \nu_j = 1 & \text{if } i = j \\
\nu_i^\top L_d \nu_j = 0 & \text{if } \lbrace i,j \rbrace \in E(\mathcal G) \\
\nu_i^\top L_d \nu_j < -1 & \text{if } \lbrace i,j \rbrace \notin E(\mathcal G)
\end{cases}
\qquad
L_d = \mathrm{diag}(I_d, -1).
$$

Such a $\nu$ gives $\Gamma_\nu = \langle r_{\nu_1},\dots,r_{\nu_N}\rangle$, a discrete convex cocompact subgroup of $\mathrm{Isom}(\mathbb H^d)$ with $a_i \mapsto r_{\nu_i}$ inducing $W_{\mathcal G} \cong \Gamma_\nu$, and $Q = \nu^\top L_d \nu$ is its Gram matrix. So it suffices to decide whether a $d$-dimensional normal matrix exists.

**One difference from the paper's notation:** the code stores the normal vectors as *rows*, so `V` is the transpose of the paper's $\nu$, and `Q` $=$ `V L_diag V.T` $= \nu^\top L_d \nu$.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+. The pinned `torch==2.11.0+cu128` wheel targets CUDA 12.8.

The two stages want different hardware, and every entry point lets you choose `RO device` and `ADMM device` separately. The larger the graph, the likelier CUDA is to win, and ADMM turns over first: each of its iterations takes an eigendecomposition of the $N \times N$ Gram matrix, while an RO iteration is small enough that per-iteration launch overhead, not arithmetic, decides. So the pairing to try first on a large graph is the CPU for `RO device` and CUDA for `ADMM device`. Where the crossovers fall depends on the machine, so time both on yours. Cost grows with $N^2$ and only weakly with $d$, which enters through the matmul rather than the elementwise passes over the Gram matrix.

`Threads` caps the CPU threads. The matrices here are small, so the linear algebra scales poorly across cores and PyTorch's default of one thread per logical core can spend more on synchronization than it saves — on some machines it is slower than a single thread. Worth timing a few values before committing to a long run. The setting is part of the reproduction conditions and is recorded in the certificate: it changes how the reductions are split, so the same seed at a different thread count follows a different search path. Since the search is many independent seeds, several processes at a low thread count each will finish sooner than one process using every core.

## Entry points

```bash
streamlit run app_auto.py     # automated RACG-HRCP
streamlit run app_manual.py   # run each stage interactively
python run.py Nerves/Pontryagin9.txt -d 5 --prelude 3
```

`run.py` is `app_auto.py` without the browser: the same pipeline, defaults and archive, driven by flags (`--help` lists them). Use it for searches long enough that a closed tab would be costly, and when the progress log is worth keeping. It writes the archive to `--out` and exits non-zero when no certificate was produced.

## Graph format

Adjacency list, one vertex per line:

```
vertex: neighbor1, neighbor2, ...
```

Example — the path on 4 vertices:

```
1: 2
2: 1, 3
3: 2, 4
4: 3
```

Vertex names are arbitrary strings and are renamed to $0,\dots,N-1$ internally. The list must be symmetric: if `u` lists `v`, then `v` must list `u`.

For the search to be meaningful, $\mathcal G$ should be **no-square**, i.e. contain no induced $4$-cycle; this is exactly the condition for $W_{\mathcal G}$ to be Gromov-hyperbolic.

`Dimension` is $d$, with $2 \le d \le N-1$.

## Pipeline

**1. Riemannian optimization** (`core.Optimize.ro`). Each $\nu_i$ is constrained to the manifold $\nu_i^\top L_d \nu_i = 1$, implemented as a custom `geoopt` manifold (`core.DeSitter`), so the diagonal conditions hold by construction. Riemannian Adam then minimizes an objective penalizing edge inner products away from $0$ and non-edge inner products above $-1$. The problem is nonconvex, so the result depends on the initial point and several seeds are tried.

**2. ADMM refinement** (`core.Optimize.admm`). Runs on the Gram matrix $Q$ directly, alternating a projection onto the entrywise conditions with a projection onto the eigenvalue-signature condition.

Both stages are needed, and in this order. Riemannian optimization reaches a neighborhood of feasibility quickly, but stalls well short of the precision certification needs — more iterations do not help. ADMM does not stall there, because each step enforces the constraints by projection rather than by following a gradient; but the signature projection is nonconvex, so ADMM behaves poorly from an arbitrary starting point. Hence RO first, then ADMM. **In the manual app this means `Fit` until the residuals stop improving, then `Refine` — running `Refine` from a fresh seed will not work.**

**3. Verification** (`verify.verify`). Applies the Chen–Womersley criterion for underdetermined systems to the equality constraints, and checks the strict inequalities over the resulting enclosure. Every computation except the choice of the basis index set is carried out in ball arithmetic (`python-flint` / Arb), so a `Verified` verdict is rigorous.

Neither search stage carries a convergence guarantee; soundness rests entirely on stage 3.

Verification is the memory-hungry step. It builds dense ball-arithmetic matrices whose shapes come from the number of equality constraints, $N + \lvert E(\mathcal G) \rvert$, and the number of unknowns, $N(d+1)$, and allocates them all at once — there is no streaming mode. A working figure for the total is

$$100 \bigl(N + \lvert E(\mathcal G) \rvert\bigr)\bigl(N + \lvert E(\mathcal G) \rvert + N(d+1)\bigr) \text{ bytes},$$

which exhausts a 32 GB machine once that product passes a few times $10^8$. **The failure is a `MemoryError`, not an `Inconclusive`** — the verifier has no verdict to report, it simply cannot run. The requirement grows like $N^2$, so doubling the available memory raises the largest workable $N$ by only about $\sqrt 2$. The unrelated case of more constraints than unknowns, $N + \lvert E(\mathcal G) \rvert > N(d+1)$, is checked before anything large is allocated and does report `Inconclusive`.

## Reading the certificate

| Result | Meaning |
|---|---|
| `Verified` | An exact $d$-dimensional normal matrix of $\mathcal G$ exists near the computed one, so $W_{\mathcal G}$ is realized in $\mathbb H^d$. |
| `Inconclusive` | The criterion did not pass, or the constraints outnumber the unknowns, or the Jacobian submatrix was rank-deficient. Refine further, or restart from another seed. |

Every entry point reports the residuals the search works against: `edge`, the largest $\lvert \nu_i^\top L_d \nu_j \rvert$ over edges, and `nonedge`, the largest $\nu_i^\top L_d \nu_j$ over non-edges, which has to stay below $-1$.

On success these fields are reported, and `D` comes back on a failed attempt too, so the run can be watched climbing towards $0$:

| Field | Meaning |
|---|---|
| `D` | the discriminant of the criterion; passes when $D \ge 0$, and larger is a stronger certificate. Reported as a certified **lower** bound |
| `r1` | radius of the enclosure guaranteed to contain an exact solution. Reported as a certified **upper** bound |
| `eta` | residual of the approximate solution — how converged the search is |
| `beta` | norm of the inverse Jacobian submatrix; a conditioning measure of the realization, and unlike `eta` it does not improve with more refinement |
| `K` | Lipschitz bound of the Jacobian, $2(d+1)$ |
| `prec` | working precision of the ball arithmetic, in bits |

The automated search stops at the first point that passes, so `V` is only as accurate as certification demanded and `eta` and `r1` are correspondingly loose. If you want a sharper normal matrix — a smaller residual and a tighter enclosure — run more ADMM before verifying. The manual app is the place to do that, and since a seed from an automated run reproduces its starting point exactly, an automated result can be picked up there and refined further.

## Manual mode

1. **Fixed seed / Random seed** — draw a new initial point.
2. **Fit** — Riemannian optimization for `Iterations` steps; repeated clicks continue from the current optimizer state.
3. **Force float64** — switch to double precision. Enable before refining for certification; it disables reseeding and `Fit`.
4. **Refine** — ADMM for `Iterations` steps, repeated `Blocks` times. The two are separate because each block restarts ADMM, and several short blocks refine further than one long one.
5. **Verify** — certify at `Precision (bits)` working precision.

```
Fit (many iterations)
  -> residuals: edge close to 0, nonedge below -1
  -> enable Force float64
  -> Refine
  -> Verify
  -> if Inconclusive: Refine -> Verify (repeat)
  -> if still stuck: new random seed
```

**Show Data** (available for $N \le 100$) shows a heatmap of $Q$ under a $\tanh$ color scale that emphasizes values near $0$, together with the raw `V` and `Q`.

## Automated mode

`app_auto.py` runs the whole loop: for each of `Num seeds` random initial points, Riemannian optimization in chunks until the residuals pass — `edge` at most `Edge tol`, `nonedge` strictly below $-1$ — or the seed is judged stuck, then alternating verification and ADMM refinement. It stops at the first `Verified`, and on failure reports how many initial points were lost at each of the two stages. The `Advanced` expander groups the budgets and thresholds by the stage they act on; the defaults suit small graphs, and a run that reports no solution should first be retried with a larger budget rather than read as evidence of none.

A seed is judged stuck once `Max stalls` chunks have failed to improve the loss on its best value so far by a relative `Loss tol`. The comparison is against the best value seen, so a loss that oscillates without improving still counts as stalled. The problem is nonconvex and no seed is guaranteed to converge, so the strategy is to try many initial points and cut the unpromising ones early; a seed dropped too soon costs time, not correctness, since the certificate stands on its own. Both settings are meant to be judged by feel rather than computed — a larger graph improves less per chunk, and so wants a smaller `Loss tol` as well as more `Max chunks`, since it needs more iterations before the residuals come down.

`Prelude blocks` runs that many blocks of `ADMM iters` on the random initial point itself, before any Riemannian optimization. The projections put an arbitrary Gram matrix onto one that already has the right diagonal, zeros on edges and the right signature, which is a far better place for the search to start; on the two graphs tried it raised the share of initial points reaching the thresholds several-fold. It defaults to $0$, which reproduces the behaviour without it. A larger graph needs more blocks before the projections take hold, so a prelude that helps on a small graph can leave a large one almost at its starting point. A point that already passes after the prelude skips the search entirely.

`ADMM iters` is the block size, and `Verify every` how many blocks are run between two verifications. The split matters because the two are unrelated costs: a block is cheap, while a verification is a dense factorization in ball arithmetic and can outweigh several blocks on its own. Each `admm` call restarts from a dual variable of zero and re-imposes the rank and signature exactly, so cutting a fixed budget into more blocks is not the same computation — on the graphs tried, blocks far larger than the default stalled outright, and the improvement per iteration was best at a few hundred. Since the prelude uses the same block size, its total is `Prelude blocks` × `ADMM iters`, and lowering one means raising the other to keep it.

`Max attempts` counts verifications, not refinements, so a seed gets one fewer round of refinement than that — the last attempt only verifies, since anything refined after it would be abandoned with the seed. The refinement budget for one seed is therefore (`Max attempts` − 1) × `Verify every` × `ADMM iters`.

Passing the thresholds does not hand the point straight to ADMM. The search keeps running for a further $\max(5000,\ 0.15\,t)$ iterations, where $t$ is what it took to get there, and then falls back to the iterate with the largest non-edge margin among those whose orthogonality error is no worse than at the moment of passing. A point that only just clears $\nu_i^\top L_d \nu_j < -1$ makes a poor starting point for ADMM, and the fallback rule means this step cannot leave the search worse off than stopping at the threshold would have. The lower bound matters because an initial point good enough to pass within a chunk or two is the least refined of all.

## Output archive

Every entry point exports the same single zip, and only from a `Verified` state — in the manual app the download disappears again as soon as anything invalidates the certificate (a `Fit`, a `Refine`, a reseed, or a change of `Precision (bits)`).

Enter a `Name`; the archive is `<name>_d<d>_<UTC timestamp>.zip` and every entry repeats that stem, so a flat extract stays identifiable:

| Entry | Contents |
|---|---|
| `<stem>_V.npy` | `V` as float64, rows indexed as in `vertices` |
| `<stem>_Q.npy` | the Gram matrix `Q` |
| `<stem>_V_normalized.npy` | each row of `V` divided by its own last coordinate, so every row ends in `1` and keeps its direction — a convenience view, not a normal matrix |
| `<stem>_V.txt`, `<stem>_V_normalized.txt` | the same two matrices at `%.17g`, for reading without numpy |
| `<stem>_graph.txt` | the adjacency list exactly as entered, so the run can be reproduced |
| `<stem>_certificate.json` | the verifier output plus $d$, $N$, $\lvert E(\mathcal G) \rvert$, the vertex names in row order, the full search record (seeds, schedule, and every search parameter), the environment (both devices, torch/numpy/python-flint versions, platform), and the creation time |

The vertex list matters: the apps rename vertices to $0,\dots,N-1$ internally, and it is the only record of which row of `V` belongs to which vertex.

The export negates `V` as a whole when its last coordinates come out negative. Both $Q$ and the certificate are invariant under a global sign change, so this happens after verification and needs no re-check.

### Reproducibility

Every entry point draws its initial point through the same `core.random_start(N, d, seed)`, which uses a private `torch.Generator` on the CPU. So a seed reported by the automated app can be typed into the manual app's `Fixed seed` and reproduces the same starting point bit-for-bit — and the same certificate, given the same schedule and the same devices. Drawing it on the CPU also means the starting point does not depend on which devices the stages then run on.

For an automated run the certificate records the whole invocation, not just the outcome: the `master_seed` typed into the app, the `seed` actually used and its 0-based `seed_index` among the `num_seeds` drawn from the master, a `config` block that mirrors the `Advanced` settings one for one, and the elapsed time both for the successful seed and for the run as a whole. That is enough to re-issue the same automated run from the certificate alone, and it makes explicit how many initial points were tried before one succeeded.

The schedule is recorded as a run-length encoded log such as `ro 5000x3 -> admm 1000x2`, because the block structure matters and totals are not enough: each `admm` call restarts from $U = 0$, so $1000 \times 3$ is not $3000$, and an `admm` call clears the optimizer state, so a `Fit` that follows a `Refine` restarts Adam rather than continuing it. Consecutive `Fit` clicks do carry the state and reproduce one long run exactly.

Re-running the *search* elsewhere is best-effort: float32 kernels differ across CPU ISAs, GPU architectures, thread counts and torch versions, and thousands of Adam steps amplify any such difference. This is why the environment is recorded. It does not affect the result — the certificate depends only on `V.npy`, which anyone can re-verify with `verify.verify` on any machine.

## Files

| File | Contents |
|---|---|
| `core.py` | `DeSitter` (the constraint manifold), `Graph`, `graph_from_text`, `random_start`, `Optimize.ro` (Riemannian optimization), `Optimize.admm` (ADMM refinement) |
| `verify.py` | `verify` — Chen–Womersley certification in Arb ball arithmetic |
| `auto_optimize.py` | `AutoOptimize.check` — the automated RACG-HRCP loop |
| `export.py` | `build_archive` — bundles one certified run into a zip |
| `app_auto.py` | Streamlit UI, automated mode |
| `app_manual.py` | Streamlit UI, manual mode |
| `run.py` | Command-line automated mode |
