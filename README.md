# RACG Realizer

An implementation of the **RACG hyperbolic realization-and-certification procedure (RACG-HRCP)**: given the defining graph $\mathcal G$ of a right-angled Coxeter group $W_{\mathcal G}$ and a target dimension $d$, it searches for a $d$-dimensional normal matrix of $\mathcal G$, then certifies by rigorous numerics that an exact normal matrix exists near the computed approximate one. On success the output is a certified discrete convex cocompact hyperbolic reflection realization of $W_{\mathcal G}$ in $\mathbb H^d$; otherwise the output is **inconclusive**, and does *not* imply that no such realization exists.

## Problem

For a finite graph $\mathcal G$ with $N$ vertices,

$$
W_{\mathcal G} = \left\langle a_1,\dots,a_N \;\middle|\; a_i^2=1,\ [a_i,a_j]=1 \text{ whenever } \{i,j\}\in E(\mathcal G) \right\rangle .
$$

A **$d$-dimensional normal matrix** of $\mathcal G$ is a matrix $\nu = [\nu_1 \cdots \nu_N] \in \operatorname{Mat}_{(d+1)\times N}(\mathbb R)$ whose columns are spacelike unit vectors in $\mathbb R^{d,1}$ with

$$
\begin{cases}
\nu_i^\top L_d \nu_j = 1 & \text{if } i = j\\
\nu_i^\top L_d \nu_j = 0 & \text{if } \{i,j\} \in E(\mathcal G)\\
\nu_i^\top L_d \nu_j < -1 & \text{if } \{i,j\} \notin E(\mathcal G)
\end{cases}
\qquad
L_d = \begin{bmatrix} I_d & 0 \\ 0 & -1 \end{bmatrix}.
$$

Such a $\nu$ gives $\Gamma_\nu = \langle r_{\nu_1},\dots,r_{\nu_N}\rangle$, a discrete convex cocompact subgroup of $\operatorname{Isom}(\mathbb H^d)$ with $a_i \mapsto r_{\nu_i}$ inducing $W_{\mathcal G} \cong \Gamma_\nu$, and $Q = \nu^\top L_d \nu$ is its Gram matrix. So it suffices to decide whether a $d$-dimensional normal matrix exists.

**Note on coordinates.** The last coordinate is the timelike one, $L_d = \operatorname{diag}(1,\dots,1,-1)$, stored as the vector `L_diag` of its diagonal entries. In the code the matrix `V` stores the $\nu_i$ as **rows**, i.e. `V` $= \nu^\top$, so the Gram matrix is `Q` $=$ `V L_diag V.T` $= \nu^\top L_d \nu$. Apart from this transpose, code names follow the notation used here.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+. The pinned `torch==2.11.0+cu128` wheel targets CUDA 12.8.

CPU and CUDA cross over at roughly $N(d+1) \approx 1000$: below that the kernel-launch overhead dominates and CPU is faster, above it CUDA wins and the gap widens with size.

## Entry points

Two Streamlit apps:

```bash
streamlit run app_auto.py     # automated RACG-HRCP
streamlit run app_manual.py   # run each stage interactively
```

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

### 1. Numerical search — Riemannian optimization (`core.Optimize.ro`)

Each $\nu_i$ is constrained to

$$
\mathcal M = \left\{x = (x_0,\dots,x_d) \in \mathbb R^{d+1} \;\middle|\; x^\top L_d x = x_0^2 + \cdots + x_{d-1}^2 - x_d^2 = 1\right\},
$$

implemented as a custom `geoopt` manifold (`core.DeSitter`), so $\nu \in \mathcal M^N$ and the diagonal conditions $\nu_i^\top L_d \nu_i = 1$ hold by construction. The manifold carries the metric induced from the ambient Euclidean structure of $\mathbb R^{d+1}$ (the metric induced by $L_d$ itself is Lorentzian, hence unusable here); the tangent projection is the Euclidean orthogonal projection onto $T_x\mathcal M = \{v \mid x^\top L_d v = 0\}$, and the retraction is $R_x(v) = \operatorname{proj}_{\mathcal M}(x + v)$, where $\operatorname{proj}_{\mathcal M}$ rescales the spacelike part to restore $x^\top L_d x = 1$.

The remaining conditions are encouraged by minimizing

$$
f(\nu) = k_1 \cdot \frac{\sum_{\{i, j\} \in E(\mathcal G)} \sqrt{\bigl(\nu_i^\top L_d \nu_j\bigr)^2 + \epsilon}}{|E(\mathcal G)|} + k_2 \cdot \frac{\sum_{\{i, j\} \notin E(\mathcal G)} \operatorname{softplus}\bigl(k_3\bigl(\nu_i^\top L_d \nu_j + 1\bigr)\bigr)}{\frac{N(N-1)}{2} - |E(\mathcal G)|}
$$

with $k_1 = 70$, $k_2 = 20$, $k_3 = 50$, $\epsilon = 10^{-6}$, using Riemannian Adam with learning rate $10^{-2}$. Both terms are means over the edge and non-edge pairs respectively. The problem is nonconvex, so the result depends on the initial point; multiple runs from different seeds are used.

Two residuals are reported:

| Quantity | Meaning | Target |
|---|---|---|
| Maximum orthogonality error | $\max_{\{i,j\} \in E(\mathcal G)} \lvert \nu_i^\top L_d \nu_j \rvert$ | $\approx 0$ |
| Maximum hyperparallel inner product | $\max_{\{i,j\} \notin E(\mathcal G)} \nu_i^\top L_d \nu_j$ | $< -1$ |

### 2. Refinement — ADMM (`core.Optimize.admm`)

This stage optimizes the Gram matrix $Q = \nu^\top L_d \nu$ directly, splitting the conditions into

$$
\mathcal C_{elt} = \left\{Q \ \middle| \ Q_{ij} = 1 \text{ if } i = j,\quad Q_{ij} = 0 \text{ if } \{i,j\} \in E(\mathcal G),\quad Q_{ij} \le -1 \text{ if } \{i,j\} \notin E(\mathcal G)\right\},
$$

$$
\mathcal C_{sig} = \left\{Q \ \middle| \ Q^\top = Q,\ \operatorname{sig}(Q) = (s, t, N-s-t) \text{ for some } s \in \{0,\dots,d\},\ t \in \{0,1\}\right\},
$$

and running ADMM on $\operatorname*{argmin}\ f_{elt}(X) + g_{sig}(Z)$ subject to $X - Z = 0$, where $f_{elt}$ and $g_{sig}$ are the indicator functions of $\mathcal C_{elt}$ and $\mathcal C_{sig}$. Both sets are the closures of the original non-closed conditions $Q_{ij} < -1$ and $t = 1$, so that the projections exist.

The updates are the explicit projections:

- `project_element` $\to X^{k+1}$, symmetric with $X^{k+1}_{ij} = 1$ on the diagonal, $0$ on edges, and $\min\{(Z^k - U^k)_{ij},\, -1\}$ on non-edges;
- `project_signature` $\to Z^{k+1} = \min\{\lambda_1, 0\}\, v_1 v_1^\top + \sum_{i=N-d+1}^{N} \max\{\lambda_i, 0\}\, v_i v_i^\top$, where $v_1,\dots,v_N$ are orthonormal eigenvectors of $X^{k+1} + U^k$ with $\lambda_1 \le \cdots \le \lambda_N$;
- $U^{k+1} = U^k + X^{k+1} - Z^{k+1}$.

ADMM is initialized at $X^0 = Z^0 = \hat Q$, $U^0 = 0$, where $\hat Q = \hat\nu^\top L_d \hat\nu$ comes from stage 1; symmetry is preserved by every update. Since the verification stage needs $\hat\nu$ rather than $\hat Q$, the last iterate is passed through `project_signature` once more and then factored spectrally,

$$
\hat Q = -\lambda_1 w w^\top + \sum_{i=N-d+1}^{N} \lambda_i v_i v_i^\top \quad\longmapsto\quad \hat\nu ,
$$

taking the timelike column from the negative eigenvalue and the $d$ spacelike columns from the largest ones. The time orientation is normalized and the columns are pushed back onto $\mathcal M$.

The two stages are complementary: Riemannian optimization reaches a neighborhood of feasibility quickly but stalls before certification precision is reached, while ADMM refines effectively near a local minimum but performs poorly from an arbitrary start. Neither carries a convergence guarantee; soundness rests entirely on stage 3.

### 3. Rigorous verification (`verify.verify`)

Let

$$
F(v) = \bigl(v_1^\top L_d v_1 - 1,\ \dots,\ v_N^\top L_d v_N - 1,\ v_{i_1}^\top L_d v_{j_1},\ \dots,\ v_{i_{|E(\mathcal G)|}}^\top L_d v_{j_{|E(\mathcal G)|}}\bigr),
$$

so that $F(\nu) = 0$ is exactly the system of equality conditions, and identify $\operatorname{Mat}_{(d+1)\times N}(\mathbb R)$ with $\mathbb R^{N(d+1)}$. Verification applies the Chen–Womersley theorem for underdetermined systems. Assuming $N + |E(\mathcal G)| \le N(d+1)$, pick $\mathcal B \subseteq \{1,\dots,N(d+1)\}$ with $|\mathcal B| = N + |E(\mathcal G)|$ such that $F'_{\mathcal B}(\hat\nu)$ is invertible — chosen here by column-pivoted QR, a choice needing no certification since it is confirmed by the successful ball-arithmetic inversion — set $\mathcal N = \mathcal B^c$, and compute

$$
\eta = \|F'_{\mathcal B}(\hat\nu)^{-1} F(\hat\nu)\|_\infty, \qquad \beta = \|F'_{\mathcal B}(\hat\nu)^{-1}\|_\infty, \qquad K = 2(d+1),
$$

$K$ being the global Lipschitz bound of $F'$ in the $\infty$-norm. If the discriminant

$$
D = 1 - 4\eta\beta(d+1) = 1 - 2K\eta\beta \ \ge\ 0 ,
$$

then an exact solution $\nu$ of $F(\nu) = 0$ exists in

$$
X = \bigl\{v \in \mathbb R^{N(d+1)} \mid \|v_{\mathcal B} - \hat\nu_{\mathcal B}\|_\infty \le r_1,\ v_{\mathcal N} = \hat\nu_{\mathcal N}\bigr\},
\qquad
r_1 = \frac{1 - \sqrt D}{2\beta(d+1)} = \frac{1 - \sqrt D}{K\beta}.
$$

The enclosure of $D$ is tested against $0$ from below and $r_1$ is rounded outward, so both the criterion and the radius are rigorous.

The strict inequalities $\nu_i^\top L_d \nu_j < -1$ for $\{i,j\} \notin E(\mathcal G)$ are then checked over all of $X$: the ball matrix with midpoint $\hat\nu$, radius $r_1$ at indices in $\mathcal B$ and radius $0$ at indices in $\mathcal N$, is evaluated in ball arithmetic (`python-flint` / Arb). Every computation except the choice of $\mathcal B$ is carried out in ball arithmetic, and `Verified` is reported only when the enclosure of every non-edge inner product lies entirely in $(-\infty, -1)$.

The verifier returns one of two results:

| Result | Meaning |
|---|---|
| `Verified` | $D \ge 0$ and every non-edge ball lies below $-1$. A $d$-dimensional normal matrix of $\mathcal G$ exists, so $W_{\mathcal G}$ is realized in $\mathbb H^d$. |
| `Inconclusive` | One of: $N + \lvert E(\mathcal G)\rvert > N(d+1)$ (too many constraints); $F'_{\mathcal B}(\hat\nu)$ rank-deficient; $D < 0$; some non-edge enclosure not contained in $(-\infty,-1)$. Refine further, or restart from another seed. |

On success the fields returned are `D` (a certified lower bound for $D \ge 0$; larger is a stronger certificate), `r1` ($r_1$), `eta` ($\eta$), `beta` ($\beta$), `K` ($= 2(d+1)$), and `prec`, the working precision in bits (default 256).

## Automated mode (`app_auto.py`)

`AutoOptimize.check` implements the automated RACG-HRCP loop: for each of $k$ random initial points, run Riemannian optimization in chunks until the residuals pass the thresholds, or the loss stops improving, or the chunk budget is exhausted; then alternate verification and ADMM refinement up to `Max refine` times. It returns on the first `Verified`, and reports no solution found otherwise. A rank-deficient $F'_{\mathcal B}(\hat\nu)$ abandons the current initial point immediately and moves on to the next.

| Setting | Role |
|---|---|
| `Num seeds` | number of random initial points $\hat\nu \in \mathcal M^N$ |
| `Seed` | master seed generating the per-run seeds |
| `Chunk size` | Riemannian optimization iterations per chunk |
| `Max chunks` | chunk budget per initial point |
| `Loss tol` | relative loss-change threshold; below it, the run is judged stuck in a poor local minimum and abandoned |
| `Edge tol` | threshold on $\max_{\{i,j\}\in E(\mathcal G)} \lvert \nu_i^\top L_d \nu_j \rvert$; together with $\max_{\{i,j\}\notin E(\mathcal G)} \nu_i^\top L_d \nu_j < -1$ this is the test for "sufficiently close to feasibility" |
| `ADMM iters` | ADMM iterations per refinement attempt |
| `Max attempts` | verify/refine attempts per initial point |
| `Precision (bits)` | ball-arithmetic precision `prec` |

## Manual mode (`app_manual.py`)

The same stages, driven by hand:

1. **Fixed seed / Random seed** — draw a new initial $\hat\nu$ on $\mathcal M^N$.
2. **Fit** — Riemannian optimization for `Iterations` steps; repeated clicks continue from the current optimizer state. Watch the two residuals; roughly, orthogonality error $< 10^{-3}$ with every non-edge inner product $< -1$ is a reasonable point to move on.
3. **Force float64** — switch to double precision. Enable this before refining for certification; it disables reseeding and `Fit`.
4. **Refine** — ADMM for `Iterations` steps.
5. **Verify** — run the certification of stage 3 at `Precision (bits)` working precision.

Typical loop:

```
Fit (many iterations)
  -> residuals: orthogonality error small, all non-edge inner products < -1
  -> enable Force float64
  -> Refine
  -> Verify
  -> if Inconclusive: Refine -> Verify (repeat)
  -> if still stuck: new random seed
```

**Show Data** (available for $N \le 100$) shows a heatmap of the Gram matrix $Q$ under a $\tanh$ color scale that emphasizes values near $0$, together with the raw `V` $= \nu^\top$ and `Q`.

## Output archive

Both apps export a single zip, and only from a `Verified` state — in the manual app the download disappears again as soon as anything invalidates the certificate (a `Fit`, a `Refine`, a reseed, or a change of `Precision (bits)`).

Enter a `Name`; the archive is `<name>_d<d>_<UTC timestamp>.zip` and every entry repeats that stem, so a flat extract stays identifiable:

| Entry | Contents |
|---|---|
| `<stem>_V.npy` | $\hat\nu^\top$ as float64, rows indexed as in `vertices` |
| `<stem>_Q.npy` | the Gram matrix $Q$ |
| `<stem>_V.txt` | the same $\hat\nu^\top$ at `%.17g`, for reading without numpy |
| `<stem>_graph.txt` | the adjacency list exactly as entered, so the run can be reproduced |
| `<stem>_certificate.json` | the verifier output plus $d$, $N$, $\lvert E(\mathcal G)\rvert$, the vertex names in row order, the seed and iteration counts, the environment (device, torch/numpy/python-flint versions, platform), and the creation time |

The vertex list matters: the apps rename vertices to $0,\dots,N-1$ internally, and it is the only record of which row of $\hat\nu^\top$ belongs to which vertex. `certificate.json` also carries a `notes` field stating that `D` is a certified *lower* bound and `r1` a certified *upper* bound, since the values alone do not say which way they are rounded.

### Reproducibility

Both apps draw their initial point through the same `core.random_start(N, d, seed)`, which uses a private `torch.Generator` on the CPU. So a seed reported by the automated app can be typed into the manual app's `Fixed seed` and reproduces the same $\hat\nu$ bit-for-bit — and the same certificate, given the same `ro_iters` / `admm_iters` and the same device. Generating on the CPU also means the starting point does not depend on where the optimization then runs, and the global RNG is left untouched.

Re-running the *search* elsewhere is best-effort: float32 kernels differ across CPU ISAs, GPU architectures, thread counts and torch versions, and 5000 Adam steps amplify any such difference. This is why the environment is recorded. It does not affect the result — the certificate depends only on `V.npy`, which anyone can re-verify with `verify.verify` on any machine.

## Files

| File | Contents |
|---|---|
| `core.py` | `DeSitter` (the manifold $\mathcal M$), `Graph`, `random_start`, `Optimize.ro` (Riemannian optimization), `Optimize.admm` (ADMM refinement) |
| `verify.py` | `verify` — Chen–Womersley certification in Arb ball arithmetic |
| `auto_optimize.py` | `AutoOptimize.check` — the automated RACG-HRCP loop |
| `export.py` | `build_archive` — bundles one certified run into a zip |
| `app_auto.py` | Streamlit UI, automated mode |
| `app_manual.py` | Streamlit UI, manual mode |
