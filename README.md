# Right-Angled Coxeter Group Realizer

A tool for finding and certifying embeddings of graphs as nerves of right-angled Coxeter groups (RACGs) acting on real hyperbolic space.

## Background

Given a flag-no-square graph $L$, the associated RACG $W_L$ is Gromov-hyperbolic. This tool searches for a geometric realization of $W_L$ as a right-angled reflection group in $\mathrm{Isom}(\mathbb{H}^n)$, by embedding the vertices of $L$ as unit spacelike vectors in $\mathbb{R}^{n,1}$ satisfying:

- **Adjacent pairs** $(i, j) \in E(L)$: $\langle v_i, v_j \rangle_J = 0$ (orthogonal hyperplanes)
- **Non-adjacent pairs** $i \not\sim j$: $\langle v_i, v_j \rangle_J < -1$ (hyperparallel hyperplanes)
- **Normalization**: $\langle v_i, v_i \rangle_J = 1$ (unit spacelike vectors)

where $\langle u, v \rangle_J = -u_0 v_0 + u_1 v_1 + \cdots + u_n v_n$ is the Lorentz inner product.

The vectors $v_i$ lie on the 1-sheeted hyperboloid (de Sitter space) in $\mathbb{R}^{n,1}$.

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.10+ and a CUDA-capable GPU (CUDA 12.8).

## Running

```bash
streamlit run app.py
```

## Graph Format

The graph is specified as an adjacency list, one vertex per line:

```
vertex: neighbor1, neighbor2, ...
```

Example — a path graph on 4 vertices:
```
1: 2
2: 1, 3
3: 2, 4
4: 3
```

Vertex names can be any string (integers, letters, etc.). The graph must be **undirected**: if `u` lists `v` as a neighbor, `v` must also list `u`.

For this tool to be meaningful, the graph should be **flag-no-square** — i.e., every clique spans a simplex, and there are no induced 4-cycles without a diagonal.

## Settings

| Setting | Description |
|---|---|
| **Device** | CPU or CUDA (GPU). CUDA strongly recommended for large graphs. |
| **Graph** | Adjacency list of the graph $L$. |
| **Dimension** | Embedding dimension $n$. The vectors live in $\mathbb{R}^{n+1}$. Must be at least 2 and at most $\|V(L)\| - 1$. |

## Workflow

### 1. Fit

Click **Fit** to run Riemannian gradient descent on the de Sitter manifold, minimizing a loss that penalizes non-zero inner products on edges and inner products $\geq -1$ on non-edges.

**Iterations**: number of gradient steps per click. Click Fit multiple times to continue training.

Monitor two metrics after fitting:

- **Maximum orthogonality error**: $\max_{(i,j) \in E} |\langle v_i, v_j \rangle_J|$. Should be close to 0.
- **Maximum hyperparallel inner product**: $\max_{i \not\sim j} \langle v_i, v_j \rangle_J$. Must be strictly less than $-1$.

A good starting point is orthogonality error $< 10^{-3}$ and hyperparallel inner product $< -1$.

### 2. Refine

Once the metrics look promising, click **Refine**. This runs an ADMM-based refinement step (in float64 if **Force float64** is on) that pushes the embedding toward an exact solution.

Enable **Force float64** before refining for higher numerical precision — this is required before attempting certification.

### 3. Verify

Click **Verify** to attempt a rigorous computer-assisted proof using interval arithmetic (via `python-flint`). The verifier checks the Newton–Kantorovich condition: if $\rho = K \cdot \|\mathrm{DF}_B^{-1}\| \cdot \|\mathrm{DF}_B^{-1} F\| \leq 0.5$, the existence of an exact solution near the current embedding is certified.

| Result | Meaning |
|---|---|
| `Verified` | Proof complete. The embedding exists and the RACG is realized in $\mathbb{H}^n$. |
| `Failed` | Certification failed — the embedding is not close enough to an exact solution. Refine more. |
| `Inconclusive (singular)` | The Jacobian submatrix is rank-deficient. Try a different seed or dimension. |

### Typical workflow

```
Fit (many iterations)
  → check: orthogonality error small, hyperparallel < -1
  → enable Force float64
  → Refine
  → Verify
  → if Failed: Refine again → Verify again (repeat until Verified)
```

If the embedding gets stuck, try **Random seed** to restart from a different initialization, or increase the dimension.

### 4. Show Data

Displays a heatmap of the Gram matrix $V J V^\top$ (with a nonlinear color scale to emphasize values near 0), and the raw matrices $V$ and $A = V J V^\top$ as text.

### 5. Download

Downloads the embedding matrix $V$ and Gram matrix $A$ as `.npy` files.

## Verification Output

When `Verified`, the output includes:

| Field | Meaning |
|---|---|
| `rho` | Kantorovich constant $\rho \leq 0.5$ — smaller is a stronger certificate |
| `r1` | Radius of the ball around the current point guaranteed to contain an exact solution |
| `eta` | $\|\mathrm{DF}_B^{-1} F\|_\infty$ — size of the Newton step (residual) |
| `beta` | $\|\mathrm{DF}_B^{-1}\|_\infty$ — condition number proxy |
| `K` | Lipschitz constant of the Jacobian: $2(d+1)$ |
| `prec` | Precision used for interval arithmetic (bits) |
