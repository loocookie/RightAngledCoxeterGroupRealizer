import torch
import geoopt


class DeSitter(geoopt.manifolds.Manifold):
    ndim = 1

    def __init__(self):
        super().__init__()

    def proju(self, x, v):
        n = torch.cat([x[..., :-1], -x[..., -1:]], dim=-1)

        inner = (v * n).sum(dim=-1, keepdim=True)
        n_sq_norm = (n * n).sum(dim=-1, keepdim=True)

        return v - (inner / (n_sq_norm)) * n

    def projx(self, y):
        y_spatial = y[..., :-1]
        y_time = y[..., -1:]

        spatial_sq_norm = (y_spatial**2).sum(dim=-1, keepdim=True)

        alpha = torch.sqrt((1 + y_time**2) / (spatial_sq_norm))

        new_spatial = y_spatial * alpha
        return torch.cat([new_spatial, y_time], dim=-1)

    def _check_point_on_manifold(self, x, atol=1e-5, rtol=1e-5):
        res = (x[..., :-1]**2).sum(-1) - x[..., -1]**2 - 1.0
        return torch.allclose(res, torch.zeros_like(res), atol=atol, rtol=rtol), None

    def _check_vector_on_tangent(self, x, v, atol=1e-5, rtol=1e-5):
        n0 = -x[..., -1:]
        nrest = x[..., :-1]
        n = torch.cat([nrest, n0], dim=-1)
        inner = (v * n).sum(-1)
        return torch.allclose(inner, torch.zeros_like(inner), atol=atol, rtol=rtol), None

    def egrad2rgrad(self, x, eg):
        return self.proju(x, eg)

    def retr(self, x, v, t=1.0):
        return self.projx(x + t * v)

    def transp(self, x, y, v, *args):
        return self.proju(y, v)

    def inner(self, x, u, v=None, keepdim=False):
        if v is None:
            v = u
        return (u * v).sum(dim=-1, keepdim=keepdim)

    def expmap(self, x, v, t=1.0):
        return self.retr(x, v, t)


manifold = DeSitter()


class Graph:
    def __init__(self, n: int, graph: dict):
        self.n = n
        self.graph = graph

    def rename(self):
        name = dict()
        i = 0
        for key in self.graph:
            name[key] = i
            i += 1
        return Graph(self.n, {name[key]: set([name[value] for value in self.graph[key]]) for key in self.graph}), name


def graph_from_text(text):
    """
    Parse an adjacency-list text into a Graph on 0, ..., n - 1, together with
    the original vertex labels in row order.

    Shared by every entry point, so the row order of V -- and with it the
    vertices list in the certificate -- cannot depend on which one was used.
    """

    graph = dict()
    for line in text.splitlines():
        line = line.replace(" ", "")
        if not line:
            continue
        v, adjs = line.split(":")
        graph[v] = {w for w in adjs.split(",") if w}

    G, name = Graph(len(graph), graph).rename()
    vertices = [v for v, i in sorted(name.items(), key=lambda kv: kv[1])]
    return G, vertices


def random_start(n, d, seed=None):
    """
    Draw a random point of M^n from `seed`, as a float32 tensor of shape
    (n, d + 1) whose rows are the normal vectors.

    Always generated on the CPU with a private torch.Generator, so the same
    seed gives the same starting point regardless of the device the
    optimization then runs on, and without touching the global RNG.
    """

    g = torch.Generator()
    if seed is None:
        seed = int(torch.randint(0, 2**32 - 1, (1,)).item())
    g.manual_seed(int(seed))

    # projx rescales the spatial part to norm sqrt(1 + t^2), so only its
    # direction survives and the scale of the time coordinate is the whole
    # of the starting distribution.
    V = torch.randn(n, d + 1, generator=g)
    V[:, -1] = torch.randn(n, generator=g) * 0.1

    return manifold.projx(V), int(seed)


def move_opt_state_to_device(opt_state, device):
    for k, v in opt_state["state"].items():
        for sk, sv in v.items():
            if isinstance(sv, torch.Tensor):
                opt_state["state"][k][sk] = sv.to(device)
    return opt_state


class Optimize:
    """
    Numerical search for a d-dimensional normal matrix of G.

    The matrix V holds the normal vectors as *rows*, i.e. V = nu^T,
    so the Gram matrix is Q = V L_diag V^T = nu^T L_d nu.
    """

    def __init__(self, G, d, V, device):
        assert len(V[0]) == d + 1
        self.G = G
        self.device = device

        G_adj_matrix = torch.zeros((G.n, G.n), dtype=torch.float32)

        for i in G.graph:
            neighbors = G.graph[i]
            if neighbors:
                G_adj_matrix[i, list(neighbors)] = 1.0

        adj = G_adj_matrix == 1.0
        adj = adj | adj.T
        diag_mask = torch.eye(G.n, dtype=torch.bool)
        adj = adj & ~diag_mask

        self.adj_mask = adj.to(self.device)
        self.not_adj_mask = (~adj & ~diag_mask).to(self.device)

        self.d = d
        self.r = self.d + 1

        self.L_diag = torch.ones(self.r, device=self.device)
        self.L_diag[-1] = -1.0

        self.V = geoopt.ManifoldParameter(V.to(device).clone(), manifold=manifold)

    def get_gram(self, V, L_diag):
        Q = (V * L_diag) @ V.T
        Q = (Q + Q.T) / 2
        return Q

    def loss_ftn(self):
        k1, k2, k3, eps = 70.0, 20.0, 100.0, 1e-6

        Q = (self.V * self.L_diag) @ self.V.T

        loss_link = k1 * torch.mean(torch.sqrt(Q[self.adj_mask] ** 2 + eps))

        sp_all = torch.nn.functional.softplus(k3 * (Q + 1.0))
        loss_unlinked = k2 * sp_all[self.not_adj_mask].mean()

        return loss_link + loss_unlinked

    def evaluate(self):
        with torch.no_grad():
            Q = self.get_gram(self.V, self.L_diag)
            connected_vals = Q[self.adj_mask]
            max_abs_conn = connected_vals.abs().max().item() if connected_vals.numel() > 0 else 0.0
            unlinked_vals = Q[self.not_adj_mask]
            max_unlinked = unlinked_vals.max().item() if unlinked_vals.numel() > 0 else 0.0
        return max_abs_conn, max_unlinked

    def evaluate_mineig(self):
        with torch.no_grad():
            Q = self.get_gram(self.V, self.L_diag)
            return torch.linalg.eigvalsh(Q)[0].item()

    def ro(self, num_epochs, opt_state=None, on_progress=None):
        """Riemannian optimization stage."""

        optimizer = geoopt.optim.RiemannianAdam([self.V], lr=1e-2)

        if opt_state is not None:
            optimizer.load_state_dict(
                move_opt_state_to_device(
                    opt_state,
                    self.device
                )
            )

            # A state round-trip turns Adam's step counter into a float32
            # tensor, which drags 1 - beta ** step into float32 and costs an
            # ulp per step. The counter is an exact integer, so restore its
            # type; chunked optimization then matches one long run exactly.
            for state in optimizer.state.values():
                if isinstance(state.get("step"), torch.Tensor):
                    state["step"] = int(state["step"].item())

        report_every = max(1, num_epochs // 100)

        for epoch in range(num_epochs):
            optimizer.zero_grad()
            loss = self.loss_ftn()
            loss.backward()
            optimizer.step()

            if on_progress is not None and epoch % report_every == 0:
                on_progress(epoch, num_epochs)

        opt_state = optimizer.state_dict()
        return move_opt_state_to_device(opt_state, "cpu")

    def admm(self, num_epochs, dtype=torch.float64, device=None, on_progress=None):
        """ADMM refinement stage, run on the Gram matrix Q."""

        if num_epochs <= 0:
            return None

        dev = self.device if device is None else device

        with torch.no_grad():
            V1 = self.V.detach().to(dev, dtype)
            L_diag1 = self.L_diag.to(dev, dtype)

            Q0 = self.get_gram(V1, L_diag1)
            Q0 = 0.5 * (Q0 + Q0.T)

            N = Q0.shape[0]
            d = self.d

            if d >= N:
                raise ValueError("Dimension d must satisfy d <= N - 1.")

            diag_mask = torch.eye(N, dtype=torch.bool, device=dev)

            edge_mask = self.adj_mask.to(dev)
            edge_mask = edge_mask | edge_mask.T
            edge_mask = edge_mask & ~diag_mask

            nonedge_mask = self.not_adj_mask.to(dev)
            nonedge_mask = nonedge_mask | nonedge_mask.T
            nonedge_mask = nonedge_mask & ~diag_mask & ~edge_mask

            def sym(M):
                return 0.5 * (M + M.T)

            def project_signature(M):
                """
                Keep the most negative eigenvalue, if it is negative, and
                the largest d positive ones. This is the nonconvex part.
                """
                M = sym(M)
                L, P = torch.linalg.eigh(M)

                neg_val = torch.clamp(L[0:1], max=0.0)
                P_neg = P[:, 0:1]
                out = (P_neg * neg_val) @ P_neg.T

                pos_vals = torch.clamp(L[-d:], min=0.0)
                P_pos = P[:, -d:]
                out = out + (P_pos * pos_vals) @ P_pos.T

                return sym(out)

            def project_element(M):
                """
                Projection onto:
                    Q_ii = 1,
                    Q_ij = 0 for edges,
                    Q_ij < -1 for nonedges
                """
                M = sym(M).clone()
                M[edge_mask] = 0.0
                M.fill_diagonal_(1.0)
                if nonedge_mask.any():
                    M[nonedge_mask] = torch.clamp(M[nonedge_mask], max=-1.0)
                return sym(M)

            X_elt = Q0.clone()
            Z_sig = Q0.clone()
            U = torch.zeros_like(Q0)

            report_every = max(1, num_epochs // 100)

            for epoch in range(num_epochs):
                X_elt = project_element(Z_sig - U)
                Z_sig  = project_signature(X_elt + U)
                U += X_elt - Z_sig

                if on_progress is not None and (
                    (epoch + 1) % report_every == 0 or epoch + 1 == num_epochs
                ):
                    on_progress(epoch + 1, num_epochs)

            # Project once more, so that the factorization below is valid.
            Q_final = project_signature(Z_sig)

            L, P = torch.linalg.eigh(Q_final)

            time_scale = torch.sqrt(torch.clamp(-L[0], min=0.0))
            v_time = P[:, 0:1] * time_scale

            space_scales = torch.sqrt(torch.clamp(L[-d:], min=0.0))
            v_space = P[:, -d:] * space_scales

            new_V = torch.cat([v_space, v_time], dim=-1)

            new_V = manifold.projx(new_V)

            Q_check = self.get_gram(new_V, L_diag1)
            Q_check = sym(Q_check)

            if edge_mask.any():
                edge_error = Q_check[edge_mask].abs().max().item()
            else:
                edge_error = 0.0

            if nonedge_mask.any():
                nonedge_violation = torch.clamp(
                    Q_check[nonedge_mask] + 1.0,
                    min=0.0
                ).max().item()
            else:
                nonedge_violation = 0.0

            diag_error = (torch.diag(Q_check) - 1.0).abs().max().item()
            eigvals = torch.linalg.eigvalsh(Q_check)
            min_eig = eigvals[0].item()

        self.V = geoopt.ManifoldParameter(new_V.to(self.device), manifold=manifold)

        if hasattr(self, "epoch_count"):
            self.epoch_count += 1

        return {
            "edge_error": edge_error,
            "nonedge_violation": nonedge_violation,
            "diag_error": diag_error,
            "min_eig": min_eig,
        }
