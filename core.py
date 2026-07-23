import torch
import geoopt


class DeSitter(geoopt.manifolds.Manifold):
    ndim = 1

    def __init__(self):
        super().__init__()

    def proju(self, x, v):
        n0 = -x[..., 0:1]
        n_rest = x[..., 1:]
        n = torch.cat([n0, n_rest], dim=-1)

        inner = (v * n).sum(dim=-1, keepdim=True)
        n_sq_norm = (n * n).sum(dim=-1, keepdim=True)

        return v - (inner / (n_sq_norm)) * n

    def projx(self, y):
        # y: [..., n+1]
        y_spatial = y[..., 1:]
        y_time = y[..., :1]

        spatial_sq_norm = (y_spatial**2).sum(dim=-1, keepdim=True)

        alpha = torch.sqrt((1 + y_time**2) / (spatial_sq_norm))

        new_spatial = y_spatial * alpha
        return torch.cat([y_time, new_spatial], dim=-1)

    def _check_point_on_manifold(self, x, atol=1e-5, rtol=1e-5):
        # x1^2 + ... - xn+1^2 - 1 = 0 인지 체크
        res = (x[..., 1:]**2).sum(-1) - x[..., 0]**2 - 1.0
        return torch.allclose(res, torch.zeros_like(res), atol=atol, rtol=rtol), None

    def _check_vector_on_tangent(self, x, v, atol=1e-5, rtol=1e-5):
        # n = (x1, ..., -xn+1) 와 v의 내적이 0인지 체크
        n0 = -x[..., 0:1]
        nrest = x[..., 1:]
        n = torch.cat([n0, nrest], dim=-1)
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


def move_opt_state_to_device(opt_state, device):
    for k, v in opt_state["state"].items():
        for sk, sv in v.items():
            if isinstance(sv, torch.Tensor):
                opt_state["state"][k][sk] = sv.to(device)
    return opt_state


class Optimize:
    def __init__(self, G, d, V, device):
        assert len(V[0]) == d + 1
        self.G = G
        self.device = device

        G_adj_matrix = torch.zeros((G.n, G.n), dtype=torch.float32)

        for i in G.graph:
            neighbors = G.graph[i]
            if neighbors:  # 이웃이 있는 경우만
                G_adj_matrix[i, list(neighbors)] = 1.0

        # adj / not_adj 를 bool 텐서로
        self.adj_mask = (G_adj_matrix == 1.0).to(self.device)
        diag_mask = torch.eye(G.n, dtype=torch.bool)
        self.not_adj_mask = ((G_adj_matrix == 0.0) & ~diag_mask).to(self.device)

        self.d = d
        self.r = self.d + 1

        self.J = torch.ones(self.r, device=self.device)
        self.J[0] = -1.0

        self.V = geoopt.ManifoldParameter(V.to(device).clone(), manifold=manifold)

    def get_vjvt(self, V, J):
        A = (V * J) @ V.T
        A = (A + A.T) / 2
        return A

    def loss_ftn(self):
        k1, k2, k3 = 70.0, 4.0, 50.0

        VJVt = (self.V * self.J) @ self.V.T

        loss_link = k1 * torch.sum(torch.sqrt(VJVt[self.adj_mask] ** 2 + 1e-6))
        # loss_link = k1 * torch.sum(VJVt[self.adj_mask] ** 2)

        sp_all = torch.nn.functional.softplus(k3 * (VJVt + 1.0))
        total = sp_all.sum()
        adj_corr = sp_all[self.adj_mask].sum()
        diag_corr = torch.diagonal(sp_all).sum()
        loss_unlinked = k2 * (total - adj_corr - diag_corr)

        return (loss_link + loss_unlinked) / self.G.n

    def evaluate(self):
        with torch.no_grad():
            VJVt = self.get_vjvt(self.V, self.J)
            connected_vals = VJVt[self.adj_mask]
            max_abs_conn = connected_vals.abs().max().item() if connected_vals.numel() > 0 else 0.0
            unlinked_vals = VJVt[self.not_adj_mask]
            max_unlinked = unlinked_vals.max().item() if unlinked_vals.numel() > 0 else 0.0
        return max_abs_conn, max_unlinked

    def evaluate_mineig(self):
        # O(N^3) — 버튼 눌렀을 때만 호출
        with torch.no_grad():
            VJVt = self.get_vjvt(self.V, self.J)
            return torch.linalg.eigvalsh(VJVt)[0].item()

    def learn(self, num_epochs, opt_state=None, on_progress=None):
        optimizer = geoopt.optim.RiemannianAdam([self.V], lr=1e-2)

        if opt_state is not None:
            optimizer.load_state_dict(
                move_opt_state_to_device(
                    opt_state,
                    self.device
                )
            )

        report_every = max(1, num_epochs // 100)   # 약 1%마다만 UI 갱신

        for epoch in range(num_epochs):
            optimizer.zero_grad()
            loss = self.loss_ftn()
            loss.backward()
            optimizer.step()

            if on_progress is not None and epoch % report_every == 0:
                on_progress(epoch, num_epochs)

        opt_state = optimizer.state_dict()
        return move_opt_state_to_device(opt_state, "cpu")
    """
    def refine(self, num_epochs, dtype, on_progress=None):
        with torch.no_grad():
            V1 = self.V.to(self.device, dtype)
            J1 = self.J.to(self.device, dtype)

            A = self.get_vjvt(V1, J1)
            Z = A.clone()
            U = torch.zeros_like(A)

            N = A.shape[0]
            d = self.d

            keep_idx = torch.cat([
                torch.zeros(1, dtype=torch.long, device=self.device),
                torch.arange(N - d, N, device=self.device),
            ])
            alpha = 1.6

            report_every = max(1, num_epochs // 100)

            for epoch in range(num_epochs):
                target_A = Z - U
                L, P = torch.linalg.eigh(target_A)        # O(N^3) — 지배적 비용

                # 저랭크 재구성: N×N diag 행렬을 만들지 않고 선택된 고유벡터만 사용
                # 기존 P @ diag(L_new) @ P.T (O(N^3)) -> O(N^2 (d+1))
                P_sel = P[:, keep_idx]                    # N x (d+1)
                L_sel = L[keep_idx]                       # (d+1,)
                A_new = (P_sel * L_sel) @ P_sel.T         # O(N^2 (d+1))

                A_relaxed = alpha * A_new + (1 - alpha) * Z

                Z = A_relaxed + U
                Z[self.adj_mask] = 0.0   # 인접 쌍 목표: 내적 0
                Z.fill_diagonal_(1.0)    # 대각 목표: 1

                U = U + A_relaxed - Z
                A = A_new

                if on_progress is not None and epoch % report_every == 0:
                    on_progress(epoch, num_epochs)

            # 최종 분해 → V 복원 (원본과 동일한 규약)
            L, P = torch.linalg.eigh(A)
            v_time = P[:, 0:1] * torch.sqrt(torch.abs(L[0]))
            v_space = P[:, -d:] * torch.sqrt(torch.abs(L[-d:]))
            new_V = torch.cat([v_time, v_space], dim=-1)

        self.V = geoopt.ManifoldParameter(new_V, manifold=manifold)       
    """

    def refine(self, num_epochs, dtype=torch.float64, alpha=1.0, on_progress=None):
        """
        Consensus-ADMM style refinement for Gram matrix A = V J V^T.

        Constraints:
            C_sig:
                A has Lorentzian-type low-rank signature:
                one negative direction and d positive directions.

            C_edge:
                A_ii = 1
                A_ij = 0 for edges.

            C_ineq:
                A_ij <= -1 for non-edges.

        alpha:
            Over-relaxation parameter.
            Use alpha=1.0 for the safest behavior.
            alpha in (1, 2), e.g. 1.5 or 1.6, can be faster but less stable.
        """

        if num_epochs <= 0:
            return None

        if not (0.0 < alpha < 2.0):
            raise ValueError("alpha must be in (0, 2). Use alpha=1.0 if unsure.")

        with torch.no_grad():
            V1 = self.V.detach().to(self.device, dtype)
            J1 = self.J.to(self.device, dtype)

            A0 = self.get_vjvt(V1, J1)
            A0 = 0.5 * (A0 + A0.T)

            N = A0.shape[0]
            d = self.d

            if d >= N:
                raise ValueError("Dimension d must satisfy d <= N - 1.")

            # Make masks symmetric, just in case the input graph was not perfectly symmetric.
            diag_mask = torch.eye(N, dtype=torch.bool, device=self.device)

            edge_mask = self.adj_mask.to(self.device)
            edge_mask = edge_mask | edge_mask.T
            edge_mask = edge_mask & ~diag_mask

            nonedge_mask = self.not_adj_mask.to(self.device)
            nonedge_mask = nonedge_mask | nonedge_mask.T
            nonedge_mask = nonedge_mask & ~diag_mask & ~edge_mask

            def sym(M):
                return 0.5 * (M + M.T)

            def project_signature(M):
                """
                Projection-like step onto matrices with at most
                one negative eigenvalue and at most d positive eigenvalues.

                This is the nonconvex part.
                We keep:
                    - the most negative eigenvalue, if it is negative;
                    - the largest d positive eigenvalues.
                """
                M = sym(M)
                L, P = torch.linalg.eigh(M)

                # Keep one negative direction.
                neg_val = torch.clamp(L[0:1], max=0.0)
                P_neg = P[:, 0:1]
                out = (P_neg * neg_val) @ P_neg.T

                # Keep d positive directions.
                pos_vals = torch.clamp(L[-d:], min=0.0)
                P_pos = P[:, -d:]
                out = out + (P_pos * pos_vals) @ P_pos.T

                return sym(out)

            def project_edge_diag(M):
                """
                Projection onto:
                    A_ii = 1
                    A_ij = 0 for edges.
                """
                M = sym(M).clone()
                M[edge_mask] = 0.0
                M.fill_diagonal_(1.0)
                return sym(M)

            def project_nonedge_ineq(M):
                """
                Projection onto:
                    A_ij <= -1 for non-edges.

                Entrywise projection is just clipping from above by -1.
                """
                M = sym(M).clone()
                if nonedge_mask.any():
                    M[nonedge_mask] = torch.clamp(M[nonedge_mask], max=-1.0)
                return sym(M)

            # Consensus variable.
            Z = A0.clone()

            # Scaled dual variables.
            U_sig = torch.zeros_like(Z)
            U_edge = torch.zeros_like(Z)
            U_ineq = torch.zeros_like(Z)

            report_every = max(1, num_epochs // 100)

            for epoch in range(num_epochs):
                # x_i-updates: each is a projection/prox step.
                A_sig = project_signature(Z - U_sig)
                A_edge = project_edge_diag(Z - U_edge)
                A_ineq = project_nonedge_ineq(Z - U_ineq)

                # Optional over-relaxation.
                if alpha != 1.0:
                    A_sig_hat = alpha * A_sig + (1.0 - alpha) * Z
                    A_edge_hat = alpha * A_edge + (1.0 - alpha) * Z
                    A_ineq_hat = alpha * A_ineq + (1.0 - alpha) * Z
                else:
                    A_sig_hat = A_sig
                    A_edge_hat = A_edge
                    A_ineq_hat = A_ineq

                # z-update: global consensus average.
                Z_next = (
                    A_sig_hat + U_sig
                    + A_edge_hat + U_edge
                    + A_ineq_hat + U_ineq
                ) / 3.0
                Z_next = sym(Z_next)

                # Dual updates.
                U_sig = U_sig + A_sig_hat - Z_next
                U_edge = U_edge + A_edge_hat - Z_next
                U_ineq = U_ineq + A_ineq_hat - Z_next

                Z = Z_next

                if on_progress is not None and (
                    (epoch + 1) % report_every == 0 or epoch + 1 == num_epochs
                ):
                    on_progress(epoch + 1, num_epochs)

            # Final factorable Gram matrix.
            # We use the signature projection so that V reconstruction is valid.
            A_final = project_signature(Z)

            # Final spectral factorization:
            # A_final = -t t^T + X X^T.
            L, P = torch.linalg.eigh(A_final)

            time_scale = torch.sqrt(torch.clamp(-L[0], min=0.0))
            v_time = P[:, 0:1] * time_scale

            space_scales = torch.sqrt(torch.clamp(L[-d:], min=0.0))
            v_space = P[:, -d:] * space_scales

            new_V = torch.cat([v_time, v_space], dim=-1)

            # Choose the positive time orientation when possible.
            if new_V[:, 0].mean() < 0:
                new_V = -new_V

            # Numerical safety: put rows back on de Sitter.
            new_V = manifold.projx(new_V)

            # Diagnostics before overwriting self.V.
            A_check = self.get_vjvt(new_V, J1)
            A_check = sym(A_check)

            if edge_mask.any():
                edge_error = A_check[edge_mask].abs().max().item()
            else:
                edge_error = 0.0

            if nonedge_mask.any():
                nonedge_violation = torch.clamp(
                    A_check[nonedge_mask] + 1.0,
                    min=0.0
                ).max().item()
            else:
                nonedge_violation = 0.0

            diag_error = (torch.diag(A_check) - 1.0).abs().max().item()
            eigvals = torch.linalg.eigvalsh(A_check)
            min_eig = eigvals[0].item()

        self.V = geoopt.ManifoldParameter(new_V, manifold=manifold)

        if hasattr(self, "epoch_count"):
            self.epoch_count += 1

        return {
            "edge_error": edge_error,
            "nonedge_violation": nonedge_violation,
            "diag_error": diag_error,
            "min_eig": min_eig,
        } 
