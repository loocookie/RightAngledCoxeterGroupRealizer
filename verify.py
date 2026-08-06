import numpy as np
from flint import arb, arb_mat, ctx
from scipy.linalg import qr
from functools import reduce
import math


def verify(V_np, adj_mask, n, d, prec=256):
    ctx.prec = prec

    L_diag = [arb(1) for _ in range(d)] + [arb(-1)]
    L_diag_np = np.array([1] * d + [-1])

    edges = []
    for i in range(n - 1):
        for j in range(i + 1, n):
            if adj_mask[i, j]:
                edges.append((i, j))
    e = len(edges)

    p = e + n
    q = n * (d + 1)

    if p > q:
        return {"result": "Inconclusive",
                "message": "There are too many constraints."}

    V = arb_mat([[arb(float(V_np[i, j])) for j in range(d + 1)] for i in range(n)])

    def lorentz_inner(i, j):
        s = arb(0)
        for k in range(d + 1):
            s = s + L_diag[k] * V[i, k] * V[j, k]
        return s
    
    F = arb_mat(p, 1)
    row = 0
    for i in range(n):
        F[row, 0] = lorentz_inner(i, i) - 1
        row += 1
    for i, j in edges:
        F[row, 0] = lorentz_inner(i, j)
        row += 1

    DF = arb_mat(p, q)
    DF_np = np.zeros((p, q))
    row = 0
    for i in range(n):
        for l in range(d + 1):
            DF[row, i * (d + 1) + l] = arb(2) * L_diag[l] * V[i, l]
            DF_np[row, i * (d + 1) + l] = 2 * L_diag_np[l] * V_np[i, l]
        row += 1
    for i, j in edges:
        for l in range(d + 1):
            DF[row, i * (d + 1) + l] = L_diag[l] * V[j, l]
            DF[row, j * (d + 1) + l] = L_diag[l] * V[i, l]
            DF_np[row, i * (d + 1) + l] = L_diag_np[l] * V_np[j, l]
            DF_np[row, j * (d + 1) + l] = L_diag_np[l] * V_np[i, l]
        row += 1

    Q, R, perm = qr(DF_np, pivoting=True)
    B = perm[:p]
    DF_B = arb_mat(p, p)
    for j_new, j_old in enumerate(B):
        for i in range(p):
            DF_B[i, j_new] = DF[i, j_old]
    
    I = arb_mat(p, p)
    for i in range(p):
        I[i, i] = arb(1)

    try:
        DF_B_inv = DF_B.solve(I)
    except:
        return {"result": "Inconclusive",
                "message": "The Jacobian submatrix DF_B is rank-deficient."}

    beta = reduce(arb.max, (sum(abs(DF_B_inv[i, j]) for j in range(p)) for i in range(p)))
    rhs = DF_B_inv * F
    eta_B = reduce(arb.max, (abs(rhs[i, 0]) for i in range(p)))

    K = arb(2 * (d + 1))
                
    discr = arb(1) - arb(2) * K * eta_B * beta

    if discr.lower() >= arb("0"):
        r1 = (1 - discr.sqrt()) / (K * beta)
        r1_float = math.nextafter(float(r1.upper()), math.inf)

        B_set = set(int(b) for b in B)

        V_ball = arb_mat([
            [
                arb(
                    float(V_np[i, l]),
                    r1_float if i * (d + 1) + l in B_set else 0.0
                )
                for l in range(d + 1)
            ]
            for i in range(n)
        ])
        
        
        def lorentz_inner_ball(i, j):
            s = arb(0)
            for k in range(d + 1):
                s = s + L_diag[k] * V_ball[i, k] * V_ball[j, k]
            return s
        
        for i in range(n):
            for j in range(i + 1, n):
                if not adj_mask[i, j]:
                    val = lorentz_inner_ball(i, j)
                    if not (val < arb(-1)):
                        return {"result": "Inconclusive",
                                "message": "Further refinement may be required.",
                                "D": float(discr.lower())}
        return {
            "result": "Verified",
            "D": float(discr.lower()),
            "r1": r1_float,
            "eta": float(eta_B.upper()),
            "beta": float(beta.upper()),
            "K": 2 * (d + 1),
            "prec": prec,
        }
    else:
        return {"result": "Inconclusive",
                "message": "Needs more refinement or try other seeds",
                "D": float(discr.lower())}
