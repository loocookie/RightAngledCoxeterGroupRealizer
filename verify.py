import numpy as np
from flint import arb, arb_mat, ctx
from scipy.linalg import qr
from functools import reduce
import math


def verify(V_np, adj_mask, n, d, prec=256):
    ctx.prec = prec

    J = [arb(-1)] + [arb(1) for i in range(d)]
    J_np = np.array([-1] + [1] * d)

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
        s = -V[i, 0] * V[j, 0]
        for k in range(1, d + 1):
            s = s + V[i, k] * V[j, k]
        return s
    
    F = arb_mat(p, 1)
    row = 0
    for i, j in edges:
        F[row, 0] = lorentz_inner(i, j)
        row += 1
    for i in range(n):
        F[row, 0] = lorentz_inner(i, i) - 1
        row += 1

    DF = arb_mat(p, q)
    DF_np = np.zeros((p, q))
    row = 0
    for i, j in edges:
        for l in range(d + 1):
            DF[row, i * (d + 1) + l] = J[l] * V[j, l]
            DF[row, j * (d + 1) + l] = J[l] * V[i, l]
            DF_np[row, i * (d + 1) + l] = J_np[l] * V_np[j, l]
            DF_np[row, j * (d + 1) + l] = J_np[l] * V_np[i, l]
        row += 1
    for i in range(n):
        for l in range(d + 1):
            DF[row, i * (d + 1) + l] = arb(2) * J[l] * V[i, l]
            DF_np[row, i * (d + 1) + l] = 2 * J_np[l] * V_np[i, l]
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
                
    rho = K * eta_B * beta

    if rho.upper() <= arb("0.5"):
        r1 = (1 - (1 - 2 * rho).sqrt()) / (K * beta)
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
            s = -V_ball[i, 0] * V_ball[j, 0]
            for k in range(1, d + 1):
                s = s + V_ball[i, k] * V_ball[j, k]
            return s
        
        for i in range(n):
            for j in range(i + 1, n):
                if not adj_mask[i, j]:
                    val = lorentz_inner_ball(i, j)
                    # upper bound가 -1보다 작아야 함
                    if not (val < arb(-1)):
                        return {"result": "Inconclusive",
                                "message": "Further refinement may be required."}
        return {
            "result": "Verified",
            "rho": float(rho.upper()),       # ρ 값
            "r1": r1_float,         # ball 반지름
            "eta": float(eta_B.upper()),     # residual
            "beta": float(beta.upper()),     # ||c'_B⁻¹||
            "K": 2 * (d + 1),              # Lipschitz constant
            "prec": prec,                  # 사용한 정밀도 (비트)
        }
    else:
        return {"result": "Inconclusive",
                "message": "Needs more refinement or try other seeds"}
