"""子空间伴随（反向 VJP），纯 CPU、矩阵自由。

数学约定（白皮书式，M=D 正对角）：

* 白化 ``B = M^{-1/2} A M^{-1/2}``，``Y = M^{1/2} X``，``Y^T Y = I``；
* 水平空间 ``H = {Z : X^T M Z = 0}`` 上的自伴算子
  ``T_x Z = M^{-1}(A Z - M X (X^T A Z)) - X (Theta (X^T M Z) 处理后)``，
  实现时直接用
  ``T_x Z = M^{-1} A Z - X (X^T A Z)``（在 H 上等价，且保持 M-正交）；
* 探针损失 VJP 右端
  ``R0 = M^{-1} D(G+G^T) X - X (X^T D(G+G^T) X)``，
  ``Theta_bar = X^T G X``（G 为探针侧交回的欧氏权重上游量）；
* 组特征值之和是子空间不变量，``Theta_bar = I`` 且无需 CG。

允许组内重根：所有公式只依赖子空间，不依赖组内单根方向的任何定向；
只有外部间隔（``external_gap``）可证且 CG 达到伴随容限时才发放梯度。
"""

from dataclasses import dataclass

import numpy as np

from .workspace import WorkspaceLedger


@dataclass
class AdjointResult:
    """一次伴随回传。"""

    gradient: dict          # (i,j) -> dL/dA_ij（仅登记可微位置，上三角）
    cg_iterations: int
    cg_relres: float
    qualified: bool
    reasons: list

    def to_triplets(self) -> list:
        return [[i, j, v] for (i, j), v in sorted(self.gradient.items())]


# ----------------------------------------------------------- 水平空间求解
def _horizontal_project(prob, X: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """投影到 H：Z - X (X^T M Z)，兼容 1D/2D 输入。"""
    if Z.ndim == 1:
        return Z - X @ (X.T @ (prob.d * Z))
    return Z - X @ (X.T @ (prob.d[:, None] * Z))


def _T_action(prob, X: np.ndarray, Theta: np.ndarray,
              Z: np.ndarray) -> np.ndarray:
    """水平自伴（一般不定、支持重根块）算子 T_x 的作用。

    目标谱为 ``lambda_group - lambda_outside``（对称特征向量导数的
    逆算子，分母符号不能反）。实现

        T_x Z = X Theta (X^T M Z) + Theta 对水平分量的平移
                - M^{-1} A Z，再水平投影

    Theta 的平移通过把 Z 写成“组内 + 水平”两部分实现：组内部分用
    ``X Theta (X^T M Z)``，水平部分的平移取 Theta 的谱均值
    （重根时即共同特征值；单根时即 theta 本身），保证水平谱正确。
    """
    if Z.ndim == 1:
        mz = X.T @ (prob.d * Z)
        Az = prob.A @ Z
    else:
        mz = X.T @ (prob.d[:, None] * Z)
        Az = prob.A @ Z
    group_part = X @ (Theta @ mz)
    # 水平分量上的 Theta 平移：取块 Rayleigh 矩阵的谱重心
    # （重根组所有特征值相等，单根组退化为标量）。
    theta_shift = float(np.trace(Theta) / Theta.shape[0])
    Z_horiz = Z - X @ mz
    out = group_part + theta_shift * Z_horiz - prob.minv(Az)
    return _horizontal_project(prob, X, out)


def _minres_scalar(prob, X, Theta, r, tol, max_iter, ledger):
    """单右端：M-内积 Lanczos 三对角 + 最小二乘求解（自伴不定通用）。

    构造 M-正交的 Lanczos 基 V_m 与三对角 T_m，解
    ``min ||T_m y - beta e1||`` 得到 ``W = V_m y``。
    只利用算子在 M-内积下的自伴性，不要求正定。
    """
    r = _horizontal_project(prob, X, r)
    beta0 = float(np.sqrt(r @ (prob.d * r)))
    if beta0 == 0.0:
        return np.zeros_like(r), 0, 0.0
    v = r / beta0
    Vm = [v]
    alphas, betas = [], []
    rel = 1.0
    it = 0
    w = np.zeros_like(r)
    for it in range(1, max_iter + 1):
        z = _T_action(prob, X, Theta, Vm[-1])
        alpha = Vm[-1] @ (prob.d * z)
        alphas.append(alpha)
        z = z - Vm[-1] * alpha
        if it >= 2:
            z = z - Vm[-2] * betas[-1]
        # 全重正交（k 与迭代数都小，保证数值稳定）
        for q in Vm:
            z = z - q * (q @ (prob.d * z))
        beta_l = float(np.sqrt(z @ (prob.d * z)))
        betas.append(beta_l)
        if beta_l > 1e-14:
            Vm.append(z / beta_l)

        # 组装三对角并最小二乘求解
        m = it
        Tm = np.zeros((m + 1, m))
        for a in range(m):
            Tm[a, a] = alphas[a]
        for a in range(m - 1):
            Tm[a + 1, a] = betas[a]
            Tm[a, a + 1] = betas[a]
        Tm[m, m - 1] = betas[m - 1]
        rhs = np.zeros(m + 1)
        rhs[0] = beta0
        y, *_ = np.linalg.lstsq(Tm, rhs, rcond=None)
        w = np.column_stack(Vm[:m]) @ y
        resid = _horizontal_project(
            prob, X, _T_action(prob, X, Theta, w) - r)
        rel = float(np.linalg.norm(resid)) / beta0
        if rel <= tol:
            break
        if ledger is not None:
            ledger.note_transient_bytes(z.size)
            ledger.leave_transient_bytes(z.size)
    return w, it, rel


def block_minres_horizontal(prob, X: np.ndarray, Theta: np.ndarray,
                            R: np.ndarray, tol: float,
                            max_iter: int | None = None,
                            ledger: WorkspaceLedger | None = None):
    """在 H 上解不定自伴系统 ``T_x W = R``，逐右端 MINRES。

    T_x 的谱为 ``lambda_group - lambda_outside``，可正可负，
    普通 CG 不适用；MINRES 只要求自伴性。块宽 k 很小，逐列求解的
    总成本可控，且每列独立报告真实相对残差。
    """
    n, k = X.shape
    max_iter = max_iter or max(50, 8 * n)
    R = _horizontal_project(prob, X, R)
    cols, iters, rels = [], 0, []
    for j in range(R.shape[1]):
        w, it, rel = _minres_scalar(
            prob, X, Theta, R[:, j], tol, max_iter, ledger)
        cols.append(w)
        iters = max(iters, it)
        rels.append(rel)
    return np.column_stack(cols), iters, float(max(rels))


# 旧名保留为别名，便于调用方按 CG 语义阅读。
block_cg_horizontal = block_minres_horizontal


# ----------------------------------------------------------- 通用组装
def _assemble(prob, X: np.ndarray, W: np.ndarray,
              Theta_bar: np.ndarray) -> dict:
    """由水平解 W 与块伴随 Theta_bar 组装 A 的 VJP。

    * 探针类损失：``Theta_bar = 0``，
      ``dA = 0.5 (W X^T + X W^T)``；
    * 组特征值和：``W = 0``，``dA = X Theta_bar X^T``（Theta_bar=I）。

    上三角登记值 a_ij 同时控制对称矩阵的 (i,j) 与 (j,i)，
    非对角位置输出梯度乘 2。
    """
    grad = {}
    for (i, j) in prob.differentiable:
        v = 0.5 * (W[i] @ X[j] + X[i] @ W[j])
        v += float(X[i] @ Theta_bar @ X[j])
        if i != j:
            v *= 2.0
        grad[(i, j)] = v
    return grad


def _eligibility(group, limits: dict, relres: float,
                 cg_needed: bool) -> tuple[bool, list]:
    reasons = []
    separation = float(limits["separation"])
    adj_tol = float(limits["adjoint"])
    if group.external_gap is None or group.external_gap <= separation:
        reasons.append(
            f"外部间隔不可证或不超过 separation={separation:g} "
            f"(external_gap={group.external_gap})")
    if float(np.max(group.res_norms)) > float(limits["residual"]):
        reasons.append("组残差未达 residual 容限，前向本身不可用于梯度")
    if cg_needed and relres > adj_tol:
        reasons.append(
            f"伴随 CG 相对残差 {relres:g} 超过 adjoint={adj_tol:g}")
    return (not reasons), reasons


# ----------------------------------------------------------- 两条训练 VJP
def adjoint_probe(prob, port, group_index: int, U: np.ndarray,
                  G: np.ndarray, limits: dict) -> AdjointResult:
    """投影探针误差对 A 的伴随。

    约定（exchange.md）：探针以欧氏内积权重解释梯度。学习器交回的
    上游量 ``G`` 与探针 ``U`` 同形（n×p）。本函数实现标量
    ``L = tr(G^T P_U)``、``P_U = X X^T D U`` 对 A 的 VJP
    （平方损失 ``||P_U - T||^2`` 时取 ``G = 2(P_U - T)``，
    由调用方完成缩放）。

    度量 D 固定时，X 的显式伴随（M=D，欧氏权重）为

        L_X = G (X^T D U)^T + U (G^T D X)

    其水平分量进入分块 CG，块伴随为 ``Theta_bar = X^T L_X X``。
    """
    g = port.groups[group_index]
    X, Theta = g.X, g.block
    U = np.atleast_2d(np.asarray(U, dtype=np.float64))
    G = np.atleast_2d(np.asarray(G, dtype=np.float64))
    if U.shape != G.shape or U.shape[0] != prob.n:
        raise ValueError("U 与 G 必须同形，且行数等于算子维度")

    DU = prob.d[:, None] * U
    # X 的显式伴随（欧氏权重，D 固定）：L = tr(G^T X X^T D U)
    #   L_X = G (X^T D U)^T + D U (G^T X)
    LX = G @ (X.T @ DU).T + DU @ (G.T @ X)
    # 水平右端：R0 = M^{-1} L_X - X (X^T L_X)
    R0 = prob.minv(LX) - X @ (X.T @ LX)

    W, cg_it, rel = block_cg_horizontal(
        prob, X, Theta, R0, tol=float(limits["adjoint"]),
        ledger=prob.ledger)
    qualified, reasons = _eligibility(g, limits, rel, cg_needed=True)
    # 探针损失无独立块伴随：Theta_bar=0，梯度全部来自水平解。
    grad = _assemble(prob, X, W, np.zeros_like(Theta)) if qualified else {}
    return AdjointResult(grad, cg_it, rel, qualified, reasons)


def adjoint_eigen_sum(prob, port, group_index: int,
                      limits: dict) -> AdjointResult:
    """组特征值之和 ``tr(Theta)`` 对 A 的伴随（子空间不变量，无需 CG）。"""
    g = port.groups[group_index]
    X = g.X
    k = X.shape[1]
    Theta_bar = np.eye(k)
    W = np.zeros_like(X)
    # 无需求解：R0=0，水平解为零；仍以机器精度报告 relres。
    qualified, reasons = _eligibility(g, limits, 0.0, cg_needed=False)
    grad = _assemble(prob, X, W, Theta_bar) if qualified else {}
    return AdjointResult(grad, 0, 0.0, qualified, reasons)


def adjoint_probe_full(prob, port, U: np.ndarray, G: np.ndarray,
                       limits: dict) -> AdjointResult:
    """探针跨多个已发布组时的合并伴随（逐组独立 VJP 后求和）。

    任一组不具备梯度资格，则整体不发梯度（前向读口仍然有效）。
    """
    total: dict = {}
    all_reasons, max_rel, total_it = [], 0.0, 0
    for gi in range(len(port.groups)):
        r = adjoint_probe(prob, port, gi, U, G, limits)
        all_reasons.extend([f"group {gi}: {m}" for m in r.reasons])
        max_rel = max(max_rel, r.cg_relres)
        total_it += r.cg_iterations
        if not r.qualified:
            return AdjointResult({}, total_it, max_rel, False, all_reasons)
        for key, v in r.gradient.items():
            total[key] = total.get(key, 0.0) + v
    return AdjointResult(total, total_it, max_rel, True, [])
