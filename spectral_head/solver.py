"""分块局部最优预条件 CG（LOBPCG），纯 NumPy/SciPy CPU 实现。

只操作 n×b 的瘦高阵列（b 为块大小，受 capacity 约束），不形成 n×n 矩阵。
支持两种定位方式：

* 谱底：对角 Jacobi 预条件 ``D^{-1}``，最小特征值先收敛；
* 谱带内部：``(A - sigma D)^{-1}`` shift-invert 预条件，
  最接近 sigma 的特征值先收敛，与符号无关。

初值可以由调用方给定（上一批的基），也可以由确定性种子生成；旧基只影响
迭代起点，不参与任何切分证据。
"""

from dataclasses import dataclass

import numpy as np

from .workspace import WorkspaceLedger


@dataclass
class LOBPCGResult:
    theta: np.ndarray          # 里茨值（升序）
    X: np.ndarray              # M-正交特征向量 n×b
    residual_norms: np.ndarray # 每根里茨向量的原始问题残差范数
    iterations: int
    converged: bool
    warm_used: bool


def _seed_basis(prob, b: int, seed: int) -> np.ndarray:
    """确定性初值：固定种子下的结构化随机块，再 M-正交归一化。"""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((prob.n, b))
    # 注入对角缩放信息，避免纯随机方向在强各向异性度量下退化。
    X /= np.sqrt(prob.d)[:, None]
    return prob.morth(X)


def _drop_dependent(S: np.ndarray, prob, eps: float = 1e-10) -> np.ndarray:
    """M-正交化并丢弃数值相关方向。"""
    G = prob.inner_M(S, S)
    G = 0.5 * (G + G.T)
    vals, vecs = np.linalg.eigh(G)
    keep = vals > eps * max(1.0, vals[-1])
    if not np.any(keep):
        raise np.linalg.LinAlgError("搜索子空间完全退化")
    return S @ (vecs[:, keep] / np.sqrt(vals[keep]))


def lobpcg(prob,
           block_size: int,
           *,
           sigma: float | None = None,
           x0: np.ndarray | None = None,
           tol: float = 1e-10,
           max_iter: int | None = None,
           seed: int = 20261129,
           ledger: WorkspaceLedger | None = None) -> LOBPCGResult:
    """分块 LOBPCG。

    Parameters
    ----------
    prob:
        :class:`MetricEigenProblem`。
    block_size:
        请求的里茨对数 b（含过采样时由调用方放大）。
    sigma:
        ``None`` 表示取谱底（D^{-1} 预条件）；否则以
        ``(A-sigma D)^{-1}`` 为预条件，收敛到最接近 sigma 的谱。
    x0:
        热启动基（上一批发布的子空间）；仅作初值。
    tol:
        全部 b 个残差范数 <= tol 才判定收敛。
    """
    n = prob.n
    b = min(block_size, n)
    max_iter = max_iter or max(400, 60 + 4 * n // max(1, b))
    ledger = ledger or prob.ledger

    if x0 is not None:
        x0 = np.asarray(x0, dtype=np.float64)
        if x0.shape[0] != n:
            raise ValueError("热启动基维度与算子不符")
        # 取与当前块等宽的 M-正交部分；不足再用确定性方向补齐。
        x0 = _drop_dependent(x0, prob)
        if x0.shape[1] >= b:
            X = prob.morth(x0[:, :b])
        else:
            extra = _seed_basis(prob, b, seed)
            X = prob.morth(np.hstack([x0, extra])[:, :b])
        warm_used = True
    else:
        X = _seed_basis(prob, b, seed)
        warm_used = False

    if sigma is None:
        precond = lambda R: prob.minv(R)          # 谱底：Jacobi
    else:
        lu = prob.shifted_lu(sigma)               # 矩阵槽，不计保留工作区
        precond = lambda R: lu.solve(R)

    P = np.zeros((n, 0))
    prev_theta = None
    for it in range(1, max_iter + 1):
        AX = prob.matvec_A(X)
        theta = np.einsum("ij,ij->j", X, AX)      # M-正交下 X^T D X=I
        RX = AX - X * (prob.d[:, None] * theta)
        rn = np.linalg.norm(RX, axis=0)
        if np.all(rn <= tol):
            return LOBPCGResult(theta, X, rn, it, True, warm_used)
        if prev_theta is not None and np.max(
                np.abs(theta - prev_theta)) <= tol * 1e-2:
            # 里茨值停滞：返回当前最佳结果，由认证层决定是否接受/换策略。
            return LOBPCGResult(theta, X, rn, it, False, warm_used)
        prev_theta = theta.copy()

        W = precond(RX)
        # 对 W 先做相对于 X 的 M-正交，避免相关方向污染搜索空间。
        W = W - X @ (X.T @ (prob.d[:, None] * W))
        parts = [X, W]
        if P.shape[1]:
            Pc = P - X @ (X.T @ (prob.d[:, None] * P))
            parts.append(Pc)
        S = _drop_dependent(np.hstack(parts), prob)
        theta_s, Xs = prob.rayleigh_ritz(S)
        if sigma is None:
            pick = np.arange(min(b, Xs.shape[1]))
        else:
            pick = np.argsort(np.abs(theta_s - sigma))[:b]
            pick.sort()
        X_new = Xs[:, pick]

        # 共轭方向：P_new = X_new - X (X^T D X_new)，自动 M-正交于 X_new。
        P = X_new - X @ (X.T @ (prob.d[:, None] * X_new))
        X = X_new
        if ledger is not None:
            ledger.note_transient_bytes(AX.size + RX.size + W.size
                                        + S.size + Xs.size)
            ledger.leave_transient_bytes(AX.size + RX.size + W.size
                                         + S.size + Xs.size)

    AX = prob.matvec_A(X)
    theta = np.einsum("ij,ij->j", X, AX)
    RX = AX - X * (prob.d[:, None] * theta)
    rn = np.linalg.norm(RX, axis=0)
    return LOBPCGResult(theta, X, rn, max_iter,
                        bool(np.all(rn <= tol)), warm_used)
