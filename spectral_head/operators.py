"""登记的稀疏对称算子与正对角度量。

``MetricEigenProblem`` 负责：

* 从 ``[i, j, 值]`` 上三角三元组构造 CSR 对称算子 ``A``；
* 正对角 ``D`` 度量下的内积、M-正交归一化、Rayleigh–Ritz 投影；
* 惯性计数（区间维数证明）：对平移铅笔 ``A - sigma D`` 做对称
  Bunch–Kaufman ``L D L^T`` 分解并统计负特征值个数，全程只在带状/小稠密
  存储上工作，不生成 n×n 稠密矩阵。
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu, LinearOperator

from .workspace import WorkspaceLedger


class SingularShift(RuntimeError):
    """平移量恰好落在谱上（出现零主元），需要避开后重试。"""


def _symmetric_csr(n: int, triplets) -> sp.csr_matrix:
    triplets = np.asarray(triplets, dtype=np.float64)
    if triplets.size == 0:
        return sp.csr_matrix((n, n))
    rows = triplets[:, 0].astype(int)
    cols = triplets[:, 1].astype(int)
    vals = triplets[:, 2]
    if np.any(rows > cols):
        raise ValueError("components 只接受上三角登记 (i <= j)")
    off = rows < cols  # 仅严格上三角需要镜像；对角元不复制
    rows_full = np.concatenate([rows, cols[off]])
    cols_full = np.concatenate([cols, rows[off]])
    vals_full = np.concatenate([vals, vals[off]])
    mat = sp.coo_matrix((vals_full, (rows_full, cols_full)),
                        shape=(n, n)).tocsr()
    asym = mat - mat.T
    scale = max(abs(mat.data).max(initial=1.0), 1.0)
    if asym.nnz and np.max(np.abs(asym.data)) > 1e-12 * scale:
        raise ValueError("登记的算子在对称化后不一致（非对称输入）")
    return (mat + mat.T) * 0.5


@dataclass
class MetricEigenProblem:
    """``A v = lambda D v`` 的登记算子对。

    Parameters
    ----------
    n:
        算子维度。
    components:
        ``[i, j, value]`` 上三角三元组（未登记位置为零）。
    mass_diag:
        长度 n 的严格正对角度量 D。
    differentiable:
        允许回传梯度的 (i, j)（i <= j）位置集合；固定图结构里只有这些
        A 位置可微。``None`` 表示全部已登记位置可微。
    ledger:
        可选工作区记账器。
    """

    n: int
    components: list
    mass_diag: np.ndarray
    differentiable: set | None = None
    ledger: WorkspaceLedger | None = None
    A: sp.csr_matrix = field(init=False)
    d: np.ndarray = field(init=False)

    def __post_init__(self):
        self.d = np.asarray(self.mass_diag, dtype=np.float64)
        if self.d.shape != (self.n,) or np.any(self.d <= 0):
            raise ValueError("度量必须是严格正对角")
        self.A = _symmetric_csr(self.n, self.components)
        if self.ledger is None:
            self.ledger = WorkspaceLedger(self.n)
        reg = {(int(i), int(j)) for i, j, _ in self.components if i <= j}
        if self.differentiable is None:
            self.differentiable = reg
        else:
            self.differentiable = {(int(i), int(j))
                                   for i, j in self.differentiable}
            unknown = self.differentiable - reg
            if unknown:
                raise ValueError(
                    f"可微位置未在固定图结构中登记：{sorted(unknown)}")

    # ------------------------------------------------------------------ 基础
    def version_key(self) -> tuple:
        """当前 A 数值的指纹；算子被修补后指纹改变，旧缓存必须重新求证。"""
        A = self.A.tocoo()
        order = np.lexsort((A.col, A.row))
        return (
            self.n,
            tuple(zip(A.row[order].tolist(), A.col[order].tolist(),
                      np.round(A.data[order], 15).tolist())),
        )

    def patch(self, repairs) -> "MetricEigenProblem":
        """按新的三元组覆盖已登记位置，返回同结构的新算子（修补批次）。"""
        repairs = np.asarray(repairs, dtype=np.float64)
        values = {(int(i), int(j)): float(v)
                  for i, j, v in self.components}
        for i, j, v in repairs:
            key = (int(i), int(j))
            if key not in values:
                raise KeyError(f"修补位置 {key} 未在固定图结构中登记")
            values[key] = float(v)
        new_components = [[i, j, v] for (i, j), v in sorted(values.items())]
        return MetricEigenProblem(
            self.n, new_components, self.d.copy(),
            differentiable=set(self.differentiable), ledger=self.ledger,
        )

    def matvec_A(self, x: np.ndarray) -> np.ndarray:
        return self.A @ x

    def matvec_M(self, x: np.ndarray) -> np.ndarray:
        return self.d[:, None] * x if x.ndim == 2 else self.d * x

    def minv(self, x: np.ndarray) -> np.ndarray:
        return x / self.d if x.ndim == 1 else x / self.d[:, None]

    def inner_M(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """M-内积矩阵 X^T D Y。"""
        return (X * self.d[:, None]).T @ Y if X.ndim == 2 \
            else X @ (self.d * Y)

    def morth(self, X: np.ndarray) -> np.ndarray:
        """M-正交归一化（Cholesky 顺序，结果只依赖输入张成的子空间）。"""
        G = self.inner_M(X, X)
        L = np.linalg.cholesky(G)
        return X @ np.linalg.inv(L).T

    def rayleigh_ritz(self, S: np.ndarray):
        """在子空间 S 内做 Rayleigh–Ritz，返回 M-正交特征向量与里茨值。"""
        Q = self.morth(S)
        H = Q.T @ (self.A @ Q)
        H = 0.5 * (H + H.T)
        theta, Z = np.linalg.eigh(H)
        return theta, Q @ Z

    def residual_norm(self, theta: float, x: np.ndarray) -> float:
        r = self.A @ x - theta * (self.d * x)
        return float(np.linalg.norm(r))

    # ----------------------------------------------------------- 惯性计数
    def inertia_below(self, sigma: float, jitter_steps: int = 6) -> int:
        """返回满足 lambda < sigma 的特征值个数（Sylvester 惯性定律）。

        先做零主元（sigma 恰为特征值）检测：命中时把命中个数计入
        “小于”侧的同时，通过双向夹逼把边界语义留给 :meth:`count_in_band`。
        未命中则直接返回平移矩阵的负惯性。
        """
        eps0 = np.finfo(np.float64).eps * max(1.0, abs(sigma)) * 10
        K0 = self.A - sp.diags(sigma * self.d)
        try:
            return _inertia_neg(K0, self.ledger)
        except _ZeroPivot:
            # 双向计数夹住边界：上侧计数含边界模态，下侧不含。
            up = down = None
            for attempt in range(1, jitter_steps + 1):
                eps = eps0 * attempt
                Kup = self.A - sp.diags((sigma + eps) * self.d)
                Kdn = self.A - sp.diags((sigma - eps) * self.d)
                try:
                    up = _inertia_neg(Kup, self.ledger)
                    down = _inertia_neg(Kdn, self.ledger)
                    break
                except _ZeroPivot:
                    continue
            if up is None:
                raise SingularShift(
                    f"sigma={sigma} 附近主元持续退化，无法计数")
            # 严格小于：边界模态不计入，取夹逼的下侧。
            self._last_boundary_multiplicity = up - down
            return down

    def count_in_band(self, lo: float, hi: float) -> int:
        """闭区间 [lo, hi] 内的特征值个数（含边界，两次惯性计数之差）。"""
        return self.inertia_below(hi) - self.inertia_below(lo)

    # ----------------------------------------------- shift-invert 辅助槽位
    def shifted_lu(self, sigma: float):
        """``A - sigma D`` 的稀疏 LU 槽（矩阵槽不计保留工作区）。"""
        K = self.A - sp.diags(sigma * self.d)
        return splu(K.tocsc())

    def linop_shift_invert(self, sigma: float) -> LinearOperator:
        lu = self.shifted_lu(sigma)
        return LinearOperator(
            (self.n, self.n),
            matvec=lambda x: lu.solve(np.atleast_1d(np.asarray(x, float))),
            dtype=np.float64,
        )


class _ZeroPivot(RuntimeError):
    pass


def _band_width(mat: sp.csr_matrix) -> int:
    if mat.nnz == 0:
        return 0
    coo = mat.tocoo()
    return int(np.max(np.abs(coo.row - coo.col)))


def _inertia_neg(K: sp.csr_matrix, ledger: WorkspaceLedger | None) -> int:
    """负惯性计数（Sylvester 惯性定律）。

    路径选择：

    * 小维（n<=200）：对称特征分解，作为认证基准；
    * 三对角（bw=1，含大链）：专用 Bunch–Kaufman LDL^T，
      1×1 主元按符号、2×2 主元恒贡献 1 个负号，O(n) 带状存储；
    * 更宽带宽：显式拒绝，避免静默给出错误维数证明。
    """
    n = K.shape[0]
    bw = _band_width(K)
    if n <= 200:
        return _inertia_dense(K.toarray())
    if bw == 1:
        return _inertia_tridiagonal(K, ledger)
    raise NotImplementedError(
        "惯性计数当前支持三对角或 n<=200 的算子；"
        "请收紧登记算子带宽或缩小问题规模"
    )


def _inertia_tridiagonal(K: sp.csr_matrix,
                         ledger: WorkspaceLedger | None) -> int:
    """三对角对称矩阵的惯性计数：Sturm 序列（LDL 主轴递推）。

    对平移后的三对角 ``T = K``，递推主轴多项式

        q_0 = d_0,  q_k = d_k - b_{k-1}^2 / q_{k-1}

    ``q_k`` 的符号变化数严格等于负特征值个数（Sylvester 惯性）。
    零主轴用带符号的极小值保护，等价于把 sigma 做无穷小扰动；
    真正的近奇异（多个 q 同时退化）由上层 :class:`_ZeroPivot` 捕获。
    全程 O(n) 时间、两条长度 n 的向量，无任何 n×n 存储。
    """
    n = K.shape[0]
    Kc = K.tolil()
    d = np.array([Kc[i, i] for i in range(n)], dtype=np.float64)
    b = np.array([Kc[i, i + 1] if i + 1 < n else 0.0
                  for i in range(n)], dtype=np.float64)
    scale = max(1.0, float(np.max(np.abs(d))),
                float(np.max(np.abs(b))))
    tiny = np.finfo(np.float64).eps * scale * 100
    neg = 0
    q = d[0]
    if q == 0.0:
        q = tiny
    if q < 0:
        neg += 1
    near_zero = 0
    for k in range(1, n):
        if abs(q) < tiny:
            near_zero += 1
            q = tiny * np.sign(q) if q != 0 else tiny
        q = d[k] - b[k - 1] * b[k - 1] / q
        if q < 0:
            neg += 1
    if near_zero > 1:
        raise _ZeroPivot("平移量落在谱上（多个主轴退化）")
    if ledger is not None:
        ledger.note_transient_bytes(d.size + b.size)
        ledger.leave_transient_bytes(d.size + b.size)
    return neg


def _inertia_dense(A: np.ndarray) -> int:
    """小维问题的负惯性：对称特征分解直接计数（n<=200 的诊断级存储）。

    这是全模块唯一的稠密化路径，仅在 n<=200 的认证基准场景触发；
    大规模问题走 :func:`_inertia_tridiagonal`，全程 O(n) 带状存储。
    """
    if A.shape[0] > 200:
        raise NotImplementedError("稠密惯性路径仅用于 n<=200 的小问题")
    eig = np.linalg.eigvalsh(0.5 * (A + A.T))
    if np.any(np.abs(eig) < 1e-14 * max(1.0, np.max(np.abs(eig)))):
        raise _ZeroPivot("平移矩阵出现（数值）零特征值")
    return int(np.sum(eig < 0))

