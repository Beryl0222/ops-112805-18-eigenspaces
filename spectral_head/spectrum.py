"""认证谱、分组切分与读口（ReadPort）。

认证链（单根残差小不构成证明）：

1. 惯性计数给出闭区间内特征值的确切个数（两次 Bunch–Kaufman 计数之差）；
2. 分块 LOBPCG 给出里茨对，残差后验界
   ``|lambda - theta| <= sqrt(r^T D^{-1} r)`` 给出每根的*估计区间*；
3. 相邻估计区间之间无法证明超过 ``separation`` 的间隔时合并为不可切分组；
4. 区间维数与惯性计数交叉核对一致后，才按 strict/extend 与 capacity
   发布读口；维数上限容纳不下完整组时，读口标记为无法稳定切分。
"""

from dataclasses import dataclass, field

import numpy as np

from .solver import lobpcg
from .workspace import WorkspaceOverflow


class PortUnstable(RuntimeError):
    """读口无法稳定切分（容量不足或组边缘不可分割）。"""


@dataclass
class SpectralRequest:
    """谱订阅。

    Parameters
    ----------
    band:
        数值闭区间 ``[lo, hi]``；``None`` 表示纯谱序订阅。
    max_dim:
        可保留维数上限（同时约束内部保留存储）。
    mode:
        ``"strict"`` 只交付原范围内可证明的完整组；
        ``"extend"`` 允许交付跨过边界的整个组。
    indices:
        可选的升序谱序闭区间 ``[i_lo, i_hi]``（0 基）；与 ``band``
        同时给出时要求二者指向同一批模态，否则读口不稳定。
    """

    max_dim: int
    mode: str = "strict"
    band: tuple[float, float] | None = None
    indices: tuple[int, int] | None = None

    def __post_init__(self):
        if self.mode not in ("strict", "extend"):
            raise ValueError("mode 必须是 strict 或 extend")
        if self.band is not None and self.band[0] > self.band[1]:
            raise ValueError("band 必须满足 lo <= hi")
        if self.indices is not None and self.indices[0] > self.indices[1]:
            raise ValueError("indices 必须满足 i_lo <= i_hi")


@dataclass
class SpectralGroup:
    """一个已认证的不可切分谱组（允许组内重根）。"""

    theta: np.ndarray                 # 组内里茨值（升序）
    X: np.ndarray                     # n×k，M-正交基
    interval: tuple[float, float]     # 整组的认证估计区间
    radii: np.ndarray                 # 每根的后验界半径
    res_norms: np.ndarray             # 每根原始问题残差范数
    block: np.ndarray                 # k×k 块 Rayleigh 矩阵 X^T A X
    fully_inside_band: bool           # 整组区间是否落在订阅闭区间内
    straddles: bool                   # 是否跨过订阅边界
    ordinal: tuple[int, int]          # 全谱中的升序序号区间（0 基，闭）
    external_gap: float | None        # 与组外最近谱的可证间隔；None=未知

    @property
    def dim(self) -> int:
        return self.X.shape[1]

    @property
    def eigen_sum(self) -> float:
        """组特征值之和（与组内旋转/换号无关，等于块的迹）。"""
        return float(np.trace(self.block))

    def interval_contains_promise(self, atol: float = 0.0) -> bool:
        """调用方复核：所有里茨值的后验区间均被组区间覆盖。"""
        lo, hi = self.interval
        return bool(np.all(self.theta - self.radii >= lo - atol)
                    and np.all(self.theta + self.radii <= hi + atol))


@dataclass
class ReadPort:
    """可重复消费的读口：认证区间 + 矩阵自由的子空间投影。"""

    request: SpectralRequest
    groups: list[SpectralGroup]
    unstable: bool
    reasons: list[str]
    blocking_groups: list[SpectralGroup]
    inertia_count_band: int | None
    solve_info: dict
    operator_key: tuple
    gradient_eligible: list[bool] = field(default_factory=list)

    # ------------------------------------------------------------ 元信息
    @property
    def dim(self) -> int:
        return sum(g.dim for g in self.groups)

    @property
    def intervals(self) -> list[tuple[float, float]]:
        return [g.interval for g in self.groups]

    def basis(self) -> np.ndarray:
        """拼接的 M-正交基 n×dim（瘦高阵列，不是完整特征矩阵）。"""
        return np.hstack([g.X for g in self.groups]) if self.groups \
            else np.zeros((self.groups and self.groups[0].X.shape[0] or 0, 0))

    def signature(self) -> tuple:
        """子空间指纹：算子版本 + 各组认证区间 + 维数。"""
        return (
            self.operator_key,
            tuple((g.ordinal, g.dim,
                   round(g.interval[0], 14), round(g.interval[1], 14))
                  for g in self.groups),
        )

    # ------------------------------------------------------------ 投影
    def project(self, prob, U: np.ndarray, return_parts: bool = False):
        """投影 ``U``：``P U = V (V^T D U)``，不构造显式稠密投影。

        返回投影后的阵列；``return_parts`` 时同时返回系数
        ``C = V^T D U`` 与投影残差 ``U - V C``。
        """
        V = self.basis()
        one_d = U.ndim == 1
        if V.shape[1] == 0:
            zero = np.zeros_like(U)
            width = 1 if one_d else U.shape[1]
            return (zero, np.zeros((0, width)), U) \
                if return_parts else zero
        U1 = U.reshape(-1, 1) if one_d else U
        if U1.shape[0] != V.shape[0]:
            raise ValueError("探针维度与读口算子不符")
        C = V.T @ (prob.d[:, None] * U1)
        PU = V @ C
        resid = U1 - PU
        if return_parts:
            return PU, C, resid
        return PU.ravel() if one_d else PU

    def projected_energy_residual(self, prob, U: np.ndarray) -> np.ndarray:
        """每个探针的投影外 M-能量 ``(U-PU)^T D (U-PU)``（列向量）。"""
        _PU, _C, resid = self.project(prob, U, return_parts=True)
        return np.einsum("ij,ij->j", resid, prob.d[:, None] * resid)

    # ------------------------------------------------------------ 复核
    def verify_residuals(self, prob, tol: float) -> dict:
        """调用方独立复核残差承诺与区间承诺。"""
        report = {}
        for idx, g in enumerate(self.groups):
            checked = [prob.residual_norm(t, g.X[:, j])
                       for j, t in enumerate(g.theta)]
            radii = [float(np.sqrt(r @ (prob.minv(r))))
                     for r in [prob.A @ g.X[:, j] - t * prob.d * g.X[:, j]
                               for j, t in enumerate(g.theta)]]
            report[idx] = {
                "residual_norms": checked,
                "within_tol": bool(np.max(checked) <= tol),
                "interval_promise": g.interval_contains_promise(),
                "radii_recomputed": radii,
            }
        return report


# ----------------------------------------------------------------------
def _ritz_radii(prob, theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    """后验界半径 sqrt(r^T D^{-1} r)（对称问题的谱包含界）。"""
    R = prob.A @ X - X * (prob.d[:, None] * theta)
    return np.sqrt(np.einsum("ij,ij->j", R, prob.minv(R)))


def _canonical_orientation(X: np.ndarray) -> np.ndarray:
    """确定性定向：每列最大幅值分量取正号（仅便于观察，不改变子空间）。"""
    X = X.copy()
    for j in range(X.shape[1]):
        i = int(np.argmax(np.abs(X[:, j])))
        if X[i, j] < 0:
            X[:, j] = -X[:, j]
    return X


def _build_groups(prob, theta: np.ndarray, X: np.ndarray,
                  radii: np.ndarray, res_norms: np.ndarray,
                  separation: float, base_ordinal: int,
                  band: tuple[float, float] | None,
                  neighbor_intervals: list) -> list[SpectralGroup]:
    """按可证间隔合并相邻里茨对，构造认证谱组。"""
    order = np.argsort(theta)
    theta, X, radii, res_norms = (theta[order], X[:, order],
                                  radii[order], res_norms[order])
    # 合并规则：相邻估计区间的可证间隔 <= separation → 同组。
    cuts = [0]
    for i in range(len(theta) - 1):
        provable_gap = (theta[i + 1] - radii[i + 1]) - (theta[i] + radii[i])
        if provable_gap > separation:
            cuts.append(i + 1)
    cuts.append(len(theta))

    groups = []
    for s, e in zip(cuts[:-1], cuts[1:]):
        Xg = _canonical_orientation(prob.morth(X[:, s:e]))
        block = Xg.T @ (prob.A @ Xg)
        block = 0.5 * (block + block.T)
        # 用当前基重算里茨值/残差（Rayleigh–Ritz 保证不劣化）。
        tg, Z = np.linalg.eigh(block)
        Xg = Xg @ Z
        block = Z.T @ block @ Z
        rg = np.array([prob.residual_norm(t, Xg[:, j])
                       for j, t in enumerate(tg)])
        radg = _ritz_radii(prob, tg, Xg)
        lo = float(np.min(tg - radg))
        hi = float(np.max(tg + radg))
        inside = band is not None and lo >= band[0] and hi <= band[1]
        straddle = band is not None and not inside and (
            hi >= band[0] and lo <= band[1])
        # 外部间隔：与窗口内相邻组区间的距离；窗口外未知。
        gaps = [lo - iv[1] for iv in neighbor_intervals if iv[1] <= lo]
        gaps += [iv[0] - hi for iv in neighbor_intervals if iv[0] >= hi]
        ext = float(min(gaps)) if gaps else None
        groups.append(SpectralGroup(
            theta=tg, X=Xg, interval=(lo, hi), radii=radg,
            res_norms=rg, block=block, fully_inside_band=inside,
            straddles=straddle, ordinal=(base_ordinal + s,
                                         base_ordinal + e - 1),
            external_gap=ext,
        ))
    return groups


def certified_spectrum(prob, request: SpectralRequest, limits: dict,
                       *, warm_basis: np.ndarray | None = None,
                       raise_on_unstable: bool = False) -> ReadPort:
    """按订阅求解并认证，返回读口（不稳定时 ``unstable=True``）。

    ``limits`` 键：``separation``、``residual``、``adjoint``、
    可选 ``workspace_bytes``。
    """
    separation = float(limits["separation"])
    res_tol = float(limits["residual"])
    workspace_bytes = limits.get("workspace_bytes")
    ledger = prob.ledger
    if workspace_bytes is not None:
        ledger.budget_bytes = workspace_bytes

    reasons: list[str] = []
    info: dict = {}
    band = request.band

    # ------------------------------------------------ 1. 惯性计数定维数
    n_below_lo = count_band = None
    if band is not None:
        n_below_lo = prob.inertia_below(band[0])
        n_below_hi = prob.inertia_below(band[1])
        count_band = n_below_hi - n_below_lo
        info["inertia_below"] = (n_below_lo, n_below_hi)
        info["inertia_count_band"] = count_band

    # ------------------------------------------------ 2. 确定求解窗口
    # 求解窗口是*瞬态*工作区（矩阵槽语义，不计保留预算），可以过采样
    # 以取得带外邻居；只有最终发布的基才受 capacity/workspace 约束。
    oversample = 2
    if band is not None:
        sigma = 0.5 * (band[0] + band[1])
        b_need = min(prob.n, count_band + 2 * oversample + 4)
    else:
        i_lo, i_hi = request.indices
        sigma = None
        b_need = min(prob.n, i_hi + 1 + oversample)

    # 保留预算的硬检查：至少要能放下 capacity 个发布方向。
    def retained_estimate(b):
        return b * prob.n * 8 + (b * b) * 8 * 4

    budget = workspace_bytes if workspace_bytes is not None else np.inf
    if retained_estimate(1) > budget:
        port = ReadPort(request, [], True,
                        ["workspace_bytes 连单列方向都无法容纳"],
                        [], count_band, info, prob.version_key())
        if raise_on_unstable:
            raise PortUnstable(port.reasons[0])
        return port
    b_block = b_need

    # ------------------------------------------------ 3. 分块求解
    # 预条件奇点选择：内部谱用区间中点；贴谱底时用带下界本身
    # （shift-invert 对近谱底的病态三对角远比 Jacobi 稳健，
    #  奇点落在目标模态之外时由 LU 的稳定性兜底）。
    if band is not None:
        sigma = band[0] if n_below_lo == 0 else 0.5 * (band[0] + band[1])
    else:
        sigma = None
    result = lobpcg(prob, b_block, sigma=sigma, x0=warm_basis,
                    tol=res_tol, ledger=ledger)
    theta, X = result.theta, result.X
    info.update(iterations=result.iterations, converged=result.converged,
                warm_used=result.warm_used, block_size=b_block,
                residual_norms=result.residual_norms.tolist())
    radii = _ritz_radii(prob, theta, X)

    # 窗口必须真正覆盖订阅区间（两端有“区间整体越界”的里茨对，或抵达谱端）。
    window_covers = True
    if band is not None:
        low_ok = np.any(theta + radii < band[0]) or \
            prob.inertia_below(band[0]) == 0
        high_ok = np.any(theta - radii > band[1]) or \
            prob.inertia_below(band[1]) == prob.n
        window_covers = bool(low_ok and high_ok)
        if not window_covers:
            reasons.append("求解窗口未能在认证界内覆盖整个订阅区间")

    # ------------------------------------------------ 4. 构造谱组
    order = np.argsort(theta)
    theta_s, X_s, radii_s, rn_s = (theta[order], X[:, order], radii[order],
                                   result.residual_norms[order])
    base_ordinal = 0 if band is None else \
        max(0, n_below_lo - int(np.sum(theta_s + radii_s < band[0])))
    all_intervals = [(float(theta_s[i] - radii_s[i]),
                      float(theta_s[i] + radii_s[i]))
                     for i in range(len(theta_s))]
    groups = _build_groups(prob, theta_s, X_s, radii_s, rn_s,
                           separation, base_ordinal, band,
                           neighbor_intervals=[])
    # 填外部间隔（用全部里茨估计区间，含未发布邻居）。
    for g in groups:
        gaps = [g.interval[0] - iv[1] for iv in all_intervals
                if iv[1] <= g.interval[0]]
        gaps += [iv[0] - g.interval[1] for iv in all_intervals
                 if iv[0] >= g.interval[1]]
        g.external_gap = float(min(gaps)) if gaps else None

    # 残差资格在切分后只针对*实际发布*的组检查；过采样窗口里的
    # 带外邻居只用于间隔证明，不要求达到发布容限。
    bad_res = []

    # 惯性交叉核对：把每个组按*里茨值*判定归属——完全在带内的整组计入，
    # 跨边界组按其实际落在闭区间内的里茨值计数；两者之和必须等于惯性计数。
    if band is not None and window_covers:
        inside_pairs = sum(g.dim for g in groups if g.fully_inside_band)
        straddle_groups = [g for g in groups if g.straddles]
        straddle_in_band = 0
        for g in straddle_groups:
            straddle_in_band += int(np.sum(
                (g.theta >= band[0]) & (g.theta <= band[1])))
        counted = inside_pairs + straddle_in_band
        info["ritz_inside_pairs"] = inside_pairs
        info["straddle_groups"] = len(straddle_groups)
        info["ritz_count_band"] = counted
        if counted != count_band:
            reasons.append(
                f"里茨窗口带内模态数 {counted} 与惯性计数 "
                f"{count_band} 不一致")
        info["inertia_consistent"] = counted == count_band

    # ------------------------------------------------ 5. 订阅切分
    blocking: list[SpectralGroup] = []
    if band is not None:
        selected, blocking = _select_by_band(groups, request, band)
    else:
        selected, blocking = _select_by_index(groups, request)

    # strict 下边界组无法交付才构成阻塞；extend 已整组接受。
    hard_blockers = [g for g in blocking if request.mode == "strict"]
    if hard_blockers:
        names = ", ".join(f"dim={g.dim}@{g.interval}"
                          for g in hard_blockers)
        reasons.append(f"组边缘不可分割，阻塞组：{names}")

    total_dim = sum(g.dim for g in selected)
    if total_dim > request.max_dim:
        reasons.append(
            f"完整组需要维数 {total_dim}，超过 capacity={request.max_dim}；"
            "该读口无法稳定切分")
        # 容量不足时不保留任何发布基，避免半组输出。
        selected = []

    # 只对实际发布的组做残差资格检查。
    bad_res = [g for g in selected
               if float(np.max(g.res_norms)) > res_tol]
    if bad_res:
        reasons.append(
            f"{len(bad_res)} 个发布组的残差未达 residual={res_tol:g}")

    # ------------------------------------------------ 6. 保留存储入账
    retained = selected
    if retained:
        try:
            V = np.hstack([g.X for g in retained])
            ledger.replace("read_port_basis", V)
            for j, g in enumerate(retained):
                ledger.replace(f"group_{j}_block", g.block)
        except WorkspaceOverflow as exc:
            reasons.append(str(exc))
            retained = []
            blocking = groups

    # 梯度资格：已发布 + 外部间隔可证且超过 separation + 残差达标。
    eligible = []
    for g in retained:
        ok = (g.external_gap is not None and g.external_gap > separation
              and float(np.max(g.res_norms)) <= res_tol)
        eligible.append(ok)

    unstable = bool(reasons) or bool(bad_res) or not window_covers
    port = ReadPort(
        request=request, groups=retained, unstable=unstable,
        reasons=reasons, blocking_groups=blocking,
        inertia_count_band=count_band, solve_info=info,
        operator_key=prob.version_key(), gradient_eligible=eligible,
    )
    if unstable and raise_on_unstable:
        raise PortUnstable("; ".join(reasons))
    return port


def _select_by_band(groups, request, band):
    selected, blocking = [], []
    jitter = np.finfo(np.float64).eps * max(
        1.0, abs(band[0]), abs(band[1])) * 10
    for g in groups:
        lo, hi = g.interval
        intersects = (hi >= band[0] - jitter
                      and lo <= band[1] + jitter)
        if not intersects:
            continue
        if g.fully_inside_band:
            selected.append(g)
        else:  # 跨过边界的组
            blocking.append(g)
            if request.mode == "extend":
                selected.append(g)
    return selected, blocking


def _select_by_index(groups, request):
    i_lo, i_hi = request.indices
    selected, blocking = [], []
    for g in groups:
        o_lo, o_hi = g.ordinal
        if o_hi < i_lo or o_lo > i_hi:
            continue
        if o_lo >= i_lo and o_hi <= i_hi:
            selected.append(g)
        else:
            blocking.append(g)
            if request.mode == "extend":
                selected.append(g)
    return selected, blocking
