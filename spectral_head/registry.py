"""谱订阅注册表：不同订阅之间的子空间复用与独立求证判定。

复用规则（全部基于认证区间，不依赖旧排序）：

* 算子版本指纹不同 → 必须独立求证；旧基最多作为热启动初值；
* 新订阅请求的每个组都被某个已发布组的认证区间*整组包含*，
  且该组与外部的间隔在 separation 下可证 → 可直接复用读口；
* 请求与已有组只部分重叠、或跨过未分离组 → 需要独立求证；
* 两个不相交的订阅各自独立发布，互不占用对方的维数预算。
"""

from dataclasses import dataclass, field

import numpy as np

from .spectrum import ReadPort, SpectralGroup


@dataclass
class ReuseRelation:
    reusable: bool
    shared_groups: list       # 可复用的已发布组（在缓存读口中的下标）
    must_reprove: bool
    reasons: list[str]


@dataclass
class SubscriptionRegistry:
    separation: float
    _ports: list[ReadPort] = field(default_factory=list)

    # ------------------------------------------------------------ 登记
    def publish(self, port: ReadPort) -> int:
        idx = len(self._ports)
        self._ports.append(port)
        return idx

    def entries(self) -> list[ReadPort]:
        return list(self._ports)

    def invalidate_operator(self, operator_key) -> list[int]:
        """算子修补后，标记所有指纹不匹配的读口失效（返回失效下标）。"""
        dead = [i for i, p in enumerate(self._ports)
                if p.operator_key != operator_key]
        self._ports = [p for p in self._ports if p.operator_key
                       == operator_key]
        return dead

    # ------------------------------------------------------------ 查询
    def lookup(self, prob, request) -> ReuseRelation:
        """判断新订阅能否复用已发布子空间。"""
        band = request.band
        reasons: list[str] = []
        shared: list[int] = []
        if band is None:
            return ReuseRelation(False, [], True,
                                 ["谱序订阅需结合当前算子重新求证序号"])

        stale = [i for i, p in enumerate(self._ports)
                 if p.operator_key != prob.version_key()]
        if stale:
            return ReuseRelation(
                False, [], True,
                [f"读口 {stale} 的算子版本已过期，旧基只能热启动"])

        wanted_lo, wanted_hi = band
        anchor_ports: set[int] = set()
        any_match = False
        for idx, port in enumerate(self._ports):
            for gi, g in enumerate(port.groups):
                if not port.gradient_eligible[gi]:
                    continue  # 间隔不可证的组不能作为复用锚点
                g_lo, g_hi = g.interval
                if g_lo >= wanted_lo and g_hi <= wanted_hi:
                    anchor_ports.add(idx)
                    any_match = True
        shared = sorted(anchor_ports)

        # 复用要求：已发布的整组覆盖订阅区间内的*全部*模态。
        # 维数与惯性计数一致即保证无遗漏（每组都有认证区间与外部间隔）。
        need = prob.count_in_band(wanted_lo, wanted_hi)
        have = sum(self._ports[i].dim for i in anchor_ports)
        if any_match and have == need:
            return ReuseRelation(True, shared, False, [])
        if not any_match:
            reasons.append("没有已发布组的认证区间整组落入新订阅")
        elif have < need:
            reasons.append(
                f"已发布维数 {have} 少于区间惯性计数 {need}，"
                "存在未覆盖模态，需独立求证")
        return ReuseRelation(False, shared, True, reasons)

    def reuse_basis(self, prob) -> np.ndarray | None:
        """返回可用于热启动的拼接基（仅初值，不承担切分证据）。"""
        fresh = [p for p in self._ports if p.groups]
        if not fresh:
            return None
        return np.hstack([p.basis() for p in fresh])

    # ------------------------------------------------------- 区间关系
    @staticmethod
    def relation_between(g1: SpectralGroup,
                         g2: SpectralGroup) -> str:
        """两个认证组之间的关系：disjoint / touching / overlapping。"""
        lo1, hi1 = g1.interval
        lo2, hi2 = g2.interval
        if hi1 < lo2 or hi2 < lo1:
            return "disjoint"
        if hi1 == lo2 or hi2 == lo1:
            return "touching"
        return "overlapping"
