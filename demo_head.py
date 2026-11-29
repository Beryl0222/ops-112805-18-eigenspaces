"""端到端演示：登记稀疏算子 → 认证谱切分 → 投影消费 → 伴随 → 订阅复用。

运行（隔离模式，符合仓库对外部资料的处理约定）：

    python3 -I demo_head.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from spectral_head import (
    MetricEigenProblem,
    SpectralRequest,
    SubscriptionRegistry,
    adjoint_eigen_sum,
    adjoint_probe,
    certified_spectrum,
)


def main():
    data = json.loads(
        (Path(__file__).parent / "examples" / "cases.json").read_text(
            encoding="utf-8"))
    n = len(data["mass"])
    prob = MetricEigenProblem(n, data["components"], data["mass"])
    limits = data["limits"]
    # cases.json 按行存放探针/上游量，投影接口按列探针（n×p）消费。
    probes = np.asarray(data["probe_vectors"],
                        dtype=np.float64).T.copy()
    upstream = np.asarray(data["projector_upstream"],
                          dtype=np.float64).T.copy()

    print("=" * 68)
    print("1) 登记算子与度量")
    print(f"   维度 n={n}，A 非零条目 {prob.A.nnz}，"
          f"可微位置 {len(prob.differentiable)} 个")

    print("=" * 68)
    print("2) 惯性计数（区间维数证明，独立于单根残差）")
    for band in ((0.75, 1.000000004), (3.5, 6.0)):
        print(f"   闭区间 {band} 内特征值数 = "
              f"{prob.count_in_band(*band)}")

    print("=" * 68)
    print("3) 三个订阅请求的认证切分")
    registry = SubscriptionRegistry(limits["separation"])
    ports = []
    for req_data in data["requests"]:
        req = SpectralRequest(
            max_dim=req_data["max_dim"], mode=req_data["mode"],
            band=tuple(req_data["band"]))
        port = certified_spectrum(prob, req, limits)
        ports.append(port)
        registry.publish(port)
        status = "稳定读口" if not port.unstable else "无法稳定切分"
        print(f"   {req_data['mode']:6s} cap={req_data['max_dim']} "
              f"band={req_data['band']} -> {status}")
        for reason in port.reasons:
            print(f"       · {reason}")
        for g in port.groups:
            print(f"       发布组 dim={g.dim} "
                  f"认证区间=({g.interval[0]:.10f}, "
                  f"{g.interval[1]:.10f}) 外部间隔={g.external_gap:.4g}")

    print("=" * 68)
    print("4) 矩阵自由投影（不形成 n×n 投影）与残差复核")
    target_port = next(p for p in ports if not p.unstable and p.groups)
    PU, coef, resid = target_port.project(
        prob, probes, return_parts=True)
    energy = target_port.projected_energy_residual(prob, probes)
    print(f"   投影系数 C=V^T D U 形状={coef.shape}，"
          f"投影外 M-能量={np.round(energy, 8)}")
    verification = target_port.verify_residuals(
        prob, limits["residual"])
    verified = all(v["within_tol"] and v["interval_promise"]
                   for v in verification.values())
    print(f"   残差/区间复核：{verified}")

    print("=" * 68)
    print("5) 训练伴随（仅对间隔可证、伴随达标的已发布组发放）")
    for gi, group in enumerate(target_port.groups):
        adj_sum = adjoint_eigen_sum(prob, target_port, gi, limits)
        adj_probe = adjoint_probe(
            prob, target_port, gi, probes, upstream, limits)
        print(f"   组 {gi} dim={group.dim}")
        print(f"     组特征值和梯度资格={adj_sum.qualified} "
              f"非零梯度位置={len(adj_sum.gradient)}")
        print(f"     探针梯度资格={adj_probe.qualified} "
              f"MINRES 相对残差={adj_probe.cg_relres:.2e}")

    print("=" * 68)
    print("6) 订阅复用查询")
    relation = registry.lookup(
        prob, SpectralRequest(max_dim=2, mode="strict",
                              band=(3.5, 6.0)))
    print(f"   同区间重复订阅 -> 可复用={relation.reusable}，"
          f"需独立求证={relation.must_reprove}")
    other = registry.lookup(
        prob, SpectralRequest(max_dim=3, mode="extend",
                              band=(0.75, 1.000000004)))
    print(f"   不相交区间订阅 -> 可复用={other.reusable}，"
          f"需独立求证={other.must_reprove}")

    print("=" * 68)
    print("7) 算子修补后的失效与热启动")
    patched = prob.patch(data["repairs"])
    dead = registry.invalidate_operator(patched.version_key())
    print(f"   修补使读口 {dead} 失效；旧排序不能用于新批次切分，"
          f"旧基仅作 LOBPCG 初值")

    print("=" * 68)
    print("工作区审计：", prob.ledger.audit())


if __name__ == "__main__":
    main()
