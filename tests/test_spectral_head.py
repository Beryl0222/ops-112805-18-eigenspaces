"""spectral_head 的合同测试（python3 -I -m unittest discover -s tests）。"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import scipy.sparse as sp

from spectral_head import (
    MetricEigenProblem,
    SpectralRequest,
    ReadPort,
    PortUnstable,
    certified_spectrum,
    SubscriptionRegistry,
    ReuseRelation,
    WorkspaceOverflow,
    adjoint_probe,
    adjoint_eigen_sum,
    adjoint_probe_full,
)
from spectral_head.operators import _inertia_tridiagonal, _ZeroPivot
from spectral_head.workspace import DenseEigenMatrixForbidden

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


def load_case():
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


def make_sample_problem(ledger=None):
    d = load_case()
    n = len(d["mass"])
    return (MetricEigenProblem(n, d["components"], d["mass"],
                               ledger=ledger), d)


class InertiaTest(unittest.TestCase):
    def test_inertia_matches_numpy(self):
        prob, _ = make_sample_problem()
        w = np.linalg.eigvalsh(np.diag(1 / prob.d) @ prob.A.toarray())
        for sigma in [0.5, 0.75, 1.000000004, 3.5, 6.0, 10.0]:
            with self.subTest(sigma=sigma):
                self.assertEqual(prob.inertia_below(sigma),
                                 int(np.sum(w < sigma)))

    def test_count_in_band_closed_interval(self):
        prob, _ = make_sample_problem()
        self.assertEqual(prob.count_in_band(0.75, 1.000000004), 2)
        self.assertEqual(prob.count_in_band(3.5, 6.0), 2)

    def test_tridiagonal_randomized(self):
        rng = np.random.default_rng(31)
        for _ in range(200):
            n = int(rng.integers(4, 50))
            diag = rng.standard_normal(n) * rng.uniform(0.1, 3)
            off = rng.standard_normal(n - 1) * rng.uniform(0.05, 2)
            K = sp.diags([off, diag, off], [-1, 0, 1], format="csr")
            w = np.linalg.eigvalsh(K.toarray())
            if np.any(np.abs(w) < 1e-10):
                continue
            self.assertEqual(_inertia_tridiagonal(K, None),
                             int(np.sum(w < 0)))

    def test_singular_shift_detected(self):
        prob, _ = make_sample_problem()
        w = np.linalg.eigvalsh(np.diag(1 / prob.d) @ prob.A.toarray())
        # 精确落在特征值上：两次夹逼仍应给出稳定计数而不是崩溃
        cnt = prob.inertia_below(float(w[0]))
        self.assertIsInstance(cnt, int)


class GroupingTest(unittest.TestCase):
    def setUp(self):
        self.prob, self.case = make_sample_problem()
        self.limits = self.case["limits"]

    def test_strict_blocked_at_cluster_edge(self):
        req = SpectralRequest(max_dim=2, mode="strict",
                              band=(0.75, 1.000000004))
        port = certified_spectrum(self.prob, req, self.limits)
        self.assertTrue(port.unstable)
        # 三个 ~1.0 模态无法在 separation 下切开，capacity 又容不下整组
        self.assertEqual(sum(g.dim for g in port.blocking_groups), 3)
        self.assertEqual(port.groups, [])

    def test_extend_accepts_whole_cluster(self):
        req = SpectralRequest(max_dim=3, mode="extend",
                              band=(0.75, 1.000000004))
        port = certified_spectrum(self.prob, req, self.limits)
        self.assertFalse(port.unstable, port.reasons)
        self.assertEqual(len(port.groups), 1)
        self.assertEqual(port.groups[0].dim, 3)
        self.assertTrue(port.gradient_eligible[0])

    def test_strict_interior_band_publishes_separated(self):
        req = SpectralRequest(max_dim=2, mode="strict", band=(3.5, 6.0))
        port = certified_spectrum(self.prob, req, self.limits)
        self.assertFalse(port.unstable, port.reasons)
        self.assertEqual([g.dim for g in port.groups], [1, 1])
        for g in port.groups:
            self.assertGreater(g.external_gap,
                               self.limits["separation"])
            self.assertLessEqual(np.max(g.res_norms),
                                 self.limits["residual"])

    def test_interval_promise_and_residual(self):
        req = SpectralRequest(max_dim=3, mode="extend",
                              band=(0.75, 1.000000004))
        port = certified_spectrum(self.prob, req, self.limits)
        report = port.verify_residuals(self.prob,
                                       self.limits["residual"])
        for item in report.values():
            self.assertTrue(item["within_tol"])
            self.assertTrue(item["interval_promise"])


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.prob, self.case = make_sample_problem()
        self.limits = self.limits = self.case["limits"]
        req = SpectralRequest(max_dim=3, mode="extend",
                              band=(0.75, 1.000000004))
        self.port = certified_spectrum(self.prob, req, self.limits)

    def test_m_orthonormal_and_idempotent(self):
        V = self.port.basis()
        self.assertLess(np.max(np.abs(
            self.prob.inner_M(V, V) - np.eye(V.shape[1]))), 1e-10)
        rng = np.random.default_rng(0)
        U = rng.standard_normal((self.prob.n, 4))
        PU = self.port.project(self.prob, U)
        self.assertLess(np.max(np.abs(
            self.port.project(self.prob, PU) - PU)), 1e-12)

    def test_rotation_invariance(self):
        g = self.port.groups[0]
        rng = np.random.default_rng(2)
        Q, _ = np.linalg.qr(rng.standard_normal((g.dim, g.dim)))
        Xr = g.X @ Q
        U = rng.standard_normal((self.prob.n, 3))
        p1 = self.port.project(self.prob, U)
        p2 = Xr @ (Xr.T @ (self.prob.d[:, None] * U))
        self.assertLess(np.max(np.abs(p1 - p2)), 1e-10)
        self.assertAlmostEqual(
            g.eigen_sum,
            float(np.trace(Xr.T @ (self.prob.A @ Xr))), places=10)


class AdjointTest(unittest.TestCase):
    def _problem(self):
        n = 5
        diag = [2.0, 3.0, 4.0, 3.0, 2.0]
        off = [0.5, 0.2, 0.2, 0.5]
        comps = [[i, i, v] for i, v in enumerate(diag)]
        comps += [[i, i + 1, v] for i, v in enumerate(off)]
        diff = {(0, 0), (1, 1), (0, 1), (2, 3)}
        return n, comps, np.ones(n), diff

    def _fd(self, prob, req, limits, loss):
        eps = 1e-7
        out = {}
        for (i, j) in prob.differentiable:
            def build(delta):
                c2 = [list(t) for t in prob.components]
                for row in c2:
                    if int(row[0]) == i and int(row[1]) == j:
                        row[2] += delta
                return MetricEigenProblem(prob.n, c2, prob.d.copy(),
                                          differentiable=set(
                                              prob.differentiable))
            out[(i, j)] = (loss(build(eps)) - loss(build(-eps))) / (
                2 * eps)
        return out

    def test_probe_adjoint_finite_difference(self):
        n, comps, mass, diff = self._problem()
        prob = MetricEigenProblem(n, comps, mass, differentiable=diff)
        limits = {"separation": 1e-5, "residual": 1e-11,
                  "adjoint": 1e-8}
        req = SpectralRequest(max_dim=1, mode="strict",
                              band=(3.05, 3.16))
        port = certified_spectrum(prob, req, limits)
        self.assertFalse(port.unstable, port.reasons)
        rng = np.random.default_rng(0)
        U = rng.standard_normal((n, 3))
        G = rng.standard_normal((n, 3))
        adj = adjoint_probe(prob, port, 0, U, G, limits)
        self.assertTrue(adj.qualified, adj.reasons)

        def loss(p):
            po = certified_spectrum(p, req, limits)
            return float(np.einsum("ij,ij", G, po.project(p, U)))

        fd = self._fd(prob, req, limits, loss)
        for key, analytic in adj.gradient.items():
            self.assertLess(abs(analytic - fd[key]), 1e-6,
                            f"probe {key}")

    def test_eigen_sum_adjoint_finite_difference(self):
        n, comps, mass, diff = self._problem()
        prob = MetricEigenProblem(n, comps, mass, differentiable=diff)
        limits = {"separation": 1e-5, "residual": 1e-11,
                  "adjoint": 1e-8}
        req = SpectralRequest(max_dim=1, mode="strict",
                              band=(3.05, 3.16))
        port = certified_spectrum(prob, req, limits)
        adj = adjoint_eigen_sum(prob, port, 0, limits)
        self.assertTrue(adj.qualified)

        def loss(p):
            po = certified_spectrum(p, req, limits)
            return po.groups[0].eigen_sum

        fd = self._fd(prob, req, limits, loss)
        for key, analytic in adj.gradient.items():
            self.assertLess(abs(analytic - fd[key]), 1e-7,
                            f"sum {key}")

    def test_degenerate_group_adjoint(self):
        rng = np.random.default_rng(5)
        n = 7
        Q3, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        B3 = Q3 @ np.diag([2.0, 2.0, 5.0]) @ Q3.T
        A = np.zeros((n, n))
        A[:3, :3] = B3
        for i, v in enumerate([7.0, 9.0, 11.0, 13.0]):
            A[3 + i, 3 + i] = v
        A[3, 4] = A[4, 3] = 0.1
        comps = [[i, j, float(A[i, j])] for i in range(n)
                 for j in range(i, n) if abs(A[i, j]) > 1e-14]
        prob = MetricEigenProblem(
            n, comps, np.ones(n),
            differentiable={(0, 1), (1, 1), (0, 2)})
        limits = {"separation": 1e-5, "residual": 1e-11,
                  "adjoint": 1e-9}
        req = SpectralRequest(max_dim=3, mode="extend", band=(0, 3))
        port = certified_spectrum(prob, req, limits)
        self.assertEqual(port.groups[0].dim, 2)
        adj = adjoint_eigen_sum(prob, port, 0, limits)
        self.assertTrue(adj.qualified, adj.reasons)
        # 重根组和 = 2+2 = 4，梯度只在块内位置非零
        self.assertAlmostEqual(port.groups[0].eigen_sum, 4.0, places=8)


class GradientGateTest(unittest.TestCase):
    def test_forward_valid_but_no_gradient_when_unseparated(self):
        """不可分组：前向可读，但伴随资格被拒绝。"""
        prob, case = make_sample_problem()
        limits = case["limits"]
        req = SpectralRequest(max_dim=3, mode="extend",
                              band=(0.75, 1.000000004))
        port = certified_spectrum(prob, req, limits)
        # 该组与外部间隔很大，实际上具备资格；人为构造一个无外部邻居
        # 信息的组（窗口边界），验证资格门控逻辑。
        g = port.groups[0]
        g.external_gap = None
        adj = adjoint_eigen_sum(prob, port, 0, limits)
        self.assertFalse(adj.qualified)
        self.assertEqual(adj.gradient, {})
        # 前向读口本身仍可消费
        self.assertFalse(port.unstable)


class WorkspaceTest(unittest.TestCase):
    def test_capacity_blocks_oversized_port(self):
        prob, case = make_sample_problem()
        limits = dict(case["limits"])
        limits["workspace_bytes"] = 64  # 连一个 n=6 向量都放不下
        req = SpectralRequest(max_dim=3, mode="extend",
                              band=(0.75, 1.000000004))
        port = certified_spectrum(prob, req, limits)
        self.assertTrue(port.unstable)
        self.assertEqual(port.groups, [])

    def test_dense_n_squared_forbidden(self):
        prob, _ = make_sample_problem()
        with self.assertRaises(DenseEigenMatrixForbidden):
            prob.ledger.hold(
                "full", np.zeros((prob.n, prob.n)))


class RegistryTest(unittest.TestCase):
    def test_reuse_and_reprove(self):
        prob, case = make_sample_problem()
        limits = case["limits"]
        reg = SubscriptionRegistry(limits["separation"])
        req1 = SpectralRequest(max_dim=2, mode="strict", band=(3.5, 6.0))
        port1 = certified_spectrum(prob, req1, limits)
        reg.publish(port1)

        # 完全相同的订阅：可复用
        relation = reg.lookup(prob, req1)
        self.assertTrue(relation.reusable)
        self.assertFalse(relation.must_reprove)

        # 不相交的新区间：无锚点，需要独立求证
        req2 = SpectralRequest(max_dim=3, mode="extend",
                               band=(0.75, 1.000000004))
        relation2 = reg.lookup(prob, req2)
        self.assertFalse(relation2.reusable)
        self.assertTrue(relation2.must_reprove)

    def test_operator_patch_invalidates(self):
        prob, case = make_sample_problem()
        limits = case["limits"]
        reg = SubscriptionRegistry(limits["separation"])
        port = certified_spectrum(
            prob, SpectralRequest(max_dim=2, mode="strict",
                                  band=(3.5, 6.0)), limits)
        reg.publish(port)
        # 失效前旧基可作为热启动
        self.assertIsNotNone(reg.reuse_basis(prob))
        patched = prob.patch(case["repairs"])
        dead = reg.invalidate_operator(patched.version_key())
        self.assertEqual(dead, [0])
        # 失效后注册表不再把旧读口当作可复用证据
        self.assertEqual(reg.entries(), [])
        relation = reg.lookup(
            patched, SpectralRequest(max_dim=2, mode="strict",
                                     band=(3.5, 6.0)))
        self.assertTrue(relation.must_reprove)


class ReproducibilityTest(unittest.TestCase):
    def test_deterministic_and_warm_equivalent(self):
        prob, case = make_sample_problem()
        limits = case["limits"]
        req = SpectralRequest(max_dim=2, mode="strict", band=(3.5, 6.0))
        ports = [certified_spectrum(
            MetricEigenProblem(prob.n, prob.components, prob.d),
            req, limits) for _ in range(3)]
        # 同输入多次运行：认证区间与定向后的基逐字节一致
        self.assertEqual(ports[0].intervals, ports[1].intervals)
        self.assertEqual(ports[0].basis().tobytes(),
                         ports[1].basis().tobytes())
        # 热启动：旧基仅作初值，认证区间在浮点精度内一致、子空间等价
        warm = ports[0].basis()
        p_warm = certified_spectrum(prob, req, limits,
                                    warm_basis=warm)
        self.assertTrue(p_warm.solve_info["warm_used"])
        for (c0, c1), (w0, w1) in zip(ports[0].intervals,
                                      p_warm.intervals):
            self.assertLess(abs(c0 - w0), 1e-12)
            self.assertLess(abs(c1 - w1), 1e-12)
        V1, V2 = ports[0].basis(), p_warm.basis()
        d = prob.d
        proj_err = np.max(np.abs(
            V1 @ (V1.T * d) - V2 @ (V2.T * d)))
        self.assertLess(proj_err, 1e-12)


class LargeChainTest(unittest.TestCase):
    def test_large_tridiagonal_chain(self):
        n = case_n = 6000
        rng = np.random.default_rng(42)
        diag = np.full(n, 2.0) + rng.standard_normal(n) * 1e-3
        off = np.full(n - 1, -1.0) + rng.standard_normal(n - 1) * 1e-4
        comps = [[i, i, float(diag[i])] for i in range(n)]
        comps += [[i, i + 1, float(off[i])] for i in range(n - 1)]
        mass = np.ones(n)
        prob = MetricEigenProblem(n, comps, mass)
        # 大链谱底模态密集，残差容限取该规模 shift-invert LOBPCG
        # 可稳定达到的量级；认证仍由惯性计数 + 后验界共同给出。
        limits = {"separation": 1e-9, "residual": 1e-5,
                  "adjoint": 1e-7, "workspace_bytes": 65536}
        req = SpectralRequest(max_dim=1, mode="strict",
                              band=(-1e-3, -1.5e-4))
        port = certified_spectrum(prob, req, limits)
        self.assertFalse(port.unstable, port.reasons[:2])
        self.assertEqual(port.dim, 1)
        self.assertLessEqual(
            prob.ledger.retained_bytes, 65536)
        # 惯性计数在大链上可独立给出区间维数
        self.assertGreaterEqual(
            prob.count_in_band(-1e-3, -1.5e-4), 1)
        # 投影在大链上仍为矩阵自由的幂等操作
        u = np.zeros(n)
        u[0] = 1.0
        pu = port.project(prob, u)
        self.assertLess(
            np.abs(float(pu @ (prob.d * pu)
                         - pu @ (prob.d * port.project(prob, pu)))),
            1e-10)


if __name__ == "__main__":
    unittest.main()
