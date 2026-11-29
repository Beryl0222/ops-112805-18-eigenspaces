"""稀疏对称广义特征问题的分块特征头（纯 Python / CPU）。

合同要点见仓库 ``exchange.md``：

* 问题形式 ``A v = lambda D v``，``A`` 实对称、按上三角三元组登记，
  ``D`` 为严格正对角度量；
* 只发布经惯性计数与残差后验界共同证实的谱组（cluster），
  无法证明 ``separation`` 间隔的相邻模态合并为一个不可切分组；
* 投影以 ``V (V^T D)`` 的矩阵自由形式消费，永不显式生成 n×n 投影；
* 伴随只对“已发布且外部间隔可证、伴随求解达标”的组发放，
  前向结果即使不具备梯度资格仍可交付在线端；
* 旧批次的基只能作为初值，切分证据必须由当前算子重新给出。
"""

from .operators import MetricEigenProblem, SingularShift
from .workspace import WorkspaceLedger, WorkspaceOverflow
from .spectrum import (
    SpectralRequest,
    SpectralGroup,
    ReadPort,
    PortUnstable,
    certified_spectrum,
)
from .registry import SubscriptionRegistry, ReuseRelation
from .adjoint import (
    AdjointResult,
    adjoint_probe,
    adjoint_eigen_sum,
    adjoint_probe_full,
)

__all__ = [
    "MetricEigenProblem",
    "SingularShift",
    "WorkspaceLedger",
    "WorkspaceOverflow",
    "SpectralRequest",
    "SpectralGroup",
    "ReadPort",
    "PortUnstable",
    "CertifiedSpectrum",
    "SubscriptionRegistry",
    "ReuseRelation",
    "AdjointResult",
    "adjoint_probe",
    "adjoint_eigen_sum",
    "adjoint_probe_full",
]
