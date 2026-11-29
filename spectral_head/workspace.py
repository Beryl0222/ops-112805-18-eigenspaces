"""稠密工作区记账。

交换约定：``capacity`` 限制输出维数与*保留*在头部内的稠密存储；
稀疏乘法使用的矩阵槽（算子输入/输出向量、因子求解槽）不计入额外工作区，
但仍单独记录瞬时峰值，便于调用方审计。

本模块禁止任何 n×n 量级的稠密分配：特征矩阵与显式稠密投影在项目内不允许出现，
记账器对形状达到 ``n × n`` 的二维阵列直接拒绝（小维稠密的 k×k 里茨问题除外，
其维度远小于 n）。
"""

from dataclasses import dataclass, field

import numpy as np

FLOAT_BYTES = 8  # 全模块统一 float64


class WorkspaceOverflow(RuntimeError):
    """保留工作区超过登记预算。"""


class DenseEigenMatrixForbidden(RuntimeError):
    """尝试分配 n×n 稠密阵列（完整特征矩阵/显式投影被禁止）。"""


@dataclass
class WorkspaceLedger:
    """记录保留阵列与瞬时槽位的字节占用。

    Parameters
    ----------
    n:
        算子维度，用于拦截 n×n 稠密分配。
    budget_bytes:
        保留存储的硬预算（对应 ``limits.workspace_bytes``）；``None`` 表示
        只记账不拦截。
    """

    n: int
    budget_bytes: int | None = None
    _held: dict = field(default_factory=dict)
    _transient_peak: int = 0
    _transient_now: int = 0

    def _check_shape(self, arr: np.ndarray) -> None:
        if arr.ndim == 2 and arr.shape[0] == self.n and arr.shape[1] == self.n:
            raise DenseEigenMatrixForbidden(
                "禁止生成 n×n 稠密阵列（完整特征矩阵/显式投影）"
            )

    @staticmethod
    def nbytes(arr: np.ndarray) -> int:
        return int(arr.size * FLOAT_BYTES)

    def hold(self, name: str, arr: np.ndarray) -> np.ndarray:
        """登记一块*保留*存储（如发布基 V、k×k 里茨矩阵）。"""
        self._check_shape(arr)
        if name in self._held:
            raise KeyError(f"工作区槽位 {name!r} 已被占用")
        self._held[name] = arr
        self._enforce()
        return arr

    def release(self, name: str) -> None:
        self._held.pop(name, None)

    def replace(self, name: str, arr: np.ndarray) -> np.ndarray:
        self._check_shape(arr)
        self._held[name] = arr
        self._enforce()
        return arr

    def _enforce(self) -> None:
        if self.budget_bytes is not None and self.retained_bytes > self.budget_bytes:
            raise WorkspaceOverflow(
                f"保留工作区 {self.retained_bytes} B 超过预算 "
                f"{self.budget_bytes} B（槽位：{self.list_held()}）"
            )

    def retain_scratch(self, name: str, shape, fill: float = 0.0) -> np.ndarray:
        arr = np.full(shape, fill, dtype=np.float64)
        return self.hold(name, arr)

    def transient(self, arr: np.ndarray):
        """上下文管理器：登记稀疏乘法/求解的瞬时矩阵槽。"""
        return _TransientSlot(self, arr)

    def note_transient_bytes(self, size: int) -> None:
        self._transient_now += size * FLOAT_BYTES
        self._transient_peak = max(self._transient_peak, self._transient_now)

    def leave_transient_bytes(self, size: int) -> None:
        self._transient_now -= size * FLOAT_BYTES

    @property
    def retained_bytes(self) -> int:
        return sum(self.nbytes(a) for a in self._held.values())

    @property
    def transient_peak_bytes(self) -> int:
        return self._transient_peak

    def list_held(self) -> dict:
        return {name: (arr.shape, self.nbytes(arr)) for name, arr in self._held.items()}

    def audit(self) -> dict:
        return {
            "retained_bytes": self.retained_bytes,
            "transient_peak_bytes": self.transient_peak_bytes,
            "budget_bytes": self.budget_bytes,
            "slots": self.list_held(),
        }


class _TransientSlot:
    def __init__(self, ledger: WorkspaceLedger, arr: np.ndarray):
        self.ledger = ledger
        self.arr = arr

    def __enter__(self):
        self.ledger._check_shape(self.arr)
        self.ledger.note_transient_bytes(self.arr.size)
        return self.arr

    def __exit__(self, *exc):
        self.ledger.leave_transient_bytes(self.arr.size)
        return False
