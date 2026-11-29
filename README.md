# 模态特征模型的稀疏算子交换

本项目保存可独立交换的合成张量和相关资料。输入字段含义见 [交换约定](exchange.md)，参考输入位于 examples/cases.json。

使用 Python 3.11.2。安装固定依赖后，可查看参考输入并验证资料的完整性。

```sh
python3 -m pip install -r requirements.txt
python3 -m json.tool examples/cases.json
python3 -m unittest discover -s tests -v
```

随附测试读取合成资料并检查约定涉及的代表性输入。

## 分块广义特征头 `spectral_head`

`spectral_head/` 在上述交换约定之上实现纯 Python（CPU，NumPy/SciPy）的
分块矩阵广义特征提取与伴随：

- `operators.py`：登记稀疏对称算子 `A` 与正对角度量 `D`，提供 M-内积、
  Rayleigh–Ritz 与**惯性计数**（小维对称特征分解、大链 Sturm 序列），
  用两次计数之差证明闭区间维数，而不是只看单根残差；
- `solver.py`：分块 LOBPCG（确定性初值、可选热启动、shift-invert 预条件），
  全程只操作 n×b 瘦高阵列；
- `spectrum.py`：残差后验界给出每根的认证估计区间，无法证明超过
  `separation` 间隔的相邻模态合并为不可切分组；按 `strict`/`extend`
  与 `capacity` 发布 `ReadPort`，容量容纳不下完整组时报告读口无法稳定切分；
  投影以 `V(V^T D U)` 矩阵自由消费，永不生成 n×n 投影；
- `adjoint.py`：水平空间 Lanczos/MINRES 求解特征向量导数的逆算子，
  提供投影探针误差与组特征值之和两条 VJP；仅对已发布、外部间隔可证、
  伴随达标的组发放梯度（允许组内重根），前向合法但梯度资格不足的读口
  仍可交付在线端；
- `registry.py`：登记不同谱订阅，基于认证区间判定何时可复用子空间、
  何时必须独立求证；算子修补后旧读口失效，旧基只能作热启动初值；
- `workspace.py`：保留/瞬态工作区记账，硬拦截 n×n 稠密分配并执行
  `workspace_bytes` 预算。

端到端演示（消费 `examples/cases.json`）：

```sh
python3 -I demo_head.py
```

测试：

```sh
python3 -I -m unittest discover -s tests -v
```

