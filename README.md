# CS & AI Foundations — From-Scratch Implementations

从零手写的机器学习与深度学习底层核心实现（不依赖 PyTorch / TensorFlow 自动求导框架，聚焦计算图反向传播、矩阵向量化推导与有限差分数值梯度检验）。

*First-principles implementations of reverse-mode automatic differentiation, computational graph visualization, and vectorized neural network backpropagation in pure Python and NumPy.*

---

## Modules | 核心模块

### 1. Scalar Reverse-Mode Autograd & MLP (`layer3_pytorch_transformer/`)

基于纯 Python 标准库从零构建动态标量计算图与反向传播引擎（参照 Karpathy *micrograd* 思想亲手推导实现）：

- **`micrograd_mine.py`** — 动态计算图节点 `Value`：封装算术与初等函数算子重载（`+`, `-`, `*`, `/`, `**`, `exp`, `tanh`）、局部导数闭包 `_backward` 以及基于深度优先拓扑排序（Topological Sort）的反向传播 `backward()`。
- **`micrograd_mine_2.py`** — 计算图追踪与可视化：递归遍历前驱节点与算子边，通过 Graphviz 渲染前向激活值（`data`）与反向偏导数（`grad`）全链路有向无环图。
- **`nn_mine.py`** — 基于自定义 `Value` 引擎构建面向对象的 `Neuron`、`Layer` 与多层感知机 `MLP`，包含完整前向传播、梯度清零、反向求导与参数更新训练闭环。

![Autograd Computation Graph](./graph.svg)

### 2. Vectorized Matrix MLP & Finite-Difference Gradient Check (`layer2_numpy_ml/`)

- **`01_matrix_mlp.py`** — 纯 NumPy 矩阵向量化双层非线性神经网络（`Linear -> tanh -> Linear -> MSE`）：
  - **手推矩阵链式法则反向传播**：显式推导并实现 `dw2`, `db2`, `dA1`, `dZ1`, `dw1`, `db1` 张量广播与转置求导（全程无样本级 `for` 循环）。
  - **中心有限差分数值梯度校验（Numerical Gradient Checking）**：按 $\frac{L(\theta + \varepsilon) - L(\theta - \varepsilon)}{2\varepsilon}$（$\varepsilon = 10^{-6}$）逐元素校验解析梯度，全部权重与偏置参数的最大绝对误差 $< 2.3 \times 10^{-10}$（达 64 位双精度浮点理论极限）。
  - **非线性分类基准**：在 `make_moons`（200 样本）上迭代 1,000 轮耗时约 `37 ms`，分类准确率达 `98.5%`。

---

## Repository Structure | 目录结构

```text
cs-ai-foundations/
├── layer2_numpy_ml/
│   └── 01_matrix_mlp.py           # Vectorized NumPy MLP + analytical backprop & numerical grad check
├── layer3_pytorch_transformer/
│   ├── micrograd_mine.py          # Scalar DAG autograd engine (Value + topological backward)
│   ├── micrograd_mine_2.py        # Graphviz forward/backward computation graph renderer
│   └── nn_mine.py                 # Multi-layer perceptron built on top of Value engine
├── graph.svg                      # Rendered neuron forward/backward computation graph
└── README.md
```

---

## Quick Start | 快速运行

```bash
# Install dependencies
pip install numpy scikit-learn graphviz matplotlib

# 1. Run vectorized MLP numerical gradient check & make_moons training
python layer2_numpy_ml/01_matrix_mlp.py

# 2. Run scalar autograd engine & MLP training loop
PYTHONPATH=layer3_pytorch_transformer python layer3_pytorch_transformer/micrograd_mine.py
PYTHONPATH=layer3_pytorch_transformer python layer3_pytorch_transformer/nn_mine.py

# 3. Render forward/backward computation graph SVG (requires system Graphviz `dot`)
PYTHONPATH=layer3_pytorch_transformer python layer3_pytorch_transformer/micrograd_mine_2.py
```
