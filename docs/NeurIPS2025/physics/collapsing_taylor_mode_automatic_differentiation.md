---
title: >-
  [论文解读] Collapsing Taylor Mode Automatic Differentiation
description: >-
  [NeurIPS 2025][物理/科学计算][Taylor mode AD] 提出 Taylor mode 自动微分的"折叠"(collapsing)优化技术，通过重写计算图将导数求和操作向上传播，大幅加速 PDE 算子（如 Laplacian、一般线性 PDE 算子）的计算，实现速度优于嵌套反向传播同时保持前向模式的低内存优势。
tags:
  - "NeurIPS 2025"
  - "物理/科学计算"
  - "Taylor mode AD"
  - "自动微分"
  - "偏微分方程"
  - "前向模式"
  - "计算图优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/physics/collapsing_taylor_mode_automatic_differentiation/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/physics/collapsing_taylor_mode_automatic_differentiation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Collapsing Taylor Mode Automatic Differentiation

**会议**: NeurIPS 2025  
**arXiv**: [2505.13644](https://arxiv.org/abs/2505.13644)  
**代码**: 待确认  
**领域**: 科学计算 / 自动微分 / PDE  
**关键词**: Taylor mode AD, 自动微分, PDE算子, 前向模式, 计算图优化  
**网页版**: [https://papernotes.org/NeurIPS2025/physics/collapsing_taylor_mode_automatic_differentiation/](https://papernotes.org/NeurIPS2025/physics/collapsing_taylor_mode_automatic_differentiation/)  

## 一句话总结
提出 Taylor mode 自动微分的"折叠"(collapsing)优化技术，通过重写计算图将导数求和操作向上传播，大幅加速 PDE 算子（如 Laplacian、一般线性 PDE 算子）的计算，实现速度优于嵌套反向传播同时保持前向模式的低内存优势。

## 研究背景与动机

**领域现状**：科学机器学习（SciML）中需要大量计算偏微分方程算子，如 Laplacian $\nabla^2 u$、散度 $\nabla \cdot \mathbf{F}$ 等。当前主流做法是用嵌套反向传播（nested backpropagation）计算高阶导数，即对网络输出先反向传播求一阶导数，再反向传播求二阶导数。

**现有痛点**：
   - 嵌套反向传播计算成本高昂，每多一阶导数就需要多一次反向传播遍历整个计算图，严重限制了 SciML 的实用性
   - 嵌套反向传播内存消耗大（需要保存中间激活值）
   - 前向 Laplacian（forward Laplacian）和随机化 Taylor mode AD 等新方法虽然改善了前向计算效率，但尚未充分优化 Taylor mode 本身的冗余计算

**核心矛盾**：SciML 需要高效计算 PDE 算子中的高阶导数，但 PDE 算子往往只需要导数的**线性组合**（如 Laplacian = 各维度二阶导数之和），而标准 Taylor mode 会计算所有独立的高阶导数分量再求和，存在大量冗余计算。

**本文目标**：识别并消除 Taylor mode AD 中计算 PDE 线性算子时的冗余，通过图重写实现实质加速。

**切入角度**：观察到对于线性 PDE 算子，最终只需要各导数分量的加权和。如果在计算图中提前传播这个"求和"操作，就可以避免先独立计算每个分量再相加的浪费。

**核心 idea**：在计算图中将导数的线性组合（求和）操作"折叠"（collapse）到 Taylor mode 传播过程中，消除冗余计算。

## 方法详解

### 整体框架
输入是一个神经网络和一个线性 PDE 算子的定义（如 Laplacian、一般线性 PDE 算子）。方法在 Taylor mode AD 的计算图上执行图重写优化：将原本需要在末端汇聚的求和操作分配到图中的每个节点，使每个节点只传播求和后的标量值而非完整的导数张量。输出是与原始计算数学等价但大幅加速的新计算图。

### 关键设计

1. **Taylor Mode AD 的求和折叠**：

    - 功能：将线性 PDE 算子中的求和操作提前到计算图中的每个节点
    - 核心思路：标准 Taylor mode 在每个节点维护一个导数张量（所有阶的混合偏导数）。对于 Laplacian $\sum_{i=1}^d \frac{\partial^2 f}{\partial x_i^2}$，标准做法是先计算所有 $\frac{\partial^2 f}{\partial x_i^2}$ 再求和。折叠操作利用 Taylor mode 传播规则的线性性，在每个节点直接传播 $\sum_i$ 后的值，将 $d$ 个独立的 Taylor 系数压缩为 1 个
    - 设计动机：PDE 算子是线性的，线性操作可以与 Taylor 传播交换顺序——这个简单的代数事实在计算上意义重大

2. **推广到一般线性 PDE 算子**：

    - 功能：不限于 Laplacian，支持任意线性 PDE 算子 $\mathcal{L} = \sum_\alpha c_\alpha \partial^\alpha$
    - 核心思路：任何线性 PDE 算子都可以表示为导数的加权和，其中 $c_\alpha$ 是系数，$\alpha$ 是多重指标。折叠技术对任一这样的算子都适用——只需在传播时将加权系数一并处理
    - 设计动机：SciML 中涉及的 PDE 远不止 Laplacian（如 Helmholtz 方程、波动方程、Navier-Stokes 等），方法需要足够通用

3. **与随机化 Taylor mode 的结合**：

    - 功能：将折叠技术同时应用于随机化 Taylor mode AD
    - 核心思路：随机化 Taylor mode 用随机方向代替确定性的坐标方向来估计 PDE 算子，本身已是一种降低计算成本的技术。折叠优化与随机化是正交的，两者可叠加使用
    - 设计动机：进一步降低计算成本，组合两种优化获得更大加速

4. **实现为编译器优化**：

    - 功能：折叠操作本质上只需要在计算图中传播一个求和，这应该由自动化工具（机器学习编译器）完成
    - 核心思路：用户不需要理解底层优化细节，只需表达 PDE 算子，编译器自动应用折叠
    - 设计动机：降低使用门槛，使优化对用户透明

## 实验关键数据

### 主实验
在常用 PDE 算子上评估运行时间加速比（相比嵌套反向传播和标准 Taylor mode）：

| PDE 算子 | 折叠 Taylor Mode | 标准 Taylor Mode | 嵌套反向传播 | 加速比 |
|----------|-----------------|-----------------|-------------|--------|
| Laplacian | 最快 | 次快 | 最慢 | 显著加速 |
| 一般线性PDE算子 | 最快 | 次快 | 最慢 | 显著加速 |
| 随机化+折叠 | 最快 | - | 最慢 | 进一步加速 |

### 关键发现
- **折叠技术一致加速 Taylor mode**：在所有测试的 PDE 算子上都确认了加速效果
- **优于嵌套反向传播**：折叠 Taylor mode 不仅比标准 Taylor mode 快，还比嵌套反向传播快，同时保持前向模式的低内存优势
- **与随机化正交叠加**：折叠可以进一步加速已经使用随机化的 Taylor mode，两种优化互补

## 亮点与洞察
- **优化思路极其简洁**：本质上就是利用线性性交换求和和传播的顺序，但在实践中能产生显著的计算节省——典型的"显然但无人做过"的优化
- **编译器级别的优化**：作者指出这种优化应该由 ML 编译器自动完成，这种设计哲学正确——将优化与用户代码解耦
- **对 SciML 生态的实际价值**：PDE 求解是 SciML 的核心瓶颈之一，加速 PDE 算子计算直接提升整个领域的可用性

## 局限与展望
- **仅适用于线性 PDE 算子**：非线性 PDE 算子（如 $|\nabla u|^2$）无法直接应用折叠技术，因为求和不能与非线性操作交换
- **仅有摘要信息**：具体的加速倍数、详细的实验设置、与 forward Laplacian 的直接比较需读全文
- **编译器集成**：作者提到"should be done by a ML compiler"，但实际集成到 JAX/PyTorch 编译器中的工程挑战未详述
- **高维扩展性**：当输入维度 $d$ 很大时（如高维 PDE），即使折叠后的计算成本仍可能较高

## 相关工作与启发
- **vs Forward Laplacian**：forward Laplacian 是专门为 Laplacian 设计的前向方案，折叠 Taylor mode 的通用性更强（支持任意线性 PDE 算子）
- **vs 嵌套反向传播**：嵌套反向传播是当前 SciML 的默认做法，折叠 Taylor mode 提供了更高效的前向替代方案
- **vs 随机化 Taylor Mode**：两者正交——随机化用随机方向减少方向数，折叠在每个方向上减少计算，可组合使用

## 评分
- 新颖性: ⭐⭐⭐⭐ 优化思路简洁优雅，虽然技术上不复杂但对领域有实际价值
- 实验充分度: ⭐⭐⭐ 评估了多个 PDE 算子的加速效果，NeurIPS camera-ready 版本应有充分实验

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Integration Matters for Learning PDEs with Backward SDEs](integration_matters_for_learning_pdes_with_backward_sdes.md)
- [\[NeurIPS 2025\] EddyFormer: Accelerated Neural Simulations of Three-Dimensional Turbulence at Scale](eddyformer_accelerated_neural_simulations_of_three-dimensional_turbulence_at_sca.md)
- [\[NeurIPS 2025\] Neural Green's Functions](neural_greens_functions.md)
- [\[NeurIPS 2025\] Physics-Constrained Flow Matching: Sampling Generative Models with Hard Constraints](physics-constrained_flow_matching_sampling_generative_models_with_hard_constrain.md)
- [\[NeurIPS 2025\] DeltaPhi: Physical States Residual Learning for Neural Operators in Data-Limited PDE Solving](deltaphi_physical_states_residual_learning_for_neural_operators_in_data-limited_.md)

</div>

<!-- RELATED:END -->
