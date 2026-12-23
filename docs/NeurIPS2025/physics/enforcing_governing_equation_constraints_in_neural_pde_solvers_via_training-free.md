---
title: >-
  [论文解读] Enforcing Governing Equation Constraints in Neural PDE Solvers via Training-free Projections
description: >-
  [NeurIPS 2025][物理/科学计算][偏微分方程] 提出两种无需训练的后处理投影方法（非线性LBFGS优化和局部线性化投影），将神经PDE求解器的输出投影到满足控制方程约束的可行流形上，在Lorenz/KS/Navier-Stokes上大幅降低约束违反并提升精度，且效果显著优于physics-informed训练。
tags:
  - "NeurIPS 2025"
  - "物理/科学计算"
  - "偏微分方程"
  - "约束投影"
  - "LBFGS"
  - "物理一致性"
  - "后处理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/physics/enforcing_governing_equation_constraints_in_neural_pde_solvers_via_training-free/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/physics/enforcing_governing_equation_constraints_in_neural_pde_solvers_via_training-free/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Enforcing Governing Equation Constraints in Neural PDE Solvers via Training-free Projections

**会议**: NeurIPS 2025  
**arXiv**: [2511.17258](https://arxiv.org/abs/2511.17258)  
**代码**: 无  
**领域**: 科学计算 / PDE求解  
**关键词**: Neural PDE Solver, 约束投影, LBFGS, 物理一致性, 后处理  
**网页版**: [https://papernotes.org/NeurIPS2025/physics/enforcing_governing_equation_constraints_in_neural_pde_solvers_via_training-free/](https://papernotes.org/NeurIPS2025/physics/enforcing_governing_equation_constraints_in_neural_pde_solvers_via_training-free/)  

## 一句话总结
提出两种无需训练的后处理投影方法（非线性LBFGS优化和局部线性化投影），将神经PDE求解器的输出投影到满足控制方程约束的可行流形上，在Lorenz/KS/Navier-Stokes上大幅降低约束违反并提升精度，且效果显著优于physics-informed训练。

## 研究背景与动机

**领域现状**：神经PDE求解器（如FNO、DeepONet）已能快速预测PDE解，但其输出往往违反控制方程的物理约束——即使在标准指标上表现良好，预测解也可能不满足质量守恒、动量守恒、不可压缩性等基本物理定律。

**现有痛点**：
   - **Physics-Informed方法**（如PINN/PINO）：在损失函数中加入PDE残差惩罚项，但这使训练变得困难、收敛不稳定，且约束满足程度无法精确控制
   - **架构强制方法**：通过网络设计保证某些约束（如散度为零），但降低了模型表达能力，且需要为每种约束定制架构
   - **辅助网络方法**：引入额外网络学习约束，增加了训练开销和超参数调优负担

**核心矛盾**：动力学PDE的约束本质上是非线性的，且在时间维度上诱导长程依赖——某一时刻的约束违反会通过时间演化传播到整条轨迹。现有方法要么只处理简单的线性约束（如散度为零），要么无法保证严格满足。

**本文目标**：如何在神经求解器训练完成后，通过后处理（post-hoc）方式将输出投影到满足非线性动力学PDE约束的可行流形上，且不需要任何网络重训练。

**切入角度**：将约束强制问题重构为数值优化问题——把神经网络的预测作为初始猜测，然后通过经典优化算法（LBFGS）或线性化投影找到离预测最近的、满足PDE约束的解。

**核心 idea**：与其在训练时近似满足物理约束，不如在推理后用数值优化将预测精确投影到约束流形上。

## 方法详解

### 整体框架
给定神经PDE求解器的预测 $\hat{u}$，目标是找到满足离散化PDE约束 $h(u) = c$ 的解 $u^*$，使得 $\|u^* - \hat{u}\|$ 最小。这里 $h(u)$ 包含离散化的PDE算子、边界条件和初始条件，$c$ 是对应的右端项。整个过程发生在推理阶段，不涉及神经网络的参数更新。

### 关键设计

1. **非线性LBFGS投影**：

    - 功能：直接求解约束投影的无约束松弛形式
    - 核心思路：将约束投影问题松弛为 $\min_u \|u - \hat{u}\| + \lambda \|h(u) - c\|$，使用L-BFGS算法迭代优化。L-BFGS利用目标函数的梯度和近似Hessian信息进行高效的拟牛顿优化
    - 设计动机：非线性约束没有闭式解，但神经网络的预测已经是不错的初始猜测，因此优化可以快速收敛。L-BFGS不需要构造完整Hessian矩阵，内存友好

2. **线性化约束投影（Constrained）**：

    - 功能：将非线性约束一阶Taylor展开后求解线性约束投影
    - 核心思路：在 $\hat{u}$ 处线性化得到 $J_h u = b$，然后用闭式解 $u = \hat{u} - \mathcal{C}^\top(\mathcal{C}\mathcal{C}^\top)^{-1}(\mathcal{C}\hat{u} - b)$ 进行投影。当系统较大时，不直接求逆，而是用共轭梯度法（CG）或GMRES等迭代求解器，仅需要Jacobian-vector product（JVP）和vector-Jacobian product（VJP），可通过自动微分高效计算
    - 设计动机：线性投影只需一步计算，速度快；JVP/VJP避免了显式构造大规模Jacobian矩阵

3. **线性化松弛投影（Relaxed）**：

    - 功能：线性化后的软约束版本
    - 核心思路：求解 $u = (I + \lambda \mathcal{C}^\top\mathcal{C})^{-1}(\hat{u} + \lambda \mathcal{C}^\top b)$，通过 $\lambda$ 权衡约束满足度和与原始预测的距离
    - 设计动机：当线性化不够准确时（约束高度非线性），严格投影可能引入伪影，松弛版本提供了更温和的修正

### 损失函数 / 训练策略
本文方法无需训练——所有投影都是在推理后进行的后处理操作。对于baseline模型，分别训练了标准MSE模型和physics-informed模型（PINN/PINO），后者在MSE基础上加入PDE残差惩罚。

## 实验关键数据

### 主实验

**Navier-Stokes（分辨率64，最关键的实验）**：

| 方法 | MSE (×10⁻¹) | 残差 (×10⁻²) |
|------|-------------|-------------|
| FNO baseline | 13.0 | 8.13 |
| FNO + Constrained | 10.5 | 4.21 |
| FNO + Relaxed | 12.2 | 3.40 |
| FNO + LBFGS | **2.63** | **0.00901** |
| PINO baseline | 13.8 | 6.48 |
| PINO + LBFGS | **3.21** | **0.00956** |

LBFGS投影使NS方程的MSE降低了~80%，约束残差降低了~900倍。

### 消融实验

| PDE系统 | Baseline残差 | LBFGS残差 | 残差减少比例 |
|---------|------------|----------|------------|
| Lorenz (3D ODE) | 50.8×10⁻⁴ | 1.18×10⁻⁴ | ~97.7% |
| KS (1D PDE, res64) | 46.8×10⁻⁵ | 4.53×10⁻⁵ | ~90.3% |
| NS (2D PDE, res64) | 8.13×10⁻² | 0.009×10⁻² | ~99.9% |

跨分辨率结果：KS和NS在128/256分辨率上也显示类似趋势，且约束残差随分辨率增加而增大（因为更精细的网格揭示更多约束违反），但LBFGS投影始终有效。

### 关键发现
- **LBFGS远胜线性化方法**：线性近似仅在局部有效，远离线性化点后迅速退化。图2的Taylor展开分析清晰揭示了这一点——一阶近似在接近最优解时变得噪声很大，而二阶近似保持可靠
- **后处理优于训练时约束**：PINO（训练时优化PDE残差）的约束违反反而高于标准FNO + LBFGS后处理。这说明在损失函数中加入PDE惩罚可能损害训练稳定性
- **NS方程收益最大**：因为NS解包含丰富的小尺度结构，仅靠MSE训练的模型无法捕获这些细节，但LBFGS投影通过强制PDE约束能够恢复这些细结构
- **physics-informed训练甚至可能有害**：PINN-MLP在Lorenz上的约束违反与纯MLP相当甚至更高，因为多目标优化使训练更困难

## 亮点与洞察
- **"先粗后精"的两阶段范式**：先用神经网络快速得到粗略预测，再用数值方法精修到物理一致。这完美结合了神经网络的速度优势和数值方法的精度保证。这种思路可推广到任何需要满足硬约束的AI生成任务
- **JVP/VJP的可扩展性设计**：利用自动微分高效计算Jacobian-vector product而无需显式构造Jacobian矩阵，使得线性化投影可扩展到大规模系统（NS方程在256分辨率）
- **约束景观的可视化分析**（图2）：沿LBFGS优化路径展示约束违反vs路径长度，并叠加一阶/二阶Taylor近似，直观解释了为何LBFGS优于线性化方法——这种分析方法本身就是一个有价值的诊断工具

## 局限与展望
- **计算开销**：LBFGS投影需要多次迭代（200步），每步需要PDE残差和梯度的计算，对于大规模3D问题可能成为瓶颈
- **不可微分**：当前投影无法反向传播到神经网络参数中，不能用于端到端训练。作者建议未来开发可微投影算子
- **依赖初始预测质量**：如果神经网络的初始预测离真解太远，LBFGS可能收敛到错误的局部极小值
- **未处理随机性**：对于需要不确定性估计或多模态解的问题，确定性投影可能不合适
- **离散化误差**：投影保证满足离散化后的约束，但离散化本身引入误差，真正的物理一致性取决于网格密度

## 相关工作与启发
- **vs PINN/PINO**：物理约束作为训练损失 vs 后处理约束。本文实验有力地证明了后处理方法在约束满足方面远优于训练时方法，颠覆了"physics-informed更好"的直觉
- **vs 架构强制法**（如divergence-free networks）：架构强制只能处理特定类型的约束（通常是线性的），而投影法适用于任意非线性约束
- **vs 传统数值方法**：可以看作是"神经网络作为优质初始猜测 + 经典数值求解"的混合方法，结合了两者优势

## 评分
- 新颖性: ⭐⭐⭐⭐ 投影的思想不新，但系统性地应用于非线性动力学PDE约束并与physics-informed方法对比是首次
- 实验充分度: ⭐⭐⭐⭐ 三个不同复杂度的PDE系统、多分辨率、多baseline，但缺少3D复杂几何实验
- 写作质量: ⭐⭐⭐⭐⭐ 数学表述严谨，约束景观分析的可视化非常有洞察力
- 价值: ⭐⭐⭐⭐ 实用性强，无需重训模型就能显著改善物理一致性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Hamiltonian Neural PDE Solvers through Functional Approximation](hamiltonian_neural_pde_solvers_through_functional_approximation.md)
- [\[AAAI 2026\] PhysicsCorrect: A Training-Free Approach for Stable Neural PDE Simulations](../../AAAI2026/physics/physicscorrect_a_training-free_approach_for_stable_neural_pde_simulations.md)
- [\[NeurIPS 2025\] INC: An Indirect Neural Corrector for Auto-Regressive Hybrid PDE Solvers](inc_an_indirect_neural_corrector_for_auto-regressive_hybrid_pde_solvers.md)
- [\[NeurIPS 2025\] DeltaPhi: Physical States Residual Learning for Neural Operators in Data-Limited PDE Solving](deltaphi_physical_states_residual_learning_for_neural_operators_in_data-limited_.md)
- [\[NeurIPS 2025\] Neural Emulator Superiority: When Machine Learning for PDEs Surpasses its Training Data](neural_emulator_superiority_when_machine_learning_for_pdes_surpasses_its_trainin.md)

</div>

<!-- RELATED:END -->
