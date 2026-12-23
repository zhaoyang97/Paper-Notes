---
title: >-
  [论文解读] DeltaPhi: Physical States Residual Learning for Neural Operators in Data-Limited PDE Solving
description: >-
  [NeurIPS 2025][物理/科学计算][神经算子] 提出 DeltaPhi 框架：不直接学习 PDE 的输入→输出映射，而是学习相似物理状态之间的残差：，利用物理系统稳定性实现隐式数据增强，在数据稀缺场景下显著提升各类神经算子的性能。 神经算子的数据瓶颈：Neural Operator（如 FNO、DeepONet）…
tags:
  - "NeurIPS 2025"
  - "物理/科学计算"
  - "神经算子"
  - "残差学习"
  - "数据高效"
  - "偏微分方程"
  - "隐式数据增强"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/physics/deltaphi_physical_states_residual_learning_for_neural_operators_in_data-limited_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/physics/deltaphi_physical_states_residual_learning_for_neural_operators_in_data-limited_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DeltaPhi: Physical States Residual Learning for Neural Operators in Data-Limited PDE Solving

**会议**: NeurIPS 2025  
**arXiv**: [2406.09795](https://arxiv.org/abs/2406.09795)  
**代码**: [https://github.com/yuexihang/DeltaPhi](https://github.com/yuexihang/DeltaPhi)  
**领域**: Scientific Computing / Neural PDE Solvers  
**关键词**: 神经算子, 残差学习, 数据高效, PDE求解, 隐式数据增强  
**网页版**: [https://papernotes.org/NeurIPS2025/physics/deltaphi_physical_states_residual_learning_for_neural_operators_in_data-limited_/](https://papernotes.org/NeurIPS2025/physics/deltaphi_physical_states_residual_learning_for_neural_operators_in_data-limited_/)  

## 一句话总结

提出 DeltaPhi 框架：不直接学习 PDE 的输入→输出映射，而是学习**相似物理状态之间的残差**，利用物理系统稳定性实现隐式数据增强，在数据稀缺场景下显著提升各类神经算子的性能。

## 研究背景与动机

**神经算子的数据瓶颈**：Neural Operator（如 FNO、DeepONet）在学习 PDE 解算子方面取得了重大进展，但其性能高度依赖训练数据量。在实际物理/工程场景中，获取高质量的 PDE 数值解代价极高（需高精度数值模拟），导致"数据稀缺"成为核心瓶颈。

**传统方法的局限**：现有缓解数据不足的方法主要包括两类：(a) 利用物理方程作为软约束（如 PINN 系列），但 PDE 残差项的优化困难，且需已知精确方程形式；(b) 数据增强（如旋转、翻转），但通用增强策略难以保持 PDE 解的物理一致性。

**物理系统的稳定性**：对于良定（well-posed）PDE 问题，解关于初始/边界条件是连续依赖的，即初值越接近的系统，其演化轨迹也越接近。这一 Lipschitz 连续性 $\|G(a_1) - G(a_2)\| \leq C\|a_1 - a_2\|$ 提供了关键先验：**相似输入对应的输出差（残差）是小量且平滑的，比原始映射更容易学习**。

**残差 vs. 直接映射**：直接学习 $a \mapsto u$ 需要拟合高维的复杂映射；而学习残差 $\Delta u = G(a_i) - G(a_k)$（其中 $a_k$ 是与 $a_i$ 相似的样本）时，目标函数幅值更小、变化更平缓，降低了学习难度。

**隐式数据增强的洞察**：对于 $N$ 个训练样本，传统方法仅有 $N$ 个输入-输出对；而每个样本可与其 $K$ 个近邻配对，生成 $K \times N$ 个残差训练对，以组合方式实现隐式数据增强，无需任何额外数据采集。

**架构无关性需求**：理想的数据高效方法应当是一个即插即用的外部框架，能够与任意现有神经算子架构兼容，而非绑定到特定模型设计中。

## 方法详解

### 整体框架

DeltaPhi 是一个架构无关的三步推理框架，可包裹任意神经算子 $\mathcal{N}_\theta$：

1. **检索（Retrieve）**：给定输入条件 $a_i$，从训练集中通过余弦相似度检索最相似的辅助样本 $(a_k, u_k)$。
2. **残差预测（Residual Prediction）**：将 $a_i$ 和 $a_k$ 拼接输入神经算子，预测物理状态残差 $\Delta u = \mathcal{N}_\theta(a_i, a_k)$。
3. **状态重建（Reconstruction）**：最终预测 $\hat{u}_i = \Delta u + u_k$，即用辅助样本的真值加上预测残差得到目标解。

### 关键设计

1. **相似度检索策略**：采用余弦相似度度量输入函数间的相似性。训练时从 top-$K$（$K=20$）最近邻中随机采样辅助样本，增加训练多样性；推理时选取最相似的样本（$K=1$），保证最小残差以获得最优精度。
2. **训练 vs. 推理的 $K$ 值策略**：训练时随机采样近邻引入了一种正则化效果——模型需要处理不同大小的残差，增强了泛化能力。推理时则严格选最近邻，利用 Lipschitz 连续性保证残差最小。
3. **跨分辨率对齐**：实际场景中，训练数据的网格分辨率可能不一致（如不规则域上的非结构化网格）。DeltaPhi 使用基于傅里叶变换的上/下采样策略进行分辨率对齐：先将不同分辨率的函数变换到频域，在频域进行截断或补零，再变换回空间域，确保 $a_i$ 和 $a_k$ 在统一空间上操作。
4. **输入拼接方式**：将 $a_i$ 和 $a_k$ 沿通道维度拼接，作为神经算子的输入。这使得模型能够同时看到查询条件和参考条件，从而预测它们解之间的差异。
5. **隐式增强的数学基础**：$N$ 个训练样本产生 $K \times N$ 个训练对，其中每个残差对 $(a_i \oplus a_k, u_i - u_k)$ 都是有效的监督信号。这种组合式增强无需生成新数据，完全基于已有样本的重新配对。

### 损失函数

训练目标为标准的 $L_2$ 残差损失：

$$\mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} \| \mathcal{N}_\theta(a_i, a_{k_i}) - (u_i - u_{k_i}) \|^2$$

其中 $(a_{k_i}, u_{k_i})$ 是从 $a_i$ 的 top-$K$ 近邻中随机采样的辅助样本。损失函数简洁，不引入额外超参数或正则项。

## 实验关键数据

### 主实验

**不规则域（Irregular Domains，Table 1）**：在三个复杂几何上的实验，使用 NORM 作为 backbone：

| 任务 | NORM | NORM + DeltaPhi | 相对提升 |
|------|------|-----------------|----------|
| Pipe Turbulence | 0.1183 | 0.0698 | **+40.99%** |
| Heat Transfer | 0.0200 | 0.0100 | **+50.00%** |
| Blood Flow | 0.0090 | 0.0080 | **+11.11%** |

**规则域（Regular Domains，Table 2，100 训练样本）**：

| 方法 | Darcy Flow | Navier-Stokes |
|------|-----------|---------------|
| FNO | 0.0744 | 0.2055 |
| FNO + DeltaPhi | 0.0666 (**+10.54%**) | 0.1955 (**+4.86%**) |
| FFNO | 0.0737 | 0.1871 |
| FFNO + DeltaPhi | 0.0415 (**+43.76%**) | 0.1711 (**+8.54%**) |

验证了跨 **7 种不同架构**（FNO, FFNO, CFNO, GNOT, Galerkin Transformer, MiOnet, Resnet）的一致提升。

### 消融实验

| 消融项 | Darcy (100) | NS (100) |
|--------|------------|----------|
| DeltaPhi (完整) | **0.0415** | **0.1711** |
| 无检索（随机配对） | 0.0582 | 0.1842 |
| 推理时随机 $K$ | 0.0480 | 0.1769 |
| 直接学习（baseline） | 0.0737 | 0.1871 |

关键消融结论：(1) 相似度检索至关重要，随机配对大幅退化但仍优于 baseline；(2) 推理时选最近邻 vs 随机近邻有明显差异，验证了 Lipschitz 连续性假设的重要性。

### 关键发现

1. **数据越少，提升越大**：在极度数据稀缺场景（如 50-100 样本），DeltaPhi 的相对提升最为显著，随着数据量增加提升幅度逐渐缩小但始终正向。
2. **架构无关性验证**：在所有 7 种测试架构上均获得正向提升，说明残差学习的收益来自范式转变而非架构耦合。
3. **计算开销极小**：相似度检索仅需 0.2–0.3ms（基于预计算的嵌入向量），相比神经算子的前向传播时间可忽略不计。
4. **跨分辨率有效**：在不规则域的异构网格实验中，傅里叶对齐策略使得 DeltaPhi 能够处理训练集中不同分辨率的样本。

## 亮点与洞察

- **物理直觉的巧妙利用**：将 PDE 解的 Lipschitz 连续性从一条数学性质转化为实际可操作的学习范式——残差学习。这一洞察优雅且深刻，揭示了"学什么"（残差 vs. 绝对值）对数据效率的根本影响。
- **零成本数据增强**：不生成新数据、不引入噪声、不需要方程信息，仅通过训练对的重新组合就实现了 $N \to K \times N$ 的等效数据量放大，堪称"免费午餐"。
- **即插即用的实用性**：作为外部 wrapper，DeltaPhi 不修改任何 backbone 的内部结构，仅改变输入/输出的构造方式和训练管线，工程集成成本极低。
- **训练/推理的差异化策略**：训练时随机近邻（正则化 + 多样性）、推理时最近邻（最小残差），体现了对方法理论基础的深入理解。

## 局限与展望

1. **对相似度度量的依赖**：余弦相似度在高维函数空间中不一定是最优度量，尤其当输入具有多尺度结构时。可探索学习型检索器（learned retrieval）或基于物理量的距离度量。
2. **大数据集下的边际效益递减**：当训练数据充足时，直接学习已有足够表达能力，残差学习的优势可能变弱。未来可研究自适应切换策略。
3. **检索质量的上限**：如果训练集中不存在与测试样本足够相似的样本（分布外场景），残差可能不再是小量，方法的基本假设会被违反。
4. **时序 PDE 的拓展**：当前实验主要集中在稳态或单步预测，对于长时序自回归预测中误差累积与检索策略的交互值得进一步研究。
5. **频域对齐的局限**：傅里叶对齐假设了周期性或足够平滑的场，对于存在剧烈不连续（如激波）的问题可能需要更鲁棒的对齐策略。

## 相关工作与启发

- **Neural Operator 家族**（FNO, DeepONet, GNOT 等）：DeltaPhi 可直接增强这些方法，是正交的改进方向。
- **Retrieval-Augmented Generation（RAG）**：DeltaPhi 的"检索+残差"范式类似于 NLP 中的检索增强生成，但在连续函数空间中操作，启发我们思考 RAG 在科学计算中的更广泛应用。
- **残差学习（ResNet 思想）**：从 ResNet 的"学习恒等映射的残差更容易"到 DeltaPhi 的"学习相似物理状态的残差更高效"，是残差学习哲学在算子学习中的自然延伸。
- **Few-shot Learning / Meta-Learning**：在数据稀缺设定下，DeltaPhi 的近邻检索+残差预测可被视为一种非参数化的 few-shot 推理策略。

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 残差学习框架在神经算子领域的首次系统化提出，物理直觉与方法设计的结合非常自然。
- **实验充分度**: ⭐⭐⭐⭐⭐ — 7 种架构 × 多种 PDE × 不规则域，消融和分析全面。
- **写作质量**: ⭐⭐⭐⭐ — 结构清晰，动机阐述充分。
- **价值**: ⭐⭐⭐⭐⭐ — 即插即用、开销极小、代码开源，工程落地门槛极低。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Towards Universal Neural Operators through Multiphysics Pretraining](towards_universal_neural_operators_through_multiphysics_pretraining.md)
- [\[AAAI 2026\] SVD-NO: Learning PDE Solution Operators with SVD Integral Kernels](../../AAAI2026/physics/svd-no_learning_pde_solution_operators_with_svd_integral_kernels.md)
- [\[NeurIPS 2025\] Neural Emulator Superiority: When Machine Learning for PDEs Surpasses its Training Data](neural_emulator_superiority_when_machine_learning_for_pdes_surpasses_its_trainin.md)
- [\[NeurIPS 2025\] Hamiltonian Neural PDE Solvers through Functional Approximation](hamiltonian_neural_pde_solvers_through_functional_approximation.md)
- [\[NeurIPS 2025\] Enforcing Governing Equation Constraints in Neural PDE Solvers via Training-free Projections](enforcing_governing_equation_constraints_in_neural_pde_solvers_via_training-free.md)

</div>

<!-- RELATED:END -->
