---
title: >-
  [论文解读] Bases of Steerable Kernels for Equivariant CNNs: From 2D Rotations to the Lorentz Group
description: >-
  [CVPR 2025][LLM对齐][等变CNN] 提出一种求解可转向等变 CNN 核约束方程的替代方法，通过在不动点处求解更简单的不变性条件再"转向"到任意点，绕过了计算 Clebsch-Gordan 系数的需要，为 SO(2)、O(2)、SO(3)、O(3) 及 Lorentz 群给出了显式的核基底公式。
tags:
  - "CVPR 2025"
  - "LLM对齐"
  - "等变CNN"
  - "可转向核"
  - "群表示论"
  - "Clebsch-Gordan系数"
  - "SO(2)"
  - "SO(3)"
  - "Lorentz群"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/llm_alignment/bases_of_steerable_kernels_for_equivariant_cnns_from_2d_rotations_to_the_lorentz/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/llm_alignment/bases_of_steerable_kernels_for_equivariant_cnns_from_2d_rotations_to_the_lorentz/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bases of Steerable Kernels for Equivariant CNNs: From 2D Rotations to the Lorentz Group

**会议**: CVPR 2025  
**arXiv**: [2603.12459](https://arxiv.org/abs/2603.12459)  
**代码**: 无  
**领域**: 3D视觉 (注：本文应归入等变网络/几何深度学习方向，被误分类到 llm_alignment)  
**关键词**: 等变CNN, 可转向核, 群表示论, Clebsch-Gordan系数, SO(2), SO(3), Lorentz群  
**网页版**: [https://papernotes.org/CVPR2025/llm_alignment/bases_of_steerable_kernels_for_equivariant_cnns_from_2d_rotations_to_the_lorentz/](https://papernotes.org/CVPR2025/llm_alignment/bases_of_steerable_kernels_for_equivariant_cnns_from_2d_rotations_to_the_lorentz/)  

## 一句话总结
提出一种求解可转向等变 CNN 核约束方程的替代方法，通过在不动点处求解更简单的不变性条件再"转向"到任意点，绕过了计算 Clebsch-Gordan 系数的需要，为 SO(2)、O(2)、SO(3)、O(3) 及 Lorentz 群给出了显式的核基底公式。

## 研究背景与动机
**领域现状**：等变 CNN（steerable equivariant CNN）通过在网络设计中硬编码对称性先验来提升性能——如果输入做对称变换，输出也自动做对应变换，无需数据增强。核心约束是卷积核 $K$ 必须满足可转向性方程：$K(g \cdot x) = \rho_{\text{out}}(g) K(x) \rho_{\text{in}}(g)^{-1}$。

**现有痛点**：现有通用求解方法（如 Lang & Weiler 2021）依赖 Clebsch-Gordan (CG) 系数——需要先将张量积表示分解为不可约表示（coupled basis），求解后再变换回来。CG 系数对某些群的计算复杂且困难，且这一间接路径对非专业读者不友好。

**核心矛盾**：理论上等变 CNN 适用于任何群，但实际构造可转向核时，CG 系数的计算成为瓶颈，限制了等变 CNN 向更复杂对称群（如 Lorentz 群）的推广。

**切入角度**：观察到可转向性约束在不动点的稳定子群处简化为表示同态条件，而完全可约表示的同态通过 Schur 引理可以直接写出来。然后用原方程将不动点处的解"转向"到其他点即可。

**核心idea**：选取轨道上的一个固定点 $x_0$，在其稳定子群 $H$ 处求解简化的不变性条件（找表示同态），然后用 steering 公式推广到整个轨道。

## 方法详解

### 整体框架
方法分三步：
1. 选取 $G$-轨道上的固定点 $x_0$，确定其稳定子群 $H = \text{Stab}_{x_0}$
2. 受限表示 $\rho_j^H, \rho_l^H$ 分解为 $H$ 的不可约表示直和，用 Schur 引理求解同态空间 $\text{Hom}_H(V_l, V_j)$ 的基底——这给出 $K(x_0)$ 的所有可能取值
3. 对每个基底元素，用 steering 公式 $K(g \cdot x_0) = \rho_j(g) K(x_0) \rho_l(g)^{-1}$ 推广到轨道上任意点 $x = g \cdot x_0$

输入：对称群 $G$、输入/输出表示 $\rho_{\text{in}}, \rho_{\text{out}}$。输出：可转向核的显式基底函数。

### 关键设计

1. **稳定子群处的简化约束**：

    - 功能：将全局的 steering 约束 (Eq.11) 简化为不动点处的局部约束 (Eq.14)
    - 核心思路：在 $x_0$ 处，方程退化为 $K(x_0) = \rho_j(h) K(x_0) \rho_l(h)^{-1}$，$\forall h \in H$，即 $K(x_0)$ 必须是 $H$-表示之间的同态（intertwiner）。对于平凡稳定子群（如 SO(2) 中圆上的点），任何矩阵都是解
    - 设计动机：避免了在全空间上直接求解约束方程，转化为更简单的代数问题
    - 数学关键：轨道-稳定子群定理保证 $G$-空间可分解为轨道 $G/H$，每个轨道上的核由不动点处的值完全决定。因此全局求解降维为单点求解

2. **Schur 引理的系统应用**：

    - 功能：利用 Schur 引理将表示同态的求解变为组合计数问题
    - 核心思路：将 $\rho_j^H, \rho_l^H$ 分解为 $H$ 的不可约子表示直和，同态矩阵分块后，不同构的块为零，同构的块为标量乘单位矩阵（复表示）或特定已知同构（实表示）
    - 设计动机：这步完全绕过了 CG 系数——传统方法需要 CG 系数将张量积分解为不可约直和，本方法只需知道受限表示的分解
    - 实数 vs 复数的区别：对复不可约表示，Schur 引理给出 $\text{Hom}_H(\rho_a, \rho_b) = \mathbb{C} \cdot \delta_{a,b}$（1维或0维）。对实不可约表示，同态空间可能是 $\mathbb{R}$、$\mathbb{C}$ 或 $\mathbb{H}$（四元数），取决于表示类型（real/complex/quaternionic type），基底维度分别为 1、2、4

3. **覆盖多个对称群的显式基底**：

    - 功能：为 SO(2)、O(2)、SO(3)、O(3)、Lorentz 群逐一给出显式基底
    - 核心思路：对每个群，选取合适的固定点和稳定子群，然后系统应用上述框架。例如 SO(3) 中选 $x_0 = (0,0,R)$，稳定子群为 SO(2)；Lorentz 群选 $x_0$ 在类光锥/类时锥上，稳定子群分别为 $\mathbb{R}$ 或 SO(2)
    - 设计动机：为等变 CNN 实践者提供"即用型"核基底公式
    - SO(2) 具体例子：不可约表示为 $\rho_m(R_\alpha) = e^{im\alpha}$（复）或 2×2 旋转矩阵（实）。圆 $S^1$ 上稳定子群平凡，所以 $K(x_0)$ 为任意矩阵，steering 后得到 $K(\theta) = e^{im\theta}$ 的傅里叶展开形式。对实表示，每个频率对应 4 个基底矩阵（$\cos/\sin$ 与行/列的组合）
    - Lorentz 群具体例子：$\text{SO}^+(1,3)$ 中选类光向量 $x_0 = (1,0,0,1)$，稳定子群为欧几里得群 $E(2)$ 的 Abelian 子群。受限表示的分解需要处理非紧群的连续谱问题，但对有限维时空张量表示仍可用离散分解

## 实验关键数据

### 主实验
本文为 **纯理论/方法论文**，不包含数值实验。核心贡献是数学推导：

| 对称群 | 表示 | 稳定子群 | 基底维度 | 对比传统方法 |
|--------|------|----------|---------|------------|
| SO(2) | 复不可约 | 平凡群 | 1 | 与 Weiler 2019 Table 8 一致 |
| SO(2) | 实不可约 | 平凡群 | 4 (j,l≥1) | 与 Weiler 2019 Table 8 一致 |
| O(2) | 实不可约 | {I, σ₃} | 2 或 1 | 与 Weiler 2019 Table 9 一致 |
| SO(3) | 复不可约 | SO(2) | (2min(j,l)+1) | 与 Lang 2021 一致 |
| O(3) | — | O(2) | 按情况分析 | 与 e3nn 一致 |
| Lorentz SO⁺(1,3) | 时空张量 | SO(2) | 显式公式 | 绕过 Bogatskiy 2020 的 CG 方法 |

### 关键发现
- 所有显式基底与既有方法（CG 系数方法）得到的解空间完全一致，验证了正确性
- Lorentz 群的时空张量表示下，首次给出了不依赖 CG 系数的显式可转向核基底
- 方法在概念上更直接：不需要耦合/解耦基底变换，减少了实现复杂度
- 对 SO(3) 的结果可直接用于球谐函数（spherical harmonics）基底的核参数化，与常见实现（e3nn）完全兼容
- 核基底数量（自由参数数量）由表示的分解确定：对 SO(3) 中 $\rho_j \otimes \rho_l$，基底维度为 $2\min(j,l)+1$，与 CG 分解告诉我们的一致（$|j-l|$ 到 $j+l$ 的整数个不可约表示）
- 反转义（parity）处理：O(3) 比 SO(3) 多一个空间反演操作，导致表示分为 even/odd 两类，稳定子群从 SO(2) 扩展到 O(2)，需要额外分情况讨论

## 亮点与洞察
- **方法论贡献清晰**：将等变 CNN 核设计简化为"选不动点 → 求同态 → 转向"三步，对非群论专家也容易理解。这是该领域少见的"让方法更简单"而非"做更复杂的事"的工作。
- **Lorentz 群的扩展有实际意义**：对高能物理中粒子碰撞数据的几何深度学习非常有价值，绕过了 Lorentz 群 CG 系数计算的困难。
- **教学价值突出**：本文可视为等变 CNN 核构造的入门教程——从最简单的 SO(2) 到复杂的 Lorentz 群，逐步递进，每一步都给出显式计算，对新入门研究者非常友好。

## 局限与展望
- **无实验验证**：作者承认"需要在不同实验中验证"其独立截断策略是否能带来更好的表达力，但本文未给出任何数值结果
- **离散群未覆盖**：主要关注连续 Lie 群，对有限群（如晶体对称群）的应用未讨论
- **实现细节缺失**：如何处理反走样（aliasing）问题只是提了一句，没有给出方案
- **非紧群的函数空间问题**：Lorentz 群是非紧的，其上的可转向核可能需要在分布意义上定义，文中未讨论这些分析细节
- **与数值方法的效率对比缺失**：未与基于数值优化求解核约束的方法（如 parameterized kernel networks）比较计算效率和精度

## 相关工作与启发
- **vs Lang & Weiler (2021)**：他们用 CG 系数 + 耦合基底的通用方法求解。本文绕过 CG 系数，更直接但得到等价的解空间。
- **vs Weiler (2019, E2CNN)**：针对 2D 的方法，本文的 SO(2)/O(2) 结果与其完全一致。
- **vs Bogatskiy (2020, Lorentz Net)**：也处理 Lorentz 群但用 CG 系数方法。本文方法对时空张量表示更直接。
- **vs e3nn (Geiger & Smidt 2022)**：e3nn 是 SO(3)/O(3) 等变网络的标准库，使用 CG 系数实现。本文的 SO(3) 公式与 e3nn 输出一致，但推导路径不同——适合理论理解而非替代实现。
- **vs Pontrjagin classes 方法**：拓扑方法通过纤维丛的截面构造等变核，更抽象但通用。本文方法更具体可计算。

## 评分
- 新颖性: ⭐⭐⭐⭐ 方法已在文献中被提及但未深入发展，本文做了系统化
- 实验充分度: ⭐⭐⭐ 无任何实验
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导清晰、示例丰富
- 价值: ⭐⭐⭐⭐ 对等变CNN实践者有工具性价值，Lorentz群扩展有新意

## 补充说明
- 本文被分类到 llm_alignment 为误分类，应属于 geometric deep learning / equivariant networks 方向
- 适合作为等变 CNN 核构造的参考文献，尤其是需要自定义对称群时
- 对理解 e3nn、escnn 等等变网络库的底层数学非常有帮助
- Lorentz 群部分对高能物理 ML（jet tagging、particle tracking）社区最有价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] GVPO: Group Variance Policy Optimization for Large Language Model Post-Training](../../NeurIPS2025/llm_alignment/gvpo_group_variance_policy_optimization_for_large_language_model_post-training.md)
- [\[ICML 2026\] Steerable Cultural Preference Optimization of Reward Models](../../ICML2026/llm_alignment/steerable_cultural_preference_optimization_of_reward_models.md)
- [\[ICML 2026\] VALUEFLOW: Toward Pluralistic and Steerable Value-based Alignment in Large Language Models](../../ICML2026/llm_alignment/valueflow_toward_pluralistic_and_steerable_value-based_alignment_in_large_langua.md)
- [\[ACL 2026\] MDP-GRPO: Stabilized Group Relative Policy Optimization for Multi-Constraint Instruction Following](../../ACL2026/llm_alignment/mdp-grpo_stabilized_group_relative_policy_optimization_for_multi-constraint_inst.md)
- [\[ICLR 2026\] Group-Relative REINFORCE Is Secretly an Off-Policy Algorithm: Demystifying Some Myths About GRPO and Its Friends](../../ICLR2026/llm_alignment/group-relative_reinforce_is_secretly_an_off-policy_algorithm_demystifying_some_m.md)

</div>

<!-- RELATED:END -->
