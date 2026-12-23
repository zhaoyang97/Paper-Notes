---
title: >-
  [论文解读] Two-Stage Learning of Stabilizing Neural Controllers via Zubov Sampling and Iterative Domain Expansion
description: >-
  [NeurIPS 2025][LLM推理][neural controller] 提出两阶段训练框架——先用 Zubov 采样 + 动态域扩展估计吸引域（ROA），再用 CEGIS 反例精炼——联合学习神经网络控制器和 Lyapunov 函数，ROA 体积比基线大 5 到 $1.5 \times 10^5$ 倍，验证速度比 dReal 快 40-10000 倍。
tags:
  - "NeurIPS 2025"
  - "LLM推理"
  - "neural controller"
  - "Lyapunov function"
  - "region of attraction"
  - "Zubov theorem"
  - "neural network verification"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/two-stage_learning_of_stabilizing_neural_controllers_via_zubov_sampling_and_iter/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/two-stage_learning_of_stabilizing_neural_controllers_via_zubov_sampling_and_iter/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Two-Stage Learning of Stabilizing Neural Controllers via Zubov Sampling and Iterative Domain Expansion

**会议**: NeurIPS 2025  
**arXiv**: [2506.01356](https://arxiv.org/abs/2506.01356)  
**代码**: [GitHub](https://github.com/Verified-Intelligence/Two-Stage_Neural_Controller_Training)  
**领域**: LLM推理  
**关键词**: neural controller, Lyapunov function, region of attraction, Zubov theorem, neural network verification  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/two-stage_learning_of_stabilizing_neural_controllers_via_zubov_sampling_and_iter/](https://papernotes.org/NeurIPS2025/llm_reasoning/two-stage_learning_of_stabilizing_neural_controllers_via_zubov_sampling_and_iter/)  

## 一句话总结
提出两阶段训练框架——先用 Zubov 采样 + 动态域扩展估计吸引域（ROA），再用 CEGIS 反例精炼——联合学习神经网络控制器和 Lyapunov 函数，ROA 体积比基线大 5 到 $1.5 \times 10^5$ 倍，验证速度比 dReal 快 40-10000 倍。

## 研究背景与动机
**领域现状**：基于神经网络的控制策略在复杂系统中表现出色，但在安全关键场景中缺乏稳定性保证。估计吸引域（ROA）是量化安全性的核心手段，通常通过搜索满足代数条件的 Lyapunov 函数来实现。

**现有痛点**：
   - 现有方法通常使用**固定训练域**，导致 ROA 估计过于保守
   - 数据采样策略（如简单随机采样或纯 CEGIS 反例驱动）在高维系统中效率低——ROA 可能只占训练域不到 1%，随机采样几乎全是域外点
   - CEGIS 方法依赖精心调优的 LQR/RL 初始化，对新系统缺乏泛化性
   - 连续时间系统的形式化验证依赖 SMT 求解器（如 dReal），速度极慢

**核心矛盾**：训练域选择和训练数据选择是造成保守性的两个关键因素，但现有方法没有同时解决二者。

**本文目标** (1) 设计更好的训练采样和域选择减少 ROA 估计保守性；(2) 将 α,β-CROWN 验证器扩展到支持连续时间系统的 Jacobian 操作。

**切入角度**：Zubov 定理提供了精确刻画真实 ROA 的 PDE 特征（$W(x) \to 1$ 在 ROA 边界），可以同时指导数据采样（从 ROA 内外平衡采样）和域更新（沿收敛轨迹扩展）。

**核心 idea**：利用 Zubov 定理同时指导训练数据采样和训练域动态扩展，再用 CEGIS 精炼得到可验证的控制器。

## 方法详解

### 整体框架
两阶段训练 pipeline：第一阶段（ROA 估计阶段）用 Zubov 采样和域扩展获得"近乎可用"的控制器和 Lyapunov 函数；第二阶段（CEGIS 精炼阶段）用反例驱动的对抗训练消除所有违反 Lyapunov 条件的反例，最终得到可形式化验证的结果。

### 关键设计

1. **Zubov 引导采样（Zubov Guided Sampling）**:

    - 功能：在训练中平衡 ROA 内部和外部的数据采样
    - 核心思路：利用 Zubov 定理的性质—— $V_\theta$ 在 ROA 内 < 1，在边界 → 1。通过 PGD 优化两个目标来选取训练点：$L_{\text{interior}} = \text{ReLU}(V_\theta(x) - c)$ 将点投影到子水平集 $V_\theta^{\leq c}$ 内部；$L_{\text{outside}} = |V_\theta(x) - 1|$ 将点推到 ROA 外部附近
    - 设计动机：纯内部采样无法扩大 ROA，纯外部采样会使子水平集坍缩回原点；高维时 ROA 占训练域比例极小（如 cartpole < 1%），朴素随机采样几乎不可能采到 ROA 内部点

2. **动态训练域扩展（Dynamic Training Domain Expansion）**:

    - 功能：从小训练域开始，周期性地沿收敛轨迹扩展训练域
    - 核心思路：从当前 ROA 估计 $V_\theta^{\leq c}$ 内的点出发进行轨迹仿真，将训练域扩展到收敛轨迹到达的最远状态，再均匀放大确保覆盖简单系统
    - 设计动机：固定训练域要么太小（ROA 被截断）要么太大（采样效率低），动态扩展同时解决了保守性和前向不变性问题

3. **Bellman 型数据损失**:

    - 功能：避免无穷时间积分 $\int_0^\infty \|\phi(t,x)\|^p dt$ 的计算
    - 核心思路：利用动态规划分解 $W(x) = \tanh(a\int_0^T \|\phi(t,x)\|^p dt + \tanh^{-1}(W(\phi(T,x))))$，只需仿真到短时间 $T=0.01s$
    - 设计动机：不同轨迹收敛速度不同，无穷积分导致训练极慢且难以批量化

4. **α,β-CROWN 的 Jacobian 扩展**:

    - 功能：将 SOTA 神经网络验证器扩展到支持连续时间动力系统中的 Jacobian 向量积
    - 核心思路：为 Tanh、Sigmoid 等激活函数的 Jacobian 算子设计新的线性松弛，并引入动态调整验证规格的方案避免昂贵的二分操作
    - 设计动机：现有连续时间系统验证依赖 dReal 等 SMT 求解器，速度极慢（上万秒）

### 损失函数 / 训练策略
总训练损失是五项加权组合：零点损失 $L_{\text{zero}}$（确保 $V(0) \approx 0$）、PDE 残差损失 $L_{\text{pde}}$（Zubov 方程）、数据损失 $L_{\text{data}}$（Bellman 型真值匹配）、控制器损失 $L_{\text{controller}}$（Sontag 风格）、边界损失 $L_{\text{boundary}}$（$V \to 1$ 在训练域边界）。用 actor-critic 框架解耦 Lyapunov 函数和控制器的学习。

## 实验关键数据

### 主实验（ROA 体积对比）

| 系统 | FACTEST | Chang (CEGIS) | Yang (CEGIS) | Shi (FICL) | **本文** |
|------|---------|--------------|-------------|-----------|---------|
| Van der Pol | 18.7 | 20.0 | 22.74 | 22.59 | **23.3** |
| Pendulum B | - | 285.2 | 217.3 | 306.3 | **1169.2** |
| Path Tracking B | - | 9.0 | 24.06 | 15.3 | **122.0** |
| Cartpole (4D) | - | 0.021 | - | 0.93 | **306.1** |
| PVTOL (6D) | - | - | - | 49.87 | **1.91×10⁴** |
| 2D Quadrotor (6D) | - | - | 2.33 | 44.53 | **6.64×10⁶** |
| Ducted Fan (6D) | - | - | - | - | **4.31×10⁴** |
| 3D Quadrotor (12D) | - | - | - | - | **1.17×10⁹** |

### 消融实验

| 训练方案 | Formal 验证 | PGD 验证 | 轨迹验证 |
|----------|-----------|---------|---------|
| 两阶段 + 随机采样 | 0% | 0% | 0% |
| 仅 ROA 估计阶段 | 0% | 0% | 100% |
| 仅 CEGIS | 0% | 0% | 0% |
| **完整 pipeline** | **100%** | **100%** | **100%** |

### 验证速度对比

| 系统 | dReal | α,β-CROWN (本文) | 加速比 |
|------|-------|-----------------|--------|
| Van der Pol | 39265s | 3.94s | ~10000× |
| Pendulum B | 1480s | 3.64s | ~400× |
| Cartpole | 超时 | 76443s | - |

### 关键发现
- Zubov 采样对成功率至关重要：随机采样 + 同样的两阶段架构完全失败（0% 成功率）
- 仅 ROA 估计阶段可以通过轨迹验证（控制器"几乎可用"），但无法通过形式化验证，说明 CEGIS 精炼是必要的
- 仅 CEGIS 没有好的初始化也完全失败，证明两阶段设计的互补性
- 本文是首个能处理 12D 系统（3D 四旋翼）的方法，基线全部失败

## 亮点与洞察
- **Zubov 定理一石三鸟**：同时解决了采样策略、域扩展和物理先验损失三个问题，理论指导实践的优秀范例
- **Bellman 分解避免无穷积分**：将 Zubov 函数的真值计算从无穷时间积分简化为短时仿真（T=0.01s），实用性大增
- **两阶段设计的互补性**：消融实验清楚展示了"宏观塑形 + 微观精炼"的必要性，这种范式可迁移到其他需要验证的学习问题

## 局限与展望
- **高维形式化验证仍困难**：6D 以上系统的 Jacobian 向量积的 bound propagation 过于松弛，12D 系统只能用轨迹验证
- **仅处理连续时间系统**：离散时间、混合系统、时变系统尚未覆盖
- **无鲁棒性保证**：未考虑系统扰动下的鲁棒控制器综合

## 相关工作与启发
- **vs Yang et al. (2024) CEGIS+α,β-CROWN**: 本文的关键改进是 Zubov 采样 + 域扩展的第一阶段，不再依赖 LQR 初始化，ROA 提升数个数量级
- **vs Liu et al. (2025) Physics-informed Zubov**: 本文额外引入域扩展机制和 Bellman 分解，并将 Zubov 损失与 CEGIS 结合，在更高维系统上成功

## 评分
- 新颖性: ⭐⭐⭐⭐ Zubov 定理在控制器综合中的系统性应用是新颖的
- 实验充分度: ⭐⭐⭐⭐⭐ 8 个系统 + 5 种基线 + 详细消融 + 验证时间对比
- 写作质量: ⭐⭐⭐⭐ 理论推导清晰，实验设计全面
- 价值: ⭐⭐⭐⭐ 在安全关键控制领域有显著实际价值，ROA 提升幅度惊人

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Clip-and-Verify: Linear Constraint-Driven Domain Clipping for Accelerating Neural Network Verification](clip-and-verify_linear_constraint-driven_domain_clipping_for_accelerating_neural.md)
- [\[NeurIPS 2025\] AbbIE: Autoregressive Block-Based Iterative Encoder for Efficient Sequence Modeling](abbie_autoregressive_block-based_iterative_encoder_for_efficient_sequence_modeli.md)
- [\[ICML 2026\] Beyond Two-Stage Training: Cooperative SFT and RL for LLM Reasoning](../../ICML2026/llm_reasoning/beyond_two-stage_training_cooperative_sft_and_rl_for_llm_reasoning.md)
- [\[NeurIPS 2025\] Sampling-Efficient Test-Time Scaling: Self-Estimating the Best-of-N Sampling in Early Decoding](sampling-efficient_test-time_scaling_self-estimating_the_best-of-n_sampling_in_e.md)
- [\[NeurIPS 2025\] DreamPRM: Domain-Reweighted Process Reward Model for Multimodal Reasoning](dreamprm_domain-reweighted_process_reward_model_for_multimodal_reasoning.md)

</div>

<!-- RELATED:END -->
