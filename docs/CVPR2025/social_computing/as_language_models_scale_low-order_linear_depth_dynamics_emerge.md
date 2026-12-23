---
title: >-
  [论文解读] As Language Models Scale, Low-order Linear Depth Dynamics Emerge
description: >-
  [CVPR 2025][社会计算][Transformer] 将 Transformer 的深度方向视为离散时间动力系统，发现在给定上下文内可以用仅 32 维的线性状态空间代理模型高精度预测层间灵敏度曲线（Spearman 达 0.99），而且令人惊讶的是：**模型越大，低阶线性代理越准确**——这是一条新的 scaling law。
tags:
  - "CVPR 2025"
  - "社会计算"
  - "Transformer"
  - "线性代理模型"
  - "Activation Steering"
  - "系统辨识"
  - "Scaling Law"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/social_computing/as_language_models_scale_low-order_linear_depth_dynamics_emerge/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/social_computing/as_language_models_scale_low-order_linear_depth_dynamics_emerge/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# As Language Models Scale, Low-order Linear Depth Dynamics Emerge

**会议**: CVPR 2025  
**arXiv**: [2603.12541](https://arxiv.org/abs/2603.12541)  
**代码**: 待确认  
**领域**: 社会计算  
**关键词**: Transformer动力学, 线性代理模型, Activation Steering, 系统辨识, Scaling Law  
**网页版**: [https://papernotes.org/CVPR2025/social_computing/as_language_models_scale_low-order_linear_depth_dynamics_emerge/](https://papernotes.org/CVPR2025/social_computing/as_language_models_scale_low-order_linear_depth_dynamics_emerge/)  

## 一句话总结
将 Transformer 的深度方向视为离散时间动力系统，发现在给定上下文内可以用仅 32 维的线性状态空间代理模型高精度预测层间灵敏度曲线（Spearman 达 0.99），而且令人惊讶的是：**模型越大，低阶线性代理越准确**——这是一条新的 scaling law。

## 研究背景与动机
**领域现状**：Activation steering（激活引导）已成为修改 LLM 行为的重要方法——在前向传播中注入对比激活向量可控制情感、话题等属性。但选择在哪一层注入、注入多少，仍然依赖逐层暴力搜索或启发式规则（如最后一层注入）。

**现有痛点**：缺乏对 Transformer 深度方向动态响应的**可计算模型**。现有工作（线性表示假说、Aubry 等人发现的线性隐状态轨迹）解释了为什么线性方向能编码语义，但没有回答"扰动注入后如何随深度传播、最终如何影响输出"。

**核心矛盾**：Transformer 是高维非线性系统，直觉上不应该有简单的系统描述。但实际上是否存在**局部**的低维线性近似？

**本文目标** (1) 是否能找到一个可计算的低阶线性代理来预测层间灵敏度？(2) 这种代理的质量是否随模型规模变化？(3) 代理模型能否指导更高效的干预设计？

**切入角度**：借鉴控制论中的**系统辨识**方法——把深度当作离散时间、末 token 隐状态当作系统状态、激活引导当作控制输入，对冻结上下文的局部动力学做线性化和降阶。

**核心 idea**：将 Transformer 深度动力学建模为低阶线性状态空间系统，发现模型越大这个近似越准确，并用该代理设计最小能量多层干预策略。

## 方法详解

### 整体框架
给定一个 prompt $p$，将 Transformer 的 $L$ 层视为离散时间系统。系统状态 $x_\ell(p)$ 定义为第 $\ell$ 层末 token 的隐状态向量（$\in \mathbb{R}^H$）。冻结其他 token 的表示后得到**上下文条件化的单步映射** $x_{\ell+1} = f_\ell(x_\ell; p)$。

Pipeline: 估计概念方向 $v_\ell$ → 局部线性化获得 Jacobian $A_\ell(p)$ → 用可达性驱动的 Krylov 基做降阶投影到 $d=32$ 维 → 在降阶空间中辨识线性状态空间模型（LLV surrogate）→ 预测层间增益曲线 → 设计最小能量多层干预策略 → 在全模型上验证。

### 关键设计

1. **上下文冻结的局部线性化**:

    - 功能：在给定 prompt 的运行轨迹 $\bar{x}_\ell(p)$ 附近做 Jacobian 线性化，得到 $\delta x_{\ell+1} \approx A_\ell(p) \delta x_\ell + A_\ell(p) v_\ell u_\ell$
    - 核心思路：冻结非末 token 行，只改变末 token 状态再过一个 Transformer block，这隔离了与 steering 直接相关的单 token 深度动态
    - 设计动机：全 attention 矩阵太大无法直接处理。冻结上下文后，动力学变为确定性的点对点映射，可以中心差分估计 Jacobian-vector product

2. **概念锚定的 Krylov 降阶基**:

    - 功能：构造投影基 $P_\ell \in \mathbb{R}^{H \times 32}$，第一列恰好是层级概念方向 $v_\ell$，其余 31 列由 Krylov 可达性构造填充
    - 核心思路：从 $A_\ell(p) v_\ell$ 出发，沿平均 Jacobian 向前传播、正交化，得到"steering 扰动实际能激发的子空间"
    - 设计动机：比随机正交补更好——优先保留与控制输入可达的方向，消融实验证明 Krylov 比随机补基系统性提升预测

3. **降阶 LLV 代理模型**:

    - 功能：在 32 维降阶空间中辨识线性动力系统 $r_{\ell+1} \approx \bar{A}_\ell(p) r_\ell + \bar{B}_\ell(p) u_\ell$
    - 核心思路：降阶矩阵 $\bar{A}_\ell = P_{\ell+1}^\top A_\ell P_\ell$，$\bar{B}_\ell = P_{\ell+1}^\top A_\ell v_\ell$，可预测单层干预的最终灵敏度 $g_k^{pred} \approx C \Phi(k+1, L) \bar{B}_k$
    - 设计动机：32 维代理模型可解析求解最优干预，而 1280 维（GPT-2-large）的全系统不行

4. **最小能量多层控制**:

    - 功能：给定目标概念偏移量 $\Delta y_{tar}$，解析求解所需最小注入能量的多层分配方案 $u^* = \frac{\Delta y_{tar}}{\|h\|_2^2} h$
    - 设计动机：统一层注入、仅末层注入等启发式策略都浪费能量。代理模型知道哪里灵敏度高就把注入集中在那里

### 训练策略
**不涉及训练**——整个框架是分析性/诊断性的。在 GPT-2 家族（GPT-2, GPT-2-medium, GPT-2-large）上分析。10 个二分类 NLP 任务（情感、毒性、反讽、仇恨言论等）。数据分三个不相交集：concept split（估计概念方向，400/class）、operating split（辨识局部动力学，200/class）、held-out split（仅用于评估，200/class）。降阶维度 $d=32$（1 概念方向 + 31 Krylov 基），扰动幅度 $\epsilon=0.1$。Jacobian 计算用 forward-mode JVP 或中心差分 fallback。

## 实验关键数据

### 主实验：增益曲线预测精度

| 模型 | 参数量 | 降阶维度 | 平均Spearman↑ | 平均Pearson↑ |
|------|:------:|:---:|:---:|:---:|
| GPT-2 | 117M | 32 | 0.77 | 0.68 |
| GPT-2-medium | 345M | 32 | 0.81 | 0.74 |
| **GPT-2-large** | **774M** | **32** | **0.995** | **0.997** |

### 消融/分析：最小能量干预 vs 启发式

| 干预策略 | 相对能量（LLV-optimal=1.0） | 说明 |
|----------|:---:|------|
| **LLV-optimal** | **1.0** | 代理模型设计的最优 |
| Uniform-all | 2-5x | 所有层均匀注入 |
| Last-layer only | 10-100x | 仅最后层注入 |
| Random single-layer | 10-1000x | 随机挑一层 |

### 关键发现
- **Scaling Law of Identifiability**：在固定降阶维度（32维）下，模型越大，线性代理越准确。GPT-2-large 几乎完美预测所有 10 个任务的层间增益曲线（Spearman 0.99-1.00）。这是一条**模型复杂度增加但局部可解释性也增加**的反直觉 scaling law。
- **最优干预层是任务依赖的**：有些任务在末层增益最高，有些在中间层有宽阔的高增益平台——universal 的"最后一层注入"策略必然次优。
- **Krylov 基 vs 随机基**：系统性提升，特别是在困难任务上，说明 steering 效果集中在低维可达子空间中。
- **控制的直接操作价值**：LLV-optimal 策略在全模型上验证时始终是最低能量或并列最低，比 uniform-all 省 2-5 倍能量。
- **扰动幅度鲁棒性**：在 $\epsilon \in [0.01, 0.5]$ 范围内增益曲线预测一致性保持高水平。
- **降阶维度饱和效应**：从极小维度增加到 32 时精度提升，32 以上几乎饱和——说明 steering 相关动力学确实是紧凑低维的。

## 亮点与洞察
- **"模型越大、局部越线性"是最深刻的发现**。传统认为更大的模型更不可解释，但这篇论文证明局部深度动力学反而更可压缩。直觉上，更大的宽度和表示冗余可能稳定了局部 Jacobian 响应，减少了投影动力学中的估计方差。这个观察如果能推广到其他架构和规模（如 Llama-65B），将深刻改变我们对 LLM 可解释性的理解。
- **控制论视角应用于 LLM** 非常优雅——系统辨识→降阶建模→最优控制设计→全模型验证。这是"模型即系统"思想的范例级应用，展示了跨学科方法（控制论 × 深度学习）的强大潜力。
- **从"逐层暴力搜索"到"预测性系统问题"的范式转变**——不再需要在每一层都试一遍来找最佳干预点，代理模型直接告诉你答案。这对实际部署中的 alignment 调节有直接应用价值。
- **最小能量干预策略**的实用性：比 uniform-all 省 2-5 倍、比 last-layer-only 省 10-100 倍能量，这意味着可以用更小的扰动达到同样的行为修改效果，减少对模型其他能力的副作用。

## 局限与展望
- **只在 GPT-2 家族上验证**（最大 774M），是否推广到 7B/70B 级别的 LLM 未知。如果推广成立则意义更大。
- **上下文冻结假设**限制了适用范围——多轮对话/长上下文中上下文不可冻结时代理模型可能失效。
- **仅考虑单 token 状态**——多 token 交互动力学未被建模，对需要多 token 协同的任务可能不够。
- **概念方向估计依赖标注数据**——需要正/负样本来估计层级概念方向，不是完全无监督的。无标注场景下需要额外探索无监督概念发现的结合可能。

## 相关工作与启发
- **vs Activation Addition (Turner et al.)**: 他们证明线性方向可以控制行为，但不解释扰动如何跨层传播。本文补充了"传播动力学"这一缺失环节，将 steering 从经验操作提升为有预测理论支撑的方法
- **vs Linear Representation Hypothesis (Park et al.)**: 该假说解释为什么概念可以线性表示（静态的表示几何），本文回答的是动态问题——线性扰动如何沿深度演化，两者互补
- **vs Aubry et al.**: 他们发现 Jacobian 奇异方向对齐和线性隐状态轨迹，本文在此基础上做了完整的系统辨识并发现了 scaling law
- **vs Moon (控制论 for interpretability)**: Moon 用可控性/可观测性/Hankel 奇异值分析神经网络，但未辨识降阶代理模型做预测。本文真正闭环：辨识→预测→验证
- 这篇论文可以作为 activation steering 领域的理论基础——从"经验有效"到"有系统理论解释"的跨越

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 控制论视角 + Scaling Law of Identifiability 是全新发现，没有先例
- 实验充分度: ⭐⭐⭐⭐ 10 个任务 + 3 个规模 + 详尽消融（Krylov vs random, ε扫描, 维度扫描），但缺少现代大模型（7B+）验证
- 写作质量: ⭐⭐⭐⭐⭐ 数学严谨，从动机→形式化→预测→验证逻辑一气呵成，图表设计精美
- 价值: ⭐⭐⭐⭐⭐ 对 LLM 可解释性提供了系统理论框架，"操作复杂度下降"的实用价值大，scaling law 发现具有深远理论意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Exploring Gender Bias in Large Language Models: An In-depth Dive into the German Language](../../ACL2025/social_computing/exploring_gender_bias_in_large_language_models_an_in-depth_dive_into_the_german_.md)
- [\[NeurIPS 2025\] Active Slice Discovery in Large Language Models](../../NeurIPS2025/social_computing/active_slice_discovery_in_large_language_models.md)
- [\[ICML 2025\] OR-Bench: An Over-Refusal Benchmark for Large Language Models](../../ICML2025/social_computing/or-bench_an_over-refusal_benchmark_for_large_language_models.md)
- [\[ACL 2026\] Splits! Flexible Sociocultural Linguistic Investigation at Scale](../../ACL2026/social_computing/splits_flexible_sociocultural_linguistic_investigation_at_scale.md)
- [\[NeurIPS 2025\] DeepTraverse: A Depth-First Search Inspired Network for Algorithmic Visual Understanding](../../NeurIPS2025/social_computing/deeptraverse_a_depth-first_search_inspired_network_for_algorithmic_visual_unders.md)

</div>

<!-- RELATED:END -->
