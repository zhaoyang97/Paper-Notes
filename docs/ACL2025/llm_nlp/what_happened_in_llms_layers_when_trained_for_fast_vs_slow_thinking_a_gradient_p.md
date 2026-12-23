---
title: >-
  [论文解读] What Happened in LLM Layers when Trained for Fast vs. Slow Thinking: A Gradient Perspective
description: >-
  [ACL 2025][LLM 其他][梯度分析] 本文从梯度的视角系统地研究了 LLM 各层在训练快思考（无/简短 CoT）vs 慢思考（详细 CoT）数据时的行为差异，发现慢思考训练导致梯度在各层间更均匀稳定，而快思考导致更大的梯度和更剧烈的层间波动，且慢思考的梯度模式能区分正确与不相关的推理路径。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "梯度分析"
  - "快思考与慢思考"
  - "逐层分析"
  - "Chain-of-Thought"
  - "LLM训练动态"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/what_happened_in_llms_layers_when_trained_for_fast_vs_slow_thinking_a_gradient_p/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/what_happened_in_llms_layers_when_trained_for_fast_vs_slow_thinking_a_gradient_p/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# What Happened in LLM Layers when Trained for Fast vs. Slow Thinking: A Gradient Perspective

**会议**: ACL 2025  
**arXiv**: [2410.23743](https://arxiv.org/abs/2410.23743)  
**代码**: [https://github.com/MingLiiii/Layer_Gradient](https://github.com/MingLiiii/Layer_Gradient)  
**领域**: LLM NLP / 可解释性  
**关键词**: 梯度分析, 快思考与慢思考, 逐层分析, Chain-of-Thought, LLM训练动态  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/what_happened_in_llms_layers_when_trained_for_fast_vs_slow_thinking_a_gradient_p/](https://papernotes.org/ACL2025/llm_nlp/what_happened_in_llms_layers_when_trained_for_fast_vs_slow_thinking_a_gradient_p/)  

## 一句话总结

本文从梯度的视角系统地研究了 LLM 各层在训练快思考（无/简短 CoT）vs 慢思考（详细 CoT）数据时的行为差异，发现慢思考训练导致梯度在各层间更均匀稳定，而快思考导致更大的梯度和更剧烈的层间波动，且慢思考的梯度模式能区分正确与不相关的推理路径。

## 研究背景与动机

**领域现状**：LLM 的可解释性研究蓬勃发展，包括注意力可视化、probing 方法、层剪枝分析等。同时，基于 Chain-of-Thought (CoT) 的慢思考训练方法在推理任务上取得了巨大成功，如 DeepSeek-R1、o1 等模型展示了详细推理路径的强大效果。

**现有痛点**：虽然现有研究已经说明了不同层如何捕获不同类型的信息，但对训练过程中层级梯度的直接分析仍然不足——这些梯度直接反映了 LLM 如何感知训练数据并与之对齐。特别是，为什么慢思考（详细 CoT）比快思考（无 CoT）效果更好的内在机制仍不清楚。

**核心矛盾**：我们知道 CoT 训练有效，但不知道它在 LLM 内部"做了什么"。具体来说：(1) 不同层在学习快/慢思考数据时有什么不同的训练动态？(2) 梯度模式能否反映响应的正确性？(3) 推理任务上的发现是否能推广到知识学习任务？

**本文目标** 通过直接分析 LLM 各层的梯度特性，揭示快思考 vs 慢思考训练在模型内部引起的不同动态，为理解 CoT 训练的有效性提供新视角。

**切入角度**：作者使用奇异值分解（SVD）来表征每层梯度矩阵的特性，用核范数（nuclear norm）作为梯度强度的度量，并设计了层间平均绝对差（MAD）和层间相对差异（RD）等指标来量化梯度的稳定性和区分度。

**核心 idea**：通过 SVD 核范数分析层级梯度，揭示慢思考训练使梯度更均匀稳定、能区分正确/不相关推理路径，而这些效果不能通过简单增加响应长度来复现。

## 方法详解

### 整体框架

本文是一项分析性研究而非提出新方法。研究框架为：(1) 在 10 个 LLM（5 个 base + 5 个 instruct 版本）上，(2) 使用 13 个数据集（数学、常识推理、维基知识三类），(3) 比较不同条件下（快/慢思考、正确/不相关响应、不同响应长度）的逐层梯度行为。每类任务随机采样 500 个样本，计算 Q/K/V/O 四类投影层的梯度矩阵。

### 关键设计

1. **梯度表征方法——SVD 核范数**:

    - 功能：将高维梯度矩阵压缩为标量度量，便于比较
    - 核心思路：对每层的梯度矩阵 $G_{X,i} \in \mathbb{R}^{m \times n}$（$X \in \{Q,K,V,O\}$，$i$ 为层号）做 SVD 分解 $G_{X,i} = U\Sigma V^T$，然后计算核范数 $s_{X,i} = \|G_{X,i}\|_* = \sum_{j=1}^{\min\{m,n\}} |\sigma_j|$。核范数既反映梯度幅度，也反映频谱集中度，是矩阵秩的凸上界
    - 设计动机：直接分析完整梯度矩阵不可行（参数量巨大），核范数提供了一个既有理论基础又有实际可操作性的度量

2. **层间梯度差异度量——MAD 指标**:

    - 功能：量化梯度在不同层之间的波动程度
    - 核心思路：对核范数曲线 $s_X$ 计算相邻层之间的平均绝对差异 $\text{MAD}_{s_X} = \frac{1}{N-1}\sum_{i=1}^{N-1}|s_{X,i+1} - s_{X,i}|$。MAD 聚焦于逐层变化而非整体趋势，能有效检测梯度的局部波动
    - 设计动机：使用标准差等全局统计量会模糊局部波动信息，MAD 更适合捕捉层间的训练不稳定性

3. **梯度差异区分度量——RD 指标**:

    - 功能：比较不同训练条件下（如正确 vs 不相关响应）同一层的梯度差异
    - 核心思路：对同一层 $i$ 和投影 $X$，计算相对差异 $\text{RD}_{X,i} = \frac{s_{X,i}^{(2)} - s_{X,i}^{(1)}}{s_{X,i}^{(1)}}$，其中 $s^{(1)}$ 为参考值。可用于判断特定层是否对正确/不相关响应更加敏感
    - 设计动机：绝对差异受梯度整体规模影响过大，相对差异更适合跨层比较

### 损失函数 / 训练策略

本文不涉及模型训练。分析时使用标准指令调优的交叉熵损失 $L_\theta = \frac{1}{l}\sum_{j=1}^{l} -\log p_\theta(res_j|ins, res_{<j})$ 计算梯度，但只计算和分析梯度而不实际更新参数。

## 实验关键数据

### 主实验

快思考 vs 慢思考的 MAD 对比（Qwen2-1.5B 模型，AQuA 数据集）：

| 设置 | $s_Q$ MAD | $s_K$ MAD | $s_V$ MAD | $s_O$ MAD |
|------|-----------|-----------|-----------|-----------|
| None CoT (快思考) | 4.42 | 7.06 | 17.32 | 12.91 |
| Simplified CoT | 0.69 | 0.81 | 2.36 | 1.97 |
| Detailed CoT (慢思考) | **0.28** | **0.27** | **0.64** | **0.64** |

MAD 从无 CoT 到详细 CoT 下降了一个数量级以上，说明慢思考显著平滑了层间梯度。

### 消融实验

| 配置 | 关键指标 | 说明 |
|------|---------|------|
| Detailed CoT 正确 vs 不相关 | RD avg ~0.81 (AQuA) | 梯度可区分正确/不相关响应 |
| None CoT 正确 vs 不相关 | RD < 0.01 | 无 CoT 无法区分 |
| 知识任务短/中/长响应 | MAD 无显著变化 | 增加长度 ≠ 慢思考 |
| 知识任务正确 vs 不相关 | 几乎相同的梯度曲线 | 知识任务上无法区分 |

### 关键发现

1. **慢思考使梯度更稳定**：Detailed CoT 训练导致各层梯度核范数相似，MAD 极低；而 None CoT 导致早期层梯度更大，层间差异剧烈。这暗示慢思考与预训练数据的对齐更好，训练更稳定

2. **慢思考的梯度能区分正确与不相关的推理路径**：在 Detailed CoT 设置下，不相关推理路径导致更大的梯度（模型需要更多"努力"来适应与内部知识冲突的数据）。但在无 CoT 设置下，正确和不相关响应的梯度几乎完全相同——模型无法仅凭答案建立问题到答案的映射

3. **指令微调不提升区分能力**：Instruct 模型在区分正确/不相关推理路径上并不比 Base 模型更好，但在学习 Simplified CoT 时需要更大梯度

4. **知识任务不适用**：在维基知识学习任务上，增加响应长度不影响梯度模式（不等于慢思考），且模型无论 base 还是 instruct 都无法通过梯度区分正确和不相关知识

5. **早期层更敏感**：RD 指标显示，在详细 CoT 下，梯度差异最大的层集中在前几层（Layer 0-4），暗示早期层可能与模型感知推理路径质量的能力相关

## 亮点与洞察

- 提供了一个全新的视角来理解 CoT 训练的有效性：不是因为更长的响应，而是因为详细推理步骤使得相邻概念更频繁共现，与预训练数据更好对齐，导致更小更稳定的梯度
- "增加长度 ≠ 慢思考"是一个重要的否定结果。在知识任务上，仅增加响应长度不改变梯度模式，证明 CoT 的效果来自于推理结构而非长度
- 早期层对不相关推理路径更敏感的发现，可能为层级训练策略（如为不同层分配不同学习率）提供依据
- 开源了所有梯度统计数据（耗费数千 GPU 小时计算），对社区有很大贡献价值

## 局限与展望

- 分析方法仅聚焦于梯度强度（核范数），未考虑梯度方向、有效秩等更丰富的度量
- 受页面限制，仅展示了 Qwen2-1.5B 的主要结果，虽然其他模型结果在附录中但可能不够详尽
- 所有发现均为相关性分析，未做因果干预实验来验证（如：人为调整特定层梯度是否改变训练效果）
- 不同模型的梯度模式存在差异（gemma2 有双峰、Qwen2 单峰、Llama3 无明显峰），但未深入分析原因
- 实际应用（如利用梯度模式指导训练策略）仅作为展望提出，缺乏实验验证

## 相关工作与启发

- Prystawski et al. (2023) 的理论支撑了作者的发现：CoT 推理在训练数据局部结构化时有效，即相邻推理步骤的概念共现频率高，与预训练分布更对齐
- 与 LoRA 相关分析（Biderman et al., 2024）和层级 LoRA 策略（Gao et al., 2024）有联系：如果不同层梯度模式不同，那么不同层可能需要不同的低秩适应配置
- 启发：梯度分析可能成为评估训练数据质量和模型-数据兼容性的工具，无需实际训练即可评估

## 评分

- 新颖性：8/10 — 首次系统地从层级梯度视角分析快/慢思考训练差异
- 技术深度：7/10 — 方法论（SVD、核范数）虽然不新但应用场景新颖
- 实验充分性：8/10 — 10 个模型、13 个数据集、多种条件对比，覆盖面广
- 写作质量：7/10 — 结构清晰，但受篇幅限制主文中呈现的结果有限
- 实用价值：7/10 — 分析洞察有价值，但直接应用方案待验证

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] When to Speak, When to Abstain: Contrastive Decoding with Abstention](when_to_speak_when_to_abstain.md)
- [\[ACL 2025\] What Makes a Good Natural Language Prompt?](good_natural_language_prompt.md)
- [\[NeurIPS 2025\] Composing Linear Layers from Irreducibles](../../NeurIPS2025/llm_nlp/composing_linear_layers_from_irreducibles.md)
- [\[ACL 2025\] LazyReview: A Dataset for Uncovering Lazy Thinking in NLP Peer Reviews](lazyreview_peer_review.md)
- [\[ACL 2025\] GORP: Continual Gradient Low-Rank Projection Fine-Tuning for LLMs](gorp_continual_gradient_projection.md)

</div>

<!-- RELATED:END -->
