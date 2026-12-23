---
title: >-
  [论文解读] A Little Depth Goes a Long Way: The Expressive Power of Log-Depth Transformers
description: >-
  [NeurIPS 2025][LLM推理][Transformer] 本文证明了将 Transformer 的深度从常数增长到 Θ(log n) 就能解锁识别正则语言和图连通性这两类固定深度 Transformer 无法表达的问题，且深度扩展比宽度（需超多项式增长）和 CoT 步数（需超对数增长）都更高效。
tags:
  - "NeurIPS 2025"
  - "LLM推理"
  - "Transformer"
  - "表达能力"
  - "正则语言识别"
  - "图连通性"
  - "计算复杂性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/a_little_depth_goes_a_long_way_the_expressive_power_of_logde/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/a_little_depth_goes_a_long_way_the_expressive_power_of_logde/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Little Depth Goes a Long Way: The Expressive Power of Log-Depth Transformers

**会议**: NeurIPS 2025  
**arXiv**: [2503.03961](https://arxiv.org/abs/2503.03961)  
**代码**: 有（camera-ready 版本中提供）  
**领域**: 视频理解  
**关键词**: log-depth transformer, 表达能力, 正则语言识别, 图连通性, 计算复杂性  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/a_little_depth_goes_a_long_way_the_expressive_power_of_logde/](https://papernotes.org/NeurIPS2025/llm_reasoning/a_little_depth_goes_a_long_way_the_expressive_power_of_logde/)  

## 一句话总结

本文证明了将 Transformer 的深度从常数增长到 Θ(log n) 就能解锁识别正则语言和图连通性这两类固定深度 Transformer 无法表达的问题，且深度扩展比宽度（需超多项式增长）和 CoT 步数（需超对数增长）都更高效。

## 背景与动机

近年来一系列理论工作表明，固定深度的 Transformer 在计算能力上被限制在复杂性类 TC⁰ 内，无法精确求解正则语言识别、图连通性等需要顺序推理的基本问题。然而，这些不可能性结果都把深度当做常数——这就留下一个关键问题：如果深度可以随输入长度 n 做极小幅度的增长，Transformer 的表达能力会怎样变化？同时，现有关于 log-depth Transformer 可识别正则语言的工作（如 Liu et al. 2023）依赖非均匀参数和非标准位置编码，无法用一个固定参数的模型处理任意长度输入。本文正是要填补这一理论空白。

## 核心问题

1. **有界上下文问题**：固定深度 d 的 Transformer 能处理多长的输入？能否定量刻画深度与有效上下文长度的关系？  
2. **动态深度问题**：将深度以最小速率（对数级）随输入长度增长，是否足以让 Transformer 求解正则语言和图连通性？与扩展宽度、CoT 步数相比效率如何？

这些问题的重要性在于：它们直接关系到 LLM 在长上下文顺序推理（状态追踪、多步逻辑推理）上的根本能力边界，也为实践中选择模型深度提供理论指导。

## 方法详解

### 整体框架

本文分析的是 **(s, r, t)-universal transformer**（也称 looped transformer）：s 层初始层 + r 层重复层（循环 d(n) = ⌈log n⌉ 次）+ t 层终止层。这是一种参数完全均匀（不随 n 变化）的模型。在此框架下，证明 log-depth 足以求解两个关键问题，同时证明宽度和 CoT 扩展的效率劣势。

关键假设包括：(1) averaging-hard attention（saturated attention）；(2) masked pre-norm（在标准 pre-norm 基础上加学习型掩码向量来选择 residual stream 的特定维度）；(3) O(log n)-bit 精度。

### 关键设计

1. **Lemma 1（整数除法）**：核心技术贡献。证明仅用 7 层固定深度 Transformer 就能对不超过当前位置的整数 a_i 计算 a_i ÷ m 的商和余数。具体思路是：第1层找到 m 的倍数位置并存储商；第2层用 attention 检索最近倍数位置的商得到 ⌊i/m⌋；第3-5层配合计算 i mod m；第6层通过 attend 到位置 a_i 得到 ⌊a_i/m⌋ 和 a_i mod m；第7层清理中间值。这个构造不需要特殊位置编码，直接利用 masked pre-norm 实现，解决了之前工作依赖非标准位置嵌入的问题。

2. **Theorem 1（正则语言识别）**：用 (0, 8, 9)-universal transformer，重复 ⌈log₂|w|⌉ 次即可识别任意正则语言。核心是实现二叉树前缀积——每一"级"用 8 层完成一次倍增合并（利用 Lemma 1 计算当前级别中哪些 token 是"活跃"的），总共 O(log n) 级。模型维度 O(|Q|²)（NFA）或 O(|Q| log|Q|)（DFA），前馈宽度 O(2^{|Q|⁴}) 或 O(2^{|Q|² log²|Q|})。

3. **Theorem 2（图连通性）**：用 (17, 2, 1)-universal transformer，重复 ⌈log₂ n⌉ 次求解 n 顶点图的 s-t 连通性。方法是经典的倍增可达性：在 n² 个邻接矩阵 token 上维护谓词 B_ℓ(i,j)（是否存在长度 ≤ 2^ℓ 的路径），在 n³ 个 padding token 上计算中间谓词 C_ℓ(i,k,j)。每次循环交替更新 C 和 B，⌈log n⌉ 轮后得到完整可达性信息。

4. **Theorem 3 & 4（宽度和 CoT 的劣势）**：

    - 宽度扩展：固定深度 Transformer 即使宽度多项式增长，仍在 TC⁰ 内，要超出 TC⁰ 必须超多项式扩宽——不可行。
    - CoT 扩展：O(log n) 步 CoT 也无法超出 TC⁰，因此对数级 CoT 步数不足以解决正则语言和图连通性，深度扩展严格更强。

### 损失函数 / 训练策略

理论部分无训练。实验中使用标准的 Transformer 在 A₅ 状态追踪任务上训练，采用 **课程学习**：从长度 2 的序列开始，逐步倍增到 1024。每种深度/宽度配置训练多个 seed，取最佳 n*（达到 95% 验证准确率的最大 token 位置）。

## 实验关键数据

| 实验设置 | 自变量 | 因变量 | 拟合结果 | r² |
|---------|--------|--------|---------|-----|
| 固定宽度512，变深度 | 深度 d ∈ {6,9,12,15,18,21,24} | log₂(n*) | d = 4.8 log₂ n* − 15.8 | 0.93 |
| 固定深度6，变宽度 | 宽度 w ∈ {128,256,512,1024} | n* | n* = 7.2 log₂ w − 41.7 | 0.98 |

关键发现：
- 深度与有效上下文长度呈 **对数关系**（验证 Theorem 1）
- 宽度与有效上下文长度呈 **指数关系**（验证 Theorem 3）
- 实验斜率 4.8 层/log-token，介于理论均匀构造的 8 和非均匀构造的 4 之间

### 消融实验要点

- 实验对比了不同深度（6→24）和不同宽度（128→1024）的效果，深度每增加约 4.8 层，有效上下文长度翻倍
- 深度 32 的模型（如 LLaMA 3.1 7B）理论上可识别长度达 10⁷ 的正则语言字符串
- 深度 80 的模型（如 LLaMA 3.1 70B）理论上可处理 44 万 token 的字符串和 21 亿顶点的图

## 亮点

- **Lemma 1（整数除法）**是本文最精巧的技术贡献，7 层实现模运算，完全均匀且不需特殊位置编码，是连接固定深度计算到 log-depth 表达能力的关键桥梁
- 首次证明**单一参数固定的 Transformer**（不随 n 变化）通过 log-depth 循环就能识别任意正则语言——解决了之前工作的两个核心弱点（非均匀参数和非标准架构）
- 深度 vs 宽度 vs CoT 的三方比较非常清晰：O(log n) 深度 > 超对数 CoT > 多项式宽度，为"推理时计算"策略选择提供理论依据
- 理论预测与实验高度吻合（r² > 0.93），且给出了可操作的定量关系

## 局限与展望

- **averaging-hard attention 假设**：实际 softmax attention 是 soft 的，理论构造依赖最大值精确匹配，实际中可能需要更大的 temperature 才能近似
- **O(log n)-bit 精度假设**：虽然比有限精度合理，但实际 float16/bfloat16 可能不满足；论文承认 mixed-precision 模型不够
- **实验只在非循环 Transformer 上做**：核心理论是关于 universal (looped) transformer 的，但实验用的是标准非共享参数模型，没有验证 weight sharing 对学习的影响
- **未考虑学习动态和归纳偏置**：表达能力 ≠ 可学习性，论文没有分析 SGD 能否有效找到理论构造
- **只验证了正则语言识别**：图连通性没有做实验验证
- **P-complete 问题仍不可解**：log-depth 甚至 polylog-depth 都无法解决线性方程组、上下文无关语言识别等问题（除非 NC = P）

## 与相关工作的对比

| 工作 | 核心差异 |
|------|---------|
| **Liu et al. 2023** | 同样用 log-depth + 前缀和识别正则语言，但依赖非均匀参数和非标准架构（无残差、无 layer-norm、特殊位置编码）。本文用完全均匀的标准架构实现，一个模型处理所有长度 |
| **Merrill & Sabharwal 2023** | 证明固定深度 Transformer ⊆ TC⁰。本文在此基础上证明 log-depth 可突破 TC⁰ 的表达限制 |
| **Sanford et al. 2024** | 证明非均匀 log-depth + 任意强 FFN 可解图连通性变体。本文用完全均匀的有限宽度 FFN 即可 |
| **Geiping et al. 2025** | 实证探索 looped transformer 用于推理。本文提供了理论基础 |

## 启发与关联

- 对"深度 vs CoT"的分析启发了一个有趣方向：既然增加层循环次数比增加 CoT 步数理论上更高效，那么在实际 LLM 中，**自适应深度**策略（如根据输入难度动态调整循环次数）可能比纯 CoT 更有潜力
- Lemma 1 的整数除法构造可能对设计**可解释的 attention pattern**有启发——它展示了 attention 如何实现非平凡的算术操作
- 论文的定量关系（深度 d 可处理长度 2^{O(d)} 的输入）为实际选择模型深度提供了理论参考

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次用完全均匀的标准 Transformer 架构证明 log-depth 的表达能力突破，Lemma 1 的整数除法构造非常精巧
- 实验充分度: ⭐⭐⭐ 实验仅限 A₅ 状态追踪任务，图连通性缺乏实验验证，未测试 looped transformer
- 写作质量: ⭐⭐⭐⭐⭐ 理论论文写作范本：问题动机清晰、定理陈述精确、证明思路先给 sketch 再附完整版，Figure 1 的三方比较图非常直观
- 价值: ⭐⭐⭐⭐⭐ 为 Transformer 推理能力的根本限制提供了精确刻画，对模型架构设计和推理时计算策略都有直接指导意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Exact Expressive Power of Transformers with Padding](exact_expressive_power_of_transformers_with_padding.md)
- [\[NeurIPS 2025\] Unlabeled Data Can Provably Enhance In-Context Learning of Transformers](unlabeled_data_can_provably_enhance_in-context_learning_of_transformers.md)
- [\[ICML 2026\] The Expressive Power of Low Precision Softmax Transformers with (Summarized) Chain-of-Thought](../../ICML2026/llm_reasoning/the_expressive_power_of_low_precision_softmax_transformers_with_summarized_chain.md)
- [\[NeurIPS 2025\] Let Me Think! A Long Chain-of-Thought Can Be Worth Exponentially Many Short Ones](let_me_think_a_long_chainofthought_can_be_worth_exponentiall.md)
- [\[NeurIPS 2025\] Transformers Provably Learn Chain-of-Thought Reasoning with Length Generalization](transformers_provably_learn_chain-of-thought_reasoning_with_length_generalizatio.md)

</div>

<!-- RELATED:END -->
