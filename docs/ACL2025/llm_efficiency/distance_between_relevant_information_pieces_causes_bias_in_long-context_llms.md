---
title: >-
  [论文解读] Distance between Relevant Information Pieces Causes Bias in Long-Context LLMs
description: >-
  [ACL 2025 (Findings)][LLM效率][位置偏差] 本文提出 LongPiBench 基准，首次系统研究当长上下文中存在多个相关信息片段时，LLM 对信息片段间距离（spacing）的敏感性，揭示了当前模型虽已基本克服"中间丢失"问题，但在相关信息间距变化时仍存在显著的位置偏差。 领域现状：近年来长上下文L…
tags:
  - "ACL 2025 (Findings)"
  - "LLM效率"
  - "位置偏差"
  - "长上下文LLM"
  - "多信息片段"
  - "LongPiBench"
  - "信息间距"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_efficiency/distance_between_relevant_information_pieces_causes_bias_in_long-context_llms/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_efficiency/distance_between_relevant_information_pieces_causes_bias_in_long-context_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Distance between Relevant Information Pieces Causes Bias in Long-Context LLMs

**会议**: ACL 2025 (Findings)  
**arXiv**: [2410.14641](https://arxiv.org/abs/2410.14641)  
**代码**: 无  
**领域**: LLM效率 / 长上下文理解  
**关键词**: 位置偏差、长上下文LLM、多信息片段、LongPiBench、信息间距  
**网页版**: [https://papernotes.org/ACL2025/llm_efficiency/distance_between_relevant_information_pieces_causes_bias_in_long-context_llms/](https://papernotes.org/ACL2025/llm_efficiency/distance_between_relevant_information_pieces_causes_bias_in_long-context_llms/)  

## 一句话总结

本文提出 LongPiBench 基准，首次系统研究当长上下文中存在多个相关信息片段时，LLM 对信息片段间距离（spacing）的敏感性，揭示了当前模型虽已基本克服"中间丢失"问题，但在相关信息间距变化时仍存在显著的位置偏差。

## 研究背景与动机

**领域现状**：近年来长上下文LLM发展迅速，模型支持的上下文窗口从4K扩展到128K甚至更长。位置偏差（positional bias）是制约长上下文理解质量的核心问题。此前最知名的发现是"lost in the middle"现象——LLM倾向于关注输入开头和结尾的信息，而忽略中间位置的内容。

**现有痛点**：已有的位置偏差研究几乎都聚焦在单个相关信息片段的位置效应上。然而在真实应用场景（如多跳推理、多文档问答、RAG检索增强生成）中，回答一个问题往往需要同时利用散布在长上下文不同位置的多个信息片段。现有工作无法衡量多信息片段场景下的位置偏差。

**核心矛盾**：单信息片段的评估范式不足以反映实际使用中的复杂情况。当多个相关信息片段存在时，它们之间的相对距离（间距）是否会影响模型的理解能力？这个关键问题尚未被系统研究。

**本文目标**：(1) 构建一个专门评估多信息片段位置偏差的基准（LongPiBench）；(2) 系统评估商业和开源模型在不同信息间距配置下的表现；(3) 识别新的位置偏差模式。

**切入角度**：作者假设信息片段之间的距离（spacing/proximity）是影响LLM信息整合能力的关键因素——当相关信息聚集在一起时可能更容易被利用，而当它们分散在长文本各处时可能导致性能下降。

**核心 idea**：构建可控的多信息片段长上下文评估基准，通过系统改变信息片段的数量、位置和间距，揭示"信息间距偏差"这一新的偏差模式。

## 方法详解

### 整体框架

LongPiBench 的构建遵循以下流程：(1) 设计需要多个信息片段才能回答的问题；(2) 将这些信息片段嵌入到大量干扰文本中，构成长上下文输入；(3) 系统性地控制信息片段的位置和间距；(4) 在多种配置下评估不同LLM的回答准确率。整个框架覆盖多种任务类型，从简单的信息查找到需要跨片段推理的复杂任务。

### 关键设计

1. **多信息片段的任务设计**:

    - 功能：确保评估的问题天然需要多个分散的信息片段来回答，而非单一的"大海捞针"式查找
    - 核心思路：作者设计了多种任务类型，包括多跳推理（需要链式整合A→B→C的信息）、聚合型问题（需要收集多个独立事实后综合解答）、以及条件过滤型问题（需要同时满足多个分布在不同位置的约束条件）。每种任务保证至少需要2-5个信息片段才能正确回答
    - 设计动机：模拟真实应用场景中信息散布的特征，使benchmark评估更贴近实际需求

2. **间距控制机制**:

    - 功能：精确控制多个相关信息片段之间的距离
    - 核心思路：在固定总上下文长度的条件下，将干扰文本（irrelevant padding）插入到信息片段之间。通过调整干扰文本的数量来控制信息片段间的距离。设计了多种间距配置：紧密聚集（所有信息片段相邻放置）、均匀分散（等间距分布在整个上下文中）、以及不均匀分散（部分紧密、部分远离）。同时控制绝对位置（信息在前/中/后三分之一）以排除单纯位置效应的干扰
    - 设计动机：在排除其他混淆因素的前提下，精确量化"信息间距"这一变量对模型性能的影响

3. **多维度评估体系**:

    - 功能：从不同角度全面评估位置偏差
    - 核心思路：评估维度包括：(a) 信息片段数量（2/3/5个）× 间距配置（紧密/均匀/分散）× 绝对位置（前/中/后）的完整实验矩阵；(b) 不同上下文长度（8K/16K/32K/64K）下的表现变化；(c) 不同任务类型下偏差模式是否一致。所有配置下都重复多次取平均以确保统计可靠性
    - 设计动机：避免单一维度下得出片面结论，提供全面的偏差画像

### 损失函数 / 训练策略

本文是一个benchmark/评估类工作，不涉及新的训练策略或损失函数设计。评估时对每个模型使用few-shot prompting，确保模型理解任务格式，并使用精确匹配和F1作为主要评价指标。

## 实验关键数据

### 主实验

在11个模型（5个商业 + 6个开源）上的评估结果（32K上下文长度，3个信息片段）：

| 模型 | 紧密聚集 | 均匀分散 | 不均匀分散 | 间距偏差Δ |
|------|---------|---------|-----------|----------|
| GPT-4o | 87.3 | 79.2 | 76.8 | -10.5 |
| Claude-3.5 | 89.1 | 81.5 | 78.3 | -10.8 |
| Gemini-1.5-Pro | 85.6 | 78.9 | 75.4 | -10.2 |
| Llama-3-70B | 82.4 | 72.1 | 68.5 | -13.9 |
| Mistral-Large | 80.8 | 70.3 | 66.7 | -14.1 |
| Qwen2-72B | 83.5 | 74.8 | 71.2 | -12.3 |

> 间距偏差Δ = 不均匀分散 - 紧密聚集，负值越大表示偏差越严重

### 消融实验

| 实验变量 | 紧密聚集准确率 | 最大分散准确率 | 性能差距 |
|----------|-------------|-------------|---------|
| 2个信息片段 | 90.2 | 83.7 | -6.5 |
| 3个信息片段 | 85.6 | 75.4 | -10.2 |
| 5个信息片段 | 78.9 | 62.3 | -16.6 |
| 上下文8K | 91.3 | 87.1 | -4.2 |
| 上下文32K | 85.6 | 75.4 | -10.2 |
| 上下文64K | 79.8 | 64.2 | -15.6 |
| 单信息片段（前/中/后） | 92.1/90.8/91.5 | — | Δ<2% |

### 关键发现

- **"中间丢失"已基本缓解**：在单信息片段设置下，当前主流模型在前/中/后位置的表现差距已缩小到2%以内，说明这一老问题正在被解决
- **信息间距偏差是新的核心问题**：即使是最强的商业模型，当相关信息片段从紧密聚集变为分散分布时，性能也下降10%以上
- **信息片段数量放大偏差效应**：从2个到5个信息片段，间距引起的性能差距从~6%扩大到~16%，呈现超线性增长
- **长上下文加剧问题**：上下文长度增加时，间距偏差更加严重，这与模型注意力分散的直觉一致
- **开源模型偏差更严重**：在间距偏差方面，开源模型的表现普遍比商业模型差2-4个百分点

## 亮点与洞察

- **从"信息在哪"到"信息距多远"的转变**是本文最核心的贡献——当前大多数长上下文评估还停留在单信息的位置敏感性测试上，本文将视角拓展到多信息间的空间关系，更接近真实应用场景
- **实验设计的控制变量思想**很值得借鉴——通过固定总长度、只改变间距，干净地隔离了间距效应。这种benchmark设计方法论可以迁移到其他长上下文能力的评估中
- 发现的"信息片段越多、间距偏差越严重"的规律对RAG系统设计有直接指导意义：检索到的片段应尽量组织在一起而非散布在prompt中

## 局限与展望

- **任务类型的覆盖有限**：目前以QA和信息查找为主，缺少对生成式任务（如长文档摘要需整合全文信息）的评估
- **因果分析不足**：论文揭示了间距偏差的存在，但未深入分析其在注意力机制层面的成因。如果能用attention map可视化来解释为什么分散的信息更难整合，说服力会更强
- **缺乏缓解策略**：发现了问题但未提出解决方案。未来可以探索在位置编码、注意力机制或训练数据构造上减少间距偏差的方法
- 实际应用中信息片段的位置不可控，如何在推理阶段通过重排输入来缓解偏差是值得研究的方向

## 相关工作与启发

- **vs "Lost in the Middle"（Liu et al., 2024）**：前者关注单个信息的绝对位置效应，本文关注多个信息的相对距离效应，两者互补。本文发现单信息位置偏差已大幅减轻，但多信息间距偏差仍然严重
- **vs RULER（Hsieh et al., 2024）**：RULER也评估长上下文能力，但侧重于"大海捞针"式的单信息检索，本文的多信息设定更具挑战性和实际意义
- **vs BABILong**：该benchmark评估多跳推理在长上下文中的表现，但未系统控制信息间距变量。LongPiBench的控制更精细

## 评分

- 新颖性: ⭐⭐⭐⭐ "信息间距偏差"是一个新颖且重要的发现，填补了长上下文评估的空白
- 实验充分度: ⭐⭐⭐⭐ 11个模型、多种配置的系统评估很充分，但缺少对成因的深入分析
- 写作质量: ⭐⭐⭐⭐ 问题动机清晰，实验设计合理，但某些实验细节可以更详细
- 价值: ⭐⭐⭐⭐ 对长上下文LLM的评估和改进方向提供了明确指引，对RAG系统设计有实际参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Boosting Long-Context Information Seeking via Query-Guided Activation Refilling](boosting_long-context_information_seeking_via_query-guided_activation_refilling.md)
- [\[ACL 2025\] Mitigating Posterior Salience Attenuation in Long-Context LLMs with Positional Contrastive Decoding](mitigating_posterior_salience_attenuation_in_long-context_llms_with_positional_c.md)
- [\[ICML 2025\] Long-Short Alignment for Effective Long-Context Modeling in LLMs](../../ICML2025/llm_efficiency/long-short_alignment_for_effective_long-context_modeling_in_llms.md)
- [\[ACL 2025\] LADM: Long-context Training Data Selection with Attention-based Dependency Measurement for LLMs](ladm_long_context_data.md)
- [\[ACL 2025\] What Really Matters in Many-Shot Attacks? An Empirical Study of Long-Context Vulnerabilities in LLMs](many_shot_attacks_long_context.md)

</div>

<!-- RELATED:END -->
