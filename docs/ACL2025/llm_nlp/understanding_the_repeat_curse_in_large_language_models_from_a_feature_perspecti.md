---
title: >-
  [论文解读] Understanding the Repeat Curse in Large Language Models from a Feature Perspective
description: >-
  [ACL 2025][LLM 其他][重复生成] 从机制可解释性角度研究 LLM 重复生成问题（Repeat Curse），用 Sparse Autoencoder 提取单语义特征，定位中间层和最终层的"重复特征"，激活它们可诱导重复、关闭它们可缓解重复且不损害模型性能。 领域现状：LLM 在生成任务中经常出现重复内容（to…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "重复生成"
  - "Sparse Autoencoder"
  - "机制可解释性"
  - "特征引导"
  - "去毒"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/understanding_the_repeat_curse_in_large_language_models_from_a_feature_perspecti/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/understanding_the_repeat_curse_in_large_language_models_from_a_feature_perspecti/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Understanding the Repeat Curse in Large Language Models from a Feature Perspective

**会议**: ACL 2025  
**arXiv**: [2504.14218](https://arxiv.org/abs/2504.14218)  
**代码**: [https://github.com/kaustpradalab/repeat-curse-llm](https://github.com/kaustpradalab/repeat-curse-llm)  
**领域**: LLM NLP  
**关键词**: 重复生成, Sparse Autoencoder, 机制可解释性, 特征引导, 去毒  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/understanding_the_repeat_curse_in_large_language_models_from_a_feature_perspecti/](https://papernotes.org/ACL2025/llm_nlp/understanding_the_repeat_curse_in_large_language_models_from_a_feature_perspecti/)  

## 一句话总结
从机制可解释性角度研究 LLM 重复生成问题（Repeat Curse），用 Sparse Autoencoder 提取单语义特征，定位中间层和最终层的"重复特征"，激活它们可诱导重复、关闭它们可缓解重复且不损害模型性能。

## 研究背景与动机

**领域现状**：LLM 在生成任务中经常出现重复内容（token 级别的词重复、段落级别的整段重复），严重影响输出质量和多样性。现有方法如 Nucleus Sampling、重复惩罚等从解码策略层面缓解重复。

**现有痛点**：解码层面的修补措施可能影响模型整体性能，且**没有回答"重复为什么发生"**这一根本问题。少数可解释性工作（如 attention head 分析、FFN 激活分析）仅定位了与重复相关的网络组件，但粒度不够——神经元是多语义的（polysemantic），难以给出清晰解释。

**核心矛盾**：LLM 内部存在导致重复的特定"特征"，但传统神经元分析无法将这些特征分离出来，因为一个神经元可能编码多种语义。

**本文目标** (a) 用单语义特征（monosemantic features）精准定位导致重复的"重复特征"；(b) 通过激活/关闭这些特征来验证其因果作用；(c) 提供无损缓解重复的方法。

**切入角度**：Sparse Autoencoder（SAE）可以将多语义神经元分解为单语义特征。最近 SAE 已被用于识别各种语义特征（如金门大桥特征、生物特征等），作者将其应用于重复特征识别。

**核心 idea**：用 SAE 分解 LLM 中间层/最终层的激活，找到"重复特征"，关闭它们即可缓解重复。

## 方法详解

### 整体框架
提出 "Duplicatus Charm" pipeline，分四步：(1) 构建重复数据集（token 重复 + 段落重复）；(2) 评估和选择重复度量指标（n-gram vs Self-BLEU vs 信息熵）；(3) 通过 logit 分析定位重复层，再通过 SAE 特征激活定位重复特征；(4) 特征引导——激活重复特征诱导重复，关闭重复特征缓解重复。

### 关键设计

1. **重复数据集构建**：

    - 功能：构建包含 token 级和段落级重复的标注数据集，用于评估重复度量
    - 核心思路：从 Orca-Chat 采样 1000 条数据，token 重复通过参数 $(N, M)$ 控制——$N$ 为重复起始位置，$M$ 为重复 token 组长度；段落重复将整段文本重复 5 次。共 5500 样本（4500 token + 1000 段落）
    - 设计动机：现有没有专门的重复评测数据集，需要自建来选择最佳度量指标

2. **度量指标选择**：

    - 功能：在三种指标（n-gram 重复率、Self-BLEU、信息熵）中选出对两种重复场景最敏感的
    - 结果：**1-gram 重复率**和 **1-gram 信息熵**表现最好——在 token 重复场景中区分度高（即使重复从第 140 个 token 开始也能检测到），在段落重复场景中 n-gram 的区分间隔达 0.95。Self-BLEU 区分度低（波动仅 0.1）
    - 最终选择 **1-gram 重复率**作为 Repeat Score (RS)

3. **重复层定位（Layer Localization）**：

    - 功能：找到对重复生成贡献最大的层
    - 核心思路：用 logit lens 方法分解残差流，计算每层对"正确答案=重复 token"vs"错误答案=非重复 token"的 logit 差异贡献。设计 8 个诱导重复的模板（如 "He hit Jack Jack Jack Jack Jack"），计算每层的 logit contribution：$\ell_{\text{contribution}_\ell} = \text{residual}_\ell \cdot \ell_{\text{diff\_direction}}$
    - 发现：**中间层和最终层**对重复贡献最大，三个模型（GPT-2、Gemma-2-2B、Llama-3.1-8B）一致

4. **重复特征定位（Feature Localization）**：

    - 功能：在定位到的层中，用 SAE 提取具体的重复特征
    - 核心思路：使用对应模型的预训练 SAE，对每个特征设置引导系数 $\lambda = 2$（原始激活的 1.5-2 倍），生成文本后计算 Repeat Score。RS $\geq \rho = 0.4$ 的为"重复特征"，否则为"普通特征"
    - SAE 分解公式：$\hat{x} = b_{dec} + \sum_{i=1}^F f_i(x) W_{dec,i}$，特征激活 $f(x) = \text{ReLU}(W_{enc} \cdot x + b_{enc})$
    - 特征引导：$\hat{X} = X + \lambda \cdot W_{dec}[\text{feature\_idx}]$

### 缓解策略
- **关闭重复特征**：将重复特征的激活设为 0，即反向引导 $\lambda = 0$
- 不需要重新训练，推理时即可生效

## 实验关键数据

### 主实验（特征激活/关闭对重复率的影响）

| 模型-层 | 数据集 | 原始 RS | 激活普通特征 | 激活重复特征 | 关闭重复特征 |
|---|---|---|---|---|---|
| GPT2-small L9 | EQ | 0.37 | 0.37 | **0.72** (↑0.35) | **0.19** (↓0.18) |
| GPT2-small L9 | AQ | 0.25 | 0.27 | **0.58** (↑0.33) | **0.23** (↓0.02) |
| Gemma-2-2B | EQ | 0.23 | 0.24 | **0.52** | **0.11** (↓0.12) |
| Llama-3.1-8B | EQ | 0.19 | 0.20 | **0.45** | **0.10** (↓0.09) |

- 激活重复特征使 RS 翻倍甚至更多，而激活普通特征几乎无变化——证实了重复特征的因果作用
- 关闭重复特征可将 RS 降低 30-50%，缓解效果显著

### 消融实验（激活比例的影响）

| 激活比例 | 10% | 20% | 50% | 100% |
|---|---|---|---|---|
| GPT2 L9 激活 RF (EQ) | 0.55 | 0.60 | 0.68 | 0.72 |
| GPT2 L9 关闭 RF (EQ) | 0.33 | 0.32 | 0.21 | 0.19 |

- 激活/关闭比例越大，效果越强，呈单调关系
- 即使只操作 10% 的重复特征也有明显效果

### 关键发现
- **重复特征集中在中间层和最终层**：三种规模的模型（117M/2B/8B）呈现一致模式，说明这是 Transformer 架构的通性
- **关闭重复特征不损害模型性能**：在 AQ 和 NQ 对话任务上，关闭后的输出质量与原始输出相当（通过人工评审确认）
- **重复特征具有可解释性**：利用 SAE 的人类可读性，可以总结重复特征的特点——它们倾向于在已出现 token 的位置产生高激活
- **枚举类问题更易触发重复**：EQ 数据集上的原始 RS 就高于 AQ/NQ，说明需要多样性输出的任务更容易暴露重复问题

## 亮点与洞察
- **SAE 用于诊断生成质量问题是一个新范式**：之前 SAE 主要用于理解模型内部知识（如金门大桥特征），这篇论文首次将其用于定位和修复生成缺陷（重复），方法可以迁移到幻觉、偏见等其他生成问题
- **"Duplicatus Charm"命名巧妙**：灵感来自哈利波特，让论文记忆点很强。pipeline 设计也很系统：先建数据集选指标，再定层定特征，最后验证因果
- **无需重训练的缓解方案**：关闭特征在推理时即可生效，比重复惩罚更有针对性（直接关闭根因），比重训练更高效

## 局限与展望
- **依赖预训练 SAE 的质量**：如果 SAE 没有完整捕获重复相关的特征方向，可能遗漏重要特征
- **阈值 $\rho = 0.4$ 基于人工评估**：不同任务/领域可能需要不同阈值，泛化性待验证
- **仅在三个模型上验证**：GPT2-small（117M）太小，Gemma-2-2B 和 Llama-3.1-8B 是中等规模，更大模型（70B+）的重复特征分布可能不同
- **未分析指令微调/RLHF 对重复特征的影响**：RLHF 后的模型重复问题通常有所缓解，对比 base/chat 模型的重复特征会很有意义
- 改进方向：将方法扩展到幻觉特征识别；结合 activation patching 精确定量每个重复特征的贡献；探索同时关闭重复特征和增强多样性特征

## 相关工作与启发
- **vs 重复惩罚/Nucleus Sampling**：解码层面的方法是"头痛医头"，可能伤害生成质量；本文从根因（重复特征）入手，更精准
- **vs Vaidya et al. (2023) 的 attention head 分析**：他们定位了复制 token 的 attention head，但 head 是粗粒度的；本文用 SAE 特征，粒度更细且单语义
- **vs Hiraoka & Inui (2024) 的重复神经元**：他们分析 FFN 激活找重复神经元，但神经元是多语义的；SAE 特征是单语义的，更易解释和操控
- 这篇论文的 SAE-based 诊断框架可以成为研究 LLM 生成缺陷的通用工具

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次用 SAE 定位重复特征的视角很新，pipeline 设计系统
- 实验充分度: ⭐⭐⭐⭐ 三种模型 + 三种数据集 + 激活/关闭实验 + 度量选择分析，比较全面
- 写作质量: ⭐⭐⭐⭐ 结构清晰，哈利波特命名有趣但学术严谨度略降
- 价值: ⭐⭐⭐⭐ 为理解和解决 LLM 重复问题提供了新工具，SAE 诊断框架有推广潜力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Perspective Transition of Large Language Models for Solving Subjective Tasks](perspective_transition_of_large_language_models_for_solving_subjective_tasks.md)
- [\[ACL 2025\] Evaluating Implicit Bias in Large Language Models by Attacking from a Psychometric Perspective](evaluating_implicit_bias_in_large_language_models_by_attacking_from_a_psychometr.md)
- [\[ACL 2025\] TableLoRA: Low-rank Adaptation on Table Structure Understanding for Large Language Models](table_lora_structure_understanding.md)
- [\[ACL 2025\] ChronoSense: Exploring Temporal Understanding in Large Language Models with Time Intervals of Events](chronosense_exploring_temporal_understanding_in_large_language_models_with_time_.md)
- [\[NeurIPS 2025\] Are Language Models Efficient Reasoners? A Perspective from Logic Programming](../../NeurIPS2025/llm_nlp/are_language_models_efficient_reasoners_a_perspective_from_logic_programming.md)

</div>

<!-- RELATED:END -->
