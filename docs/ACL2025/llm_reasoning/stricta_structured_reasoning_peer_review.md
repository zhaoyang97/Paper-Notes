---
title: >-
  [论文解读] STRICTA: Structured Reasoning in Critical Text Assessment for Peer Review and Beyond
description: >-
  [ACL 2025][LLM推理][结构化推理] 提出 STRICTA 框架，将专家文本评估（如论文审稿）建模为基于结构因果模型（SCM）的逐步推理图，收集 40+ 生物医学专家对 22 篇论文的 4000+ 推理步骤数据，揭示先验知识差异是评审分歧的主因、写作风格对终审影响过大，并发现 LLM 在人工监督下可有效辅助结构化评估。
tags:
  - "ACL 2025"
  - "LLM推理"
  - "结构化推理"
  - "同行评审"
  - "因果模型"
  - "文本评估"
  - "人机协作"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_reasoning/stricta_structured_reasoning_peer_review/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_reasoning/stricta_structured_reasoning_peer_review/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# STRICTA: Structured Reasoning in Critical Text Assessment for Peer Review and Beyond

**会议**: ACL 2025  
**arXiv**: [2409.05367](https://arxiv.org/abs/2409.05367)  
**代码**: [https://github.com/UKPLab/acl2025-stricta](https://github.com/UKPLab/acl2025-stricta)  
**领域**: LLM推理  
**关键词**: 结构化推理, 同行评审, 因果模型, 文本评估, 人机协作  
**网页版**: [https://papernotes.org/ACL2025/llm_reasoning/stricta_structured_reasoning_peer_review/](https://papernotes.org/ACL2025/llm_reasoning/stricta_structured_reasoning_peer_review/)  

## 一句话总结
提出 STRICTA 框架，将专家文本评估（如论文审稿）建模为基于结构因果模型（SCM）的逐步推理图，收集 40+ 生物医学专家对 22 篇论文的 4000+ 推理步骤数据，揭示先验知识差异是评审分歧的主因、写作风格对终审影响过大，并发现 LLM 在人工监督下可有效辅助结构化评估。

## 研究背景与动机

**领域现状**：文本质量评估（如同行评审、事实核查、论文打分）是许多专业领域的核心活动。现有工作将其视为黑盒问题——输入文档，直接预测质量分数或生成审稿意见。

**现有痛点**：(a) 专家如何从文档中逐步推理得出最终判断的过程完全不透明；(b) 缺乏形式化模型来描述评估推理过程，阻碍了可解释 AI 辅助评审的发展；(c) 现有自动审稿生成（review generation）只关注最终输出，忽略了决策过程中的细粒度因素。

**核心矛盾**：要实现透明可靠的人-AI 协作评审，必须先理解"专家是如何做出判断的"——但目前既没有形式化框架描述这个推理过程，也没有数据集记录专家的推理步骤。

**本文目标** 形式化专家文本评估的推理过程，构建可分析、可自动化的结构化推理框架。

**切入角度**：借鉴 Pearl 的因果推理理论，将评估过程建模为结构因果模型（SCM），每个推理步骤是因果图中的节点，步骤间的因果关系由有向边表示。

**核心 idea**：用结构因果模型将文本评估的"心理过程"外化为可分析的推理图，使评审决策过程可观测、可比较、可自动化。

## 方法详解

### 整体框架
输入：一篇待评估的文档（如生物医学论文）。输出：最终质量判断 + 完整的推理过程（45个互联步骤的答案）。STRICTA 分三步：设计 SCM 结构 → 用人类数据填充 SCM → 分析和自动化。

### 关键设计

1. **STRICTA 问题形式化（基于 SCM）**:

    - 功能：将文本评估定义为一个 SCM $\mathcal{M} = (U, V, F, P_\mathcal{M})$，其中 $V$ 包含输入节点 $I$（文档文本）、推理组件 $C$（中间步骤）、最终判决 $T$
    - 核心思路：输入是因果图的根节点，最终判决是终端节点，中间推理步骤形成有向无环图。背景变量 $U$ 捕捉评审者的主观性差异（如先验知识、偏好）。每个步骤的结构方程 $v_i = f_i(\text{pa}_i, u_i)$ 描述如何从父节点推导出当前步骤的答案
    - 设计动机：因果模型不仅描述关联关系，还能支持干预（intervention）和反事实（counterfactual）分析——回答"如果改变某个评估标准，最终判断会如何变化？"这类问题。这是纯统计模型无法做到的

2. **工作流设计（论文评审案例）**:

    - 功能：通过专家访谈设计 45 步的评审推理工作流
    - 核心思路：采访 2 位资深生物医学研究者，提炼评审论文时的思维过程。将其结构化为三类步骤：**read**（阅读论文特定部分）、**extract**（从文本中提取关键信息）、**infer**（基于已有信息进行推理判断）。工作流从论文的方法部分开始，经过图表质量评估、结果分析、结论一致性检查等，最终汇聚到论文质量判决
    - 设计动机：固定的推理结构使得跨论文、跨评审者的定量比较成为可能，这与之前为每个实例独立构建推理链的做法（如事实核查中的推理图）形成鲜明对比

3. **数据收集与 SCM 填充**:

    - 功能：组织 40+ 生物医学研究者按工作流评审 22 篇论文，收集 4371 个推理步骤答案
    - 核心思路：每篇论文至少 3 人评审（11 篇有 5 人），在标注时强制按因果图的拓扑序回答问题，确保遵守因果约束。用高斯过程分类器拟合布尔节点的结构方程
    - 设计动机：冗余标注（同一步骤多人回答）用于估计背景噪声/主观性水平。Krippendorff's α = 0.42，与同行评审评分的一致性水平吻合

4. **因果分析**:

    - 功能：通过 ACE（平均因果效应）和反事实分析研究哪些因素影响最终判决
    - 核心思路：对布尔节点 SCM 仿真 200 个样本，计算每个步骤对最终判决的 ACE。反事实分析聚焦负面判决案例，探索"改变图表质量相关步骤能否翻转判决"
    - 设计动机：ACE 衡量的是因果效应而非相关性，能真正揭示评审过程中哪些因素在驱动决策

### 损失函数 / 训练策略
SCM 的结构方程用高斯过程分类器从人类数据拟合。LLM 实验使用 zero-shot prompting，不涉及训练。

## 实验关键数据

### 主实验（因果分析结果）

| 工作流步骤 | ACE（对最终判决的因果效应） |
|-----------|--------------------------|
| 结论与研究问题的一致性 (step33) | **0.37**（最高正面影响） |
| 结论的相关性 (step46) | 0.20 |
| 写作清晰度 (step48) | 0.20 |
| 是否方法论论文 (step4) | 0.02（几乎无影响） |
| 图表选择是否合理 (step19) | -0.01 |

**反事实分析**：25 个负面判决中，60% 可以通过改善"图表与讨论的一致性"(step12) 这一个步骤翻转为正面。

### 消融实验（LLM 辅助结果）

| 模型/设置 | BERT-F1↑ | SummaC↑ | F1 (布尔决策)↑ |
|-----------|----------|---------|----------------|
| 人类基线 | 0.799 | -0.151 | 0.801 |
| GPT-4o (独立推理) | 0.780 | -0.186 | 0.720 |
| GPT-4o (人工监督) | - | - | 提升显著 |
| Llama3 (独立推理) | 0.752 | -0.274 | 0.170 |
| Mixtral (独立推理) | 0.761 | -0.149 | 0.559 |

### 关键发现
- **先验知识是分歧主因**：涉及背景知识的推理步骤（infer-knowledge）答案变异最大，说明不同评审者的经验差异是评审不一致的主要来源
- **写作风格的因果影响出乎意料地大**：ACE=0.20，与结论相关性持平。说明评审者对良好写作有正面偏好，即使科学内容一般
- **LLM 易出现错误传播**：独立推理时 LLM 布尔决策 F1 远低于人类，因为错误会沿因果图传播放大
- **人工监督有效缓解问题**：当人类在每步审核并提供校正输入时，LLM 表现显著提升，验证了 STRICTA 框架中人机协作的价值
- **图表质量是"性价比最高"的改进点**：60% 的负面判决可以通过改善一个图表相关步骤翻转

## 亮点与洞察
- **因果模型用于文本评估是创新性贡献**：不是简单的"把评审分解为多步"，而是用严格的因果框架（SCM）支持干预和反事实分析。这种形式化使得"如果作者改进了图表，论文是否会被接收？"这样的问题有了严格的回答方式
- **固定推理结构 vs 动态推理链**：与 CoT 不同，STRICTA 的推理图是固定的，每个步骤有明确语义，支持跨实例的定量比较。这对于需要一致性和可复现性的评估任务特别有价值
- **可迁移到其他评估场景**：论文评审只是一个实例化，STRICTA 框架同样适用于事实核查、论文打分、医学报告评估等任何需要结构化判断的场景

## 局限与展望
- **工作流设计依赖专家访谈**：目前需要领域专家手工设计推理图，自动因果发现（从评审报告文本中自动提取因果结构）是重要的未来方向
- **仅针对生物医学**：工作流是领域特定的，迁移到其他学科（如计算机科学）需要重新设计
- **布尔决策简化过度**：很多评审步骤实际上是连续的或多值的，简化为布尔值可能丢失细粒度信息
- **LLM 的错误传播问题未完全解决**：虽然人工监督有效，但在完全自动化场景下仍需更好的错误缓解策略

## 相关工作与启发
- **vs 自动审稿生成**（如 GPT-4 写 review）：那些工作直接生成最终审稿意见，STRICTA 关注的是生成过程中的结构化推理，两者互补
- **vs 事实核查推理链**（如 ProgramFC）：事实核查为每个 claim 动态构建验证程序，STRICTA 使用固定推理结构支持跨实例比较。适用场景不同
- **vs Graph-of-Thought**：GoT 也用图结构进行推理，但是动态构建的。STRICTA 的固定图结构可以与 GoT 的自适应策略结合，实现更可靠的长链推理

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将因果模型引入文本评估推理是开创性工作，框架形式化严谨
- 实验充分度: ⭐⭐⭐⭐ 40+ 专家、4000+ 推理步骤的规模化研究，但仅限生物医学领域
- 写作质量: ⭐⭐⭐⭐⭐ 形式化定义清晰，从框架到实证到应用一脉相承
- 价值: ⭐⭐⭐⭐⭐ 为 AI 辅助评审提供了坚实的理论基础和实证支持，开辟了新的研究方向

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Enhancing Chain-of-Thought Reasoning with Critical Representation Fine-tuning](enhancing_chain-of-thought_reasoning_with_critical_representation_fine-tuning.md)
- [\[ICML 2026\] What Really Improves Mathematical Reasoning: Structured Reasoning Signals Beyond Pure Code](../../ICML2026/llm_reasoning/what_really_improves_mathematical_reasoning_structured_reasoning_signals_beyond_.md)
- [\[AAAI 2026\] Text-to-Scene with Large Reasoning Models](../../AAAI2026/llm_reasoning/text-to-scene_with_large_reasoning_models.md)
- [\[ACL 2025\] Beyond the Answer: Advancing Multi-Hop QA with Fine-Grained Graph Reasoning and Evaluation](beyond_the_answer_advancing_multi-hop_qa_with_fine-grained_graph_reasoning_and_e.md)
- [\[NeurIPS 2025\] GPO: Learning from Critical Steps to Improve LLM Reasoning](../../NeurIPS2025/llm_reasoning/gpo_learning_from_critical_steps_to_improve_llm_reasoning.md)

</div>

<!-- RELATED:END -->
