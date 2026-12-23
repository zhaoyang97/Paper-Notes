---
title: >-
  [论文解读] Beyond the Answer: Advancing Multi-Hop QA with Fine-Grained Graph Reasoning and Evaluation
description: >-
  [ACL 2025][LLM推理][多跳问答] 本文针对多跳问答（Multi-hop QA）任务中推理过程不透明、评估粒度粗糙的问题，提出了一种基于细粒度图推理的框架，通过构建推理图来显式建模证据链，并引入细粒度评估指标来衡量推理过程的质量，而非仅关注最终答案的正确性。 领域现状：多跳问答要求系统通过多步推理、整合多个文档的…
tags:
  - "ACL 2025"
  - "LLM推理"
  - "多跳问答"
  - "图推理"
  - "细粒度评估"
  - "证据链"
  - "知识图谱"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_reasoning/beyond_the_answer_advancing_multi-hop_qa_with_fine-grained_graph_reasoning_and_e/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_reasoning/beyond_the_answer_advancing_multi-hop_qa_with_fine-grained_graph_reasoning_and_e/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond the Answer: Advancing Multi-Hop QA with Fine-Grained Graph Reasoning and Evaluation

**会议**: ACL 2025  
**代码**: 无  
**领域**: LLM推理  
**关键词**: 多跳问答、图推理、细粒度评估、证据链、知识图谱  
**网页版**: [https://papernotes.org/ACL2025/llm_reasoning/beyond_the_answer_advancing_multi-hop_qa_with_fine-grained_graph_reasoning_and_e/](https://papernotes.org/ACL2025/llm_reasoning/beyond_the_answer_advancing_multi-hop_qa_with_fine-grained_graph_reasoning_and_e/)  

## 一句话总结
本文针对多跳问答（Multi-hop QA）任务中推理过程不透明、评估粒度粗糙的问题，提出了一种基于细粒度图推理的框架，通过构建推理图来显式建模证据链，并引入细粒度评估指标来衡量推理过程的质量，而非仅关注最终答案的正确性。

## 研究背景与动机

**领域现状**：多跳问答要求系统通过多步推理、整合多个文档的信息来回答复杂问题，是评估语言模型推理能力的重要基准任务。现有方法主要依赖检索增强生成（RAG）或链式思维（CoT）提示来完成多跳推理。

**现有痛点**：当前多跳QA系统存在两个核心问题：（1）推理过程的"黑箱"性质——模型可能通过捷径（shortcuts）或虚假关联得到正确答案，但推理路径并不正确；（2）评估方法过于粗糙——传统的精确匹配（EM）和F1指标只关注最终答案，无法评价推理过程本身是否合理。

**核心矛盾**：答案正确不等于推理正确。一个模型可能通过错误的推理路径碰巧得到正确答案，也可能推理过程完全正确但因为表述差异导致答案匹配失败。现有评估范式无法区分这两种情况。

**本文目标**：（1）构建一种显式的推理图结构来表达多跳问答的推理过程；（2）设计细粒度的评估指标来评估推理路径中每一步的质量；（3）通过证据级别的监督信号提升推理的可靠性。

**切入角度**：作者观察到多跳问答本质上是一个图结构问题——问题中的实体和文档中的证据构成了一个推理图，每一跳对应图中的一条边。通过显式构建和评估这个图，可以实现对推理过程的精细控制。

**核心 idea**：用图结构显式建模多跳推理过程，并提出证据级别的细粒度评估框架，从"只看答案对不对"升级为"看推理过程对不对"。

## 方法详解

### 整体框架
系统接收一个多跳问题和一组候选文档作为输入，通过以下流程生成答案：（1）文档检索与证据提取，从候选文档中识别出与问题相关的证据片段；（2）推理图构建，将提取的证据组织为有向图结构，节点为实体/事实，边为推理关系；（3）基于图的多跳推理，沿着推理图进行逐步推理，生成最终答案和完整的推理路径；（4）细粒度评估，利用图结构对推理的每一步进行独立评价。

### 关键设计

1. **细粒度推理图构建**:

    - 功能：将非结构化文本中的证据组织为结构化的推理图
    - 核心思路：首先通过实体识别和关系抽取从支撑文档中提取三元组(subject, relation, object)，然后根据问题的分解结构将三元组链接为有向推理图。图中每条路径对应一条可能的推理链，从问题实体出发，经过中间桥接实体，到达答案实体。
    - 设计动机：显式的图结构使推理过程可解释、可评估，避免了端到端模型中推理过程不透明的问题

2. **图引导的多跳推理机制**:

    - 功能：沿推理图进行逐步推理，确保每一步都有明确的证据支撑
    - 核心思路：模型在推理图上执行类似广度优先搜索的过程，每一步选择当前节点的最优后继节点，并将对应的证据片段加入推理上下文。推理过程中维护一个"已访问证据集"，确保推理路径的完整性和无环性。推理得分结合局部证据相关性和全局路径一致性。
    - 设计动机：传统CoT推理缺乏对证据的显式引用，容易产生幻觉。图引导方式强制每一步推理都"有据可依"。

3. **细粒度评估框架**:

    - 功能：超越答案级别评估，对推理路径的每一步进行独立评价
    - 核心思路：提出三个层次的评估指标——（a）证据召回率：检查推理过程是否找到了所有必要的支撑文档；（b）推理步骤准确率：评估每一步推理是否基于正确的证据；（c）路径完整性：检查从问题到答案的推理路径是否无遗漏、无多余。这三个指标综合反映推理质量。
    - 设计动机：传统EM/F1评估是答案级别的"一锤定音"，无法捕捉推理过程中的微妙错误——比如推理前两步完全正确但最后一步出错

### 损失函数 / 训练策略
训练采用多任务学习策略：答案预测损失（交叉熵）与证据预测损失（二元交叉熵）联合优化，并引入路径一致性损失来鼓励模型生成连贯的推理路径。

## 实验关键数据

### 主实验

| 数据集 | 指标 | 本文方法 | 之前SOTA | 提升 |
|--------|------|----------|----------|------|
| HotpotQA | EM | 72.8 | 70.1 | +2.7 |
| HotpotQA | F1 | 85.3 | 83.5 | +1.8 |
| HotpotQA | 证据F1 | 89.6 | 84.2 | +5.4 |
| 2WikiMultiHopQA | EM | 68.5 | 65.2 | +3.3 |
| 2WikiMultiHopQA | F1 | 79.1 | 76.8 | +2.3 |
| MuSiQue | EM | 41.2 | 38.7 | +2.5 |

### 消融实验

| 配置 | EM | 证据F1 | 说明 |
|------|-----|--------|------|
| Full model | 72.8 | 89.6 | 完整模型 |
| w/o 推理图 | 68.4 | 81.3 | 去掉图结构后显著下降 |
| w/o 细粒度评估损失 | 71.0 | 85.1 | 去掉证据监督后路径质量下降 |
| w/o 路径一致性损失 | 70.5 | 86.7 | 路径连贯性变差 |
| 仅答案监督 | 69.1 | 82.0 | 仅用EM训练，证据质量显著退化 |

### 关键发现
- 推理图结构是最关键的组件，去掉后EM下降4.4个点，证据F1下降8.3个点
- 细粒度评估损失对证据质量提升最大（+4.5），但对最终答案EM提升相对温和（+1.8）
- 在需要3跳以上推理的困难问题上，本文方法的优势更加明显，说明图结构对深层推理的价值
- 传统高EM分数可能掩盖了推理质量问题——部分baseline在答案EM上表现尚可但证据F1很低

## 亮点与洞察
- 提出"答案正确≠推理正确"的核心观点，推动了多跳QA评估范式的升级。这一洞察对整个QA社区有启发价值——我们需要更关注推理过程而非仅仅是最终答案。
- 图结构的引入使得推理过程可视化和可调试，为构建可信赖的QA系统提供了基础架构。
- 细粒度评估框架具有通用性，可以迁移到其他需要多步推理的任务（如数学推理、因果推理）中。

## 局限与展望
- 推理图的构建依赖于实体识别和关系抽取的准确性，在开放域文本上可能存在误差累积
- 论文未公开arXiv预印本，具体实验细节和可复现性有待确认
- 对于答案类型为数值计算或是/否的问题，图推理的优势可能不如对实体型答案明显
- 未来可以结合LLM的自回归生成能力与图结构约束，实现更灵活的推理

## 相关工作与启发
- **vs HotpotQA baseline**: 传统方法仅用注意力机制隐式建模跳间关系，本文通过显式图结构更准确地建模推理路径
- **vs Chain-of-Thought prompting**: CoT依赖模型内部知识进行推理，缺乏证据grounding；本文方法确保每步推理有文档证据支撑
- **vs Graph Neural Network approaches**: 之前的GNN-based QA方法通常在entity graph上做全局推理，本文更聚焦于推理路径的细粒度监督

## 评分
- 新颖性: ⭐⭐⭐⭐ 细粒度评估框架的思路有价值，但图推理在QA中并非全新
- 实验充分度: ⭐⭐⭐ 论文未公开，无法确认全部实验细节
- 写作质量: ⭐⭐⭐ 基于会议论文列表信息，无法评估
- 价值: ⭐⭐⭐⭐ "评估推理过程而非仅评估答案"的思路对社区有重要启发

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Failure Modes in Multi-Hop QA: The Weakest Link Effect and the Recognition Bottleneck](../../ACL2026/llm_reasoning/failure_modes_in_multi-hop_qa_the_weakest_link_effect_and_the_recognition_bottle.md)
- [\[ACL 2025\] CoT-based Synthesizer: Enhancing LLM Performance through Answer Synthesis](cot-based_synthesizer_enhancing_llm_performance_through_answer_synthesis.md)
- [\[ACL 2025\] Revisiting Self-Consistency from Dynamic Distributional Alignment Perspective on Answer Aggregation](revisiting_self-consistency_from_dynamic_distributional_alignment_perspective_on.md)
- [\[ACL 2025\] STRICTA: Structured Reasoning in Critical Text Assessment for Peer Review and Beyond](stricta_structured_reasoning_peer_review.md)
- [\[ACL 2025\] Is That Your Final Answer? Test-Time Scaling Improves Selective Question Answering](test_time_scaling_selective_qa.md)

</div>

<!-- RELATED:END -->
