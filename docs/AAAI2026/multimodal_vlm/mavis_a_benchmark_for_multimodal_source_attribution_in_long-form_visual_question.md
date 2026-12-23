---
title: >-
  [论文解读] MAVIS: A Benchmark for Multimodal Source Attribution in Long-form Visual Question Answering
description: >-
  [AAAI 2026][信息检索/RAG][源归因] MAVIS是首个评估多模态源归因系统的benchmark，包含157K视觉QA实例（每个答案带有多模态文档的事实级引用），并提出了信息性、可靠性和流畅性三维度的自动评估指标。 领域现状：源归因（Source Attribution）通过为AI生成的答案附加参考来源…
tags:
  - "AAAI 2026"
  - "信息检索/RAG"
  - "源归因"
  - "多模态RAG"
  - "视觉问答"
  - "引用生成"
  - "可靠性评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/multimodal_vlm/mavis_a_benchmark_for_multimodal_source_attribution_in_long-form_visual_question/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/multimodal_vlm/mavis_a_benchmark_for_multimodal_source_attribution_in_long-form_visual_question/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MAVIS: A Benchmark for Multimodal Source Attribution in Long-form Visual Question Answering

**会议**: AAAI 2026  
**arXiv**: [2511.12142](https://arxiv.org/abs/2511.12142)  
**代码**: 有  
**领域**: 信息检索  
**关键词**: 源归因, 多模态RAG, 视觉问答, 引用生成, 可靠性评估  
**网页版**: [https://papernotes.org/AAAI2026/multimodal_vlm/mavis_a_benchmark_for_multimodal_source_attribution_in_long-form_visual_question/](https://papernotes.org/AAAI2026/multimodal_vlm/mavis_a_benchmark_for_multimodal_source_attribution_in_long-form_visual_question/)  

## 一句话总结
MAVIS是首个评估多模态源归因系统的benchmark，包含157K视觉QA实例（每个答案带有多模态文档的事实级引用），并提出了信息性、可靠性和流畅性三维度的自动评估指标。

## 研究背景与动机

**领域现状**：源归因（Source Attribution）通过为AI生成的答案附加参考来源，帮助用户验证答案可靠性。现有工作主要关注纯文本场景，如WebGPT和ALCE等。

**现有痛点**：（1）现有源归因研究几乎完全忽略了多模态性——真实场景中的证据来源不仅有文本还有图像；（2）LVLMs在使用多模态RAG时，对图像文档的引用可靠性（groundedness）明显弱于文本文档；（3）缺乏针对多模态源归因的标准化benchmark和评估指标。

**核心矛盾**：多模态信息虽然能提升回答的信息量和流畅度，但对图像来源的引用准确性反而更差——多模态设置放大了这一差距。

**本文目标**：构建首个多模态源归因benchmark，提供评估指标和基线分析。

**切入角度**：从用户的视觉问题出发，评估系统能否理解视觉意图、检索多模态证据、并生成带准确引用的长回答。

**核心 idea**：构建大规模多模态VQA数据集，每个答案带有指向多模态文档的事实级引用标注，并设计三维度自动评估指标。

## 方法详解

### 整体框架
MAVIS评估流程：给定视觉问题 → 从多模态文档库中检索相关文本/图像文档 → LVLM生成带引用的长回答 → 从信息性、可靠性和流畅性三个维度评估。

### 关键设计

1. **MAVIS数据集构建**:

    - 功能：提供大规模标注数据用于评估多模态源归因
    - 核心思路：收集157K视觉QA实例，每个答案由人工标注事实级引用——每句话引用哪个文档（文本或图像）。标注采用多轮审核确保质量。数据集涵盖多种视觉问题类型和难度
    - 设计动机：没有标注数据就无法系统评估多模态源归因能力

2. **三维度自动评估指标**:

    - 功能：自动评估源归因系统的输出质量
    - 核心思路：（1）信息性（Informativeness）：回答是否包含与问题相关的足够信息；（2）可靠性（Groundedness）：每个事实声明是否被引用的文档真正支撑；（3）流畅性（Fluency）：回答的语言质量和引用的自然融入程度。三个指标独立计算并验证与人工判断的强相关性
    - 设计动机：单一指标无法全面反映源归因质量——信息多但不可靠是有害的

3. **多模态RAG基线分析**:

    - 功能：提供系统性的基线比较
    - 核心思路：对比单模态和多模态RAG在LVLMs上的效果，分析不同prompting策略的信息性-可靠性trade-off。提出减轻上下文偏差（contextual bias）在解读图像文档时的重要性
    - 设计动机：理解现有方法的能力和不足，指导未来研究方向

### 损失函数 / 训练策略
MAVIS本身是benchmark而非训练方法。基线模型使用标准的LVLM + RAG流程。

## 实验关键数据

### 主实验

| 设置 | 信息性↑ | 可靠性↑ | 流畅性↑ | 说明 |
|------|---------|---------|---------|------|
| 多模态RAG | 最高 | 较低 | 最高 | 信息量大但图像引用弱 |
| 纯文本RAG | 较低 | 较高 | 较低 | 文本引用更可靠 |
| 无RAG | 最低 | - | 中等 | 纯模型知识回答 |

### 消融实验

| 配置 | 信息性 | 可靠性 | 说明 |
|------|--------|--------|------|
| 图像+文本文档 | 最高 | 最低 | 多模态放大差距 |
| 仅文本文档 | 较低 | 较高 | 文本引用更准 |
| 不同prompting | 有trade-off | 有trade-off | 信息性↑则可靠性↓ |

### 关键发现
- 多模态RAG虽然生成更丰富更流畅的回答，但对图像文档的引用可靠性明显弱于文本文档
- 存在信息性和可靠性之间的trade-off——不同prompting策略在两个维度上此消彼长
- 上下文偏差（contextual bias）是图像文档引用不可靠的主要原因——模型倾向于用图像的表层特征而非深层内容

## 亮点与洞察
- **首个多模态源归因benchmark**：填补了该领域的空白，为未来研究提供了标准化评估平台
- **三维度指标设计**：将评估分解为信息性、可靠性和流畅性三个独立维度，比单一质量评分更有诊断价值
- **信息性-可靠性trade-off**：这个发现对RAG系统设计有直接指导意义——需要明确应用场景对两者的优先级

## 局限与展望
- 数据集构建依赖人工标注，规模扩展成本高
- 自动指标虽与人工高度相关，但对复杂推理链的评估仍有不足
- 当前仅评估了少数几种LVLMs，更全面的模型比较有待补充
- 未探索如何通过微调来具体改善图像源归因能力

## 相关工作与启发
- **vs ALCE (文本源归因)**：ALCE只考虑文本文档，MAVIS扩展到多模态文档，难度更大
- **vs WebGPT**：WebGPT让模型自主搜索并引用，MAVIS用RAG框架提供检索文档
- **vs MMQA**：多模态QA数据集但不要求源归因，MAVIS强调每个事实都要有引用

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个多模态源归因benchmark
- 实验充分度: ⭐⭐⭐⭐ 157K样本+多个基线+详细分析
- 写作质量: ⭐⭐⭐⭐ 问题定义和实验分析清晰
- 价值: ⭐⭐⭐⭐⭐ 对可靠AI和多模态的重要贡献
