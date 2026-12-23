---
title: >-
  [论文解读] Unifying Text Semantics and Graph Structures for Temporal Text-attributed Graphs with LLMs
description: >-
  [NeurIPS 2025][图学习][时序文本属性图] 提出 Cross 框架——用 LLM 在策略采样的时间点上动态总结节点邻域的语义演变（Temporal Reasoning Chain），然后通过语义-结构协同编码器双向融合文本语义和图结构时序信息，在时序链接预测上平均 MRR 提升 24.7%，工业数据（微信）上 AUC 提升 3.7%。
tags:
  - "NeurIPS 2025"
  - "图学习"
  - "时序文本属性图"
  - "LLM"
  - "语义-结构协同编码"
  - "链接预测"
  - "Cross框架"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/graph_learning/unifying_text_semantics_and_graph_structures_for_temporal_text-attributed_graphs/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/graph_learning/unifying_text_semantics_and_graph_structures_for_temporal_text-attributed_graphs/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Unifying Text Semantics and Graph Structures for Temporal Text-attributed Graphs with LLMs

**会议**: NeurIPS 2025  
**arXiv**: [2503.14411](https://arxiv.org/abs/2503.14411)  
**代码**: 待确认  
**领域**: 图学习 / NLP  
**关键词**: 时序文本属性图, LLM, 语义-结构协同编码, 链接预测, Cross框架  
**网页版**: [https://papernotes.org/NeurIPS2025/graph_learning/unifying_text_semantics_and_graph_structures_for_temporal_text-attributed_graphs/](https://papernotes.org/NeurIPS2025/graph_learning/unifying_text_semantics_and_graph_structures_for_temporal_text-attributed_graphs/)  

## 一句话总结
提出 Cross 框架——用 LLM 在策略采样的时间点上动态总结节点邻域的语义演变（Temporal Reasoning Chain），然后通过语义-结构协同编码器双向融合文本语义和图结构时序信息，在时序链接预测上平均 MRR 提升 24.7%，工业数据（微信）上 AUC 提升 3.7%。

## 研究背景与动机
**领域现状**：时序图（Temporal Graph）建模是推荐、社交网络、金融风控的核心任务。TGAT、TGN、DyGFormer 等方法用注意力/记忆模块捕获图的结构动态。

**现有痛点**：时序文本属性图（TTAG，如社交帖子/新闻/论文引用网络）中节点有丰富的文本属性，但现有 TGNN 将文本编码为静态嵌入，完全忽略了文本语义随时间的演变——一个用户发帖的话题在不断变化，一篇论文被引用的语境也在变。

**核心矛盾**：图的结构动态和语义动态是耦合的（用户发了新话题→吸引了不同的交互），但现有方法只建模了其中一维。

**本文目标**：让 TGNN 同时利用文本语义的时序演变和图结构的时序动态。

**切入角度**：LLM 天然理解文本语义和时间上下文——用 LLM 在关键时间点总结节点邻域的语义状态，然后与 TGNN 的结构信息双向融合。

**核心 idea**：LLM 提取语义时序链 + TGNN 提取结构时序 + 跨模态混合器融合 = 时序文本图的全面建模。

## 方法详解

### 整体框架
两条并行通路：(1) 语义通路：在策略采样的时间点上用 LLM 生成邻域语义摘要 → Transformer encoder 编码语义时序；(2) 结构通路：标准 TGNN 编码结构动态。跨模态 MLP 混合器融合最终表示。

### 关键设计

1. **时序推理链（Temporal Reasoning Chain）**:

    - 功能：在节点的交互历史中策略采样 $m$ 个时间点 $\hat{t}_1, ..., \hat{t}_m$，每个时间点用 LLM 多轮提示总结该节点邻域的语义状态
    - 采样策略：等间隔 $\lceil n/m \rceil$ 从 $n$ 个交互中选取
    - LLM 输出：$\hat{d}_u(\hat{t})$——节点 $u$ 在时间 $\hat{t}$ 的语义摘要
    - 设计动机：不可能对每个交互都调用 LLM（太贵），策略采样在效率和粒度间取平衡

2. **语义-结构协同编码器**:

    - **语义层**：Transformer encoder 处理 LLM 生成的摘要序列，time2vec 编码时间
    - **结构层**：任意 TGNN（TGAT/TGN/DyGFormer）编码特征——框架对具体 TGNN 架构无关
    - **跨模态混合器**：2 层 MLP 融合最新语义表示和结构表示
    - 最终表示：语义（mean-pooled）+ 结构 + 混合 三者拼接

3. **即插即用设计**:

    - 功能：Cross 可叠加在任意 TGNN 上（TGAT+Cross, TGN+Cross, DyGFormer+Cross）
    - 设计动机：不需要设计新的 TGNN，只需在现有的基础上添加语义通路

### 损失函数 / 训练策略
标准链接预测二元交叉熵损失。LLM 推理是离线预处理步骤。

## 实验关键数据

### 主实验（时序链接预测 MRR %，Transductive）

| 基础模型 | 原始 MRR | +Cross MRR | 提升 |
|----------|---------|-----------|------|
| TGAT | 66.06 | **95.58** | +29.5 |
| TGN | 73.05 | **95.84** | +22.8 |
| DyGFormer | 79.93 | **95.31** | +15.4 |

| 数据集 | 最大提升 | +Cross 后 MRR |
|--------|---------|--------------|
| Enron (email) | +29.52 | 95.58 |
| GDELT (events) | +44.02 | 81.63 |
| 工业 (微信) | **+86.23%** | 86.97 |

### 消融实验

| 配置 | 关键发现 | 说明 |
|------|---------|------|
| Inductive 设置 | 平均 +40.23% | 语义信息对新节点帮助更大 |
| LLM-only (DeepSeek 零/少样本) | 远低于 TGNN | 纯语义不够 |
| 语义通路 only | 低于 Cross | 结构信息仍不可替代 |
| 结构通路 only | = 原始 TGNN | 没有语义损失 |
| 节点分类（工业） | AUC +3.7% | 金融风控任务验证 |
| 推理时间点数 $m$ | 5-10 最优 | 更多收益递减 |

### 关键发现
- 工业数据上 +86.23% 是最震撼的数字——说明真实场景中语义信息极其重要但被浪费
- Cross 在 Inductive 设置上的提升远大于 Transductive——语义信息帮助泛化到新节点
- LLM-only 基线表现差——纯语义不能替代结构信息，两者是互补的

## 亮点与洞察
- **语义-结构解耦再融合**：将两条信息通路解耦后再融合比端到端 jointly training 更有效——因为 LLM 和 TGNN 各自擅长不同类型的信息。
- **工业验证的说服力**：微信金融风控数据上 +3.7% AUC 是真实业务中的显著提升。
- **即插即用的实用性**：不需要更换 TGNN 架构，只需添加语义通路——降低了实际采用的门槛。

## 局限与展望
- LLM 推理在每个节点的多个时间点上都要调用，计算成本高
- 策略采样的粒度由 $m$ 控制，但最优 $m$ 是数据集依赖的
- Prompt engineering 可能对不同领域需要调整
- 假设 LLM 能准确捕获语义动态——对非英语文本可能需要多语言 LLM

## 相关工作与启发
- **vs TGAT/TGN/DyGFormer**：这些只用结构时序，Cross 添加语义时序维度
- **vs TAG 方法（TextSAGE 等）**：TAG 方法用静态文本嵌入，Cross 用 LLM 动态总结
- **vs GraphSAGE + LLM**：GraphSAGE 不处理时序，Cross 通过时间推理链处理语义演变

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ LLM 时序推理链 + TGNN 的组合是时序图建模的新范式
- 实验充分度: ⭐⭐⭐⭐ 4 公开数据集 + 1 工业数据集 + 3 种 TGNN backbone
- 写作质量: ⭐⭐⭐⭐ 双通路架构描述清晰
- 价值: ⭐⭐⭐⭐⭐ 对时序文本图建模有直接实用价值，工业验证增强说服力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Dynamic Bundling with Large Language Models for Zero-Shot Inference on Text-Attributed Graphs](dynamic_bundling_with_large_language_models_for_zero-shot_inference_on_text-attr.md)
- [\[NeurIPS 2025\] SSTAG: Structure-Aware Self-Supervised Learning Method for Text-Attributed Graphs](sstag_structure-aware_self-supervised_learning_method_for_text-attributed_graphs.md)
- [\[NeurIPS 2025\] TAMI: Taming Heterogeneity in Temporal Interactions for Temporal Graph Link Prediction](tami_taming_heterogeneity_in_temporal_interactions_for_temporal_graph_link_predi.md)
- [\[ICML 2026\] ERAlign: Energy-based Representation Alignment of GNNs and LLMs on Text-attributed Graphs](../../ICML2026/graph_learning/eralign_energy-based_representation_alignment_of_gnns_and_llms_on_text-attribute.md)
- [\[NeurIPS 2025\] Unifying and Enhancing Graph Transformers via a Hierarchical Mask Framework](unifying_and_enhancing_graph_transformers_via_a_hierarchical_mask_framework.md)

</div>

<!-- RELATED:END -->
