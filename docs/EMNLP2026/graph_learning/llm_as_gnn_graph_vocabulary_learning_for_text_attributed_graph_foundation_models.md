---
title: >-
  [论文解读] LLM as GNN: Graph Vocabulary Learning for Text-Attributed Graph Foundation Models
description: >-
  [EMNLP 2026][图学习][文本属性图] PromptGFM 抛弃传统 GNN-LLM 两阶段分离嵌入架构，在纯文本空间让大语言模型复刻 GNN 邻居采样、聚合更新与对比优化的完整消息传递流程，并通过构建基于自然语言的无 OOV 统一图词表与前缀树约束解码，实现了跨图与跨任务的高性能图基础模型。
tags:
  - "EMNLP 2026"
  - "图学习"
  - "文本属性图"
  - "图基础模型"
  - "提示词图神经网络"
  - "图词表学习"
  - "前缀树约束解码"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/graph_learning/llm_as_gnn_graph_vocabulary_learning_for_text_attributed_graph_foundation_models/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/graph_learning/llm_as_gnn_graph_vocabulary_learning_for_text_attributed_graph_foundation_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LLM as GNN: Graph Vocabulary Learning for Text-Attributed Graph Foundation Models

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.929/)  
**代码**: [https://github.com/agiresearch/PromptGFM](https://github.com/agiresearch/PromptGFM)  
**领域**: 图学习  
**关键词**: 文本属性图, 图基础模型, 提示词图神经网络, 图词表学习, 前缀树约束解码  
**网页版**: [https://papernotes.org/EMNLP2026/graph_learning/llm_as_gnn_graph_vocabulary_learning_for_text_attributed_graph_foundation_models/](https://papernotes.org/EMNLP2026/graph_learning/llm_as_gnn_graph_vocabulary_learning_for_text_attributed_graph_foundation_models/)  

## 一句话总结
PromptGFM 抛弃传统 GNN-LLM 两阶段分离嵌入架构，在纯文本空间让大语言模型复刻 GNN 邻居采样、聚合更新与对比优化的完整消息传递流程，并通过构建基于自然语言的无 OOV 统一图词表与前缀树约束解码，实现了跨图与跨任务的高性能图基础模型。

## 研究背景与动机
文本属性图（TAGs，如学术引用网络、电商协同网络和生物医学图谱）结合了复杂的拓扑关联结构与节点层面的丰富文本信息，是现实世界中最普遍的关系数据载体。为了构建能够跨数据集与多任务泛化的图基础模型（GFMs），学术界主流方案主要分为两类解耦架构：一是「GNN for LLM」，即用 GNN 提炼拓扑嵌入作为软提示注入 LLM；二是「LLM for GNN」，即用 LLM 提取文本特征或生成伪标签来辅助 GNN 训练。然而，这两种范式依赖脆弱的两阶段对齐，无法充分发挥两者的互补潜力，导致图结构与自然语言语义的割裂。

更为严重的瓶颈在于现有方法普遍采用表外词（OOV）Token 来标识图节点。由于各图拓扑独立，为每个节点分配专属 ID 嵌入会导致词表灾难性爆炸；同时，这些专有节点嵌入与大语言模型原生词表的预训练语义空间处于完全正交的特征域，使模型难以直接迁移。这种语义失调不仅彻底锁死了图模型在跨图（跨领域）场景下的零样本迁移能力，也使得在执行生成式链接预测等开放任务时极易产生幻觉，无法生成真实存在的节点。

针对这两大瓶颈，本文的核心切入点是回归纯文本空间：既然自然语言词表具备天然的组合表达性与跨领域通用性，那么是否可以直接用大语言模型在文本空间复刻完整的 GNN 消息传递机制，并将节点映射为由自然语言词元构成的通用词表？**核心 idea：将大语言模型显式作为 GNN（LLM as GNN），在纯文本空间通过提示词分层模拟邻居采样、聚合更新与对比约束，提炼出紧凑的自然语言节点 ID，并基于此统一图词表实现多指令微调与前缀树约束解码。**

## 方法详解

### 整体框架
PromptGFM 的整体流水线分为两大协同模块：**图理解模块（Graph Understanding Module）**与**图推理模块（Graph Inference Module）**。在图理解阶段，模型接收任意领域的文本属性图，逐层通过提示词驱动的大语言模型完成显式的消息传递与表征压缩，将原本冗长的节点文本及多跳邻域关系压缩为紧凑的文本表征；在图推理阶段，所有节点的终层文本表征被直接解构为 LLM 原生词表构成的「自然语言 ID（Language-based ID）」，由此构建通用的全局图词表，并通过任务提示模板将下游图任务统一转为纯文本指令微调，配合前缀树约束解码消除生成幻觉。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：文本属性图<br/>(节点文本属性 + 拓扑边关系)"] --> B["1. 提示词图神经网络：文本空间分层消息传递"]
    B --> C["2. 自然语言图词表构建：无 OOV 紧凑序列映射"]
    C --> D["3. 多指令微调：统一文本到文本图任务学习"]
    D --> E["4. 前缀树约束解码：抑制幻觉的精准候选检索"]
    E --> F["输出：节点分类标签 / 链接预测结果"]
```

### 关键设计

**1. 提示词图神经网络：文本空间分层消息传递**
传统 GNN 依赖向量维度的矩阵运算，而现有 LLM-as-GNN 方法多止步于浅层的文本启发式拼接，缺失了逐层汇聚高阶邻域拓扑的数学内核。为在纯文本空间完整复刻 GNN 工作流，PromptGFM 将第 $l$ 层节点 $v_i$ 的更新显式解构为采样、聚合与对比优化三步：
首先以节点摘要初始化 $X_i^{(0)}$，随后在第 $l$ 层执行邻居采样获得 $\mathcal{N}_i^{(l)}$；接着通过结构化提示词直接驱动 LLM 执行聚合与更新：
$$X_i^{(l)} \leftarrow \text{Prompt}_{\text{agg-update}}(\{X_j^{(l-1)} \mid v_j \in \mathcal{N}_i^{(l)}\}, X_i^{(l-1)})$$
为模拟自监督图学习的对比损失（拉近相连节点、推远非相连节点），提示词中显式嵌入了自然语言形式的对比先验指令（如“相连节点需共享相似语义，反之亦然”）。通过堆叠 $L$ 层迭代调用，LLM 将冗长原始文本（约 400 词元）逐步提纯为高语义密度的紧凑表征 $T_i = X_i^{(L)}$（约 8–10 词元），完成了从结构稀疏到拓扑与语义高度内聚的演进。

**2. 自然语言图词表构建：无 OOV 紧凑序列映射**
针对传统图模型引入 OOV 虚拟 Token 导致的词表爆炸与跨域不兼容问题，本文提出完全基于自然语言构建全局图词表。由于终层文本表征 $T_i$ 已经内化了节点的核心特征及其 $L$ 阶邻域上下文，PromptGFM 直接将其序列化为 LLM 原生分词器可直接解析的词元序列：
$$F : V \to \mathcal{T}, \quad T_i = [t_1^i, t_2^i, \dots, t_{m_i}^i], \quad t_k^i \in \mathcal{X}$$
其中 $\mathcal{X}$ 为原生语言字典。由于语言 ID 完全由通用自然语言构成，每个节点的唯一标识天然与预训练 LLM 的先验潜空间完全对齐。这不仅彻底规避了新图引入新 Token 时的重训成本，还保证了图词表在跨数据集、跨学科领域的强零样本泛化能力。

**3. 多指令微调：统一文本到文本图任务学习**
为打破不同图任务在模型结构上的隔阂，模型将节点分类（NC）与判别式/生成式链接预测（LP）统一重构为端到端的纯文本指令范式。系统构建通用提示模板，将目标节点的语言 ID 及其一跳、两跳邻居的语言 ID 填入模板：
$$\mathcal{T}_{\text{inst}} \leftarrow \text{Prompt}_{\text{template}}(\mathcal{T}, G)$$
以标准自回归极大似然为目标统一微调 Flan-T5 或 Llama3-8B：
$$\mathcal{L} = -\sum_{s=1}^{|Y|} \log \Pr(y_s \mid \mathcal{T}_{\text{inst}}, Y_{<s})$$
这种纯文本接口使得单模型联合训练多个图谱成为可能，并支持灵活引入节点辨别（Node Discrimination, ND）与连边辨别（Link Discrimination, LD）等辅助预训练任务，显著增强模型的泛化表征能力。

**4. 前缀树约束解码：抑制幻觉的精准候选检索**
在生成式链接预测等任务中，纯文本生成极易产生不在真实候选图中的虚假文本（幻觉）。为解决这一问题，PromptGFM 结合离散图词表的特性，利用所有候选节点的语言 ID 序列构建了一棵 Trie 树（Prefix Tree）。在解码生成预测目标节点的语言 ID 时，LLM 在每个自回归生成步骤中被强制限制仅在 Trie 树的合法子节点分支内采样概率。设平均 ID 长度为 $\bar{m}$，该机制将候选搜索复杂度严格限定在 $\mathcal{O}(|V| \times \bar{m})$，既百分之百确保了生成实体必然对应图中存在的合法实体，又保证了推理阶段的线性时间扩展性。

### 一个完整示例
以 Cora 引用网络中题为《Evaluating Neural Network Predictors by Bootstrapping》的论文为例：
1. **Round 0 初始化**：原始数百词的摘要被压缩为聚焦于“利用自助法评估神经网络在纽交所金融时序预测质量与概率分布”的初始摘要文本。
2. **Round 1（一阶聚合）**：系统检索其一跳引用邻居（包含论文《A comparison of some error estimates for neural network models》等），提示词要求模型聚合邻居核心要点。更新后表征吸收了邻居语义，显式融入了“传统误差估计对比”、“数据结构简化清洗”等信息。
3. **Round 2（二阶聚合）**：进一步汇聚二跳邻域，吸收了关于非线性回归中局部误差条（Local Error Bars）的理论支撑，表征被精炼至数个关键概念组合。
4. **Round 3（终层语言 ID）**：最终输出高度凝练的自然语言序列：`"Bootstrap method refines neural forecasts, integrates error bars, enhances accuracy."`。
5. **下游指令推理**：在链接预测模板中，该序列作为中心节点 ID 输入，前缀树从 candidate 集合的所有文献语言 ID 中严格按前缀路径一步步受限解码出相连的目标论文 ID。

## 实验关键数据

### 主实验
在 7 个覆盖计算机科学（Cora、Citeseer、PubMed、Ogbn-arxiv、WikiCS）和电商行为图（Amazon History、Amazon Photo）的公开基准数据集上进行节点分类（NC）准确率对比。PromptGFM 均显著刷新 SOTA。

| 模型 | Cora | Citeseer | PubMed | Ogbn-arxiv | History | Photo | WikiCS |
|---|---|---|---|---|---|---|---|
| GCN | 82.47 | 76.11 | 77.36 | 66.15 | 81.93 | 78.58 | 76.33 |
| GAT | 82.92 | 77.30 | 74.36 | 65.29 | 82.85 | 82.38 | 78.21 |
| GraphSAGE | 83.69 | 73.17 | 83.22 | 68.78 | 82.12 | 80.06 | 79.56 |
| RevGNN | 86.90 | 77.34 | 82.16 | 70.43 | 83.04 | 83.24 | 81.22 |
| LLaGA | 81.25 | 68.80 | 86.54 | 76.05 | 82.55 | 85.34 | 80.74 |
| ENGINE | 91.48 | 78.46 | 90.24 | 76.02 | 82.46 | 83.75 | 81.56 |
| GraphText | 88.23 | 76.64 | 85.19 | 76.80 | 81.47 | 82.26 | 81.49 |
| **PromptGFM (Flan-T5)** | 91.72 | 84.49 | 92.83 | 80.58 | 82.33 | 85.41 | 81.49 |
| **PromptGFM (Llama3-8B)** | **92.42** | **85.32** | **94.65** | **83.78** | **86.72** | **86.61** | **84.66** |
| *p-value* (vs strongest baseline) | 4e-3 | 2.73e-8 | 3.21e-7 | 4.48e-10 | 2.64e-6 | 3.62e-2 | 9.93e-4 |

在判别式链接预测（Accuracy）与生成式链接预测（HR@1）中，PromptGFM 同样展现出压倒性优势：

| 任务与指标 | 方法 | Cora | Citeseer | PubMed |
|---|---|---|---|---|
| **判别式 LP (Acc %)** | GraphSAGE | 85.31 | 87.15 | 83.22 |
| | GraphPrompter | 90.10 | 91.67 | 80.49 |
| | **PromptGFM (Llama3-8B)** | **91.68** | **93.46** | **88.12** |
| **生成式 LP (HR@1 %)** | GraphSAGE | 6.59 | 8.73 | 0.45 |
| | InstructGLM | 6.65 | 7.13 | 0.58 |
| | KGT5-context | 8.03 | 8.41 | 1.17 |
| | **PromptGFM** | **8.21** | **8.90** | **1.21** |

### 消融实验 / 深入分析
为验证两大核心组件的作用，论文在 Cora、Citeseer 与 PubMed 上对比了完整模型与变体的分类准确率：

| 配置 | 说明 | Cora | Citeseer | PubMed |
|---|---|---|---|---|
| **PromptGFM (完整模型)** | 图理解 + 图推理微调 | **91.72** | **84.49** | **90.16** |
| **w/o understanding** | 移除提示词 GNN，仅用中心节点初版摘要序列作为 ID | 78.17 (-13.55) | 71.84 (-12.65) | 74.68 (-15.48) |
| **w/o inference** | 仅图理解，不进行多指令微调（直接零样本 Prompt） | 49.72 (-42.00) | 44.26 (-40.23) | 41.64 (-48.52) |
| **w/o both** | 移除双模块，直接用原始文本 Prompt LLM | 18.54 (-73.18) | 12.16 (-72.33) | 27.64 (-62.52) |

同时，控制邻居实验（Controlled Neighbor Study）证实了图结构的真实拓扑是模型表现的关键：
- **真实邻居（True neighbors）**：Cora 准确率 91.72% / Citeseer 准确率 84.49%。
- **仅中心文本（Central text only）**：Cora 降至 78.17% / Citeseer 降至 74.68%，证明邻域信息极其关键。
- **语义近邻非拓扑节点（Semantic non-neighbors）**：S-BERT 挑选文本最相近但无连边的节点，Cora 为 82.54% / Citeseer 为 75.24%，依然落后近 9 个百分点，证明语义相似不可替代真实图拓扑。
- **保持度数重连邻居（Degree-preserving rewired）**：随机重连破坏拓扑后，Cora 崩塌至 61.13% / Citeseer 跌至 62.48%，甚至显著低于仅用中心文本，证明错误的拓扑先验会严重干扰 LLM 推理。

### 关键发现
- **图理解与指令微调高度互补**：去掉微调导致性能骤降超 40%，表明仅凭通识知识无法处理领域分类；而去掉提示词 GNN 消息传递会导致 12%–15% 的显著降幅，证明在文本空间复刻消息传递有效注入了高阶拓扑信息。
- **深度增加呈现抗过平滑特征**：随着提示词 GNN 深度从 1 增至 3 层，相连节点与非相连节点的余弦相似度 Margin 持续增大（Cora 上从 0.135 升至 0.274），且非相连节点间相似度始终稳定维持在 0.03 左右极低水平，说明文本空间的压缩更新没有像传统稠密 GNN 那样陷入表征趋同的“过平滑”陷阱。
- **跨图迁移具有数据可扩增性**：在域内预训练实验中，以 Ogbn-arxiv 预训练后再迁移到 Citeseer，准确率提升幅度（达 60.34%）显著高于规模较小的 Cora（51.63%），证实大规模图预训练对基础模型泛化至关重要。

## 亮点与洞察
- **将图消息传递范式无损平移至纯文本空间**：打破了图与大语言模型必经向量投影层（Projector）的思维定势，巧妙地用自然语言指令替代加权聚合与对比损失，实现了 GNN 与 LLM 在表征介质上的真正无缝统一。
- **以自然语言 ID 破解 OOV 词表爆炸难题**：将节点序列化为预训练语言词表组合，既承载了多跳拓扑语义，又保证了全局跨图、跨任务通用性，为图基础模型提供了一种天然具备泛化能力的词表基座。
- **前缀树约束解码解决图生成任务的幻觉瓶颈**：利用离散 ID 序列构建前缀约束树，以 $\mathcal{O}(|V| \times \bar{m})$ 的轻量复杂度彻底封死模型胡言乱语生成非法实体的漏洞。

## 局限与展望
- **节点初始化依赖闭源大模型**：目前的图理解流程依赖 GPT-4o mini 调用，全图前置遍历会产生一次性 API 成本，未来需探索高表现开源小模型完成离线离线提纯的可行性。
- **超高密图的大节点提示词截断风险**：对于度数极大（如 $>300$）的超节点，单次提示词邻居拼接仍逼近上下文窗口极限；未来可引入分层邻域归纳（Hierarchical Neighborhood Summarization）进一步优化。
- **动态图处理机制尚处初步阶段**：虽提出针对增量节点与局部邻域的增量更新策略，但在海量高频流式图（Streaming Graphs）场景下的实时性与长期一致性仍有待更系统的大规模验证。

## 相关工作与启发
- **对比 LLaGA 与 GraphPrompter**：LLaGA 与 GraphPrompter 分别通过软提示或映射层将 GNN 向量投射到 LLM 输入端，其两阶段架构割裂且无法避免 OOV ID 灾难；PromptGFM 直接在文本域运作，实现了模型表示的一致性。
- **对比 GFT (Graph Foundation Model with Tree Vocabulary)**：GFT 基于计算树量化构建离散树词表，但跨领域迁移性较弱；PromptGFM 借助人类自然语言作为跨图通用通用词表，具备更开箱即用的跨域迁移潜力。
- **对比 GraphText**：GraphText 虽在文本空间构建句法树，但未实现显式的多层消息传递循环；PromptGFM 的 Prompt-based GNN 则严谨对齐了标准 GNN 的逐层邻居汇聚机制。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出在纯文本空间让 LLM 完整复刻 GNN 消息传递流水线，并构建基于自然语言的无 OOV 图基础模型词表。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 7 个数据集、多领域跨域迁移、跨任务自适应、控制邻居实验与前缀树解码复杂度评测，证据链极具说服力。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，图文对照精炼，数学机制向自然语言指令的映射解释极为透彻。
- 价值: ⭐⭐⭐⭐⭐ 为解决图基础模型中图文本对齐与词表泛化这一根本难题指明了优雅且极具潜力的全新方向。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Robustness in Text-Attributed Graph Learning: Insights, Trade-offs, and New Defenses](../../ICLR2026/graph_learning/robustness_in_text-attributed_graph_learning_insights_trade-offs_and_new_defense.md)
- [\[ICLR 2026\] GDGB: A Benchmark for Generative Dynamic Text-Attributed Graph Learning](../../ICLR2026/graph_learning/gdgb_a_benchmark_for_generative_dynamic_text-attributed_graph_learning.md)

</div>

<!-- RELATED:END -->
