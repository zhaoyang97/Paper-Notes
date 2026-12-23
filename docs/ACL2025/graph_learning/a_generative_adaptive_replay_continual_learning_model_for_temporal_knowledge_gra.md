---
title: >-
  [论文解读] A Generative Adaptive Replay Continual Learning Model for Temporal Knowledge Graph Reasoning
description: >-
  [ACL 2025][图学习][时序知识图谱推理] 本文提出深度生成自适应重放（DGAR）方法，利用预训练扩散模型生成历史实体分布表示、通过增强历史分布与当前分布的共同特征来缓解分布冲突，并设计逐层自适应重放机制整合历史与当前知识，在时序知识图谱推理的持续学习场景中显著缓解了灾难性遗忘问题。 领域现状：时序知识图谱（TKG）…
tags:
  - "ACL 2025"
  - "图学习"
  - "时序知识图谱推理"
  - "持续学习"
  - "灾难性遗忘"
  - "扩散模型"
  - "自适应重放"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/graph_learning/a_generative_adaptive_replay_continual_learning_model_for_temporal_knowledge_gra/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/graph_learning/a_generative_adaptive_replay_continual_learning_model_for_temporal_knowledge_gra/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Generative Adaptive Replay Continual Learning Model for Temporal Knowledge Graph Reasoning

**会议**: ACL 2025  
**arXiv**: [2506.04083](https://arxiv.org/abs/2506.04083)  
**代码**: 无  
**领域**: 图学习 / 知识图谱  
**关键词**: 时序知识图谱推理, 持续学习, 灾难性遗忘, 扩散模型, 自适应重放  
**网页版**: [https://papernotes.org/ACL2025/graph_learning/a_generative_adaptive_replay_continual_learning_model_for_temporal_knowledge_gra/](https://papernotes.org/ACL2025/graph_learning/a_generative_adaptive_replay_continual_learning_model_for_temporal_knowledge_gra/)  

## 一句话总结

本文提出深度生成自适应重放（DGAR）方法，利用预训练扩散模型生成历史实体分布表示、通过增强历史分布与当前分布的共同特征来缓解分布冲突，并设计逐层自适应重放机制整合历史与当前知识，在时序知识图谱推理的持续学习场景中显著缓解了灾难性遗忘问题。

## 研究背景与动机

**领域现状**：时序知识图谱（TKG）通过为三元组关联时间戳来扩展传统知识图谱，为事件预测、金融预测、以及大语言模型推理等下游应用提供动态的时间敏感知识。时序知识图谱推理（TKGR）利用历史知识推断缺失的时序事实。在实际场景中，TKG 持续更新——不断出现新的实体、关系和事实。早期方法在新数据到来时需要完整重训练，计算代价极高。持续学习（CL）通过只在新数据上微调模型来降低成本，但面临灾难性遗忘问题。

**现有痛点**：当前基于 CL 的 TKGR 方法存在两个关键局限：（1）这些方法通常片面地重组和重放单个历史事实（如基于频率或聚类），忽略了正确理解历史事实语义所必需的历史上下文信息；（2）它们通过简单重放历史事实来保留历史知识，但忽视了历史数据分布与新数据分布之间可能存在的冲突——随着时间推移，同一实体会与不同邻居产生关联，导致其在不同时间点的语义表征分布产生差异。

**核心矛盾**：历史知识保留与新知识学习之间存在根本性张力。简单重放历史数据不仅无法保证语义完整性（因为脱离了上下文），还可能因分布冲突而适得其反——强行让模型同时拟合差异较大的历史和当前分布会导致表征混乱。

**本文目标**：（1）设计能保留完整历史上下文语义的重放策略；（2）解决历史分布与当前分布之间的冲突问题。

**切入角度**：与其重放离散的历史事实，不如生成历史实体的分布表示。利用扩散模型的强大生成能力，基于历史上下文提示（而非单个事实）来生成兼顾历史语义和当前兼容性的实体分布表示。

**核心 idea**：用扩散模型生成历史实体分布，生成过程中通过当前 TKGR 模型的梯度引导增强历史与当前分布的共同特征，再通过逐层深度自适应重放将历史分布注入当前表示中。

## 方法详解

### 整体框架

DGAR 由三个核心组件组成：历史上下文提示构建（HCP Building）、扩散增强历史分布生成（Diff-HDG）和深度自适应重放（DAR）。当第 $t$ 个任务的新查询到来时，首先基于查询实体构建 HCP；然后基于 HCP 利用预训练扩散模型在当前 TKGR 模型的引导下生成实体历史分布表示；最后通过 DAR 将历史分布注入当前分布表示中支持推理。

### 关键设计

1. **历史上下文提示构建（HCP Building）**:

    - 功能：为每个受影响实体构建保留完整历史上下文语义的重放数据采样单元
    - 核心思路：对于查询实体 $e_q$，收集其在各历史时间戳上涉及的全部三元组集合作为一个 HCP 单元 $Prompt_{replay}^i = \{(s, r, e_q) | (s, r, e_q) \in G_i\}$。为控制计算成本，随机选择 $k$ 个不同时间切片的 HCP 作为最终重放数据。与传统 ER 方法仅重放部分孤立事实不同，HCP 以完整的上下文结构为采样单位，保证了历史语义的完整性
    - 设计动机：单个历史事实脱离上下文后语义不完整，HCP 保留了实体在特定时间点的全部关联关系，使得历史分布生成更准确。随机选择不同时间切片而非最近的，可以提供更全局化的历史信息

2. **扩散增强历史分布生成（Diff-HDG）**:

    - 功能：基于 HCP 和预训练扩散模型生成与当前分布兼容的历史实体分布表示
    - 核心思路：以 HCP 中的邻居实体和关系作为生成条件，$X_n = \text{Condition}(S_0, R_0, Z)$，其中 $Z \sim \mathcal{N}(0, I)$。在每一步去噪过程中，利用当前 TKGR 模型 $f_{\theta_t}$ 的梯度来增强历史分布与当前分布的共同特征：$X_{n-1} = X_{n-1} + \gamma \frac{\partial \sigma}{\partial X_{n-1}}$，其中 $\sigma$ 是 softmax 函数用于评估历史事实在当前模型下的得分。最终通过均值池化聚合多个时间切片和多个邻居的生成结果，得到实体的历史分布表示 $H_e^{replay}$
    - 设计动机：普通扩散模型生成的历史分布可能与当前分布产生冲突。通过当前模型梯度引导，在生成过程中增强两个分布的共同特征、弱化差异特征，从根本上缓解分布冲突问题

3. **深度自适应重放（DAR）**:

    - 功能：将生成的历史分布表示注入到当前实体表示中，在 GNN 的每一层逐层执行
    - 核心思路：在基础 TKGR 模型（如 RE-GCN）的每一层图神经网络中，对参与重放的实体 $e \in V_{replay}$ 进行分布融合：$H_e^l = \alpha H_e^{replay} + (1-\alpha) H_e^{current,l}$，其中 $\alpha \in [0,1]$ 自适应地平衡新旧知识的权重。对不需要重放的实体则保持原始当前分布
    - 设计动机：简单的一次性注入（如直接相加）会导致性能下降，而过于复杂的融合增加学习负担。逐层深度注入让历史信息随着层数递进地与当前特征融合，同时包含时序演化的特征。自适应参数 $\alpha$ 避免了固定权重导致的历史或当前信息被过度压制

### 损失函数 / 训练策略

总损失为 $\mathcal{L}_t = \mathcal{L}_{t,c} + \mu \mathcal{L}_{t,r}$，其中 $\mathcal{L}_{t,c}$ 是基于当前事实的多分类损失（预测实体），$\mathcal{L}_{t,r}$ 是 HCP 中历史事实的正则化损失（计算方式同 $\mathcal{L}_{t,c}$），$\mu$ 通常设为 1。扩散模型以持续学习方式训练，在每个时间步继承上一步的参数并在当前数据上更新。

## 实验关键数据

### 主实验

| 数据集 | 指标 | DGAR | TIE | ER | IncDE | 提升(vs最优) |
|--------|------|------|-----|-----|-------|-------------|
| ICE14 | Current MRR | 58.59 | 53.74 | 48.75 | 45.03 | +9.0% |
| ICE14 | Average MRR | 50.12 | 41.07 | 42.14 | 36.57 | +18.9% |
| ICE18 | Current MRR | 36.53 | 34.45 | 30.39 | 31.83 | +6.0% |
| ICE18 | Average MRR | 33.00 | 28.73 | 27.20 | 25.52 | +14.9% |
| ICE05-15 | Current MRR | 66.01 | 60.77 | 52.50 | 46.33 | +8.6% |
| ICE05-15 | Average MRR | 54.33 | 42.56 | 45.55 | 40.56 | +19.3% |
| GDELT | Current MRR | 23.25 | 15.56 | 15.42 | 15.14 | +49.4% |
| GDELT | Average MRR | 28.30 | 16.40 | 16.21 | 15.49 | +72.6% |

### 消融实验

| 配置 | ICE14 Avg MRR | ICE18 Avg MRR | ICE05-15 Avg MRR | GDELT Avg MRR |
|------|--------------|--------------|-----------------|--------------|
| DGAR（完整） | 50.12 | 33.00 | 54.33 | 28.30 |
| w/o HP（无 HCP，改用 ER） | 46.74 | 25.89 | 45.71 | 17.18 |
| w/o GR（无 DAR+Diff-HDG） | 39.15 | 27.62 | 38.71 | 16.67 |
| w/o AR（直接相加替代 DAR） | 45.55 | 29.79 | 51.93 | 26.98 |
| w/o Guider（无引导增强） | 49.32 | 32.25 | 52.53 | 27.99 |
| w/o $\mathcal{L}_r$（无历史正则化） | 44.43 | 30.62 | 51.98 | 25.95 |

### 关键发现

- DGAR 在所有数据集上全面超越所有基线，在 GDELT 数据集上的 Average MRR 提升最为惊人（+72.6%），表明在更新频率极高的场景中（GDELT 每 15 分钟一个快照），生成式重放的优势更加明显
- 消融实验中 w/o GR（同时去除 DAR 和 Diff-HDG）掉点最多，说明分布冲突解决机制是最核心的贡献
- HCP 的贡献也很显著——将其替换为标准 ER 后各数据集平均掉 3-11 个点的 MRR，验证了上下文完整性对历史分布准确生成的重要性
- 梯度引导（Guider）的贡献在不同数据集上有差异——在 GDELT 上贡献较小（因为相邻时间步分布差异小），在 ICE14 等长时间跨度数据集上贡献更大
- 推理时间方面，DGAR（k=35）在 ICE14 上每任务约 5.42 秒，远低于重训练的 553.48 秒，说明计算开销在可接受范围内

## 亮点与洞察

- 用扩散模型来"生成"历史分布而非"存储"历史数据，这是持续学习中经验重放范式的一个质的升级。传统方法存储和重放原始数据点，而 DGAR 生成更具泛化性的分布表示，不仅节省存储还能产生更好的表征
- 梯度引导生成是本文最精妙的设计——在扩散去噪过程中引入任务模型的梯度来塑造生成结果，使历史分布与当前分布"和谐共处"。这一思想可以迁移到任何需要分布对齐的生成场景
- 逐层注入的 DAR 机制比一次性融合更优雅，它允许历史信息在不同抽象层次上逐步融入当前表示

## 局限与展望

- 对于新出现的实体和关系，当前仅使用 Xavier 初始化，缺少专门的建模策略，可能限制对新知识的学习能力
- 引入了扩散模型作为额外组件，增加了模型复杂度和训练参数量
- HCP 中的采样数 $k$ 需要针对不同数据集调参，自适应确定最优 $k$ 是一个待解决的问题
- 未来可探索将 DGAR 扩展到规则基 TKGR 方法或知识图谱补全（KGC）任务中

## 相关工作与启发

- **vs TIE**: TIE 使用严格的正则化来防止遗忘，但这限制了模型学习新知识的自由度，导致历史任务表现反而不佳。DGAR 通过生成式重放替代正则化约束，同时兼顾新旧知识
- **vs ER（经验重放）**: 标准 ER 仅重放部分孤立历史事实，DGAR 通过 HCP 保留上下文完整性、通过 Diff-HDG 解决分布冲突，在所有数据集上大幅超过 ER
- **vs IncDE**: IncDE 和 LKGE 仅基于嵌入约束保留历史知识，DGAR 的分布级生成和深度融合在表征能力上更强

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 将扩散模型引入持续学习的经验重放是全新的范式，梯度引导分布生成设计精巧
- 实验充分度: ⭐⭐⭐⭐⭐ 四个数据集、多种消融、多个基础模型验证、效率分析和超参敏感性分析均完备
- 写作质量: ⭐⭐⭐⭐ 方法描述清晰，实验分析详实
- 价值: ⭐⭐⭐⭐ 为 TKGR 持续学习提供了强大的新基线，分布冲突解决思路有广泛适用性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Elastic Weight Consolidation for Knowledge Graph Continual Learning: An Empirical Evaluation](../../NeurIPS2025/graph_learning/elastic_weight_consolidation_for_knowledge_graph_continual_learning_an_empirical.md)
- [\[ACL 2025\] Beyond Completion: A Foundation Model for General Knowledge Graph Reasoning](beyond_completion_a_foundation_model_for_general_knowledge_graph_reasoning.md)
- [\[ACL 2025\] FiDeLiS: Faithful Reasoning in Large Language Model for Knowledge Graph Question Answering](fidelis_faithful_reasoning_in_large_language_model_for_knowledge_graph_question_.md)
- [\[ACL 2025\] Disentangled Multi-span Evolutionary Network against Temporal Knowledge Graph Reasoning](disentangled_multi-span_evolutionary_network_against_temporal_knowledge_graph_re.md)
- [\[ICML 2025\] From RAG to Memory: Non-Parametric Continual Learning for Large Language Models](../../ICML2025/graph_learning/from_rag_to_memory_non-parametric_continual_learning_for_large_language_models.md)

</div>

<!-- RELATED:END -->
