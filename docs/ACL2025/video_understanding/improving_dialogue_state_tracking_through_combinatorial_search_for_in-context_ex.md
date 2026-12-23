---
title: >-
  [论文解读] Improving Dialogue State Tracking through Combinatorial Search for In-Context Examples
description: >-
  [ACL 2025][视频理解][对话状态追踪] 提出 CombiSearch 方法，通过组合式评分为对话状态追踪（DST）选择最优 in-context 示例组合，在仅用 5% 训练数据的情况下超越所有使用 100% 数据的 baseline，理想设置下 JGA 上界比传统方法高 12%。 领域现状： 对话状态追踪（DST…
tags:
  - "ACL 2025"
  - "视频理解"
  - "对话状态追踪"
  - "上下文学习"
  - "组合搜索"
  - "检索器训练"
  - "少样本学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/video_understanding/improving_dialogue_state_tracking_through_combinatorial_search_for_in-context_ex/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/video_understanding/improving_dialogue_state_tracking_through_combinatorial_search_for_in-context_ex/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Improving Dialogue State Tracking through Combinatorial Search for In-Context Examples

**会议**: ACL 2025  
**arXiv**: [2506.00622](https://arxiv.org/abs/2506.00622)  
**代码**: [GitHub](https://github.com/holi-lab/combisearch)  
**领域**: 视频理解  
**关键词**: 对话状态追踪, 上下文学习, 组合搜索, 检索器训练, 少样本学习  
**网页版**: [https://papernotes.org/ACL2025/video_understanding/improving_dialogue_state_tracking_through_combinatorial_search_for_in-context_ex/](https://papernotes.org/ACL2025/video_understanding/improving_dialogue_state_tracking_through_combinatorial_search_for_in-context_ex/)  

## 一句话总结

提出 CombiSearch 方法，通过组合式评分为对话状态追踪（DST）选择最优 in-context 示例组合，在仅用 5% 训练数据的情况下超越所有使用 100% 数据的 baseline，理想设置下 JGA 上界比传统方法高 12%。

## 研究背景与动机

**领域现状**: 对话状态追踪（DST）是任务型对话系统的核心任务，需在对话过程中追踪用户意图（slot-value 对）。近年来 LLM 通过 in-context learning (ICL) 无需微调即可完成 DST，但性能高度依赖示例选择质量。

**现有痛点**: 现有 ICL 示例检索器的训练数据准备存在三大缺陷：
   - 示例独立评分，忽略了组合使用时的**协同效应**
   - 仅依据对话状态相似度进行检索，忽视了对话本身的**语言特征**（如共指消解、对话风格）
   - 基于对话状态相似度排序是**间接监督**，未直接优化 DST 性能指标

**核心矛盾**: 示例的好坏不仅取决于单个示例与 query 的相似度，更取决于示例组合对 DST 最终性能的贡献，但现有方法无法捕捉这种组合效应。

**本文目标**: 设计一种高效的组合搜索方法，为 ICL 检索器生成高质量训练数据，直接优化 DST 性能。

**切入角度**: 将每个示例比作"团队成员"，通过随机组合采样和 JGA 评估来衡量其在不同"团队"中的一致性贡献。

**核心 idea**: 通过随机采样示例组合并累积 JGA 评分，线性时间内为每个示例计算 CombiScore，用于训练能选出互补性最强示例组合的检索器。

## 方法详解

### 整体框架

CombiSearch 包含三个阶段：
1. **候选池构建**: 用 BM25 + SBERT 混合检索构建多样性候选示例池
2. **组合式评分**: 随机采样示例组合，通过 DST 性能（JGA）为每个示例累积 CombiScore
3. **检索器训练**: 用 CombiScore 排序的数据通过 InfoNCE loss 训练检索器

### 关键设计

#### 1. 多样性候选池构建
- **功能**: 为每个 query 建立 N=100 个高质量候选示例的池
- **核心思路**: 
    - 分别用 BM25（捕捉词汇/语言特征：词选择、共指、命名实体）和 SBERT（捕捉语义相似度）检索 top-N 候选
    - 合并去重后用混合分数重排：$\text{hybrid\_score} = \text{TF-IDF} \times \text{cos\_sim}$
    - 保留 top-N 形成最终候选池
- **设计动机**: 仅用语义检索会忽略重要的词汇/语法特征，BM25 能有效捕捉共指消解等语言现象

#### 2. 组合式示例评分（CombiScore）
- **功能**: 衡量每个示例在与其他示例组合时对 DST 的贡献
- **核心思路**: 
    - 从候选池 $E$ 中随机采样 $k=10$ 个示例组成一个组合
    - 用该组合作为 in-context examples 运行 DST 模型，计算 JGA
    - JGA 为 1 时该组合中每个示例的 CombiScore +1，为 0 则不变
    - 重复 $M=3$ 次采样评估，最终每个示例获得累积的 CombiScore
- **关键优势**: 时间复杂度关于示例数量是**线性的** $O(N \cdot M)$，而非指数级的穷举
- **设计动机**: 穷举所有 $\binom{100}{10}$ 组合不可行，通过随机采样近似可以有效发现"好队友"型示例

#### 3. 检索器训练
- **功能**: 用 CombiScore 数据训练专门的 ICL 示例检索器
- **核心思路**: 
    - 正例：CombiScore 最高的 top-$|P|$ 个示例
    - 负例：CombiScore 最低的 bottom-$B$ 个 + 池外随机采样的 $B-1$ 个
    - 使用 InfoNCE 对比学习损失训练：
  
$$L(x, P, N) = \sum_{e^+ \in P} -\log \frac{\exp(\text{sim}(x, e^+))}{\sum_{e' \in N \cup \{e^+\}} \exp(\text{sim}(x, e'))}$$

- **推理时混合检索**: 同时用训练好的检索器和 BM25 检索，合并后用混合分数重排

### 损失函数/训练策略

- **评分模型**: Llama-3-8B-Instruct 作为 CombiSearch 阶段的 DST 模型
- **检索器**: 基于 SBERT 微调，InfoNCE loss
- **Prompt 格式**: Text-to-JSON（比 Text-to-Python 减少格式错误）
- **关键参数**: 候选池 $N=100$，组合大小 $k=10$，评估次数 $M=3$

## 实验关键数据

### 主实验

闭源设置（gpt-3.5-turbo，MultiWOZ 2.4）——JGA 分数：

| 方法 | 1% 数据 | 5% 数据 | 100% 数据 |
|------|---------|---------|-----------|
| IC-DST | 50.7 | 48.4 | 55.4 |
| SynthDST | 51.0 | 50.4 | 55.2 |
| RefPyDST | 44.9 | 52.3 | 58.0 |
| **CombiSearch** | **56.7** | **59.8** | **64.2** |

开源设置（Llama-3-8B，MultiWOZ 2.4）：

| 检索方法 | 1% | 5% | 100% |
|----------|-----|-----|------|
| RefPyDST | 47.7 | 50.6 | 55.5 |
| **CombiSearch** | **52.1** | **56.2** | **61.8** |

CombiSearch 用 5% 数据即超过所有 baseline 用 100% 数据的性能，**20 倍数据效率**。

### 消融实验

Oracle 设置（无检索错误，Llama-3-8B）——JGA 上界：

| 评分方法 | 1% | 5% | 100% |
|----------|-----|-----|------|
| RefPyDST | 58.0 | 62.7 | 69.7 |
| Hybrid | 60.4 | 68.0 | 75.9 |
| **CombiSearch** | **68.4** | **75.1** | **82.7** |

组合评分 vs 个体评分（Oracle 设置）：

| 方法 | JGA | 调用次数/query |
|------|-----|---------------|
| Individual (100候选) | 79.9% | 100 |
| CombiSearch (M=3) | 82.7% | 30 |
| CombiSearch (M=9) | 85.3% | 90 |

池构建消融：BM25+SBERT 比仅 SBERT 高 3-4% JGA，比随机池高 14%。

### 关键发现

1. CombiSearch 在 MultiWOZ 2.4 上以 5% 数据达到 59.8% JGA，超越所有 baseline 的 100% 数据性能
2. Oracle 上界比传统方法高 12%（82.7% vs 69.7%），说明现有方法的训练数据严重次优
3. 组合评分比个体评分高 2.8% JGA，同时计算量仅为 1/3
4. 在 SGD 数据集上的跨域迁移实验中，CombiSearch 保持一致性优势
5. 在共指消解场景中，CombiSearch 检索到更多含共指的示例（3.7 vs 3.6/query），JGA 高 ~2%

## 亮点与洞察

- **极高的数据效率**: 5% 数据超越 100% baseline，20 倍数据效率，实用价值极高
- **巧妙的组合近似**: 将不可行的组合优化问题转化为线性时间的随机采样评分，理论上有"好队友"直觉
- **揭示了重要洞察**: 现有检索器训练数据是次优的（上界差距 12%），指明了 DST 领域的突破方向
- **Text-to-JSON prompt**: 比 Text-to-Python 减少格式错误，是有用的工程贡献

## 局限与展望

1. CombiSearch 的数据构建阶段需要多次调用 LLM，wall-clock time 比简单方法长
2. 仅在 MultiWOZ 和 SGD 上验证，缺少更多对话数据集的实验
3. $M=3$ 的采样次数较少，可能在大候选池下估计不够稳定
4. 混合检索策略使用简单的分数乘积，可探索更优的融合方式
5. 3-shot 设置下的组合搜索与 10-shot 设置的差异分析不够充分

## 相关工作与启发

- **IC-DST** (Hu et al., 2022): 首个 ICL-based DST 方法，用对话状态相似度排序示例
- **RefPyDST** (King & Flanigan, 2023): 引入最大边际相关性（MMR）多样化示例选择
- **Se²** (Liu et al., 2024a): 贪心式组合搜索，CombiSearch 比它高 12% JGA 且更高效
- **SynthDST** (Kulkarni et al., 2024): 合成数据训练检索器，CombiSearch 在 1% 数据下即超越

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 组合式评分思想新颖，"好队友"直觉很有启发
- **实验充分度**: ⭐⭐⭐⭐⭐ — 多设置（闭源/开源/oracle/跨域/共指）实验极其全面
- **写作质量**: ⭐⭐⭐⭐⭐ — 逻辑严密，图表清晰，问题-方案-实验的推进流畅
- **价值**: ⭐⭐⭐⭐ — 20倍数据效率和 12% 上界提升对 DST 领域有重要意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] From Teacher to Student: Tracking Memorization Through Model Distillation](from_teacher_to_student_tracking_memorization_through_model_distillation.md)
- [\[ECCV 2024\] FinePseudo: Improving Pseudo-Labelling through Temporal-Alignability for Semi-Supervised Fine-Grained Action Recognition](../../ECCV2024/video_understanding/finepseudo_improving_pseudo-labelling_through_temporal-alignablity_for_semi-supe.md)
- [\[CVPR 2025\] MambaVLT: Time-Evolving Multimodal State Space Model for Vision-Language Tracking](../../CVPR2025/video_understanding/mambavlt_time-evolving_multimodal_state_space_model_for_vision-language_tracking.md)
- [\[CVPR 2026\] Hypergraph-State Collaborative Reasoning for Multi-Object Tracking](../../CVPR2026/video_understanding/hypergraph-state_collaborative_reasoning_for_multi-object_tracking.md)
- [\[CVPR 2025\] T*: Re-thinking Temporal Search for Long-Form Video Understanding](../../CVPR2025/video_understanding/re-thinking_temporal_search_for_long-form_video_understanding.md)

</div>

<!-- RELATED:END -->
