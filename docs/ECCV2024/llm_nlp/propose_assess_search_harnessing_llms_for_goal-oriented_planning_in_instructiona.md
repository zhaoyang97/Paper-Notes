---
title: >-
  [论文解读] Propose, Assess, Search: Harnessing LLMs for Goal-Oriented Planning in Instructional Videos
description: >-
  [ECCV 2024][LLM 其他][目标导向规划] VidAssist提出"提议-评估-搜索"三步框架，利用LLM作为知识库和评估工具，结合广度优先搜索算法，在教学视频的目标导向规划任务中以零/少样本方式超越全监督SOTA，few-shot在COIN上比全监督VLaMP高+7.7% SR。 目标导向规划（Goal-Ori…
tags:
  - "ECCV 2024"
  - "LLM 其他"
  - "目标导向规划"
  - "教学视频"
  - "大语言模型"
  - "零样本/少样本"
  - "搜索算法"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/llm_nlp/propose_assess_search_harnessing_llms_for_goal-oriented_planning_in_instructiona/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/llm_nlp/propose_assess_search_harnessing_llms_for_goal-oriented_planning_in_instructiona/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Propose, Assess, Search: Harnessing LLMs for Goal-Oriented Planning in Instructional Videos

**会议**: ECCV 2024  
**arXiv**: [2409.20557](https://arxiv.org/abs/2409.20557)  
**代码**: [项目主页](https://sites.google.com/view/vidassist)  
**领域**: NLP理解 / LLM规划  
**关键词**: 目标导向规划, 教学视频, 大语言模型, 零样本/少样本, 搜索算法  
**网页版**: [https://papernotes.org/ECCV2024/llm_nlp/propose_assess_search_harnessing_llms_for_goal-oriented_planning_in_instructiona/](https://papernotes.org/ECCV2024/llm_nlp/propose_assess_search_harnessing_llms_for_goal-oriented_planning_in_instructiona/)  

## 一句话总结

VidAssist提出"提议-评估-搜索"三步框架，利用LLM作为知识库和评估工具，结合广度优先搜索算法，在教学视频的目标导向规划任务中以零/少样本方式超越全监督SOTA，few-shot在COIN上比全监督VLaMP高+7.7% SR。

## 研究背景与动机

目标导向规划（Goal-Oriented Planning）要求模型根据当前观测和给定目标，预测一系列动作步骤。该任务在开发智能助手和机器人中具有重要应用价值，涵盖两种典型设置：

**VPA（Visual Planning for Assistance）**：给定视频历史和自然语言目标，预测未来动作序列

**PP（Procedural Planning）**：给定起始状态和目标状态图像，预测中间步骤

**现有方法的痛点**：
- 以往方法依赖大量标注的全监督训练，导致对训练数据集的严重偏差
- 在数据规模小、任务多样性有限的情况下，难以泛化到新任务
- 不具备零/少样本学习能力，限制了在真实场景中的部署

**LLM直接用作规划器的问题**：
- LLM输出是自由格式文本，难以映射到可执行动作空间
- 简单的自回归逐步预测在长程规划中误差累积严重
- 缺乏针对过程性任务的审慎规划机制，仅依赖token级生成不足以做出最优决策

**本文切入角度**：将LLM既作为知识库（提出候选动作）又作为评估工具（评判动作计划质量），结合搜索算法实现审慎规划，在零/少样本设置下统一解决VPA和PP两类任务。

## 方法详解

### 整体框架

VidAssist采用"Propose → Assess → Search"的迭代式框架：
1. 先将视觉输入（视频/图像）通过Socratic方法转化为文本描述
2. 在每一步，用LLM提出K个候选动作（Propose）
3. 用混合价值函数评估每个候选（Assess）
4. 用广度优先搜索找到最优动作序列（Search），动态剪枝低分支

### 关键设计

1. **视觉理解模块（Socratic Approach）**:

    - 功能：将视觉输入转换为文本描述，供LLM处理
    - 核心思路：
        - VPA任务：将视频切为1秒片段，用VideoCLIP预测每个片段的动作类别，合并连续相同动作得到文本化的动作历史序列
        - PP任务：用基于BLIP的双重检索模型从给定图像中预测起始/目标状态的动作描述
    - 设计动机：Socratic模型方法成熟且免训练，可直接复用预训练的视觉理解工具

2. **Propose（候选动作提议）**:

    - 功能：在每个规划步骤，用LLM（Llama-2-70B）生成K个可能的下一步动作
    - 核心思路：将当前观测、目标、已预测动作序列组织成prompt，对同一prompt采样K次获取多个候选（捕捉任务不确定性）。再用Sentence-BERT将自由格式输出映射到最相似的可执行动作
    - 设计动机：多次采样而非单次贪心解码，覆盖过程任务的固有不确定性

3. **Assess（混合价值函数评估）**:

    - 功能：用四个互补的价值函数评估每个候选动作的质量
    - 核心组件：
        - **文本生成分数$V_G$**：LLM生成该描述的平均对数概率（token级置信度）
        - **文本映射分数$V_M$**：自由格式描述与可执行动作之间的余弦相似度（映射置信度）
        - **部分计划评估$V_P$**：用独立prompt请求LLM判断"到目前为止的动作序列是否合理地朝目标推进"，取YES/NO logits的softmax（语义级自我评估）
        - **少样本任务图$V_{TG}$**：从few-shot示例中构建一阶动作转移图，计算当前动作序列的转移概率（仅用于few-shot设置）
    - 最终评估分数为加权组合：VPA任务 $V = 0.2V_G + 0.1V_M + 0.1V_{TG} + 0.7V_P$；PP任务 $V = 0.1V_G + 0.1V_M + 0.3V_{TG} + 0.5V_P$
    - 设计动机：$V_P$贡献最大（0.7权重），因为LLM的语义级自我评估能力超越了简单的token级概率

4. **Search（广度优先搜索 + 动态剪枝）**:

    - 功能：在动作空间中搜索最优的T步动作计划
    - 核心思路：每步保留评估分数最高的$\tilde{K}$个动作分支（$\tilde{K} < K$），剪掉低分支。到达T步后，回溯最高分叶节点的路径得到最优计划
    - 设计动机：BFS + 剪枝在指数级搜索空间中保持效率，同时通过多步前瞻避免贪心陷阱

### 损失函数 / 训练策略

VidAssist是零/少样本框架，**不需要训练**。核心是prompt设计和in-context learning：
- 零样本：直接用prompt指导LLM预测
- 少样本：在prompt中添加少量in-context示例（VPA用3个，PP用10个）

## 实验关键数据

### 主实验：VPA任务（COIN数据集）

| 方法 | 设置 | T=1 SR | T=3 SR | T=4 SR |
|------|:---:|:---:|:---:|:---:|
| VLaMP (全监督) | 全监督 | 45.2 | 18.3 | 9.0 |
| LLM Baseline | 零样本 | 28.5 | 2.4 | 0.7 |
| VidAssist | 零样本 | 44.5 | 15.3 | 6.1 |
| LLM Baseline | 少样本 | 36.8 | 10.2 | 6.1 |
| **VidAssist** | **少样本(3例)** | **52.8** | **21.8** | **13.8** |

### 主实验：PP任务（COIN数据集）

| 方法 | 设置 | T=3 SR | T=4 SR |
|------|:---:|:---:|:---:|
| LFP (全监督SOTA) | 全监督 | 30.64 | 15.97 |
| LLM Baseline | 零样本 | 13.04 | 4.46 |
| VidAssist | 零样本 | 18.44 | 9.07 |
| **VidAssist** | **少样本(10例)** | **29.20** | **20.78** |

### 消融实验：价值函数重要性

| 价值函数组合 | VPA T=3 SR | PP T=4 SR | 说明 |
|------|:---:|:---:|------|
| 仅$V_G$（生成分数） | 11.60 | 11.33 | 最基础 |
| 仅$V_M$（映射分数） | 10.21 | 11.30 | 与$V_G$相当 |
| 仅$V_{TG}$（任务图） | 9.35 | 13.19 | PP上有效 |
| 仅$V_P$（计划评估） | 16.10 | 16.20 | **单独最强** |
| $V_G+V_M+V_{TG}$（无$V_P$） | 16.96 | 16.89 | 去$V_P$后显著下降 |
| **全部四个** | **21.08** | **20.78** | **最优** |

### 关键发现

- VidAssist少样本（3/10例）**超越全监督SOTA**：VPA上+7.7% SR（T=4），PP上+4.81% SR（T=4）
- 零样本下VidAssist比LLM Baseline提升巨大：VPA上+12.9% SR（T=3），说明搜索机制对长程规划至关重要
- $V_P$（部分计划评估）是最重要的单一价值函数，但四个函数组合效果最佳
- LLM规模越大效果越好：从Llama-2-7B到70B，VPA T=4从11.71%提至13.80%
- 使用ground-truth视觉观测替代预测观测后性能大幅提升（PP T=3: +36.93%），说明视觉理解是当前瓶颈

## 亮点与洞察

- **LLM双角色**：同时作为知识库（生成候选动作）和评判者（通过$V_P$评估计划合理性），类似于LLM的self-evaluation/reflection能力的实际应用
- **search > pure generation**：实验证明搜索+评估机制比单纯LLM生成在长程规划上优势明显，体现了planning ≠ generation的思想
- **统一框架**：用同一套方法处理VPA和PP两种不同的任务设置，展示了框架的通用性
- **少样本 > 全监督**：仅用3-10个示例就超越全监督方法，说明LLM的内在过程知识比小规模标注数据更有价值

## 局限与展望

- 搜索过程需要多次LLM推理（K次采样 × T步 + $V_P$评估），推理成本较高
- 视觉理解完全依赖外部模型（VideoCLIP、BLIP），视觉感知误差是主要瓶颈（ground-truth实验证实）
- 价值函数的权重是在验证集上手动调优的，缺乏自适应机制
- BFS的剪枝策略相对简单，可能错过某些长期最优路径
- 仅在过程性任务上验证，是否适用于更开放的规划场景未知

## 相关工作与启发

- Socratic Models (2022)开创了多模态推理的零样本方法，VidAssist继承了其视觉→文本的pipeline
- SayCan (2022)等机器人规划工作启发了LLM作为规划器的设计
- Tree-of-Thought等工作展示了搜索增强LLM推理的潜力，VidAssist将此思路应用于视频规划领域

## 评分

- 新颖性: ⭐⭐⭐⭐ 将搜索算法与LLM规划结合，价值函数设计（尤其是$V_P$自我评估）有创意
- 实验充分度: ⭐⭐⭐⭐⭐ 两个任务、两个数据集、三种设置（零样本/少样本/全监督对比）、详尽消融
- 写作质量: ⭐⭐⭐⭐ 框架描述清晰，Propose-Assess-Search的命名直观易懂
- 价值: ⭐⭐⭐⭐ 少样本超越全监督SOTA具有实际意义，证明了LLM内在知识的规划能力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] LLMs Can Be Easily Confused by Instructional Distractions](../../ACL2025/llm_nlp/llms_can_be_easily_confused_by_instructional_distractions.md)
- [\[ECCV 2024\] Cultural Value Differences of LLMs: Prompt, Language, and Model Size](cultural_value_differences_llms.md)
- [\[NeurIPS 2025\] AceSearcher: Bootstrapping Reasoning and Search for LLMs via Reinforced Self-Play](../../NeurIPS2025/llm_nlp/acesearcher_bootstrapping_reasoning_and_search_for_llms_via_reinforced_self-play.md)
- [\[ICLR 2026\] LLEMA: Evolutionary Search with LLMs for Multi-Objective Materials Discovery](../../ICLR2026/llm_nlp/llema_evolutionary_search_with_llms_for_multi-objective_material_design.md)
- [\[ACL 2025\] PlanGenLLMs: A Modern Survey of LLM Planning Capabilities](../../ACL2025/llm_nlp/plangenllms_planning_survey.md)

</div>

<!-- RELATED:END -->
