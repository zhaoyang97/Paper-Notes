---
title: >-
  [Paper Note] TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents
description: >-
  [NeurIPS 2026][LLM Agent][Memory Trajectory] TrajWiki通过不可变情节快照与断言级演变轨迹维护长程对话记忆，并结合维基式结构层实现多跳溯源检索与可靠问答。
tags:
  - NeurIPS 2026
  - LLM Agent
  - Long-Horizon Dialogue
  - Memory Trajectory
  - Provenance Tracking
date: 2026-10-30
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents

**会议**: NeurIPS 2026  
**arXiv**: [2608.00967](https://arxiv.org/abs/2608.00967)  
**代码**: [https://github.com/TrajWiki/TrajWiki](https://github.com/TrajWiki/TrajWiki)  
**领域**: LLM Agent  
**关键词**: 长期对话记忆、记忆轨迹、来源溯源、分层检索、断言级演变  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents/](https://papernotes.org/NeurIPS2026/llm_agent/trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents/)  

## 一句话总结
针对长程对话中传统外部记忆易状态覆盖、碎片化检索与缺乏溯源的问题，TrajWiki提出不可变情节快照与断言演化轨迹，并构建持久化Memory Wiki实现分层路由与证据溯源问答。

## 研究背景与动机
大语言模型智能体在复杂推理与交互任务中展现出强大能力，但由于上下文窗口容量有限且长历史上下文拼接推理成本高昂、鲁棒性差，智能体在跨越长周期的多会话对话中始终面临连贯性瓶颈。在真实长程交互中，系统需要精准追踪用户的动态个性化偏好、随时间推移逐步改变或失效的事实以及跨越多个时间跨度分散出现的关键信息。目前主流的记忆增强方案大多依赖“读写式”范式，将对话历史压缩为孤立的事实笔记、用户画像或知识图谱三元组，在查询时采用扁平式的相似度检索。

然而，这类现有记忆框架普遍存在两项核心结构性缺陷。其一，记忆状态通常以可覆写的更新机制维护，仅保留最终状态而遗失了完整的演化源头与证据链路——当智能体生成某项结论时，既无法追溯该信念是在哪一次对话中由谁提出，也无法审计中间发生了何种断言修正、失效或冲突。其二，随着细粒度碎片化记忆条目的线性累积，扁平向量检索在面对跨会话的多跳聚合、时间演变追踪以及实体/数量盘点等复杂查询时极易发生断裂或召回噪声，缺乏更高维度的结构化组织层。

为彻底解决记忆可审计性与检索碎片化的矛盾，本文转变了将记忆视为静态记录库的传统认知，探索将对话流组织为具备显式更新语义的时间轨迹，并引入持久化维基百科中间层来统一组织全局实体与主题。**核心 idea：将长程对话记忆显式建模为由不可变情节快照与断言级操作构成的“来源可溯源记忆轨迹”，并通过编译多粒度互联的持久化 Memory Wiki 实现自顶向下的分层检索与证据约束问答。**

## 方法详解

### 整体框架
TrajWiki 将对话记忆系统的生命周期划分为三层协同机制：原始对话输入首先转化为由不可变情节快照（Episodic Snapshots）构成的不可覆写记忆轨迹（Memory Trajectories），保持断言级演进；随后，编译器增量将所有活跃轨迹结构化组织为持久化的维基知识层（Memory Wiki）；在推理阶段，系统执行“维基页面路由 $\to$ 轨迹子集筛选 $\to$ 关键快照/原文证据展开”的分层检索，最终在严格的来源证据支撑下生成回答。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始多会话对话流<br/>Message, Speaker, Timestamp, Ref"] --> B["来源溯源记忆轨迹构建<br/>情节快照提取 + 确定性/LLM轨迹匹配"]
    B --> C["断言级演变管理<br/>ADD / REVISE / DEPRECATE 状态机更新"]
    C --> D["持久化 Memory Wiki 编译<br/>Index, Entity, Topic, Inventory 互联页面"]
    D --> E["分层路由与覆盖感知检索<br/>密集/稀疏 RRF 页面路由 → 轨迹覆盖贪心选择"]
    E --> F["证据约束回答合成与审计<br/>快照/原句展开 → 强引用校验与反射修复"]
```

### 关键设计

**1. 来源溯源记忆轨迹与断言级演化：解决记忆覆写与溯源缺失**

针对传统系统直接更新状态导致演化历史与上下文证据丢失的缺陷，TrajWiki 采用只追加（append-only）的不可变快照序列表示每个独立记忆线索 $T_j = (\sigma_{j,1}, \sigma_{j,2}, \dots, \sigma_{j,n_j})$。当新对话交互被处理时，系统提取出原子断言元组 $c = (\text{text}, \text{status}, \text{source\_message\_ids}, \text{supporting\_quote})$。新快照首先通过确定性特征与语义嵌入综合打分 $g_{\text{det}}(\sigma, T)$ 匹配候选轨迹：
$$g_{\text{det}}(\sigma,T) = 0.60\cos(e_{\sigma}, e_T^{\mathrm{sum}}) + 0.20\cos(e_{\sigma}, e_T^{\mathrm{latest}}) + 0.20J(K_{\sigma}, K_T) + b_{\mathrm{entity}} + b_{\mathrm{facet}} + b_{\mathrm{cont}} - p_{\mathrm{mismatch}}$$
其中 $J$ 为关键词 Jaccard 相似度，$b_{\text{cont}}$ 奖励连续具体项匹配，若未超出匹配阈值或判断为全新话题则开辟新轨迹。在轨迹内部，断言状态通过显式的状态机操作集合 $\mathcal{O}_{j,t} \subseteq \{\texttt{ADD}, \texttt{REVISE}, \texttt{DEPRECATE}\}$ 进行更新。修改与失效操作仅更改断言生命周期标签，绝不删除历史节点，使记忆形成的因果轨迹全程透明且可事后审计。

**2. 持久化 Memory Wiki 编译：打通局部碎片与全局概览的中间组织层**

为了避免查询时直接在成百上千个底层细粒度断言或快照中盲目平铺检索，TrajWiki 构建了持久化的 Memory Wiki $\mathcal{W}$ 作为结构化中介层。每个维基页面定义为 $p = (\eta, y, h, L_p)$，其中页面类型 $\eta \in \{\texttt{index}, \texttt{entity}, \texttt{topic}, \texttt{inventory}\}$。Index 负责全局目录路由；Entity 聚集高频用户或关联对象；Inventory 针对清单、活动、偏好、计数类事实进行聚类；Topic 则沉淀事件流与主题簇。系统设定维基页面容量控制在 4-6 条轨迹，过大则依据嵌入聚类自动分裂中等粒度分片，并通过覆盖率审计机制确保几乎所有轨迹都被非索引页面直接链接覆盖（$\bigcup_{p \in \mathcal{W}_{\text{non-index}}} L_p \approx \mathcal{T}$），大幅消除了孤立条目。

**3. 分层路由与多目标覆盖感知检索：兼顾精准定位与多跳广度**

面对涉及跨会话、跨实体的多跳聚合问题，TrajWiki 将查询检索划分为三级递进。首先通过密集向量与稀疏关键词的倒数排名融合（RRF）将查询路由至前 $t$（默认 15）个维基页面，诱导出一个规模紧凑的候选轨迹全集 $\mathcal{C}_q = \bigcup_{p \in \mathcal{P}_q} L_p$。随后，在候选轨迹池中基于相关度、互补覆盖收益与冗余惩罚进行贪心挑选：
$$\mathcal{R}_q = \operatorname{Top}_k \left\{ b(q, T) + \alpha \Delta_{\mathrm{cov}}(T) - \lambda \operatorname{red}(T) : T \in \mathcal{C}_q \right\}$$
其中 $\Delta_{\mathrm{cov}}$ 专门针对清单、计数、多实体比较等问题给予新实体与新维度的边际增益奖励，$\operatorname{red}$ 惩罚重复实体或概念。选中的轨迹再展开为包含关联原始对话消息与时间戳的细粒度证据包 $\mathcal{E}_q$。

**4. 来源证据约束回答合成与可解释审计诊断：杜绝无据幻觉**

在最终生成环节，系统施加严格的来源支持约束 $\text{refs}(a_q) \subseteq \text{refs}(\mathcal{E}_q)$。回答合成模块生成结构化输出，包括回答判定、核心事实、引用的原文来源 ID、计数/排除明细以及不确定性说明。若生成的证据引用未落在检索上下文内，校验机制会拒绝并回退为弃权（abstain）或触发带实体重写提示的反射再检索（Reflection Retry）。此外，系统内置审计数据包生成器，能直接指出失败发生在维基路由、轨迹选择还是合成阶段，为长程对话系统的失误诊断提供完整可视性。

## 实验关键数据

### 主实验
论文在长程对话记忆基准 LoCoMo（包含单跳、跨会话多跳、时序推理等 QA）及医疗多轮高约束基准 MedMT-Bench（测试长程记忆、抗上下文干扰与冲突检测）上全面评测。在 GPT-4o-mini 和 Qwen3 系列模型上均取得了超越最强基线 Mem0 的表现。

| 数据集 / 分裂 | 评测指标 | Full Context | Naive RAG (Turn) | LangMem | A-MEM | Mem0 | TrajWiki (本文) |
|---|---|---|---|---|---|---|---|
| LoCoMo Overall (GPT-4o-mini) | F1 / BLEU-1 | 0.312 / 0.284 | 0.289 / 0.261 | 0.325 / 0.298 | 0.334 / 0.306 | 0.348 / 0.320 | **0.378 / 0.351** |
| LoCoMo Multi-Hop (GPT-4o-mini) | LLM Judge Acc | 0.412 | 0.365 | 0.438 | 0.451 | 0.472 | **0.528** |
| LoCoMo Temporal (GPT-4o-mini) | LLM Judge Acc | 0.380 | 0.342 | 0.401 | 0.415 | 0.430 | **0.462** |
| MedMT-Bench Overall (GPT-4o-mini) | Pass Acc (%) | 52.4 | 48.1 | 55.6 | 58.2 | 61.4 | **68.9** |
| MedMT-Bench IC 冲突子集 (GPT-4o-mini) | Pass Acc (%) | 41.0 | 36.8 | 44.5 | 47.0 | 50.2 | **62.5** |

### 消融实验
在 LoCoMo Multi-Hop 分裂下，使用统一的 GPT-4o-mini 框架及 32K 离线上下文预算对记忆组织架构进行严谨的反事实检索消融分析：

| 配置 | 候选集规模 (Cand. Univ.) | 黄金证据召回 (Gold Ref Cov.) | 黄金轨迹召回 (Gold Traj. R@15) | 完全召回率 (All Ref Rate) | 证据上下文 Tokens | 无支撑风险 (Unsup. Risk) |
|---|---|---|---|---|---|---|
| **Full TrajWiki (完整系统)** | **55.6** | **0.610** | **0.610** | **0.355** | 2.7K | **0.645** |
| 移除 Memory Wiki (直接轨迹检索) | 130.4 | 0.356 | 0.346 | 0.128 | 25.6K | 0.872 |
| 仅使用 Wiki 摘要 (无底层轨迹展开) | 41.2 | 0.000 | 0.807 | 0.000 | 25.3K | 1.000 |
| 扁平原始记忆检索 (Flat Raw-Memory) | 594.7 | 0.237 | 0.457 | 0.082 | 0.7K | 0.918 |
| 仅保留最新单快照 (Latest Snapshot Only) | 15.0 | 0.613 | 0.610 | 0.351 | 6.4K | 0.649 |

### 关键发现
- **Memory Wiki 带来了实质性组织收益而非损耗**：移除 Wiki 层后，直接轨迹检索的候选轨迹数由 55.6 暴增 2.35 倍至 130.4，而在同等选择机制下黄金证据覆盖率反而从 0.610 骤降至 0.356。这证明 Wiki 层提供了高层语义聚合与导向能力。
- **摘要不能脱离溯源展开**：纯 Wiki 摘要设置虽然轨迹召回较高（0.807），但因为丢失了原始消息与断言映射，真实黄金来源覆盖率为 0.000，验证了“摘要定位 + 原文证据回填”级联架构的必要性。
- **高冲突与跨会话场景增益尤为显著**：在 MedMT-Bench 的信息冲突子集（IC）上提升超过 12 个百分点，表明显式断言状态更新（ADD/REVISE/DEPRECATE）在识别历史矛盾与纠正过时信息方面显著优于单点静态覆写模型。

## 亮点与洞察
- **将不可变日志与维基知识结构深度结合**：把工程领域的只追加数据库审计日志（Append-only Event Log）与 Wikipedia 互联概念引入对话记忆，既避免了记忆覆写导致的遗忘与混淆，又克服了日志线性拉长带来的检索困难。
- **细粒度错误定界与可诊断性**：TrajWiki 首次将记忆系统失误明确归因至“页面路由缺失、轨迹挑选漏检、证据接地失败、答案过度生成”等独立阶段，使得黑盒记忆系统的失效排查具备了白盒可见度。
- **计算成本前置换取高精度交互**：记忆构建阶段消耗了主要计算资源（占整体 Token 的 54.3% 与延迟的 83.8%），但一次构建支持多次跨会话复用，检索阶段由于 Wiki 剪枝使得推理时候选搜索空间大幅压缩 2.35 倍。

## 局限与展望
- **依赖结构化输出与修复开销**：断言抽取、状态机流转与 Wiki 生成高度依赖 LLM 的结构化 JSON/Schema 遵循能力，面对弱指令遵循开源模型时容易频繁触发回退与重试机制，带来额外延迟。
- **多级摘要带来的显著性漂移（Salience Drift）**：案例研究显示，部分原本在原文中存在的细粒度事实（如 Melanie 上陶艺课解压），在经过快照、轨迹和维基多层压缩抽象后虽然元数据未丢，但在终答阶段易被更宏观的语义描述淡化而漏答。
- **编译时延与增量动态更新**：当前实验中 Wiki 页面是在会话重放后整体重新编译刷新，未来需进一步研发真正轻量化、按需增量编辑页面的局部维基维护机制。

## 相关工作与启发
- **vs Mem0 / LangMem**: 传统方案将对话即时提炼为扁平事实集合并依赖覆写机制更新，无法审计更新历史且难以处理跨轮次冲突；TrajWiki 采用不可变情节快照与断言生命周期，实现完全可溯源的演进追踪。
- **vs A-MEM / GraphRAG**: 图结构记忆方案在复杂拓扑上构建边与关联，但在多会话线性时间流与时序演化上易发生实体漂移；TrajWiki 将时间维度收敛为线性轨迹，将宏观聚合沉淀为维基页面，在时序与语义两端实现了更清晰的分工。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 提出结合不可变轨迹日志与持久化维基页面的对话记忆范式，从根本上改变了传统的扁平覆写模型。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 LoCoMo 与 MedMT-Bench 双基准，提供了详尽的离线反事实消融、计算成本剖析与诊断失误归因。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严谨清晰，系统架构、数学表达、实验分析与附录复现细节极其扎实。
- 价值: ⭐⭐⭐⭐⭐ 为长周期 LLM 智能体、医疗/法律等严苛领域的记忆审计与溯源问答提供了极具参考价值的系统架构范例。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Personalize-then-Store: Benchmarking and Learning Personalized Memory for Long-Horizon Agents](personalize-then-store_benchmarking_and_learning_personalized_memory_for_long-ho.md)
- [\[NeurIPS 2026\] RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory](https://papernotes.org/NeurIPS2026/llm_agent/rl-guided_temporal_localization_for_dual-channel_retrieval_in_long-horizon_agent/)
- [\[NeurIPS 2026\] Beyond Suspicious Steps: Ontological Trust in Long-Horizon Agents](https://papernotes.org/NeurIPS2026/llm_agent/beyond_suspicious_steps_ontological_trust_in_long_horizon_agents/)

</div>

<!-- RELATED:END -->
