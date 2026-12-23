---
title: >-
  [论文解读] Bridging Modalities, Spanning Time: Structured Memory for Ultra-Long Agentic Video Reasoning
description: >-
  [NeurIPS 2026][VLM Reasoning][超长视频推理] 针对跨越数天至数月的超长视频理解，提出免训练框架 MAGIC-Video，通过多模态记忆图与时序叙事记忆链实现跨模态与跨时序事实的高效检索与智能体多轮推理。 第一人称生活记录（egocentric life-logging）、全天候直播与安防监控等超…
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "超长视频推理"
  - "具身与生活记录"
  - "多模态记忆图"
  - "叙事记忆链"
  - "个性化PageRank"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/vlm_reasoning/bridging_modalities_spanning_time_structured_memory_for_ultra_long_agentic_video/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/vlm_reasoning/bridging_modalities_spanning_time_structured_memory_for_ultra_long_agentic_video/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Bridging Modalities, Spanning Time: Structured Memory for Ultra-Long Agentic Video Reasoning

**会议**: NeurIPS 2026  
**arXiv**: [2605.08271](https://arxiv.org/abs/2605.08271)  
**代码**: [https://github.com/MAGIC-Video/MAGIC-Video](https://github.com/MAGIC-Video/MAGIC-Video)  
**领域**: VLM Reasoning  
**关键词**: 超长视频推理, 具身与生活记录, 多模态记忆图, 叙事记忆链, 个性化PageRank  
**网页版**: [https://papernotes.org/NeurIPS2026/vlm_reasoning/bridging_modalities_spanning_time_structured_memory_for_ultra_long_agentic_video/](https://papernotes.org/NeurIPS2026/vlm_reasoning/bridging_modalities_spanning_time_structured_memory_for_ultra_long_agentic_video/)  

## 一句话总结
针对跨越数天至数月的超长视频理解，提出免训练框架 MAGIC-Video，通过多模态记忆图与时序叙事记忆链实现跨模态与跨时序事实的高效检索与智能体多轮推理。

## 研究背景与动机
第一人称生活记录（egocentric life-logging）、全天候直播与安防监控等超长视频往往持续数天、数周甚至数月，蕴含了实体状态随时间演进、习惯性行为周期性复现以及跨日活动规划与执行等高价值时空线索。然而，即便拥有百万级上下文窗口（million-token context window）的最前沿多模态大模型，其输入帧预算在密集采样下也仅能覆盖数十分钟的视频内容；面对动辄几十小时至上百小时的视频流，直接喂入上下文会迫使模型进行极端下采样，导致绝大部分关键时空证据在推理前即被丢弃。

为突破上下文限制，业界普遍转向离线构建外部记忆并在推理时按需检索的增强方案（如 WorldMM、EGAgent 等智能体或记忆系统）。然而，现有记忆系统在超长视频下面临两大核心瓶颈：其一是跨模态检索的割裂性，各模态通常被分散在异构存储空间中或通过独立的检索工具调用，缺乏统一的图结构在单次遍历中直接连通文本描述与视觉片段，难以处理需要联合激活多模态证据的复杂查询；其二是自底向上的层级聚合会抹除跨天细粒度细节，自底向上的窗口总结随着粒度变粗，会将特定实体的单次出现或活动的演化细节抽象为泛化描述，缺乏自顶向下的长程脉络提炼，导致跨天展开的事件在检索时要么丢失细节，要么碎片化分散在各处。

针对上述矛盾，超长视频记忆系统必须兼顾单时刻跨模态证据的统一可达性与跨时间长程演化线索的紧凑表达。**核心 idea：构建包含四类节点与六类显式时空/跨模态边的多模态记忆图（MMG），结合自顶向下抽取实体传记与多日事件的叙事记忆链（NMC），在线通过跨模态个性化 PageRank 与叙事事实注入驱动智能体多轮推理。**

## 方法详解

### 整体框架
MAGIC-Video 是一个免训练（training-free）的结构化记忆系统，分为离线记忆构建与在线智能体检索推理两个阶段。在离线阶段，系统首先对原始超长视频进行预处理，提取多粒度字幕（30秒、3分钟、10分钟、1小时）、命名实体、语义三元组、片段级视觉嵌入以及 BM25 索引；随后并行构建多模态记忆图（MMG）与叙事记忆链（NMC）。在在线阶段，针对输入问题与可选的时间戳约束，控制器驱动智能体交互循环，交替执行跨模态 PPR 检索与叙事链混合匹配，动态聚合时序证据并由推理主干模型生成最终答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始超长视频 (数天/数周)"] --> B["离线多粒度特征提取<br/>ASR转录 + 视觉字幕 + 实体/三元组抽取"]
    B --> C["多模态记忆图构建<br/>4类节点 + 6类类型化时序/跨模态边"]
    B --> D["叙事记忆链提取<br/>实体传记主题链 + 跨天活动事件链"]
    E["用户时空推理查询 q (时间约束 t)"] --> F["智能体检索循环<br/>多轮控制器调度"]
    C --> G["跨模态 PPR 检索<br/>视觉与文本多通道重置向量传播"]
    D --> H["叙事记忆链注入<br/>关键词命中 + 语义相似度两级筛选"]
    F --> G
    F --> H
    G --> I["时序证据融合与去重<br/>多模态上下文排序与上下文构建"]
    H --> I
    I -->|补充检索| F
    I -->|终止提交| J["推理主干模型答案生成<br/>Qwen3.5-Flash 端到端输出"]
```

### 关键设计

**1. 多模态记忆图构建：打破模态割裂的异构拓扑空间**
传统图检索系统（如 HippoRAG）往往仅处理纯文本节点，且跨模态检索往往依赖各模态的独立索引路由。MMG 将所有视频线索统一编码为一个统一异构图 $\mathcal{G} = (\mathcal{V}, \mathcal{E})$。图包含 4 种节点类型：剧集节点 Episode（30秒、3分钟、10分钟、1小时层级字幕）、视觉片段节点 Visual-clip（16帧采样后由 VLM2Vec 编码的 3584 维向量）、实体节点 Entity（正则化命名实体）以及语义节点 Semantic（带时间戳的 OpenIE 三元组）。为在单次图游走中实现跨模态跃迁，图定义了 6 类强语义与时空边：
- `mentioned_in`：实体指向提及它的剧集字幕；
- `co_clip`：同时间窗口内剧集字幕与视觉片段的双向关联；
- `appeared_in`：实体直接指向视觉片段的跨模态捷径（由 `mentioned_in` $\to$ `co_clip` 复合生成）；
- `has_property`：实体连接以其为主语或宾语的语义三元组；
- `temporal_next`：同粒度相邻剧集之间的时序后继边，附带随时间间隔衰减的权重 $w = \frac{1}{\Delta t_{\text{sec}} + 1}$；
- `contains`：粗粒度剧集指向其包含的细粒度剧集的包含边。
文本嵌入仅计算在剧集和语义节点上，实体和视觉片段节点作为无文本嵌入的 PageRank 拓扑桥梁，使得来自文本查询的权重流能够自然经由 `mentioned_in` 和 `co_clip` 流入视觉片段，或经由 `appeared_in` 流入语义事实。

**2. 叙事记忆链提取：自顶向下凝炼长程实体传记与活动事件**
针对单纯自底向上层级聚合中实体细节被抹杀的问题，NMC 采用自顶向下的大模型提取管线，离线构建两类跨时序事实链。第一类是实体主题链（Topic Chains）：筛选在语义三元组中高频出现的实体，聚合所有提及该实体的 30 秒片段，提示 LLM 提取按时序严格排序的实体活动事实集合 $\mathcal{N}_e = \{(t_i, f_i)\}_i$；第二类是跨天事件链（Event Chains）：首先从 10 分钟粗粒度字幕中提炼每日核心活动，再由 LLM 跨天识别具有演进关系或周期复现的长程活动主线（例如备料、烘焙与装饰蛋糕构成的多日烘焙主线），最后使用局部 30 秒细粒度字幕进行细节扩充，输出包含明确时间段、步骤描述与关键实体的事件序列 $\mathcal{S}_k = \{(t_j^{\text{start}}, t_j^{\text{end}}, d_j)\}_j$。

**3. 跨模态 PPR 检索：融合多通道种子的图相关性扩散**
在线处理查询 $q$ 时，系统首先过滤出时刻 $t$ 之前的子图 $\mathcal{G}_{\le t}$。为了充分利用查询中的多模态线索，MMG 构造了三通道复合重置向量 $\mathbf{r} \in \mathbb{R}^{|\mathcal{V}|}$：
$$
\mathbf{s}^{\text{text}}(q) = \alpha \mathbf{s}^{\text{cap}}(q) + (1-\alpha) \mathbf{s}^{\text{BM25}}(q), \qquad \mathbf{r} = \gamma \mathbf{s}^{\text{vis}}(q) + (1-\gamma) \mathbf{s}^{\text{text}}(q)
$$
其中 $\mathbf{s}^{\text{cap}}$ 为基于 Qwen3-Embedding-4B 的文本稠密相似度，$\mathbf{s}^{\text{BM25}}$ 为关键词稀疏匹配分，$\mathbf{s}^{\text{vis}}$ 为利用 VLM2Vec 文本侧将 $q$ 投射到 3584 维向量空间后与视觉节点计算的图内跨模态种子相似度。向量经最大值归一化后执行无向个性化 PageRank 幂迭代：
$$
\boldsymbol{\pi} = d \tilde{A}^\top \boldsymbol{\pi} + (1-d) \mathbf{r}
$$
最终节点的排序结合了拓扑稳态概率与语义相似度以打破拓扑邻近但语义偏离节点的平局：
$$
\text{score}(v) = \pi(v) \cdot \frac{\cos(\mathbf{q}, \mathbf{e}_v) + 1}{2}
$$
视觉和实体节点由于没有文本嵌入，默认按其拓扑收敛分数 $\pi(v)$ 直接排序，保证了多模态证据的直接召回。

**4. 叙事事实在线注入与智能体多轮控制：跨维度证据动态聚合**
在每轮 PPR 检索的同时，系统激活 NMC 事实注入通道。候选链需先通过锚定条件（其实体或时间区间在当前轮 PPR 召回的 30 秒片段中出现），随后进行两级准入：Tier 1 基于关键词实体正则匹配直接入选，Tier 2 基于查询向量与叙事链全局内容的余弦相似度阈值填补剩余预算。召回内容经时间窗口剪枝与局部去重后，格式化为带有类型标签的时序混合上下文：
$$
\mathcal{C} = \text{TimeOrdered}\left(\bigcup_{r=1}^R \mathcal{P}_r \cup \mathcal{F}_r \cup \mathcal{T}_r \cup \mathcal{H}_r\right)
$$
其中包含剧集字幕 $\mathcal{P}$、视觉帧 $\mathcal{F}$、语义三元组 $\mathcal{T}$ 与叙事事实 $\mathcal{H}$。智能体控制器（gpt-oss-120b）阅读当前上下文，自主决定是继续发出下一轮探索性检索查询 $q_{r+1}$ 还是终止检索，并在达到上限（最多 5 轮）或提交答案时，由推理主干（Qwen3.5-Flash）阅读全部上下文生成确定性答案。

## 实验关键数据

### 主实验
在代表性的超长视频理解评测集 EgoLifeQA（7天连续第一人称视角生活记录，51.9小时）与 MM-Lifelong（Month子集，涵盖51天共105.6小时长直播视频）上，MAGIC-Video 均取得了大幅超越现有长上下文模型、RAG 以及前沿智能体基线的成绩。

| 数据集 | 指标 | MAGIC-Video (本文) | 前期最强基准 | 增益 |
|---|---|---|---|---|
| EgoLifeQA (Overall) | MC 准确率 (%) | **67.6** | 57.5 (EGAgent-Gemini 2.5 Pro) | +10.1 |
| EgoLifeQA (EntityLog) | MC 准确率 (%) | **67.2** | 54.4 (EGAgent-Gemini 2.5 Pro) | +12.8 |
| EgoLifeQA (TaskMaster) | MC 准确率 (%) | **74.6** | 74.6 (EGAgent) / 60.3 (WorldMM) | +14.3 (vs 同骨干) |
| Ego-R1 (Avg.) | MC 准确率 (%) | **64.7** | 57.3 (WorldMM-Qwen3.5-Flash) | +7.4 |
| MM-Lifelong (Month) | GPT-5 Judge 准确率 (%) | **24.5** | 18.6 (ReMA-GPT-5) | +5.9 |
| MM-Lifelong (Causal Reasoning) | 准确率 (%) | **29.4** | 15.4 (GPT-5 Mini) / 7.9 (长视频SOTA) | +14.0 |
| MM-Lifelong (Temporal Reasoning)| 准确率 (%) | **27.1** | 13.9 (VideoChat-Flash-7B) | +13.2 |

### 消融实验
在独立检索基线（IR Baseline，模拟 WorldMM 的多模态异构通道架构）基础上，逐步叠加多模态记忆图（MMG）与叙事记忆链（NMC）的累加消融结果如下：

| 配置 | EgoLifeQA (准确率 %) | Ego-R1 (准确率 %) | MM-Lifelong (准确率 %) | 说明 |
|---|---|---|---|---|
| 独立检索基准 (IR Baseline) | 56.0 | 57.3 | OOM (超内存崩溃) | 分立多模态索引，在MM-Lifelong因索引重复加载内存爆仓 |
| + 多模态记忆图 (MMG) | 64.4 (+8.4) | 61.3 (+4.0) | 21.4 (恢复运行) | 统一图拓扑与跨模态PPR，消除冗余并大幅增强实体与视觉检索 |
| + 叙事记忆链 (NMC, 完整系统) | **67.6** (+3.2) | **64.7** (+3.4) | **24.5** (+3.1) | 注入跨天实体传记与长程活动脉络，双模块互补达到最优性能 |

### 关键发现
- **跨模态连接极大赋能多模态定位任务**：在细分子任务分析中，MMG 在 EntityLog (+12.0) 和 EventRecall (+11.1) 上增益最显著，其核心机制在于通过 `mentioned_in` $\to$ `co_clip` 显式边，使得一次 PPR 扩散即可同时召回文本实体与关联的视觉关键帧。
- **叙事链有效解决长时程跨天推理瓶颈**：NMC 触发分析表明，在命中叙事链（Any）的问题子集上，EgoLifeQA 获得了 +5.6 的纯增益；在兼具主题与事件链（Both）的复杂查询下，增益达到 +11.1（EgoLifeQA）与 +20.0（Ego-R1），有效补齐了跨天事件演化中的信息缺失。
- **图存储拓扑整合显著降低内存与搜索开销**：在长达51天的 MM-Lifelong 上，传统分立式 HippoRAG 架构因在每个广播和粒度上重复缓存图与实体导致 128GB 主机内存爆仓（OOM），而 MMG 通过将所有时间粒度整合入单图并利用时间过滤剪枝，不仅将内存稳定控制在单图数百兆（~523MB pkl），更以略少于基线的检索轮次（3.33 vs 3.49 轮）达成更优推理。

## 亮点与洞察
- **模态共图与类型化捷径设计**：将视觉片段作为与剧集文本平级的图节点，通过 `appeared_in` 与 `co_clip` 等显式边定义拓扑扩散通道，让经典的无向 Personalized PageRank 具备了原生的跨模态联想能力，摆脱了以往多智能体在异构独立索引间来回调度切换的高昂成本。
- **自顶向下叙事提炼对冲底层信息稀释**：敏锐地指出了超长视频领域纯粹依赖层级摘要（bottom-up summarization）的致命盲区（关键细粒度信息在逐层归纳中衰减），通过 LLM 离线自顶向下扫描提炼出的实体传记与多日事件链，充当了跨时空的全局“快速路”。
- **通用高效的可迁移图检索范式**：整套方法完全免训练，模块化解耦清晰，PPR 种子混合机制（BM25 + 文本向量 + 视觉向量）能够无缝迁移到具身智能机器人的持续环境记忆或长文本日志分析系统中。

## 局限与展望
- **受限于底层基础字幕质量**：检索扩散与自顶向下叙事提炼的质量上限严格取决于离线生成的 30 秒片段字幕，若初始字幕漏检特定细小目标或关键动作，图与叙事链将无法无中生有。未来可结合动态局部高分辨率二次视觉重检测机制。
- **离线构建限制了实时流式应用**：目前 MMG 与 NMC 均采用离线全量构建方式，无法直接支持边摄录边查询的持续流式流媒体输入。未来需研发支持在线单窗口增量更新图拓扑与叙事状态的动态记忆架构。
- **多轮检索注入引入上下文膨胀**：PPR 召回多模态内容与叙事链注入后，单题平均文本 Token 量提升了约 1.78 倍（从 3.5K 增至 6.2K），且视觉帧数增加到原来的 3.75 倍；在极端情况下（如 MM-Lifelong 中多链同时激发的长开放式问答），可能出现上下文冗余稀释核心信号的现象。

## 相关工作与启发
- **vs WorldMM**: WorldMM 维护异构的分立存储（剧集、语义、视觉独立建库），由智能体自主选择查询哪个模态通道，缺乏统一的拓扑扩散；本文将多模态元素纳入单一图结构，通过跨模态 PPR 单次遍历打通视觉与语义，并在超长视频上取得更稳定的检索表现。
- **vs EGAgent**: EGAgent 采用纯文本实体图外挂外部视觉搜索工具，面对跨天长程问题缺乏显式的长时序事件总结；本文引入首创的自顶向下叙事记忆链（NMC），并在统一记忆图上实现了更深度的多模态融合，EgoLifeQA 准确率超越其 10.1 个百分点。
- **vs HippoRAG / GraphRAG**: HippoRAG 等图检索技术专注于纯文本语料与双极图扩散；本文首次将视觉片段作为一级图节点引入 PPR 体系，并设计了时间衰减边与包含边，开辟了图检索算法在超长视频多模态推理中的新范式。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将视觉节点与类型化跨模态边引入图检索 PPR 体系，并提出互补的自顶向下叙事记忆链。
- 实验充分度: ⭐⭐⭐⭐⭐ 在 EgoLifeQA、Ego-R1 以及长达51天的 MM-Lifelong 三大长视频基准上进行了详实的对比与子任务消融，剖析深入。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，图文与公式对应清晰，附录提供了完备的工程统计与失败案例追踪。
- 价值: ⭐⭐⭐⭐⭐ 为超长视频理解、具身智能终身学习记忆与个人生活日志智能体提供了极具参考价值的免训练框架。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] VideoARM: Agentic Reasoning over Hierarchical Memory for Long-Form Video Understanding](../../CVPR2026/vlm_reasoning/videoarm_agentic_reasoning_over_hierarchical_memory_for_long-form_video_understa.md)
- [\[NeurIPS 2026\] VISD: Enhancing Video Reasoning via Structured Self-Distillation](visd_enhancing_video_reasoning_via_structured_self-distillation.md)
- [\[NeurIPS 2026\] Temporal Backtracking Search for Test-time Generative Video Reasoning](temporal_backtracking_search_for_test-time_generative_video_reasoning.md)
- [\[NeurIPS 2026\] SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning](spatialclaw_rethinking_action_interface_for_agentic_spatial_reasoning.md)
- [\[NeurIPS 2026\] A Benchmark for Omni-Modal Reasoning in Long Videos](a_benchmark_for_omni-modal_reasoning_in_long_videos.md)

</div>

<!-- RELATED:END -->
