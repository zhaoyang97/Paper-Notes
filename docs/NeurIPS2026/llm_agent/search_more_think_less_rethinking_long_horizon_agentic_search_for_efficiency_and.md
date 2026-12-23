---
title: >-
  [论文解读] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization
description: >-
  [NeurIPS 2026][LLM Agent][长程智能体搜索] 针对长程深度搜索智能体依赖串行深度推理导致的显存与延迟瓶颈，SMTL 提出以并行子任务执行与动态重规划替代传统单步链式搜索，结合跨任务合成数据与 RLOO 强化学习，在 BrowseComp 等基准上以减少 70.7% 的交互步数实现了 SOTA 性能。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "长程智能体搜索"
  - "并行证据获取"
  - "动态重规划"
  - "上下文管理"
  - "强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization

**会议**: NeurIPS 2026  
**arXiv**: [2602.22675](https://arxiv.org/abs/2602.22675)  
**OpenReview**: [https://openreview.net/forum?id=K5rru6CDQC](https://openreview.net/forum?id=K5rru6CDQC)  
**领域**: LLM Agent  
**关键词**: 长程智能体搜索, 并行证据获取, 动态重规划, 上下文管理, 强化学习  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and/](https://papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and/)  

## 一句话总结
针对长程深度搜索智能体依赖串行深度推理导致的显存与延迟瓶颈，SMTL 提出以并行子任务执行与动态重规划替代传统单步链式搜索，结合跨任务合成数据与 RLOO 强化学习，在 BrowseComp 等基准上以减少 70.7% 的交互步数实现了 SOTA 性能。

## 研究背景与动机
近年来以深度研究智能体（Deep Research Agent）为代表的系统通过大幅扩展推理深度和工具调用轮次，在复杂网络信息搜集任务中取得了显著突破。然而，现有工作普遍建立在「单步串行思考-单次工具调用」的线性反馈循环之上，随着探索视野拉长，智能体在模型侧内省和重复链式推理上耗费了巨额计算，导致推理延迟成倍激增且极易触碰上下文窗口上限。更严峻的是，搜索密集型场景的本质是信息获取瓶颈而非纯逻辑推导，单纯通过堆叠推理长度来换取检索覆盖率，展现出极低的信息获取密度与边际效益。

与此同时，长程智能体搜索在泛化维度面临着目标分裂的困境。现有基准主要割裂为两类：一类是以 BrowseComp、GAIA 为代表的确定性深度搜索（Deep Search），追求在海量实体与多跳关系中精准命中唯一真实答案，以 Pass@1 为绝对准则；另一类则是以 DeepResearch Bench 为代表的开放式深度研究（Deep Research），要求针对宏观议题开展长程文献聚合、多源交叉验证并撰写结构化报告。两类任务的监督信号和评估准则差异极大，导致绝大多数智能体往往专精于单一模式，难以兼顾确定性事实检索与开放式综合归纳。

本文的核心切入点在于重构搜索执行的拓扑结构：打破将检索退化为串行思维链附庸的传统范式，转向以规划驱动的并发信息搜集与状态迭代。**核心 idea：提出 SMTL（Search More, Think Less）框架，用并行子任务分解与并发工具协同替代深层串行内省，配合溢出感知重规划上下文管理，并基于全域知识图谱构建兼顾确定性事实与开放报告的跨范式合成数据飞轮，在端到端 SFT 与 RLOO 强化学习下实现长程搜索效率与泛化性的双重飞跃。**

## 方法详解

### 整体框架
SMTL 的核心理念是提升智能体单次交互中的「有效信息吞吐量」。给定复杂的长程复合任务，系统首先进行全局规划构建初始计划有向图，将大目标拆解为多个彼此关联但可独立并行的信息检索与验证子任务；在每个交互步，控制器并发派发就绪子任务调用外部工具获取证据，并将观测结果汇总融合进全局推理状态；每隔固定周期或检测到上下文濒临溢出时，触发动态重规划更新子任务拓扑，直至最终生成确定性答案或综合研究报告。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}%%
flowchart TD
    A["复合长程搜索任务输入"] --> B["初始计划构建<br/>解构为拓扑子任务集 G_plan^0"]
    B --> C["并行执行与工具协同<br/>并发调用 web_search / crawl_page"]
    C --> D["推理状态聚合更新<br/>s_{t+1} = F(s_t, {a_t^(k)}, {o_t^(k)})"]
    D --> E{"是否达到重规划周期<br/>或上下文溢出？"}
    E -->|是| F["动态重规划与上下文压缩<br/>G_plan^(t+Δ) = R(...) & 历史剪枝"]
    E -->|否| G{"子任务集合是否清空？"}
    F --> G
    G -->|未完成| C
    G -->|全部完成| H["最终答案 / 结构化研究报告输出"]
```

### 关键设计

**1. 初始计划构建：以并行执行路径为导向的任务分解**
传统搜索智能体往往在单线思维链中逐步推导下一步该搜什么，容易在初期误入歧途。SMTL 在执行任何外部工具调用前，先通过显式任务分解函数 $\mathcal{D}(T)$ 将复合任务 $T$ 转化为初始有向任务计划 $G_{\text{plan}}^{0} = (\mathcal{V}_{\text{sub}}, \mathcal{E}_{\text{dep}})$。每个节点代表一个具象的信息搜寻或验证子目标（如检索某实体背景、验证属性匹配关系、获取关键时间线），边则表征子任务之间的数据依赖约束。通过显式暴露任务结构中潜在的并发分支，智能体从第零步即确立了多线程探索骨架，为后续的高密度并行检索奠定拓扑基础。

**2. 并行执行与工具协同：高信息密度并发证据获取**
在每个时间步 $t$，智能体从待执行任务池 $\mathcal{P}_t$ 中筛选出所有前置依赖已满足的就绪子任务子集 $\mathcal{E}_t \subseteq \mathcal{P}_t$，并并发调用底层原子工具进行执行。底层工具集高度精简且专一，包括负责广度候选检索的 `web_search`（基于 Serper Google 搜索 API）与负责深度定向抓取的 `crawl_page`（基于 Jina Reader 爬取并通过 DeepSeek-V3.2 进行目标导向的目标摘要）。执行后，多路动作 $\{a_t^{(k)}\}_{k=1}^m$ 和多路观测 $\{o_t^{(k)}\}_{k=1}^m$ 经由统一状态更新函数更新当前全局推理状态：
$$s_{t+1} = \mathcal{F}(s_t, \{a_t^{(k)}\}_{k=1}^m, \{o_t^{(k)}\}_{k=1}^m)$$
这一机制使智能体在单一交互步内平均可触发 3.5 次工具调用，打破了传统单步单调用的吞吐瓶颈。

**3. 动态重规划与上下文管理：防漂移自愈与溢出感知压缩**
为解决并行检索中的结果不可控和长轨迹上下文爆炸问题，SMTL 引入了双重状态调控机制。首先是周期性动态重规划：系统默认每隔 $\Delta = 5$ 步调用重规划算子 $\mathcal{R}$，基于当前累计已完成集合 $\mathcal{C}_t$ 和推理状态 $s_t$ 对计划图进行更新 $G_{\text{plan}}^{t+\Delta} = \mathcal{R}(G_{\text{plan}}^t, \mathcal{C}_t, \mathcal{P}_t, s_t)$，及时剪除已证实无效的假设分支并动态引入新衍生子任务。其次是溢出感知压缩方案（Overflow-triggered Compression）：当上下文长度触碰 128K 预算上限且尚未推导出确切答案时，系统强制基于全量历史执行一次结构化重规划，将历史所有探索线索紧凑沉淀为最新计划与事实概要，随后彻底丢弃计划之前的冗长原始交互记录，智能体依托刷新后的紧凑计划继续推进，在恒定窗口内实现了事实上的无限长程上下文承载。

**4. 全域图拓扑跨范式数据构建：统一确定性与开放式研究**
针对单一场景微调无法兼顾 Deep Search 与 Deep Research 的矛盾，SMTL 提出基于真实交互轨迹图的合成管线。从 TaskCraft 跨越 12 个通用领域的真实多跳 URL 轨迹出发，利用 LightRAG 提取实体与属性构建互联知识图。通过受控随机游走与 BFS 抽取多跳子图，并强制引入环状依赖拓扑，要求智能体必须多路交叉验证。在子图之上同时合成两类数据：（1）确定性搜索数据：自外向内多层聚合生成具混淆校验的多跳 QA；（2）开放式研究数据：围绕核心实体及其多跳支撑子图构造综合性调研命题，利用强化工作流生成候选轨迹并通过规则硬过滤与 LLM-as-a-Judge 语义打分双阶段清洗，产出高连贯、多信源的示范轨迹。

### 损失函数 / 训练策略
SMTL 采用端到端两阶段训练范式：
- **监督微调（SFT）阶段**：在 Qwen3-30B-A3B-Instruct-2507 基座上进行。从 DeepSeek-V3.2 蒸馏 Deep Search 轨迹，从 GPT-5 蒸馏长文本综合能力极强的 Deep Research 轨迹。严格施加数据约束：单轨迹上限 64K tokens、平均单步工具调用数 $\ge 3$、且在成功轨迹中只保留交互长度最短的样本。采用 AdamW 优化器，初始学习率 $1.4 \times 10^{-5}$，余弦退火训练 3.5 个 epoch。
- **强化学习（RL）阶段**：采用改进的无偏优势估计器 RLOO（REINFORCE Leave-One-Out），引入类似 DAPO 的 Token 级损失，并结合序列级重要性采样矫正推训引擎的对数概率漂移。奖励函数以结果导向为主：最终答案经裁判评估正确得 1 分，错误得 0 分；若智能体产生格式非法或无效工具调用，则立即强制截断轨迹并惩罚赋予 0 分。同时严格过滤由网络超时或环境异常导致的伪负例轨迹，避免策略崩溃。设置学习率 $1 \times 10^{-6}$，每个样本滚动 8 条 on-policy 轨迹，上下文上限 128K，最多交互 120 轮。

## 实验关键数据

### 主实验
在确定性深度搜索基准（BrowseComp、GAIA、Xbench-DeepSearch、WebWalker-QA、FRAMES、SEAL-0）以及开放式深度研究基准（DeepResearch Bench RACE）上全面评测，SMTL 与现有闭源旗舰大模型、专有深度研究系统及前沿开源智能体对比结果如下：

| 模型分类 | 代表模型 / 系统 | BrowseComp | GAIA | Xbench-DS | WebWalker | DR-Bench (综合) | DR-Bench (深度) |
|---|---|---|---|---|---|---|---|
| 基座模型+工具 | GPT-5 | 54.9 | 59.4 | – | 73.0 | 46.8 | 44.5 |
| 基座模型+工具 | Claude-4.5-Sonnet | 19.6 | 71.2 | 66.0 | – | 39.9 | – |
| 商业深度研究系统 | OpenAI DeepResearch | 51.5 | 67.4 | 26.6 | – | 47.0 | 45.3 |
| 商业深度研究系统 | MiroFlow (GPT-5) | 33.2 | 82.4 | 72.0 | 52.6 | 44.9 | 49.3 |
| 开源智能体模型 | WebSailor-32B | 10.5 | 53.2 | 53.3 | 60.5 | 32.4 | 22.7 |
| 开源智能体模型 | WebDancer-QwQ | 3.8 | 51.5 | 40.0 | 47.9 | 35.9 | 28.5 |
| 开源智能体模型 | Tongyi-DeepResearch-30B | 43.4 | 70.9 | 75.0 | 72.2 | 45.7 | 44.2 |
| 开源智能体模型 | MiroThinker-v1.0-30B | 41.2 | 73.5 | 70.6 | 61.0 | – | – |
| **本文方法** | **SMTL-100 (Ours)** | **43.6** | **74.8** | **80.0** | **74.9** | **45.9** | **45.6** |
| **本文方法** | **SMTL-300 (Ours)** | **48.6** | **75.7** | **82.0** | **76.5** | **–** | **–** |

### 消融实验
交互效率对比（在最具挑战的长程基准 BrowseComp 上，统计平均助手步数、单步工具调用数与最终准确率）：

| 模型 | 平均步数 (Steps) | 单步工具调用数 | BrowseComp 准确率 (%) | 相对步数缩减 |
|---|---|---|---|---|
| MiroThinker-v1.0-30B | 206.0 | 1.0 | 41.2 | 基线 (0%) |
| Tongyi-DeepResearch-30B | 75.2 | 1.0 | 43.4 | -63.5% |
| **SMTL-100 (Ours)** | **60.4** | **3.5** | **44.6** | **-70.7%** |
| **SMTL-300 (Ours)** | **150.7** | **3.7** | **48.6** | **-26.8%** |

检索广度（Top-k 返回 URL 数）对 BrowseComp 准确率的影响消融：

| 配置 | Top-k = 4 | Top-k = 8 | Top-k = 20 | 结论与分析 |
|---|---|---|---|---|
| SMTL-100 | 36.6 | 41.8 | 43.6 | 窄窗口限制关键线索发现；扩至 8 显著跳升 |
| SMTL-300 | 43.8 | 47.0 | 48.6 | 检索宽度是比推理深度更高效的扩展维度 |

### 关键发现
- **步数锐减与精度提升的帕累托最优**：相比 MiroThinker-v1.0，SMTL-100 仅用其 29.3% 的步数（60.4 步对比 206.0 步）便实现了更高准确率（44.6% 对比 41.2%），端到端延迟降低至原来的 2.6 倍以内。消融分析表明，成功案例的中位数步数在扩大上限时几乎不增长，说明一旦搜索方向明确即可快速收敛；而失败案例往往是因为步数耗尽而非提前输出幻觉答案。
- **检索广度展现更优扩展律**：在固定步数下扩大搜索单次返回的 URL 数量（Top-k 从 4 增至 8 和 20），性能提升显著且边际成本极低。这证明增加单步外部证据的输入密度，相比于盲目延长模型内部单线推理链，是性价比远为优越的扩展轴线。

## 亮点与洞察
- **搜索执行范式由串行到拓扑并行的颠覆**：传统 Deep Research 往往将思维链（CoT）推理深度等同于智能体能力，SMTL 敏锐揭示出搜索瓶颈本质在于证据吞吐量；将单步单次工具调用升级为多子任务并行并发调用，使模型将算力真正花在处理外部证据而非反复自我纠结上。
- **动态重规划与上下文遗忘式重置的优雅融合**：长程任务触碰 128K 上下文是行业通病；SMTL 借助周期性重规划的中间状态，在达到上下文阈值时以刷新后的任务图进行冷启动重置，既保留了已解决和待解决的任务脉络，又彻底甩掉了历史冗余观测包袱。
- **通吃确定性问答与开放式研报的跨范式数据飞轮**：利用基于真实轨迹构建的实体知识图谱，通过拓扑抽取兼顾多跳环状逻辑 QA 和发散性报告生成，打破了开源社区中深搜智能体只能二选一的训练壁垒。

## 局限与展望
- **依赖预定义原子工具集**：当前底层工具仍严格固化为 `web_search` 和 `crawl_page` 两项，缺少运行 Python 解释器、下载处理 PDF/表格等多模态多工具协同能力，面对需要精细计算或跨文件审计的场景受限。
- **子任务并行依赖语言模型单次拆解的准确率**：初始计划若严重脱离真实网页分布，虽然具备 5 步一次的周期性重规划机制，但前几步的并行查询依然可能消耗无谓的网络带宽与上下文预算。
- **未来方向**：可进一步探索层次化分层智能体架构，将顶层宏观规划与底层轻量化高并发检索抓取彻底解耦，并结合多模态浏览（Vision-based Web Agent）实现视觉-文本混合并行探索。

## 相关工作与启发
- **vs MiroThinker-v1.0**: MiroThinker 依赖极深的长程交互与单步串行推理（在 BrowseComp 上动辄 200+ 步），单步信息密度低；SMTL 采用并行子任务并发抓取与重规划，以单步 3.5 次调用在 60 步内超越其准确率，推理耗时锐减 70% 以上。
- **vs Tongyi-DeepResearch-30B**: 通义智能体侧重单步串行深度交互与上下文扩展；SMTL 引入并发拓扑执行与溢出重置上下文管理，在 300 步长程设定下将 BrowseComp 分数从 43.4% 拔高至 48.6%，并在开放式研报评估中表现出更均衡的深度与指令遵循能力。
- **vs Flash-Searcher**: Flash-Searcher 探索了基于 DAG 的并行执行，但缺乏兼顾确定性事实问答与开放研报的图拓扑数据生成管线及大规模 RL 强化微调；SMTL 构建了端到端包含数据合成、SFT、Token 级 RLOO 的完整开源智能体基座方案。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 颠覆串行长程深搜范式，确立高密度并行证据获取与溢出感知重规划执行流。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 6 大 Deep Search 与综合 Deep Research 权威榜单，消融实验揭示了清晰的步数与广度规律。
- 写作质量: ⭐⭐⭐⭐⭐ 动机与痛点直指行业核心瓶颈，系统设计公式与算法流程完备。
- 价值: ⭐⭐⭐⭐⭐ 为开源社区构建高效率、低延迟的长程自主研究智能体提供了极具说服力的范本。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search](oases_outcome_aligned_search_evaluation_co_training_for_agentic_search.md)
- [\[NeurIPS 2026\] InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search](interlv_search_benchmarking_interleaved_multimodal_agentic_search.md)
- [\[NeurIPS 2026\] No More, No Less: Task Alignment in Terminal Agents](https://papernotes.org/NeurIPS2026/llm_agent/no_more_no_less_task_alignment_in_terminal_agents/)
- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[ICLR 2026\] Unlocking Long-Horizon Agentic Search with Large-Scale End-to-End RL](../../ICLR2026/llm_agent/unlocking_long-horizon_agentic_search_with_large-scale_end-to-end_rl.md)

</div>

<!-- RELATED:END -->
