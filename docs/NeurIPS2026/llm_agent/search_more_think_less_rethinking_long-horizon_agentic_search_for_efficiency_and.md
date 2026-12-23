---
title: >-
  [论文解读] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization
description: >-
  [NeurIPS 2026][LLM Agent][深度搜索智能体] 针对传统深度研究智能体依赖单线长链推理导致延迟高与泛化差的痛点，本文提出 SMTL 框架，以并行证据获取与动态规划重置替代串行思考，结合跨确定性检索与开放式研究的子图数据合成及 RLOO 强化学习，在 BrowseComp 等基准上大幅减少交互轮次并取得 SOTA 表现。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "深度搜索智能体"
  - "检索与推理效率"
  - "并行智能体工作流"
  - "图结构数据合成"
  - "强化学习后训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization

**会议**: NeurIPS 2026  
**arXiv**: [2602.22675](https://arxiv.org/abs/2602.22675)  
**代码**: [https://github.com/WoooooGen/SMTL](https://github.com/WoooooGen/SMTL)  
**领域**: LLM Agent  
**关键词**: 深度搜索智能体, 检索与推理效率, 并行智能体工作流, 图结构数据合成, 强化学习后训练  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and/](https://papernotes.org/NeurIPS2026/llm_agent/search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and/)  

## 一句话总结
针对传统深度研究智能体依赖单线长链推理导致延迟高与泛化差的痛点，本文提出 SMTL 框架，以并行证据获取与动态规划重置替代串行思考，结合跨确定性检索与开放式研究的子图数据合成及 RLOO 强化学习，在 BrowseComp 等基准上大幅减少交互轮次并取得 SOTA 表现。

## 研究背景与动机
近年来，深度研究智能体（Deep Research Agents）在处理需要长程探索的复杂信息检索任务中展现出强大潜力。主流范式通常通过堆叠单步推理链深度、延长与环境的交互轮次以及多步工具调用来提升任务成功率。然而，这种依靠“深度思考”逐步展开的线性探索模式导致严重的推理延迟与计算成本飙升。在面临大量多跳实体、多源线索交织的真实开放式检索场景时，模型花费了过多计算预算在逐轮纠错与串行查询重构上，形成了信息密度极低的交互轨迹。

更严峻的挑战在于长程检索任务的泛化瓶颈。现有智能体任务通常分裂为两类迥异的形态：一类是具有确定性事实答案的深度搜索任务（如 BrowseComp、GAIA、WebWalker），核心目标在于精确度（Accuracy）；另一类则是无固定标准答案的开放式深度研究任务（如 DeepResearch Bench），核心诉求是信息覆盖广度、逻辑深度与综合报告质量。现有的合成数据生成方案要么依赖于静态知识图谱或简单的易到难单向扩展，要么过度聚焦于某一类确定性 QA，缺乏对结构化线索交叉验证与多源综合探索的联合建模，导致单一智能体在两类场景之间难以兼顾。

针对这一根本矛盾，本文重新审视了长程智能体搜索中“算力应当花在模型端深度思考还是外部高效证据获取”的权衡。**核心 idea：提出“多搜少想”（Search More, Think Less, SMTL）框架，以并行子任务分解与并发工具调用替代串行推理，结合溢出触发的规划重置上下文管理机制，并通过基于多跳子图的统一数据合成管线联合监督微调与 RLOO 强化学习，实现高信息密度、低延迟且泛化两类检索场景的长程智能体。**

## 方法详解

### 整体框架
SMTL 框架由并行执行与动态重规划工作流、受限上下文管理机制、统一拓扑子图数据合成管线以及端到端两阶段训练配方构成。在推理执行阶段，面对复合检索任务，智能体首先脱离工具调用构建初始任务规划图，提取相互部分独立的子任务；随后在每个时间步并行下发可执行子任务并并发调用工具，将异构观测聚合进统一推理状态；每隔固定步数或在上下文溢出时进行动态重规划与上下文清空重置。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["复合搜索/研究任务 T"] --> B["初始任务规划构建<br/>分解为并发子任务集合"]
    B --> C["并行子任务分发与工具协同<br/>并发调用 web_search / crawl_page"]
    C --> D["异构观测聚合与推理状态更新<br/>s_t+1 = F(s_t, {a_t^(k)}, {o_t^(k)})"]
    D --> E{"是否到达规划周期或触发上下文溢出？"}
    E -->|周期更新 Δ=5| F["动态规划修正<br/>剪枝已完成项，重塑依赖"]
    E -->|上下文达 128K 上限| G["溢出触发强制规划重置<br/>压缩前序上下文，仅保留最新规划图"]
    E -->|继续执行| C
    F --> C
    G --> C
    C -->|达成终态判定| H["结构化答案生成 / 综合研究报告"]
```

### 关键设计

**1. 并行子任务执行与工具协同：以并发证据获取打破串行推理瓶颈**

针对传统系统单轮仅允许单次工具调用、检索方向试错周期长的问题，SMTL 将任务表示为显式子任务规划图 $G_{\text{plan}}^t$。在执行周期中，系统从待处理集合 $\mathcal{P}_t$ 中筛选出已满足依赖条件的并发就绪子任务集合 $\mathcal{E}_t \subseteq \mathcal{P}_t$。对于每个就绪子任务，并发触发底层原子工具：使用基于 Serper API 的 `web_search` 广度召回高质量 URL，同时结合使用以目标为引导（goal-conditioned）的 `crawl_page`（通过 Jina Reader 抓取并通过轻量 LLM 按子目标精准摘要，过滤无关页面冗余）。执行完毕后，系统将 $m$ 个并行的动作 $\{a_t^{(k)}\}_{k=1}^m$ 和多源观测 $\{o_t^{(k)}\}_{k=1}^m$ 聚合成统一推理状态：
$$s_{t+1} = \mathcal{F}(s_t, \{a_t^{(k)}\}_{k=1}^m, \{o_t^{(k)}\}_{k=1}^m)$$
这一机制使智能体在每一步交互中平均执行 3.5 次以上工具调用，大幅提升单步信息增益，使关键实体定位耗时缩减一半以上。

**2. 周期修正与溢出触发强制重置：维持超长上下文预算的鲁棒性**

并行工具调用虽然提高了信息获取效率，但在长程多跳任务中也导致观测 Token 极速膨胀，极易击穿模型的上下文窗口。SMTL 提出了分层上下文管理机制：正常情况下每隔 $\Delta=5$ 步执行一次周期性规划更新 $G_{\text{plan}}^{t+\Delta} = \mathcal{R}(G_{\text{plan}}^t, \mathcal{C}_t, \mathcal{P}_t, s_t)$，移除已完结子任务 $\mathcal{C}_t$ 并更新依赖项；当未决出答案且累积上下文触碰 128K 预算硬顶时，强制调用当前全部历史生成最新的浓缩规划状态，随后果断丢弃规划前的全部历史原始交互 Token，仅携带最新规划图开启下一阶段执行。这种“以规划图为锚点的有状态截断”既避免了死循环与上下文溢出，又保证了全局任务结构不丢失。

**3. 拓扑子图驱动的双轨数据合成：桥接确定性检索与开放式综合**

为了让智能体兼具两类不同任务的泛化能力，SMTL 提出了基于真实浏览轨迹与知识图谱的合成流水线。首先利用 TaskCraft 语料跨 12+ 现实领域提取多跳关联 URL，用 LightRAG 构建稠密知识图谱；以目标答案为中心通过有界宽度/深度的 BFS 抽取多跳子图，并特意构造引入环状交叉验证的拓扑结构（如两个 $(N+1)$ 步节点共享同一 $N$ 步父节点且互相依存）。针对深度搜索，自外向内逐层分层聚合生成具有多路交叉验证约束的事实问答；针对深度研究，则围绕整个子图生成跨多分支综合、对比与论证的开放式研报问题。合成出的轨迹经过规则硬拒绝与 LLM-as-a-judge（多维度质量评分）双重把关，确保高质量训练分布。

**4. 稳定高效的两阶段端到端训练：约束轨迹 SFT 与无偏 RLOO 强化学习**

模型训练基于 Qwen3-30B-A3B-Instruct 底座展开。在 SFT 阶段，深度搜索轨迹从 DeepSeek-V3.2 蒸馏，深度研究长篇轨迹从 GPT-5 蒸馏，并施加严格的过滤约束（上下文 $\le 64\text{K}$、平均单步工具调用 $\ge 3$、多条成功轨迹仅保留最短路径）。在 RL 阶段，针对标准 GRPO 优势估计存在的偏差问题，采用改进版 REINFORCE Leave-One-Out (RLOO) 算法，结合 Token 级损失函数与序列级重要性采样（Sequence-level Importance Sampling）修复训练引擎与推理引擎间的 Log-prob 失配；同时施加显式的环境超时截断与格式违背即时惩罚（工具格式错误立即终止且奖励归零），使得策略梯度专注于高质量搜索行为的探索。

## 实验关键数据

### 主实验
在主流深度搜索（Deep Search，pass@1）与深度研究（Deep Research Bench RACE，综合得分）基准上，SMTL 与代表性闭源商用模型、研究型系统及开源大模型智能体进行了全面对比。

| 模型 | 模型规模 / 架构 | BrowseComp (BC) | GAIA | Xbench-DS | WebWalker (WW) | DR-Bench RACE (Overall) |
|---|---|---|---|---|---|---|
| Claude-4.5-Sonnet | Closed-source | 19.6 | 71.2 | 66.0 | – | 39.9 |
| GPT-5 | Closed-source | 54.9 | 59.4 | – | 73.0 | 46.8 |
| OpenAI DeepResearch | Closed System | 51.5 | 67.4 | 26.6 | – | 47.0 |
| MiroFlow (GPT-5) | Research Workflow | 33.2 | 82.4 | 72.0 | 52.6 | 44.9 |
| WebSailor-32B | 32B Open Agent | 10.5 | 53.2 | 53.3 | 60.5 | 32.4 |
| WebShaper-32B | 32B Open Agent | 9.0 | 52.4 | 54.6 | 51.4 | 34.9 |
| MiroThinker-v1.0-30B | 30B Open Agent | 41.2 | 73.5 | 70.6 | 61.0 | – |
| Tongyi-DeepResearch-30B | 30B Open Agent | 43.4 | 70.9 | 75.0 | 72.2 | 45.7 |
| **SMTL-100 (Ours)** | 30B Open Agent | **43.6** | 74.8 | 80.0 | 74.9 | **45.9** |
| **SMTL-300 (Ours)** | 30B Open Agent | **48.6** | **75.7** | **82.0** | **76.5** | – |

### 消融实验
在超长程检索基准 BrowseComp 上，评估智能体在交互效率、交互步数预算与检索召回宽度（Top-$k$）上的影响。

| 配置 / 模型 | 平均交互步数 (Steps) | 平均单步工具调用数 (Avg. Calls) | 任务准确率 (BC Acc. %) | 相对 MiroThinker 步数缩减 |
|---|---|---|---|---|
| MiroThinker-v1.0-30B | 206.0 | 1.0 | 41.2 | 基准 (0.0%) |
| Tongyi-DeepResearch-30B | 75.2 | 1.0 | 43.4 | -63.5% |
| SMTL-100 (Top-5) | 60.4 | 3.5 | 44.6 | **-70.7%** |
| SMTL-300 (Top-5) | 150.7 | 3.7 | 48.6 | -26.8% |
| SMTL-100 (Top-4 Retrieval) | ~60 | 3.5 | 36.6 | — |
| SMTL-100 (Top-8 Retrieval) | ~60 | 3.5 | 41.8 | — |
| SMTL-300 (Top-8 Retrieval) | ~150 | 3.7 | 47.0 | — |
| SMTL-300 (Top-20 Retrieval) | ~150 | 3.7 | 48.6 | — |

### 关键发现
- **步数缩减与 Pareto 最优**：SMTL-100 仅需平均 60.4 步即可达到 44.6% 准确率，相较于单步单工具的 MiroThinker-v1.0（206 步，41.2%）减少了 70.7% 的交互轮次，且推理延迟降低最高达 2.6 倍；在准确率-交互步数曲线上全程处于 Pareto 前沿。
- **失败案例的预算瓶颈特性**：消融分析显示，成功案例的中位数步数并不会随最大步数上限（50 到 300）的放宽而增加，绝大部分成功样本早在上限前收敛；而失败案例的中位数步数严格贴合 $y=x$ 上限线。这证明智能体具备积极换路重试的探索韧性，步数增加主要挽救了深层多跳困难样本，而非模型理解错误导致的盲目循环。
- **检索广度（Top-$k$）的扩展红利**：扩大 `web_search` 的 Top-$k$ 候选从 4 扩展至 8 时准确率出现跃升（SMTL-100 从 36.6% 提升至 41.8% 以上），证明在受限轮次下，拓宽单步检索视野比单纯拉长多轮推理能够更经济地提高信息密度。

## 亮点与洞察
- **以证据并行替代深度思考**：将复杂检索的扩展轴从“长链单线推理（Test-Time Compute 在思维链上的硬堆叠）”转换为“广度并发取证”，从机制上解决了工具交互型 Agent 的高延迟痛点。
- **溢出触发的规划锚点重置**：巧妙利用长上下文中的显式重规划图替代复杂的外部无损内存数据库，在达到窗口硬上限时一键丢弃冗余交互、保留结构化状态继续运行，兼具实现简洁性与执行稳定性。
- **跨范式数据拓扑合成**：通过向多跳知识图谱注入环状依赖与双轨提问模板，同时打通了确定性事实问答与开放式研报生成的统一监督，消除了过去智能体在两类任务上的分化割裂。

## 局限与展望
- **外部搜索 API 的并发依赖**：高密度的并行搜索与页面抓取显著依赖于外部 API 服务（如 Serper、Jina）的高吞吐与低时延稳定性，若遭遇严苛的网络限速或反爬风控，吞吐优势可能受到制约。
- **多工具种类的局限性**：当前核心执行工具仅聚焦于 Web 检索与页面抓取摘要，未深入集成代码解释器（Code Interpreter）、多模态解析（PDF/图表视觉定位）等异构工具的协同调度。
- **未来方向**：可进一步将基于分支规划的并发探索推广至带有代码验证、数据分析的复合科学研究智能体，并在 RL 阶段尝试结合动态算力预算的自适应分支裁剪机制。

## 相关工作与启发
- **vs MiroThinker-v1.0 / Tongyi-DeepResearch**：后者主要遵循单轮单步串行推理交互，受限于累积推理步数和过长思维链；SMTL 证明每步平均 3.5 次工具调用的并发规划可带来更陡峭的效率收益曲线。
- **vs WebSailor / WebShaper**：前期合成数据多采用单向树状或易到难简单延展，缺少环状依存与开放式任务支持；SMTL 基于知识子图的环状验证拓扑和双轨问答生成能够同时赋能精确检索与综合研报。
- **vs Flash-Searcher**：SMTL 继承了并发 DAG 执行的设计灵感，但进一步突破至端到端 SFT + RLOO 强化学习后训练闭环，并建立了确定性与开放式研究的统一泛化评价。

## 评分
- 新颖性: ⭐⭐⭐⭐ [重新审视搜索与思考的权衡，提出并行化检索工作流与子图环状数据合成]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 6 大深度搜索与深度研究主流基准，详细剖析步数动态与检索拓扑消融]
- 写作质量: ⭐⭐⭐⭐⭐ [动机叙述逻辑自洽，框架清晰，消融实验论证有力]
- 价值: ⭐⭐⭐⭐⭐ [为降低长程 Deep Research 智能体推理延迟与高成本提供了极具工业落地价值的标准化范式]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)
- [\[NeurIPS 2026\] InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search](interlv-search_benchmarking_interleaved_multimodal_agentic_search.md)
- [\[NeurIPS 2026\] OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search](oases_outcome-aligned_search-evaluation_co-training_for_agentic_search.md)
- [\[NeurIPS 2026\] No More, No Less: Task Alignment in Terminal Agents](https://papernotes.org/NeurIPS2026/llm_agent/no_more_no_less_task_alignment_in_terminal_agents/)
- [\[NeurIPS 2026\] Consumer Search and Social Learning in Agentic Markets](consumer_search_and_social_learningin_agentic_markets.md)

</div>

<!-- RELATED:END -->
