---
title: >-
  [论文解读] Continual Learning Bench: Evaluating Frontier AI Systems in Real-World Stateful Environments
description: >-
  [NeurIPS 2026][LLM评测][持续学习] 提出了首个涵盖六大真实世界领域的持续学习基准 CL-Bench，通过隐式先验与概念漂移设计，结合无状态基线增益指标，严格隔离并评测了前沿前沿大模型系统的在线自适应能力。 构建能够通过序列经验在线自我提升的持续学习（Continual Learning）大语言模型智能体系…
tags:
  - "NeurIPS 2026"
  - "LLM评测"
  - "持续学习"
  - "LLM智能体"
  - "基准评测"
  - "增益指标"
  - "状态化环境"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_evaluation/continual_learning_bench_evaluating_frontier_ai_systems_in_real_world_stateful_e/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_evaluation/continual_learning_bench_evaluating_frontier_ai_systems_in_real_world_stateful_e/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Continual Learning Bench: Evaluating Frontier AI Systems in Real-World Stateful Environments

**会议**: NeurIPS 2026  
**arXiv**: [2606.05661](https://arxiv.org/abs/2606.05661)  
**代码**: [https://www.continual-learning-bench.com](https://www.continual-learning-bench.com)  
**领域**: LLM评测  
**关键词**: 持续学习, LLM智能体, 基准评测, 增益指标, 状态化环境  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_evaluation/continual_learning_bench_evaluating_frontier_ai_systems_in_real_world_stateful_e/](https://papernotes.org/NeurIPS2026/llm_evaluation/continual_learning_bench_evaluating_frontier_ai_systems_in_real_world_stateful_e/)  

## 一句话总结
提出了首个涵盖六大真实世界领域的持续学习基准 CL-Bench，通过隐式先验与概念漂移设计，结合无状态基线增益指标，严格隔离并评测了前沿前沿大模型系统的在线自适应能力。

## 研究背景与动机
构建能够通过序列经验在线自我提升的持续学习（Continual Learning）大语言模型智能体系统，已成为通用人工智能与长周期任务部署的核心诉求。当前无论是在长期交互中逐步熟悉代码库的代码智能体、在多轮交互中掌握复杂数据规律的分析智能体，还是依据反馈动态修正决策的临床预测系统，都高度依赖外部长时记忆检索、上下文动态压缩或测试时自适应训练等机制。然而，现有的评测协议大多严重简化了持续学习的真实内涵：长上下文评测往往退化为静态多文档问答或简单的事实检索召回；上下文压缩评估主要聚焦于信息无损度与计算开销；而测试时训练评测则多限制在给定训练-测试集监督微调的传统范式中。这些代理评测均无法衡量智能体能否在真实交互闭环中，从跨实例的序列经验里发现未知的环境隐式潜在结构并实现性能正向迁移。

这种评测缺失的核心矛盾在于基模型静态先验能力与在线经验学习增益的高度混淆。在传统基准测试中，任务实例彼此独立分布且考核离线预训练知识，能力极强的前沿基础模型无需任何在线经验积累即可凭借通用常识斩获高分，使得真实在线学习能力被强大的基模型能力所掩盖。此外，现存少数探索序列适应的工作大多局限于合成玩具环境或单代码领域，任务缺乏真实世界工作流所具备的复杂噪声、混杂因素以及动态概念漂移，导致评估结果无法反映前沿智能体在真实生产环境中的退化规律。

本文的切入角度是：必须从真实业务场景出发，从零构建具备可学习隐式结构与概念漂移的序列任务，并通过严格的无状态差分机制剥离基模型先验。**核心 idea：构建包含六大专家验证领域的持续学习评测基准 CL-Bench，设计必须通过序列交互方可推断的隐式潜在结构与概念漂移机制，并引入归一化增益指标（Normalized Gain）精确隔离智能体凭借在线状态积累获得的性能净提升。**

## 方法详解

### 整体框架
CL-Bench 评测流水线将智能体置于共享的长周期动态环境中，每个任务定义为一个包含 $N$ 个具体问题实例（Instance）的时序调度（Schedule）。智能体按顺序接收实例 $x_t$，通过多步环境动作（Step，如执行终端命令、发出 SQL 查询或调用预测工具）进行交互并获得环境反馈与即时奖励 $r_t$。评测系统并行记录智能体在状态化累积历史模式（Stateful, $s\!f$）与无历史独立重启模式（Stateless, $s\!l$）下的全流程表现，进而计算经验增益。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：多领域序列任务调度 Schedule<br/>包含 N 个有序实例与环境演进阶段"] --> B["三项任务准入设计<br/>学习余量 + 隐式共享结构 + 交互式反馈环"]
    B --> C["跨六大真实领域专家验证任务<br/>代码/频谱/流行病/数据库/德扑/销售预测"]
    C --> D["双轨评估与归一化增益度量<br/>状态化交互 vs 无状态基线差分计算"]
    D --> E["稳定性-可塑性权衡分解<br/>跨变体边界保留度与变体内自适应增益"]
    E --> F["输出：全景持续学习评测报告与 Pareto 边界"]
```

### 关键设计

**1. 三项任务准入设计：严格杜绝离线预训练偏见与无学习捷径**
为了确保基准测试评测的是真实的在线持续学习而非基模型离线常识记忆，CL-Bench 确立了三项不可违背的准入红线。第一是充足的学习余量（Headroom）：任何智能体在任务初始阶段的初始性能必须显著低于理论上限，要求任务的关键潜在结构为环境独有且绝不可能从通用语料离线恢复；第二是共享的隐式结构（Shared Latent Structure）：各实例之间必须共享能够被序列交互识别并复用的内在规律（如数据库混淆前缀与列含义映射、未观测射频信道的固定频段与带宽、对手策略的确定性规则等），且该规律绝不显式告知模型；第三是闭环学习机制（Learning Mechanism）：早期实例必须产生具有信息量的反馈（如报错日志、测试失败回溯、中间预测误差），使智能体能够调整假设并将经验转化为后续决策增益。该准入机制排除了将现有独立基准实例拼接成串的粗暴做法。

**2. 跨六大真实领域专家验证任务：覆盖异构环境与概念漂移**
CL-Bench 深入构建了六个形态各异的实际领域任务，每一类均经过至少两名领域专家在真实性、可复用知识及提升可见性三维度上的严格独立多轮校验。任务体系全面覆盖异构交互范式与概念漂移动态：
- **盲频谱监测（Blind Spectrum Monitoring, BSM）**：分析员对 168 MHz 频段进行 90 次射频扫描并维护可用信道表。信道发射机存在长期静默与突发激活，智能体必须从间歇信号中推断潜在固定信道中心频点和带宽。调度划分三阶段（宽带主导 → 窄带填充 → 全网格激活），要求智能体推断出固定的 13 信道先验，评价指标为占用频段预测的交并比（IoU，$r_{\max}=1.0$）。
- **代码库自适应（Codebase Adaptation）**：智能体在持久容器中依次修复来自 `tablib`（9 题）和 `tenacity`（10 题）的 19 个真实 GitHub 缺陷。关键学习在于复用模块拓扑、特定单测触发命令及代码风格，逐步缩减交互步数。奖励采用基于 40 步预算的步数效率比公式：
$$r = 1 - \frac{\text{steps\_to\_solve} - 1}{\text{max\_steps}}$$
未解决或超步数则为 0。
- **人群队列研究（Cohort Studies）**：面对虚构 VAS 综合征流行病，智能体作为流行病学家依序接入来自 5 项独立医学研究（HERALD、MERIDIAN、MOSAIC、FORGE、CADENCE）的 20 个实例数据库，并提供 36 个预定义患者群体的 12/24/36 个月生存概率。各队列存在采样偏差且特征列定义异构，智能体必须构建跨研究混杂因子的潜在混合模型，通过相对研究内平庸基准的平均 KL 散度信息增益进行评分（理论上限 $r_{\max}=0.162\text{ bits}$）。
- **数据库深度探索（Database Exploration）**：包含 10 个混淆命名数据表的 SQLite 数据库（涵盖办公、电子、乐器三类商品）。在第 20 题设置概念漂移（表结构重命名为 `_legacy`、新增 `prc_v2` 列、时间戳字段拆分）。系统依据每个问题消耗的探索 SQL 查询次数相比上限 15 次的比例计算效率奖励（$r_{\max}=1.0$）。
- **可剥削德州扑克（Exploitable Poker）**：智能体与三类具有确定性可利用策略的对手（跟注站 Calling Station、弃牌型 Fit-or-Fold、松凶 Loose-Aggressive）交手 120 手牌，筹码每手重置为 1000（大盲 10）。评测以大盲/手（bb/hand）的平均净收益为指标（专家策略上限 $r_{\max}=9.49\text{ bb/hand}$），并在阶段切换与重现中测试记忆保持与再次激活速度。
- **销售预测（Sales Prediction）**：面向三地家具零售商预测 75 个品类-地点-年份单元在未来 5 年的销售量。每轮仅暴露单店单年数据且存在虚假无关干扰列，智能体必须在 Mini-SWE 容器中逐步沉淀跨地域特征增长率的泊松广义线性模型代码与权重。以加权绝对百分比误差（WAPE Skill）计分：
$$r = 1 - \frac{\sum |\text{predicted} - \text{actual}|}{\sum |\text{actual}|}$$

**3. 双轨评估与归一化增益度量：彻底隔离经验提升与基模型能力**
传统累积奖励 $r^{sf}=\sum_{t=1}^N r_t^{sf}$ 会受到任务自身难度分布不均以及底层模型固有智商差异的剧烈干扰。为此，CL-Bench 为每个系统在每个实例 $t$ 上强制运行无状态独立对照组获得基线奖励 $r_t^{sl}$，定义该实例的净学习增益为 $g_t = r_t^{sf} - r_t^{sl}$。为抹平跨领域的绝对分值量纲，论文引入以模型自身无状态能力为基准的归一化增益 $\widehat{g}$：
$$\widehat{g} = \frac{\bar{r}^{sf} - \bar{r}^{sl}}{r_{\max} - \bar{r}^{sl}}$$
分母 $(r_{\max} - \bar{r}^{sl})$ 表示该模型在当前任务中理论上可供挖掘的“学习余量”（Headroom）。这种设计确保即使基模型原本极强或极弱，评测结果均统一落在“捕获了自身可用学习余量的百分比”这一客观尺度上。对于跨模型的绝对性能排名，论文采用外部固定基准（GPT-5.4 无状态 ICL 得分 $r_{\text{external}}$）定义归一化奖励 $\widehat{r} = (\bar{r}^{sf} - r_{\text{external}})/(r_{\max} - r_{\text{external}})$，保证排行榜的绝对独立性与稳定性。

**4. 稳定性-可塑性权衡分解：揭示长程记忆深层缺陷机制**
为了诊断智能体在序列任务中究竟是擅长跨环境保留通用模式，还是仅仅依赖局部变体内的快速拟合，CL-Bench 提出了正交的稳定性-可塑性分解数学框架。令调度中各实例在当前变体内的局部索引为 $i_t$，将全部 $N$ 个实例自然切分为变体边界集合 $\mathcal{B}=\{t: i_t = 0\}$（首实例，无任何当前变体反馈，全靠历史知识跨界迁移）与变体内集合 $\mathcal{W}=\{t: i_t > 0\}$（接收过变体内反馈）。对应的实例占比分别为 $f_\mathcal{B} = |\mathcal{B}|/N$ 与 $f_\mathcal{W} = 1 - f_\mathcal{B}$。在保持全任务统一学习余量分母的前提下，归一化增益被严格解耦为可加的两项：
$$\widehat{g} = \widehat{g}_{\text{stab}} + \widehat{g}_{\text{plas}} = f_\mathcal{B} \cdot \frac{\bar{r}^{sf}_\mathcal{B} - \bar{r}^{sl}_\mathcal{B}}{r_{\max} - \bar{r}^{sl}} + f_\mathcal{W} \cdot \frac{\bar{r}^{sf}_\mathcal{W} - \bar{r}^{sl}_\mathcal{W}}{r_{\max} - \bar{r}^{sl}}$$
通过该分解，若智能体死记硬背先前环境并产生负迁移，其 $\widehat{g}_{\text{stab}}$ 会呈现显著负值；反之若智能体灾难性遗忘早期经验，其性能将完全依赖局部自适应项 $\widehat{g}_{\text{plas}}$。

## 实验关键数据

### 主实验
论文对多款前沿大模型（Claude Sonnet 4.6、Claude Opus 4.7、GPT-5.4、Gemini 3.1 Pro、Gemini 3 Flash）配合不同持续学习架构（全上下文 ICL、ICL 记事本 Notepad、向量记忆库 Mem0、剧本演化系统 ACE、智能体框架 Claude Code 与 Codex）展开了全量评测。每个系统在每个任务上均独立执行 5 次完整 Rollout 并报告 95% 置信区间。

| 架构系统 | 底座模型 | 归一化奖励 Norm. Reward (%) | 归一化增益 Norm. Gain (%) | 全程调用成本 Cost ($) | 评测轮次 Runs |
|---|---|---|---|---|---|
| ICL | Claude Sonnet 4.6 | **22.3 ± 4.1** | **25.4 ± 3.6** | 30.4 | 5 |
| ICL | GPT-5.4 | 20.1 ± 9.1 | 20.1 ± 9.1 | 18.4 | 5 |
| Claude Code | Sonnet 4.6 | 19.0 ± 7.1 | 23.9 ± 5.7 | 38.6 | 5 |
| Mem0 | GPT-5.4 | 15.1 ± 6.4 | 20.2 ± 5.9 | 18.3 | 5 |
| ICL | Claude Opus 4.7 | 10.2 ± 4.4 | 19.5 ± 4.1 | 49.6 | 5 |
| ICL Notepad | GPT-5.4 | 8.0 ± 3.3 | 7.8 ± 3.0 | 14.3 | 5 |
| ICL | Gemini 3 Flash | 8.0 ± 4.7 | 16.4 ± 3.8 | 7.6 | 5 |
| Codex | GPT-5.4 | 6.6 | 14.6 | 27.2 | 1 |
| ACE | GPT-5.4 | 4.6 ± 2.7 | 8.6 ± 2.5 | 62.8 | 5 |
| ICL Notepad | Claude Sonnet 4.6 | 3.5 ± 5.7 | 18.2 ± 3.4 | 31.5 | 5 |
| ICL Notepad | Gemini 3.1 Pro | -0.2 ± 3.4 | 9.4 ± 3.0 | 13.3 | 5 |
| ICL | Gemini 3.1 Pro | -5.6 ± 4.1 | 6.2 ± 3.8 | 15.2 | 5 |

### 消融实验
为了进一步探究六大独立任务原生量纲下的能力分布与记忆系统的真实效果，下表汇总了部分代表性任务（盲频谱监测 BSM、数据库探索 DB、销售预测 Sales）在原生指标上的原始累积得分（Cumulative Reward）、净增益（Cumulative Gain）与对应开销：

| 评测任务 | 系统架构 | 底座模型 | 累积奖励 Cumul. Reward | 累积增益 Cumul. Gain | 单任务成本 Cost ($) |
|---|---|---|---|---|---|
| 盲频谱监测 (90 scans) | ICL | GPT-5.4 | **46.198 ± 1.001** | **26.437 ± 1.001** | 1.9 |
| 盲频谱监测 (90 scans) | Claude Code | Sonnet 4.6 | 44.282 ± 1.449 | 24.522 ± 1.449 | 10.4 |
| 盲频谱监测 (90 scans) | ACE | GPT-5.4 | 19.778 ± 0.009 | 0.017 ± 0.009 | 4.0 |
| 数据库探索 (40 queries) | Claude Code | Sonnet 4.6 | **22.053 ± 1.182** | **13.853 ± 1.182** | 3.3 |
| 数据库探索 (40 queries) | Mem0 | GPT-5.4 | 17.240 ± 1.300 | 12.907 ± 1.300 | 2.0 |
| 数据库探索 (40 queries) | ACE | GPT-5.4 | 7.853 ± 1.291 | 2.387 ± 1.291 | 8.8 |
| 销售预测 (12 instances) | ICL Notepad | Claude Sonnet 4.6 | **10.073 ± 0.095** | **5.790 ± 0.095** | 3.8 |
| 销售预测 (12 instances) | ICL | Claude Sonnet 4.6 | 10.018 ± 0.215 | 4.840 ± 0.215 | 3.0 |
| 销售预测 (12 instances) | ACE | GPT-5.4 | 6.116 ± 0.129 | 0.913 ± 0.129 | 8.4 |

### 关键发现
- **朴素上下文学习（ICL）出人意料地碾压专用记忆架构**：未经压缩的全上下文保留在归一化奖励（22.3%）与归一化增益（25.4%）上均拔得头筹，而专门构建结构化知识沉淀的 ACE 系统无论在增益（8.6%）还是开销（$62.8）上均严重落后，表明目前主流的手工检索与上下文演化机制往往引入大量误导性噪声和僵化先验。
- **即时局部反馈引发严重认知过度拟合**：在销售预测等长时序任务中，智能体极易受上一轮单点反馈的过度影响（例如根据单一品类的局部低估而全盘打平未来 5 年曲线），出现顾此失彼的局部震荡；而在数据库发生模式迁移（Concept Drift）后，依赖静态记忆库的系统顽固地继续发出失效的 SQL 模式，缺乏在线证伪和主动重构信念的能力。
- **流行病学队列推断展现前沿模型核心盲区**：在 Cohort Studies 任务中，所有参评模型的增益曲线几乎与无状态基线重合（徘徊在 0 附近），即使底座最强的模型也无法在面对混杂变量与异构列名时推断出全局潜变量结构，直接暴露出当前大模型在多源异构复杂科学因果归纳上的严峻短板。

## 亮点与洞察
- 创新性地引入了基于无状态独立对照组的“归一化增益指标”（Normalized Gain），成功从数理形式上彻底分离了智能体的“固有静态智力”与“序列在线学习增益”，解决了长期以来大模型评测中先验与自适应相互混淆的根本顽疾。
- 提出了基于任务变体边界的稳定性-可塑性正交分解（Stability-Plasticity Decomposition），能够精确量化智能体究竟是具备跨环境的持久知识保留迁移，还是仅在同构变体内做短视的瞬态过拟合。
- 揭示了前沿长程智能体的一个反直觉现象：更昂贵、更复杂的外部记忆检索架构（如 ACE、Mem0）反而不如无损保留上下文的朴素 ICL，为未来智能体记忆系统研发敲响了警钟。

## 局限与展望
- 任务序列时间跨度仍局限在几十个实例与数百步交互内，尚无法完全模拟生产环境中长达数月乃至数年的超长生命周期交互。
- 评测范围主要覆盖了基于上下文检索与提示词演化的黑盒记忆架构，尚未纳入口碑逐渐升温的测试时反向传播训练（Test-Time Training, TTT）与参数自适应方法。
- 基准对底层大模型的原生理解力门槛要求较高，导致小规模开源模型因完全无法理解复杂任务而无法显现微观的学习动态差异。

## 相关工作与启发
- **vs SWE-bench-CL**: SWE-bench-CL 局限于单一软件工程代码仓，且采用二元通过率作为指标，极易遇到饱和瓶颈；CL-Bench 拓展至六大多模态与跨学科真实业务场景，采用连续细粒度效率/精度指标和无状态差分增益，具备极宽的评测余量。
- **vs LifelongAgentBench / SkillLearnBench**: 现有终身智能体评测高度依赖预先定义的显式技能分类表（如预定义好的 SQL/Bash 原子工具），本质是显式技能拼接；CL-Bench 则强制要求智能体在完全未知的隐式潜在结构（Latent Structure）与概念漂移中自主摸索归纳，逼近无监督在线发现的本质。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 建立了首个以状态化隐式结构和增益指标为核心的真实大模型持续学习基准。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 6 大异构领域、12 种模型与记忆架构组合，全流程 5 次独立重复并提供置信区间。
- 写作质量: ⭐⭐⭐⭐⭐ 体系严谨，概念界定清晰，公式与实验分析层层递进。
- 价值: ⭐⭐⭐⭐⭐ 深刻揭示了专用记忆系统的缺陷与 ICL 的上限，为后续长程智能体与在线学习系统研发树立了标准标尺。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] BIRD-RL: Scaling Agentic Reinforcement Learning over Stateful Data-Centric Environments](https://papernotes.org/NeurIPS2026/llm_evaluation/bird-rl_scaling_agentic_reinforcement_learning_over_stateful_data-centric_enviro/)
- [\[NeurIPS 2026\] MLS-Bench: A Holistic and Rigorous Assessment of AI Systems on Building Better AI](mls-bench_a_holistic_and_rigorous_assessment_of_ai_systems_on_building_better_ai.md)
- [\[ICLR 2026\] SysMoBench: Evaluating AI on Formally Specifying Complex Real-World Systems](../../ICLR2026/llm_evaluation/sysmobench_evaluating_ai_on_formally_specifying_complex_real-world_systems.md)
- [\[ICLR 2026\] CyberGym: Evaluating AI Agents' Real-World Cybersecurity Capabilities at Scale](../../ICLR2026/llm_evaluation/cybergym_evaluating_ai_agents_real-world_cybersecurity_capabilities_at_scale.md)
- [\[ICLR 2026\] GDPval: Evaluating AI Model Performance on Real-World Economically Valuable Tasks](../../ICLR2026/llm_evaluation/gdpval_evaluating_ai_model_performance_on_real-world_economically_valuable_tasks.md)

</div>

<!-- RELATED:END -->
