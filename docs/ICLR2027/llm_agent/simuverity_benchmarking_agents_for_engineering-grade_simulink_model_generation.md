---
title: >-
  [论文解读] SimuVerity: Benchmarking Agents for Engineering-Grade Simulink Model Generation
description: >-
  [ICLR 2027][LLM Agent][Simulink 模型生成] 本文提出面向工程级 Simulink 模型生成的跨领域评测基准 SimuVerity，通过 10 个工程领域的 101 个任务、四类原生仿真测试场景与“三道准入门控 + 六维工程指标”的分层评估框架，揭示了当前最强智能体综合得分仅 42.86 且高度依赖原生仿真反馈。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "Simulink 模型生成"
  - "LLM 智能体评测"
  - "原生仿真验证"
  - "多维工程评估"
  - "MATLAB MCP"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SimuVerity: Benchmarking Agents for Engineering-Grade Simulink Model Generation

**会议**: ICLR 2027  
**arXiv**: [2610.02304](https://arxiv.org/abs/2610.02304)  
**OpenReview**: [https://openreview.net/forum?id=ecmL77OzWO](https://openreview.net/forum?id=ecmL77OzWO)  
**代码**: [https://github.com/SimuVerity/SimuVerity](https://github.com/SimuVerity/SimuVerity)  
**领域**: LLM Agent  
**关键词**: Simulink 模型生成, LLM 智能体评测, 原生仿真验证, 多维工程评估, MATLAB MCP  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation/](https://papernotes.org/ICLR2027/llm_agent/simuverity_benchmarking_agents_for_engineering-grade_simulink_model_generation/)  

## 一句话总结
本文提出面向工程级 Simulink 模型生成的跨领域评测基准 SimuVerity，通过 10 个工程领域的 101 个任务、四类原生仿真测试场景与“三道准入门控 + 六维工程指标”的分层评估框架，揭示了当前最强智能体综合得分仅 42.86 且高度依赖原生仿真反馈。

## 研究背景与动机
Simulink 是工业界广泛使用的系统建模、动态分析与控制验证环境。随着 LLM 智能体接入原生 MATLAB/Simulink 工具链（如 MATLAB MCP Server），智能体已经能够根据自然语言需求生成可执行的 `.slx` 模型，并通过运行仿真迭代修改。然而，工业工程实践真正关心的是模型在规定工况下是否满足精度、机理、鲁棒性与动态响应等严格要求，而不仅仅是“文件生成出来且没有报错”。

现有 Simulink 评测基准未能回答这一核心工程问题。像 SLGPT、SimuGen、SimuBench 等工作主要依赖两类浅层判据：一类检查模型交付与基本可执行性，另一类衡量候选模型与单一参考模型之间的结构或功能相似度。前者无法区分“能跑的空壳”与“合格的工程实现”；后者则把某一种特定拓扑当成唯一标准，既会误伤采用不同建模抽象但完全满足需求的合法实现，也会漏检那些长得像参考模型却存在致命控制或估算缺陷的候选方案。少数面向汽车控制的基准（如 ASWE-Bench）引入了需求级测试，但覆盖面局限于单一领域的软件控制逻辑。

随着智能体原生工具调用能力的成熟，构建不绑定单一参考拓扑、直接以原生仿真证据裁决工程合规性的跨领域基准成为可能。**核心 idea：为每个工程任务建立基于可复现参考运行的“可执行系统画像（executable-system profile）”，据此同步锚定自然语言需求规范与四类原生仿真场景，并通过“三道准入门控 + 六维加权几何平均评分”对候选 `.slx` 模型进行分层诊断。**

## 方法详解

### 整体框架
SimuVerity 将文本到可执行 Simulink 模型生成定义为“按规范构建（build-to-specification）”任务：智能体接收不含测试阈值与参考实现的自然语言工程规范，在隔离的 MATLAB/Simulink 环境中交付原生 `.slx` 模型，模块选型与子系统层次不受限制。评测流程先从重构的参考系统提炼可执行系统画像并生成任务规范，再通过四类任务专属原生仿真场景采集轨迹与物理量证据，最后经由三道准入门控与六维性能聚合输出综合分数和失效诊断。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["参考系统集合<br/>10 领域 101 任务"] --> B["可执行系统画像与规范构建<br/>锚定接口/机理/工况与提示词"]
    B --> C["隔离环境下的智能体建模<br/>交付原生 .slx 模型"]
    C --> D["四类原生仿真测试场景<br/>包络/交互故障/时序/机理因果"]
    D --> E["三道准入门控<br/>交付 -> 原生执行 -> 工程合格 G"]
    E -->|未通过| F["判为 0 分并定位门控失败"]
    E -->|全部通过| G["六维工程性能评分与诊断<br/>A/Q/M/C/R/D 加权几何平均"]
```

### 关键设计

**1. 可执行系统画像与规范构建：打通需求描述与独立验证的同源对齐**

现有基准直接拿参考模型图结构当真值，容易导致规范表述模糊或迫使智能体复刻单一拓扑。SimuVerity 的做法是先从公开工程示例、论文开源模型与专家自建模型中收集参考系统，解决依赖兼容性并暴露关键观测与控制接口，形成 10 个领域（电力电子与控制、机械、机器人、热力学、流体、汽车、电池、航空航天、通信、生物医学，每领域 9–11 题）共 101 个可复现任务。领域专家在统一协议下运行每个参考系统，构建基于可观测事实与仿真证据的可执行系统画像，完整记录系统边界、输入输出接口、物理机理、控制因果、工作范围与动态特性。

公开给智能体的自然语言提示词与后台评测脚本均严格派生自同一份系统画像，从而保证需求与评测接口一致；同时测试工况组合、阈值和评分逻辑对智能体完全隐藏，执行环境屏蔽外网并移除 MATLAB 自带示例目录与参考模型路径，防止智能体通过检索或记忆走捷径。

**2. 四类原生仿真测试场景：覆盖全工况、故障交互与物理因果**

只跑一次标称工况无法暴露模型在边界、扰动或开环投机（如硬编码轨迹回放）下的失效。SimuVerity 为 101 个任务设计了共 595 个正式原生仿真场景，按主测目标分为四类互补场景族：工作包络场景（205 个）检验标称运行、边界条件、参数/负载变化及外部扰动；交互与故障场景（189 个）检验多输入联合激励、复合工况、故障注入与正常/故障态切换；时序过程场景（79 个）检验启动、瞬态、稳定、事件先后顺序及故障清除后的恢复；机理与因果校验场景（122 个）检验所需物理通路、反馈闭环、控制关系和信号来源是否真实生效。所有场景均在原生 MATLAB/Simulink R2025a 运行时完成加载、图更新、编译与仿真，输出真实轨迹和工程物理量作为评分证据。

**3. 三道准入门控：剥离“能跑的空壳”与合格工程实现**

为了防止无实际功能的模型混入性能打分，评估器对候选模型 $x$ 依次施加三道准入门控：交付门控 $r_t^{\mathrm{del}}$ 检查是否输出目标 `.slx` 文件；原生执行门控 $r_t^{\mathrm{exe}}$ 检查模型能否完成原生加载、更新、编译和仿真；工程合格门控 $r_t^G$ 仅对已交付且可执行的模型生效，由专家按任务规范定义通过条件，要求必备功能角色存在、关键信号通路连通且能在正式场景中按约定输出有效评估证据。三道门控共同决定门控因子 $\Gamma_t(r_t^{\mathrm{del}}, r_t^{\mathrm{exe}}, r_t^G)$，任一门控失败即直接记 0 分，清晰区分“工程构建失败”与“合格后的性能不足”。

**4. 六维工程性能评分与诊断：用多对多证据映射与瓶颈敏感聚合防短板掩盖**

通过全部三道门控的模型会在六个工程维度上获得 0–100 分的向量 $\mathbf{v}_t = (v_t^A, v_t^Q, v_t^M, v_t^C, v_t^R, v_t^D)$，分别对应目标精度（A，适用 101 题）、输出质量（Q，101 题）、机理保真度（M，93 题）、控制与因果完整性（C，35 题）、工作域鲁棒性（R，101 题）以及动态响应与恢复（D，98 题）。每个任务维护场景、观测物理量与维度之间的多对多映射关系 $\mathcal{R}_t \subseteq \mathcal{S}_t \times \mathcal{K}_t \times \mathcal{P}$：原始物理量经任务专属效用函数归一化到 $[0,1]$ 后，按各维度聚合规则（在关键任务中采用最差工况或瓶颈敏感聚合）汇总为维度分，最终通过专家设定的任务权重做加权几何平均：

$$S_t(x) = \Gamma_t\left(r_t^{\mathrm{del}}, r_t^{\mathrm{exe}}, r_t^G\right) \prod_{d \in \mathcal{P}_t} \left(v_t^d\right)^{w_{t,d}}, \qquad \sum_{d \in \mathcal{P}_t} w_{t,d} = 1$$

采用加权几何平均而非简单算术平均的原因在于：任何关键维度的严重短板都会直接拉低总分，避免模型靠某一项高分掩盖致命工程缺陷；同时评估器会返回导致丢分的具体场景与物理量，支持细粒度失效诊断。

### 一个完整示例
以汽车领域任务 `XAUTO-07`（带再生制动的电驱桥系统）为例，规范要求耦合闭环电机控制、传动系与纵向整车动力学，涵盖高压电源、三相逆变器、永磁同步电机和有限质量车体负载，不得硬编码车速或转矩轨迹。评估器对其运行 5 个原生场景：标称启动与再生切换（主测 D）、降加速需求（M/C）、降再生制动（C/D）、中等需求循环（A/Q）以及非对称踏板激励（R）。

Claude Opus 4.8 Run 1 生成的候选模型依次通过交付、原生执行与工程合格门控（$\Gamma_t = 1$）。在六维打分中，转矩跟踪/估算误差（A）、转矩脉动与三相电流平衡及平顺性（Q）、启动与再生建立延迟（D）均拿满 100.00 分，工作域保持率（R）达到 99.90 分；但在机电耦合检验（M）上因较弱分量加权降至 78.25 分，在制动输入保真与制动响应（C）上降至 71.88 分。按该任务专家权重（A/Q/M/C/R/D 分别为 0.25/0.10/0.25/0.20/0.10/0.10）计算加权几何平均，最终得分为 88.03 分，同时明确指出机电耦合与制动响应是主要改进点。

## 实验关键数据

### 主实验
作者在隔离的 MATLAB/Simulink R2025a 环境中评测了 6 个主流智能体系统（模型 + 框架，每个任务独立跑 3 次取均值）。参考系统平均得分为 96.01 分，而最强智能体综合得分仅 42.86 分，6 个系统在统计上显著分为 4 个梯队（相邻梯队 Wilcoxon 检验 $p \le 0.012$）。

| 智能体系统 | 综合得分 | 交付率 | 可执行率 | G 门控通过率 | 端到端六维均值 (A / Q / M / C / R / D) |
|---|---|---|---|---|---|
| Claude Opus 4.8 + Claude Code | **42.86** | 94.72% | 86.47% | **76.90%** | 47.95 / 63.24 / 52.34 / 48.82 / 46.72 / 45.90 |
| GPT-5.5 + Codex | 41.72 | **98.68%** | **94.72%** | 75.58% | 48.80 / 61.94 / 56.34 / 44.87 / 46.05 / 44.81 |
| DeepSeek-V4-Pro + Claude Code | 28.40 | 97.03% | 88.12% | 61.39% | 36.08 / 49.31 / 38.05 / 38.57 / 33.75 / 33.93 |
| Qwen3.8-Max + Claude Code | 25.01 | 89.77% | 80.86% | 53.80% | 31.24 / 42.20 / 34.62 / 29.15 / 29.77 / 32.41 |
| GLM-5.3-Flash + Claude Code | 4.98 | 96.04% | 48.18% | 13.20% | 7.03 / 9.72 / 7.25 / 8.92 / 7.02 / 6.60 |
| Qwen3.8-27B-FP8 + Claude Code | 1.60 | 30.36% | 13.53% | 6.27% | 3.09 / 4.38 / 3.34 / 4.91 / 2.81 / 3.28 |
| Reference（101 个参考系统） | 96.01 | 100.00% | 100.00% | 100.00% | — |

在跨系统平均水平上，输出质量 Q（38.46）最高，而工作域鲁棒性 R（27.69）和动态响应与恢复 D（27.82）最低；即便仅看通过 G 门控的合格样本（Post-G），Opus 4.8 与 GPT-5.5 在 A/M/C/R/D 上仍普遍徘徊在 53–72 分区间，说明过门控后仍有显著的工程性能缺口。

### 消融实验
为验证工具接口与原生仿真反馈的作用，作者在 10 个领域各选 1 道 Opus 4.8 在 Full MCP 下表现优秀的任务，对比移除仿真调用的 No-Simulation MCP 与完全移除 MCP、仅保留无状态命令行批处理的 Batch-only 条件（3 次运行均值）：

| 工具条件 | 交付率 | 可执行率 | G 门控通过率 | 综合得分 | 相对 Full MCP 变化 |
|---|---|---|---|---|---|
| Full MCP | 100.00% | 100.00% | 100.00% | **78.46** | — |
| No-Simulation MCP | 53.33% | 33.33% | 13.33% | 7.88 | -70.58（10/10 题下降，$p=0.002$） |
| Batch-only | 60.00% | 50.00% | 40.00% | 18.23 | -60.23（8/10 题下降，$p=0.010$） |

同时，针对 Opus 4.8 Run 1 已交付的 95 个模型，专家按拓扑与抽象层次划分三类结构关系，检验结构相似度能否代理工程性能：

| 与参考模型的结构关系 | 样本数 $n$ | G 门控通过率 | 端到端均分 | Post-G 均分 | 进入前 25% 数 | 0 分样本数 |
|---|---|---|---|---|---|---|
| Reference-Aligned（参考对齐） | 39 | 87.18% | 52.13 | 59.80 | 12 | 7（含 2 个过 G） |
| Partially Similar（部分相似） | 43 | 83.72% | 44.05 | 52.61 | 9 | 10 |
| Structurally Distinct（结构迥异） | 13 | 69.23% | 42.37 | **61.20** | 3 | 4 |

### 关键发现
- **浅层交付远不等于工程合格**：全部运行平均交付率达 84.43%、可执行率 68.65%，但工程合格门控 G 通过率仅 47.85%。例如 GLM-5.3-Flash 交付率高达 96.04%，最终得分却只有 4.98。
- **结构相似度无法可靠排序工程性能**：过 G 门控后，“结构迥异”组的均分（61.20）反而高于“参考对齐”组（59.80），且前 25% 高分模型有一半（12/24）并非参考对齐（如 `XMECH-11` 和 `XAERO-07` 用集总方程替代物理网络拿到 85.10 和 80.07 分）；反之有 7 个参考对齐模型得 0 分（如 `XMECH-10` 与 `XCOMM-01` 拓扑神似却完全失能）。
- **跨领域呈现三类瓶颈模式**：分析 Opus 4.8 发现，电力电子与流体领域主要卡在合格率（G 通过率低但过 G 后分高），电池与航空航天卡在过 G 后的多维性能（G 通过率 86.67%–90.00% 但 Post-G 仅 38.29–47.21），而机械与通信领域属于双重瓶颈。
- **高工程分不代表可读的框图布局**：在 Opus 4.8 Run 1 得分 $\ge 70$ 的 31 个模型中，专家判定 8 个存在严重视觉混乱。仅调整模块位置和走线而不改任何实现后，8 个模型的模块重叠率全部清零，跨线密度降低 22.7%–85.1%，7 个模型的走线绕行比下降。
- **评估器与人类专家高度一致**：两位领域专家盲评 30 个跨领域样本（加权 Cohen's $\kappa=0.90$），评估器分数与专家均分的 Spearman 相关性达 $\rho=0.94$（高于两位专家间的一致性 $\rho=0.87$），剔除 0 分样本后仍达 $\rho=0.88$。

## 亮点与洞察
- **用可执行系统画像解耦“需求正确性”与“拓扑唯一性”**：通过把自然语言规范和独立评测场景共同锚定到参考系统的可观测行为，而非锚定到参考 `.slx` 文件的图结构，既消除了参考泄露风险，又公平接纳了集总建模、信号级建模等合法工程替代方案。
- **三道门控 + 加权几何平均的分层诊断设计**：把“能否跑通”与“机理/鲁棒/动态是否达标”拆开统计，既能避免空壳模型拉偏维度均分，又能精准定位不同领域的真实短板（是卡在建模准入还是卡在参数与控制整定）。
- **反直觉但极具工程价值的布局审计**：论文专门对高分模型做了仅改坐标与走线的对照干预，证明当前智能体虽然能调通物理仿真，却几乎不关注框图可维护性，这一发现可直接迁移到 PCB、CAD、原理图等所有图形化工程生成任务的评测中。
- **工具消融量化了“闭环仿真反馈”的决定性作用**：保留全部建模与编译 MCP 工具、仅禁用仿真调用，综合分就从 78.46 断崖跌至 7.88，说明工程级建模本质上是“规范驱动建模 + 原生仿真验证 + 多工况反馈修正”的闭环过程，而非一次性文本生成。

## 局限与展望
- **依赖商业闭环工具链且评测开销大**：论文明确指出 SimuVerity 依赖原生 MATLAB/Simulink R2025a 及各领域专业工具箱，单次多场景原生编译与仿真耗时较长，限制了大规模高频评测和 RL 在线奖励训练的吞吐。
- **任务规模与评测框架解耦仍有限**：全集共 101 个任务（每领域 9–11 题），且主实验中 GPT-5.5 运行在 Codex 而其余 5 个模型运行在 Claude Code，评测对象是“模型 + 框架”整体，无法完全剥离模型能力与 agent harness 的贡献差异。
- **布局可读性尚未纳入正式自动评分**：视觉混乱分析目前仍是针对高分样本的事后专家审计，尚未将模块重叠、绕行比与跨线密度整合进自动化次级指标；未来可引入轻量静态布局打分，并探索并行化/缓存式仿真调度以加速评测。

## 相关工作与启发
- **vs SimuBench (Liang & Zhao, 2026)**：SimuBench 同样面向多领域文本到 Simulink 生成，但主要依赖基本可执行性与参考模型相似度；SimuVerity 用四类原生仿真场景和六维需求评分取代参考相似度，能有效识别“神似而失能”的伪高分模型。
- **vs ASWE-Bench (Abdalla et al., 2026)**：ASWE-Bench 在汽车控制领域引入了边界与时序仿真测试，但范围局限在单一领域的软件控制逻辑；SimuVerity 将需求级原生仿真验证扩展到 10 个跨学科物理与控制工程领域，并系统纳入了机理保真与因果检验维度。
- **vs SimuGen (Ren et al., 2025) & SLGPT (Shrestha & Csallner, 2021)**：二者分别侧重图像到框图重构与工具链缺陷发现，核心关注点是语法/连线正确性或编译器 bug；SimuVerity 聚焦端到端工程规范合规性，为工程智能体评测提供了更贴近工业验收的标准。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将“可执行系统画像 + 四类原生仿真 + 六维工程门控评分”系统引入跨领域 Simulink 智能体评测，切中参考相似度失效的痛点。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 6 个前沿智能体系统 3 次重复运行、Bootstrap 置信区间与显著性检验、专家盲评验证、结构关系分析、布局干预与工具消融，证据链扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰、图表与附录示例（如 `XAUTO-07` 完整算分过程）透明规范，工程细节与统计严谨度兼备。
- 价值: ⭐⭐⭐⭐⭐ 不仅为 Simulink 与物理系统建模智能体立下工业级标尺，其评估范式与闭环仿真发现对 CAD、电路等可执行工程生成领域也有直接借鉴意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] CLASHarness: Benchmarking Multi-Agent Conflict in Computer Use via a Controllable and Verifiable Generation Pipeline](clasharness_benchmarking_multi-agent_conflict_in_computer_use_via_a_controllable.md)
- [\[ICLR 2027\] The Next Challenge for Agentic Cybersecurity: A Realistic, Contamination-Free Reverse Engineering Benchmark](the_next_challenge_for_agentic_cybersecurity_a_realistic_contamination-free_reve.md)
- [\[ICLR 2027\] AgentBaton: Efficient Model Collaboration in Agentic Tasks](agentbaton_efficient_model_collaboration_in_agentic_tasks.md)
- [\[ICML 2026\] Rule2DRC: Benchmarking LLM Agents for DRC Script Synthesis with Execution-Guided Test Generation](../../ICML2026/llm_agent/rule2drc_benchmarking_llm_agents_for_drc_script_synthesis_with_execution-guided_.md)
- [\[ICLR 2026\] CoMind: Towards Community-Driven Agents for Machine Learning Engineering](../../ICLR2026/llm_agent/comind_towards_community-driven_agents_for_machine_learning_engineering.md)

</div>

<!-- RELATED:END -->
