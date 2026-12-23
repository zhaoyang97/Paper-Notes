---
title: >-
  [论文解读] JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution
description: >-
  [ICLR 2027][LLM Agent][智能体脚手架] 提出面向即时脚手架（Just-in-Time Harness）生成的专用元智能体模型 JIT-Agent，通过四模块可执行协议与「定制—修复—演化」三阶段训练，在推理时为任意冻结大模型按任务动态合成并演化执行脚手架，在 9 个基准上将 GLM-5.2 平均提升 +7.7 分、DeepSeek-V4-Flash 平均提升 +8.8 分，同时较成熟固定脚手架平均降低 36.0% API 成本。
tags:
  - "ICLR 2027"
  - "LLM Agent"
  - "智能体脚手架"
  - "即时生成"
  - "Harness 智能"
  - "在线演化"
  - "Evo-GDPO"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_agent/jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_agent/jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# JIT-Agent: Scaling Harness Intelligence via Just-in-Time Harness Evolution

**会议**: ICLR 2027  
**arXiv**: [2608.25593](https://arxiv.org/abs/2608.25593)  
**OpenReview**: [https://openreview.net/forum?id=K8auhusu7J](https://openreview.net/forum?id=K8auhusu7J)  
**代码**: [https://github.com/bingreeky/JIT](https://github.com/bingreeky/JIT)  
**领域**: LLM Agent  
**关键词**: 智能体脚手架, 即时生成, Harness 智能, 在线演化, Evo-GDPO  
**网页版**: [https://papernotes.org/ICLR2027/llm_agent/jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution/](https://papernotes.org/ICLR2027/llm_agent/jit-agent_scaling_harness_intelligence_via_just-in-time_harness_evolution/)  

## 一句话总结
提出面向即时脚手架（Just-in-Time Harness）生成的专用元智能体模型 JIT-Agent，通过四模块可执行协议与「定制—修复—演化」三阶段训练，在推理时为任意冻结大模型按任务动态合成并演化执行脚手架，在 9 个基准上将 GLM-5.2 平均提升 +7.7 分、DeepSeek-V4-Flash 平均提升 +8.8 分，同时较成熟固定脚手架平均降低 36.0% API 成本。

## 研究背景与动机
大语言模型智能体的实际能力从来不只取决于底层模型权重，而是由底座模型与将其接入闭环环境的智能体脚手架（Agent Harness）共同决定。脚手架控制着历史记忆的保留与压缩、局部规划指令的形成、工具与技能的动态暴露以及动作执行与验证恢复；即便是最强的底座模型，若套上不匹配的记忆机制或动作协议也会大幅失灵。近年来，Claude Code、Codex、OpenCode、Hermes 等工程化脚手架以及 Meta-Harness、AutoHarness、Harness-R1 等自动脚手架优化方法相继出现，它们通过从轨迹与反馈中搜索或编辑提示词、工作流图乃至完整脚手架代码，在编程、终端操作与网页交互上取得了显著提升。

然而，现有自动优化方法几乎都隐含了一个「提前编译（Ahead-of-Time, AOT）」假设：将脚手架视为一个持久化的静态产物，在经验流上离线搜索或在线修补出一个通用版本，寄希望于它能泛化到未来所有任务。这一假设在任务分布异构时面临根本矛盾——不同任务甚至同一类任务的不同实例对脚手架结构的需求截然不同：宽搜索任务受益于并行证据探索，终端任务偏好精简的串行 ReAct 循环，深度研究需要面向证据的工作记忆，而多步骤规划或文件批处理则需要带覆盖率约束或逐文件校验的状态机。试图用一套 AOT 脚手架通吃所有异构任务，不仅搜索空间庞大、轨迹积累成本高昂，而且难以契合新任务的实例级结构。

本文由此转向「模型即脚手架（Model-as-a-Harness）」的即时合成范式（Just-in-Time, JIT）：与其在测试前反复搜索一个通用脚手架，不如直接训练一个专用的脚手架智能模型，在看到具体任务后当场生成可执行、可修复、还能随任务流持续演化的定制脚手架。**核心 idea：将智能体脚手架形式化为固定协议约束下的「记忆—规划—动作—能力编排」四元组程序，并通过任务条件化定制（SFT + 效率感知 DPO）、有界错误修复轨迹学习以及 Evo-GDPO 在线演化三阶段训练出 JIT-Agent-27B，把脚手架的构造、修复与测试时演化内化为可迁移的模型能力。**

## 方法详解

### 整体框架
JIT-Agent 的核心是将非受限的智能体程序生成收束到一个统一、可组合的四模块可执行协议中，并让基于 Qwen3.6-27B 训练的元智能体按「定制—修复—演化」的生命周期学习生成与改进脚手架。推理时，JIT-Agent 接收任务规范、固定协议定义、当前任务可用的工具/技能注册表以及从脚手架档案库中检索出的少量历史高分参考，直接输出一个协议兼容的可执行脚手架，随后由任意冻结的底座大模型在该脚手架下闭环执行；在流式推理模式下，执行反馈还会保守更新档案库，使后续任务获得更强的参考起点。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    I["任务规范 + 固定协议 + 工具注册表"] --> D1["四模块可执行协议与 HarnessFactory 种子库<br/>M→P→F→A 统一接口与 13 个种子脚手架"]
    D1 --> D2["阶段一：任务条件化定制与效率感知 DPO<br/>教师合成 SFT + 奖赏/延迟/成本帕累托 DPO"]
    D2 -->|编译或运行失败| D3["阶段二：有界错误修复轨迹学习<br/>最多 2 轮结构化诊断与补丁模仿"]
    D3 --> D4["阶段三：Evo-GDPO 在线演化与双模式推理<br/>三通道解耦优势优化 + 静态/流式档案库演化"]
    D4 --> O["冻结底座执行器运行定制脚手架<br/>输出最终结果并按前沿规则更新档案库"]
```

### 关键设计

**1. 四模块可执行协议与 HarnessFactory 种子库：把异构智能体代码收敛为可生成空间**

直接让大模型从零生成任意智能体代码极易出现接口混乱、语法错误和不可控的运行时差异。为此，作者在原始生成空间中划定了逐层收窄的子集链 $\mathcal{G} \supseteq \mathcal{H}^{\mathrm{syn}} \supseteq \mathcal{H}_{\boldsymbol{\Pi}} \supseteq \mathcal{H}^{\mathrm{exec}}_{\boldsymbol{\Pi}}$，通过固定协议 $\boldsymbol{\Pi}$ 统一模块接口、生命周期、校验规则与共享执行内核。任何协议兼容的脚手架都被分解为四元组 $\mathbf{h}=(\mathbf{M},\mathbf{P},\mathbf{A},\mathbf{F})$，分别对应记忆（Memory）、规划（Planning）、动作（Action）与能力编排（Capability Orchestration）。

在单步运行时，四个模块按 $\mathbf{M}\!\rightarrow\!\mathbf{P}\!\rightarrow\!\mathbf{F}\!\rightarrow\!\mathbf{A}$ 的依赖顺序协同工作：记忆模块从不可变事件历史与可变控制器状态中构建当前上下文视图；规划模块基于任务与视图形成局部指令（无显式规划器时返回空指令以保持类型一致）；能力编排模块根据局部指令从工具、API、MCP 和高层技能注册表中激活当前所需子集；动作模块则更新控制器状态并发出下一步可执行调用或终止输出，由共享内核执行并追加到事件历史。基于该协议，作者重新实现了涵盖 ReAct、Plan-and-Execute、ReSum、Flash-Searcher、GAM、MemoBrain、AggAgent、OAgent、AgentFold、HiAgent、DeepAgent、ROMA 与 AOrchestra 在内的 13 个代表性脚手架，构成初始种子库 $\mathcal{B}_0$，既验证了协议的表达完备性，也为后续合成与演化提供多样化起点。

**2. 阶段一：任务条件化定制与效率感知 DPO：在保证协议合规的同时压低冗余开销**

为了让模型学会按任务结构定制脚手架而非死板套用模板，阶段一先借助更强的冻结教师模型，为来自多个智能体基准及合成环境的训练任务生成协议兼容的脚手架。生成时，系统会从种子库中按任务类型采样 3 个参考脚手架作为上下文，仅保留通过静态协议校验与实际执行检查的样本，用来对 JIT-Agent 做监督微调（SFT），赋予其基本的任务适配与代码合成能力。

然而，同样可执行的脚手架在任务质量与推理开销上差距悬殊。作者因此进一步在同一底座模型与相同随机种子下对比多个候选脚手架的多次采样平均表现（奖赏 $r$、延迟 $\ell$ 与货币成本 $\kappa$），只有当胜出者奖赏严格更高、延迟与成本均不退化且至少有一项效率指标严格更优时，才保留为偏好对 $\mathbf{h}^+ \succ_\tau \mathbf{h}^-$，并按综合差距 $\Delta_{\mathrm{val}}$ 加权执行以阶段一 SFT 模型为锚点的 DPO 优化：

$$\Delta_{\mathrm{val}}(\boldsymbol{\tau};\mathbf{h}^{+},\mathbf{h}^{-}) = \alpha_{r}(r^{+}-r^{-})+\alpha_{\ell}[\ell^{-}-\ell^{+}]_{+}+\alpha_{\kappa}[\kappa^{-}-\kappa^{+}]_{+}$$

这一设计使生成器在保持合法代码结构的前提下，天然倾向于产出更紧凑、少冗余调用的高效脚手架。

**3. 阶段二：有界错误修复轨迹学习：把编译与运行报错转化为短程自愈能力**

即便经过阶段一训练，模型生成的脚手架仍可能在实际部署时遭遇语法编译错误、接口签名不匹配、工具调用异常或运行时崩溃。若简单丢弃失败样本，模型就永远学不会在真实故障面前恢复执行。阶段二专门收集这些失败的脚手架，为每一份失败代码配对结构化诊断信息（记录具体报错与异常现场），再由教师模型提出确定性补丁并重新验证。

关键在于，作者只保留在最多两轮修补（$K^\star \le 2$）内即恢复为协议合法且可执行状态的轨迹，过滤掉那些需要推倒重写的灾难性失败。随后模型以任务上下文和完整的历史「脚手架—诊断」序列为条件，通过教师强制模仿学习生成高杠杆补丁。这种短程修复监督精准匹配部署时的计算预算约束，让 JIT-Agent 能用极小代价完成局部故障自愈。

**4. 阶段三：Evo-GDPO 在线演化与双模式推理：把测试时进化训练成内生策略**

仅有单次定制与修复还不够，真正的脚手架智能还需要能从不断壮大的历史档案库中吸收经验、持续突破当前最优前沿。阶段三提出演化组解耦策略优化（Evo-GDPO）：在每轮在线训练中，先从当前档案库检索高质量参考，取其中奖赏最高者（平局时依次按更低延迟、更低成本打破）作为在位基线 $(b_r, b_\ell, b_\kappa)$；接着由当前策略采样 $G>1$ 个候选脚手架，经过有界修复后在冻结底座上评测（修复后仍无效者记最低奖赏，且修复本身的延迟与成本计入开销）。为防止效率指标劫持任务正确率，三条通道被定义为：

$$R^{\mathrm{rew}}_{i}=r_{i}+\lambda_{\mathrm{evo}}[r_{i}-b_{r}]_{+},\quad R^{\mathrm{lat}}_{i}=\mathbb{I}[r_{i}\geq b_{r}][b_{\ell}-\bar{\ell}_{i}]_{+},\quad R^{\mathrm{cost}}_{i}=\mathbb{I}[r_{i}\geq b_{r}][b_{\kappa}-\bar{\kappa}_{i}]_{+}$$

延迟与成本收益仅在候选奖赏至少持平在位前沿（$r_i \ge b_r$）时才激活；随后三条通道在组内分别做独立归一化得到各自优势，再以奖赏主导的权重（$w_{\mathrm{rew}} > w_{\mathrm{lat}} + w_{\mathrm{cost}}$）加权汇总，并在批次归一化后接入带 KL 惩罚的截断 PPO 更新。每轮优化后，档案库采取保守前沿更新策略：仅保留奖赏不低于当前前沿且在奖赏、延迟或成本任一维度严格改进的脚手架。

部署阶段模型参数保持冻结，并提供两种推理模式：**静态推理**并行生成 $N$ 个候选脚手架并择优执行唯一一个（经有界修复后只跑一次环境交互，以极低生成代价换取多样性）；**流式推理**则在连续任务流中为每个任务从动态档案库检索参考、执行一次并按与阶段三相同的前沿规则决定是否将新脚手架入库，从而在不更新权重的情况下实现跨任务的经验复用与能力复利。

### 一个完整示例
以论文第 5.6 节展示的生成脚手架 **Palimpsest** 为例，当用户提交一个「发现联系人名片、筛选并标准化记录、构建工作簿并邮件发送」的复合办公请求时，JIT-Agent 并没有套用通用的串行 ReAct，而是生成了一套有向无环图（DAG）驱动的产物流水线：规划模块 `GraphPlanPlanning` 先将任务编译为显式依赖图（确保「发现」早于「筛选」、「工作簿构建」等待「标准化记录」完成、「邮件投递」位于「产物校验」之后）；动作模块 `GraphPlanAction` 按有界宽度与深度调度就绪节点执行；记忆模块 `GraphPlanMemory` 则持久化目标、证据与中间产物供下游节点复用。相比之下，面对高约束旅行规划（Turnstile）时，JIT-Agent 会改为生成带 `is_complete()` 覆盖率门控的桶式记忆，在证据未收齐前禁止暴露最终回答工具；面对数值统计任务（Abacus）时，则会把聚合计算卸载到 Python/Shell 并解析 `RESULT_JSON` 写入类型化状态，避免语言模型口算出错。

## 实验关键数据

### 主实验
在覆盖深度研究（BrowseComp-Plus、DeepSearchQA、xBench-DS）、日常工作（AgentIF-Oneday、PinchBench）、长程规划（DeepPlanning-Shopping、DeepPlanning-Travel）与工作区操作（OfficeBench、OdysseyBench）的 9 个基准上，JIT-Agent-27B（基于 Qwen3.6-27B 训练）显著抬升了冻结底座的能力上限（所有指标为 0–100 标度，越高越好）：

| 模型 / 方案 | BC+ | DSQA | xBench | AgentIF | PinchBench | Shop | Travel | Office | Odyssey | 均值 |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.7-Plus | 70.5 | 78.0 | 75.0 | 59.9 | 80.5 | 75.2 | 52.1 | 56.6 | 67.7 | 68.4 |
| DeepSeek-V4-Pro | 71.4 | 72.4 | 79.0 | 56.5 | 61.1 | 71.1 | 55.2 | 62.0 | 72.0 | 66.7 |
| Kimi K2.7 Code | 73.6 | 87.8 | 79.0 | 57.3 | 76.1 | 72.8 | 56.9 | 65.8 | 69.9 | 71.0 |
| GPT-5.6 | 76.9 | 76.0 | 81.0 | 68.0 | 84.2 | 83.7 | **84.9** | 65.3 | 68.7 | 76.5 |
| Gemini 3.1 Pro | 67.5 | 75.8 | 83.0 | 60.1 | 81.0 | 77.4 | 70.7 | 60.6 | 74.0 | 72.2 |
| Gemini 3.5 Flash | 75.0 | 88.0 | 85.0 | 64.0 | 74.2 | 76.2 | 50.3 | 63.3 | 78.0 | 72.7 |
| GLM-5.2（默认脚手架） | 72.0 | 89.2 | 76.0 | 63.0 | 87.0 | 78.2 | 62.8 | 63.0 | 75.3 | 74.1 |
| **JIT-Agent + GLM-5.2** | **78.0** | **93.9** | **88.0** | **69.9** | **93.3** | 83.4 | 83.0 | **68.4** | **78.7** | **81.8** |
| DeepSeek-V4-Flash（默认脚手架） | 68.1 | 76.2 | 70.1 | 58.4 | 81.7 | 59.1 | 54.8 | 61.0 | 71.0 | 66.7 |
| **JIT-Agent + DeepSeek-V4-Flash** | 74.0 | 85.1 | 82.0 | 63.8 | 92.9 | **83.9** | 61.3 | 63.4 | 73.0 | 75.5 |

### 消融实验
原文未提供针对阶段一/二/三组件的逐项消融表，但通过严格固定底座模型、替换脚手架的对照实验（表 3）将脚手架设计的贡献与底座权重剥离，并在附录 B.1 中对比了静态推理与流式演化推理的差异：

| 固定底座 | 脚手架方案 | DSQA 性能 / Token(K) / 成本 | xBench-DS 性能 / Token(K) / 成本 | AgentIF 性能 / Token(K) / 成本 |
|---|---|---|---|---|
| DeepSeek-V4-Flash | Claude Code | 79.6 / 625 / $0.088 | 75.0 / 559 / $0.079 | **66.9** / 808 / $0.114 |
| DeepSeek-V4-Flash | Codex | 77.8 / 760 / $0.107 | 70.0 / 680 / $0.096 | 58.5 / 870 / $0.123 |
| DeepSeek-V4-Flash | OpenCode | 75.9 / 1,832 / $0.258 | 65.0 / 1,157 / $0.159 | 48.1 / 950 / $0.135 |
| DeepSeek-V4-Flash | Hermes | 69.9 / 1,157 / $0.163 | 72.0 / 1,254 / $0.177 | 60.3 / 1,000 / $0.142 |
| DeepSeek-V4-Flash | NanoBot | 80.4 / 924 / $0.131 | 78.0 / 527 / $0.075 | 53.1 / 1,034 / $0.147 |
| DeepSeek-V4-Flash | **JIT-Agent** | **85.1** / **400** / **$0.066** | **82.0** / **212** / **$0.039** | 63.8 / **476** / **$0.097** |
| Qwen3.6-Flash | Claude Code | 72.8 / 710 / $0.140 | 58.0 / 650 / $0.128 | 55.4 / 900 / $0.177 |
| Qwen3.6-Flash | Codex | 68.5 / 980 / $0.193 | 52.0 / 874 / $0.172 | 34.2 / 839 / $0.170 |
| Qwen3.6-Flash | OpenCode | 64.1 / 1,968 / $0.384 | 44.0 / 1,300 / $0.256 | 38.7 / 961 / $0.217 |
| Qwen3.6-Flash | Hermes | 60.8 / 1,319 / $0.256 | 36.0 / 1,155 / $0.227 | 49.7 / 1,184 / $0.223 |
| Qwen3.6-Flash | NanoBot | **74.2** / 892 / $0.197 | 63.0 / 597 / $0.119 | 43.5 / 950 / $0.187 |
| Qwen3.6-Flash | **JIT-Agent** | 70.3 / **464** / **$0.095** | **70.0** / **300** / **$0.069** | **58.3** / **394** / **$0.078** |

### 关键发现
- **全覆盖提升与越级表现**：JIT-Agent 在 18 组「底座—基准」配对上全部取得正收益，GLM-5.2 平均涨 +7.7 分（DeepPlanning-Travel 单项高达 +20.2），DeepSeek-V4-Flash 平均涨 +8.8 分（DeepPlanning-Shopping 高达 +24.8），不仅在 9 个基准上全面压过 DeepSeek-V4-Pro（均分高 8.7 分），还在 DeepSearchQA（+9.1）与 OdysseyBench（+4.3）上超过 GPT-5.6。
- **帕累托前沿整体左移**：在 6 组固定底座对比中，JIT-Agent 拿下 4 组最高分，并在全部 6 组中实现最低 Token 消耗与最低单题 API 成本，较最便宜的固定脚手架再降 14.9%–54.1%（平均降 36.0%），说明性能收益来自更契合任务的脚手架结构，而非靠拉长交互轨迹换取正确率。
- **跨模型家族迁移与流式演化有效**：在 DeepSeek V4、Qwen3.6、Mimo-V2.5 三个家族共 6 个底座上，JIT-Agent 相对 ReAct 赢下全部 24/24 组对比（平均 +7.6 分，DeepSearchQA 平均 +15.2 分）；附录 B.1 显示流式推理（Streaming JIT）在 DeepPlanning-Shopping、DeepPlanning-Travel 与 OfficeBench 上均随任务积累持续跑赢静态推理（Static JIT），且成本与工具调用量维持在相近量级。

## 亮点与洞察
- **「模型即脚手架」的新缩放维度**：本文明确把脚手架构造从手工工程与离线 AOT 搜索转化为可训练、可迁移的元智能体能力，证明在底座权重完全冻结的前提下，仅靠即时定制脚手架就能让轻量级 Flash 模型跨代挑战旗舰闭源模型。
- **协议抽象让程序合成落地**：用「记忆—规划—动作—能力编排」四元组把 13 种风格迥异的经典智能体框架统一到同一套类型化内核下，既保留了 DAG 规划、递归委派、上下文折叠、阶段状态机等高层执行语义，又将生成空间压缩到 27B 模型可稳定合成与 2 轮内修复的尺度。
- **条件门控的多目标解耦 RL**：Evo-GDPO 用 $\mathbb{I}[r_i \ge b_r]$ 门控延迟与成本奖励并对三通道做组内独立归一化，巧妙避免了多目标强化学习中「为了省 Token 而提前放弃任务」的经典奖励作弊（Reward Hacking），这一设计可直接迁移到任何兼顾效果与推理开销的代码生成或工具编排 RL 场景。

## 局限与展望
- **缺少训练阶段与推理超参的系统消融**：正文与附录均未给出「去掉 DPO / 去掉阶段二修复 / 去掉 Evo-GDPO」的定量消融表，也未量化静态推理候选数 $N$、27B 生成器本身的额外推理延迟与成本占比，难以精确拆解各训练阶段的边际贡献以及端到端总开销。
- **固定四模块协议的表达边界**：尽管四元组覆盖了 13 种主流框架，但对于高度异步的多智能体并发协作、细粒度操作系统级沙盒事件或强交互式 GUI 视觉控制，固定协议接口与共享执行内核仍可能引入抽象瓶颈。
- **流式演化的评价依赖与冷启动风险**：流式推理依赖任务结束后可获取的准确评价信号 $\mathbf{m}_n = (r_n, \bar{\ell}_n, \bar{\kappa}_n)$ 来决定是否更新档案库；在缺乏自动验证器的开放式真实业务流中，如何结合无监督一致性校验或代理裁判安全更新档案库是值得推进的方向。

## 相关工作与启发
- **vs AutoHarness / Meta-Harness / AHE**：这类方法属于 AOT 离线搜索范式，在部署前围绕经验流搜索一套持久化的通用脚手架；JIT-Agent 将搜索过程摊销进训练好的 27B 生成器，能针对每个新任务实例即时合成不同控制流与记忆结构的脚手架，免去跨领域迁移时重新搜索的高昂成本。
- **vs Harness-R1 / TTHE / Adaptive Auto-Harness**：这些工作支持测试时在线编辑脚手架，其中 Harness-R1 也训练了脚手架编辑模型并学习从失败轨迹中修复，但它们本质上仍是对单一持久化 AOT 脚手架做增量修补；JIT-Agent 则同时具备实例级即时合成、有界修复与基于档案库的流式演化能力。
- **vs Claude Code / Codex / OpenCode 等成熟固定运行时**：生产级固定脚手架在特定场景（如 Claude Code 在 AgentIF 上）依然非常稳健，但往往伴随较高的固定上下文与工具调度开销；JIT-Agent 展示了一条互补路线——按任务动态裁剪工具暴露面与记忆视图，在保持甚至超越性能的同时大幅压降推理成本。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统提出「模型即脚手架」的即时合成与演化范式，四模块协议与 Evo-GDPO 设计干净自洽。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 9 个多样化基准、多家族底座与 5 套成熟脚手架对照，且有成本帕累托与流式演化验证，但缺少阶段一/二/三的系统组件消融与生成器自身开销拆解。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义清晰、符号体系严谨，附录 10 个生成脚手架案例生动展示了执行语义层面的任务定制。
- 价值: ⭐⭐⭐⭐⭐ 确立了独立于模型参数缩放之外的「Harness 智能」新维度，对工业界低成本提效现有智能体底座具有直接参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Learning from Research: Toward Lifelong Agent Harness Evolution](learning_from_research_toward_lifelong_agent_harness_evolution.md)
- [\[ICLR 2027\] Scaling Multi-Agent Intelligence with Substrate-Centric Coordination](scaling_multi-agent_intelligence_with_substrate-centric_coordination.md)
- [\[ICLR 2027\] EvoHarnessBench: Can Your Agents Keep Pace with an Evolving Harness?](evoharnessbench_can_your_agents_keep_pace_with_an_evolving_harness.md)
- [\[ICLR 2027\] MetaExp: Learning to Self-Improve through Experience via Verifiable Cross-Task Environment Scaling](metaexp_learning_to_self-improve_through_experience_via_verifiable_cross-task_en.md)
- [\[NeurIPS 2026\] Mstar: Every Task Deserves Its Own Memory Harness](../../NeurIPS2026/llm_agent/mstar_every_task_deserves_its_own_memory_harness.md)

</div>

<!-- RELATED:END -->
