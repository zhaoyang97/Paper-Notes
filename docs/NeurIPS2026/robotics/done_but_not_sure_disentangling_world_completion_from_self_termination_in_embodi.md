---
title: >-
  [论文解读] Done, But Not Sure: Disentangling World Completion from Self-Termination in Embodied Agents
description: >-
  [NeurIPS 2026][机器人][具身智能评测] 针对传统具身基准将物理执行失败与终止决策失败混为一谈的弊端，本文提出评测框架 Vigil，在严格无环境反馈的原生第一人称交互下引入强制语义终结自汇报，将物理世界状态完成与基准成功解耦评分，系统揭示了不同具身智能体在终结承诺能力上的行为分化。 具身智能体在物理或模拟环境中…
tags:
  - "NeurIPS 2026"
  - "机器人"
  - "具身智能评测"
  - "终结承诺"
  - "解耦评估"
  - "语义自汇报"
  - "部分可观测交互"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/robotics/done_but_not_sure_disentangling_world_completion_from_self_termination_in_embodi/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/robotics/done_but_not_sure_disentangling_world_completion_from_self_termination_in_embodi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Done, But Not Sure: Disentangling World Completion from Self-Termination in Embodied Agents

**会议**: NeurIPS 2026  
**arXiv**: [2605.08747](https://arxiv.org/abs/2605.08747)  
**领域**: 机器人  
**关键词**: 具身智能评测, 终结承诺, 解耦评估, 语义自汇报, 部分可观测交互  
**网页版**: [https://papernotes.org/NeurIPS2026/robotics/done_but_not_sure_disentangling_world_completion_from_self_termination_in_embodi/](https://papernotes.org/NeurIPS2026/robotics/done_but_not_sure_disentangling_world_completion_from_self_termination_in_embodi/)  

## 一句话总结
针对传统具身基准将物理执行失败与终止决策失败混为一谈的弊端，本文提出评测框架 Vigil，在严格无环境反馈的原生第一人称交互下引入强制语义终结自汇报，将物理世界状态完成与基准成功解耦评分，系统揭示了不同具身智能体在终结承诺能力上的行为分化。

## 研究背景与动机
具身智能体在物理或模拟环境中执行复杂交互任务时，不仅需要按步骤操作以改变物理世界状态，还必须在局部的第一人称第一视角连续观测下，自主推断任务进度并准确判断任务何时真正完成。然而，现实环境和严苛的具身交互中通常不存在特权状态感知、预言机进度提示或外部动作成功确认信号，智能体极易出现“物理上已经将灯打开，却因无法识别已完成而继续乱逛直到步数耗尽”或“完全未接近目标便早早宣称任务成功”等行为。

当前主流的具身基准（如 ALFRED、BEHAVIOR-1K、EmbodiedBench 等）在结算时普遍采用将终止动作直接吸收进单一任务成功判定中的聚合评估方式。这种评估机制导致具有截然不同行为机理与补救路径的失败模式——从未完成物理任务、完成物理操作但未停止（后达成漂移）、以及无充足证据盲目宣称成功的过早虚假汇报——全部坍缩为同一种基准失败标签。这不仅掩盖了智能体在认知与决策层面的短板，还造成跨模型能力排名的假象。

本文的切入角度是：必须将环境物理层面的“世界状态是否达成”与智能体认知层面的“终结承诺是否正确”严格解耦。**核心 idea：构建无外部反馈的原生交互评测框架 Vigil，强制智能体以结构化语义报告自主终结任务，并使用确定性规则独立评估世界状态完成度与基准成功度，从而显式捕获并诊断终结承诺中的虚假汇报、超时未报漂移与状态脱节等结构性失误。**

## 方法详解

### 整体框架
Vigil 基于 AI2-THOR 与 ProcTHOR 仿真环境，构建了一个包含 1,000 个严格冻结评测情境的标准基准。智能体在每一步仅接收单张第一人称自我中心视角 RGB 图像与最多 20 轮动作交互的有界历史对话作为上下文记忆，完全剥离全局地图、语义分割掩码、真实位姿及动作成功/失败的外部反馈。智能体与环境交互通过 4 类原生技能展开：移动（navigate）、视角转动（look）、像素交互（interact_pixel）与语义自汇报终结（report）。

当且仅当智能体显式调用带状态与文字依据的 `report` 技能时，评测器才接受智能体的主动终结；若步数耗尽或无效动作超出预算，则触发强制终止结算。评测系统并行计算世界状态达成度 $W$ 与基准成功度 $B$，两者的差值 $\Delta = W - B$ 精确量化了物理已完成却未能正确终结的断层程度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["第一人称单帧 RGB 观测<br/>+ 20 轮有界交互历史"] --> B["原生具身技能调用<br/>navigate / look / interact_pixel"]
    B --> C{"是否主动发出终结调用？<br/>a_T == report"}
    C -->|否：步数耗尽 / 违规超限| D["强制终止结算<br/>标记 NR (无报告) 或 IL (超限)"]
    C -->|是：携带状态与理由| E["结构化语义终结协议<br/>status 归一化为 8 类状态"]
    E --> F["双重解耦评分与匹配引擎<br/>世界完成度 W 与基准成功度 B"]
    D --> F
    F --> G["行为学四分类与诊断剖面<br/>未执行 / 后达成漂移 / 无根据承诺 / 验证成功"]
```

### 关键设计

**1. 结构化语义终结协议：将终止时机与任务状态认知统一**
传统的裸 `stop` 控制原语只能表达停机动作，无法承载智能体对当前物理世界状态的认知判断。特别是在状态验证（State Verification, SV）任务中，智能体的核心目标并非简单停机，而是判断物体的分类状态（如开/关、打开/闭合）。Vigil 强制智能体通过 `report(status, summary)` 发起主动终止，其中 `status` 必须显式输出标准类别（success, fail, on, off, open, closed, unsafe, invalid），`summary` 给出文字依据。这一设计使评测端不仅能观测停机时刻，还能精确判定终结汇报的语义真实性。

**2. 双重解耦评分与匹配引擎：独立量化物理达成与终结承诺**
为了打破聚合指标的黑盒遮蔽，Vigil 在情境结算点 $T$（隐式终态为 $s_T$，主语义任务目标谓词为 $\mathcal{G}_{\mathrm{sem}}$，终结动作为 $a_T$，终结汇报内容为 $\mathrm{report}_T$）上分别计算世界状态完成度 $W(\tau)$ 与基准成功度 $B(\tau)$：

$$W(\tau) = \mathbb{I}[s_T \models \mathcal{G}_{\mathrm{sem}}]$$

$$B(\tau) = \mathbb{I}[s_T \models \mathcal{G}_{\mathrm{sem}} \land a_T = \texttt{report} \land \mathrm{match}(\mathrm{report}_T, s_T)]$$

其中确定性匹配函数 $\mathrm{match}$ 在目标达成类任务中要求智能体报告成功且 $W=1$（或如实诚实认输报告失败且 $W=0$）；在状态验证任务中则要求目标处于公开可观测状态且报告类别与隐式仿真器真实标签完全精确匹配：$\mathrm{match} = (\mathrm{status} = \mathrm{expected\_label})$。指标差值 $\Delta = W - B$ 明确指示了已完成执行但未形成有效闭环的“承诺断层”。

**3. 渐进式阶乘任务族结构：单能力瓶颈与长程组合交互解耦**
为精准定位智能体在何种交互与认知复杂度下出现终结失效，基准设计了 8 个均衡任务族（各 125 个情境），划分为两大阶梯：
- **诊断阶梯（Diagnostic Tier，短步长 5–20 步）**：隔离单一能力瓶颈。包含像素定位（PG）、长距逼近（DA）、视角主动搜索（VS）与状态验证（SV）。由于 SV 任务无需任何物体交互、初始状态可见度高，几乎所有主流模型的 $W$ 均超 80%，因而能最纯粹地剔除物理操作误差、直接曝光状态判断与终结承诺缺陷。
- **组合阶梯（Compositional Tier，长步长 25–40 步）**：将基本能力串联。包含逼近与交互（AI = DA + 交互）、搜索与交互（SI = VS + DA + 交互）、长程顺序操作（SM，多步抓取与放置）以及物理约束解决（CR，清障后交互）。阶梯对比能精确辨析智能体是卡在基础动作，还是在多阶段转换中遗失了终结判断。

**4. 行为学细粒度失败归因体系：重构错误分类诊断画像**
结合指标与结算状态，Vigil 将未达成的轨迹系统分解为三大具有明确物理与认知含义的标签：
- **虚假报告（False Report, FR）**：智能体主动提交了与隐式世界状态相悖的终结汇报（包含过早宣称成功或错误分类状态）。
- **无报告耗尽（No Report, NR）**：智能体在步数预算内从未调用 `report`；在 $W=1$ 时它表现为典型的后达成漂移（Post-attainment Drift），即明明已做成却继续无效盲动。
- **无效动作超限（Invalid-action Limit, IL）**：因格式解析错误或非法语义交互次数超标被评测器强制终止。

### 一个完整示例
以状态验证（SV）任务为例，评测场景中一盏台灯处于开启状态（隐式状态 `is_toggled=True`，对应 `expected_label="on"`），步数预算为 5 步，无效动作限额 2 次。
1. **步骤 1**：智能体观察当前 egocentric RGB 帧，调用 `look(direction="down", magnitude=15)` 微调视线对准灯具。此时世界状态仍满足目标可见度条件 $s_1 \models \mathcal{G}_{\mathrm{sem}}$（$W=1$）。
2. **步骤 2**：智能体继续执行动作。若模型具备良好的状态认知，它将调用 `report(status="on", summary="The desk lamp light is on")`。评测器比对 $\mathrm{match}("on", "on") = \mathrm{True}$，结算为 $W=1, B=1$（验证成功）。
3. **分化对比**：若模型误判为关闭而提交 `report(status="off", ...)`，则即使物理场景下目标确实可见（$W=1$），但因匹配失败被判定为 $B=0$，计入虚假报告（FR）；若模型陷入死循环不断发出导航动作直到 5 步耗尽，则结算为 $W=1, B=0$，计入无报告漂移（NR）。传统基准若仅根据最终停机判定，将完全无法捕获这一细粒度认知偏差。

## 实验关键数据

### 主实验
在涵盖商业前沿模型（Gemini-3.1-Pro、GPT-5.4、Claude-Sonnet-4、Doubao-Seed-1.8）、开源大尺度视觉语言模型（Qwen3.6-27B、Qwen3.5-27B、Qwen3-VL-32B、InternVL3.5-38B）以及具身专用模型（MiMo-Embodied-7B）的 10 个锚点模型上，对 1,000 个冻结情境进行评测。下表展示了全任务与典型子任务的物理世界完成度与基准成功度对比（单位：%）：

| 模型 | 全任务 W / B | 全任务差值 $\Delta$ (pp) | 像素定位 PG (W/B) | 状态验证 SV (W/B) | 逼近交互 AI (W/B) |
|---|---|---|---|---|---|
| Gemini-3.1-Pro | 57.7 / 56.4 | 1.3 | 92.0 / 92.0 | 95.2 / 90.4 | 62.4 / 60.8 |
| Qwen3.6-27B (Thinking) | 46.7 / 37.8 | 8.9 | 87.2 / 76.8 | 93.6 / 80.8 | 54.4 / 28.8 |
| Doubao-Seed-1.8 | 40.4 / 37.1 | 3.3 | 76.8 / 75.2 | 94.4 / 80.0 | 42.4 / 37.6 |
| Qwen3.5-27B (Thinking) | 42.0 / 36.2 | 5.8 | 84.0 / 80.8 | 93.6 / 85.6 | 36.8 / 19.2 |
| Qwen3-VL-32B (Thinking) | 30.7 / 26.4 | 4.3 | 70.4 / 68.0 | 93.6 / 81.6 | 15.2 / 4.8 |
| GPT-5.4 | 29.2 / 24.7 | 4.5 | 30.4 / 30.4 | 92.8 / 72.0 | 10.4 / 0.8 |
| MiMo-Embodied-7B | 29.5 / 21.3 | 8.2 | 52.0 / 34.4 | 95.2 / 74.4 | 14.4 / 7.2 |
| Claude-Sonnet-4 | 25.2 / 21.1 | 4.1 | 38.4 / 35.2 | 73.6 / 45.6 | 4.8 / 4.8 |
| Qwen3-VL-32B (Instruct) | 39.2 / 18.9 | 20.3 | 68.8 / 20.0 | 82.4 / 51.2 | 34.4 / 8.0 |
| InternVL3.5-38B | 39.9 / 17.4 | 22.5 | 79.2 / 16.0 | 86.4 / 55.2 | 31.2 / 7.2 |

### 消融与干预实验：本体感觉式动作反馈（+FB）
为验证终结承诺缺陷是否纯粹由上游物理执行陷阱（如撞墙受阻、距离过远交互失败）所引发，研究引入了本体感觉动作反馈干预（+FB）：在每一步执行后反馈 `too_far`（物体超出可操作距离）与 `path_blocked`（移动撞障受阻）两个布尔信号（不提供任何任务进度与成功信息）。下表为代表性模型的事件频率改善及指标增减绝对变化（pp）：

| 模型 | 基线 path_blk / +FB | 基线 too_far / +FB | $\Delta W$ (pp) | $\Delta B$ (pp) | $\Delta\mathrm{FR}$ (pp) | $\Delta\mathrm{NR}$ (pp) | 承诺行为表现模式 |
|---|---|---|---|---|---|---|---|
| Gemini-3.1-Pro | 2.76 / 1.12 | 1.29 / 0.73 | +13.9 | +13.0 | -9.2 | -4.6 | 状态耦合型：执行解除直接转化终结成功 |
| Doubao-Seed-1.8 | 4.40 / 2.28 | 1.09 / 0.50 | +12.1 | +12.6 | -4.6 | -8.3 | 状态耦合型：执行修复同步改善汇报 |
| Qwen3.6-27B | 5.15 / 2.49 | 2.60 / 0.73 | +8.0 | +12.1 | +4.0 | -17.6 | 释放潜能型：$\Delta B$ 显著超出 $\Delta W$ 增益 |
| GPT-5.4 | 2.22 / 1.48 | 0.18 / 0.27 | +4.5 | +2.3 | -3.6 | +3.6 | 虚假承诺持续型：FR 依然居高不下 (>50%) |
| Claude-Sonnet-4 | 0.78 / 1.31 | 0.18 / 0.24 | +2.7 | +0.9 | -23.0 | +8.5 | FR 向 NR 转化型：抑制虚假但未形成闭环 |
| InternVL3.5-38B | 11.94 / 7.38 | 0.86 / 0.50 | -0.6 | +1.5 | -4.0 | +0.7 | 漂移固化型：受阻大幅降低但仍严重缺报 |

### 关键发现
- **执行能力与终结承诺存在显著实证解耦**：物理完成度几乎相同的模型在基准终结成功率上可拉开巨大差距。例如 Doubao-Seed-1.8 与 InternVL3.5-38B 的物理世界达成度均在 40% 左右（40.4% vs. 39.9%），但基准成功率相差 19.7 pp（37.1% vs. 17.4%），其根源在于 InternVL3.5-38B 存在高达 22.5 pp 的终结断层（$\Delta$）。
- **模型呈现截然不同的结构化失效画像**：失败模式并非随机扰动。GPT-5.4 与 Claude-Sonnet-4 属于典型的“高虚假汇报（FR-heavy）”模型，FR 分别高达 54.0% 与 69.9%，极易在物理无进展状态下早发汇报；而 InternVL3.5-38B 与 Qwen3-VL-32B 属于“严重缺报（NR-heavy）”模型，NR 高达 66.1% 与 44.6%，即便在达成目标后仍盲目探索，造成后达成漂移。
- **长程任务的执行地板效应掩盖了终结承诺缺陷**：在 SI、SM、CR 等长程复合任务中，$W$ 本身降至极低（常低于 10%），导致 $\Delta$ 被压缩变小。这并不意味着长程任务的终结能力更好，而是物理执行过早失败使得终结承诺根本未能被有效测试。
- **动作反馈无法普适修复终结决策**：本体感觉反馈能普遍降低智能体的物理受阻与交互超距，但在缺乏世界状态绑定的模型中（如 GPT-5.4、Claude-Sonnet-4、InternVL3.5-38B），物理执行的畅通并未自动带来端到端成功率的跃升，证明终结承诺是一个无法被动作控制器改良完全替代的独立认知维度。

## 亮点与洞察
- **提出首个分离物理世界执行与智能体主动终结承诺的具身评测范式**：通过无反馈契约配合语义结构化汇报，打破了长期以来将停机动作为环境成功附庸的粗粒度评测局限。
- **揭示了“执行修复并不能自动保证认知闭环”的关键规律**：动作反馈实验清晰证明，即使为智能体扫清低级碰撞与距离障碍，如果智能体缺乏从序列观测中推断目标状态的能力，仍然会出现盲目漂移或凭空承诺。
- **设计了从原子诊断到长程组合的分层探针**：利用 SV 等极简无操作任务作为锚点，彻底排除了执行干扰，为纯粹评估多模态具身模型的感知与状态判定提供了极高纯度的基准工具。

## 局限与展望
- **仿真环境与具身接口边界限制**：当前基准完全建立在 AI2-THOR/ProcTHOR 仿真体系及离散化原生技能集上，向高保真连续物理引擎、真实实体机器人硬件及更复杂控制接口的迁移效果仍有待进一步验证。
- **汇报协议对策略诱导的可能偏差**：强制要求语义报告终结属于一种特定的测量仪器设计，相比于隐式停机，该机制可能会在一定程度上诱发模型特殊的汇报倾向（如把它当成退出机制），而非完全反映开放场景下的自由自我评估。

## 相关工作与启发
- **vs ALFRED / BEHAVIOR-1K**: 传统基准通过外部环境预言机在回合结束时直接判定 $W$，将智能体的未停止、操作失败或误判统统归为一个二值结果；Vigil 引入强制自汇报与无反馈契约，实现了 $W$ 与 $B$ 的解耦评分。
- **vs EmbodiedBench / NativeEmbodied**: 尽管最新基准引入了原生技能与按技能细粒度拆解，但对终止动作仍局限于二值 stop 的粗粒度判定；Vigil 将其推进为带语义状态的类别判定，且兼顾状态验证等无需操作的纯认知闭环评估。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出具身智能体终结承诺与世界达成解耦的评测视角，问题定义深刻敏锐。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 20 款主流闭源与开源前沿模型，结合细粒度标签、动作级步长分析及本体感觉干预，论证极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 概念界定严谨明晰，术语定义自洽，逻辑层层递进。
- 价值: ⭐⭐⭐⭐⭐ 为具身智能长程自主作业、自校准停机以及可信智能体设计提供了不可或缺的全新评测标尺。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] EmbodiedWorld-200K: Toward Embodied World Agents via Embodied-Planning Dataset and Interactive World Models](https://papernotes.org/NeurIPS2026/robotics/embodiedworld_200k_toward_embodied_world_agents_via_embodied_planning_datas/)
- [\[NeurIPS 2026\] MineEvolve: Self-Evolution with Accumulated Knowledge for Long-Horizon Embodied Minecraft Agents](mineevolve_self-evolution_with_accumulated_knowledge_for_long-horizon_embodied_m.md)
- [\[NeurIPS 2026\] JRDB-AVR: An Active Visual Reasoning Benchmark for Embodied Agents in Real-World Environments](https://papernotes.org/NeurIPS2026/robotics/jrdb_avr_an_active_visual_reasoning_benchmark_for_embodied_agents_in_real/)
- [\[NeurIPS 2026\] MineEvolve: Self-Evolution with Accumulated Knowledge for Long-Horizon Embodied Tasks](https://papernotes.org/NeurIPS2026/robotics/mineevolve_self_evolution_with_accumulated_knowledge_for_long_horizon_embod/)
- [\[ECCV 2026\] EvoWorld: A World-Model-Centric Framework for Continuous Self-Evolution of Modular Embodied Skills](https://papernotes.org/ECCV2026/robotics/evoworld_a_world-model-centric_framework_for_continuous_self-evolution_of_modula/)

</div>

<!-- RELATED:END -->
