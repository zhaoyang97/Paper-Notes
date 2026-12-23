---
title: >-
  [论文笔记] OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization
description: >-
  [NeurIPS2026][llm_agent][图像恢复] 提出联合优化规划与工具执行的图像恢复智能体框架OPERA，通过GRPO强化学习直接端到端生成完整工具调用方案，并通过智能体引导联合微调下游恢复模型以消除级联分布偏移。
tags:
  - NeurIPS2026
  - llm_agent
  - image_restoration
  - reinforcement_learning
  - GRPO
  - tool_use
date: 2026-10-31
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OPERA: An Agent for Image Restoration with End-to-End Joint Planning–Execution Optimization

**会议**: NeurIPS 2026  
**arXiv**: [2605.22104](https://arxiv.org/abs/2605.22104)  
**论文**: [https://arxiv.org/abs/2605.22104](https://arxiv.org/abs/2605.22104)  
**代码**: [https://github.com/xsyshuishui/Opera](https://github.com/xsyshuishui/Opera)  
**领域**: LLM Agent  
**关键词**: 图像恢复、智能体、规划优化、联合微调、强化学习  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt/](https://papernotes.org/NeurIPS2026/llm_agent/opera_an_agent_for_image_restoration_with_end_to_end_joint_planningexecution_opt/)  

## 一句话总结
针对复合退化图像恢复中规划受限与多工具级联失调的瓶颈，OPERA 提出联合优化规划与执行的智能体框架，利用 GRPO 强化学习端到端搜索组合规划空间，并通过智能体引导的多工具端到端微调实现协同恢复。

## 研究背景与动机
现实场景中的图像往往同时遭受多种相互耦合的混合退化（如噪声、运动模糊、去焦模糊、雨滴、雾霾、低照度及压缩伪影交织）。传统的 All-in-One 单一网络模型试图在单一参数空间内恢复任意复合退化，但不可避免地面临泛化性与特异性之间的权衡，极易抹平高频纹理细节，造成过度平滑。为突破单一模型的表示瓶颈，近期研究涌现出基于大型语言模型或视觉语言模型（VLM）的智能体图像恢复范式，通过编排并顺序调用多个现成专用恢复工具来分解复合难题。

然而，现存的智能体图像恢复方法在复杂退化场景下性能受限于两大本质瓶颈。首先是**隐式受限的规划空间**：已有系统多预先假设退化类型与工具之间存在一一映射关系（将检测到的每种退化单纯指派给对应工具），或者采用贪心式的逐步单步规划（仅根据中间步骤指标的局部提升来选择下一个工具），从而排除了复用工具或引入退化之外工具等全局最优组合。其次是**孤立预训练工具缺乏协同**：各专用工具在独立单任务数据上训练，当以级联链条串联时，前置工具的输出误差与分布偏移直接破坏了后续工具的输入分布，导致“单步尚可但串联恶化”，仅靠调整工具执行顺序根本无法消除级联失真。

本文的切入点是打破人工启发的局部单步规划与冻结工具的割裂假设，将全局规划决策与下游工具执行纳入端到端协同演进闭环。**核心 idea：将图像恢复工具编排建模为由最终恢复质量驱动的全局组合规划强化学习，并以智能体生成的工具链引导底层恢复网络开展端到端联合微调，以实现规划搜索与工具执行的协同优化。**

## 方法详解

### 整体框架
OPERA 框架由两大核心闭环构成：基于强化学习的全局规划优化（Planning Optimization）与智能体引导的底层工具执行优化（Execution Optimization）。在推理阶段，系统摒弃耗时的多轮交互与试错回滚机制，直接输入低质图像 $I_{\text{LQ}}$，由视觉语言模型规划智能体单次前向输出包含工具选择与严格顺序的完整恢复方案 $\mathcal{P}=[M_1, M_2, \dots, M_K]$；随后被调用的各专用工具依次级联处理，输出最终高质量图像 $I_{\text{pred}}$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入退化图像 ILQ"] --> B["1. 单阶段全局组合规划<br/>VLM生成退化分析与完整工具链"]
    B --> C["2. 多目标强化学习对齐<br/>GRPO优化全局图像质量奖励"]
    C --> D["3. 智能体引导的端到端执行微调<br/>前向贯穿级联工具链并反传全局损失"]
    D --> E["输出最终恢复图像 Ipred"]
```

### 关键设计

**1. 单阶段全局组合规划：摆脱局部贪心与一一匹配偏见**

现有智能体多采用逐步单步决策（Step-by-step）或退化-工具一一硬性映射，作者通过受限环境下的穷举实验发现，高达 60.0% 的高分方案包含了输入图像中并不存在的工具（如无噪图像先用去噪工具平滑高频干扰），且 77.6% 的优质方案重复调用了同一工具（去重后平均排名由 54.0 显著恶化至 65.3）。针对此痛点，OPERA 采用单阶段前向规划架构（Single-shot planning），要求智能体直接输出端到端完整调用序列 $\mathcal{P}=[M_1, \dots, M_K]$。基础模型采用具备强大图像质量先验的 VisualQualityR1（基于 Qwen2.5-VL-7B-Instruct 微调），在结构化输出中依次生成视觉思考过程（`<think>`）、退化类型集合（`<degradation>`）与调用序列（`<answer>`）。全局前向生成规避了局部贪心决策陷入次优陷阱的问题，不仅将 VLM 推理开销固定为单次调用，而且将组合搜索空间完全解禁。

**2. 多目标强化学习对齐：四元奖励驱动的 GRPO 策略演进**

在组合动作空间极其庞大且缺乏专家标注基准方案的情况下，OPERA 采用 Group Relative Policy Optimization (GRPO) 算法直接以恢复质量作为反馈信号。为了确保策略探索的高效性与思维链的逻辑一致性，设计了综合奖励函数：

$$R = R_q \times R_d \times R_f \times R_c$$

其中恢复奖励 $R_q \in \mathbb{R}^{+}$ 是核心驱动力，综合了全参考指标（PSNR、SSIM、LPIPS）与无参考图像感知质量指标（CLIP-IQA、MUSIQ）的加权和；退化预测辅助奖励 $R_d \in [0, 1]$ 采用预测退化标签与真值退化集合的 $F_1$ 分数，降低无序探索难度；格式奖励 $R_f \in \{0, 1\}$ 保证 JSON/列表解析合法性；一致性奖励 $R_c \in \{0, 1\}$ 则引入高效推理模型 Pangu-Embedded-7B 作为审判者（LLM Judge），判定智能体的思考过程与最终调用方案是否自洽，从根本上防止长链思考在强化学习后期退化坍缩。

**3. 智能体引导的端到端执行微调：消除串联级联分布偏移**

独立预训练的各工具无法预知上游工具带来的分布偏移。OPERA 创新性地引入“规划引导执行微调”，保持专用工具模块（涵盖 Restormer、X-Restormer、SwinIR 等 15 个模型，单模型约 26M 参数）的独立架构，但将其按照智能体给出的真实生成方案动态组装为串行计算图：

$$x_0 = I_{\text{LQ}}, \quad x_k = M_k(x_{k-1}), \quad I_{\text{pred}} = x_K$$

反向传播直接穿透整条级联工具链，以最终输出 $I_{\text{pred}}$ 与真实无损图像 $I_{\text{gt}}$ 计算全局损失更新激活工具的参数。针对深层级联梯度训练初期数值不稳定的难题，提出余弦退火的渐进式损失衰减调度（Progressive Loss Schedule）：在前 30% 训练轮次中，以 $L_1$ 像素保真损失为主导稳定结构重建，随后平滑过渡至整合 $L_1$、VGG 感知、LPIPS 及无参考 MUSIQ / CLIP-IQA 的复合目标。该协同训练赋予了工具自适应性：在无退化图像上即使被误调也能保持特征恒等透传（PSNR 相对预训练版本提升 +7.31 dB），在复杂级联下表现出极强的协同容错度。

### 损失函数 / 训练策略
智能体规划训练采用 GRPO 算法，批大小为 32，组大小 $G=8$，学习率通过策略梯度优化；判别审判者部署为 Pangu-Embedded-7B。工具端到端微调阶段，采用 Adam 优化器，学习率设为 $1 \times 10^{-6}$，梯度裁剪范数为 0.5。多目标微调损失定义为：

$$\mathcal{L} = w_{\text{L1}}\mathcal{L}_{\text{L1}} + w_{\text{VGG}}\mathcal{L}_{\text{VGG}} + w_{\text{LPIPS}}\mathcal{L}_{\text{LPIPS}} + w_{\text{MUSIQ}}\mathcal{L}_{\text{MUSIQ}} + w_{\text{CLIPIQA}}\mathcal{L}_{\text{CLIPIQA}}$$

渐进过渡期后目标权重固定为 $w_{\text{L1}}=0.4$、$w_{\text{VGG}}=0.1$、$w_{\text{LPIPS}}=0.15$、$w_{\text{MUSIQ}}=0.1$、$w_{\text{CLIPIQA}}=0.1$。训练采用合成复合退化数据集（单退化、双退化、三退化采样比例为 1:3:5，强化复合极端场景）。

## 实验关键数据

### 主实验
在 AgenticIR 构建的标准复合退化基准（Group A、Group B、Group C 共计 1,440 张复合低质图像）上与 SOTA 方案对比，涵盖全参考（PSNR、SSIM、LPIPS）与无参考（MANIQA、CLIP-IQA、MUSIQ）指标：

| 方法类型 | 方法 | Group A (PSNR↑ / LPIPS↓) | Group B (PSNR↑ / LPIPS↓) | Group C (PSNR↑ / LPIPS↓) |
|---|---|---|---|---|
| All-in-One | AirNet | 19.13 / 0.43 | 19.31 / 0.37 | 17.95 / 0.58 |
| All-in-One | PromptIR | 20.06 / 0.41 | 20.47 / 0.34 | 18.51 / 0.58 |
| All-in-One | MiOIR | 20.84 / 0.37 | 20.56 / 0.32 | 15.63 / 0.54 |
| Agentic | AgenticIR | 21.04 / 0.31 | 20.55 / 0.31 | 18.82 / 0.45 |
| Agentic | MAIR | 21.02 / 0.30 | 20.92 / 0.28 | 19.42 / 0.41 |
| Agentic | 4KAgent | 21.48 / 0.30 | 20.95 / 0.30 | 19.77 / 0.43 |
| **Ours** | **OPERA (Planning Only)** | 22.32 / 0.33 | 22.28 / 0.31 | 20.75 / 0.47 |
| **Ours** | **OPERA (Full)** | **24.81** / **0.23** | **24.63** / **0.20** | **23.04** / **0.30** |

在最严苛的三退化 Group C 测试集上，OPERA (Full) 的 PSNR 达到 23.04 dB，较此前最强智能体 4KAgent（19.77 dB）大幅提升 +3.27 dB，LPIPS 降低 0.13；即使在仅使用冻结预训练工具的 OPERA (Planning Only) 条件下，其 PSNR（20.75 dB）亦超越了所有已有智能体基线。

### 消融实验
在 AgenticIR 基准测试集上针对采样比例（1:1:1 均衡 vs 1:3:5 侧重复合）与联合训练阶段的 $2 \times 2$ 因子消融结果如下：

| 配置 | 采样比例 | 优化范围 | Group A PSNR (dB) | Group B PSNR (dB) | Group C PSNR (dB) |
|---|---|---|---|---|---|
| 基线方案 | 1:1:1 | Planning Only | 21.47 | 20.95 | 19.91 |
| 仅工具微调 | 1:1:1 | Full (规划+执行) | 22.14 | 21.44 | 20.32 |
| 仅强化采样 | 1:3:5 | Planning Only | 21.53 | 21.22 | 20.27 |
| **完整模型** | **1:3:5** | **Full (规划+执行)** | **23.26** | **22.81** | **21.85** |

针对 GRPO 一致性奖励 $R_c$ 的独立消融显示，移除 $R_c$ 会导致智能体思维链崩溃变短，Group C 上的 Full 模型 PSNR 从 23.04 dB 跌落至 22.67 dB。此外，工具防滥用评测（Misuse Experiment）显示，将微调后的工具直接应用于无退化高清图时，相较于原始预训练工具，PSNR 显著保留高出 +7.31 dB（48.11 dB vs 40.80 dB），LPIPS 优化 0.073，证明了协同自适应机制的高效性。

### 关键发现
- **联合优化的协同放大效应**：单独调整采样策略或单独进行工具微调仅带来适度增益，但两者结合后（1:3:5 + Full）实现了非线性的大幅性能跃升，证明智能体必须在见过高度复合的规划空间下引导工具微调。
- **智能体习得了专业领域启发式**：GRPO 训练后，智能体面对噪声图像优先去噪比例达 89.5%，雨雾共存时遵从“先去雨后去雾”次序达 75.1%；更关键的是智能体自发习得了选择性迭代机制，去模糊操作重复调用率达 97.3%，而去噪重复率仅 18.7%。
- **真实场景泛化优异**：在真实雨雾数据集 RTTS 与 LHP 上，尽管真实基准多偏向单任务模型，OPERA 依然表现出色（RTTS 上 CLIP-IQA 达到 0.463，优于所有 All-in-One 与专用模型）。

## 亮点与洞察
- **打破硬编码规划教条**：通过穷举实验反直觉地证明了“无关工具”与“重复工具”在复合退化中的独特价值，并以此为理论支点构建无约束端到端强化规划。
- **规划驱动工具演化的新范式**：以往工具使用智能体将工具视为不可修改的 API 黑盒，OPERA 将执行工具纳入计算图反向传播，使底层工具自适应上游级联的分布漂移。
- **极简的高效推理流**：采用单次前向规划规避了多轮交互回滚的巨大开销，平均调用工具数仅 2.8～4.4 次，推理兼具可控性与确定性。

## 局限与展望
- **依赖预定义工具库边界**：系统恢复上限受限于底层候选工具库的覆盖范围，若遭遇未包含的全新退化类型（如严重水下畸变），系统无法通过工具组合无中生有。
- **端到端级联显存占用**：微调期反向传播需遍历整个激活工具链，显存消耗与调用链长呈线性正比（增加单工具约需 5～6 GiB 显存），当前 96GB 显存上限约支持 12～14 步级联。
- **泛化与极致单项微小权衡**：联合微调后的工具在极单纯的单一退化测试集上性能略有微弱微调损失（PSNR 微跌 0.12 dB），存在协作鲁棒性与单任务极限特化之间的细微折中。

## 相关工作与启发
- **vs RestoreAgent / AgenticIR**: 早期智能体依赖 VLM 单步串行感知、反思与回滚，工具固定且假设退化与工具一一绑定；OPERA 则采用一次性全局规划与底层工具协同微调，速度更快且打破了局部次优。
- **vs 4KAgent / SimpleCall**: 4KAgent 引入 MoE 路由但各专家网络仍独立孤立训练；OPERA 实现了端到端贯穿整个工具链的反向传播更新，消除了级联误差累积。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次打通了智能体规划生成与工具参数更新的端到端联合训练闭环，并对复合多工具图像恢复给出了深刻的实证分析。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖穷举机理实验、多组复合基准、真实世界泛化、因子消融、误用容错实验与详尽显存分析。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、动机充分、问题陈述清晰有力，实验图表极其完整丰富。
- 价值: ⭐⭐⭐⭐⭐ 为 Agentic AI 领域“智能体如何与底层工具协同进化”提供了极具启发性的典范框架。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows](bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows.md)
- [\[ACL 2026\] MemSearcher: Training LLMs to Reason, Search and Manage Memory via End-to-End RL](../../ACL2026/llm_agent/memsearcher_training_llms_to_reason_search_and_manage_memory_via_end-to-end_rein.md)
- [\[NeurIPS 2026\] HSCO-Bench: An Agent-Driven End-to-End Hardware-Software Co-Design Benchmark for Domain-Specific Accelerators](https://papernotes.org/NeurIPS2026/llm_agent/hsco_bench_an_agent_driven_end_to_end_hardware_software_co_design_benchmark_for/)
- [\[ECCV 2026\] TIR-Agent: Training an Explorative and Efficient Agent for Image Restoration](https://papernotes.org/ECCV2026/llm_agent/tir-agent_training_an_explorative_and_efficient_agent_for_image_restoration/)
- [\[NeurIPS 2026\] $\chi$-Bench: Can AI Agents Automate End-to-End, Long-Horizon, Policy-Rich Healthcare Workflows?](chi_bench_can_ai_agents_automate_end_to_end_long_horizon_policy_rich_healthcare_.md)

</div>

<!-- RELATED:END -->
