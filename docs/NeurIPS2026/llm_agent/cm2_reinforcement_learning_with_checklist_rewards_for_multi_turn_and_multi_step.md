---
title: >-
  [论文解读] CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool Use
description: >-
  [NeurIPS 2026][LLM Agent][强化学习] 针对多轮多步智能体工具调用中真实可验证奖励缺失与执行环境构建困难的难题，提出 CM2 框架，采用“粗粒度分配、细粒度评估准则”的清单奖励（Checklist Rewards）与混合仿真工具环境，在无规则奖励下显著超越 SFT 基线。 随着大语言模型智能体逐渐应用…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "强化学习"
  - "工具调用"
  - "清单奖励"
  - "多轮对话"
  - "模拟环境"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool Use

**会议**: NeurIPS 2026  
**arXiv**: [2602.12268](https://arxiv.org/abs/2602.12268)  
**代码**: [https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent](https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent)  
**领域**: LLM Agent  
**关键词**: 强化学习, 工具调用, 清单奖励, 多轮对话, 模拟环境  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step/](https://papernotes.org/NeurIPS2026/llm_agent/cm2_reinforcement_learning_with_checklist_rewards_for_multi_turn_and_multi_step/)  

## 一句话总结
针对多轮多步智能体工具调用中真实可验证奖励缺失与执行环境构建困难的难题，提出 CM2 框架，采用“粗粒度分配、细粒度评估准则”的清单奖励（Checklist Rewards）与混合仿真工具环境，在无规则奖励下显著超越 SFT 基线。

## 研究背景与动机
随着大语言模型智能体逐渐应用于复杂现实任务，智能体需要与人类进行长程多轮交互，并在推理过程中连续调用各种外部工具。然而，现有的智能体后训练很大程度上依赖于规则可验证奖励（RLVR），例如比对最终答案字符串或匹配预设的工具调用轨迹。这类严苛的确定性奖励在现实开放式场景中严重失效——实际交互往往包含澄清提问、建议协商、保持帮助性语调等开放行为，根本不存在唯一的执行金标准。

与此同时，现有多步工具调用强化学习面临着信用分配混乱与环境构建代价巨大的双重瓶颈。若单纯依赖端到端稀疏标量奖励，长交互中关键中间步骤的贡献无法有效回溯；若简单地将标量打分密集化至每一步，又会因 LLM 打分的随机波动被策略优化中的组内归一化放大，导致训练极易崩溃。此外，为数千个真实 API 搭建和维护安全可执行的沙箱环境耗费极高工程成本，严重限制了强化学习的规模化扩展。

为了破解可验证奖励缺失与长程训练不稳定的矛盾，本文的切入角度是重构评估粒度与奖励分配的解耦范式。**核心 idea：用细粒度、二值化且带证据回溯的清单奖励（Checklist Rewards）取代传统标量奖励，在优化时遵循“分配稀疏化、准则密集化”原则，并在覆盖 5,000+ 工具的混合仿真环境中进行端到端强化学习。**

## 方法详解

### 整体框架
CM2 的整体 pipeline 涵盖数据提炼、清单构建、混合环境交互与策略优化四大阶段。首先从大规模合成轨迹中进行两阶段清洗与思维链压缩，构建冷启动监督微调数据集与强化学习数据集；随后基于基准轨迹对每轮交互标注包含前置依赖与权重的二值清单；在强化学习阶段，智能体与具备回放和动态生成的混合工具模拟器进行多轮多步交互；最后通过 LLM 评估每项清单并聚合轨迹级优势，驱动策略迭代。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多轮多步原始工具轨迹<br/>310k 合成对话样本"] --> B["数据过滤与 CoT 压缩<br/>规则筛除 + GPT-5 渐进式验证"]
    B --> C["冷启动监督微调<br/>8k 样本热身 + 特殊 Token 初始化"]
    C --> D["事后清单标注与状态元数据<br/>二值准则 + 前置依赖 + 权重设定"]
    D --> E["混合工具仿真交互<br/>精确命中回放 + 动态 Few-Shot 兜底"]
    E --> F["稀疏分配与细粒度准则聚合<br/>轨迹级聚合规避噪声放大"]
    F --> G["策略优化迭代<br/>GRPO 组相对策略优化"]
```

### 关键设计

**1. 清单奖励建模：将回归评分降维为二值分类**

传统基于 LLM-as-a-Judge 的奖励模型通常输出连续分数或多档打分，但微小的随机打分误差在强化学习组相对优势归一化时会被成倍放大，导致梯度方向震荡甚至反转。为此，CM2 将每轮对话的目标行为解构成若干独立的清单项（Checklist Item）。每个条目包含明确的证据指针（Evidence）、关注步类型（Focus）、二值问题（Question）、通过/失败条件（Pass/Fail criteria）、严格前置约束（Strictness）、依赖集合（Dependency）以及归一化权重 $w$。LLM 裁判只需根据当前轨迹前缀判断条件是否被满足，将开放式打分转化为离散的二值判定，极大收敛了评估方差并增强了可解释性。

**2. 奖励分配与评估准则解耦：分配稀疏化与准则密集化**

在奖励粒度设计上，CM2 区分了“评估准则粒度”（Criteria Granularity）与“奖励分配粒度”（Assignment Granularity）。评估准则若过于粗糙，无法提供足够的中间推理指导；但若将奖励密集分配到每一个单一 step，未完全消除的裁判噪声会频繁侵入每次更新，引发策略崩溃。CM2 最终采取“分配稀疏化、准则密集化”的策略：在评估侧保留密集的清单条款，而在分配侧采用轨迹级（Trajectory-level）聚合。设第 $i$ 条对话总轮数为 $L^{(i)}$，第 $t$ 轮中步骤 $s$ 满足条目 $c$ 时触发奖励 $r^{(i)}_{t,s,c}$，则整条轨迹的聚合标量奖励为：

$$R^{(i)} = \frac{1}{L^{(i)}} \sum_{t=1}^{L^{(i)}} \sum_{s} \sum_{c} w_{t,c} \cdot r^{(i)}_{t,s,c}$$

基于同一 Prompt 采样的 $G$ 条轨迹，通过对 $R^{(i)}$ 进行组内均值扣除与标准差归一化计算优势函数 $A^{(i)}_{\text{traj}}$。该机制利用多步与多项累加自然平滑掉残存的裁判噪声，兼顾了密集指导与优化稳定性。

**3. 依赖感知与奖励回填机制：长程交互中的精准信用分配**

多步复杂工具调用中，某项操作的达标往往依赖于前序工具的正确执行，且单一目标的达成可能跨越多个连续动作。CM2 显式引入依赖集合 $\text{Dep}_{t,c}$，仅当条目 $c$ 的所有先验依赖项在前序状态 $x_s$ 中均已满足，且条目自身在当前步首次由未满足跃迁为满足时，才激活即时奖励：

$$r^{(i)}_{t,s,c} = \mathbf{1}\Big[\prod_{c' \in \text{Dep}_{t,c}} \text{Sat}^{(i)}_{t,c'}(x_s) = 1 \;\land\; \text{Sat}^{(i)}_{t,c}(x_s) = 0 \;\land\; \text{Sat}^{(i)}_{t,c}(x_{s+1}) = 1\Big]$$

为了进一步在步级信用分配中解决延迟满足问题，CM2 设计了奖励回填（Reward Backfilling）机制：当某项指标在后续步骤 $u \ge s$ 最终达成时，凡是前置依赖已满足且自身尚未达成的历史过渡步骤，均回填激活标记 $\tilde{r}^{(i)}_{t,s,c} = 1$。这确保了促成最终成功的关键探索步在更细粒度优势估算中不会被误判为无效动作。

**4. 覆盖 5,000+ 工具的混合仿真环境：无执行沙箱下的低成本训练**

为解决现实 API 难以大规模实例化部署的物理瓶颈，CM2 构建了双轨制混合工具仿真器。当智能体生成的工具调用名称与参数与历史录制轨迹精确一致时，环境直接回放录制输出，实现零延迟、高精度的确定性交互；当智能体探索出未预设的参数组合或分支路径时，模拟器自动退化为 Few-Shot 提示的 LLM 生成模式，基于上下文生成语义自洽的环境响应。配合轻量级 30B（激活 3B）裁判模型，使得整个 RL 训练在无需维护庞大 API 沙箱的前提下，覆盖超 5,000 种工具交互。

### 损失函数 / 训练策略
训练采用基于 VeRL 的 GRPO 算法，策略更新仅在智能体生成的思考内容与动作 token 上计算似然比。为应对长程多轮交互并保证后续轮次具备充足的有效采样样本，训练设置了较大的组采样规模（$G=48$），并将 GRPO 分母中的标准差项按经验固定为 1 以稳定梯度幅度。KL 散度惩罚系数设为 0.001，学习率为 3e-6。模型在 64 张 GPU 上累计训练 680 小时。

## 实验关键数据

### 主实验
主实验在三个主流基准上全面评估：模拟真实用户多轮交互的 $\tau^2$-Bench、高难度函数调用榜单 BFCL-V4（多轮与搜索子集），以及带状态机制的交互式评测 ToolSandbox。对比基线包括冷启动 SFT、基于 RL 数据集继续训练的 SFT、开源模型 30B-A3B-Instruct（同时作为环境裁判模型）以及 8B-Thinking 模型。

| 基准评测 | 指标 / 子集 | Cold-start SFT | SFT on $\mathcal{D}_{\text{RL}}$ | 本文 CM2 (8B) | 裁判模型 (30B-A3B) | 提升幅度 (vs SFT) |
|---|---|---|---|---|---|---|
| $\tau^2$-Bench (Out-domain) | 3领域平均准确率 | 18.59 | 18.36 | **26.76** | 32.03 | +8.17 |
| $\tau^2$-Bench (In-domain 5k) | 3领域平均准确率 | 32.81 (SFT) | - | **41.39** | 32.03 | +8.58 |
| BFCL-V4 (Multi-Turn) | Overall 综合准确率 | 19.37 | 26.75 | **36.50** | 34.25 | +9.75 |
| BFCL-V4 (Web Search) | Overall 综合准确率 | 14.00 | 13.50 | **27.50** | 20.50 | +13.50 |
| ToolSandbox | Overall 综合得分 | 56.19 | 55.32 | **68.20** | 65.24 | +12.01 |

### 消融实验
消融实验重点验证了不同奖励分配粒度（Assignment Granularity）与采样组大小 $G$ 对优化动态与最终稳定性的影响。

| 配置 | 优势分配粒度 | 采样组大小 $G$ | 训练动态表现 | 最终验证集奖励与稳定性 |
|---|---|---|---|---|
| Trajectory-level (CM2) | 轨迹级 (粗粒度) | 48 | 前期学习平稳，中后期持续提升 | **最高**（最优且不崩溃） |
| Trajectory-level (G=24) | 轨迹级 (粗粒度) | 24 | 曲线趋势与 G=48 类似但方差稍大 | 略低于 G=48 配置 |
| Turn-level | 轮次级 (中粒度) | 48 | 前期收敛较快，中期进入平台期 | 中等，中后期出现小幅震荡 |
| Step-level (w/ Backfill) | 步骤级 (细粒度) | 48 | 前期提升最快，但较早遭遇崩塌 | 较差（后期策略崩塌失效） |

### 关键发现
- **分配粒度与稳定性的权衡**：步级分配尽管在训练极早期展现了最陡峭的性能上升斜率，但由于 LLM 裁判的单步判断存在不可避免的偶发误差，该误差被步级归一化放大后迅速导致策略更新发散崩塌；而轨迹级聚合通过对长程序列进行大范围平均，有效滤除了单步随机噪声，实现了平稳单调的性能攀升。
- **超越裁判模型的泛化能力**：仅使用 3B 激活参数的轻量 LLM 作为裁判和仿真器，训练得到的 8B 智能体策略在 BFCL-V4 多轮评测（36.50 vs 32.03）与 ToolSandbox 全局评测（68.20 vs 65.24）中全面超越了该裁判模型自身的直接表现，证明清单奖励的监督信号转化效率远高于直接的蒸馏或打分模仿。
- **SFT 容量饱和与 RL 的突破**：在 8k 的强化学习候选集 $\mathcal{D}_{\text{RL}}$ 上继续进行传统 SFT，模型在 $\tau^2$-Bench 和 ToolSandbox 上基本停滞甚至出现性能回退（如 ToolSandbox 从 56.19 跌至 55.32），显示复杂多轮交互数据单纯依靠模仿学习容易陷入过拟合与误差累积；而 CM2 强化学习在相同数据规模下实现了 10 点以上的净增长。

## 亮点与洞察
- **将连续开放打分重塑为二值清单**：通过将复杂的长程对话行为拆解为带前置依赖、证据定位的二值判定项，巧妙地规避了连续评分在 RL 中的梯度波动难题，构建了一种无真实沙箱与无确定规则下的强化学习替代方案。
- **“分配稀疏化、准则密集化”的设计哲学**：澄清了强化学习中信号丰富度与信用分配频率的内在张力，指出在存在环境模拟与模型判定噪声的复杂系统中，高密度评估配合粗粒度归一化是维持长期稳定学习的最优组合。
- **零真实 API 依赖的大规模扩展范式**：结合确定性 I/O 缓存命中与动态 Few-Shot 模拟，成功将 RL 训练扩展至 5,000+ 工具维度，单条轨迹标注成本低至约 0.1 美元，为通用 Agent 的全域强化学习提供了极具性价比的落地路径。

## 局限与展望
- **长上下文交互依然受限**：受制于训练时的硬件显存与效率约束，RL 训练窗口最大截断在 10k token 和 30 轮交互，面对极端长程交互（如 $\tau^2$-Bench 中超过 200 轮与 30k 上下文）时仍存在明显的长程遗忘与泛化退化。
- **环境模拟的幻觉风险**：在回放未命中的边缘分支中，完全依赖 LLM 伪造工具响应可能存在违反物理规律或工具特定逻辑边界的幻觉，诱导模型学到次优或虚假的调用习惯。
- **未来改进方向**：探索通过对同一轮次生成多个独立清单并进行多裁判投票集成来进一步压低评估噪声；当判定置信度足够高时，尝试动态混合步级与轨迹级奖励，兼收两者的收敛速度与平稳性。

## 相关工作与启发
- **vs RLVR (如 DeepSeek-R1, SWE-RL)**：RLVR 依赖最终答案精确匹配或单元测试执行反馈，只适用于数学、编程等强确定性领域；CM2 引入带结构元数据的二值清单，成功将强化学习推广至无唯一标准答案的多轮人机交互与开放工具调用场景。
- **vs 基于标量评分的 RLHF/Rubric (如 Rubrics as Rewards, OpenRubrics)**：标量或量表回归打分方差大且容易引发奖励黑客攻击（Reward Hacking）；CM2 将准则限定为带因果依赖链条的二值分类，显著压低了评估噪声并提升了奖励可信度。
- **vs 纯 SFT 工具模型 (如 ToolLLM, ToolACE)**：纯 SFT 极易在未见工具或多轮深层交互中产生误差级联并陷入容量瓶颈；CM2 通过试错交互和清单奖励，赋予了模型更强的长程策略纠错与未见场景泛化能力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出面向多轮多步复杂工具调用的清单强化学习框架，确立了“稀疏分配、密集准则”的解耦设计。
- 实验充分度: ⭐⭐⭐⭐☆ 在三大主流多轮多步基准上全面验证，包含深入的分配粒度与组大小消融，但缺乏更大参数量 Base 模型的对比。
- 写作质量: ⭐⭐⭐⭐⭐ 概念界定清晰，公式推导严谨自洽，对训练崩塌机理与噪声放大现象的剖析深刻透彻。
- 价值: ⭐⭐⭐⭐⭐ 为无法构建物理真实执行环境和缺乏规则验证闭环的通用 Agent RL 训练提供了通用、低成本的工程路线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] TIER: Trajectory-Invariant Execution Rewards for Multi-Step Tool Composition](https://papernotes.org/NeurIPS2026/llm_agent/tier_trajectory-invariant_execution_rewards_for_multi-step_tool_composition/)
- [\[NeurIPS 2026\] AEM: Adaptive Entropy Modulation for Multi-Turn Agentic Reinforcement Learning](https://papernotes.org/NeurIPS2026/llm_agent/aem_adaptive_entropy_modulation_for_multi_turn_agentic_reinforcement_learning/)
- [\[NeurIPS 2026\] OpenWebRL: Demystifying Online Multi-turn Reinforcement Learning for Visual Web Agents](openwebrl_demystifying_online_multi_turn_reinforcement_learning_for_visual_web_a.md)
- [\[NeurIPS 2026\] KaliBench: A Fine-Grained Benchmark for Cybersecurity Tool Use on Kali Linux with Runtime-Free Verifiable Rewards](https://papernotes.org/NeurIPS2026/llm_agent/kalibench_a_fine_grained_benchmark_for_cybersecurity_tool_use_on_kali_linux_with/)
- [\[NeurIPS 2026\] Joint Optimization of Tool Creation and Use for Large Language Model Agents](https://papernotes.org/NeurIPS2026/llm_agent/joint_optimization_of_tool_creation_and_use_for_large_language_model_agents/)

</div>

<!-- RELATED:END -->
