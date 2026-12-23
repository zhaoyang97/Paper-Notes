---
title: >-
  [论文解读] FlowSteer: Towards Agents Designing Agentic Workflows via Reinforced Progressive Canvas Editing
description: >-
  [NeurIPS 2026][LLM Agent][工作流编排] FlowSteer 提出“智能体设计智能体工作流”新范式，构建可执行图状态环境 Workflow Canvas 并采用强化渐进画布编辑，通过 Token 级掩码与结构多样性门控的 GRPO 闭环训练轻量策略模型 Flow-Director，在跨 12 个数学、问答与代码基准上显著超越静态、搜索及现有 RL 基线。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "工作流编排"
  - "强化学习"
  - "GRPO"
  - "画布编辑"
  - "多智能体系统"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/flowsteer_towards_agents_designing_agentic_workflows_via_reinforced_progressive/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/flowsteer_towards_agents_designing_agentic_workflows_via_reinforced_progressive/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# FlowSteer: Towards Agents Designing Agentic Workflows via Reinforced Progressive Canvas Editing

**会议**: NeurIPS 2026  
**arXiv**: [2602.01664](https://arxiv.org/abs/2602.01664)  
**代码**: [https://anonymous.4open.science/r/FlowSteer-9B2E](https://anonymous.4open.science/r/FlowSteer-9B2E)  
**领域**: LLM Agent  
**关键词**: 智能体工作流、强化学习、画布编辑、GRPO、解耦设计器-执行器架构  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/flowsteer_towards_agents_designing_agentic_workflows_via_reinforced_progressive/](https://papernotes.org/NeurIPS2026/llm_agent/flowsteer_towards_agents_designing_agentic_workflows_via_reinforced_progressive/)  

## 一句话总结

FlowSteer 提出了“智能体设计智能体工作流（Agent Designing Agentic Workflows）”新范式，通过可执行图状态环境 Workflow Canvas 与强化渐进画布编辑机制，解耦设计策略与下游执行，利用带 Token 掩码与结构-答案分阶段门控奖励的 GRPO 训练轻量策略模型，在 12 个跨域基准与 6 种主流大模型底座上全面超越静态及搜索基线。

## 研究背景与动机

随着大语言模型在工具使用与自主系统中的广泛渗透，智能体工作流（Agentic Workflow）逐渐成为将高阶任务意图拆解为可执行、可解释且易调试的有向无环图（DAG）的关键桥梁。然而，在现有实际工程落地中，高质量工作流的构建仍高度依赖人类专家手动拖拽、规则化模板编写或大模型的一次性 Prompt 预设。这种重度依赖人力的设计循环不仅成本高昂，且在面对新算子库（Operator Libraries）、异构模型底座（LLM Backends）或不同垂直任务域时极其脆弱，严重阻碍了自适应工作流的大规模泛化。

为了自动化这一流程，学界先后衍生出静态工作流检索、离线监督微调生成（SFT/GRPO）以及基于外部搜索的自动化工作流优化（如 AFlow、GPTSwarm、RobustFlow 等）。然而，现有范式始终面临三项根本性瓶颈：一是构建过程缺乏图级可执行反馈，传统的智能体环境仅停留在文本 token 或外部独立工具调用层级，无法针对正在搭建的工作流图结构本身进行语法校验与拓扑约束评估；二是长程构建中的在轨纠错（in-loop repair）能力缺失，单次生成与外部启发式树搜索在遇到多步编辑中的局部失效时，只能在生成终点承受稀疏且延迟的成败信号，极易诱发直接输出答案的捷径行为（Shortcut Behavior）；三是设计逻辑与任务计算混杂，策略模型难以学习到跨算子与跨底座的可迁移编排元知识。

面对上述核心矛盾，迫切需要一种能够将工作流搭建解构为局部、可验证、可迭代自修复图级编辑的全新交互范式。**核心 idea：解耦“工作流设计”与“下游任务执行”，构建提供单步语法执行反馈的图状态环境 Workflow Canvas，并提出强化渐进画布编辑（Reinforced Progressive Canvas Editing）机制，由轻量级设计策略模型（Flow-Director）逐轮发出原子编辑动作并接受闭环图反馈，通过带环境 Token 掩码与多样性结构门控奖励的 GRPO 进行端到端强化学习。**

## 方法详解

### 整体框架

FlowSteer 核心遵循 ReAct 式交互机制，由一个轻量级策略模型 Flow-Director $\pi_\theta$（基于 Qwen3-8B LoRA 微调）与一个图状态执行环境 Workflow Canvas $\mathcal{C}$ 构成。整个编排流水线分为设计器与执行器显式解耦的两个阶段：Flow-Director 专注于输出包含反思与原子编辑动作的轨迹 $\tau$，画布环境实时校验并推进工作流图状态 $\mathcal{G}_t$；当策略决定终止时，最终解码出的工作流图 $\mathcal{G}_T$ 被移交给冻结的下游执行大模型 $\mathcal{M}_{\text{exec}}$ 跑通得到最终结果 $y_q$。

在训练层面，FlowSteer 在策略轨迹采样中注入两级阶段门控结果奖励 $R(\tau)$，并运用带 Token 掩码的组相对策略优化（GRPO）直接优化 $\pi_\theta$，使模型学会自适应错误诊断、算子配置与结构纠错。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务输入 q 与算子库描述"] --> B["设计器-执行器解耦编排<br/>Flow-Director 输出思考与原子编辑动作"]
    B --> C["可执行图状态环境 Workflow Canvas<br/>双状态机运行语法约束与单步执行反馈"]
    C -->|多轮闭环 diagnose-edit-verify 循环| B
    C -->|触发 finish 动作并满足结构约束| D["确定性工作流解码与下游执行<br/>由冻结的后端 LLM 运行图 G_T"]
    D --> E["端到端画布感知强化学习<br/>Token 掩码与多样性门控奖励的 GRPO 更新"]
```

### 关键设计

**1. 设计器-执行器解耦编排：决策元能力与底层计算的关注点分离**
传统智能体通常让同一个模型既规划网络拓扑又承担具体的数学计算、代码运行和长文本归纳，造成认知负荷过载。FlowSteer 明确将工作流设计与任务执行解耦：策略模型 $\pi_\theta$（Flow-Director）仅负责对有向无环图 $\mathcal{G}=(V, E, \text{attr})$ 的拓扑与节点属性进行编排与迭代，而将计算密集型推理委派给固定的下游执行底座 $\mathcal{M}_{\text{exec}}$。形式化上，整个系统输出对工作流设计轨迹进行边际化：
$$P(y_q \mid q; \pi_\theta, \mathcal{M}_{\text{exec}}) = \mathbb{E}_{\tau \sim \pi_\theta(\cdot \mid q)} \Big[ P_{\text{exec}}(y_q \mid \mathcal{G}_\tau, q, \mathcal{M}_{\text{exec}}) \Big]$$
策略梯度 $\nabla_\theta \mathcal{J}(\theta) = \mathbb{E}_{q, \tau \sim \pi_\theta} [\nabla_\theta \log \pi_\theta(\tau \mid q) \cdot R(\tau)]$ 表明，执行器 $\mathcal{M}_{\text{exec}}$ 仅通过标量奖励 $R(\tau)$ 影响梯度更新。这一特性使得策略模型无需随算子实现细节或底层模型更换而重新微调，赋予了其天然的跨算子库与跨底座零样本迁移能力。

**2. 可执行图状态环境 Workflow Canvas：两阶段状态机与即时错误诊断**
为了让智能体走出纯文本层面的盲目猜测，Workflow Canvas $\mathcal{C}=(\mathcal{G}_t, \mathcal{O}, \mathcal{M}_{\text{exec}}, d^{\text{lib}})$ 维护了由 12 个认知算子（涵盖规划类 Plan/Decompose、求解类 Programmer/Custom/AnswerGen、验证类 Test/Review/Verify、修订类 Revise、集成类 ScEnsemble/Aggregate 以及格式化 Format）与 8 类动作（局部编辑类 add/delete/modify/set_prompt/finish 以及控制流结构 parallel/conditional/loop）构成的图环境。环境内部维护一个双状态有限状态机（FSM）：
- `BUILDING`：正常状态，智能体可执行拓扑增删、属性变更或终止动作；
- `AWAITING_PROMPT`：每当执行 `add` 插入新算子节点后，画布强制转入该状态，要求智能体紧接着通过 `set_prompt` 为该节点配置具体的目标引导 Prompt，随后才切回 `BUILDING`。
这种“添加节点 $\to$ 配置 Prompt”的两步拆解机制，有效将结构拓扑决策与内容语义注入分离，大幅降低了小型语言模型的认知复杂度。每一步编辑后，画布都会执行语法解析、有向无环性检测与前置依赖检查，返回带有成功标志、失败诊断与修复建议的即时执行反馈 $o_t^{\text{exec}}$，形成诊断-编辑-验证的严密闭环。

**3. 渐进式画布编辑：马尔可夫决策过程中的不确定性单调收缩**
渐进式编辑将长程复杂工作流的构建折叠为多轮局部的原子编辑组合：$\mathcal{G}_T = \mathcal{G}_0 \oplus a_1 \oplus a_2 \oplus \dots \oplus a_T$。在每个交互轮次 $t$，Flow-Director 根据完整的历史交互状态 $H_{t-1}$ 分解其输出概率：
$$\log \pi_\theta(a_t^{\text{think}}, a_t \mid H_{t-1}) = \log \pi_\theta(a_t^{\text{think}} \mid H_{t-1}) + \log \pi_\theta(\alpha_t \mid a_t^{\text{think}}, H_{t-1}) + \log \pi_\theta(a_t^{\text{out}} \mid \alpha_t, a_t^{\text{think}}, H_{t-1})$$
理论分析表明，在画布环境提供正信息增益（$I(Z; o_t^{\text{exec}} \mid H_{t-1}) > 0$）与可修复性假设下，策略对真实解的后验分布 $\pi_t$ 在交互过程中逐步收缩，相应的贝叶斯风险势能构成严格的超鞅序列：$\mathbb{E}[V(H_t) \mid H_{t-1}] \le V(H_{t-1})$。这意味着随着编辑轮次的平稳推进，工作流的预期错误率单调递减，从根本上克服了单轮一次性生成无法修正前序偏差的硬伤。

**4. 端到端画布感知强化学习：Token 级掩码与结构多样性门控奖励**
在多轮交互轨迹中直接应用标准 RL 会遭遇严重梯度偏差：轨迹内交织着策略生成的思考与动作 tokens 以及环境返回的反馈 tokens，而环境反馈分布并不包含策略参数 $\theta$。FlowSteer 引入布尔掩码 $\text{mask}_t^{(i)} \in \{0, 1\}$，强制屏蔽环境反馈 tokens，确保梯度估计的严格无偏并显著降低方差：
$$\nabla_\theta \log p_\theta(w_{1:|\tau|}) = \sum_{t=1}^{|\tau|} \text{mask}_t \cdot \nabla_\theta \log \pi_\theta(w_t \mid w_{<t})$$
针对策略模型易利用执行器单步回答走捷径（跳过验证节点直接早停生成答案）的问题，设计了由结构多样性奖励与答案正确性构成的条件门控奖励：
$$R(\tau) = -1 + R_{\text{diversity}}(\tau) + \mathbb{I}\{R_{\text{diversity}}(\tau) = 1\} \cdot R_{\text{answer}}(\tau)$$
其中 $R_{\text{diversity}}(\tau) \in [0, 1]$ 严格聚合四项结构检查：是否包含审查算子 $R_{\text{checker}}$、是否以 Format 结尾 $R_{\text{format}}$、是否至少包含 3 个不同算子 $R_{\text{operator}}$，以及是否包含并行/条件/循环控制流 $R_{\text{control}}$。只有当四项全满达成 $R_{\text{diversity}}=1.0$ 时，最终答案的奖励 $R_{\text{answer}} \ge 0$ 才被解锁并抵消 $-1$ 的基础惩罚；未达标轨迹的收益严格为负（$R(\tau) \in [-1, 0)$）。这在优势归一化下形成了正负号的天然隔离，强力压制了退化工作流与早停捷径。

### 一个完整示例

以 AIME 2025 竞赛级数学难题的求解过程为例，展示 Flow-Director 与 Workflow Canvas 的 9 轮闭环构建轨迹：
1. **轮次 1**：Flow-Director 分析题目条件，在 `<think>` 中判断该题需分步审题并寻找数值模式，发出 `<action>add(Plan)</action>`。画布捕获动作，节点数变为 1 并切入 `AWAITING_PROMPT`。
2. **轮次 2**：策略发出 `<action>set_prompt(Plan, "提取题目中的组合约束与递推关系")</action>`，画布配置参数并切回 `BUILDING`。
3. **轮次 3-4**：策略分析高精度计算需求，发出 `<action>add(Programmer)</action>`，继而在下一步设置 Python 沙箱脚本提示词以暴力搜索前 10 项数列并验证猜想。
4. **轮次 5-6**：为防止程序代码逻辑偏差，策略添加 `<action>add(Verify)</action>` 并配置逻辑自检提示词，执行双路对齐。
5. **轮次 7-8**：为满足输出协议，策略添加 `<action>add(Format)</action>` 并配置整型格式化抽取提示。
6. **轮次 9**：策略检查当前工作流包含 Plan $\to$ Programmer $\to$ Verify $\to$ Format 共 4 个算子，满足结构多样性要求，发出 `<action>finish</action>`。画布校验通过，交由 GPT-OSS-120B 执行，成功输出唯一整数解。

## 实验关键数据

### 主实验

FlowSteer 在 6 个分布内（IID）和 6 个分布外（OOD）基准上与主流方法进行全面对比，基座策略模型统一为 Qwen3-8B（LoRA），工作流方法执行底座统一采用 GPT-4o-mini。涵盖数学（GSM8K、MATH、MathQA、AIME 2025）、问答（HotPotQA、SQuAD v2、TriviaQA、NaturalQuestions）与代码（MBPP、HumanEval、APPS、DS-1000）三大领域。

| 数据集 | 任务类型 | 指标 | Qwen3-8B (Zero-Shot) | GPT-4o-mini (Zero-Shot) | AFlow (4o-mini) | Router-R1 (4o-mini) | FlowSteer (本文, 4o-mini) | 相对 4o-mini 提升 ($\Delta \uparrow$) |
|---|---|---|---|---|---|---|---|---|
| **HotPotQA** (IID) | 多跳问答 | EM / F1 | 67.19 / 74.05 | 63.28 / 73.03 | 68.75 / 77.90 | 72.00 / 79.84 | **78.12 / 84.98** | +14.84 / +11.95 |
| **SQuAD v2** (IID) | 阅读理解 | EM / F1 | 54.69 / 61.54 | 47.66 / 59.42 | 73.44 / 82.41 | 59.84 / 65.29 | **78.12 / 83.67** | +30.46 / +24.25 |
| **GSM8K** (IID) | 初等数学 | Accuracy | 91.41 | 92.97 | 94.53 | 94.01 | **96.09** | +3.12 |
| **MATH** (IID) | 竞赛数学 | Accuracy | 66.41 | 60.94 | 70.31 | 76.56 | **81.25** | +20.31 |
| **MBPP** (IID) | Python代码 | Pass@1 | 63.28 | 64.84 | 83.20 | 73.43 | **84.38** | +19.54 |
| **HumanEval** (IID) | 代码补全 | Pass@1 | 81.25 | 82.81 | 90.62 | 85.15 | **92.96** | +10.15 |
| **TriviaQA** (OOD) | 开放问答 | EM / F1 | 60.16 / 69.17 | 71.09 / 81.40 | 73.44 / 82.50 | 75.78 / 80.43 | **79.69 / 84.11** | +8.60 / +2.71 |
| **NaturalQuestions** (OOD) | 检索问答 | EM / F1 | 39.84 / 50.75 | 39.84 / 51.42 | 42.97 / 49.92 | 49.22 / 52.79 | **54.69 / 62.56** | +14.85 / +11.14 |
| **MathQA** (OOD) | 多步骤数学 | Accuracy | 75.00 | 79.69 | 83.59 | 80.47 | **88.67** | +8.98 |
| **AIME 2025** (OOD) | 高难度数学 | Accuracy | 16.66 | 10.00 | 13.33 | 10.00 | **26.67** | +16.67 |
| **APPS** (OOD) | 算法竞赛题 | Pass@1 | 39.84 | 40.62 | 42.97 | 42.95 | **49.21** | +8.59 |
| **DS-1000** (OOD) | 数据科学代码 | Pass@1 | 34.38 | 45.31 | 53.91 | 42.97 | **58.59** | +13.28 |
| **IID 平均** | 综合评估 | EM / F1 / Acc | 60.94 / 67.80 / 75.59 | 55.47 / 66.23 / 75.39 | 71.10 / 80.16 / 84.67 | 65.92 / 72.57 / 82.29 | **78.12 / 84.33 / 88.67** | +22.65 / +18.10 / +13.28 |
| **OOD 平均** | 泛化评估 | EM / F1 / Acc | 50.00 / 59.96 / 41.47 | 55.47 / 66.41 / 43.91 | 58.21 / 66.21 / 48.45 | 62.50 / 66.61 / 44.10 | **67.19 / 73.34 / 55.79** | +11.72 / +6.93 / +11.88 |

### 消融实验

针对系统架构各关键组件及 RL 优化项在 12 个数据集上的消融表现（底座为 GPT-4o-mini）：

| 配置 / 消融项 | GSM8K (Acc) | MATH (Acc) | HotPotQA (F1) | SQuAD v2 (F1) | HumanEval (Pass@1) | AIME 2025 (Acc) | DS-1000 (Pass@1) | 综合机制说明 |
|---|---|---|---|---|---|---|---|---|
| **FlowSteer (完整模型)** | **96.09** | **81.25** | **84.98** | **83.67** | **92.96** | **26.67** | **58.59** | 包含完整画布、多轮交互、Token掩码与结构门控 |
| **w/o Agent** (无设计智能体) | 94.53 | 70.31 | 78.91 | 70.63 | 83.59 | 23.33 | 40.63 | 退化为规则固定模板，丧失复杂任务编排自适应性 |
| **w/o Multi-turn** (单轮直接生成) | 91.41 | 75.00 | 81.09 | 66.48 | 88.28 | 20.00 | 41.41 | 失去在轨诊断修复能力，长程规划严重衰退 |
| **w/o Canvas** (无执行环境反馈) | 94.53 | 73.44 | 79.53 | 69.53 | 85.16 | 10.00 | 45.31 | 无法获取结构语法与前置依赖错误，问答与高难数学掉点剧烈 |
| **w/o RL** (无强化学习微调) | 91.41 | 71.81 | 82.19 | 67.66 | 89.06 | 20.00 | 49.22 | 依赖基座自省容易产生语法错误和死循环 |
| **w/o Token Mask** (无反馈掩码) | 93.75 | 67.97 | 76.32 | 80.23 | 89.84 | 23.33 | 46.88 | 反馈 tokens 混入策略梯度引入巨大噪声与方差 |
| **w/o Div. Reward** (无多样性奖励) | 94.53 | 70.31 | 75.44 | 79.43 | 88.28 | 16.67 | 46.09 | 策略坍塌为仅由单个求解算子组成的极简工作流 |
| **w/o Cond. Rel.** (无条件门控释放) | 91.41 | 74.21 | 78.79 | 79.69 | 89.84 | 23.33 | 50.78 | 提前释放答案奖励导致模型过早生成捷径，忽视检验算子 |

### 关键发现

- **核心模块贡献排序**：去除执行环境反馈（w/o Canvas）与去除多轮交互（w/o Multi-turn）对长程高难度推理（AIME 2025 从 26.67% 分别跌落至 10.00% 和 20.00%）造成了最毁灭性的打击，证明在轨报错反馈与逐步探索是复杂问题求解的决定性支柱。
- **算子库可扩展性与缩放规律**：当算子库规模从 4 个基础算子扩展到 14 个扩展算子时，全域总体准确率从 63.6 持续攀升至 74.6；若将 Programmer 替换为支持即时状态交互的 Jupyter 算子，MATH 进一步从 81.25% 跃升至 84.38%，证明框架具备极佳的即插即用扩容弹性。
- **跨底座正向迁移与小模型杠杆**：在 6 种异构 LLM 底座（DeepSeek-V3.2、Grok-4.1-Fast、GPT-5.2、Claude-Opus-4.5、Gemini-3-Flash、Qwen-Plus-Latest）上，FlowSteer 编排的工作流均带来显著优于零样本底座的性能表现，越弱的底座获得的增益越显著；同时本地开源 GPT-OSS-120B 底座展现出超越商用 API 的收敛稳定性与同等交互轮次，印证了零 API 成本离线训练的实用价值。
- **资源与编排效率**：相比 MCTS 式搜索优化基线（AFlow），FlowSteer 在达到更高准确率的同时，将单任务的 Token 开销削减了 60% 以上，平均交互轮次收敛在 7~13 步之间，避免了盲目分支展开带来的组合爆炸。

## 亮点与洞察

- **首创“智能体设计工作流”的解耦新范式**：不同于以往将智能体局限于特定步骤执行者的思路，FlowSteer 将编排过程提升为离散图编辑 MDP，让轻量级模型作为总架构师，通过与环境的单步交互生成复杂软件工程级的工作流图。
- **双阶段状态机消解认知过载**：巧妙利用 `BUILDING` 与 `AWAITING_PROMPT` 状态轮转，将“选什么算子”与“写什么提示词”两个不同抽象层级的决策正交解耦，使 8B 规模的轻量模型能够稳定输出工业级规范的复杂配置。
- **数学严谨的符号正负隔离奖励机制**：通过多样性约束与条件门控，使得非法或走捷径的轨迹回报恒定为负（$[-1, 0)$），合法结构回报恒定非负（$\ge 0$），在理论与实现上完美契合了 Advantage 居中归一化的更新特性，解决了多轮 Agent RL 极易崩溃走捷径的核心痛点。

## 局限与展望

- **长程历史上下文的内存瓶颈**：随着交互轮数增加，Flow-Director 依赖完整历史上下文来推断下一步动作。当下游推理步数极多时，早期规划细节容易在超长上下文中被稀释，可能引发局部次优决策或显存膨胀。
- **误差级联与不可逆回溯开销**：若前期规划算子（如 Decompose）产生了有偏差的子问题拆解，后续求解算子虽有验证机制但仍可能陷入局部误区；当前的图删除与修改算子虽然支持回溯，但在长轨迹下回溯代价较高。
- **未来演进方向**：作者指出下一步将探索面向工作流编排的分层上下文压缩与检索增强记忆（RAG-based Canvas Memory），并引入端到端动态子图并行分治，进一步增强 FlowSteer 在复杂工业软件流水线中的鲁棒性。

## 相关工作与启发

- **vs. AFlow / GPTSwarm**: AFlow 和 GPTSwarm 采用蒙特卡洛树搜索（MCTS）或图重写算法，虽然具备在轨结构搜索能力，但缺乏可泛化的参数化策略模型，每次面对新问题均需从头展开昂贵搜索；FlowSteer 通过端到端强化学习将编排经验内化到 Flow-Director 参数中，单次前向交互即是高效编排。
- **vs. Router-R1 / AgentFlow**: Router-R1 局限于一次性粗粒度路由，缺乏多轮图拓扑细粒度演进；AgentFlow 缺乏算子级的 Prompt 定制能力。FlowSteer 提供了细粒度原子图编辑与定制化 Prompt 注入的双重支持。
- **vs. ReAct / Toolformer**: 传统工具使用将环境局限于外部 API 返回的文本；FlowSteer 创造了图状态的可执行抽象 Workflow Canvas，将 Agent 环境本身升级为支持编译校验与局部修复的交互式开发引擎。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] On Time, Within Budget: Constraint-Driven Online Resource Allocation for Agentic Workflows](https://papernotes.org/NeurIPS2026/llm_agent/on_time_within_budget_constraint_driven_online_resource_allocation_for_agent/)
- [\[ECCV 2026\] AGE: Agentic Gaussian Editing in 3D Scenarios](https://papernotes.org/ECCV2026/llm_agent/age_agentic_gaussian_editing_in_3d_scenarios/)
- [\[NeurIPS 2026\] BankerToolBench: Evaluating AI Agents in End-to-End Investment Banking Workflows](bankertoolbench_evaluating_ai_agents_in_end_to_end_investment_banking_workflows.md)
- [\[NeurIPS 2026\] Are Agents Ready to Teach? A Multi-Stage Benchmark for Real-World Teaching Workflows](https://papernotes.org/NeurIPS2026/llm_agent/are_agents_ready_to_teach_a_multi_stage_benchmark_for_real_world_teaching_workfl/)
- [\[ECCV 2026\] PPTArena: A Benchmark for PowerPoint Editing](https://papernotes.org/ECCV2026/llm_agent/pptarena_a_benchmark_for_powerpoint_editing/)

</div>

<!-- RELATED:END -->
