---
title: >-
  [论文解读] Agent2World: Learning to Generate Symbolic World Models via Adaptive Multi-Agent Feedback
description: >-
  [NeurIPS 2026][LLM Agent][符号世界模型] 本文提出面向符号世界模型生成的多智能体协同框架 Agent2World，通过深度调研检索补全规范漏洞、沙箱代码迭代开发，以及单元测试与仿真测试双重交互反馈驱动多轮修正，并将可验证轨迹用于 SFT，显著提升了跨 PDDL 与 MuJoCo/TextGame 代码环境的生成质量。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "符号世界模型"
  - "多智能体协同"
  - "交互式代码生成"
  - "自适应单元测试"
  - "拒绝采样微调"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Agent2World: Learning to Generate Symbolic World Models via Adaptive Multi-Agent Feedback

**会议**: NeurIPS 2026  
**arXiv**: [2512.22336](https://arxiv.org/abs/2512.22336)  
**OpenReview**: [https://openreview.net/forum?id=5YAV5SEvXG](https://openreview.net/forum?id=5YAV5SEvXG)  
**代码**: [https://agent2world.github.io](https://agent2world.github.io)  
**领域**: LLM Agent  
**关键词**: 符号世界模型, 多智能体协同, 交互式代码生成, 自适应单元测试, 拒绝采样微调  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_/](https://papernotes.org/NeurIPS2026/llm_agent/agent2world_learning_to_generate_symbolic_world_models_via_adaptive_multi_agent_/)  

## 一句话总结
本文提出面向符号世界模型生成的多智能体协同框架 Agent2World，通过深度调研检索补全规范漏洞、沙箱代码迭代开发，以及单元测试与仿真测试双重交互反馈驱动多轮修正，并将可验证轨迹用于 SFT，显著提升了跨 PDDL 与 MuJoCo/TextGame 代码环境的生成质量。

## 研究背景与动机
符号世界模型（如 PDDL 规划域定义或基于 Python 的可执行仿真器）形式化地编码了环境的状态谓词、动作空间与状态转移逻辑，是基于模型的任务规划、强化学习与具身智能的核心基石。传统符号世界模型严重依赖领域专家耗费大量精力手工编写与精细校验，而大语言模型（LLM）的兴起为从自然语言规范中自动合成符号世界模型提供了可能。然而，从非形式化的自然语言描述自动生成可执行且语义保真的世界模型极具挑战性：其正确性本质上取决于动态执行过程中的行为一致性，而现有开源领域严重缺乏大规模、经可执行验证的高质量标注轨迹数据。

现有工作主要遵循两大范式：一是利用大模型进行单次直接生成，二是基于预定义的静态检验工具（如 PDDL 解析器/规划器或固定轨迹集）进行启发式脚本修复。这些静态验证手段通常仅能捕捉表面语法错误或类型接口不匹配，却完全无法检测交互式动态执行中暴露的深层语义缺陷——例如隐式状态更新冲突、不可达的目标状态、以及不符合物理常识或约束规则的转移行为。此外，已有研究大多停留在无训练的 Prompt 工程或单类型环境（如纯 PDDL 或纯文本游戏），未能从根本上将交互式环境反馈转化为模型本体世界建模能力的进阶。

本文的切入角度是：将世界模型合成建模为一个序贯决策与交互式调试过程，利用角色专门化的智能体协同构建“开发-测试”闭环环境。**核心 idea：构建集「深度调研-代码开发-自适应测试」于一体的工具增强多智能体框架 Agent2World，利用单元测试与 ReAct 仿真测试动态挖掘深层执行缺陷引导迭代修复，并将验证通过的多轮修正交互轨迹通过拒绝采样转化为微调数据，实现推理即数据引擎的双重闭环。**

## 方法详解

### 整体框架
Agent2World 的整体流程将符号世界模型生成拆解为知识合成、模型开发与评测驱动修正三个核心阶段。系统输入为自然语言任务描述，首先由深度调研智能体（Deep Researcher）通过网络检索对不完整规范进行常识补充与结构化梳理；随后模型开发者（Model Developer）在沙箱环境中生成并初步调试候选世界模型；最后测试团队（Testing Team）中的单元测试智能体与仿真测试智能体联合生成针对性用例，驱动开发者进行行为级缺陷修复。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["自然语言任务描述"] --> DR["1. 深度调研知识合成<br/>检索缺失常识并输出结构化规格"]
    DR --> MD["2. 开发者沙箱实现<br/>候选世界模型代码生成与局部调试"]
    MD --> TT["3. 评测驱动多维度自适应测试<br/>程序化单元测试与 ReAct 仿真探索"]
    TT -->|未通过测试 / 结构化诊断报告| MD
    TT -->|全部通过测试| RS["4. 验证引导拒绝采样微调<br/>构建高质量多轮修正轨迹数据集"]
    RS --> Out["终版高保真世界模型 / SFT 策略模型"]
```

### 关键设计

**1. 深度调研知识合成：以网络检索补全规格漏洞**
针对自然语言规范中普遍存在的常识缺失与语义欠说明问题，本文引入配备浏览器检索工具（`browser_search` 与 `browser_open`）的 Deep Researcher 智能体。该智能体首先解析初始任务文本中的潜在疑问与未定义实体关系，随后在多轮交互中主动调用外部搜索引擎（如 Serper API）检索必要的领域常识、物理规律与规则约束，过滤噪声后生成规范化的结构化中间表示。这一步有效避免了大语言模型因幻觉或规范模糊而自作主张捏造环境逻辑，为后续精准建模奠定事实基石。

**2. 开发者沙箱实现：基于执行反馈的快速功能成型**
Model Developer 智能体负责将中间表示翻译为特定形式（如 PDDL domain 代码或 Python 仿真类）。为了防止低级语法与接口错误传导至下游，开发者配备了受控沙箱环境（`sandbox`、`file_tool`、`run_code`）。在生成初始代码后，开发者先通过本地执行检查基础运行态，确保模型定义包含完整的动作签名、状态变量与基础执行入口，消除初级的语法错误（如括号不匹配、未定义常量等），快速交出可进入动态评测的候选工件。

**3. 评测驱动多维度自适应测试：双智能体协同的行为级缺陷诊断**
为彻底解决静态验证无法捕捉动态逻辑漏洞的缺陷，系统设计了由两个专门化测试角色组成的 Testing Team：
- **单元测试智能体（Unit Tester）**：基于规范文档与实现代码，自动化生成 Pytest 风格的细粒度单元测试集，专门检验谓词定义的前置条件、动作效应变更、状态不变量以及边界数值有效性。
- **仿真测试智能体（Simulation Tester）**：在交互沙箱中扮演真实下游规划器或智能体，以 ReAct（Reason + Act）范式在候选环境中执行多步探索并收集交互轨迹，专门排查不可达目标、死锁状态、未捕获异常动作以及隐式时序不一致。

两类测试汇总为包含具体报错堆栈、失败测试用例与环境状态轨迹的结构化诊断报告，反馈给开发者进行精准修复，形成“生成-测试-反思-修正”的闭环。

**4. 验证引导拒绝采样微调：将推理期反馈沉淀为策略模型能力**
为了摆脱对昂贵闭源大模型的持续推理调用依赖，本文进一步将开发者与测试团队的交互闭环形式化为马尔可夫决策过程（MDP）$\mathcal{M}_{\text{MD}}=(\mathcal{S},\mathcal{A},\mathcal{P},\mathcal{R},\gamma)$。状态 $s_t$ 为任务规范与测试团队诊断反馈的拼接，动作 $a_t$ 为开发者提交的补丁或代码。环境转移 $\mathcal{P}$ 对应沙箱重测并生成新诊断，奖励 $\mathcal{R}(s_t,a_t)$ 汇聚单元测试通过率与仿真回报。
系统利用该闭环开展拒绝采样（Verifier-Guided Rejection Sampling），对生成的候选交互轨迹 $\tau=\{(s_t,a_t,o_{t+1})\}_{t=0}^{T-1}$ 进行验证过滤：只有当最终模型同时通过沙箱无报错运行、所有自适应单元测试以及仿真合规检查时，判别器才输出 $V(\tau)=1$。由此过滤构建出包含 1,526 条覆盖 PDDL、MuJoCo 代码、文本游戏以及 MCP 工具环境的高质量多轮修正轨迹数据集 $\mathcal{D}_{\text{RS}}$，对开源骨干模型（Llama-3.1-8B-Instruct）执行全量有监督微调（SFT），使得模型自主学会吸收调试反馈完成自我修正。

## 实验关键数据

### 主实验
论文在三大基准上对 Agent2World 进行了全面评估：涵盖 103 个 PDDL 规划域的 **Text2World**、包含 18 个 MuJoCo 连续/离散动力学环境的 **CWMB**（代码世界模型），以及 32 个复杂推理文本游戏的 **ByteSized32**。模型涵盖 GPT-4.1-mini 与 Llama-3.1-8B-Instruct（含 SFT 版本）。

| 基准数据集 | 核心指标 | Agent2World (Multi) | 之前最佳基线 / 对应模型 | 提升幅度 |
|---|---|---|---|---|
| Text2World (GPT-4.1-mini) | 可执行率 Executability (%) | 93.1 | Text2World (EC=3): 78.2 | +14.9 |
| Text2World (GPT-4.1-mini) | 宏平均宏观 F1 (F1avg, %) | 75.4 | Text2World (EC=3): 60.1 | +15.3 |
| Text2World (Llama-3.1-8B-SFT) | 可执行率 Executability (%) | 44.6 | Llama-8B (Multi 0-shot): 27.7 | +16.9 |
| CWMB (GPT-4.1-mini) | 总体归一化回报 $\mathcal{R}$ | 0.4811 | GIF-MCTS: 0.3488 | +0.1323 |
| CWMB (GPT-4.1-mini) | 离散动作空间准确率 Acc | 0.9174 | GIF-MCTS: 0.9136 | +0.0038 |
| CWMB (Llama-3.1-8B-SFT) | 总体归一化回报 $\mathcal{R}$ | 0.3197 | Llama-8B (Multi 0-shot): 0.2296 | +0.0901 |
| ByteSized32 (GPT-4.1-mini) | 物理现实对齐得分 (Align.) | 0.4768 | Self-Consistency: 0.3562 | +0.1206 |
| ByteSized32 (GPT-4.1-mini) | 可运行游戏率 (Runnable) | 0.8958 | 1-shot Baseline: 0.7500 | +0.1458 |
| ByteSized32 (Llama-3.1-8B-SFT) | 关键动作合规率 (Actions) | 0.9688 | Llama-8B (Multi 0-shot): 0.6744 | +0.2944 |

### 消融实验
在 CWMB 数据集上对 GPT-4.1-mini 驱动的 Agent2World 进行组件剥离消融分析，明确各角色贡献：

| 实验配置 | 离散准确率 Acc | 离散回报 $\mathcal{R}$ | 连续准确率 Acc | 连续回报 $\mathcal{R}$ | 总体准确率 Acc | 总体回报 $\mathcal{R}$ | 说明 |
|---|---|---|---|---|---|---|---|
| Agent2World (完整模型) | 0.9174 | 0.8333 | 0.3575 | 0.3050 | 0.5441 | 0.4811 | 完整三阶段多智能体框架 |
| w/o Deep Researcher | 0.8794 | 0.4407 | 0.3404 | 0.2201 | 0.5201 | 0.2936 | 缺失知识检索，离散回报暴跌 0.3926 |
| w/o Simulation Tester | 0.8920 | 0.5718 | 0.3288 | 0.1577 | 0.5275 | 0.3039 | 缺失交互式动态仿真探索，总体回报跌 0.1772 |
| w/o Unit Tester | 0.6166 | 0.3863 | 0.3025 | 0.1704 | 0.4072 | 0.2423 | 移除基础断言测试，整体性能受损最严重 |

### 关键发现
- **单元测试是功能合规的承重墙**：去除 Unit Tester 导致离散空间准确率断崖式下跌 0.3008，整体控制回报降低 0.2388。这说明细粒度的断言校验是维持符号模型变量与前置条件正确性的基本底线。
- **仿真测试是下游控制效用的放大器**：去除 Simulation Tester 虽然在静态状态预测准确率上掉点有限（-0.0166），但下游规划器的归一化回报大幅下降 0.1772，证明仅凭表面状态对齐不足以支撑规划求解，仿真交互才能暴露长程死锁。
- **错误类型由表层向深层递进**：错误分布统计显示，第 0 轮主要由签名不匹配（27.78%）与模式不匹配（22.22%）等表层语法问题主导；随着测试反馈迭代推进，表层错误几乎归零，错误形态收敛为深层次的动力学方程偏差（Turn 3 仅剩 11.11%）与局部不变量破坏。
- **SFT 微调实现了自我调试范式迁移**：Llama-3.1-8B 经过拒选采样的 1526 条多轮轨迹微调后，平均相对提升达 30.95%，在 Text2World 上的可执行率从 27.7% 跳升至 44.6%，证明小参数开源模型能够通过学习多轮纠错机制显著弥补常识与代码逻辑短板。

## 亮点与洞察
- **多智能体动态测试替代静态检验器**：传统方法依赖人工编写的有限测试轨迹或固定语法校验器，而本文通过 Unit Tester 与 Simulation Tester 根据代码实时行为反向合成对抗性测试用例，实现了全自动的交互式动态诊断。
- **推理期多智能体交互向训练期监督数据的天然转化**：巧妙地将多智能体闭环协作过程抽象为可验证强化学习轨迹环境，通过拒绝采样提纯多轮纠错过程，以低成本方式构建了高质量的自修复微调数据集。
- **可复用的环境合成经验**：从通用未标注文本语料（LIMA）出发合成跨领域世界模型规格，规避了评估基准数据污染，同时展示了从代码沙箱生成高质量代理反馈的通用潜力。

## 局限与展望
- **连续动力学系统生成仍面临物理精度瓶颈**：实验显示所有方法在 CWMB 连续动作空间下的准确率与回报普遍显著低于离散环境，大模型单纯通过代码编写刚体微分方程或数值积分器仍有较大近似误差。
- **计算资源与 Token 消耗较大**：多智能体间的反复试错、网页检索以及多轮代码生成显著增加了推理期的延迟和 Token 开销，尽管作为离线数据引擎是划算的一次性投入，但在线实时部署仍需蒸馏压缩。
- **未来方向**：探索将物理仿真引擎的真实数值微分信号与强化学习在线策略优化（RL with Verifiable Rewards）相结合，进一步突破复杂连续物理世界的生成难题。

## 相关工作与启发
- **vs Text2World (Hu et al., 2025a)**：Text2World 依靠固定轮次的静态 PDDL 规划器错误纠正，容易陷入语法正确但因谓词语义缺失而无法解题的困境；Agent2World 通过深度调研引入外部常识并以自适应测试对齐真实行为，在 F1 分数上大幅领先 15.3 个点。
- **vs GIF-MCTS (Dainese et al., 2024)**：GIF-MCTS 依赖预先收集的黄金离线轨迹提供反馈，且需要耗时复杂的蒙特卡洛树搜索；Agent2World 无需任何人工黄金轨迹标签，利用仿真测试智能体主动探索合成测试信号，获得了更高的规划控制效能（CWMB 回报提高 0.132）。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出自主多智能体自适应测试驱动的符号世界模型生成与轨迹微调闭环。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 PDDL、MuJoCo 控制代码、文本游戏三大类基准，涵盖两类骨干模型、完备消融与人工错误演化追踪。
- 写作质量: ⭐⭐⭐⭐⭐ 问题形式化清晰，系统架构逻辑连贯，错误演变统计与案例分析深入。
- 价值: ⭐⭐⭐⭐⭐ 为具身智能、基于模型的强化学习与环境合成自动化提供了极具实用价值的数据引擎与生成范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Towards High Semantic Fidelity: Hyperdimensional Symbolic Messages in Multi-Agent Communication](https://papernotes.org/NeurIPS2026/llm_agent/towards_high_semantic_fidelity_hyperdimensional_symbolic_messages_in_multi_agent/)
- [\[ECCV 2026\] SymbOmni: Evolving Agentic Omni Models via Symbolic Concept Learning](https://papernotes.org/ECCV2026/llm_agent/symbomni_evolving_agentic_omni_models_via_symbolic_concept_learning/)
- [\[NeurIPS 2026\] AEM: Adaptive Entropy Modulation for Multi-Turn Agentic Reinforcement Learning](https://papernotes.org/NeurIPS2026/llm_agent/aem_adaptive_entropy_modulation_for_multi_turn_agentic_reinforcement_learning/)
- [\[NeurIPS 2026\] ECHO: Terminal Agents Learn World Models for Free](echo_terminal_agents_learn_world_models_for_free.md)
- [\[NeurIPS 2026\] Mental-Models for Multi-Agent Systems](https://papernotes.org/NeurIPS2026/llm_agent/mental_models_for_multi_agent_systems/)

</div>

<!-- RELATED:END -->
