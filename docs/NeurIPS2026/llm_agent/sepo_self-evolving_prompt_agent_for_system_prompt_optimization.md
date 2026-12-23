---
title: >-
  [论文解读] SePO: Self-Evolving Prompt Agent for System Prompt Optimization
description: >-
  [NeurIPS 2026][LLM Agent][系统提示词优化] 提出了自演化提示词优化框架 SePO，通过自指设计让单个提示词智能体借助开放式进化搜索同时优化任务智能体与自身的系统提示词，经两阶段训练实现跨任务通用提示词优化能力的跃升。 在大语言模型智能体广泛应用于复杂推理、代码生成与决策规划的背景下…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "系统提示词优化"
  - "自演化智能体"
  - "开放式进化搜索"
  - "两阶段训练"
  - "自指闭包"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/sepo_self-evolving_prompt_agent_for_system_prompt_optimization/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/sepo_self-evolving_prompt_agent_for_system_prompt_optimization/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# SePO: Self-Evolving Prompt Agent for System Prompt Optimization

**会议**: NeurIPS 2026  
**arXiv**: [2606.04465](https://arxiv.org/abs/2606.04465)  
**代码**: [https://github.com/taowangcheng/SePO](https://github.com/taowangcheng/SePO)  
**领域**: LLM Agent  
**关键词**: 系统提示词优化, 自演化智能体, 开放式进化搜索, 两阶段训练, 自指闭包  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/sepo_self-evolving_prompt_agent_for_system_prompt_optimization/](https://papernotes.org/NeurIPS2026/llm_agent/sepo_self-evolving_prompt_agent_for_system_prompt_optimization/)  

## 一句话总结
提出了自演化提示词优化框架 SePO，通过自指设计让单个提示词智能体借助开放式进化搜索同时优化任务智能体与自身的系统提示词，经两阶段训练实现跨任务通用提示词优化能力的跃升。

## 研究背景与动机
在大语言模型智能体广泛应用于复杂推理、代码生成与决策规划的背景下，系统提示词优化（System Prompt Optimization）成为无需调整底层模型权重即可引导智能体行为的关键手段。相比于权重微调或外部工作流编排，系统提示词优化能够产生人类可读、跨模型通用的自然语言指令，并在下游场景中展现出极高的灵活性与适配性。

然而，现有的系统提示词优化范式存在一个根本性的非对称缺陷：无论是黑盒启发式搜索、文本梯度反向传播（如 TextGrad），还是跨任务元学习（如 MetaSPO），都依赖一个外挂的提示词智能体（Prompt Agent）读取评测反馈并为任务智能体生成新提示词。这个负责驱动整个优化循环的提示词智能体本身却完全由人工手工编写，其系统提示词在整个优化过程中始终保持固定。这种将优化器置于优化循环之外的设计，使得优化上限被牢牢限制在人类专家的经验水平，无法随着接触任务数量的增加而积累优化技巧与自我纠错能力。即使如 PromptBreeder 尝试共同演化任务提示与突变提示，其元指令栈的顶层（Hyper-mutation prompt）仍旧是静态手工规则，从未实现自演化的真正闭环。

针对这一核心瓶颈，本文主张将提示词智能体自身的系统提示词与任务智能体的系统提示词同等视为优化目标。**核心 idea：构建自指闭包（self-referential closure），让提示词智能体将自身视为一个专门负责优化提示词的特殊任务智能体，通过开放式进化搜索与“多任务预训练 + 目标任务微调”两阶段管线，使提示词优化从静态手工工具演化为可跨任务泛化与自我强化的通用智能体技能。**

## 方法详解

### 整体框架
SePO 将任务智能体优化与提示词智能体自我优化统一形式化为相同的目标函数。对于普通任务 $T = (\mathcal{D}, S)$，任务智能体 $A_{(p, M, W)}$ 的优化目标是寻找使期望打分最大的系统提示词 $p^\star$：
$$p^\star = \arg\max_{p} \mathbb{E}_{(x,y)\sim\mathcal{D}} [S(x, y, A_{(p,M,W)}(x))]$$
提示词智能体 $\tilde{A}_{(\tilde{p}, \tilde{M}, \tilde{W})}$ 的输入则定义为由任务 $T$、任务智能体 $A$ 和评测结果 $E$ 构成的元三元组 $\tilde{x} = (T, A, E)$。在此基础上，SePO 构建了元提示任务 $\tilde{T} = (\tilde{\mathcal{D}}, \tilde{S})$，从而将提示词智能体自身系统提示词 $\tilde{p}$ 的演化同样表达为标准优化问题：
$$\tilde{p}^\star = \arg\max_{\tilde{p}} \mathbb{E}_{(T,A,E)\sim\tilde{\mathcal{D}}} [\tilde{S}(T, A, E, \tilde{A}_{(\tilde{p},\tilde{M},\tilde{W})}(T,A,E))]$$

由于两个层次的优化在数学形式上完全同构，SePO 采用统一的开放式进化搜索算法（Algorithm 1），并通过两阶段管线驱动优化：预训练阶段在多任务池上激活自指闭包演化出通用提示词智能体 $\tilde{p}^\star$；微调阶段则固定使用该 $\tilde{p}^\star$ 去针对具体目标任务演化任务提示词 $p^\star$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多任务训练池 / 目标任务输入<br/>任务描述 + 失败/成功平衡评测集"] --> B["自指提示词智能体生成候选<br/>预训练优化自身系统提示 / 微调优化任务提示"]
    B --> C["平衡样本评测与适应度打分<br/>计算相对父节点的准确率增量 delta"]
    C --> D["自适应温度与子代惩罚采样<br/>Softmax 采样防早熟与局部最优"]
    D --> E["踏脚石归档与准入筛选<br/>keep_better 策略保留高质量变体"]
    E -->|迭代 G 代演化| F["最优系统提示词输出<br/>预训练输出 p_tilde* / 微调输出 p*"]
```

### 关键设计

**1. 自指提示词演化闭环：消除人工元优化器顶层**
传统方法无法让提示词智能体自我提升的根源在于将优化器与被优化对象割裂。SePO 打破了这一界限，确立了自指闭包机制：在预训练阶段，提示词智能体接收包含自身运行历史、任务描述及评测对比的输入，调用其当前的系统提示词 $\tilde{p}$ 来生成下一代提示词 $\tilde{p}'$。这一机制完全免去了为提示词智能体单独手工编写“元优化器”的需求，让同一套演化逻辑自洽地覆盖任务层与元层。演化出的最佳提示词内生出极具针对性的五大防御性原则：严防思维链（CoT）被过度压缩截断、保持领域理论深度、防范基于单个测试用例的过拟合与臆测规则、保留已有有效推理机制、以及直接生成可执行的具体操作指令而非空洞元指令。

**2. 开放式进化搜索与踏脚石归档：跳出局部极值陷阱**
提示词空间的非凸性与离散性使得传统基于单步贪心或局部线性的搜索极易陷入局部最优。SePO 引入带有记忆特性的开放式进化搜索，维护一个优质提示词候选档案库（Archive）。子代候选提示词基于相对于父节点的样本准确率差值进行适应度评估：
$$s_a = \mathrm{acc}_{\mathrm{new}} - \mathrm{acc}_{\mathrm{old}}, \qquad \mathrm{RER}(a) = \frac{\mathrm{acc}_{\mathrm{new}} - \mathrm{acc}_{\mathrm{old}}}{\max(1 - \mathrm{acc}_{\mathrm{old}}, 1/T, 10^{-9})}$$
档案库采用 `keep_better` 准入规则，仅接纳在带噪声宽容度下优于或等于父节点的候选。为了兼顾深挖潜力和探索盲区，父节点从档案库中的采样概率受到自适应温度 $\tau$ 与子代数量惩罚的双重调节：
$$\Pr(a) \propto \exp\left(\frac{s_a - \max_b s_b}{\tau}\right) \cdot \frac{1}{(1 + c_a)^{0.4}}, \qquad \tau = \max\left(\frac{2}{3}(\max_b s_b - \min_b s_b), 0.05\right)$$
其中 $c_a$ 为父节点已产生的子代数量。当档案库内分数离散度大时，温度自动放大促使算力集中在优势分支；子代惩罚项则抑制过度采样单一节点，促使演化算力流向此前被忽视但具备潜力的“踏脚石（stepping stones）”候选，从而有效防止搜索过早停滞。

**3. 两阶段训练与贪心任务配比：摊薄演化开销并强化泛化能力**
若针对每个目标任务都从头运行自指演化，计算成本将成倍增长。SePO 采用“预训练 + 微调”解耦架构：
- **预训练阶段**：在多样化的任务混合池（如包含 ARC-AGI-1、LIMO、STEM 及 MBPP）上运行 $G=5$ 代、$K=2$ 并行子代的自指演化，一次性炼出泛化性能优异的通用系统提示词 $\tilde{p}^\star$；
- **微调阶段**：在面对目标任务时，直接加载已固化的 $\tilde{p}^\star$ 作为提示词智能体，仅针对目标任务智能体的系统提示词 $p$ 执行高效的特定任务演化。
为了科学构建预训练任务池，SePO 设计了贪心任务选择启发式算法：结合 LLM 评委对任务技能相似度 $\mathrm{TaskSim}$ 与格式相似度 $\mathrm{FormatSim}$ 的评估，在目标任务相关性 $U(d; \mathcal{T})$ 与已选任务多样性 $\mathrm{Div}(d, M)$ 之间权衡打分：
$$\mathrm{Score}(d \mid M) = \lambda U(d; \mathcal{T}) + (1-\lambda) \mathrm{Div}(d, M)$$
通过选取前 $k$ 个任务并在代理任务（AIME'25 与 ARC-AGI-1）训练集上验证，锁定规模为 4 的优质任务混合，既避免了小规模任务池缺乏互补性的缺陷，又消除了 8 任务全量池稀释梯度信号、难以收敛统一优化技能的问题。

### 一个完整示例
以代码生成任务 MBPP 为例，演示 SePO 的微调演化过程：
1. **输入装配**：提示词智能体（搭载预训练所得的 $\tilde{p}^\star$，底座为 Gemini 3.1 Pro Preview）接收 MBPP 的任务说明、任务智能体（DeepSeek-V3.2，温度 0）参数配置、初始手工提示词 $p^{(0)}$（Manual-CoT，仅要求“Think step by step”并用 `<ANSWER>` 标签包裹代码），以及 16 个训练用例的运行结果（约 1:1 混合错误和成功案例）。
2. **错误诊断与针对性自省**：提示词智能体在 $\tilde{p}^\star$ 的防御性原则指导下分析失败用例，发现任务智能体因全局命名空间冲突频繁在内建函数 `max()` / `min()` 处抛出 `TypeError`，并且在单元素元组断言时误将括字符当成普通字符串处理。
3. **定向提示词变异**：提示词智能体生成变异子代 $p'$，不仅保留原本的解题身份和格式规范，而且补充了一整套防御性编码指南：显式禁止调用全局 `max()` / `min()` 而改写内联 `if/else` 比较；强制将 helper 函数和 import 语句写在主函数内部；针对测试集语法陷阱添加括号和类型检查规则。
4. **评测与入库**：在评测子集上执行任务智能体，准确率从基线显著提升，增量打分 $s_a > 0$，该候选成功作为高价值踏脚石被收入档案库 $\mathcal{A}$，并在后续世代中演化出能在 MBPP 上达到 96.20% 准确率的最终提示词。

## 实验关键数据

### 主实验
在涵盖竞赛级数学（AIME'25）、抽象视觉逻辑（ARC-AGI-1）、研究生级自然科学（GPQA）、Python代码合成（MBPP）和组合约束网格（Sudoku）五大任务上，任务智能体采用 DeepSeek-V3.2，提示词智能体采用 Gemini 3.1 Pro Preview。SePO 与各基线在独立测试集上的表现如下（5 次随机种子均值）：

| 方法 | AIME’25 (pass@1) | ARC-AGI-1 (pass@3) | GPQA (pass@1) | MBPP (pass@1) | Sudoku (pass@1) | 平均准确率 (Avg.) |
|---|---|---|---|---|---|---|
| **Manual-CoT** | 57.55 | 37.30 | 76.46 | 91.20 | 96.95 | 71.89 |
| **TextGrad** | 55.99 | 34.75 | 74.44 | 90.15 | 96.60 | 70.39 |
| **MetaSPO** | 57.71 | 37.27 | 75.51 | 89.30 | 96.80 | 71.32 |
| **SePO-Specialist** | 60.94 | 37.46 | 76.72 | 95.55 | 99.80 | 74.09 |
| **SePO-Generalist** | **64.22** | **43.39** | **78.18** | **96.20** | **99.90** | **76.38** |

### 消融实验
为验证自指演化与开放式进化机制各自的必要性，在 SePO-Generalist 配置下进行核心组件消融（5 次运行均值）：

| 配置 | AIME’25 | ARC-AGI-1 | GPQA | MBPP | Sudoku | 平均准确率 | 说明 |
|---|---|---|---|---|---|---|---|
| **SePO-Generalist (完整)** | **64.22** | **43.39** | **78.18** | **96.20** | **99.90** | **76.38** | 完整模型 |
| **w/o Self-Improvement** | 62.81 | 39.76 | 76.21 | 95.95 | 99.95 | 74.94 | 去除预训练自指演化，提示词智能体退化为手工种子，均分下降 1.44 |
| **w/o Open-Ended Evolution** | 57.24 | 41.58 | 73.74 | 91.10 | 99.55 | 72.64 | 移去档案库退化为线性局部搜索，均分下降 3.74（AIME'25 重挫 6.98） |

### 关键发现
- **打破固定优化器天花板**：TextGrad 和 MetaSPO 由于优化器本身静态且未参与学习，在多数任务上甚至落后于未优化的 Manual-CoT 基线（平均得分分别为 70.39 和 71.32，Manual-CoT 为 71.89）。而 SePO-Generalist 在所有任务上全面刷新 SOTA，均分提升达 4.49 点，证明了优化优化器自身的必要性。
- **跨任务泛化并非死记硬背**：在预训练任务池完全排除 Sudoku 的情况下，SePO-Generalist 仍能将 Sudoku 测试准确率从 96.95% 提升至 99.90%；在与目标任务无重合的预训练组合下，ARC-AGI-1 和 AIME'25 依然全面超越 Manual-CoT，证明自指预训练沉淀出的是真正的通用提示词元优化技能。
- **多模型配对鲁棒性**：当将底层模型切换为 Gemini 3.1 Flash-Lite Preview（任务智能体）与 Claude Opus 4.6（提示词智能体）时，SePO-Generalist 相比 Manual-CoT 再次取得全面增长（平均 67.95 升至 70.08，净胜 +2.13 点），确认了框架与模型无关的普适性。
- **两阶段开销高度可摊薄**：单次预训练消耗 $37.14，均摊至 5 个任务仅为每任务 $7.43，加上 $2.41–$15.51 的微调开销后，不仅显著便宜于每个任务单独进行双阶段演化的 SePO-Specialist（$5.72–$37.63），而且在大数任务上相较单阶段的 TextGrad（$14.75–$26.52）具备更强成本竞争力。

## 亮点与洞察
- **自指闭关设计的哲学对称性**：将“提示词优化”这一动作本身形式化为标准的“智能体任务”，避免了引入形形色色的元优化器元元优化器（Infinite Regress）死循环。用同一套逻辑优化自身与被管理者，构筑了类似 Gödel Machine 的极简优雅架构。
- **1:1平衡用例采样的直觉反转**：在向提示词智能体提供反思反馈时，仅提供失败案例会导致模型过度矫正边缘特例而破坏主线能力；纯成功案例则无法提供有效梯度。SePO 采用 1:1 强弱均衡配比，使得演化出的提示词具备强大的“防回退（regression-avoidance）”特性。
- **踏脚石思想的工程落地**：将基于惩罚项的采样算法引入提示词演化，克服了 LLM 在离散文字空间极度容易陷入局部语言极值的通病，为后续智能体工作流（Workflow）演化、工具使用演化提供了坚实的算法样板。

## 局限与展望
- **作者承认的局限**：受制于上下文窗口与计算开销，目前的预训练阶段仅运行了 5 代，且主要在文本提示词空间中演化，尚未将智能体使用的 Python 工具代码、外部工作流（Workflow DAG）或多智能体交互拓扑纳入同一自指演化闭环。
- **实验设计的边界条件**：预训练任务组合的选择目前依赖于半手工的贪心启发式打分与 LLM 评委判断，任务池的优选策略仍缺乏端到端的理论保证。
- **未来改进方向**：可进一步将强化学习（如 PPO/GRPO）引入自指循环，或结合在线环境交互，使智能体能够根据动态环境反馈持续在线自演化自身系统提示与工具协议。

## 相关工作与启发
- **vs TextGrad**: TextGrad 通过反向传递自然语言批评来微调提示词，但其评价器与梯度生成逻辑完全由人工硬编码；SePO 的提示词智能体在循环内自我提升，并在复杂多步推理任务中超越了局部梯度下降所面临的局部极小。
- **vs PromptBreeder**: PromptBreeder 虽探索了元提示词演化，但其顶部 Hyper-mutation 依然是静态人工设计的，且优化过程紧密绑定在单一任务中；SePO 实现了真正的全闭环自指，并通过“预训练-微调”两阶段设计完成了跨任务知识沉淀与能力泛化。
- **vs MetaSPO**: MetaSPO 试图元学习出一个全任务统一的全局共享提示词，难以兼顾不同领域的独特推理特征；SePO 元学习出来的是“优化提示词的能力（Agent）”，在具体任务上仍可因地制宜生成定制化的精细化工作流。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在系统提示词优化中实现完全闭环的自指演化设计，消除了多层元指令的静态栈顶。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖数学、抽象推理、科学、代码与数独五大多样化基准，消融实验、跨任务泛化、跨模型验证及成本拆解极其详实。
- 写作质量: ⭐⭐⭐⭐⭐ 形式化严谨自洽，哲学动机与算法流程阐述清晰透彻，附录给出了完整演化前后提示词对比。
- 价值: ⭐⭐⭐⭐⭐ 为自动化智能体设计、Prompt Engineering 自动化及长期自我改进智能体提供了极其重要的范式转移参考。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] AgentGrad: Intervention-guided Prompt Optimization for Multi Agent Systems](https://papernotes.org/NeurIPS2026/llm_agent/agentgrad_intervention-guided_prompt_optimization_for_multi_agent_systems/)
- [\[NeurIPS 2026\] MAGE: Multi-Agent Self-Evolution with Co-Evolutionary Knowledge Graphs](https://papernotes.org/NeurIPS2026/llm_agent/mage_multi-agent_self-evolution_with_co-evolutionary_knowledge_graphs/)
- [\[NeurIPS 2026\] The Complexity Kink: A Prompt-Side Structural Complexity Index for Code-Generation Reliability](https://papernotes.org/NeurIPS2026/llm_agent/the_complexity_kink_a_prompt_side_structural_complexity_index_for_code_generatio/)
- [\[NeurIPS 2026\] MemSkill: Learning and Evolving Memory Skills for Self-Evolving Agents](memskill_learning_and_evolving_memory_skills_for_self_evolving_agents.md)
- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](skillopt_executive_strategy_for_self-evolving_agent_skills.md)

</div>

<!-- RELATED:END -->
