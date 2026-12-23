---
title: >-
  [论文解读] Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][LLM智能体] Skill-SD 将多轮交互智能体自身探索的历史轨迹提炼为紧凑的自然语言技能，并将其作为训练期独占的动态特权上下文注入教师模型，结合重要性权重逆向 KL 散度与动态参数同步，实现了无测试期检索依赖的高效多轮策略学习。 强化学习（RL）已成为多轮交互式大语言模…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "LLM智能体"
  - "自蒸馏"
  - "强化学习"
  - "技能调节"
  - "跨提示词逆向KL"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents

**会议**: NeurIPS 2026  
**arXiv**: [2604.10674](https://arxiv.org/abs/2604.10674)  
**OpenReview**: [https://openreview.net/forum?id=ZeThM3k7x0](https://openreview.net/forum?id=ZeThM3k7x0)  
**代码**: [https://skill-sd.github.io](https://skill-sd.github.io)  
**领域**: LLM Agent  
**关键词**: LLM智能体, 自蒸馏, 强化学习, 技能调节, 跨提示词逆向KL  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents/](https://papernotes.org/NeurIPS2026/llm_agent/skill_sd_skill_conditioned_self_distillation_for_multi_turn_llm_agents/)  

## 一句话总结
Skill-SD 将多轮交互智能体自身探索的历史轨迹提炼为紧凑的自然语言技能，并将其作为训练期独占的动态特权上下文注入教师模型，结合重要性权重逆向 KL 散度与动态参数同步，实现了无测试期检索依赖的高效多轮策略学习。

## 研究背景与动机
强化学习（RL）已成为多轮交互式大语言模型智能体（LLM Agent）后训练的主流范式。在工具调用、API 控制和长程规划等典型任务中，智能体以 ReAct 式交替推理与执行的方式逐步探索环境。然而，长程智能体任务的反馈往往极度稀疏，通常仅在序列终点提供二值或粗粒度的完成信号。这种稀疏反馈导致样本效率极低，难以向智能体指出数十轮交互轨迹中究竟哪些具体动作或 token 带来了实质性收益。

在线自蒸馏（On-policy Self-distillation, OPSD）通过引入具备特权信息的教师模型提供密集的 token 级指导，有效弥补了标量奖励的不足。但现有自蒸馏工作大多局限于数学证明和代码生成等单一真值答案任务，其中静态的确定性答案即可天然充当特权上下文。对于多轮智能体任务，求解路径往往具有多样性和发散性——例如在 AppWorld 中完成复杂跨应用操作或在 Sokoban 中解开推箱子迷局均存在多条不同决策链。如果将教师模型硬性绑定在单一固定答案轨迹上，会过度束缚学生的探索空间；而若直接将历史经验塞进学生提示词中，不仅会破坏推断期的自治性、引入对检索系统的依赖，还会因行为策略与目标策略不一致诱发离策略分布漂移。

为破解这一困境，本文提出将智能体自身成功与失败的轨迹提炼成高阶经验，作为软性且动态的特权指导赋予教师，同时保持学生在纯净提示词下自主行动。**核心 idea：将智能体历史轨迹异步提炼为包含成功模式、失败教训和工作流的紧凑技能，仅在训练期作为动态特权信号注入教师模型，并通过理论修正的重要性权重逆向 KL 散度与动态教师同步，将高阶技能内化至无需外部检索的学生策略中。**

## 方法详解

### 整体框架
Skill-SD 构造了“学生自主探索、经验异步提炼、双视角重打分、联合目标更新”的学习闭环。在每个训练轮次中，学生策略在无任何额外提示的纯净任务指令下与环境交互生成多轮轨迹，并获得任务完成度标量奖励。完成的轨迹被异步送入轻量级总结器，提炼为包含成功做法、错误归因与推荐流程的结构化技能存入技能库。随后，相同的动作 token 序列分别在纯净提示词（学生视角）和检索技能增强的提示词（教师视角）下重新计算前向对数概率，最终通过 GRPO 奖励优势与重要性权重逆向 KL 损失共同反向传播优化模型参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务指令 x"] --> B["学生在线探索<br/>纯净提示词采样多轮轨迹"]
    B --> C["环境验证与完成度计算<br/>细粒度标量奖励 R"]
    B --> D["轨迹异步经验提炼<br/>提取成功/教训/流程三元组"]
    D --> E["UCB 技能库检索<br/>探索与利用平衡挑选 S(x)"]
    E --> F["双视角前向重打分<br/>学生视角 vs 技能增强教师视角"]
    C & F --> G["重要性加权逆向 KL 与 GRPO 联合更新<br/>修正跨提示词梯度偏差并动态同步教师"]
    G -->|参数热更新| B
```

### 关键设计

**1. 技能作为动态特权信号：保留解空间多样性与消除推理期检索依赖**

智能体任务通常存在多条可行的有效动作序列，单一固定的标准答案会严苛抑制策略多样性。Skill-SD 将轨迹分析为紧凑的三元组技能 $e = (e_{\text{success}}, e_{\text{mistake}}, e_{\text{workflow}})$，分别提炼出前期尝试中哪些动作奏效、触发了哪些错误分支、以及后续建议遵循的高层操作流程。在训练过程中，技能库通过 UCB1 准则维护每条技能的被选择次数 $n(e)$ 与平均任务奖励 $\bar{r}(e)$，根据探索-利用置信区间动态选择最匹配当前任务的特权上下文 $S(x)$。关键在于，增强提示词 $x \oplus S(x)$ 仅供教师模型计算目标分布，学生策略 $\pi_\theta^{\text{stu}}(\cdot \mid x)$ 始终面对原始纯净指令。这种“单向特权”设计使得高层思考模式通过梯度反传逐步编译为学生模型的直觉先验，既消除了测试期挂载外部检索组件的延迟与系统开销，又杜绝了直接提示注入带来的分布漂移。

**2. 重要性加权逆向 KL 损失：消除跨提示词自蒸馏的逐 token 梯度偏差**

在自蒸馏架构中，教师模型与学生模型共享基础网络权重，但因提示词不同构成了跨提示条件分布。学生在线采集的轨迹 token 在教师技能分布下打分，本质上属于跨提示词的重要分布变换。近期针对强化学习中 KL 正则化的前沿分析指出，经典的 $k_3(\ell) = e^{-\ell} - 1 + \ell$ 散度估计器虽具备数值非负与低方差特性，但若对其直接沿计算图求导，会导致关于采样分布的梯度产生不可忽略的偏差。针对跨提示词场景，设 token 级对数比为 $\ell_{i,t} = \log \pi_\theta^{\text{stu}}(y_{i,t} \mid x, y_{i,<t}) - \log \pi_{\bar{\theta}}^{\text{tea}}(y_{i,t} \mid x \oplus S(x), y_{i,<t})$，Skill-SD 推导并构造了带有显式重要性修正的自蒸馏损失：
$$
\mathcal{L}_{\text{SDL}}(\theta) = \frac{1}{N} \sum_{i=1}^{G} \sum_{t=1}^{T_i} \rho_{i,t}^{\text{on}} \left( e^{-\ell_{i,t}} - 1 + \ell_{i,t} \right), \quad \text{其中} \quad \rho_{i,t}^{\text{on}} = \frac{\pi_\theta^{\text{stu}}(y_{i,t} \mid x, y_{i,<t})}{\operatorname{sg}\left(\pi_{\theta_{\text{old}}}^{\text{stu}}(y_{i,t} \mid x, y_{i,<t})\right)}.
$$
数学证明表明，乘上带有截断梯度的权重 $\rho_{i,t}^{\text{on}}$ 后，其梯度的期望严格等价于逆向 KL 散度关于当前学生参数的真实解析梯度 $\nabla_\theta D_{\text{KL}}(\pi_\theta^{\text{stu}} \parallel \pi_{\bar{\theta}}^{\text{tea}})$。当学生与教师在某 token 上的分布预测一致（$\ell_{i,t} = 0$）时，该损失产生的梯度自动衰减为零，使蒸馏项具备良好的自阻尼特性，仅在策略存在偏差的关键决策步提供紧凑的概率重塑。

**3. 动态教师参数同步：防止表征滞后与抑制离策略轨迹崩塌**

在多轮策略迭代中，随着强化学习不断推进，学生模型的探索广度与工具交互能力持续增强。若教师参数 $\bar{\theta}$ 始终冻结在初始检查点，教师即使拥有技能提示，其底层表征与基础能力也会逐渐落后于进化中的学生，导致其分配概率反而误导优化方向。Skill-SD 采用在每一迭代轮次开始前将最新学生参数热同步至教师分支（$\bar{\theta} \leftarrow \theta$）的动态演化策略，使特权信号与学生表征同步演进。消融实验揭示了另一项关键机制：轨迹生成的所有权必须归属于学生（On-policy），若改由技能增强的教师负责环境交互（Off-policy），尽管初期因提示词辅助能获得较高回报，但由于严重依赖非自生分布，中后期在推箱子等状态不可逆任务中会遭遇严重的不稳定和性能崩塌。

### 损失函数 / 训练策略
系统采用分层联合优化目标，将宏观轨迹级信用分配与微观 token 级分布塑形解耦：
$$
\mathcal{L}_{\text{total}}(\theta) = \mathcal{L}_{\text{GRPO}}(\theta) + \lambda \mathcal{L}_{\text{SDL}}(\theta).
$$
其中主强化学习项 $\mathcal{L}_{\text{GRPO}}(\theta)$ 采用组相对策略优化，对任务采样的 $G$ 条轨迹按完成度标量计算组内标准化优势 $\hat{A}_i$，并采用非对称截断边界（$\varepsilon_l=0.2, \varepsilon_h=0.28$）防止策略熵过早坍缩；辅助自蒸馏项 $\mathcal{L}_{\text{SDL}}(\theta)$ 以前向重打分计算的重要性加权逆向 KL 散度约束 token 分布。超参数 $\lambda = 0.001$ 充当精细调节器，既不破坏主任务的探索寻优，又提供低方差的致密监督。

## 实验关键数据

### 主实验
实验以 Qwen3-4B-Instruct-2507 为统一基座，在需要多 API 协同管理的真实软件环境 AppWorld 与强调长程不可逆空间规划的 Sokoban 两个互补智能体基准上展开评估。评价指标为单次通过率（Pass@1 Accuracy）和任务细粒度完成率（Completion Rate）。

| 基准环境 | 评估指标 (%) | Base Model | Vanilla OPD | Vanilla GRPO | Skill-Augmented GRPO | Skill-SD (本文) | 相比 GRPO 提升 |
|---|---|---|---|---|---|---|---|
| **AppWorld** | 准确率 (Acc.) | 8.8 | 22.8 | 50.9 | 42.1 | **64.9** | +14.0 |
| | 完成率 (Comp.) | 39.1 | 59.7 | 76.3 | 76.1 | **84.9** | +8.6 |
| **Sokoban** | 准确率 (Acc.) | 12.5 | 21.9 | 51.6 | 20.3 | **62.5** | +10.9 |
| | 完成率 (Comp.) | 32.0 | 37.5 | 68.8 | 37.5 | **71.1** | +2.3 |
| **平均 (Avg.)** | 准确率 (Acc.) | 10.6 | 22.4 | 51.2 | 31.2 | **63.7** | +12.5 |
| | 完成率 (Comp.) | 35.6 | 48.6 | 72.5 | 56.8 | **78.0** | +5.5 |

### 消融实验
为验证轨迹生成所有权（On-policy vs Off-policy）与教师参数更新方式（Dynamic vs Frozen）的协同作用，论文进行了系统性解构对比：

| 采样归属 (Rollout) | 教师同步 (Teacher) | AppWorld Acc. (%) | AppWorld Comp. (%) | Sokoban Acc. (%) | Sokoban Comp. (%) | 平均 Acc. (%) | 表现说明 |
|---|---|---|---|---|---|---|---|
| **On-policy (学生)** | **Dynamic (动态)** | **64.9** | **84.9** | **62.5** | **71.1** | **63.7** | **完整模型，兼具稳定探索与高渐近性能** |
| On-policy (学生) | Frozen (冻结) | 49.1 | 79.0 | 50.0 | 63.3 | 49.6 | 训练稳定但收敛于次优平台，跌幅达 14.1% |
| Off-policy (教师)* | Frozen (冻结) | 45.6 | 78.8 | 12.5 | 31.3 | 29.1 | 训练中途严重崩塌，在不可逆环境直接失效 |
| Off-policy (教师)* | Dynamic (动态) | 42.1 | 76.5 | 10.9 | 32.0 | 26.5 | 动态更新亦无法挽救离策略采样诱发的崩溃 |

*注：标记为崩塌的配置报告其崩溃发生前的最高检查点指标。

### 关键发现
- **直接注入技能提示存在严重负迁移**：直接在学生提示词中添加技能的 Skill-Augmented GRPO 在 AppWorld 和 Sokoban 上的准确率均显著低于 Vanilla GRPO（42.1% vs 50.9%，20.3% vs 51.6%）。其训练集准确率虚高但验证集骤降，表明参数在优化附带外部提示的条件策略 $\pi_\theta(a \mid h, e)$ 时发生过拟合，削弱了无提示推理时的独立规划与抗干扰表征。
- **离策略崩塌与环境不可逆性正相关**：由技能教师驱动轨迹生成的离策略方案在训练中途均发生发散。在具有容错与重试机会的 AppWorld 中准确率尚能维持在 40% 以上，但在动作强不可逆的 Sokoban 中（单次误推即死局），微小的策略分布漂移便直接造成性能暴跌至基座水平（10.9%~12.5%）。
- **蒸馏强度存在清晰的偏差-方差权衡**：$\lambda = 0.001$ 取得最优平衡；当 $\lambda$ 偏大（如 0.01）时，蒸馏约束强行压制强化学习的自由探索，导致验证指标停滞；当 $\lambda$ 过小（如 0.0005）时，教师提供的密集指导不足，退化回样本效率低下的纯强化学习。

## 亮点与洞察
- **训练特权与推理干净的优雅解耦**：将非确定性环境中的总结性经验约束在教师端，实现了类似人类“慢思考复盘总结后，内化为快思考本能”的学习范式，彻底摆脱了传统记忆增强智能体对测试期外部检索架构的依赖。
- **理论严格的重要性加权反向 KL 散度推导**：敏锐指出了经典 $k_3$ 散度在直接求导优化时与真逆向 KL 梯度的系统偏差，通过引入以采样策略为分母的 $\rho_t^\mu$ 修正因子，用精巧的数学构造恢复了无偏的 token 级梯度方向。
- **异步解耦工程架构**：通过后台异步调度外部模型执行轨迹总结，使繁重的文本反思延迟完全被底层 GPU 的前向与反向计算掩盖，以几乎零额外 Wall-clock 开销获得了密集的监督增益。

## 局限与展望
- **技能检索策略较简单**：当前采用基于多臂老虎机的任务局部 UCB1 启发式准则挑选技能，尚未引入向量相似度或语义嵌入检索，在更大规模的跨任务技能库中可能受限于泛化能力。
- **仅采样单一 token 计算蒸馏目标**：受限于长上下文长程智能体轨迹对显存的严苛占用，目前仅对生成动作的已采样 token 进行标量级散度评估，未保留全词表 Logits 分布，理论上存在细粒度分布表征信息的轻微损失。
- **单步梯度分析尚未扩展至序列级界**：理论证明主要建立了单 token 级重要性修正无偏性，在教师参数动态迭代下的整条轨迹累积逆向 KL 理论界仍有待深入探索。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] SkillOS: Learning Skill Curation for Self-Evolving Agents](skillos_learning_skill_curation_for_self-evolving_agents.md)
- [\[NeurIPS 2026\] SkillMaster: Toward Autonomous Skill Mastery in LLM Agents](skillmaster_toward_autonomous_skill_mastery_in_llm_agents.md)
- [\[NeurIPS 2026\] Defense-as-Skill: Evolving Runtime Guard Skill for Skill-Augmented Agents](https://papernotes.org/NeurIPS2026/llm_agent/defense_as_skill_evolving_runtime_guard_skill_for_skill_augmented_agents/)
- [\[NeurIPS 2026\] SkillForge: Co-Evolving Skills and Agents via Dynamic Skill Lifecycles](https://papernotes.org/NeurIPS2026/llm_agent/skillforge_co-evolving_skills_and_agents_via_dynamic_skill_lifecycles/)
- [\[NeurIPS 2026\] Group of Skills: Group-Structured Skill Retrieval for Agent Skill Libraries](group_of_skills_group_structured_skill_retrieval_for_agent_skill_libraries.md)

</div>

<!-- RELATED:END -->
