---
title: >-
  [论文解读] Expanding LLM Agent Boundaries with Strategy-Guided Exploration
description: >-
  [NeurIPS 2026][LLM Agent][智能体探索] 针对智能体强化学习中稀疏奖励与低级动作空间探索受限导致无法突破基座模型能力边界的问题，SGE 将探索空间从低级动作转移至高级自然语言策略空间，通过混合温度采样与基于历史正负反馈的双向策略反思，显著提升训练探索效率与多域泛化性能。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "智能体探索"
  - "策略引导探索"
  - "强化学习后训练"
  - "混合温度采样"
  - "策略反思"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/expanding_llm_agent_boundaries_with_strategy-guided_exploration/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/expanding_llm_agent_boundaries_with_strategy-guided_exploration/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Expanding LLM Agent Boundaries with Strategy-Guided Exploration

**会议**: NeurIPS 2026  
**arXiv**: [2603.02045](https://arxiv.org/abs/2603.02045)  
**论文**: [https://arxiv.org/abs/2603.02045](https://arxiv.org/abs/2603.02045)  
**领域**: LLM Agent  
**关键词**: 智能体强化学习, 策略引导探索, 混合温度采样, 策略反思, 探索与利用  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/expanding_llm_agent_boundaries_with_strategy-guided_exploration/](https://papernotes.org/NeurIPS2026/llm_agent/expanding_llm_agent_boundaries_with_strategy-guided_exploration/)  

## 一句话总结
针对智能体强化学习中稀疏奖励与低级动作空间探索受限导致无法突破基座模型能力边界的问题，SGE 将探索空间从低级动作转移至高级自然语言策略空间，通过混合温度采样与基于历史正负反馈的双向策略反思，显著提升训练探索效率与多域泛化性能。

## 研究背景与动机
大语言模型已逐渐成为计算机操作、代码生成、复杂工具调用以及具身控制等多样化智能体任务的核心基石。强化学习（RL）作为智能体后训练的关键驱动力，赋予了模型通过简单结果奖励自主推理、环境交互与自我纠错的能力。然而，在复杂长程决策和以稀疏结果奖励（仅在最终达成目标时给予标量奖励）为主的场景下，智能体的环境探索成为长期制约性能突破的核心瓶颈。传统离散游戏或连续控制中强化学习常能从极弱初始策略探索出超人级表现，但大模型智能体面对的是复杂的语言动作空间（如 Python 代码、工具调用 JSON 或 UI 操作坐标），且策略初始化自高度集中的预训练模型。

这种初始化特征使得常规强化学习后训练往往只能在基座模型已有高概率支撑的先验轨迹空间内进行“提炼”与利用，极易陷入局部次优，根本无法突破基座模型本身的 pass@k 探索上限。在 UI 操作中盲目提高动作采样温度往往只会产生坐标微调的表面抖动（如点同一个按钮的不同像素），在代码生成中也仅带来细微的语法变体，无法触及截然不同的环境交互分支。以往为数学或问答设计的探索机制（如熵正则、RND 新颖性奖励或 pass@k 目标）无法有效泛化到无界动作空间的多步智能体环境中。

面对这一困境，本文意识到大语言模型最擅长的能力是在自然语言空间内进行高级意图规划与因果推理。如果能将探索的自由度从低级的“动作空间”转移至语义丰富的高级“策略空间”，便能以结构化、多样化的自然语言先验引导底层动作产生截然不同的环境状态转移。**核心 idea：提出策略引导探索（SGE），先让大模型生成指向具体子目标的高级自然语言策略，再条件化该策略执行底层动作，并通过针对策略 token 的混合温度采样与基于历史成败轨迹的双向策略反思，打破基座模型能力天花板，实现超越基座 pass@k 极限的深层探索。**

## 方法详解

### 整体框架
SGE 的核心机制是在环境交互的每一步决策中，强制策略分解为两个阶段：首先从策略分布 $S_\pi(s_t \mid o_t)$ 中采样出简练、明确的高级自然语言策略 $s_t$，随后在其条件约束下生成具体推理链与环境动作 $\pi(a_t \mid y_t, s_t, o_t)$。为了在强化学习训练全流程中保持策略的高多样性与环境接地性，SGE 在群组相对策略优化（GRPO）的基础上引入了三大核心协同机制：策略提示（Strategy Prompting）、混合温度采样（Mixed-Temperature Sampling）与双向策略反思（Strategy Reflection）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["环境多步观测与任务目标<br/>Prompt/视觉截图/历史输出"] --> B["反思条件分支检索<br/>按概率从成败经验池采样历史策略序列"]
    B --> C["高温度策略生成<br/>解耦采样多样化高层语言意图"]
    C --> D["低温度条件动作解码<br/>精准映射确定性环境底层执行动作"]
    D --> E["环境执行与经验归档<br/>依据稀疏结果奖励存入成败双向缓存池"]
```

### 关键设计

**1. 策略提示与意图动作两阶段解耦：构建高层语义引导机制**

常规智能体直接通过 $\pi(a_t \mid o_t)$ 或带有非结构化思维链的 $\pi(a_t, y_t \mid o_t)$ 输出动作，导致探索行为直接受制于低级 token 或动作参数的局部扰动。SGE 引入结构化提示模板，显式要求智能体在输出动作前必须在特定标记（如 `### Strategy` 或 `<strategy>`）下输出一段简要描述“为了达成目标下一步究竟应当采取何种逻辑途径”的高级语言策略 $s_t$。该策略并不是宽泛的任务重述，而是对应于一组语义互斥且具体指向特定环境结果的逻辑途径。例如在算法题中明确区分“枚举构建频次直方图”还是“双指针滑动窗口”，在手机 UI 操作中明确“点击文件后缀下拉框切换类型”还是“在输入框内修改文件名”。通过将整体策略分布表示为：

$$\pi(a_t \mid y_t, s_t, o_t) \pi(y_t \mid s_t, o_t) S_\pi(s_t \mid o_t)$$

智能体将探索的核心载荷全部转移至高级语言策略 $s_t$ 的生成上，底层动作 $a_t$ 则忠实且低方差地落实该策略，从而实现语义级、高结构化的跨模态环境探索。

**2. 混合温度采样：解耦策略发散性与动作执行确定性**

在多步强化学习训练中，若对整个生成序列施加统一的高采样温度，常常会导致智能体底层动作失控。例如在 UI 操控中，高温直接导致点击坐标发生随机漂移而点偏按钮；在代码生成中，高温直接引发语法拼写错误或无效 API 调用。相反，SGE 提出了非对称的混合温度采样机制（Mixed-Temperature Sampling）：仅在采样策略 token 序列 $s_t \sim S_\pi$ 时采用较高温度 $\tau_s$（通常设定为 $1.0 \sim 1.2$），以最大化激发大模型在语义空间生成截然不同、新颖解题路径的创造力；而在紧随其后的推理链与动作 token 采样 $a_t \sim \pi$ 时，切换回标准的较低温度 $\tau$（通常设为 $0.6 \sim 0.7$），确保智能体能严格、稳定、低噪声地将策略具象化为合规的动作代码或交互参数。在 GRPO 框架下，每个任务并行采样的 $K$ 条轨迹天然对应于 $K$ 种不同策略假设的并发验证，零额外计算开销即可在保留执行精度的同时实现大幅跨越不同环境状态分支的探索能力。

**3. 双向策略反思：基于环境历史反馈的演进式策略进化**

仅依赖当前策略单次生成的并发采样仍可能受限于模型即时上下文的认知盲区。为此，SGE 构建了基于经验缓冲池的“正负双向策略反思”（Strategy Reflection）机制。在强化学习训练循环中，SGE 维护容量为 $B$（如 32）的先进先出（FIFO）历史成功策略池 $\mathcal{B}_G$ 与失败策略池 $\mathcal{B}_B$：
- **负向策略反思（Negative Strategy Reflection）**：以设定概率 $p_B$（例如 0.25）触发。当智能体在某任务上面临挑战时，系统将该任务既往失败轨迹的完整策略序列（及环境返回的执行报错堆栈或单测失败信息）注入当前提示，命令智能体：“先尖锐批判上一轮失败策略的盲区与缺陷，再针对该缺陷提出全新、截然不同的替代策略”。这强力驱使智能体避开已知陷阱，主动探索全新解空间分支。
- **正向策略反思（Positive Strategy Reflection）**：以设定概率 $p_G$（例如 0.1~0.5）触发。在已有成功策略的启发下，促使智能体构思其他兼具可行性但实现路径各异的新成功策略。这不仅极大增强了多轮学习样本利用效率，更有效防止了策略向单一成功路径快速坍塌，维持了训练中后期的高策略熵。

由于反思过程引入了旧版本策略生成的历史轨迹，策略输入分布天然融入了跨迭代周期的历史多样性，彻底打破了单版本策略自回归生成的局限。

### 损失函数 / 训练策略
SGE 建立在群组相对策略优化（GRPO）算法体系之上，无需训练 Critic 价值网络。在每个训练批次中，针对采样的状态与目标，并行执行 $K$ 条轨迹 rollout。每步均按混合温度解码策略与动作，并将轨迹最终二值成败反馈（+1 或 0）归档入对应缓冲池。

对于收集到的轨迹批次，采用基于组内均值与标准差归一化的优势函数 $A_i = (r_i - \operatorname{mean}(\mathbf{r})) / (\operatorname{std}(\mathbf{r}) + \varepsilon)$，利用替代目标函数配合重要性采样比率进行策略参数更新：

$$\mathcal{J}_{\text{SGE}}(\theta) = \mathbb{E}\left[ \frac{1}{K}\sum_{i=1}^K \min\left( \frac{\pi_\theta(s_i, a_i \mid o_i)}{\pi_{\text{old}}(s_i, a_i \mid o_i)} A_i, \operatorname{clip}\left(\frac{\pi_\theta(s_i, a_i \mid o_i)}{\pi_{\text{old}}(s_i, a_i \mid o_i)}, 1-\epsilon, 1+\epsilon\right) A_i \right) \right]$$

为保证训练阶段与推理采样阶段策略分布的数学自洽性，计算重要性采样权重及 log-prob 时严格维持策略 token 与动作 token 的分段温度设定。同时，正向与负向反思提示仅在训练收集数据阶段使用，验证与测试时智能体采用完全标准的一致提示进行端到端零样本评估，确保所学能力的纯粹泛化性。

## 实验关键数据

### 主实验
论文在四大多步智能体前沿基准上展开了全面评测：包括手机多模态 UI 控制环境 **AndroidWorld**（输入 2400×1080 图像，输出底层点击滑动坐标）、长程具身家庭重排环境 **LangR**（多步状态观测，输出高层交互技能）、多轮算法编程环境 **Coding**（LeetCode 难级别题，基于测试反馈执行 2 轮修正）以及多应用 API 工具调用生态 **AppWorld**（9 个应用、457 个真实 API）。

| 评测环境 / 基准 | 骨干模型 | 算法配置 | 训练集收敛 pass@1 (%) | 测试集泛化 pass@1 (%) | 基座模型 pass@k 上限 |
|---|---|---|---|---|---|
| **Coding (LeetCode Hard)** | Qwen3-4B-Instruct | Zero-Shot (Base) | - | 13.5 | 69.0% (pass@2048) |
| Coding | Qwen3-4B-Instruct | GRPO | 63.8 ± 0.5 | 22.0 ± 0.3 | 无法突破 69% 上限 |
| Coding | Qwen3-4B-Instruct | EntropyAdv | 62.1 ± 1.2 | 21.4 ± 0.8 | 无法突破 69% 上限 |
| Coding | Qwen3-4B-Instruct | **SGE (Ours)** | **73.4 ± 0.8** | **29.2 ± 0.7** | **突破上限达 73.4%** |
| **AndroidWorld** | Qwen2.5-VL-3B | Zero-Shot (Base) | - | 16.7 | 45.0% (pass@64) |
| AndroidWorld | Qwen2.5-VL-3B | GRPO | 41.5 ± 1.1 | 21.9 ± 0.3 | 无法突破上限 |
| AndroidWorld | Qwen2.5-VL-3B | **SGE (Ours)** | **52.6 ± 1.8** | **36.7 ± 1.3** | **+14.8% 泛化跃升** |
| **LangR (Embodied)** | Qwen3-4B-Instruct | Zero-Shot (Base) | - | 42.6 | 78.0% (pass@128) |
| LangR | Qwen3-4B-Instruct | GRPO | 76.5 ± 0.9 | 46.0 ± 0.4 | 无法突破上限 |
| LangR | Qwen3-4B-Instruct | **SGE (Ours)** | **88.2 ± 1.1** | **60.8 ± 0.6** | **突破上限达 88.2%** |
| **AppWorld (Tools)** | Qwen3-8B-Reasoning | Zero-Shot (Base) | - | 47.8 | 65.0% (pass@32) |
| AppWorld | Qwen3-8B-Reasoning | GRPO | 61.2 ± 2.1 | 49.3 ± 5.0 | 无法突破上限 |
| AppWorld | Qwen3-8B-Reasoning | **SGE (Ours)** | **78.5 ± 1.7** | **66.6 ± 2.9** | **+17.3% 泛化跃升** |

### 消融实验
在筛选出的高难度 Coding 子集（基座 Qwen3-4B 在 pass@256 成功率均为 0% 的 144 道极难题，采用 Qwen3-8B 微调以测试探索极限）上对 SGE 核心机制进行深入消融。

| 配置变体 | 训练更新 500 步 pass@1 (%) | 相对完整方案差异 | 说明 / 机制解析 |
|---|---|---|---|
| **SGE (Full Model)** | **46.8 ± 1.2** | **基准** | 完整混合温度采样 + 双向策略反思 |
| w/o Mixed Temp (全部用默认低温 0.7) | 36.2 ± 1.5 | -10.6% | 策略空间探索不足，易被先验禁锢 |
| w/o Mixed Temp (全部用高温 1.2) | 33.5 ± 1.8 | -13.3% | 动作执行过于噪杂，代码频繁语法报错 |
| w/o Negative Reflection (去掉失败反思) | 38.1 ± 1.4 | -8.7% | 无法从历史错误中精准修正，探索新路径迟缓 |
| w/o Positive Reflection (去掉成功反思) | 42.0 ± 1.1 | -4.8% | 样本利用效率下降，策略熵后期衰减偏快 |
| w/o All Reflection (完全去掉反思) | 32.4 ± 1.9 | -14.4% | 退化为纯静态混合温度，失去历史引导能力 |
| GRPO Baseline (标准基线) | 28.5 ± 1.3 | -18.3% | 传统端到端采样，严重受困于稀疏奖励 |

### 关键发现
- **打破基座能力天花板**：在 Coding 与 LangR 任务中，即便将基座模型采样次数扩展至 2048 次，其 pass@k 依然严格平抑在 69% 和 78% 的固定平台期。常规 GRPO、EntropyAdv、RND 最终收敛的 pass@1 均无法突破这一水平线（仅相当于把基座模型已掌握的解题路径置信度拉高）。而 SGE 凭借语义策略空间的深层探索，在 Coding 上达到 73.4%、LangR 上达到 88.2%，证明其真正学会了基座模型原本无法生成的全新长程交互解法。
- **状态访问多样性（State Visitation）质的飞跃**：在 Coding 训练过程中对程序执行导致的不同单测报错组合进行唯一哈希统计。SGE 探索出的唯一程序功能状态数比标准 GRPO 高出数倍，证实 SGE 产生的不是琐碎的代码文本变化，而是真正深入到了不同的算法逻辑执行分支。
- **模型规模缩放效应（Model Scaling）**：对比 600M、4B 与 8B 模型发现，SGE 的收益随着基座参数量提升而急剧扩大。在 600M 极小模型上，由于其自身语言规划与策略反思能力极其薄弱，SGE 无法有效生成逻辑闭环的策略；而在 4B 与 8B 模型上，基座已具备完备的语言因果推理底座，SGE 成功激活了其潜在的语义级探索动力。

## 亮点与洞察
- **探索层级由物理动作向语义策略升维**：传统强化学习常受困于连续或复杂动作空间探索效率低下的痛点。本文精妙地抓住了大模型的核心特质——自然语言不仅是交互介质，更是高阶语义抽象，在策略空间做探索能以极高效率产生互斥且有实际意义的物理轨迹分支。
- **零额外开销的混合温度工程设计**：解耦策略发散度与动作确定性，不仅在数学上避免了高温度带来的动作崩坏，更在工程实现上天然适配 GRPO 现有的群组并发采样范式，无需引入额外的网络模块或判别器即可大幅提效。
- **历史反馈沉淀为跨代反思先验**：将成败轨迹存入 FIFO 缓冲并在后续 rollout 中作为反思先验，实质上赋予了单步策略“跨经验世代协同探索”的进化能力，让失败经验转化为切实的否定性约束，极具复用启发。

## 局限与展望
- **对基座模型先验规划能力存在强依赖**：作者指出当模型缩小至 600M 时 SGE 增益微弱，表明其要求基座必须具备合格的指令遵循与逻辑规划底座，无法用于冷启动能力极差的弱模型。
- **交互步级时延的额外开销**：在多轮交互中每一步都强制输出完整的策略描述与推理段落，显著增加了单轮调用的生成 token 数量，在对推理延迟有极端要求的在线实时智能体系统中会带来部署负担。
- **未来改进方向**：可进一步探索“自适应按需触发策略生成”机制（仅在面对高不确定性复杂决策点时触发策略规划，而在平凡步直接执行动作），以及将单步策略压缩为长程任务元策略以适应上百步的超长交互场景。

## 相关工作与启发
- **vs 传统强化学习探索算法 (RND, Burda et al. / Parameter Noise, Plappert et al.)**：传统方法基于网络隐层预测误差或参数扰动，但在大语言模型中往往只会刺激生成语法怪异的无意义序列；SGE 在高级自然语言空间探索，确保每一个探索分支都具备严谨的因果语义。
- **vs LLM 熵增强与正则化 (EntropyAdv, Cheng et al. / Cui et al.)**：直接对 token 熵施加奖励容易在代码或结构化输出中诱发无效字符抖动；SGE 通过混合温度将高熵局限在策略意图层，动作层保持低熵执行。
- **vs 抽象引导生成 RLAD (Qu et al., 2025)**：RLAD 依赖强 KL 散度约束且多局限于单轮数学问答；SGE 摆脱了教师模型与繁重正则，设计了适配多轮交互智能体的双向反思机制，训练更加稳健高效。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐（颠覆了智能体低级动作探索的局限，构建了混合温度+双向反思的策略级探索新范式）
- 实验充分度: ⭐⭐⭐⭐⭐（横跨代码、UI、具身、工具四大完全不同形态的智能体环境，包含突破 pass@k 极限的详实证据与细致消融）
- 写作质量: ⭐⭐⭐⭐⭐（动机直击痛点，图表与机理解析直观透彻，数学表述与工程细节高度自洽）
- 价值: ⭐⭐⭐⭐⭐（为大模型智能体强化学习的探索瓶颈提供了通用、即插即用且效果卓越的解决方案）

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems](dr_mas_stable_reinforcement_learning_for_multi-agent_llm_systems.md)
- [\[NeurIPS 2026\] SkillOpt: Executive Strategy for Self-Evolving Agent Skills](skillopt_executive_strategy_for_self-evolving_agent_skills.md)
- [\[NeurIPS 2026\] Neglected Free Lunch from Post-Training: Progress Advantage for LLM Agents](neglected_free_lunch_from_post_training_progress_advantage_for_llm_agents.md)
- [\[NeurIPS 2026\] ScreenSearch: Uncertainty-Aware OS Exploration](https://papernotes.org/NeurIPS2026/llm_agent/screensearch_uncertainty-aware_os_exploration/)
- [\[NeurIPS 2026\] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization](search_more_think_less_rethinking_long-horizon_agentic_search_for_efficiency_and.md)

</div>

<!-- RELATED:END -->
