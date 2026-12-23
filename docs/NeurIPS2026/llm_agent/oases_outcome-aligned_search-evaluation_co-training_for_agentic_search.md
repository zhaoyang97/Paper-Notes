---
title: >-
  [论文解读] OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search
description: >-
  [NeurIPS 2026][LLM Agent][智能体搜索] 针对智能体搜索中终端奖励稀疏与传统过程奖励易脱靶的问题，OASES 提出以状态条件下的答案验证增量作为结果对齐的过程奖励，并采用单模型参数共享联合协同训练搜索策略与状态评估器，在多跳问答任务上实现显著优于强 RL 基线的性能提升。 大语言模型正在加速从单次提示…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "智能体搜索"
  - "可验证强化学习"
  - "过程奖励"
  - "协同训练"
  - "多跳问答"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/oases_outcome-aligned_search-evaluation_co-training_for_agentic_search/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/oases_outcome-aligned_search-evaluation_co-training_for_agentic_search/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OASES: Outcome-Aligned Search-Evaluation Co-Training for Agentic Search

**会议**: NeurIPS 2026  
**arXiv**: [2604.03675](https://arxiv.org/abs/2604.03675)  
**领域**: LLM 智能体  
**关键词**: 智能体搜索、可验证强化学习、过程奖励、协同训练、多跳问答  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/oases_outcome-aligned_search-evaluation_co-training_for_agentic_search/](https://papernotes.org/NeurIPS2026/llm_agent/oases_outcome-aligned_search-evaluation_co-training_for_agentic_search/)  

## 一句话总结
针对智能体搜索中终端奖励稀疏与传统过程奖励易脱靶的问题，OASES 提出以状态条件下的答案验证增量作为结果对齐的过程奖励，并采用单模型参数共享联合协同训练搜索策略与状态评估器，在多跳问答任务上实现显著优于强 RL 基线的性能提升。

## 研究背景与动机
大语言模型正在加速从单次提示生成演进为多步交互的智能体问题求解，其中智能体搜索（Agentic Search）成为解决知识密集型推理与问答的核心范式。与传统的检索增强生成（RAG）依赖固定且静态的检索步骤不同，智能体搜索允许模型根据多轮推理动态决定何时检索、如何重构查询并整合外部证据。为了训练这种复杂的交替决策能力，基于可验证奖励的强化学习（RLVR，如利用答案完全匹配 EM 或 F1 作为奖励信号）成为了主流范式，使模型摆脱了对高质量人工标注轨迹的依赖，自主探索检索与推理策略。

然而，在智能体搜索中直接应用 RLVR 面临着两端的严峻困境。在搜索侧，一条典型的智能体搜索轨迹包含多轮推理、检索、证据阅读与答案整合，但可验证奖励仅在最终生成答案后才延迟给出。这种极其稀疏的终端奖励使得中间检索与推理动作难以进行精确的信用分配（Credit Assignment），智能体很难知晓究竟是哪一步检索真正促进了答案的推导，哪一步引入了噪声干扰。现有的过程监督方法尝试通过文档相似度、外部评测大模型打分或启发式规则引入中间步稠密信号，但这些代理奖励往往只优化了局部相关性或偏好，与最终下游答案验证的真实目标存在脱离（Objective Mismatch）。

另一条路线尝试使用基于信息增益（Information Gain）的过程奖励，例如监控中间状态下黄金答案的困惑度或似然变化。但似然评估要求对黄金答案直接打分，固定评估器存在与动态进化的搜索策略之间的分布失配（Evaluator-Policy Mismatch）；而若用策略模型自身打分，则在缺乏充足外部证据的早期状态直接强行对黄金答案拟合，极易导致答案泄露和虚假捷径。本文切入角度在于：状态评估不应是一个外挂的代理指标或似然打分器，而应是一个与搜索行为紧密共生的显式状态生成与验证能力。**核心 idea：将中间检索状态对最终答案的支持度增量直接转化为结果对齐的过程奖励，并通过参数共享与协同训练（Co-Training）让单一策略同时学会搜索与状态评估，使评估器动态自适应进化的搜索策略。**

## 方法详解

### 整体框架
OASES 的核心流水线围绕多轮搜索轨迹与中间状态条件评估展开。对于输入问题，策略模型首先扮演搜索智能体生成主搜索轨迹，并在每个检索交互节点切分出有序的累积信息状态序列；随后，利用相同的模型参数分别针对各个中间状态生成条件评估回答，并统一使用下游终验指标（如 F1/EM）打分；最终将相邻状态的分数提升作为步骤级过程奖励回传给搜索决策，并联合优化搜索与评估两种轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入多跳问题 q"] --> B["主搜索轨迹采样<br/>交替生成思考/检索/观测"]
    B --> C["提取时序检索状态序列<br/>{s0, s1, ..., sT}"]
    C --> D["状态条件评估回答生成<br/>同策略生成预测 y_t"]
    D --> E["结果对齐打分与增量转化<br/>计算 gamma_t 与步骤差分"]
    E --> F["联合缓冲区构建与 PPO 更新<br/>协同优化搜索与评估策略"]
```

### 关键设计

**1. 结果对齐的过程奖励分配：以状态回答验证增量消除代理指标偏差**

传统过程奖励往往依赖文档相似度或外部打分模型，容易陷入“检索到的内容虽然语义相关却对回答原问题毫无帮助”的困境。OASES 从源头上保证过程监督与终验目标严格一致：对于主搜索轨迹中第 $t$ 步检索后所累积的信息状态 $s_t = (q, \{(c_{t'}, a_{t'}, o_{t'})\}_{t'=1}^t)$（其中 $s_0=q$ 为初始无外部检索状态），模型通过专门的状态评估提示，仅基于 $s_t$ 中已有信息直接生成一个状态条件答案 $\tilde{y}_t$。接着，使用与最终答案相同的可验证打分函数 $\mathcal{R}(\cdot, y)$ 对状态答案进行评估：
$$
\gamma_t = \mathcal{R}(\tilde{y}_t, y), \quad \gamma_{\mathrm{out}} = \mathcal{R}(\hat{y}, y)
$$
主搜索轨迹第 $t$ 轮检索动作所获得的即时过程奖励直接定义为相邻状态的评估得分差分：
$$
r_t^{\mathrm{proc}} = \alpha (\gamma_t - \gamma_{t-1})
$$
其中 $\alpha \ge 0$ 为过程奖励缩放权重。这一设计构成了优美的差分望远镜结构（Telescoping Sum）：整个轨迹的累计过程奖励总和恰好等于 $\alpha (\gamma_T - \gamma_0)$。当检索动作引入了关键桥接实体或目标属性并提升了答案可推导性时，智能体获得正奖励；若检索引入不相关甚至误导性噪声使状态答案质量恶化，差分为负，智能体将受到显式惩罚。

**2. 搜索-评估协同训练：参数共享与动态同步打破评估器失配**

若采用独立的外部评判模型或冻结的模型作为状态评估器，随着强化学习训练中搜索策略的快速演进，固定的评估模型会遭遇严重的分布偏移（Distributional Mismatch），无法准确感知当前策略在特定信息状态下的真实推理水准。OASES 创新性地采用单一策略模型 $\pi_\theta$ 同时承担主搜索任务与状态评估任务，通过不同的提示词模板切换角色：
- 在主搜索任务中，模型按多步 ReAct 交互协议生成推理与检索指令，采样轨迹 $\tau^{\mathrm{search}}$ 并挂载由式 (7) 定义的 token 级奖励序列 $\rho^{\mathrm{search}}$（仅对模型自身生成的 token 计算，掩码过滤掉外部环境返回的检索结果 `<result>`）；
- 在状态评估任务中，从主轨迹提取的所有中间状态构成评估轨迹集合 $\mathcal{T}^{\mathrm{eval}} = \{\tau_t^{\mathrm{eval}} = (s_t, \tilde{y}_t)\}_{t=0}^T$，其终端奖励直接设为状态答案的检验得分 $\gamma_t$。

两个任务的采样经验分别存入搜索缓冲区 $\mathcal{B}^{\mathrm{search}}$ 和评估缓冲区 $\mathcal{B}^{\mathrm{eval}}$，合并为统一联合训练缓冲区 $\mathcal{B} = \mathcal{B}^{\mathrm{search}} \cup \mathcal{B}^{\mathrm{eval}}$。随后，在该联合经验池上统一计算广义优势估计（GAE），并通过 PPO 算法协同更新策略参数 $\theta$ 与价值网络参数 $\phi$：
$$
\mathcal{L}_{\mathrm{actor}}(\theta) = -\mathbb{E}_{(x, \hat{A}) \sim \mathcal{B}} \left[ \min\left( r(\theta)\hat{A}, \mathrm{clip}(r(\theta), 1-\epsilon, 1+\epsilon)\hat{A} \right) \right]
$$
$$
\mathcal{L}_{\mathrm{critic}}(\phi) = \mathbb{E}_{(x_{<}, \hat{G}) \sim \mathcal{B}} \left[ (V_\phi(x_{<}) - \hat{G})^2 \right]
$$
搜索任务为评估任务提供了源自当前策略真实探索分布下的多阶段状态样本；评估任务反过来为搜索策略提供了高度可信、同步进化的密集信用分配信号。在推理部署时，系统仅执行主搜索策略，零额外增加推理计算开销。

### 损失函数 / 训练策略
算法使用 PPO 框架训练两轮（2 epochs），在 HotpotQA 与 2WikiMultihopQA 的联合训练集上展开。Actor 学习率设为 $2 \times 10^{-7}$，Critic 学习率设为 $1 \times 10^{-6}$，PPO mini-batch 大小为 32。模型同时施加交互格式惩罚以规范 `<think>`、`<search>`、`<answer>` 标签。为了控制显存与计算开销，训练采用 gradient checkpointing 与 remove-padding 优化，且不对外部检索观测内容计算梯度与重要性权重。在每个训练查询中，状态评估仅生成短答案（平均每个评估仅生成 66.31 个 token），额外生成的 token 数仅占总解码开销的 14.94%，兼顾了高质量过程指导与训练吞吐效率。

## 实验关键数据

### 主实验
在 Qwen2.5-7B-Instruct 基座上，OASES 与标准非智能体方法、主流智能体搜索方法以及先进过程监督方法在 5 个复杂问答基准（包含分布内 HotpotQA、2Wiki 以及跨分布零样本泛化测试集 NQ、Bamboogle、MuSiQue）上的全指标（F1 / EM）对比表现如下：

| 方法类别 | 方法名称 | NQ (F1/EM) | HotpotQA (F1/EM) | 2Wiki (F1/EM) | Bamboogle (F1/EM) | MuSiQue (F1/EM) | 平均 F1 | 平均 EM |
|---|---|---|---|---|---|---|---|---|
| 标准方法 | Direct LLM | 17.16 / 5.98 | 25.25 / 17.60 | 25.80 / 22.03 | 14.38 / 8.00 | 10.14 / 2.57 | 18.55 | 11.24 |
| 标准方法 | Naive RAG | 37.26 / 18.59 | 36.69 / 27.45 | 27.06 / 21.98 | 26.87 / 16.80 | 9.32 / 3.52 | 27.44 | 17.67 |
| 智能体搜索 | Search-o1 | 32.43 / 15.71 | 44.86 / 34.07 | 39.69 / 32.71 | 37.56 / 27.20 | 20.11 / 11.09 | 34.93 | 24.16 |
| 智能体搜索 | Search-R1 | 40.98 / 20.78 | 51.24 / 39.77 | 47.10 / 39.71 | 48.43 / 36.54 | 22.50 / 12.70 | 42.05 | 29.90 |
| 智能体搜索 | R1-Searcher | 41.15 / 21.61 | 55.55 / 43.31 | 50.64 / 43.97 | 54.62 / 44.00 | 27.74 / 18.16 | 45.94 | 34.21 |
| 过程奖励 | StepSearch | 39.79 / 19.81 | 50.02 / 38.31 | 44.35 / 37.59 | 50.32 / 39.20 | 27.50 / 18.16 | 42.40 | 30.61 |
| 过程奖励 | ReasonRAG | 39.65 / 19.78 | 41.53 / 31.24 | 36.58 / 31.39 | 40.53 / 28.80 | 16.37 / 8.94 | 34.93 | 24.03 |
| 过程奖励 | TIPS | 40.38 / 20.30 | 45.98 / 35.34 | 42.95 / 36.51 | 46.20 / 36.00 | 18.59 / 10.59 | 38.82 | 27.75 |
| 过程奖励 | SubSearch | 41.00 / 21.00 | 54.30 / 43.04 | 51.71 / 46.15 | 51.08 / 42.40 | 23.24 / 15.06 | 44.27 | 33.53 |
| **本文方法** | **OASES (Ours)** | **43.62 / 22.60** | **60.62 / 47.17** | **58.14 / 50.48** | **56.99 / 48.00** | **30.73 / 19.03** | **50.02** | **37.46** |
| 性能提升 | vs 最强基线 | +2.47 / +0.99 | +5.07 / +3.86 | +6.43 / +4.33 | +2.37 / +4.00 | +2.99 / +0.87 | **+4.08** | **+3.25** |

### 消融实验
针对协同训练机制与状态评估器设定的深入消融（HotpotQA、2WikiMultihopQA、MuSiQue 上的 F1 分数及相对完整 OASES 的落差点 $\Delta$）：

| 模型配置与评估器设置 | HotpotQA (F1 / $\Delta$) | 2Wiki (F1 / $\Delta$) | MuSiQue (F1 / $\Delta$) | 说明 |
|---|---|---|---|---|
| **OASES (Full Model)** | **60.62 / -** | **59.69 / -** | **30.73 / -** | 完整模型：共享参数协同训练 |
| w/o 协同优化 (Policy model) | 57.16 / -3.46 | 57.81 / -1.88 | 27.46 / -3.27 | 用当前策略评估但不加入评估训练 |
| w/o 协同优化 (Frozen Qwen-7B) | 57.65 / -2.97 | 57.93 / -1.76 | 27.88 / -2.85 | 冻结初始 7B 检查点作固定评估器 |
| w/o 协同优化 (Frozen Qwen-14B) | 57.57 / -3.05 | 58.85 / -0.84 | 26.93 / -3.80 | 更大参数量的冻结评估器 |
| w/o 协同优化 (Frozen Qwen-32B) | 57.11 / -3.51 | 58.51 / -1.18 | 28.05 / -2.68 | 32B 规模的冻结评估器 |
| w/o 协同优化 (Frozen GPT-4o) | 57.38 / -3.24 | 58.82 / -0.87 | 28.24 / -2.49 | 最顶尖闭源模型作冻结评估器 |
| w/o 过程奖励 ($\alpha = 0$) | 58.80 / -1.82 | 58.64 / -1.05 | 27.62 / -3.11 | 保留协同训练但去除状态增量奖励 |
| Base (w/o 协同优化 & 过程奖励) | 58.42 / -2.20 | 58.00 / -1.69 | 28.79 / -1.94 | 纯终端结果奖励的 RLVR 基线 |

### 关键发现
- **协同训练不仅提升搜索能力，更是中间状态评估精度的决定性支柱**：消融表明，哪怕换用能力更强的 GPT-4o 或 32B 冻结大模型作为过程评估器，性能依旧显著落后于 OASES（平均低 2~3.5 个百分点）。单纯靠扩大外挂评估器参数量无法弥补与智能体探索策略之间的“评估器-策略失配”。
- **中间决策轮次（Turn 1）获益最为显著**：逐轮分析显示，在 Turn 0（仅原问题，缺少证据）和 Turn $\ge 2$（信息已较充分，各模型均能判断）时评估差异较小；而处于中间探索过渡期的 Turn 1（获取了部分证据但尚未完备），OASES 协同优化后的评估准确率远超冻结评估器，提供了关键的精确差分信用分配。
- **参数规模扩展性优异**：在 1.5B 和 3B 小型模型上，OASES 展现了更加惊人的相对提升（在 Qwen2.5-1.5B 上将平均 F1 从 Search-R1 的 22.84 飞跃至 42.55），证明该机制能极大缓解小参数智能体因动作空间大、终端信号稀疏而难以收敛的痛点。

## 亮点与洞察
- **优雅的望远镜差分奖励机制**：将中间状态对最终目标的回答能力增量定义为过程奖励，在数学上自然累加为首尾状态的差值，既具备步骤级的稠密引导力，又杜绝了传统代理奖励造成的次优目标偏离。
- **单模型双面角色的自适应协同**：摒弃了昂贵且存在分布漂移的外挂奖励模型（PRM），让智能体在训练时“既当运动员又当裁判员”，使评估能力与决策策略同步进化，推理时又可完全褪去评估开销。
- **对噪声检索的自发惩罚机制**：负例定性分析揭示，当智能体检索到无关或误导性信息导致状态答案质量下降时，评估增量自然为负值，模型自动获得惩罚反馈，有效抑制了冗余检索与幻觉。

## 局限与展望
- **训练端额外的采样开销**：尽管状态评估生成较为紧凑（仅占总生成 token 的 14.94%），但依然增加了中间多轮 rollout 的构建与前向开销，训练速度慢于纯终端奖励算法。
- **强依赖可验证的下游指标质量**：当任务目标无法被精确度量（例如开放式写作、主观摘要等缺乏 EM/F1 类硬指标的场景），状态评估自身的打分噪声将直接传导到过程奖励中。
- **未来方向**：可进一步将结果对齐协同训练拓展到多模态交互搜索（如图像/代码网页浏览），或探索自适应权重 $\alpha$ 以动态感知不同多跳难度下的步骤奖励比重。

## 相关工作与启发
- **vs StepSearch / SubSearch**: 后者依赖外部大模型预先构造伪子问题，或通过检索文档的 TF-IDF/Embedding 余弦相似度打分；OASES 直接基于当前策略生成答案的准确性变化作为奖励，彻底摆脱了检索文本表面相似度与最终解题质量脱节的问题。
- **vs TIPS / IG-Search**: 基于信息增益的方法通常需要强行对黄金答案打分（算 loss/困惑度变化），容易在前期证据不足时引发答案泄露和过拟合；OASES 让模型自主生成答案再行验证，是自然的端到端解题过程。
- **vs ReasonRAG / MCTS 过程监督**: MCTS 搜索需要耗费极其高昂的推理展开成本且难以适配在线大规模 PPO 优化；OASES 通过一次前向生成状态答案即刻完成增量估计，工程实现极为轻巧。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [将状态条件可验证答案增量作为过程奖励，并通过单模型协同训练化解评估器漂移，构思精巧]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖 5 个多跳基准、多尺度模型评估、逐轮评估器精度演进对比与正反例详尽分析]
- 写作质量: ⭐⭐⭐⭐⭐ [问题拆解层层递进，数学形式化清晰，图表与实验支撑紧密结合]
- 价值: ⭐⭐⭐⭐⭐ [为智能体搜索乃至更广泛的长程交互智能体 RL 训练提供了一种摆脱独立 PRM 的全新范式]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] InterLV-Search: Benchmarking Interleaved Multimodal Agentic Search](interlv_search_benchmarking_interleaved_multimodal_agentic_search.md)
- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)
- [\[NeurIPS 2026\] Search More, Think Less: Rethinking Long-Horizon Agentic Search for Efficiency and Generalization](search_more_think_less_rethinking_long_horizon_agentic_search_for_efficiency_and.md)
- [\[NeurIPS 2026\] Consumer Search and Social Learning in Agentic Markets](consumer_search_and_social_learningin_agentic_markets.md)
- [\[NeurIPS 2026\] AVO: Agentic Variation Operators for Autonomous Evolutionary Search](avo_agentic_variation_operators_for_autonomous_evolutionary_search.md)

</div>

<!-- RELATED:END -->
