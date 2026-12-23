---
title: >-
  [论文解读] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][记忆策略优化] 针对长程交互中基于结果反馈的稀疏强化学习难以定位中间记忆退化、导致语义噪声累积与信念偏差的问题，MMPO 将长程决策建模为部分可观测马尔可夫决策过程，提出利用锚点问题探测模型认知不确定性的信念熵指标，通过子轨迹级密集奖励与群相对优势估计为中间记忆状态提供细粒度过程监督，在高达 3.5M 上下文扩展中显著提升长程推理稳定性。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "记忆策略优化"
  - "信念熵"
  - "长程智能体"
  - "部分可观测马尔可夫决策过程"
  - "强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents

**会议**: NeurIPS 2026  
**arXiv**: [2605.30159](https://arxiv.org/abs/2605.30159)  
**OpenReview**: [https://openreview.net/forum?id=26CTl3jZo9](https://openreview.net/forum?id=26CTl3jZo9)  
**论文**: [https://arxiv.org/abs/2605.30159](https://arxiv.org/abs/2605.30159)  
**代码**: 待确认  
**领域**: LLM Agent  
**关键词**: 记忆策略优化, 信念熵, 长程智能体, 部分可观测马尔可夫决策过程, 强化学习  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents/](https://papernotes.org/NeurIPS2026/llm_agent/meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents/)  

## 一句话总结
针对长程交互中基于结果反馈的稀疏强化学习难以定位中间记忆退化、导致语义噪声累积与信念偏差的问题，MMPO 将长程决策建模为部分可观测马尔可夫决策过程，提出利用锚点问题探测模型认知不确定性的信念熵指标，通过子轨迹级密集奖励与群相对优势估计为中间记忆状态提供细粒度过程监督，在高达 3.5M 上下文扩展中显著提升长程推理稳定性。

## 研究背景与动机
在大语言模型智能体执行长程复杂任务的过程中，维护紧凑可靠的内部记忆是跨越超长步数限制与避免“迷失在中间”（lost-in-the-middle）退化的核心途径。主流方案通过记忆策略将过往交互轨迹递推压缩为有限长度的文本记忆摘要，使智能体能够在恒定的上下文预算内持续规划与工具调用。然而，自回归递推摘要过程具有脆弱的噪声级联效应：模型在各轮生成的摘要难免丢弃关键证据并引入幻觉或冗余语义噪声，这种微小误差随交互轮数展开逐步放大，造成记忆污染与长期推理崩溃。

现有方法多采用基于可验证奖励的强化学习（RLVR）优化记忆策略，依据最终任务的成功或失败提供标量反馈。但这种稀疏结果奖励存在严重的信用分配瓶颈：它只能评价整条交互路径的最终输赢，无法准确定位中间哪一步的记忆摘要发生了质量滑坡，更无法为抑制递推摘要中的噪声累积提供显式梯度方向。智能体在训练中依然倾向于在记忆中堆叠无关信息，导致有效上下文爆炸与性能衰减。

从部分可观测马尔可夫决策过程（POMDP）的视角审视，长程决策失效的本质是信念偏差（Belief Deviation）——即智能体内部维持的状态估计与环境底层隐变量真实状态之间的持续偏离。在摘要驱动架构中，文本记忆构成了下游动作决策的唯一上下文，记忆本身直接诱导了智能体的后验信念分布。因此，可靠记忆策略的本质是最小化记忆条件下底层任务状态的条件熵。**核心 idea：将记忆策略优化目标由稀疏结果反馈转向维持清晰稳定的摘要诱导信念，提出以任务状态双组件锚点问题探测认知不确定性的“信念熵”（Belief Entropy）作为自监督代理信号，构建融合局部信念清晰度与全局任务收益的子轨迹密集过程奖励（MMPO）。**

## 方法详解

### 整体框架
MMPO（Metacognitive Memory Policy Optimization）旨在不改变底层记忆架构的前提下，通过注入中间记忆信念清晰度监督，端到端优化记忆更新策略 $\pi_\theta$。在每个训练迭代中，记忆策略针对特定任务采样多条候选轨迹；在轨迹各轮次递推生成文本记忆 $m_t$ 后，系统并行引入预设的任务状态锚点问题 $q$，利用模型在当前记忆下的贪婪解码序列计算预测 token 熵的均值，作为自监督信念熵 $\mathcal{H}_{\text{BE}}(m_t)$；随后通过 Sigmoid 变换与最终任务奖励结合构造子轨迹密集奖励，并在同深度样本群内执行相对标准化，最终沿未来时间步聚合为时步级优势，驱动 PPO 裁剪目标更新记忆策略参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["长程交互输入<br/>前一轮记忆摘要与当前观测"] --> B["摘要诱导信念建模<br/>POMDP框架下最小化条件熵"]
    B --> C["元认知探针与信念熵估计<br/>双组件锚点问题探测认知不确定性"]
    C --> D["子轨迹密集奖励构建<br/>Sigmoid自监督熵奖励与终局结果融合"]
    D --> E["群相对优势估计与跨步回溯聚合<br/>消除评价网络并稳定多步信用分配"]
    E --> F["输出：高保真低偏差记忆更新策略<br/>抑制噪声级联并维持长程推理"]
```

### 关键设计

**1. 摘要诱导信念建模与信念保持目标：从 POMDP 与信息论奠定中间记忆优化准则**

传统方法将记忆摘要视为单纯的文本压缩任务，缺乏对决策动态影响的数学建模。MMPO 将长程多轮交互系统形式化为 POMDP ℳ = ⟨𝒮, 𝒜, Ω, 𝒯, 𝒪, ℛ, γ⟩，真实任务状态 $s_t \in \mathcal{S}$ 始终对智能体隐藏。在全量历史不可行条件下，记忆策略递归更新有界摘要 $m_t = \pi_{\text{mem}}(m_{t-1}, a_{t-1}, o_t)$，动作策略仅依存于摘要执行决策 $a_t \sim \pi_{\text{act}}(\cdot \mid m_t)$。这一结构诱导了马尔可夫链 $s_t \rightarrow h_t \rightarrow m_t$，导致智能体的有效后验完全由压缩摘要诱导：$b_t^M(s) \triangleq P(s_t \mid m_t)$。根据数据处理不等式，$I(s_t; m_t) \le I(s_t; h_t)$，有损压缩必然降低底层状态信息；若不同历史轨迹被压缩成模糊摘要，状态后验混合将直接引发信念偏差。因此，最优中间记忆策略的目标被确立为最大化记忆对真实状态的互信息，等价于最小化条件熵：

$$\max_{\pi_{\text{mem}}} \mathbb{E}_{s_t, m_t}[\log P(s_t \mid m_t)] \Longleftrightarrow \min_{\pi_{\text{mem}}} H(s_t \mid m_t)$$

**2. 元认知探针与信念熵估计器：双组件锚点问题将隐式状态不确定性显式化**

由于底层任务状态 $s_t$ 在实际复杂场景中不可观测，直接最小化 $H(s_t \mid m_t)$ 在数学上不可行。MMPO 借鉴认知科学中的元认知监控与知晓感理论，引入以任务状态锚点问题 $q$ 为驱动的探针，将模型在给定当前记忆条件下的输出不确定性作为认知状态的显式代理。信念熵定义为模型对锚点问题响应 $y$ 的条件熵 $\mathcal{H}_{\text{BE}}(m_t) \triangleq H(y \mid m_t, q)$。通过条件熵链式法则分解：

$$H(y \mid m_t, q) = H(y \mid m_t, q, s_t) + I(y; s_t \mid m_t, q)$$

其中第一项为状态已知时的语言表述固有噪声，第二项直接受控于给定记忆下的状态残余不确定性 $H(s_t \mid m_t, q)$。为保证探针有效性，锚点问题采用**双组件设计**（Dual-probe）：包含进度探针（当前任务状态估计）与信息缺口探针（残余未知证据），如问答任务中的“基于当前记忆，我们的任务进展是什么，还需要什么信息？”。在实现中，采用贪婪解码序列 $y^*$ 的 token 级预测熵均值作为无偏且稳定的经验估计量 $\widehat{\mathcal{H}}_{\text{BE}}(m_t)$。

**3. 子轨迹密集奖励与群相对优势聚合：平滑非界度量并建立鲁棒多步信用分配**

纯粹依靠未受约束的熵容易受数值波动破坏强化学习稳定性，直接线性组合 $-\alpha \mathcal{H}_{\text{BE}} + r_{\text{final}}$ 会由于熵的无界性与结果奖励的 $[0,1]$ 有界性产生量纲失配。MMPO 引入 Sigmoid 非线性映射构造有界局部奖励，并结合轨迹最终标量结果 $r_{\text{final}}^{(i)}$ 形成各子轨迹 $\tau_{\leq k}^{(i)}$ 的密集奖励：

$$R_k^{(i)} = \alpha \cdot \sigma\left(-\mathcal{H}_{\text{BE}}(m_k^{(i)})\right) + r_{\text{final}}^{(i)}$$

为避免训练笨重且不稳定的价值网络（Critic），算法在同任务采样的 $G$ 条轨迹群内，在同一推理深度 $k$ 上对子轨迹奖励执行标准化，解耦步骤难度与局部策略质量。考虑到第 $t$ 轮生成的记忆摘要 $m_t$ 是后续所有步骤 $k \in \{t, \dots, T\}$ 的输入上下文，MMPO 将后续所有重叠子轨迹的标准化优势 $\hat{A}_k^{(i)}$ 取平均，形成前瞻感知的时步级优势：

$$A_t^{(i)} = \frac{1}{T - t + 1} \sum_{k=t}^T \hat{A}_k^{(i)}$$

该机制赋予了记忆更新严谨的时间信用：若某轮记忆有助于诱导后续一系列更清晰、更准确的决策状态，其将被赋予强正向优势；反之若引入污染干扰后续步骤，即使最终偶发成功也会受到回溯抑制。

### 损失函数 / 训练策略
时步级优势 $A_t^{(i)}$ 分配给生成记忆摘要 $m_t$ 的全部 token。设摘要由长度为 $L$ 的 token 序列 $\{w_1, \dots, w_L\}$ 构成，策略参数 $\theta$ 通过裁剪 PPO 代理损失与 KL 散度约束进行优化：

$$\mathcal{J}_{\text{MMPO}}(\theta) = \mathbb{E}\left[\sum_{t=1}^T \sum_{j=1}^L \min\left(\rho_{t,j}(\theta)A_t^{(i)}, \text{clip}(\rho_{t,j}(\theta), 1-\epsilon, 1+\epsilon)A_t^{(i)}\right)\right] - \beta \mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$

超参数设置上，群大小设为 $G=16$，每个任务采 16 条轨迹，每个 rollout 批次包含 128 条轨迹（8 个任务）；优化器采用 AdamW，初始学习率 $1 \times 10^{-6}$，搭配线性预热与常数衰减；KL 惩罚系数 $\beta = 1 \times 10^{-3}$，信念熵奖励权重系数 $\alpha = 0.5$；禁用策略熵正则项。

## 实验关键数据

### 主实验
论文在长上下文基准 RULER-HotpotQA（涵盖 7K 到 3.5M 极端上下文窗口）、多目标问答（Multi-objective QA）以及交互式电商环境 WebShop 上进行了系统评测，主干模型覆盖 Qwen2.5-7B 与 Qwen2.5-14B，对比基线包括通用长文本模型、DeepSeek 思考模型以及强化学习记忆智能体 RL-MemAgent 与 MEM1。

表 1：RULER-HotpotQA 在不同上下文长度下的准确率对比（%）

| 模型架构 | 7K | 56K | 224K | 896K | 1.75M | 3.5M |
|---|---|---|---|---|---|---|
| QwenLong-L1-32B | 72.66 | 60.94 | 17.19 | 11.72 | N/A | N/A |
| Qwen2.5-14B-1M | 60.16 | 57.03 | 37.50 | 0.00 | N/A | N/A |
| DS-Qwen-14B | 64.06 | 40.62 | 8.59 | 6.25 | N/A | N/A |
| RL-MemAgent-7B | 81.25 | 80.47 | 75.78 | 74.22 | 77.34 | 71.88 |
| **MMPO-7B（本文）** | **82.38** | **82.98** | **79.56** | **79.69** | **78.91** | **75.22** |
| RL-MemAgent-14B | 80.47 | 83.59 | 77.34 | 75.78 | 78.91 | 71.09 |
| **MMPO-14B（本文）** | **82.16** | **83.75** | **80.59** | **80.69** | **79.77** | **76.47** |

表 2：Multi-objective QA 与 WebShop 交互决策性能对比

| 评测基准 | 指标 | Qwen2.5 基线 | MEM1 基线 | **MMPO（本文）** | 相对提升 |
|---|---|---|---|---|---|
| Multi-Obj QA (2-Obj) | EM / F1 | 0.268 / 0.366 (7B) | 0.709 / 0.838 | **0.725 / 0.852** | +0.016 / +0.014 |
| Multi-Obj QA (8-Obj) | EM / F1 | 0.870 / 1.100 (7B) | 1.870 / 2.310 | **2.150 / 2.630** | +0.280 / +0.320 |
| Multi-Obj QA (16-Obj) | EM / F1 | 0.165 / 0.213 (7B) | 1.970 / 2.390 | **2.430 / 2.840** | +0.460 / +0.450 |
| WebShop 交互环境 | Avg. Reward | 18.42 (7B) | 70.87 | **77.25** | **+6.38** |

### 消融实验
在 RULER-HotpotQA（56K 上下文，Qwen2.5-7B）上探究锚点问题设计及不同自监督代理信号的有效性：

表 3：锚点问题设计消融（RULER-HQA 56K）

| 探针配置 | 准确率 (%) | 与最终成功率的皮尔逊相关性 ($r$) | 说明 |
|---|---|---|---|
| 仅结果奖励 (Outcome Only) | 80.47 | – | 标准 RLVR 基线，无中间过程监督 |
| 直接答案探针 (Direct-answer) | 78.17 | -0.54 | 奖励过早确信，导致证据不足时产生自信幻觉 |
| 仅缺口探针 (Gap-only) | 82.02 | -0.62 | 仅探测缺失线索，忽略当前已掌握证据整合 |
| **进展+缺口双探针 (Progress+Gap)** | **82.98** | **-0.68** | **完整设计，兼顾已完成状态与残余未知，表现最佳** |

表 4：中间密集代理信号对比消融（56K 上下文）

| 候选代理信号 | 与准确率相关性 ($|r|$) | 任务准确率 (%) | 说明 |
|---|---|---|---|
| 无锚点选中 Token NLL | 0.41 | 79.12 | 仅反映生成流畅度，无法捕获任务状态不确定性 |
| 记忆文本长度 (Length) | 0.22 | 79.84 | 启发式长度惩罚容易诱导关键信息丢失 |
| 随机无关问题熵 | 0.31 | 80.05 | 无法锚定当前交互语义 |
| **信念熵 $\widehat{\mathcal{H}}_{\text{BE}}$（本文）** | **0.68** | **82.98** | **强相关且提供最优策略优化引导** |

### 关键发现
- **超长程扩展鲁棒性**：在从 224K 扩展至 3.5M 的极端上下文区间中，MMPO 相对 RL-MemAgent 展现出显著抗衰减优势，在 7B 模型上平均提升 +3.14%，在 14B 模型上平均提升 +3.12%；在 3.5M 极限长度下 14B 模型依然保持 76.47% 的高准确率（提升 +5.38%），相较于 7K 基准仅衰减不到 7%，证实有效抑制了噪声累积。
- **任务难度与收益放大**：在 Multi-objective QA 中，随着目标数由 2 增长至 16，智能体需要跨长时间步跟踪多路未满足需求，MMPO 的 F1 优势从 2-Obj 的 +0.014 放大至 16-Obj 的 +0.450，表明长程多线索维护是信念熵监督的核心受益场景。
- **避免过早自负（Premature Confidence）**：直接以“最终答案的熵”作为中间奖励反而会导致性能从 80.47% 跌至 78.17%，原因是促使模型在未搜集完备上下文时盲目给记忆下确定性断言；双组件探针显式暴露出“当前进展”与“未解线索”，引导模型在信息不足时诚实保持状态空间。

## 亮点与洞察
- **将记忆问题提升至 POMDP 信念保持的高度**：打破了将智能体长程记忆视为纯粹启发式文本压缩的传统视角，从信息论和部分可观测系统的严密逻辑证明了记忆退化源自后验分布混淆与信念偏差，给出了最小化条件熵的清晰数学优化目标。
- **轻量且即插即用的元认知探测机制**：完全无需昂贵的外部步骤标注或额外的 Critic 神经网络，仅用一个构造精巧的锚点问题与单次模型前向预测 token 熵，便在开放域 LLM 中构造出自监督的置信度信号。
- **训练开销可控与推理零负担**：该方法仅在训练反向传播时增加约 12% 的前向计算开销，峰值显存完全不变；而在推理部署阶段可完全剔除锚点探测，保持原生高效自回归推理。

## 局限与展望
- **作者承认的局限**：信念熵本质上是基于模型自身输出分布的元认知代理，而非底层真实任务状态条件熵的直接度量；当语言模型本身存在系统性盲区或群体校准不良时，生成的信念熵可能偏离实际状态质量。
- **任务特化锚点问题设计的依赖**：当前锚点模板在问答与工具调用中分别采用了不同措辞（进展+缺口 vs 进展+剩余步骤），针对开放域多变工具或混合意图场景，静态提示词可能无法完全覆盖复杂约束，自适应动态生成探测问题仍需探索。
- **未来改进方向**：可进一步探索结合对比式历史扰动或交叉一致性验证，提高非稳态环境下信念熵对灾难性遗忘的感知敏锐度。

## 相关工作与启发
- **vs MemAgent / MEM1**: 现有前沿记忆智能体通过 RLVR 或端到端轨迹优化学习递推摘要，但均依赖最终成败的稀疏标量反馈，无法抑制长链条展开时的语义漂移；MMPO 保持其架构流程完全不变，仅在训练阶段无缝补入基于信念熵的中间密集优势，解决信用分配瓶颈。
- **vs PRM / 过程监督模型**: 传统数学与代码推理中的过程奖励模型依赖昂贵的人工或外部大模型步骤级打分，迁移到复杂长程智能体任务时代价高昂且易受分布偏移影响；MMPO 完全依托自身策略模型对锚点问题的 token 级熵完成自监督评估，零标注且跨域适应性强。
- **vs 熵正则化（Entropy Regularization）**: 传统 RL 熵正则常在全局或动作 token 空间粗暴增大或缩小策略熵以鼓励探索或防止坍塌；MMPO 则将熵用作针对特定记忆质量的自监督认知监控探针，利用 Sigmoid 归一化转化为非单调的信用权重。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从 POMDP 信念偏差视角解析智能体长程记忆退化，提出基于元认知探针的自监督信念熵。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 7K 到 3.5M 极端上下文、多目标跟踪及真实 Web 交互，包含详尽消融与动力学分析。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰完备，从信息论到实用算法过渡自然，图表指标丰富扎实。
- 价值: ⭐⭐⭐⭐⭐ 为长上下文与长步数智能体解决“迷失在中间”与噪声级联提供了即插即用的强化学习训练范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)
- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen.md)
- [\[NeurIPS 2026\] TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents](trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents.md)
- [\[NeurIPS 2026\] RL-Guided Temporal Localization for Dual-Channel Retrieval in Long-Horizon Agent Memory](https://papernotes.org/NeurIPS2026/llm_agent/rl-guided_temporal_localization_for_dual-channel_retrieval_in_long-horizon_agent/)

</div>

<!-- RELATED:END -->
