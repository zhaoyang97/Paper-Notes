---
title: >-
  [论文解读] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents
description: >-
  [NeurIPS 2026][LLM Agent][长程大模型智能体] 针对长上下文大模型智能体递归摘要中语义噪声累积与信用分配稀疏导致的信念漂移问题，提出基于元认知信念熵惩罚的策略优化方法 MMPO，为中间记忆状态引入细粒度过程奖励，在多目标交互及超长上下文（高达 3.5M tokens）下显著提升长程推理鲁棒性。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "长程大模型智能体"
  - "记忆策略优化"
  - "信念熵"
  - "过程监督"
  - "POMDP"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/meta-cognitive_memory_policy_optimization_for_long-horizon_llm_agents/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/meta-cognitive_memory_policy_optimization_for_long-horizon_llm_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents

**会议**: NeurIPS 2026  
**arXiv**: [2605.30159](https://arxiv.org/abs/2605.30159)  
**领域**: 大模型智能体  
**关键词**: 长程大模型智能体, 记忆策略优化, 信念熵, 过程监督, POMDP  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/meta-cognitive_memory_policy_optimization_for_long-horizon_llm_agents/](https://papernotes.org/NeurIPS2026/llm_agent/meta-cognitive_memory_policy_optimization_for_long-horizon_llm_agents/)  

## 一句话总结
针对长上下文大模型智能体递归摘要中语义噪声累积与信用分配稀疏导致的信念漂移问题，提出基于元认知信念熵惩罚的策略优化方法 MMPO，为中间记忆状态引入细粒度过程奖励，在多目标交互及超长上下文（高达 3.5M tokens）下显著提升长程推理鲁棒性。

## 研究背景与动机
大语言模型在多轮长程交互中普遍受限于有限的上下文窗口以及“迷失在中间”（lost-in-the-middle）的注意力衰减现象。为了突破物理长度限制，构建具备记忆增强机制的自主智能体成为了主流范式，其核心思路是通过递归记忆策略将漫长的交互历史持续压缩成紧凑的有界文本摘要。然而，现有的记忆策略训练普遍依赖基于最终结果反馈的强化学习（RLVR），仅在完整轨迹执行完毕后依据成败赋予稀疏奖励。这种结果驱动的信用分配机制无法定位中间步骤中记忆质量的具体退化点，放任模型在多轮摘要中丢弃关键证据并引入级联幻觉，随着时间推移极易造成“记忆爆炸”与决策链崩溃。

这种长程退化的根本症结在于部分可观测马尔可夫决策过程（POMDP）下的“信念漂移”（Belief Deviation）。在基于记忆的智能体架构中，文本记忆取代了完整历史作为下游规划与动作的唯一决策依据，从而诱导出了智能体对隐式任务状态的估计分布（Summary-Induced Belief）。一旦递归压缩过程中混入语义噪声、混淆实体或丢失中间线索，诱导信念就会严重偏离真实环境状态；而稀疏的结果奖励完全无法约束中间诱导信念的清晰度与准确性。

解决该矛盾的关键切入点在于将中间记忆的优化目标从单纯的全局任务成功率转向诱导信念的保真度，即最小化给定当前记忆条件下隐式任务状态的条件熵。由于开放式交互中的真实任务状态无法直接观测，本文从认知科学的元认知监控中汲取灵感，设计了双探针锚点问题来探测模型基于当前记忆时的内在认知不确定性。**核心 idea：提出基于锚点问题响应预测熵的“信念熵”（Belief Entropy）作为隐式信念清晰度的可微自监督代理，构建元认知记忆策略优化算法（MMPO），通过 Sigmoid 归一化密集过程奖励与子轨迹群体相对优势估计（GRPO），显式惩罚诱导高不确定性的模糊摘要。**

## 方法详解

### 整体框架
MMPO 的总体目标是在不改变底层记忆工作流与动作架构的前提下，通过注入稠密的中间记忆质量监督信号来稳定长程智能体的推理链条。智能体在每个交互轮次接收上一轮记忆与当前环境观测，生成更新后的紧凑记忆，并利用下游动作策略做出决策。在训练过程中，系统通过生成针对当前记忆的元认知锚点问题，评估模型回答该问题时的词元级预测熵作为信念熵，进而为每个中间子轨迹赋予结合了信念惩罚与最终任务成果的密集奖励，并通过群体相对优势聚合更新策略。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务输入与环境多轮观测"] --> B["元认知锚点探测<br/>输入记忆与双探针问题并生成回答"]
    B --> C["信念熵代理估计<br/>计算回答的词元级平均预测熵"]
    C --> D["Sigmoid 归一化子轨迹稠密奖励<br/>结合即时信念奖励与最终结果奖励"]
    D --> E["时序重叠子轨迹优势聚合<br/>向后平滑计算各轮次动作优势 At"]
    E --> F["策略更新<br/>裁剪型 PPO 目标约束更新记忆策略"]
```

### 关键设计
**1. 元认知锚点探测：将不可观测的隐式状态不确定性映射为显式回答预测熵**

针对 POMDP 设定下真实任务状态 $s_t$ 无法直接获取、导致理论条件熵 $H(s_t \mid m_t)$ 不可计算的问题，设计专用锚点问题 $q$ 构造元认知探针。根据信息论条件熵链式分解 $H(y \mid m_t, q) = H(y \mid m_t, q, s_t) + I(y; s_t \mid m_t, q)$，后一项直接受制于当前记忆对隐式状态的残留不确定性 $H(s_t \mid m_t, q)$。锚点问题采用双探针结构（例如问答任务中询问“基于当前记忆，当前任务进展是什么，还需要哪些信息？”；工具使用任务中询问“当前进度是什么，还剩哪些步骤？”），分别探测当前状态估计与未解线索。若中间记忆保留了充足信息，模型对锚点问题的回答分布就会高度收敛；反之若记忆残缺模糊，回答不确定性显著放大。

**2. 信念熵代理估计：高效的自监督词元级不确定性度量**

为了以极低的计算开销精确量化对锚点问题的回答发散度，模型在贪婪生成回答序列 $y^* = (y^*_1, \dots, y^*_L)$ 的同时，统计各位置词元在候选集合上的预测熵，定义经验信念熵估计量：

$$\widehat{\mathcal{H}}_{\mathrm{BE}}(m_t) = \frac{1}{|y^*|} \sum_{\ell=1}^{|y^*|} \left[ -\sum_{v \in \mathcal{V}_\ell} \tilde{\pi}_{\mathrm{LLM}}(v \mid m_t, q, y^*_{<\ell}) \log \tilde{\pi}_{\mathrm{LLM}}(v \mid m_t, q, y^*_{<\ell}) \right]$$

该自监督指标无需额外人工标注或价值网络，成功将记忆内部信息质量转化为标量数值，且实证表明其降幅与下游任务最终准确率具有高达 $r = -0.684$ 的强负相关性。

**3. Sigmoid 归一化子轨迹稠密奖励：平抑尺度失配并锚定全局成败**

朴素的线性叠加 $-\alpha \cdot \mathcal{H}_{\mathrm{BE}} + r_{\mathrm{final}}$ 会因为熵值的无界性与跨任务波动导致数值不稳定。MMPO 引入 Sigmoid 映射将负信念熵规整到 $(0, 1)$ 有界区间，与终局可验证奖励 $r_{\mathrm{final}} \in [0, 1]$（如 F1 分数或任务成功标志）对齐，构建各阶段子轨迹的综合即时奖励：

$$R_k^{(i)} = \alpha \cdot \sigma\big(-\mathcal{H}_{\mathrm{BE}}(m_k^{(i)})\big) + r_{\mathrm{final}}^{(i)}$$

这一机制既确保了惩罚高认知不确定性、鼓励生成信息完备的紧凑记忆，又通过保留全局终局回报作为基石，有效防止了策略陷入“过度自信却答非所问”的盲目低熵局部最优。

**4. 时序重叠子轨迹优势聚合：基于群体相对归一化消除价值网络开销**

为了避免训练复杂且容易发生漂移的评价网络（Critic），算法在同组采样的 $G$ 条轨迹中执行同深度跨样本的群体相对归一化，得到子轨迹优势 $\hat{A}_k^{(i)} = (R_k^{(i)} - \text{mean}(R_k)) / \text{std}(R_k)$。由于第 $t$ 轮生成的记忆 $m_t$ 会作为上下文持续影响后续所有步 $k \in \{t, \dots, T\}$，MMPO 将包含第 $t$ 轮的所有重叠前缀优势进行时序平均：

$$A_t^{(i)} = \frac{1}{T - t + 1} \sum_{k=t}^{T} \hat{A}_k^{(i)}$$

该聚合设计实现了更加精准合理的信用分配：唯有能够持续引导后续多轮状态保持清晰、低熵且最终达成任务目标的记忆摘要，才能在更新时获得显著的正向梯度激励。

### 损失函数 / 训练策略
记忆策略 $\pi_\theta$ 的训练采用裁剪型 PPO 代理目标函数，将轮次优势 $A_t^{(i)}$ 分发到摘要文本的各生成词元上，并施加针对参考模型 $\pi_{\mathrm{ref}}$ 的 KL 散度约束：

$$\mathcal{J}_{\text{MMPO}}(\theta) = \mathbb{E}\left[\sum_{t=1}^{T}\sum_{j=1}^{L} \min\Big(\rho_{t,j}(\theta)A_t^{(i)},\, \text{clip}(\rho_{t,j}(\theta), 1-\epsilon, 1+\epsilon)A_t^{(i)}\Big)\right] - \beta \mathbb{D}_{\text{KL}}(\pi_\theta \parallel \pi_{\text{ref}})$$

训练阶段超参数设置组大小 $G=16$，采样批次 128 条轨迹，学习率 $1 \times 10^{-6}$，KL 散度系数 $\beta = 1 \times 10^{-3}$，信念奖励权重 $\alpha = 0.5$。计算信念熵仅在训练期为每个轮次增加一次前向传播（引入约 12% 的训练耗时开销，显存峰值不变），在测试部署时完全无需计算该探针，实现零推理时延开销。

## 实验关键数据

### 主实验
在 RULER-HotpotQA 极限长上下文问答基准上，针对 7K 至 3.5M 文本长度展开长程退化测试，对比纯长上下文模型与基于强化学习训练的递归记忆智能体 RL-MemAgent。

| 模型 | 7K | 56K | 224K | 896K | 1.75M | 3.5M |
|------|----|-----|------|------|-------|------|
| QwenLong-L1-32B | 72.66 | 60.94 | 17.19 | 11.72 | N/A | N/A |
| Qwen2.5-14B-1M | 60.16 | 57.03 | 37.50 | 0.00 | N/A | N/A |
| RL-MemAgent-7B | 81.25 | 80.47 | 75.78 | 74.22 | 77.34 | 71.88 |
| **MMPO-7B（本文）** | **82.38** | **82.98** | **79.56** | **79.69** | **78.91** | **75.22** |
| RL-MemAgent-14B | 80.47 | 83.59 | 77.34 | 75.78 | 78.91 | 71.09 |
| **MMPO-14B（本文）** | **82.16** | **83.75** | **80.59** | **80.69** | **79.77** | **76.47** |

在具备多目标交互特性的任务（Multi-objective QA）以及具身/工具调用环境 WebShop 上的对比表现：

| 评测环境 / 基准 | 指标 | MMPO（本文） | 强基线（MEM1 系列） | 相对收益 / 说明 |
|---|---|---|---|---|
| Multi-objective QA (2-Obj) | EM / F1 | **0.725 / 0.852** | 0.709 / 0.838 (MEM1-QA) | 基础双目标稳定提升 |
| Multi-objective QA (8-Obj) | EM / F1 | **2.15 / 2.63** | 1.87 / 2.31 (MEM1-QA) | 长轨迹多目标保持更强鲁棒性 |
| Multi-objective QA (16-Obj) | EM / F1 | **2.43 / 2.84** | 1.97 / 2.39 (MEM1-QA) | 超长目标场景提升尤其明显 |
| WebShop (交互决策) | 平均奖励 | **77.25** | 70.87 (MEM1-WebShop) | 工具与搜索决策胜率大幅上扬 |

### 消融实验
在 RULER-HotpotQA（Qwen2.5-7B, 56K 长度）上针对不同探针形式与代理指标进行的消融分析：

| 奖励配置 / 探针方案 | 准确率 (%) | 与准确率相关性 $\|r\|$ | 说明 |
|---|---|---|---|
| 仅结果奖励（Outcome Only） | 80.47 | — | 传统稀疏 RL 基线 |
| 直接答案探针（Direct-answer probe） | 78.17 | 0.54 | 诱发过早自信，表现出现负收益 |
| 仅缺口探针（Gap-only probe） | 82.02 | 0.62 | 暴露出未解决信息需求，显著改善 |
| **进展+缺口双探针（Progress + gap，默认）** | **82.98** | **0.68** | **同时锚定当前状态与残差不确定性，效果最优** |
| 替代代理：所选词元 NLL | 79.12 | 0.41 | 无锚点，仅衡量普通置信度，效果受限 |
| 替代代理：记忆长度惩罚 | 79.84 | 0.22 | 简单启发式长度无法反映实际语义质量 |

### 关键发现
- 随着上下文长度从 224K 扩展到 3.5M tokens，MMPO 相对 RL-MemAgent 的优势进一步扩大，在 7B 模型上平均提升 +3.14%，在 14B 模型上平均提升 +3.12%（3.5M 处高达 +5.38%），且在 1.75M 处依然能保持初始基准 97.1% 的性能水平。
- 直接针对答案设计探针会适得其反（准确率从 80.47% 降至 78.17%），因为在上下文前期关键证据尚未收集齐全时，单纯奖励低回答熵会促使模型盲目给出虚假确定的猜测，唯有结合“任务进度 + 缺失证据”的双探针才能真正反映记忆完备性。

## 亮点与洞察
- 将长程智能体记忆策略优化形式化为 POMDP 诱导信念保真度问题，从理论上推导出最小化中间条件熵与最大化互信息的对应关系，摆脱了以往仅凭启发式提示词或稀疏胜负信号调优记忆的盲目性。
- 巧妙地利用大模型自身的自回归预测熵作为自监督“元认知”探针，通过对结构化锚点问题的简短生成直接读取内在认知不确定性，以 12% 的极小训练开销解决了传统过程奖励（PRM）严重依赖人工标注与昂贵判别模型的落地瓶颈。
- 采用 Sigmoid 归一化配合组内相对标准化，优雅化解了负熵与终局奖励之间的量纲不匹配风险，这种非侵入式架构能够即插即用泛化到 MemAgent、MEM1 等各类记忆框架中。

## 局限与展望
- 信念熵作为一种可微代理，依然受限于锚点问题本身的表达形式。虽然当前的人工设计模板在 QA 和 Web 搜索中表现出色，但面对更复杂的多模态环境或未定义状态的自由探索任务时，通用锚点设计仍面临泛化挑战。
- 尽管通过终局奖励抑制了部分模型幻觉，但如果大模型底层存在系统性偏见或不可逆的事实性幻觉，模型可能会对其错误的记忆输出高度一致的“虚假自信”，导致低信念熵无法绝对等同于记忆的客观事实正确性。
- 未来的探索方向包括开发能够自适应根据任务状态动态演化的元探针机制，以及将信念熵反馈拓展至终身学习与外挂持久记忆库的检索与淘汰策略中。

## 相关工作与启发
- **vs MemAgent / MEM1**: 现有可学习记忆机制虽然建立了递归压缩与环境交互框架，但其策略更新仍主要由最终任务成败的稀疏奖励驱动。MMPO 在不改动其原生记忆更新工作流的前提下，补充了细粒度的中间信念熵奖励，解决了长序列多步决策中的信用分配难题。
- **vs 过程奖励模型（PRM / PRIME）**: PRM 等方法通常聚焦于单步数学推理的可行性验证，且往往需要依赖独立标注数据或单独训练的判别网络。MMPO 基于元认知视角直接复用主干大模型的预测熵，免去了训练与维护庞大评审模型的额外成本。
- **vs 信念偏差缓解（Belief Deviation）**: 以往研究主要在动作选择层关注智能体状态漂移。本文则将信念视角拓展至显式文本记忆表征，证明了保障记忆对潜在状态的高互信息是消除长程累积退化的关键防线。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 POMDP 诱导信念保真度与元认知自监督熵探针结合，思路深刻且理论闭环严密。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 7K 到 3.5M tokens 极端长程扩展、多目标推理与 WebShop 交互，消融对比十分详实。
- 写作质量: ⭐⭐⭐⭐⭐ 概念论证严密清晰，图表与数学推导层层递进，动机非常具备说服力。
- 价值: ⭐⭐⭐⭐⭐ 为长上下文多轮长程自主智能体的记忆压缩与持续学习提供了极其轻量且通用的过程优化范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning](group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning.md)
- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)
- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)
- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen.md)
- [\[NeurIPS 2026\] TrajWiki: Source-Grounded Memory Trajectories for Long-Horizon Dialogue Agents](trajwiki_source-grounded_memory_trajectories_for_long-horizon_dialogue_agents.md)

</div>

<!-- RELATED:END -->
