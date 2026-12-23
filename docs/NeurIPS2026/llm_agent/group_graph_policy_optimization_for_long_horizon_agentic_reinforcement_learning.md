---
title: >-
  [论文解读] Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning
description: >-
  [NeurIPS 2026][LLM Agent][强化学习] 针对长程智能体强化学习中奖励稀疏与状态转移忽略图结构导致的价值估计高方差和局部信用分配短视问题，本文提出了群图策略优化算法（G2PO），通过将多轨迹观测聚合为状态转移图，引入群聚合状态价值估计并全局标准化时间差分误差实现边中心优势计算，在WebShop和ALFWorld上相比GRPO取得高达14.4%和22.2%的成功率提升。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "强化学习"
  - "大语言模型智能体"
  - "信用分配"
  - "状态转移图"
  - "时间差分误差"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Group-Graph Policy Optimization for Long-Horizon Agentic Reinforcement Learning

**会议**: NeurIPS 2026  
**arXiv**: [2606.22995](https://arxiv.org/abs/2606.22995)  
**代码**: [https://github.com/Nala-YN/G2PO](https://github.com/Nala-YN/G2PO)  
**领域**: LLM Agent  
**关键词**: 强化学习, 大语言模型智能体, 信用分配, 状态转移图, 时间差分误差  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning/](https://papernotes.org/NeurIPS2026/llm_agent/group_graph_policy_optimization_for_long_horizon_agentic_reinforcement_learning/)  

## 一句话总结
针对长程智能体强化学习中奖励稀疏与状态转移忽略图结构导致的价值估计高方差和局部信用分配短视问题，本文提出了群图策略优化算法（G2PO），通过将多轨迹观测聚合为状态转移图，引入群聚合状态价值估计并全局标准化时间差分误差实现边中心优势计算，在WebShop和ALFWorld上相比GRPO取得高达14.4%和22.2%的成功率提升。

## 研究背景与动机
大语言模型正在加速从单轮对话工具演进为能够在真实动态环境中进行多轮长程交互的自主智能体。在电商检索购买、具身具象交互及复杂软件系统操作等长程决策任务中，智能体通常需要与环境交互数十个回合才能获得最终的任务完成反馈。面对多轮交互带来的上下文长度爆炸和显存急剧消耗，近年来的智能体强化学习框架逐步从轨迹级（trajectory-level）全量拼接转向单步级（step-level）独立样本优化，并借助免 Critic 的群相对策略优化（GRPO）思想，通过局部环境状态分组进行单步优势估计。

然而，现有单步级强化学习方法在信用分配上仍存在本质性缺陷。它们将采样交互割裂地视作相互独立、线性的轨迹集合，完全忽略了多轮交互内在的状态转移图结构。在实际环境中，不同探索轨迹经常会到达完全相同的环境状态（如相同的网页内容或物理房间布局），这些重复出现的状态节点天然构成了图结构的纽带，而动作则是连接状态节点的有向边。将连续探索强行切片为独立线性轨迹导致了两个核心瓶颈：其一是状态价值估计的高方差问题，由于策略采样的随机性，从同一个状态出发的轨迹可能因后续探索步骤的不同而产生截然相反的终局奖励，若仅凭单次采样的终端结果评估中间状态价值，极易被随机噪声主导；其二是局部比较范式的视野狭隘，现有方法（如GiGPO）仅在到达同一局部状态的动作间进行相对偏好比较，无法衡量动作在全局任务进度中的绝对推进价值，导致微不足道的状态微调与关键突破动作被赋予了相近的信用评分。

为了消除这两个结构性限制，亟需从全局状态转移图的宏观视角重新审视智能体强化学习的信用分配机制。本文的核心切入点在于利用多轨迹采样中天然重合的环境状态构建全局转移图，在节点层面消除采样噪声，在边层面建立全局标准化的进展衡量标尺。**核心 idea：将多条交互探索轨迹显式构建为全局状态转移图，利用群聚合机制消除状态价值估计方差，并将动作重构为图节点间的转移边，通过全局标准化的一步时间差分误差捕获突破性动作的绝对推进信用。**

## 方法详解

### 整体框架
G2PO（Group-Graph Policy Optimization）旨在解决长程多轮交互任务中的稀疏奖励分配难题，其核心流程分为采样探索、状态群图构建、群聚合价值估计、多粒度优势合成以及策略更新五个阶段。系统首先使用旧策略针对给定任务并行采样多条完整交互轨迹，随后根据环境返回观测的等价性（如相同页面文本或API返回结果），将分散在不同轨迹与时间步的相同观测合并为离散的状态群节点，并将智能体执行的动作转化为连接节点的有向转移边。在构建出的状态群图上，算法利用多轨迹样本均值稳健估计各状态节点的固有期望价值，进而沿有向边计算一步时间差分误差并在全局轨迹池中进行统一度量，最终融合轨迹级整体收益完成对策略的高效微调。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多轨迹环境交互采样<br/>N条轨迹并行探索生成"] --> B["状态群图构建<br/>观测等价聚类生成节点与边"]
    B --> C["群聚合状态价值估计<br/>节点内折现回报均值池化"]
    C --> D["边中心优势估计<br/>一步TD误差全局标准化"]
    C --> E["节点中心优势估计<br/>同状态后继动作局部方差归一化"]
    D --> F["多粒度优势融合与策略更新<br/>结合轨迹级奖励A_EP更新策略π_θ"]
    E --> F
    F --> G["优化后智能体策略"]
```

### 关键设计

**1. 状态群图构建：消除轨迹孤立假设**
长程交互中传统强化学习方法习惯将采样数据视为彼此孤立的线性序列，而忽视了智能体在不同探索路径中多次访问相同环境状态的拓扑本质。针对该问题，G2PO显式在环境观测集合上进行等价划分。给定任务输入 $x$，策略 $\pi_{\theta_{\text{old}}}$ 采样 $N$ 条完整轨迹 $\{\tau_i\}_{i=1}^N$，每条轨迹包含序列 $(o_1^i, a_1^i, \dots, o_T^i, a_T^i)$。算法将全局所有时间步的观测集合 $\mathcal{O}=\{o_j^i\}$ 按照观测内容的精确等价性（在带噪场景下可扩展为文本相似度匹配）划分为 $G$ 个互不相交的状态群集合 $\{\mathcal{G}_k\}_{k=1}^G$，其中每个群对应唯一的代表性环境观测 $\bar{o}_k$。状态群被定义为图节点集 $\mathcal{V}=\{\mathcal{G}_k\}_{k=1}^G$，若存在任意轨迹在处于群 $\mathcal{G}_s$ 时执行动作 $a$ 转移至群 $\mathcal{G}_t$，则在图中实例化一条有向边 $(\mathcal{G}_s, a, \mathcal{G}_t)\in\mathcal{E}$。这种拓扑重构打破了单轨迹的时序壁垒，将所有并行探索对齐至统一的转移网络中。

**2. 群聚合状态价值估计：基于大数定律消除估计高方差**
在稀疏奖励的长程任务中，单条轨迹在中间步骤的即时奖励为零，其累积折现回报仅由末端最终奖励决定，即 $v_j^i = \gamma^{T-j+1} R_i$。如果仅依赖单条轨迹的末端奖励评价中间状态，会导致极大的评估方差：一条路径优秀的探索可能因最后一步语法错误而归零，而盲目乱撞的轨迹可能偶然达成目标。针对单样本评估的不稳定性，G2PO提出群聚合状态价值估计机制。对任意状态群节点 $\mathcal{G}_k$，其内在状态价值被定义为落入该群的所有跨轨迹中间步骤价值的算术平均值：
$$
V(\mathcal{G}_k) = \frac{1}{|\mathcal{G}_k|} \sum_{o_j^i \in \mathcal{G}_k} v_j^i
$$
理论分析证明，假设各轨迹采样相互独立，群聚合使得节点价值估计的方差从单样本的 $\sigma^2$ 严格下降为 $\frac{\sigma^2}{|\mathcal{G}_k|}$。通过跨轨迹聚合，后续步骤带来的探索噪声被均值化消除，从而为各节点赋予了逼近真值期望的稳定基准。

**3. 边中心优势估计：全局TD误差捕获关键突破动作**
传统的局部组内优势估计（如节点中心局部归一化）仅在相同状态引出的后继动作集合内做相对对比，这容易产生局部短视：在一个死局或无意义状态下的微小动作优化，可能获得与实现关键突破（如找到目标商品或打开正确工具箱）完全相同的局部相对高分。为了衡量动作对全局任务进度的绝对贡献，G2PO将动作视为图节点间的状态转移边，定义转移的一步时间差分误差为目的地节点与源节点之间的价值增量 $\delta_j^i = V(\mathcal{G}_{k'}) - V(\mathcal{G}_k)$。关键在于，算法不进行局部归一化，而是收集全图所有轨迹的所有中间边转移构建全局参考集，通过全局均值与标准差进行跨状态标准化：
$$
A^{EC}(a_j^i) = \frac{\delta_j^i - \text{mean}(\{\delta_j^i\}_{i=1,j=1}^{N,T})}{\text{std}(\{\delta_j^i\}_{i=1,j=1}^{N,T})}
$$
该设计确保了带来巨大状态跃升的关键转移能够在全图范围内获得显著的正向优势信号，即使该轨迹后续由于误操作失败，关键动作依然能保留高信用；反之，在成功轨迹中闲逛或冗余的平庸转移则会被全局均值拉低甚至惩罚。

### 损失函数 / 训练策略
为了平衡全局任务完成度、局部动作择优以及关键跃迁识别，G2PO将轨迹级宏观优势与细粒度图优势进行加权整合。对于节点 $\mathcal{G}_k$ 出发的动作，定义局部后继节点集合 $\Delta_k=\{V(\mathcal{G})\mid o_m^n\in\mathcal{G}_k, o_{m+1}^n\in\mathcal{G}\}$，节点中心优势为 $A^{NC}(a_j^i) = \frac{V(\mathcal{G}_{k'}) - \text{mean}(\Delta_k)}{\text{std}(\Delta_k)}$；同时保留全局轨迹级优势 $A^{EP}(a_j^i) = \frac{R_i - \text{mean}(\{R_i\})}{\text{std}(\{R_i\})}$。各时间步的复合优势函数表达为：
$$
A_j^i = A^{EP}(a_j^i) + w \cdot \left(A^{NC}(a_j^i) + A^{EC}(a_j^i)\right)
$$
其中 $w$ 为平衡单步反馈与终端目标的静态加权系数（实验表明 $w=0.8 \sim 1.0$ 最优）。最终策略通过裁剪重要性采样的代理目标函数进行迭代更新，辅以参考策略的 KL 散度约束防止偏离过大：
$$
\mathcal{J}(\theta) = \mathbb{E}_{\substack{x\sim p(X) \\ \{\tau_i\}\sim\pi_{\theta_{\text{old}}}}} \left[ \frac{1}{NT}\sum_{i=1}^N \sum_{j=1}^T \left( \min\left(\rho_j^i A_j^i, \operatorname{clip}(\rho_j^i, 1-\epsilon, 1+\epsilon)A_j^i\right) - \beta D_{\text{KL}}\left(\pi_\theta(\cdot|o_j^i) \parallel \pi_{\text{ref}}(\cdot|o_j^i)\right) \right) \right]
$$
其中 $\rho_j^i = \frac{\pi_\theta(a_j^i|o_j^i)}{\pi_{\theta_{\text{old}}}(a_j^i|o_j^i)}$。全套图构建与优势计算完全依托 CPU 进行纯统计向量运算，不额外训练 Critic 神经网络，整体优势计算阶段仅引入约 1 秒的耗时（占整体训练时长的 0.4%），保持了极高的计算经济性。

## 实验关键数据

### 主实验
论文在 WebShop（电商长程搜索与属性决策）、ALFWorld（具身交互文本环境）以及 AppWorld（复杂多应用多API协同环境）三个权威长程智能体基准上进行了系统评测，基础模型涵盖 Qwen2.5-1.5B-Instruct、Qwen2.5-7B-Instruct 以及针对 AppWorld 的 Qwen2.5-14B-Instruct。

| 模型与方法类型 | 方法 | ALFWorld 综合成功率 (%) | WebShop 评分 (Score) | WebShop 成功率 (%) | AppWorld 成功率 (%) |
|---|---|---|---|---|---|
| **超大闭源/开源前沿模型** | Qwen3.5-397B (Prompting) | 71.9 | 27.6 | 17.2 | - |
| | DeepSeek-V3.2 (Prompting) | 53.1 | 31.6 | 18.0 | - |
| | Gemini-2.5-Pro (Prompting) | 60.3 | 42.5 | 35.9 | - |
| **Qwen2.5-1.5B** | ReAct | 12.8 | 40.1 | 11.3 | - |
| | Reflexion | 21.8 | 55.8 | 21.9 | - |
| | PPO (带 Critic) | 54.4 ± 3.1 | 73.8 ± 3.0 | 51.5 ± 2.9 | - |
| | RLOO | 69.7 ± 2.5 | 73.9 ± 5.6 | 52.1 ± 6.7 | - |
| | GRPO | 72.8 ± 3.6 | 75.8 ± 3.5 | 56.8 ± 3.8 | - |
| | GiGPO | 86.7 ± 1.7 | 83.5 ± 1.8 | 67.4 ± 4.5 | - |
| | **G2PO (本文)** | **95.0 ± 0.8** | **85.1 ± 1.4** | **71.2 ± 2.6** | - |
| | *G2PO 相对 GRPO 提升* | *+22.2* | *+9.3* | *+14.4* | - |
| **Qwen2.5-7B** | PPO (带 Critic) | 80.4 ± 2.7 | 81.4 ± 3.1 | 68.7 ± 5.1 | - |
| | RLOO | 75.5 ± 4.6 | 80.3 ± 3.2 | 65.7 ± 4.0 | - |
| | GRPO | 77.6 ± 5.2 | 79.3 ± 2.8 | 66.1 ± 3.7 | - |
| | GiGPO | 90.8 ± 1.3 | 86.2 ± 2.6 | 75.2 ± 3.8 | - |
| | **G2PO (本文)** | **96.9 ± 1.3** | **89.8 ± 1.7** | **78.3 ± 0.6** | - |
| | *G2PO 相对 GRPO 提升* | *+19.3* | *+10.5* | *+12.2* | - |
| **Qwen2.5-14B** | ReAct | - | - | - | 10.5 |
| | PPO (带 Critic) | - | - | - | 19.1 |
| | GRPO | - | - | - | 24.8 |
| | GiGPO | - | - | - | 25.7 |
| | **G2PO (本文)** | **-** | **-** | **-** | **27.6** |

### 消融实验
基于 Qwen2.5-1.5B-Instruct 模型，在 WebShop 与 ALFWorld 基准上递进分解各核心模块的作用：

| 配置分支 | 优势组件构成 | WebShop 成功率 (%) | ALFWorld 成功率 (%) | 说明 |
|---|---|---|---|---|
| Baseline | $A^{EP}$ (等价于轨迹级 GRPO) | 56.8 | 72.8 | 仅使用最终结果奖励的轨迹级信用分配 |
| + NC | $A^{EP} + A^{NC}$ (无群聚合) | 60.5 | 78.2 | 引入节点中心优势，但基于单样本回报计算状态价值 |
| + NC + GA | $A^{EP} + A^{NC}$ (带群聚合 GA) | 67.4 | 86.7 | 引入群聚合价值均值化，显著削减状态估计方差 |
| **Full (G2PO)** | $A^{EP} + A^{NC} + A^{EC}$ (带群聚合 GA) | **71.2** | **95.0** | 增加边中心优势，提供全局标准化 TD 增量反馈 |

### 关键发现
- **边中心优势与群聚合缺一不可**：消融表明，引入群聚合使得 ALFWorld 成功率从 78.2% 飞跃至 86.7%，证明消除环境状态价值估计中的采样噪声是多轮任务稳定学习的基石；进一步结合边中心优势后成功率再升至 95.0%，表明全局标尺对识别关键动作至关重要。
- **高相关性诊断证据**：在关键动作对齐分析中，最短成功路径上的关键动作获得的未标准化边优势均值达 +0.7049，而普通非关键动作仅为 +0.2394，在 91.0% 的任务中关键动作优势显著更高；与后续任务成功率的相关性检验中，边中心优势的 Pearson 相关系数（+0.2531）达到节点中心优势（+0.0492）的 5.1 倍，更远超轨迹级优势（+0.0304）。
- **极佳的决策与计算效率**：G2PO 训练后的模型在测试中展现出更紧凑的决策路径，在 WebShop 和 ALFWorld 上的平均交互轮数均低于 GRPO 与 GiGPO，减少了冗余试错；且整个图构建与优势解算仅占用 0.4% 的训练耗时（单步仅需 1 秒 CPU 计算），无需任何额外神经网络参数。

## 亮点与洞察
- **将线性轨迹拓扑化升维为状态图**：摆脱了以往强化学习将多轮交互割裂为互不相干线性序列的狭隘视角，发现并利用了不同采样轨迹必经相同观测状态的内在拓扑联结。
- **全局标准化 TD 误差解决全局与局部信用失真**：通过将 1-step TD 误差置于全轨迹样本池中做全局 Z-Score 标准化，成功规避了局部组内归一化导致的“平庸状态微调与破局关键动作等权”的痛点。
- **几乎零额外开销的高性能免 Critic 框架**：不同于引入复杂价值网络或密集过程奖励模型（PRM）的方案，G2PO 仅通过内存轻量聚合环境状态文本即可实现密集单步反馈，非常利于工业级大规模并行分布式后训练。

## 局限与展望
- **依赖一定程度的状态重合度**：在连续高维或极其发散的开放环境（如观测包含动态浮动时间戳或高熵浮点坐标）中，若状态完全无法命中重合，图结构可能退化为孤立链表，需要引入更强健的状态哈希、规范化或表示层聚类。
- **目前主要在单一框架验证**：当前实现基于 verl-agent 框架开展验证，未来在更多异步分布式训练框架（如 Megatron-RL 或 OpenRLHF）以及树形搜索式采样（Tree Rollout）场景下的扩展表现仍待系统性评估。

## 相关工作与启发
- **vs GRPO [DeepSeekMath]**: GRPO 依赖单条轨迹的整体结果奖励在轨迹群内做归一化，分配给轨迹内所有时间步相同的优势，容易误罚成功路径中的好动作或误赏失败前的冗余动作；G2PO 细化到单步状态转移边，提供具备绝对方向指引的密集推进优势。
- **vs GiGPO**: GiGPO 虽引入了锚点状态的组内单步优势，但仍然依赖单次采样的末端回报评估状态值且局限于同状态动作的局部对比；G2PO 采用群均值消除状态方差，并通过边中心优势打通了全图范围内的全局比较。
- **vs GEPO**: GEPO 借助图中心度与任务相似度计算状态关键性但引入了 15%~35% 的额外计算开销；G2PO 以轻量状态聚类与一步时间差分替代了复杂的图拓扑遍历，仅引入 0.4% 的时间开销却在 ALFWorld 上以更少的采样数（N=8 vs 16）超越了 GEPO。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙重构智能体长程轨迹为状态转移图，创新性地提出跨轨迹群聚合价值与全局边中心优势。
- 实验充分度: ⭐⭐⭐⭐⭐ 在电商、具身、软件等三大权威复杂长程环境均取得显著优于前沿大模型与 RL 基线的成绩，理论证明与诊断分析详尽扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，图文对照生动，动机剖析深刻，数学推导与实验直觉高度自洽。
- 价值: ⭐⭐⭐⭐⭐ 显著改善免 Critic 智能体强化学习在长程稀疏奖励环境下的信用分配效率，具备极高工程实用性与启发意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] PhGPO: Pheromone-Guided Policy Optimization for Long-Horizon Tool Planning](phgpo_pheromone-guided_policy_optimization_for_long-horizon_tool_planning.md)
- [\[NeurIPS 2026\] Meta-Cognitive Memory Policy Optimization for Long-Horizon LLM Agents](meta_cognitive_memory_policy_optimization_for_long_horizon_llm_agents.md)
- [\[NeurIPS 2026\] Beyond Outcome Rewards: Step-Level Self-Distilled Policy Optimization for Deep Search Agents](https://papernotes.org/NeurIPS2026/llm_agent/beyond_outcome_rewards_step_level_self_distilled_policy_optimization_for_deep_se/)
- [\[NeurIPS 2026\] Memory-R2: Fair Credit Assignment for Long-Horizon Memory-Augmented LLM Agents](memory_r2_fair_credit_assignment_for_long_horizon_memory_augmented_llm_agen.md)
- [\[NeurIPS 2026\] AEM: Adaptive Entropy Modulation for Multi-Turn Agentic Reinforcement Learning](https://papernotes.org/NeurIPS2026/llm_agent/aem_adaptive_entropy_modulation_for_multi_turn_agentic_reinforcement_learning/)

</div>

<!-- RELATED:END -->
