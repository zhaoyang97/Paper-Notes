---
title: >-
  [论文解读] Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems
description: >-
  [NeurIPS 2026][LLM Agent][多智能体系统] 针对协同多智能体 LLM 系统在 GRPO 优化下因全局基准与异构智能体奖励分布失配导致的梯度范数爆炸问题，提出按智能体独立归一化优势的 Dr. MAS，并配套生命周期感知的统一 GPU 资源池，实现稳定且硬件高效的协同后训练。 大语言模型（LLM）通过任务…
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "多智能体系统"
  - "强化学习后训练"
  - "群组相对策略优化"
  - "优势归一化"
  - "梯度稳定性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Dr. MAS: Stable Reinforcement Learning for Multi-Agent LLM Systems

**会议**: NeurIPS 2026  
**arXiv**: [2602.08847](https://arxiv.org/abs/2602.08847)  
**代码**: [https://langfengq.github.io/DrMAS](https://langfengq.github.io/DrMAS)  
**领域**: LLM Agent  
**关键词**: 多智能体系统, 强化学习后训练, 群组相对策略优化, 优势归一化, 梯度稳定性  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems/](https://papernotes.org/NeurIPS2026/llm_agent/dr_mas_stable_reinforcement_learning_for_multi_agent_llm_systems/)  

## 一句话总结
针对协同多智能体 LLM 系统在 GRPO 优化下因全局基准与异构智能体奖励分布失配导致的梯度范数爆炸问题，提出按智能体独立归一化优势的 Dr. MAS，并配套生命周期感知的统一 GPU 资源池，实现稳定且硬件高效的协同后训练。

## 研究背景与动机
大语言模型（LLM）通过任务分工与多角色协同组装成多智能体系统（MAS），在长程数学推导、深层信息检索、具身软件开发等复杂任务中展现出显著优势。为了进一步激发多智能体的推理与工具调用能力，基于可验证奖励的强化学习（RLVR）成为后训练的关键途径。然而，现有的 LLM 强化学习后训练主要围绕单智能体演化，将免 Critic 的群组相对策略优化（如 GRPO）直接迁移至多智能体系统时，训练过程极易出现严重的梯度抖动甚至梯度爆炸（NaN），导致策略退化或拒绝调用特定子智能体。

这种不稳定的深层矛盾源于多智能体角色的异构性与全局优势归一化之间的内在失配。在典型的多智能体流水线中，各智能体承担截然不同的子任务（如高层检验规划 vs. 底层工具调用/解答生成），其被激活的步数频率、所处的上下文分布完全不同，对应的动作奖励分布往往存在显著偏移与离散度差异。经典 GRPO 仅在轨迹层面计算全局均值和标准差来归一化所有步骤的优势，使得某些长期处于高分或低分区域的智能体承受持续的估计偏差，导致单智能体梯度的二阶矩被方差比率与均值偏移项成倍放大。在系统底层，现有主流框架（如 veRL、OpenRLHF）主要面向单一 Actor 架构设计，若为每个子智能体静态划分独立的 GPU 集群，会造成巨大的显存浪费和通信空转。

本文的切入角度是：从数学上解构多智能体场景下 GRPO 梯度二阶矩的膨胀项，消除诱发不稳定的分布失配源，并从系统层重构异构多智能体的动态调度。**核心 idea：在算法层采用按智能体激活步单独统计奖励均值与标准差的智能体级别优势归一化（Agent-Wise Baseline），消除梯度膨胀项；在系统层基于统一 GPU 资源池与生命周期感知的模型卸载/挂载机制，实现异构多智能体的高效协同训练。**

## 方法详解

### 整体框架
Dr. MAS 提供了一套兼顾算法数学保证与分布式系统调度的多智能体强化学习完整闭环。整体流程划分为：任务轨迹生成（Orchestration Rollout）、按激活步骤构建子集并计算智能体专属优势（Agent-Wise Advantage Normalization）、按物理 Worker Group 拆分微批次并进行策略更新（Per-Worker-Group Optimization）。

整个系统支持逻辑智能体与物理模型之间的灵活映射（参数共享或非共享独立模型），并通过统一 GPU 资源池对推理和训练后端执行动态调度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务指令输入 x ~ p(X)"] --> B["多智能体编排采样<br/>组采样 N 条轨迹，记录激活步骤与角色"]
    B --> C["智能体级优势归一化<br/>构建子集 Y_k，基于各智能体专属统计量计算 A_agent"]
    C --> D["工作组批次派发<br/>按模型 ID 分组切分微批次 B_wg"]
    D --> E["生命周期感知调度<br/>共享 GPU 资源池动态 offload/resume 显存与权重"]
    E --> F["策略更新与梯度回传<br/>各智能体模型独立裁剪优化"]
```

### 关键设计

**1. 智能体级优势归一化：消除多智能体异构分布导致的梯度范数爆炸**

经典 GRPO 对整组 $N$ 条轨迹计算全局均值 $\mu$ 和方差 $\sigma^2$：$A_{\text{global}}^i = (R^i - \mu) / \sigma$。在多智能体系统交互中，智能体 $k$ 仅在特定时间步被激活（记其激活步骤的动作全集为 $\mathcal{Y}_k = \{a_t^i \mid k_t^i = k\}$）。论文理论推导证明，在未裁剪梯度下，智能体 $k$ 的梯度二阶矩满足：
$$\mathbb{E}_{\bm{a}_t^i \sim \mathcal{Y}_k}\big[\|\tilde{g}_k^{\mathrm{global}}\|^2\big] = \mathbb{E}_{\bm{a}_t^i \sim \mathcal{Y}_k}\big[\|z_{i,t}^{(k)}\|^2\big] \cdot \frac{\sigma_k^2 + (\mu_k - \mu)^2}{\sigma^2} + \Delta_k$$
其中放大因子 $\frac{\sigma_k^2 + (\mu_k - \mu)^2}{\sigma^2}$ 是导致梯度范数激增的根本原因。当智能体 $k$ 的局部均值 $\mu_k$ 偏离全局均值 $\mu$，或者其局部方差 $\sigma_k^2$ 远大于全局方差 $\sigma^2$ 时，梯度二阶矩线性发散。Dr. MAS 提出用智能体内部统计量进行归一化：
$$A_{\text{agent}}^{i,k} = \frac{R^i - \mu_k}{\sigma_k + \varepsilon}, \quad \mu_k = \frac{1}{|\mathcal{Y}_k|} \sum_{\bm{a}_t^i \in \mathcal{Y}_k} R^i, \quad \sigma_k^2 = \frac{1}{|\mathcal{Y}_k|} \sum_{\bm{a}_t^i \in \mathcal{Y}_k} (R^i - \mu_k)^2$$
这种按激活步动作加权的设计确保了 $(\sigma_k^2 + (\mu_k - \mu_k)^2)/\sigma_k^2 = 1$，直接消除主导膨胀项，将梯度的二阶矩严格约束在智能体自身的得分函数方差水平，彻底根除了训练过程中的梯度尖峰。

**2. 灵活逻辑-物理模型映射：解耦多角色拓扑与计算实体**

在复杂协作系统中，不同角色既可以共享同一骨干 LLM 的不同提示词，也可以分别运行异构参数量的专用模型。Dr. MAS 设计了清晰的映射逻辑：定义映射表 `wg_to_agents_mapping` 与反向派发表 `agent_to_wg_mapping`。在参数共享配置下，多个逻辑角色映射到同一个 Worker Group 进行联合训练与权重复用；在非共享模式下，各角色映射到独立 Worker Group，支持为不同智能体单独配置专属超参数（例如学习率 `actor.optim.lr`、裁剪范围等），并在轨迹收集后通过数据分流将样本按所属 `wg_id` 精确路由至对应训练器。

**3. 生命周期感知的统一 GPU 资源池调度：多异构 Actor 高效共存**

针对多模型协同训练中 GPU 显存受限的瓶颈，Dr. MAS 抛弃了静态“一智能体一独立 GPU 集群”的低效模式，采用基于 Ray Placement Groups 的统一 GPU 资源池，结合 SGLang 推理引擎。系统为每个 Actor 后端封装 `resume()` 与 `offload()` 接口：在编排交互中，非活跃模型的显存占用与 KV Cache 及时换出或释放，仅为当前活跃的智能体动态分配显存与计算资源；在策略优化阶段，各个 Worker Group 依序执行微批次梯度更新。这种分时复用机制使得在单张或单节点 GPU 上同时协同训练多个中大模型成为可能。

### 一个完整示例
以三智能体多轮检索问答（Verifier、Search、Answer）为例：
1. **任务下发与编排**：针对复杂多跳问题，Top-level Verifier 判断当前证据不足，调用 Search 智能体发起检索，经 2 轮迭代后 Verifier 判断证据完备，转交 Answer 智能体生成最终答案。每条轨迹记录每一步的执行智能体索引 $k_t^i \in \{1, 2, 3\}$。
2. **统计量拆分**：在 5 条并行轨迹（Group Size = 5）中，Search 智能体仅在部分交互中被调用 6 次，其对应轨迹的奖励多为检索成败的极端值；而 Answer 智能体每条轨迹必定被调用 1 次，奖励均值偏高。系统分别统计三者的 $(\mu_1, \sigma_1)$、$(\mu_2, \sigma_2)$、$(\mu_3, \sigma_3)$。
3. **优势计算与更新**：若轨迹 1 最终成功（$R^1 = 1$），Answer 智能体计算得到标准化优势 $(1 - \mu_3)/\sigma_3$，而 Search 智能体在第 1 步的动作则以 $(1 - \mu_2)/\sigma_2$ 归一化。即使 Search 的局部方差极小或局部均值偏低，也不会将异常大梯度传导给 Answer 或 Verifier，随后各自样本分流至各自模型执行安全 PPO-clip 更新。

### 损失函数 / 训练策略
每个 Worker Group $g$ 基于收集的样本子集 $\mathcal{B}_g$ 执行裁剪替代目标优化：
$$\mathcal{J}_k(\theta_k) = \mathbb{E}\left[\frac{1}{|\mathcal{Y}_k|} \sum_{\bm{a}_t^i \in \mathcal{Y}_k} \min\left(\rho_{\theta_k}(\bm{a}_t^i) A_{\text{agent}}^{i,k}, \, \text{clip}\big(\rho_{\theta_k}(\bm{a}_t^i), 1 \pm \epsilon\big) A_{\text{agent}}^{i,k}\right)\right]$$
其中重要性采样比率 $\rho_{\theta_k}(\bm{a}_t^i) = \frac{\pi_{\theta_k}(\bm{a}_t^i \mid \bm{s}_t^i)}{\pi_{\theta_k^{\text{old}}}(\bm{a}_t^i \mid \bm{s}_t^i)}$，可选加入 KL 散度惩罚约束策略漂移。数学任务中采用两智能体循环（最多 2 轮循环，学习率 $1 \times 10^{-6}$，组大小 8）；多轮检索任务采用三智能体层级架构（最多 4 轮交互，组大小 5）。

## 实验关键数据

### 主实验
论文在多智能体数学推理（Qwen3-4B / 8B）与多智能体多轮检索（Qwen2.5-3B / 7B）两类核心工作流上展开全面评测。

在数学推理任务中（AIME'24、AIME'25、AMC'23、MATH500、Minerva、OlympiadBench，下表展示 6 项测试集的综合平均性能）：

| 骨干模型 | 训练配置 | 算法 | avg@16 | pass@16 | 提升说明 (vs. GRPO) |
|---|---|---|---|---|---|
| Qwen3-4B | Single-Agent | GRPO | 55.9 | 70.9 | 单智能体基线 |
| Qwen3-4B | Multi-Agent 共享权重 | GRPO | 56.8 | 70.7 | 共享基线，存在长程不稳定性 |
| Qwen3-4B | Multi-Agent 共享权重 | **Dr. MAS** | **59.0** | **73.2** | avg@16 +2.2, pass@16 +2.6 |
| Qwen3-4B | Multi-Agent 独立权重 | GRPO | 57.5 | 74.4 | 独立参数基线 |
| Qwen3-4B | Multi-Agent 独立权重 | **Dr. MAS** | **61.1** | **77.7** | avg@16 +3.6, pass@16 +3.3 |
| Qwen3-8B | Multi-Agent 共享权重 | GRPO | 57.8 | 72.1 | 共享基线 |
| Qwen3-8B | Multi-Agent 共享权重 | **Dr. MAS** | **62.3** | **77.6** | avg@16 +4.5, pass@16 +5.5 |
| Qwen3-8B | Multi-Agent 独立权重 | GRPO | 58.1 | 72.2 | 独立参数基线 |
| Qwen3-8B | Multi-Agent 独立权重 | **Dr. MAS** | **60.7** | **74.2** | avg@16 +2.6, pass@16 +2.0 |

在多轮检索问答任务中（NQ、TriviaQA、PopQA、HotpotQA、2Wiki、MuSiQue、Bamboogle，下表展示 7 个数据集在 Qwen2.5-7B 下的表现）：

| 评测数据集 | 单智能体 GRPO (avg/pass) | 多智能体独立 GRPO (avg/pass) | 多智能体独立 **Dr. MAS** (avg/pass) | 提升幅度 (Δ avg / Δ pass) |
|---|---|---|---|---|
| NQ | 46.4 / 57.6 | 27.1 / 39.0 | **47.7** / **59.5** | +20.6 / +20.5 |
| TriviaQA | 63.1 / 72.4 | 53.1 / 64.4 | **63.4** / **72.7** | +10.3 / +8.3 |
| PopQA | 47.2 / 53.6 | 20.7 / 27.9 | **46.7** / **57.8** | +26.0 / +29.9 |
| HotpotQA | 43.0 / 55.1 | 24.4 / 36.2 | **44.0** / **57.5** | +19.6 / +21.3 |
| 2Wiki | 40.6 / 61.6 | 30.3 / 51.2 | **45.4** / **68.1** | +15.1 / +16.9 |
| MuSiQue | 17.8 / 34.6 | 8.3 / 18.1 | **19.4** / **34.9** | +11.1 / +16.8 |
| Bamboogle | 36.7 / 54.4 | 31.9 / 46.4 | **39.8** / **57.6** | +7.9 / +11.2 |
| **检索总平均** | 42.1 / 55.6 | 28.0 / 40.5 | **43.8** / **58.3** | **+15.8 / +17.8** |

### 消融实验
针对优势归一化中的统计量配置，在多轮检索任务（Qwen2.5-7B，非共享模式）下进行消融验证：

| 归一化配置 | 均值基准 | 方差基准 | avg@16 | pass@16 | 结论与分析 |
|---|---|---|---|---|---|
| 全局基线 $(\mu, \sigma)$ | 全局 $\mu$ | 全局 $\sigma$ | 28.0 | 40.5 | 经典 GRPO：梯度频繁暴增，搜索智能体失效崩溃 |
| 仅智能体均值 $(\mu_k, \sigma)$ | 局部 $\mu_k$ | 全局 $\sigma$ | 39.1 | 53.5 | 校准均值偏移，性能大幅回升 (+11.1 avg / +13.0 pass) |
| 仅智能体方差 $(\mu, \sigma_k)$ | 全局 $\mu$ | 局部 $\sigma_k$ | 42.9 | 57.6 | 校准方差尺度带来更大收益 (+14.9 avg / +17.1 pass) |
| **完全智能体归一化 $(\mu_k, \sigma_k)$** | 局部 $\mu_k$ | 局部 $\sigma_k$ | **43.8** | **58.3** | **Dr. MAS**：完全消除膨胀项，取得最优性能 (+15.8 / +17.8) |

### 关键发现
- **梯度爆炸导致策略病态塌陷**：在使用原生 GRPO 训练 Qwen2.5-7B 非共享检索系统时，Search 智能体的梯度范数直接击穿 80 并出现 NaN，导致系统为了规避极端梯度而学会“彻底不调用搜索智能体”，使得整体表现（28.0）大幅落后于单智能体基线（42.1）；Dr. MAS 将梯度范数平抑在平稳区间，恢复协同探索能力并反超单智能体达到 43.8。
- **异构分配显著降低部署成本**：在分层检索系统中，将 Top-level Verifier 配置为高能力 Qwen2.5-7B，而底层执行的 Search 和 Answer 替换为轻量级 Llama-3.2-3B-Instruct，不仅保持了与全 7B 系统相当的准确率，还使得端到端响应延迟降低 31.6%，总 API 推理开销降低 41.8%。
- **方差比率对稳定性的影响更剧烈**：消融实验显示，仅校准方差 $(\mu, \sigma_k)$ 获得的收益（+14.9%）明显高于仅校准均值 $(\mu_k, \sigma)$（+11.1%），说明各智能体因调用频率悬殊而产生的收益离散度不均，是诱发梯度失稳的主要矛盾。

## 亮点与洞察
- 严密的数学证明与直观的工程解法：论文精确拆解了多智能体 GRPO 梯度二阶矩中的主导膨胀项，用简洁的智能体级统计量替换全局统计量，无需引入复杂的价值网络或启发式规则即消除了梯度尖峰。
- 系统架构突破单 Actor 局限：设计了支持模型生命周期感知的统一 GPU 资源池，实现了共享与非共享异构多模型在单套分布式管线内的动态显存管理与高效协同更新。
- 异构模型角色协同的落地范式：证明了分层架构中仅需对高层决策智能体配置强模型、底层子任务采用轻量模型的非对称组合可行性，为工业级 Agent 系统的降本增效提供了可靠的强化学习训练支撑。

## 局限与展望
- 信用分配机制仍有待深入：Dr. MAS 目前仍然基于整条轨迹的最终标量奖励在各智能体内部归一化，尚未解决细粒度的步骤级（Step-level）或交互级（Turn-level）信用分配难题。
- 拓扑与模型家族的泛化性：现有验证集中于两智能体循环与三智能体分层拓扑，未来需进一步推广至大规模去中心化网状协作系统以及 70B+ 级别基座模型上。

## 相关工作与启发
- **vs GRPO / Dr. GRPO**: 经典 GRPO 及其单智能体演进方案均默认单轨迹由单一决策主体生成，采用全局群组均值与方差；Dr. MAS 揭示了多智能体异构分布导致的梯度膨胀机理，推广至智能体专属优势归一化。
- **vs veRL / AReaL**: 现有通用分布式 RL 框架重度绑定单一 LLM Actor 假设，难以直接支撑异构多模型的混部与分角色优化；Dr. MAS 建立了逻辑智能体到物理 Worker Group 的解耦调度体系。
- **vs MARSHAL / SPIRAL**: 现有自博弈多智能体方法多局限于两智能体对称博弈；Dr. MAS 专注于通用协同型任务，并在分层多智能体与异构模型分配上展现出极高的稳定性与泛化性。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次从理论上揭示了多智能体强化学习中群组相对优化的梯度膨胀根源，并给出了简洁优雅的智能体级闭式解法。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖数学推理与多轮多跳检索两大核心领域，在共享/非共享、同构/异构多模型设定下均有详实的对比、消融与动态轨迹监测。
- 写作质量: ⭐⭐⭐⭐⭐ 数学证明严密自洽，系统架构与算法伪代码清晰完整，图表信息量极其丰富。
- 价值: ⭐⭐⭐⭐⭐ 为开源社区从单智能体 RLVR 迈向复杂多智能体协同后训练提供了至关重要的理论与基础设施支撑。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Stronger-MAS: Multi-Agent Reinforcement Learning for Collaborative LLMs](https://papernotes.org/ICLR2026/llm_agent/stronger-mas_multi-agent_reinforcement_learning_for_collaborative_llms/)
- [\[NeurIPS 2026\] UMAS: 面向多智能体系统级的不确定性量化 (System-Level Uncertainty Quantification for Multi-Agent LLM Systems)](https://papernotes.org/NeurIPS2026/llm_agent/umas_system_level_uncertainty_quantification_for_multi_agent_systems/)
- [\[NeurIPS 2026\] Recursive Multi-Agent Systems](recursive_multi_agent_systems.md)
- [\[NeurIPS 2026\] UMAS: System-Level Uncertainty Quantification for Multi-Agent LLM Systems](https://papernotes.org/NeurIPS2026/llm_agent/umas_system-level_uncertainty_quantification_for_multi_agent_llm_systems/)
- [\[NeurIPS 2026\] Reinforcement World Model Learning for LLM-based Agents](reinforcement_world_model_learning_for_llm-based_agents.md)

</div>

<!-- RELATED:END -->
