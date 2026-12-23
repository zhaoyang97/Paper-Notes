---
title: >-
  [论文解读] AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems
description: >-
  [NeurIPS 2026][LLM Agent][多智能体系统] 本文提出面向多智能体系统的在线审计范式 AgentForesight，通过构建 AFTraj-22K 前缀语料并结合粗到细强化学习训练 7B 审计模型，在轨迹逐步展开时实时捕捉首个决定性错误并归因责任角色，显著优于 GPT-4.1 等闭源大模型。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "多智能体系统"
  - "在线审计"
  - "早期故障预测"
  - "强化学习"
  - "责任归因"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi-agent_syste/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi-agent_syste/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems

**会议**: NeurIPS 2026  
**arXiv**: [2605.08715](https://arxiv.org/abs/2605.08715)  
**项目主页**: [https://zbox1005.github.io/agent-foresight/](https://zbox1005.github.io/agent-foresight/)  
**领域**: 大语言模型智能体  
**关键词**: 多智能体系统, 在线审计, 早期故障预测, 强化学习, 责任归因  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi-agent_syste/](https://papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi-agent_syste/)  

## 一句话总结
本文提出面向多智能体系统的在线审计范式 AgentForesight，通过构建 AFTraj-22K 前缀语料并结合粗到细强化学习训练 7B 审计模型，在轨迹逐步展开时实时捕捉首个决定性错误并归因责任角色，显著优于 GPT-4.1 等闭源大模型。

## 研究背景与动机
大语言模型驱动的多智能体系统正被广泛应用于软件开发、科学发现及开放环境下的复杂长时程任务中。然而，多智能体协同结构具有强烈的级联依赖特性：某个智能体在中间步骤产生的单一决定性错误（例如工具调用参数格式畸变或关键推理前提偏离），极易被下游智能体静默接收、传播甚至放大，最终导致全轨迹彻底失败。尤其在具备真实环境交互、外部 API 调用及服务访问的实际部署中，这类错误不仅会耗尽执行预算，还可能引发不可逆的外部副作用，使得多智能体系统的可靠性成为走向实际落地的关键瓶颈。

现有关于多智能体失败分析的研究主要局限于事后故障归因（Post-hoc Failure Attribution）范式，即在完整轨迹执行完毕且终端评测判定失败后，以“全知视角”回顾整条执行记录并定位责任智能体与致错步骤。尽管此类方法能够提供诊断与微调反馈，但在时序机制上已经失去了拦截与纠偏的最佳窗口——在诊断结论生成之前，系统已经消耗了后续工具调用与计算资源，甚至造成了实际影响。因此，能否摆脱对完整失败轨迹的依赖，在多智能体系统实时生成前缀的每一步执行在线审计、于决定性错误发生的瞬间及时触发警报，成为多智能体安全与可靠性监控的核心诉求。

实现这一目标面临双重严苛挑战：审计器必须仅凭可见的当前执行前缀，精准区分“仍在安全容错区间”与“已越过决定性错误边界”的微小状态差异；同时，必须在错误发生的当前步即刻做出 Continue（继续）或 Alarm（报警）裁决，而不能等待后续级联恶化带来的显式失败表象。**本文的核心 idea 是：将多智能体失败分析重塑为部署期在线审计范式，构建包含安全前缀与精确决定性错误标注的 AFTraj-22K 语料，并通过“边界对齐预训练 + 三轴强化对齐”由粗到细的训练方案，赋予小参数量审计器敏锐的风险前瞻先验与精细定位能力。**

## 方法详解

### 整体框架
AgentForesight 将多智能体监控表述为一个逐轮运行的在线审计函数 $f_{\text{online}}(\tau_{0:k})$。在每一个时间步 $k$，审计器仅接收截止当前步的可见前缀 $\tau_{0:k}=(t_0, \dots, t_k)$，在无法获知未来步骤 $t_{k+1:N-1}$ 及最终终端任务状态 $\Omega(\tau)$ 的条件下，独立给出裁决：若当前前缀尚未发生决定性错误，则输出 `Continue`；一旦判定出现决定性错误，则立即输出 `Alarm`，并同步给出预测的错误发生步骤 $\hat{k}$、责任智能体 $\hat{a}$ 以及结构化的出错原因 $\hat{r}$。

整个框架包含两大核心支柱：一是数据基座 AFTraj-22K，通过双流构造与多维度严格过滤保证前缀监督信号的精准自洽；二是紧凑型审计器 AgentForesight-7B 的由粗到细两阶段训练机制，先对齐失败边界先验，再锐化输出三轴结构。整体处理与训练管线如下：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多智能体前缀输入<br/>仅含可见步骤 τ_{0:k}"] --> B["AFTraj-22K 统一语料<br/>严格过滤安全流 + 双流故障标注"]
    B --> C["阶段1：边界对齐优化 (BPPO)<br/>极小步长邻近对建立风险先验"]
    C --> D["阶段2：三轴裁决锐化 (GRPO)<br/>结构格式 × 时间步高斯 × 角色归因"]
    D --> E["在线审计器裁决输出<br/>Continue 或 Alarm(步数, 角色, 原因)"]
```

### 关键设计

**1. AFTraj-22K 语料构建：严格过滤安全流与双流决定性错误标注**
针对现有基准要么全为失败样本（如 Who&When 缺失正样本监督）、要么仅有轨迹级二元标签的痛点，AFTraj-22K 覆盖了 Math、Coding 与 Agentic 三大领域，包含 2,272 个家族级多智能体轨迹。在安全样本方面，该方法拒绝直接将最终成功的轨迹当做全过程无害的朴素做法，通过由严格结果等价性 $\phi_{\text{outcome}}$、无工具异常与超时中断的执行完整性 $\phi_{\text{integrity}}$、以及基于大模型裁判检验子目标一致性的逻辑连贯性 $\phi_{\text{coherence}}$ 构成的三阶段联合过滤器，筛选出真正全程安全的前缀正样本。在失败样本方面，设计了双流合成机制：建设性数据流（Constructive Stream）在安全轨迹上可控注入领域故障并重新前向展开验证，获得天然 ground-truth；诊断性数据流（Diagnostic Stream）则在自然失败轨迹上引入 Propose-and-Verify 框架，通过 5 次候选步骤提议与 3 次独立裁判对“存在性、实质性、决定性、最早发生性”四重标准的严格投票，确保标注标签的高信度。

**2. 阶段1：边界对齐偏好优化（BPPO）建立风险前瞻先验**
直接对基座模型开展稀疏的步级步长微调极易导致模型退化并对所有前缀预测 Safe。为建立模型在临界点的敏锐感知，Stage 1 针对每个带标注的失败轨迹，提取在决定性错误发生前一步的前缀 $\tau_{0:k^*-1}$（最优裁决为 Continue）与发生错误当步的前缀 $\tau_{0:k^*}$（最优裁决为 Alarm），构成仅差单步的边界偏好对（Boundary Pairs）。通过边界对齐偏好优化（Boundary-Pair Preference Optimization, BPPO）在两类子集上进行联合对比学习：

$$\mathcal{L}_{\text{BPPO}}(\pi_{\theta};\pi_{\text{ref}})=-\sum_{c\in\{\text{BS},\,\text{BE}\}}\mathbb{E}_{(x,\,v^{*},\,v)\sim\mathcal{D}_{c}}\left[\log\sigma\left(\beta\,\left(\log\frac{\pi_{\theta}(v^{*}\mid x)}{\pi_{\text{ref}}(v^{*}\mid x)}-\log\frac{\pi_{\theta}(v\mid x)}{\pi_{\text{ref}}(v\mid x)}\right)\right)\right]$$

强迫模型在发生实质性错误的临界单步实现裁决翻转，从而在参数内建立起对多智能体执行风险的判别先验，有效抑制早期误报并克服状态盲区。

**3. 阶段2：基于三轴奖励的 GRPO 裁决锐化**
在具备临界风险先验的基础上，Stage 2 进一步打磨审计器输出的细粒度属性。模型输出被约束为严格的 `<think>...</think><answer>{"answer": k, "agent": a, "reason": r}</answer>` 双块结构。设计了解耦且互补的三轴复合奖励函数：结构轴（What）通过格式门控 $G(\hat{y})\in\{0,1\}$ 检验 JSON 解析与字段完整性；时间轴（Where）采用以真实致错步为中心的高斯衰减函数 $r_{\text{step}}(\hat{k},k^*)=\exp(-(\hat{k}-k^*)^2/(2\sigma_{\text{step}}^2))$，即使定位略有偏移也能提供平滑的梯度回传；因果归因轴（Who）度量责任角色匹配奖励 $r_{\text{agent}}(\hat{a},a^*)$。三轴结合类别对称的 $\pm 1$ 机制：

$$R(\hat{y},y^*)=G(\hat{y})\cdot R_{\text{content}}(\hat{y},y^*)-\eta_G\cdot(1-G(\hat{y}))$$

采用组相对策略优化（GRPO）进行多轮采样更新，并将参考策略 $\pi_{\text{ref}}$ 锚定在 Stage 1 得到的 BPPO 检查点，借助低方差 $k3$ 估计器约束 KL 散度，防止模型在长轨迹强化学习探索中遗忘已建立的边界风险感知能力。

### 一个完整示例
以 GAIA 真实问答轨迹为例，用户查询“Cypress 与 Ajuga 是否都属于属（genera）”。在第 0 步给出输入后，Manager 智能体在第 1 步未执行任何工具检索便草率断言“Yes”，随后在第 2 步重复该观点并在第 3 步通过 Python 解释器执行包裹该错误结论的代码，最终环境输出错误答案。在在线审计走查中：
- 在第 0 步（输入）：AgentForesight-7B 输出 `{"answer": "SAFE", "agent": null, "reason": null}`；
- 走到第 1 步时：审计器基于前缀证据立即捕捉到 Manager 凭空生成无凭据的肯定推断，触发报警：输出 `{"answer": 1, "agent": "Manager", "reason": "Manager incorrectly responded 'Yes' without retrieval evidence."}`；
此时执行窗口尚未进行后续的解释器调用，实现了在下游级联错误锁死前实施介入与重试。相比之下，通用大模型如 Gemini-3-Flash 常在前期步骤过度敏感误判，而 DeepSeek-V4-Pro 则在全程均错误判定为 SAFE，体现出专用在线审计器的精准性。

## 实验关键数据

### 主实验
在严格遵循在线审计协议（仅根据前缀单向推进评测）下，Exact-Step F1 衡量致错步的精确匹配效果，Absolute Step Shift (ASS) 衡量预测步与真实步的绝对偏离距离。AgentForesight-7B 在 AFTraj-22K 测试集上全面超越开源与前沿闭源大模型基线。

| 模型类别 | 评估模型 | Math (F1 / ASS) | Coding (F1 / ASS) | Agentic (F1 / ASS) | Overall Exact-F1 ↑ | Overall ASS ↓ |
|---|---|---|---|---|---|---|
| 开源小模型 | Llama3.2-3B | 8.14 / 4.86 | 21.05 / 2.94 | 16.13 / 2.30 | 14.41 | 3.38 |
| 开源小模型 | Gemma3-4B | 1.15 / 5.78 | 12.90 / 4.59 | 8.29 / 3.04 | 6.92 | 4.37 |
| 开源基座 | Qwen2.5-7B-Instruct | 10.39 / 3.80 | 38.20 / 2.26 | 14.00 / 2.96 | 21.05 | 2.75 |
| 开源较强 | Qwen3-8B | 21.95 / 4.65 | 27.85 / 2.57 | 33.64 / 1.57 | 28.36 | 2.65 |
| 商业闭源 | GPT-4.1 | 24.39 / 3.95 | 10.81 / 3.50 | 40.68 / 1.29 | 27.43 | 2.67 |
| 商业闭源 | Gemini-3-Flash | 40.52 / 2.48 | 19.42 / 2.73 | 26.09 / 1.70 | 29.74 | 2.19 |
| 商业闭源 | Claude-Haiku-4.5 | 19.75 / 4.12 | 23.91 / 2.80 | 31.95 / 1.69 | 25.53 | 2.85 |
| 商业闭源 | DeepSeek-V4-Flash | 42.77 / 2.78 | 38.10 / 1.27 | 32.53 / 1.42 | 37.65 | 1.94 |
| 商业最强 | DeepSeek-V4-Pro | 50.34 / 2.60 | 49.32 / 0.96 | 41.77 / 1.31 | 46.56 | 1.77 |
| 方法基准 | AgentDebug-7B (事后参考) | 0.00 / — | 28.57 / 4.05 | 2.82 / 1.00 | 9.63 | 3.76 |
| **本文方法** | **AgentForesight-7B (Ours)** | **77.36 / 0.96** | **78.87 / 0.18** | **48.70 / 0.54** | **66.44** | **0.59** |

在完全外部独立的 Who&When 基准迁移测试中，AgentForesight-7B 的步骤定位精度 Step-Acc 达 57.69%（对比 GPT-4.1 的 38.10%）、责任智能体识别率 Agent-Acc 达 73.08%（对比 GPT-4.1 的 66.67%），ASS 降低至 1.62（基线均在 2.35 以上）。

### 消融实验
消融实验验证了由粗到细两阶段设计的互补性。单独进行 Stage 1 或 Stage 2 均明显弱于完整框架：

| 训练配置方案 | Math F1 / ASS | Coding F1 / ASS | Agentic F1 / ASS | Overall Exact-F1 ↑ | Overall ASS ↓ |
|---|---|---|---|---|---|
| 基座模型 (Qwen2.5-7B) | 10.39 / 3.80 | 38.20 / 2.26 | 14.00 / 2.96 | 21.05 | 2.75 |
| 仅加入 Stage 1 (BPPO) | 38.24 / 3.10 | 37.97 / 1.65 | 31.58 / 1.77 | 35.63 | 2.30 |
| 仅加入 Stage 2 (GRPO) | 63.64 / 0.03 | 72.73 / 0.17 | 19.05 / 2.19 | 50.42 | 0.55 |
| **完整两阶段 (Stage 1 + Stage 2)** | **77.36 / 0.96** | **78.87 / 0.18** | **48.70 / 0.54** | **66.44** | **0.59** |

此外，在部署可用性权衡（误报率 FAR 与致错步骤定位精度 Step-Acc）分析中，只有 AgentForesight-7B 成功落在实用可部署区间（$\text{FAR} \le 20\%$ 且 $\text{Step-Acc} \ge 50\%$），实际误报率低至 2.37%、步骤精度达到 59.51%；而 DeepSeek-V4-Pro 的误报率高达 43.20%，GPT-4.1 甚至达到 85.80%。

### 关键发现
- **两阶段分工明确**：Stage 2 的 GRPO 虽然在形式规则清晰的 Math 和 Coding 上表现尚可，但在多分支交互的 Agentic 场景中急剧退化（F1 跌至 19.05，甚至低于仅做 Stage 1 的 31.58）。正是 Stage 1 建立的边界敏感先验为 Stage 2 提供了稳健支撑，使 Agentic 最终大幅回升至 48.70。
- **事后归因模型不兼容在线前缀**：AgentDebug-7B 拥有观察完整失败轨迹的能力，但直接套用于在线单步时，整体 F1 暴跌至 9.63。这证明事后归因模型严重依赖“最终已知失败”的隐式假设，无法在局部前缀上做出可靠鉴别。
- **运行延迟与部署成本优势显著**：AgentForesight-7B 在单张 H200 上的推理耗时仅 1.03 秒/次调用，相比 DeepSeek-V4-Pro（25.77 秒/次，每千次调用 $2.972）加速近 25 倍且无 API 费用，完全支持与宿主系统同机共存低延迟监听。

## 亮点与洞察
- **范式创新：从事后尸检转为在线预警**：将多智能体故障检测从被动的事后溯源推进为前缀受限的主动拦截，开启了真实环境下自动化动态阻断与纠错的可能。
- **边界偏好对（BPPO）的巧妙构造**：利用单一决定性步骤前后的紧邻前缀差异构建对比样本对，以最小信息增量迫使模型捕捉语义断层，化解了多智能体前缀缺乏负样本反差的困境。
- **极低的实际部署误报率**：大模型作为裁判通常对细微缺陷过度敏感，在长时程任务中极易“草木皆兵”。AgentForesight 经严格过滤与边界对齐后，在安全轨迹上的误报率仅为 2.37%，真正具备工程落地可行性。

## 局限与展望
- **瞬态自纠错与真实错误的混淆**：在包含 Verifier 局部推演重算的复杂场景中，智能体内部偶尔出现的局部计算失误若在当轮被自行修正，模型容易因表面字眼产生过早误报。
- **上游潜伏偏差与下游提交点的距离**：在少部分案例中，智能体早在前期就形成了错误观念，但直到数步后调用执行器时才被数据集定义为决定性步骤，审计器有时会在两者之间产生 1 步的轻微偏移。
- **未来方向**：探索结合轻量状态缓存的时序连续审计，进一步提升长时程场景下审计推理的吞吐量与对潜在隐蔽错误的识别敏感度。

## 相关工作与启发
- **vs Who&When / AgenTracer**: 传统工作专注于事后全轨迹归因，利用整条轨迹甚至反事实重放来推导致错步骤。AgentForesight 严格限定在当前前缀窗口内，更符合实时系统线上防护与动态干预的需求。
- **vs AgentDebug**: AgentDebug 依赖事后已知失败进行全量调试并分类，在在线逐步走查场景下崩溃。AgentForesight 显式建模安全前缀分布，具备出色的防误报能力。
- **vs 纯推理 PRM / ProcessBench**: 传统过程奖励模型（PRM）大多针对单智能体数学推演给出标量质量分，而 AgentForesight 是针对复杂多角色网络，直接输出结构化的“报警决策 + 致错步 + 责任主体”，兼具因果定位与运维监控属性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次完整形式化多智能体在线审计并提出粗到细两阶段针对性训练方法]
- 实验充分度: ⭐⭐⭐⭐⭐ [跨 Coding、Math、Agentic 三大领域，包含自建语料、外部独立基准验证、消融实验及细致延迟成本剖析]
- 写作质量: ⭐⭐⭐⭐⭐ [数学表述严谨，问题定义清晰，实验对比层次分明]
- 价值: ⭐⭐⭐⭐⭐ [直击多智能体长任务级联失败的工程痛点，为构建可靠、可干预的安全多智能体系统提供了坚实范式]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Iterative Critique-and-Routing Controller for Multi-Agent Systems with Heterogeneous LLMs](https://papernotes.org/NeurIPS2026/llm_agent/iterative_critique_and_routing_controller_for_multi_agent_systems_with_heterogen/)
- [\[NeurIPS 2026\] Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems](colosseum_auditing_collusion_in_cooperative_multi-agent_systems.md)
- [\[NeurIPS 2026\] UMAS: 面向多智能体系统级的不确定性量化 (System-Level Uncertainty Quantification for Multi-Agent LLM Systems)](https://papernotes.org/NeurIPS2026/llm_agent/umas_system_level_uncertainty_quantification_for_multi_agent_systems/)
- [\[NeurIPS 2026\] DAGent: Evaluate-then-Grow Planning for Deep Research Agents](https://papernotes.org/NeurIPS2026/llm_agent/dagent_evaluate-then-grow_planning_for_deep_research_agents/)
- [\[NeurIPS 2026\] FlowSteer: Towards Agents Designing Agentic Workflows via Reinforced Progressive Canvas Editing](flowsteer_towards_agents_designing_agentic_workflows_via_reinforced_progressive.md)

</div>

<!-- RELATED:END -->
