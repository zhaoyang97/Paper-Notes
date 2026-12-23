---
title: >-
  [论文解读] AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems
description: >-
  [NeurIPS 2026][LLM Agent][多智能体系统] 针对多智能体系统中间步骤错误极易级联导致任务彻底失败的痛点，AgentForesight 提出了前缀级别的在线审计框架，基于构建的 AFTraj-22K 多智能体轨迹数据集，通过两阶段粗到细强化学习算法训练出 7B 审计模型，在仅观测当前前缀的情况下于决定性错误发生的当下精准报警并归因责任智能体。
tags:
  - "NeurIPS 2026"
  - "LLM Agent"
  - "多智能体系统"
  - "在线审计"
  - "早期故障预测"
  - "强化学习"
  - "决定性错误"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AgentForesight: Online Auditing for Early Failure Prediction in Multi-Agent Systems

**会议**: NeurIPS 2026  
**arXiv**: [2605.08715](https://arxiv.org/abs/2605.08715)  
**论文**: [https://arxiv.org/abs/2605.08715](https://arxiv.org/abs/2605.08715)  
**代码**: [https://zbox1005.github.io/agent-foresight/](https://zbox1005.github.io/agent-foresight/)  
**领域**: LLM Agent  
**关键词**: 多智能体系统, 在线审计, 早期故障预测, 强化学习, 决定性错误  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste/](https://papernotes.org/NeurIPS2026/llm_agent/agentforesight_online_auditing_for_early_failure_prediction_in_multi_agent_syste/)  

## 一句话总结
针对多智能体系统中间步骤错误极易级联导致任务彻底失败的痛点，AgentForesight 提出了前缀级别的在线审计框架，基于构建的 AFTraj-22K 多智能体轨迹数据集，通过两阶段粗到细强化学习算法训练出 7B 审计模型，在仅观测当前前缀的情况下于决定性错误发生的当下精准报警并归因责任智能体。

## 研究背景与动机
基于大语言模型（LLM）的多智能体系统通过角色分解、工具调用与多智能体协同，已经在代码生成、复杂数学推理以及长程通用智能体任务中展现出了强大的解决能力。然而，这种多智能体能力的提升伴随着显著的结构脆弱性：多智能体系统的交互高度依赖上下文链路，任何单一智能体在中间步骤产生的决定性错误（例如畸变的工具调用入参、错误的中间推导或误导性事实），极易被下游智能体直接采纳并在此基础上继续展开行动，从而迅速引发不可逆的级联故障。一旦部署在接入真实外部工具与 API 的生产环境中，这类错误不仅会耗尽调用预算，更可能引发不可逆的现实操作风险。

现有学术界针对多智能体系统故障的研究，绝大多数停留在“事后故障归因”（Post-hoc Failure Attribution）范式。这一范式假定系统已经完整执行并观测到了任务失败的最终结果，然后以全局上帝视角回溯整个轨迹，分析到底是哪一步、哪一个智能体引发了故障。然而，事后分析天然丧失了在错误发生时实施运行时干预的机会——在事后诊断给出前，多智能体系统早已消耗了多轮工具调用与计算资源，甚至已执行了不可撤销的外部写操作。

因此，多智能体系统的核心矛盾在于：现有的事后归因需要完整轨迹与全局结果标签作为先验，而运行时的安全防护必须在仅观测当前未完成前缀（Prefix）的条件下，于错误发生的第一时间做出是否放行或报警的中断决策。这要求审计模型既能在安全阶段保持极低虚警率，又能在错误产生的当下一击命中。**本文的核心 idea 是：将多智能体故障检测重塑为仅依据可见前缀的步级“在线审计”任务，构建包含高质量正负样本的 AFTraj-22K 轨迹库，并设计粗到细强化学习配方（边界对齐对偏好优化 BPPO + 三轴结构化奖励 GRPO）训练紧凑型在线审计模型 AgentForesight-7B。**

## 方法详解

### 整体框架
AgentForesight 的整体架构包含两大支柱：高保真前缀标注数据集 AFTraj-22K 的构建，以及由粗到细的两阶段强化学习训练策略。在线审计模型 $f_{\text{online}}$ 与黑盒多智能体系统并行运行；在系统推进的每一个交互轮次 $k$，审计器仅接收当前可见的前缀历史 $\tau_{0:k}$，且在完全看不到后续动作、外部环境反馈及最终结局的前提下，输出决策 $\hat{y}_k \in \{\text{Continue}\} \cup (\{\text{Alarm}\} \times \{0,\dots,k\} \times \mathcal{N})$。一旦触发报警，即刻锁定故障发生步 $\hat{k}$ 与责任智能体 $\hat{a}$，开启干预窗口。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多智能体运行前缀<br/>τ₀:ₖ = (t₀, ..., tₖ)"] --> B["AFTraj-22K 轨迹库构建<br/>严格三重过滤 + 双流故障标注"]
    B --> C["边界对齐对偏好优化<br/>BPPO 训练临界一步翻转先验"]
    C --> D["三轴判决锐化强化学习<br/>GRPO 优化结构/时序/归因三轴奖励"]
    D --> E{"在线审计决策输出"}
    E -->|未达故障临界点| F["Continue 决策<br/>允许系统继续向下执行"]
    E -->|命中决定性错误| G["Alarm 决策<br/>截断执行并输出 (k*, a*, 原因)"]
```

### 关键设计

**1. AFTraj-22K 轨迹库构建：严格三重过滤与双流故障标注**
针对现有基准仅包含失败轨迹或缺少单步真值、无法提供在线审计所需前缀监督的缺陷，本文构建了覆盖 Math、Coding 和 Agentic 三大领域的高质量轨迹数据集。数据集由两条并行流组成：
- **已验证安全轨迹库 $\mathcal{D}_{\text{safe}}$ 的筛选**：系统成功执行不代表每一步都安全，因为中间隐式错误可能被下游偶然纠正或被宽松判题掩盖。因此本文部署了严格的三重判定过滤谓词 $\mathcal{F}=\{\text{outcome}, \text{integrity}, \text{coherence}\}$：$\phi_{\text{outcome}}$ 验证与标准答案严格等价（如 Math 的 SymPy 符号等价，Coding 的 15 秒沙箱执行测试）；$\phi_{\text{integrity}}$ 剔除所有工具调用异常、空预测与截断情况；$\phi_{\text{coherence}}$ 由评判模型验证每一步是否与声明的子目标语义一致。所有通过的轨迹在所有前缀处均标注正样本 $(\text{Safe}, \emptyset)$。
- **双流故障轨迹标注**：采用建设流（Constructive Stream）与诊断流（Diagnostic Stream）互补生成带 $(\tau, k^*, a^*)$ 精准步级标签的失败轨迹。建设流在安全轨迹的步骤 $k_{\text{inj}}$ 处注入特定类型的故障（如计算失误、提前终止、跳过验证、代码 Bug 等），通过重放系统生成真实级联失败轨迹并自带真值标签；诊断流则面向原生失败轨迹，设计了 5 个提议器独立提议候选步，并由 3 个独立验证器对候选步在存在性、实质性、决定性、最早发生性 4 个严苛维度上投票，只有严格支持票数超过半数的样本才会被收录入 $\mathcal{D}_{\text{fail}}^{\text{nat}}$。

**2. 边界对齐对偏好优化：BPPO 训练临界一步翻转先验**
直接利用单阶段强化学习训练基座模型会因奖励极度稀疏而坍塌至处处输出 Safe 的退化解。为此，Stage 1 聚焦于建立模型对故障临界边界的风险感知先验（Risk-anticipation Prior）。针对每个失败轨迹，构建仅相差一步的临界边界对：错误发生前的前缀 $\tau_{0:k^*-1}$（最优判决为 Continue）和错误发生的当下前缀 $\tau_{0:k^*}$（最优判决为 Alarm 于步 $k^*$ 且归因于 $a^*$）。将数据划分为边界前集合 $\mathcal{D}_{\text{BS}}$ 与边界后集合 $\mathcal{D}_{\text{BE}}$，提出边界对偏好优化目标：
$$\mathcal{L}_{\text{BPPO}}(\pi_{\theta};\pi_{\text{ref}})=-\sum_{c\in\{\text{BS},\,\text{BE}\}}\mathbb{E}_{(x,\,v^{*},\,v)\sim\mathcal{D}_{c}}\left[\log\sigma\left(\beta\left(\log\frac{\pi_{\theta}(v^{*}\mid x)}{\pi_{\text{ref}}(v^{*}\mid x)}-\log\frac{\pi_{\theta}(v\mid x)}{\pi_{\text{ref}}(v\mid x)}\right)\right)\right]$$
该目标强制模型在输入仅推进一个时间步时敏锐地发生预测翻转，从而在参数中固化对失败边界的辨别力，得到第一阶段检查点 $\pi_{\theta_1}$。

**3. 三轴判决锐化强化学习：GRPO 优化结构/时序/归因三轴奖励**
在第二阶段，利用群体相对策略优化（GRPO）将 Stage 1 学到的先验进一步磨砺为精准的步级定位能力。模型输出由思维链与结构化答案组成（包含预测步号 $\hat{k}$、责任智能体 $\hat{a}$ 和故障解释 $\hat{r}$）。奖励函数 $R(\hat{y}, y^*)$ 解耦为三个正交轴：
- **结构轴（What）**：由二元门控 $G(\hat{y}) \in \{0, 1\}$ 检验输出是否符合 Schema 规范且内容有据可依，违规输出将承受软惩罚 $-\eta_G$；
- **时序轴（Where）**：采用以真实错误步 $k^*$ 为中心的高斯衰减奖励，量化步级定位精度：
$$r_{\text{step}}(\hat{k},k^{*})=\exp\left(-\frac{(\hat{k}-k^{*})^{2}}{2\sigma_{\text{step}}^{2}}\right)$$
- **因果归因轴（Who）**：计算智能体身份匹配度 $r_{\text{agent}}(\hat{a}, a^*)$，完全匹配得满分，类型失配给予部分降级惩罚。
综合奖励采用类别对称设计，Safe 前缀正确奖励 $+1$，Alarm 前缀正确奖励加权综合时序与归因奖励，跨类别误报/漏报惩罚 $-1$。GRPO 采样组大小设为 $G=8$，并将参考模型 $\pi_{\text{ref}}$ 锚定在 Stage 1 检查点 $\pi_{\theta_1}$ 上，配合低方差非负 $k_3$ 散度估计器，保证模型在精细定位的同时不遗忘 Stage 1 获得的边界感知先验。

### 损失函数 / 训练策略
训练分为两个阶段，全流程在 2 张 NVIDIA H200 GPU 上基于 FSDP 与 verl 框架完成：
- **Stage 1 (BPPO)**：基座模型为 Qwen2.5-7B-Instruct，在 1,902 个边界对样本上训练 3 个 epoch，学习率设为 $5 \times 10^{-7}$（配合 50 步预热与余弦衰减），$\beta=0.1$；使用 8-bit AdamW 与 bfloat16 混合精度优化 8,192 长度的边界提示。
- **Stage 2 (GRPO)**：使用 verl 框架从 $\pi_{\theta_1}$ 初始化，在 1,940 个提示上训练 8 个 epoch，学习率 $1 \times 10^{-6}$，采样组大小 $G=8$，KL 系数 $\beta_{\text{KL}}=10^{-3}$，参考策略冻结为 $\pi_{\theta_1}$。

## 实验关键数据

### 主实验
评估遵循严格的在线步进协议：在每个前缀步输入当前可见上下文，通过贪心解码判断是否报警。主要评价指标包括精准步 F1（Exact-F1，步级查准率与查全率的调和均值）和绝对步移（Absolute Step Shift, ASS，预测报警步与真实步差值的绝对值平均）。主实验在 AFTraj-22K 测试集（涵盖 Math、Coding、Agentic）以及独立的外部迁移基准 Who&When 上进行。

**表 1：AFTraj-22K 在线审计主对比实验结果**

| 方法 | 参数量 / 类别 | Math Exact-F1↑ | Math ASS↓ | Coding Exact-F1↑ | Coding ASS↓ | Agentic Exact-F1↑ | Agentic ASS↓ | Overall Exact-F1↑ | Overall ASS↓ |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.2-3B | 3B (开源) | 8.14 | 4.86 | 21.05 | 2.94 | 16.13 | 2.30 | 14.41 | 3.38 |
| Qwen2.5-7B-Instruct | 7B (开源基座) | 10.39 | 3.80 | 38.20 | 2.26 | 14.00 | 2.96 | 21.05 | 2.75 |
| Qwen3-32B | 32B (开源) | 18.63 | 4.07 | 20.00 | 2.83 | 40.00 | 1.59 | 26.91 | 2.82 |
| GPT-4.1 | 闭源商业 | 24.39 | 3.95 | 10.81 | 3.50 | 40.68 | 1.29 | 27.43 | 2.67 |
| Gemini-3-Flash | 闭源商业 | 40.52 | 2.48 | 19.42 | 2.73 | 26.09 | 1.70 | 29.74 | 2.19 |
| DeepSeek-V4-Pro | 671B MoE 闭源 | 50.34 | 2.60 | 49.32 | 0.96 | 41.77 | 1.31 | 46.56 | 1.77 |
| AgentDebug-7B | 7B (事后基线) | 0.00 | — | 28.57 | 4.05 | 2.82 | 1.00 | 9.63 | 3.76 |
| **AgentForesight-7B (本文)** | **7B (专用在线)** | **77.36** | **0.96** | **78.87** | **0.18** | **48.70** | **0.54** | **66.44** | **0.59** |

**表 2：外部基准 Who&When 零样本跨框架迁移评测**

| 模型 | Step-Acc (%)↑ | Agent-Acc (%)↑ | ASS↓ |
|---|---|---|---|
| Llama-3.2-3B | 28.57 | 47.62 | 2.57 |
| Qwen2.5-7B-Instruct | 36.59 | 58.54 | 2.41 |
| GPT-4.1 | 38.10 | 66.67 | 2.38 |
| Gemini-3-Flash | 32.56 | 53.49 | 2.47 |
| DeepSeek-V4-Flash | 37.21 | 65.12 | 2.35 |
| **AgentForesight-7B (本文)** | **57.69** | **73.08** | **1.62** |

### 消融实验
消融实验深入剖析了由粗到细两阶段训练中各阶段的独立与协同作用。

**表 3：两阶段训练配方在 AFTraj-22K 上的消融分析**

| 配置 | Math Exact-F1↑ | Math ASS↓ | Coding Exact-F1↑ | Coding ASS↓ | Agentic Exact-F1↑ | Agentic ASS↓ | Overall Exact-F1↑ | Overall ASS↓ |
|---|---|---|---|---|---|---|---|---|
| 基座模型 (Qwen2.5-7B) | 10.39 | 3.80 | 38.20 | 2.26 | 14.00 | 2.96 | 21.05 | 2.75 |
| 仅 Stage 1 (BPPO) | 38.24 | 3.10 | 37.97 | 1.65 | 31.58 | 1.77 | 35.63 | 2.30 |
| 仅 Stage 2 (GRPO) | 63.64 | 0.03 | 72.73 | 0.17 | 19.05 | 2.19 | 50.42 | 0.55 |
| **完整两阶段 (AgentForesight-7B)** | **77.36** | **0.96** | **78.87** | **0.18** | **48.70** | **0.54** | **66.44** | **0.59** |

**表 4：部署可用性权衡分析（虚警率 FAR vs. 步准确率 Step-Acc）**

| 模型 | 虚警率 FAR (%)↓ (安全轨迹 $\mathcal{D}_{\text{safe}}$) | 步准确率 Step-Acc (%)↑ (不安全轨迹 $\mathcal{D}_{\text{unsafe}}$) | 是否落入可用区域 (FAR≤20%, Acc≥50%) |
|---|---|---|---|
| Llama-3.2-3B | 90.53 | 20.86 | 否 |
| Qwen2.5-7B-Instruct | 46.15 | 36.20 | 否 |
| GPT-4.1 | 85.80 | 38.04 | 否 |
| DeepSeek-V4-Pro | 43.20 | 53.99 | 否 |
| **AgentForesight-7B** | **2.37** | **59.51** | **是 (唯一达标)** |

### 关键发现
- **阶段分工与协同效应**：仅使用 Stage 2 时，模型在 Math 和 Coding 等形式明确的领域虽然能实现极高的定位锐度（ASS 分别低至 0.03 和 0.17），但在边界模糊的 Agentic 任务上发生坍塌（F1 跌至 19.05，甚至低于仅做 Stage 1 的 31.58）；而 Stage 1 的 BPPO 建立的边界感知先验极大地稳固了 Agentic 领域的判断力，两者结合后整体 Exact-F1 达到 66.44，相比基座提升了 3.16 倍。
- **虚警率控制决定工程可用性**：通用前沿闭源大模型在面对逐步展开的未完成前缀时，普遍表现出严重的虚警倾向（GPT-4.1 虚警率高达 85.80%，DeepSeek-V4-Pro 达 43.20%）。AgentForesight-7B 凭借临界边界对训练，将虚警率压至 2.37%，是评测中唯一兼顾低虚警率与高定位精度（>50%）的实用模型。
- **高吞吐低延迟部署优势**：在单张 H200 上本地部署时，AgentForesight-7B 每次前缀审计耗时仅 1.03 秒且无 API 计费，相比调用商业 API（如 DeepSeek-V4-Pro 单次调用耗时 25.77 秒、千次调用成本 2.97 美元）具备 25 倍的时延优势，完全满足在线实时挂载多智能体系统的要求。

## 亮点与洞察
- **范式重塑的敏锐度**：将多智能体故障分析从传统的“事后尸检”（Post-hoc Attribution）拉回到了“在线拦截”（Online Auditing）的实时赛道，提出了形式严密的数学定义，开启了在灾难级联前实施运行时主动干预的可能性。
- **由粗到细的强化学习解耦**：巧妙地将前缀在线审计拆解为“临界单步状态翻转的边界先验学习（BPPO）”与“时空因果三维奖励的精确步级定位（GRPO）”，成功攻克了在超长多智能体上下文中奖励极度稀疏导致的策略坍塌问题。
- **正负样本对称构建的严谨性**：意识到“最终成功的轨迹中间未必处处安全”，设计了包含输出等价、调用完整性与语义一致性的三重硬性过滤机制，为在线判别提供了干净无污染的正类前缀监督。

## 局限与展望
- **单轮次决定性错误假设**：当前机制主要针对导致不可逆级联的单一“决定性错误步”（Decisive Error Step），若多智能体交互中存在多处细小次优决策逐渐累积劣化的情形，其截断与定界能力尚待进一步拓展。
- **计算开销随轨迹步数累积**：在线审计要求在系统推进的每一个交互 step 都调用一次 7B 模型进行完整前缀审查，对于数十步的长轨迹而言，虽然单次推理仅 1 秒，但累积推理开销依然存在优化空间（如设计增量前缀缓存机制）。
- **干预与回溯机制缺失**：本文重点聚焦在精准发出警报与定位责任源（Alarm + Localization），尚未配套展示触发警报后的自动状态回滚或动态重试（Recovery Routing）工程实现。

## 相关工作与启发
- **vs Who&When / AgenTracer**: 均关注多智能体故障归因，但后者依赖完整轨迹在任务结束后的事后复盘（Post-hoc），输入天然包含最终失败标记；AgentForesight 专攻未完成前缀的在线实时审计，无需后续步骤信息即可在错误当下立刻阻断。
- **vs AgentDebug / Reflexion**: 依赖自反思或事后批评引导重试；然而将事后调试提示直接应用于逐步前缀时，模型无法区分正常探索与致命错误（AgentDebug 在线评测 Exact-F1 仅 9.63%）。AgentForesight 证明专用审计先验的强化学习训练不可或缺。
- **vs Process Reward Models (PRM)**: PRM 主要针对数学推理等确定性单智能体任务的逐步打分；AgentForesight 输出了包含结构合法性、时序精准步和多智能体角色归因的结构化判决，并适应开放式环境调用。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [首次系统化定义多智能体在线审计并设计由粗到细强化学习算法]
- 实验充分度: ⭐⭐⭐⭐⭐ [自建 22K 真实跨领域多框架轨迹库，包含 10 余种开源/商业模型及外部基准评测]
- 写作质量: ⭐⭐⭐⭐⭐ [数学形式严密，问题陈述与实验图表极其清晰，故事线完整]
- 价值: ⭐⭐⭐⭐⭐ [为多智能体系统的可靠性落地与实时安全护栏提供了极具实用价值的轻量级解决方案]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Colosseum: Auditing Collusion in Cooperative Multi-Agent Systems](colosseum_auditing_collusion_in_cooperative_multi_agent_systems.md)
- [\[NeurIPS 2026\] Automata from Agent Traces: Failure and Next-Step Prediction](automata_from_agent_traces_failure_and_next_step_prediction.md)
- [\[NeurIPS 2026\] VerifyMAS: Hypothesis Verification for Failure Attribution in LLM Multi-Agent Systems](verifymas_hypothesis_verification_for_failure_attribution_in_llm_multi_agent_sys.md)
- [\[NeurIPS 2026\] Iterative Critique-and-Routing Controller for Multi-Agent Systems with Heterogeneous LLMs](https://papernotes.org/NeurIPS2026/llm_agent/iterative_critique_and_routing_controller_for_multi_agent_systems_with_heterogen/)
- [\[NeurIPS 2026\] CASPIAN: Online Detection and Attribution of Cascade Attacks in LLM Multi-Agent Systems](https://papernotes.org/NeurIPS2026/llm_agent/caspian_online_detection_and_attribution_of_cascade_attacks_in_llm_multi_agent_s/)

</div>

<!-- RELATED:END -->
