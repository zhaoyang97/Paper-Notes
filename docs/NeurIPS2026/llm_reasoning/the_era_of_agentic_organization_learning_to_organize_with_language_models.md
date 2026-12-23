---
title: >-
  [论文解读] The Era of Agentic Organization: Learning to Organize with Language Models
description: >-
  [NeurIPS 2026][Reasoning][智能体组织] 本文提出智能体组织新范式与异步思考机制（AsyncThink），通过将组织者与执行者的 Fork-Join 动作融入纯文本自回归解码，并结合格式预热微调与奖励并发度的 GRPO 强化学习，实现了比并行思考降低 28% 推理延迟且精度更高的协同推理能力。
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "智能体组织"
  - "异步思考"
  - "强化学习"
  - "Fork-Join协议"
  - "关键路径延迟"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/the_era_of_agentic_organization_learning_to_organize_with_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/the_era_of_agentic_organization_learning_to_organize_with_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Era of Agentic Organization: Learning to Organize with Language Models

**会议**: NeurIPS 2026  
**arXiv**: [2510.26658](https://arxiv.org/abs/2510.26658)  
**代码**: [https://aka.ms/GeneralAI](https://aka.ms/GeneralAI)  
**领域**: LLM 推理  
**关键词**: 智能体组织、异步思考、强化学习、Fork-Join协议、关键路径延迟  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/the_era_of_agentic_organization_learning_to_organize_with_language_models/](https://papernotes.org/NeurIPS2026/llm_reasoning/the_era_of_agentic_organization_learning_to_organize_with_language_models/)  

## 一句话总结

本文提出智能体组织新范式与异步思考机制（AsyncThink），通过将组织者与执行者的 Fork-Join 动作融入纯文本自回归解码，并结合格式预热微调与奖励并发度的 GRPO 强化学习，实现了比并行思考降低 28% 推理延迟且精度更高的协同推理能力。

## 研究背景与动机

以思维链与强化学习驱动的大语言模型已在单智能体独立推理上展现出惊人能力，但面对高度复杂的复杂问题时，单一推理路径受限于个体智能的上限与长上下文退化。为了突破单体限制，构建多个智能体协同求解的智能体组织（Agentic Organization）成为必然趋势。然而，现有的多路径或并行思考方案往往采用独立采样多条推理轨迹并在最终阶段进行多数投票或模型汇总的固定工作流，这面临严重的推理延迟瓶颈，系统耗时受制于最慢的长尾路径以及后置聚合开销。

现有多智能体协同或并行推理的核心矛盾在于灵活性与协同效率的难以兼顾：手工设计的硬编码协作流无法根据问题动态调整推理拓扑，对需要逐步分解的问题与需要多角度探索的问题缺乏自适应性；更关键的是，组织多智能体协同运作的最优策略极其庞大，难以通过启发式规则手工设计，而端到端学习组织策略一直缺乏统一形式化的协议与有效的训练机制。

本文的切入角度是将计算机系统中的多进程并发调度思想引入大语言模型内部推理，打破纯串行思考与静态并行采样的二元对立，将组织协调与子任务执行统一在自回归文本流中。**核心 idea：提出异步思考（AsyncThink）范式，基于同一 LLM 扮演的组织者与执行者定义纯文本 Fork-Join 协议，通过两阶段冷启动微调与融合思考并发度奖励的强化学习，让模型自主学会动态组织并发推理结构。**

## 方法详解

### 整体框架

AsyncThink 将容量为 $c$ 的智能体池（Agent Pool）组织为一个协调者（Organizer）与至多 $c-1$ 个执行者（Worker），所有角色共享同一个底层大模型权重。推理流程从组织者接收输入指令开始：组织者在标准自回归生成中自发生成动作标记，遇到需要分支探索时生成 `Fork` 动作派发子任务，空闲执行者并行解码各自的子思考链，而组织者无需阻塞等待，可继续在主线程中生成思考或派发其他任务；仅当组织者需要关键中间结果时才触发 `Join` 动作同步对应执行者的输出，最后由组织者统筹所有提炼结论输出最终答案。

整个系统的流水线涵盖了从纯文本协议动作解析、并发解码调度，到两阶段训练与关键路径延迟评估的完整闭环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入查询与系统提示"] --> B["组织者主线程解码<br/>生成普通思考或动作标签"]
    B -->|遇到 Fork 动作| C["动态任务派发<br/>指定子任务 ID 并指派执行者"]
    C --> D["执行者并发解码<br/>独立探索并生成精简提炼结论"]
    B -->|主线程非阻塞推进| E["组织者并行思考与调度"]
    E -->|遇到 Join 动作| F["异步结果同步与上下文合并<br/>暂停等待执行者完成并挂载结论"]
    D -.->|完成输出| F
    F --> G["终止并输出最终答案"]
```

### 关键设计

**1. 组织者-执行者纯文本思考协议：无需改动模型架构的动态调度**

传统多智能体系统通常依赖外部复杂的状态机或硬编码调度器，无法与 LLM 内部推理无缝结合。本文将计算机系统中的多进程调度抽象为纯文本可生成的四种原子动作：组织者拥有 `Think`（在主线程推进解码）、`Fork`（通过 `⟨FORK-i⟩ sub-query ⟨/FORK-i⟩` 指派子任务）、`Join`（通过 `⟨JOIN-i⟩` 发起结果等待并将执行者返回内容挂载入上下文）以及 `Answer`（终止推理并输出最终答案）；执行者则接收子任务并在思考后通过 `⟨RETURN⟩ takeaway ⟨/RETURN⟩` 提交核心结论。这种设计使得多智能体协调完全落在模型的标准输入输出空间内，原生的自回归解码即可表达任意有向无环图（DAG）推理拓扑，不仅能表达分治合并，亦自然涵盖了纯串行思考与完全并行采样的特例。

**2. 随机拓扑引导的两阶段冷启动微调：打破模式固化并赋予动作语法**

由于通用预训练语料中完全缺失带 Fork-Join 标签的组织轨迹，直接从头微调或强化学习极易崩溃。作者发现直接用强模型（如 GPT-4o）合成数据会迅速退化为两种单调拓扑：要么是交替 Fork-Join（退化为串行单任务），要么是全部 Fork 完再全部 Join（退化为静态并行），导致模型丧失结构多样性探索能力。为此，冷启动阶段首先在生成提示中注入随机采样的组织动作序列，强制合成涵盖多样化并发拓扑的高质量轨迹，并通过格式规则严格过滤；随后在基座模型上进行有监督微调（SFT），使模型在掌握合法语法标签的同时，保持对不同组织结构的探索塑性。

**3. 并发感知奖励驱动的非序列 GRPO 优化：平衡推理正确性与时间开销**

SFT 仅让模型学会了动作的文本格式，模型仍无法自主根据问题权衡何时并发、何时同步。为端到端优化组织策略，本文将组相对策略优化（GRPO）扩展到由单个组织者轨迹与多个执行者轨迹构成的非序列 Episode：将整套协作轨迹作为一个样本单元计算联合优势值，并反向传播到所有角色生成的有效 token（执行者回填给组织者的文本做 Loss Mask）。更关键的是，设计了由答案准确率奖励 $R_{\text{A}}$、格式惩罚 $R_{\text{FE}}$ 与思考并发度奖励 $R_{\eta}$ 组合而成的混合奖励：

$$R_i = \begin{cases} R_{\text{FE}}, & \text{轨迹 $i$ 存在格式错误} \\ R_{\text{A}} + \lambda R_{\eta}, & \text{其他} \end{cases}$$

其中并发度比率 $\eta = \frac{1}{T} \sum_{t=1}^T a_t$（$a_t$ 为全局解码步 $t$ 下的活跃执行者数，$T$ 为关键路径延迟），并发奖励定义为 $R_{\eta} = \min(\eta/c, \tau)/\tau$。阈值 $\tau$ 有效防止了模型为了单纯贪婪并发而忽略解题正确性，引导模型自发学会以最紧凑的并发路径求解复杂推理。

### 一个完整示例

以容量 $c=2$ 的多解 24 点倒计时任务（Multi-Solution Countdown）求解目标值 888 为例：
1. **组织者接收任务**：分析给定数字集合与目标 888，决定先探索乘法组合。
2. **派发子任务（Fork）**：组织者生成 `⟨FORK-1⟩ 使用给定数字寻找基于乘法逼近 888 的表达式 ⟨/FORK-1⟩`。
3. **并发推进**：执行者 1 启动解码，并行搜索特定因数分解；与此同时，组织者并未等待，而是利用加减法分支推进自己的计算。
4. **结果回收（Join）**：组织者在主线程生成 `⟨JOIN-1⟩`，系统挂起组织者直到执行者 1 返回有效算式，返回内容 `((12 * 74) ...)` 被无缝追加到组织者上下文中。
5. **增量调度与收束**：组织者校验现有结果后，发现仍需两组不同解法，再次触发第二轮针对剩余数字组合的 Fork-Join 周期，最终汇聚出 4 组互不相同的有效解并输出。

### 损失函数 / 训练策略

- **基座模型与 SFT 参数**：以 Qwen3-4B 为基座模型，在多解倒计时上微调 11K 步（学习率 $10^{-6}$，Batch Size 128）；在数学推理（DeepScaleR 数据合成）上微调 400 步（学习率 $2 \times 10^{-6}$，Batch Size 128）。
- **强化学习超参数**：采用 GRPO 算法，学习率设为 $10^{-6}$；多解倒计时每查询采样 32 条轨迹（$c=2$），数学任务采样 8 条轨迹（$c=4$）。执行者单次子查询最大解码长度限制为 512 或 2K tokens，组织者在完成每次 Join 后重新分配解码预算。
- **评测指标规范**：采用动态规划算法严格计算有向无环图的“关键路径延迟”（Critical-Path Latency），真实量化带同步等待开销的端到端串行深度，而非简单统计总 token 消耗。

## 实验关键数据

### 主实验

主实验在数学竞赛基准 AIME-24、AMC-23 以及多解倒计时任务（MCD）上开展，评估最终答案准确率与关键路径延迟（解码步数）。

| 数据集 / 基准 | 指标 | AsyncThink (本文) | 串行思考 (Sequential-L2K) | 并行思考 (Parallel-L2K) | 优势表现 |
|---|---|---|---|---|---|
| AIME-24 | 准确率 (%) $\uparrow$ | **38.7** | 35.3 | **38.7** | 持平最佳并行，超串行 +3.4% |
| AIME-24 | 关键路径延迟 $\downarrow$ | **1468.0** | 2048.0 | 2048.0 | 较并行思考降低 **28.3%** |
| AMC-23 | 准确率 (%) $\uparrow$ | **73.3** | 67.0 | 72.8 | 超串行 +6.3%，超并行 +0.5% |
| AMC-23 | 关键路径延迟 $\downarrow$ | **1459.5** | 2001.1 | 2031.4 | 较并行思考降低 **28.2%** |
| MCD (全部正确) | 准确率 (%) $\uparrow$ | **89.0** | 68.6 | 70.5 | 超串行 +20.4%，超并行 +18.5% |

### 消融实验

消融实验基于多解倒计时（MCD）与 AMC-23 评测核心组件（并发奖励 $R_{\eta}$、格式微调 SFT、强化学习 RL）的贡献：

| 配置 | MCD 准确率 (%) | MCD 并发度 $\eta$ | MCD 延迟 | AMC-23 准确率 (%) | AMC-23 并发度 $\eta$ | AMC-23 延迟 | 说明 |
|---|---|---|---|---|---|---|---|
| Full AsyncThink | **89.0** | **64.7** | 4525.4 | **73.3** | **44.8** | 1459.5 | 完整两阶段训练模型 |
| w/o 并发奖励 ($R_{\eta}$) | 85.3 | 61.3 | 6250.6 | 71.3 | 26.1 | 1933.3 | 失去并发激励，延迟大幅恶化 |
| w/o 格式微调 (Format SFT) | 64.8 | 50.0 | 3433.6 | 54.9 | 25.0 | 1007.7 | 陷入固定串行拓扑 ($\eta=1/c$) |
| w/o 强化学习 (RL) | 0.0 | 49.2 | 1987.6 | 3.6 | 33.3 | 1396.9 | 仅具语法形式，无实质推理能力 |

### 关键发现

- **兼顾高精度与低延迟前沿**：在相同或更优的解题准确率下，AsyncThink 在数学推理任务上将推理关键路径延迟降低了约 28%，克服了传统并行思考“受长尾路径拖累且后置合并代价大”的固有缺陷。
- **格式预热决定拓扑探索自由度**：跳过格式微调直接进行 RL 会导致模型动作模式固化，并发比率始终锁死在单活跃执行者水平（$\eta = 1/c$），验证了随机拓扑引导在 cold-start 中的必要性。
- **跨领域零样本组织迁移能力**：仅在简单的倒计时数据上训练后，AsyncThink 在未见过的 $4 \times 4$ 数独任务上取得了 89.4% 的准确率（显著高于串行思考的 65.7% 与并行思考的 84.2%），并自发在图论最小点覆盖及生物遗传学杂交问题上展现出合理的 Fork-Join 协同模式。

## 亮点与洞察

- **软硬件协同式的计算抽象映射**：将大模型推理由简单的单线程 Token 解码重塑为类似操作系统的“CPU 核心、智能体池与进程调度”架构，概念清晰且对未来底层推理引擎设计具有指导意义。
- **纯文本自回归承载复杂协同控制**：不需要在 Transformer 外部挂载笨重的调度控制网络，直接将并发通信语义编码为特殊文本标记，保证了对任何开箱即用 LLM 架构的完全兼容。
- **关键路径动态规划严谨衡量真实延迟**：避免了多智能体研究中泛滥的“刷准确率却掩盖成倍时间成本”的陷阱，提出有向无环图关键路径延迟指标，树立了非序列推理评测的规范。

## 局限与展望

- **智能体同质性限制**：目前所有 Worker 与 Organizer 均基于相同权重模型实例，尚未探索专精于代码执行、符号计算或工具调用的异构模型池协同。
- **扁平化组织结构**：当前协议仅支持单层 Organizer-Worker 架构，缺乏 Worker 动态晋升为 Sub-Organizer 的多层递归嵌套组织能力。
- **通信带宽以纯文本传输为代价**：执行者与组织者之间的信息传递完全依赖自然语言上下文拼接，长任务下仍可能受到 Context Window 膨胀与 KV Cache 显存开销的制约。

## 相关工作与启发

- **vs Parallel Thinking / Self-Consistency (Yao et al., Wang et al.)**: 传统方案采样互不相关的完整思维链并做后置投票，而 AsyncThink 在推理过程中动态进行局部派发与按需汇聚，消除了长尾等待与固定工作流僵化。
- **vs Parallel-R1 (Zheng et al., 2025)**: Parallel-R1 侧重于学习在单链中间自发分叉多条同质链，而 AsyncThink 引入明确的组织者-执行者角色分工与面向不同子问题的动态分解，表达能力更广且延迟优化更彻底。
- **vs LLM Multi-Agent Frameworks (AutoGen / MetaGPT)**: 传统多智能体系统依赖人工编写的角色 Prompt 与硬编码消息流，无法利用强化学习实现协同策略的自发进化；AsyncThink 实现了组织策略的纯端到端 RL 训练。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次将多进程并发调度协议内化为 LLM 自回归文本标记，并用非序列 GRPO 实现端到端组织策略学习。
- 实验充分度: ⭐⭐⭐⭐ 涵盖倒计时、数学竞赛、数独及跨任务案例分析，设计了严谨的关键路径 DP 延迟评估与多维度消融。
- 写作质量: ⭐⭐⭐⭐⭐ 概念类比精准，协议定义清晰，算法数学形式化严谨，图表直观且信息量大。
- 价值: ⭐⭐⭐⭐⭐ 为突破单智能体推理上限与实现真正的多智能体自组织协作开辟了极其扎实的新路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Scaling Agentic Reinforcement Learning for Tool-Integrated Reasoning in VLMs](../../CVPR2026/llm_reasoning/scaling_agentic_reinforcement_learning_for_tool-integrated_reasoning_in_vlms.md)
- [\[ICLR 2026\] Agentic Reinforcement Learning with Implicit Step Rewards](../../ICLR2026/llm_reasoning/agentic_reinforcement_learning_with_implicit_step_rewards.md)
- [\[AAAI 2026\] Small Language Models for Efficient Agentic Tool Calling: Outperforming Large Models with Targeted Fine-tuning](../../AAAI2026/llm_reasoning/small_language_models_for_efficient_agentic_tool_calling_outperforming_large_mod.md)
- [\[ICML 2026\] MOSAIC: Learning When to Act or Refuse — Guarding Agentic Reasoning Models for Safe Multi-step Tool Use](../../ICML2026/llm_reasoning/learning_when_to_act_or_refuse_guarding_agentic_reasoning_models_for_safe_multi-.md)

</div>

<!-- RELATED:END -->
