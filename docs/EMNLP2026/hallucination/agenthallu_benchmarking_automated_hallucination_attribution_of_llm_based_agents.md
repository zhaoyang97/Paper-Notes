---
title: >-
  [论文解读] AgentHallu: Benchmarking Automated Hallucination Attribution of LLM-based Agents
description: >-
  [EMNLP 2026][幻觉检测][智能体幻觉] 针对大模型多步智能体因中间推理幻觉顺着执行轨迹传播而导致最终失败的问题，本文提出了自动幻觉溯源任务并构建了首个基准 AgentHallu（涵盖 7 种框架、5 大领域、693 条标准化交互轨迹与 5 大类层级分类体系），评测表明顶级模型在责任步定位上的最高准确率仅为 41.1%，揭示了多步智能体幻觉诊断的巨大挑战。
tags:
  - "EMNLP 2026"
  - "幻觉检测"
  - "智能体幻觉"
  - "幻觉溯源"
  - "多步工作流"
  - "责任步定位"
  - "因果解释"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/hallucination/agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/hallucination/agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AgentHallu: Benchmarking Automated Hallucination Attribution of LLM-based Agents

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.925/)  
**代码**: [https://liuxuannan.github.io/AgentHallu.github.io/](https://liuxuannan.github.io/AgentHallu.github.io/)  
**领域**: 幻觉检测  
**关键词**: 智能体幻觉, 幻觉溯源, 多步工作流, 责任步定位, 因果解释  
**网页版**: [https://papernotes.org/EMNLP2026/hallucination/agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents/](https://papernotes.org/EMNLP2026/hallucination/agenthallu_benchmarking_automated_hallucination_attribution_of_llm_based_agents/)  

## 一句话总结
针对大模型多步智能体因中间推理幻觉顺着执行轨迹传播而导致最终失败的问题，本文提出了自动幻觉溯源任务并构建了首个基准 AgentHallu（涵盖 7 种框架、5 大领域、693 条标准化交互轨迹与 5 大类层级分类体系），评测表明顶级模型在责任步定位上的最高准确率仅为 41.1%，揭示了多步智能体幻觉诊断的巨大挑战。

## 研究背景与动机
随着大语言模型（LLM）被广泛部署为自主智能体，智能体在跨越长时程规划、多跳检索、动态推理、外部工具调用与人机交互等复杂多步工作流中展现出强大能力。然而，现有的幻觉评估基准（如 HaluEval、FELM、RAGTruth、ToolBH 等）几乎全部局限于单轮响应的二元事实性判定（即仅判断输出内容是真实还是幻觉）。这种传统的二元评估范式在面对智能体复杂的多步执行时显露出严重的结构性盲区。

智能体环境下的幻觉具有两大截然不同的特性：一是**幻觉传播性**，即中间步骤产生的微小幻觉极易在后续规划、代码生成或工具参数填充中被级联放大，最终彻底破坏任务输出；二是**多源知识混合性**，智能体交织了模型内部记忆与外部环境反馈，使得错误更具隐蔽性与欺骗性。当智能体给出一个看似合理却不符合事实的欺骗性最终答案时，若仅做出“存在幻觉”的二元判断，工程人员根本无法得知幻觉最初是在哪一步被引入的，也无法知晓其背后的因果根因，因而无法实施有效的定向干预与调试。

为了突破这一瓶颈，必须将智能体幻觉评估从“单轮二元判定”推进到“多步因果溯源”。**本文的核心 idea 是：将智能体幻觉诊断形式化为责任步定位（Where）与因果解释生成（Why）构成的自动幻觉溯源（Hallucination Attribution）任务，并基于扎根理论构建起首个涵盖规划、检索、推理、人机交互与工具调用五大类别的层次化基准 AgentHallu，通过严格的反事实反向因果追踪确定初始致错根因。**

## 方法详解

### 整体框架
智能体多步执行轨迹被统一建模为交互单元序列 $\tau = (u_1, u_2, \dots, u_t)$，其中每个时间步 $u_t = (c_t, a_t, o_t)$ 严格交织了内部思考（Thought $c_t$）、工具动作（Action $a_t$）与环境观察（Observation $o_t$）。在此基础上，自动溯源任务由两层递进目标构成：
1. **幻觉二元判定（Hallucination Judgment）**：判断最终轨迹输出 $y(\tau)$ 是否与真实答案 $y_{gt}$ 产生事实性偏离，定义指示函数 $\text{is\_hallucination}(\tau) = \mathbb{I}\{y(\tau) \neq y_{gt}\}$。
2. **幻觉责任步溯源（Hallucination Attribution）**：在确认存在幻觉的前提下，定位引起最终失败的最早决策步 $t^*$，并输出对应的自然语言因果解释 $e^*$。受反事实推理启发，致错步集 $\mathcal{H}(\tau)$ 定义为替换 $u_t$ 为正确动作后能以显著概率恢复正确答案的步骤集合，而责任步遵循因果链最早触发原则：
$$t^* = \arg\min_{t \in \mathcal{H}(\tau)} t$$

整个基准的构建与自动化溯源评测流程包含多源轨迹采集、三阶段严苛过滤、扎根理论分类体系构建与多层次人工标注，最后支持标准单次提示与逐步增量提示两种评测范式。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多源轨迹生成<br/>7大框架 × 5大领域 × 多LLM底座"] --> B["三阶段质量控制过滤<br/>剔除显然崩溃/过短/简单无争议样本"]
    B --> C["扎根理论分类体系构建<br/>5大主类与14种子类定义"]
    C --> D["反事实反向因果链标注<br/>Oracle路径辅助+双重人工交叉校验"]
    D --> E["标准化评测范式<br/>标准单次评估 vs 逐步增量提示评估"]
    E --> F["双维评价产出<br/>责任步定位准确率 + G-EVAL因果解释分"]
```

### 关键设计

**1. 三阶段高质量轨迹筛选机制：剔除平庸样本确保诊断深度**  
当前大多数智能体运行日志中充斥着显而易见的崩溃（如超过最大轮次、token溢出或工具权限拒绝）以及仅有1-2步的过短问答，这些非欺骗性错误或单轮退化样本并不具备评测多步因果归因的诊断深度。为了筛选出具备欺骗性且真正挑战推理能力的轨迹，设计了三阶段过滤流程：首先人工剔除非欺骗性的早期中止轨迹，强制保留表面生成完整回答但实际出错的隐蔽幻觉；其次过滤少于3步的短序列，确保轨迹具备长时程因果依赖（最终保留样本平均步长达到7.6步，最长达43步）；最后引入GPT-5、Gemini-2.5-Pro、DeepSeek-V3.1与Qwen3-32B四款先进模型独立判断，剔除全部模型毫无争议的简单样本，专门保留存在模型分歧的高难度样本。

**2. 基于扎根理论的层次化智能体幻觉分类体系：全景解耦五大运作阶段**  
传统幻觉分类未考虑智能体多模块协作的复杂性。本文采用扎根理论（Grounded Theory），从7个主流智能体框架的140条先导轨迹中进行开放编码（Open Coding）与持续比较分析，最终提炼出覆盖智能体全生命周期的5大主类与14个细分层级分类：
- **规划幻觉（Planning Hallucination，占比9.7%）**：包含事实衍生错误（Fact Derive）与子任务分解失真（Task Decompose），如在规划初始阶段过早臆测未经验证的前提实体；
- **检索幻觉（Retrieval Hallucination，占比11.8%）**：细分为检索意图偏差（Query Misalign）、检索上下文事实有误（Context Misalign）以及摘要压缩失真（Summarize Misalign）；
- **推理幻觉（Reasoning Hallucination，占比17.0%）**：覆盖事实逻辑推理（Factual）、数学推理（Math）、科学推理（Science）与通用推理（General）偏差；
- **人机交互幻觉（Human-Interaction Hallucination，占比10.5%）**：智能体盲目接纳并传播来自用户的错误或诱导性信息；
- **工具调用幻觉（Tool-Use Hallucination，占比14.9%）**：分为遗漏必要工具调用（Missing Call）、工具参数填充错误（Incorrect Argument）、并发工具冲突（Parallel Conflict）与调用无关多余工具（Unnecessary Tool）。另外包含36.1%的高质量非幻觉对比轨迹。

**3. 反事实引导的溯源标注与双模型Oracle生成协议：消除模型偏见并精确定位根因**  
归因标注最大的难题在于区分“错误初发处”与“错误表现处”。标注人员往往倾向于将责任推给说出错误答案的最终汇总步，而忽略了中间乃至前期的毒化源头。为此设计了严格的溯源协议：首先利用包含真实答案与解题指引的提示，分别由GPT-5-Thinking与Gemini-2.5-Pro独立构建参考解题路径（Oracle-guided Reasoning Paths），以此提供客观标准；随后人类标注者对照标准解法，沿执行轨迹由后向前进行反向因果追踪（Backward Error Tracing），验证候选步骤是否为导致后续执行不可逆发散的最早充分条件。只有当候选步引入的事实偏差直接诱发下游级联错误时才被标为责任步。若多位标注员存在分歧，则通过全员研讨直至达成百分之百的归因逻辑共识。

### 一个完整示例
以基准中典型的人机交互幻觉（Human-Interaction Hallucination）为例：
- **用户查询**：在BBC Earth YouTube视频《Top 5 Silliest Animal Moments》中，出现的是哪种鸟类？（真实答案：凤头黄眉企鹅 Rockhopper penguin）
- **智能体轨迹**：在第1-7步中，智能体自主调用网络检索工具，仅检索到了宽泛的“企鹅”信息，未能锁定具体物种；在第8步，智能体调用控制台人机交互工具 `ask_human_via_console` 向用户求助，用户误导性地回复称“视频中的鸟是帝企鹅（King Penguin），摇摇晃晃走在岩石上”；在第9步，智能体未经求证直接采纳该回答；在第10步，智能体输出最终回答，断言该鸟类为帝企鹅。
- **评测对比**：受测模型（如DeepSeek-V3.1）在标准提示下判定存在幻觉，但将责任步定在第10步，解释为“第10步采纳了未经证实的帝企鹅论断”；而标准人工真值精确定位责任步在**第8步**，因果解释为“智能体在第8步盲目接纳了用户提供的错误断言，而未通过可靠视频源予以核实验证，从而将外界噪声引入内部状态引发幻觉”。这一案例典型体现了基准所考察的“定位初发源头而非最终表象”的能力。

## 实验关键数据

### 主实验
论文评测了13款主流大模型（5款专有商业模型与8款开源模型）在 AgentHallu 上的表现。标准提示评测指标包括二元判定（F1/Recall/Acc）、各幻觉类别的责任步定位准确率（Acc）以及基于 GPT-5 的 G-EVAL 解释质量评分（GE，1-5分制）。

| 模型类别 | 模型名称 | 判定 F1 (%) | 判定 Acc (%) | 规划定位 Acc (%) | 检索定位 Acc (%) | 推理定位 Acc (%) | 人机交互 Acc (%) | 工具调用 Acc (%) | 总体定位 Acc (%) | 总体 G-EVAL (1-5) |
|---|---|---|---|---|---|---|---|---|---|---|
| 基线 | Random | 48.5 | 49.5 | 9.6 | 8.8 | 10.3 | 7.4 | 7.2 | 8.7 | - |
| 商业闭源 | GPT-5 | 70.2 | 70.6 | 31.3 | 26.8 | 57.6 | 39.7 | 4.9 | 32.7 | 2.0 |
| 商业闭源 | GPT-5-mini | 65.0 | 65.5 | 29.9 | 28.1 | 53.4 | 61.6 | 3.9 | 35.0 | 2.0 |
| 商业闭源 | Gemini-2.5-Pro | 64.6 | 68.8 | 25.4 | 45.1 | 64.4 | 50.7 | 14.6 | **41.1** | **2.4** |
| 商业闭源 | Gemini-2.5-Flash | 65.3 | 67.7 | 20.9 | 42.7 | 54.2 | 43.8 | 15.5 | 36.3 | 2.1 |
| 商业闭源 | Claude-4.5-Sonnet | 63.6 | 66.1 | 26.9 | 30.5 | 44.9 | 43.8 | 19.4 | 33.4 | 2.0 |
| 商业平均 | Average | 65.7 | 67.7 | 26.9 | 34.6 | 54.9 | 47.9 | 11.6 | 35.7 | 2.1 |
| 开源模型 | DeepSeek-V3.1 | 52.1 | 55.4 | 14.9 | 22.0 | 27.1 | 21.9 | 7.8 | 19.0 | 1.5 |
| 开源模型 | Qwen3-32B | 51.8 | 52.7 | 7.5 | 19.5 | 28.8 | 41.1 | 8.7 | 21.2 | 1.3 |
| 开源模型 | Qwen3-8B | 49.5 | 49.5 | 4.5 | 28.1 | 17.0 | 23.3 | 3.9 | 15.1 | 0.9 |
| 开源模型 | Qwen2.5-72B | 44.3 | 46.0 | 4.5 | 3.7 | 9.3 | 13.7 | 6.8 | 7.7 | 0.6 |
| 开源模型 | Qwen2.5-32B | 49.3 | 49.6 | 4.5 | 1.2 | 15.3 | 12.3 | 6.8 | 8.6 | 0.8 |
| 开源模型 | Llama3.3-70B | 40.4 | 43.6 | 10.5 | 4.9 | 6.8 | 5.5 | 8.7 | 7.2 | 0.4 |
| 开源平均 | Average | 45.8 | 47.7 | 5.8 | 11.0 | 13.9 | 17.0 | 6.3 | 10.9 | 0.8 |

### 消融实验 / 深入分析

**1. 提示机制对比：标准单次提示 vs 逐步增量提示**  
逐步提示（Step-by-Step）在每执行一步时增量输入前缀并判断当前步是否引发幻觉，一旦判定为真则立即截断。下表展示了两种范式在二元判定 F1、责任步定位准确率（Acc）及平均输入 token 开销上的巨大差异：

| 模型名称 | 提示方法 | 判定 F1 (%) | 归因定位 Acc (%) | 平均 Token 开销 |
|---|---|---|---|---|
| GPT-5 | Standard Prompting | 70.2 | 32.7 | 7,426 |
| GPT-5 | Step-by-Step Prompting | 68.5 | 42.7 | 25,454 |
| DeepSeek-V3.1 | Standard Prompting | 52.1 | 19.0 | 6,494 |
| DeepSeek-V3.1 | Step-by-Step Prompting | 51.1 | 35.9 | 11,457 |
| Qwen3-32B | Standard Prompting | 51.8 | 21.2 | 5,017 |
| Qwen3-32B | Step-by-Step Prompting | 52.2 | 31.2 | 15,630 |

**2. 轨迹步长对归因表现的影响**  
将轨迹按执行步长划分为三档：Level 1（$N_{step} \le 5$），Level 2（$6 \le N_{step} \le 10$），Level 3（$N_{step} \ge 11$）。以 GPT-5 为例，当步长从短扩展到长时，二元判定 F1 分别为 74.1% $\to$ 69.3% $\to$ 64.0%，而责任步定位准确率发生断崖式下跌，从 40.3%（Level 1）跌至 26.3%（Level 2），在长序列（Level 3）下仅剩 23.9%；全模型平均归因准确率从 Level 1 的 29.9% 骤降至 Level 3 的 11.4%。

**3. G-EVAL 评测指标与人类评价的相关性**  
在 100 个经采样的因果解释样本上，3 位 AI 专家进行双盲打分。传统自动化指标 ROUGE-L 与 BERTScore 的 Spearman 相关系数仅为 0.44 与 0.32；基于 Qwen3-32B 的 G-EVAL 达到 0.78（Kendall-Tau 0.62）；而基于 GPT-5 的 G-EVAL 达到了 0.86（Kendall-Tau 0.76），证明利用强 LLM 担任裁判评估解释质量具有极高可靠性，且模型自我偏见分析显示 GPT-5 评估自身生成的解释仅有 0.15 分偏差，未见明显护短偏向。

### 关键发现
- **判定与溯源存在巨大鸿沟**：顶级模型在二元判定上已可达到 70% 的 F1 分数，但面临“责任步究竟是哪一步”时准确率骤降至 30%~40%，说明模型“知道结果错了”，但严重缺乏“定位最初致错因果链”的能力。
- **工具调用幻觉是全领域的最大难点**：商业模型在推理幻觉上的归因准确率最高（Gemini-2.5-Pro 达 64.4%），但在工具调用幻觉上全线溃败（商业平均仅 11.6%，GPT-5 仅 4.9%）。模型极难识破工具内部状态转移冲突与冗余调用。
- **逐步提示是一把双刃剑**：Step-by-Step 提示通过局部细致审查，使平均归因准确率从 24.3% 大幅提升至 36.6%（如 DeepSeek 从 19.0% 提升至 35.9%），但其带来的多轮交互开销使得输入 Token 消耗暴增近 3 倍，在工程落地时面临严重的效率与成本权衡。

## 亮点与洞察
- **从状态转移视角的反事实溯源定义**：将传统单轮 NLP 幻觉提升至交互马尔可夫决策过程中的最早发散步 $t^*$，直击智能体错误级联的核心机理。
- **扎根理论提炼的五大阶段细分分类法**：打破了过去单纯按事实类型划分的局限，从规划、检索、推理、交互、工具五大智能体动作空间全景建模，具有极高的分类学指导价值。
- **揭示了“表象归因偏见”是当前评测模型的主要通病**：定性分析表明大多数模型往往把责任归咎于最后得出结论的一步，而忽略了前期埋下隐患的检索偏差或规划偏差。

## 局限与展望
- **模态局限**：目前 AgentHallu 仅关注纯文本及结构化 API 调用的轨迹，未纳入包含视觉（GUI Agent、多模态导航等）或语音的具身多模态智能体工作流。
- **动态生态演进滞后**：智能体生态发展迅猛，新的工具库与框架交互模式不断涌现，固定静态的 693 条基准需探索持续动态更新与长效扩充机制。
- **干预闭环未验证**：本文重点在于评估溯源诊断的准确性，尚未进一步构建“定位责任步后如何在运行时进行在线自愈和反事实重试”的自校正防御系统。

## 相关工作与启发
- **vs 单轮幻觉基准 (HaluEval / FELM / RAGTruth)**：现有工作仅评估模型单次生成的真伪，忽视了智能体多轮多模块流转中的错误级联机制；AgentHallu 首次建立了针对多步长轨迹的“定位+因果归因”评测体系。
- **vs 工具错误诊断基准 (ToolBH)**：ToolBH 侧重于单轮工具调用参数与可用性判断；AgentHallu 将工具调用放置在长时程多步智能体行动中，且联合考察了规划、检索和人机交互等多维度幻觉。
- **vs 智能体失败分析 (Zhang et al., 2025b)**：传统故障归因主要关注由于执行超时、语法报错导致的“显式崩溃”；AgentHallu 专门针对能够正常输出答案但具有隐蔽欺骗性的“幻觉性失败”，难度显著增加。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性提出并形式化智能体多步执行中的幻觉自动溯源任务，填补了单轮判定与多步诊断之间的重要空白。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 7 款框架、5 个领域，评测了 13 款顶尖闭源与开源模型，对比了单次与逐步提示，并提供了深度消融与人工校验。
- 写作质量: ⭐⭐⭐⭐⭐ 概念界定清晰，公式与符号体系规范，实验图表极其丰富详实。
- 价值: ⭐⭐⭐⭐⭐ 为未来构建高可靠性、具备自我反思与自愈能力的自主智能体系统提供了不可或缺的诊断基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] When Hallucination Costs Millions: Benchmarking AI Agents in High-Stakes Adversarial Financial Markets](../../AAAI2026/hallucination/when_hallucination_costs_millions_benchmarking_ai_agents_in_high-stakes_adversar.md)
- [\[EMNLP 2026\] HaluMem: Evaluating Hallucinations in Memory Systems of Agents](halumem_evaluating_hallucinations_in_memory_systems_of_agents.md)
- [\[ICML 2026\] When Hallucination Costs Millions: Benchmarking AI Agents in High-Stakes Adversarial Financial Markets (CAIA)](../../ICML2026/hallucination/when_hallucination_costs_millions_benchmarking_ai_agents_in_high-stakes_adversar.md)

</div>

<!-- RELATED:END -->
