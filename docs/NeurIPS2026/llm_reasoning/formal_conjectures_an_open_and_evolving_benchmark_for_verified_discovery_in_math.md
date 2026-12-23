---
title: >-
  [论文解读] Formal Conjectures: An Open and Evolving Benchmark for Verified Discovery in Mathematics
description: >-
  [NeurIPS2026][其他/形式化数学] 针对现有形式化数学基准面临的数据污染、数值答案浅层验证和迅速饱和问题，DeepMind联合帝国理工等提出开源动态基准Formal Conjectures，收录2615个Lean 4数学命题（含1029个前沿未解决猜想与836个已证明题目），引入answer(sorry)求解机制、三级形式化错误分类学及冻结测试集FC100，构建严格可扩展的AI数学推理与猜想发现评估信号。
tags:
  - "NeurIPS2026"
  - "形式化数学"
  - "自动定理证明"
  - "Lean 4"
  - "数学猜想发现"
  - "评测基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Formal Conjectures: An Open and Evolving Benchmark for Verified Discovery in Mathematics

**会议**: NeurIPS 2026  
**arXiv**: [2605.13171](https://arxiv.org/abs/2605.13171)  
**论文**: [https://arxiv.org/abs/2605.13171](https://arxiv.org/abs/2605.13171) [https://openreview.net/forum?id=YcOzhUo7z3](https://openreview.net/forum?id=YcOzhUo7z3)  
**代码**: [https://github.com/google-deepmind/formal-conjectures](https://github.com/google-deepmind/formal-conjectures)  
**领域**: Reasoning  
**关键词**: 形式化数学、自动定理证明、Lean 4、数学猜想发现、评测基准  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math/](https://papernotes.org/NeurIPS2026/llm_reasoning/formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math/)  

## 一句话总结

本文提出基于 Lean 4 与 Mathlib 的开源演进式形式化数学基准 Formal Conjectures，包含 2615 个数学命题（1029 个未决科研猜想与 836 个已解题目），通过解耦答案发现与证明验证的 `answer(sorry)` 机制和形式化错误审校流水线，为评估大模型与定理证明器的真实数学发现能力提供了零污染检验基准。

## 研究背景与动机

随着神经自动定理证明（Automated Theorem Proving, ATP）和基于大语言模型的复杂推理技术飞速发展，评估 AI 系统在前沿数学研究能力的基准正面临严重瓶颈。现有数学推理评测主要存在四大固有缺陷：一是数据泄漏严重，随着 MiniF2F、PutnamBench、FormalMATH 等基准的题解公开散落于互联网，模型往往凭借记忆而非通用推理取得虚高成绩；二是评估私密化，部分团队为防止泄漏将评估集完全闭源（如 FrontierMath、Humanity's Last Exam），阻碍了开放可复现的学术研究；三是成功判定过度简化，许多非形式化基准仅检验一个最终数值答案或短字符串，完全无法捕获数学证明中环环相扣的多步严格逻辑推导；四是基准迅速饱和，如 MiniF2F 在 AlphaProof、Seed-Prover、Goedel-Prover 等新一代系统冲击下解题率已突破 99%，奥数级题目已无法有效测量当前 AI 在前沿科研探索中的推理上限。

这种评测危机的核心矛盾在于：要在不妥协客观可验证性的前提下评估研究级推理，必须同时保证「解法在训练语料中绝对不存在（零污染）」和「证明推导能被计算机底层毫无争议地机器核验」。虽然已有人尝试收集非形式化未解数学难题，但缺乏自动裁决手段；而在形式化系统中，将高度抽象的前沿数学命题精确形式化而不引入致命语义偏差，本身存在巨大的技术门槛。

本文的切入角度是直接面向未解决的真实数学猜想，并借助当前最大形式化数学库 Mathlib 与 Lean 4 严格内核构建开放协同的测试平台。**核心 idea：将前沿数学界未解决猜想与已知定理统一形式化为 Lean 4 命题集合，设计解耦答案求解与多步证明的 `answer(sorry)` 语法机制，并依托社区协同与 AI 证明/证伪审计建立形式化质量闭环，以此构造零污染且机器可验的科研级数学发现基准。**

## 方法详解

### 整体框架

Formal Conjectures 的设计涵盖了从数学问题采集、形式化语法封装、协同质量审计到标准化冻结评测的完整闭环。整体流程自顶向下分为四个核心阶段：

1. **问题汇集与分层分类**：从 Erdős Problems、Kourovka 算子群论未决问题集、维也纳开放量子问题集、OEIS、学术期刊及 arXiv 预印本等权威来源筛选出 2615 个命题，分为主挑战（1029 个前沿未决猜想）与次挑战（836 个已解题目及 750 个辅助测试/API 命题），并使用 `@category` 和 AMS 数学学科标签多维标注。
2. **Lean 4 规范化形式表达**：针对含未知数或未知真值的探索性命题，设计 `answer(sorry)` 自定义宏与语法项，使求解系统既能填补具体数值或真值猜想，又能无缝承接 Lean 内核的类型检查与证明验证。
3. **前置补丁与形式化纠错审计**：针对 Mathlib 缺乏的部分前沿定义，建立 `FormalConjecturesForMathlib` 暂存目录反哺上游；针对形式化过程中的翻译偏差，提出包含翻译级、欠说明级、源文本级的 3 级 6 类错误分类学，并依托形式化单元测试和定理证明系统（如 AlphaProof）的定期试跑进行反馈修复。
4. **冻结子集与标准化内核判定**：发布版本化快照及固定的 100 题子集（FC100OpenSet1 与 FC100SolvedSet1），由 Lean 4 核心微内核根据严格类型论在无 `sorry` 前提下判定解法合法性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多源数学问题采集<br/>Erdős、Kourovka、量子问题、arXiv"] --> B["问题分层标注与定义补齐<br/>@[category]、AMS标签、ForMathlib暂存库"]
    B --> C["Lean 4 形式化建模<br/>answer(sorry) 求解与证明双层解耦"]
    C --> D["三级形式化纠错与审计流水线<br/>测试断言、同行评审、AI证伪与反馈"]
    D --> E["双轨评估与冻结子集验证<br/>FC100OpenSet1 (发现) / FC100SolvedSet1 (形式化)"]
    E --> F["Lean 4 微内核严格机验<br/>无 forbidden axioms 的客观二元裁决"]
```

### 关键设计

**1. 问题分层与属性标注机制：兼顾零污染前沿探索与基础自动形式化**

为了提供清晰且可分级测量的能力阶梯，基准未将目光局限于单一难度，而是明确划分出两大任务轨道。主轨道为 1029 个未决科研猜想（`research_open`），这些猜想由于人类数学界至今未曾攻克，天然具备绝对的零污染保证，模型无法从任何网络抓取语料中检索答案，任何被 Lean 4 内核接受的证明都直接等价于全新的数学科研突破；次轨道为 836 个已解科研题目（`research_solved`），用于评测大模型将非形式化证明逻辑转化为 Mathlib 兼容 Lean 4 严密证明的自动形式化能力。

在命题元数据上，基准设计了显式的 `@category` 属性系统：除上述两类外，还包含 128 个用于基础能力校准的教科书级题目（`textbook`）、155 个定义基础性质引理（`API`）以及 467 个边界条件测试命题（`test`）。同时引入 AMS（American Mathematical Society）分类标签，涵盖数论（1545 篇）、组合数学（923 篇）、量子理论（174 篇）、线性代数与矩阵论（140 篇）、代数几何（80 篇）等 10 余个数学子学科。这种分层设计使得评测者既能考察最高维度的真实发现能力，又能探查模型在各基础数学概念上的语法与推导下限。

**2. answer(sorry) 宏与解耦证明范式：统一值发现与逻辑推导**

许多顶尖数学问题并非简单的「证明命题 $P$ 成立」，而是需要探求极值、阈值或结构解（例如「满足性质 $P(n)$ 的最小自然数 $n$ 是多少？」），或者问题本身是非判断题（例如「$P$ 是否恒成立？」）。传统形式化定理直接在命题中硬编码答案，这在开放猜想中既不可能实现，也会在评测中向模型泄漏目标值。针对这一痛点，基准实现了基于 Lean 4 项精化（term elaborator）机制的自定义项语法 `answer(sorry)`：

$$
\text{theorem smallest\_n} : \operatorname{IsLeast} \{n : \mathbb{N} \mid P(n)\} \ \mathbf{answer(sorry)} := \text{by sorry}
$$

该设计具备三个关键技术优势：第一，语法级明确分离了「解的发现」与「解的证明」，评测系统可以在评估已解题目时通过正则表达式或 AST 元数据动态遮蔽真实解（如将已知答案 `answer(42)` 自动重写回 `answer(sorry)`），避免解法泄漏；第二，防御 Lean 隐式类型推断漏洞，例如若仅写 $1/2 \times 2 = \text{sorry}$，Lean 默认会根据两端综合推导类型，填入自然数 $0$ 或有理数 $1$ 均可能被误判成立，而 `answer( )` 宏延迟了等式类型解析，强制 Lean 先行固定左侧类型；第三，支持命题真值猜想，对于未知真值问题，框架使用等价模式：

$$
\text{theorem is\_P\_true} : \mathbf{answer(sorry)} \leftrightarrow P := \text{by sorry}
$$

模型必须将占位符主动替换为 `True`（代表猜想成立并需完成证明）或 `False`（代表猜想不成立并需构造反例/证伪）。

**3. 三级形式化错误分类学与协同审计闭环：确保形式化保真度**

在无现成形式化证明参考的情况下，前沿数学命题极易发生形式化走样（Misformalization），即形式化代码与数学家原始意图不一致。为此，本文建立了系统性的三级六类错误分类体系：
1. **翻译级错误（Translation）**：自然语言表述精确，但形式化转化出错。细分为语法解析失误（Syntactic，如括号优先级错误）、语义映射失误（Semantic，如忽视 Lean 自然数减法的截断截零特性、量词漏圈定在多项式非零系数 support）、形式歪曲（Misrepresentation，如漏掉非平凡假设或将存在量词放错作用域）。
2. **欠说明级错误（Underspecified）**：原文存在领域隐式惯例（Implicit conventions），如解析数论中默认「对充分大的 $N$ 成立」或图论中省略「诱导子图（induced subgraph）」限制。
3. **源文本级错误（Source）**：原文献本身存在瑕疵，包括文献流传中的转写错误（Reporting）与数学真错误（Mathematical）。

为消除这些错误，基准引入了双向协同防护策略：一方面推行「基于测试的定义构建（test-based design）」，为每个新概念同步构建配套测试命题（目前测试命题与 API 命题占比达 23.8%）；另一方面利用先进证明器（如 AlphaProof）定期在全库进行自动化巡检。若 AI 极度轻松地推导出一个长期未决猜想，或者证伪了被普遍认同的命题，通常意味着该形式化存在漏洞，从而反向触发人类专家介入修正并向学术界（如 Erdős 课题维护方）反馈澄清。

**4. 冻结评估集与 Lean 内核级客观裁决：确保评测严密性与版本可比性**

针对开源仓库持续演进、Mathlib 依赖升级可能导致历史 baseline 漂移的问题，基准制定了严格的版本快照命名规则（`bench-vNN-lean4.XX.YY`），并将问题集版本与 Lean 编译器/Mathlib 工具链版本解耦。在此基础上，官方冻结并打包了两个核心评估子集（各 100 题）：
- **FC100OpenSet1**：随机抽取的 100 个开放科研猜想，构成当前的绝对零基线前沿测试集；
- **FC100SolvedSet1**：随机抽取的 100 个科研已解问题，用于检验模型对长链条已知证明的形式化转化。

所有解法的有效性直接通过 Lean 4 微内核运行判定。内核仅基于构造性类型论检查项的合法性，完全禁止使用包含 `sorry` 在内的非法公理。这种二元评判彻底摒弃了传统大模型评测中依赖人工标注或 LLM-as-a-judge 带来的主观偏差。

## 实验关键数据

### 主实验

基准在冻结子集 `FC100SolvedSet1` 上对比了目前业界最具代表性的形式化推理系统，包括不同搜索计算预算下的 AlphaProof（基于树搜索架构，在 v6e TPU 上评测）以及 DeepMind 开发版定理证明智能体（DM Prover Agent）。

| 系统 / 评测配置 | 算力规模 / 搜索预算 | 单题推演成本 (估计) | FC100SolvedSet1 解决率 (%) |
|---|---|---|---|
| AlphaProof (低算力) | 1,000 simulations (2 attempts) | ~0.1 TPU-hours (v6e) | 45.0% |
| AlphaProof (中算力) | 16,000 simulations (2 attempts) | ~1.6 TPU-hours (v6e) | 50.0% |
| DM Prover Agent (dev) | 自适应多步智能体搜索策略 | 约 $100 / 问题 | **66.0%** |
| 理论零污染下界 (任意模型) | 任意未微调或微调基准模型 | 零提示词或零样本基线 | 0.0% (在 FC100OpenSet1 上) |

### 消融与质量统计实验

作者深入统计了代码库维护期间已修复的 291 处科研级形式化错误分布，以及库中不同类别命题的形式化证明覆盖率。这些数据客观揭示了当前科研级形式化数学面临的核心瓶颈。

| 错误层级 (Level) | 细分错误类型 (Category) | 修复案例数 | 所占比例 (%) | 典型代表案例 |
|---|---|---|---|---|
| Translation (翻译级) | Syntactic (语法解析失误) | 9 | 3.09% | 括号结合律错误导致极限作用域漂移 |
| Translation (翻译级) | Semantic (语义映射失误) | 103 | 35.40% | 忽略 Lean 自然数 0 点取值与截断减法 |
| Translation (翻译级) | Misrepresentation (命题歪曲) | 140 | **48.11%** | 遗漏原文献前提假设或量词范围倒置 |
| Underspecified (欠说明级) | Implicit conventions (隐式惯例) | 23 | 7.90% | 遗漏数论极限大或子图诱导限定 |
| Source (源文献级) | Reporting (转写排版笔误) | 15 | 5.15% | 长期引述中的不等号或下标讹误 |
| Source (源文献级) | Mathematical (数学实质错误) | 1 | 0.34% | 原作者非形式化论述中的假命题 |

### 关键发现

- **算力扩展性明显**：在 FC100SolvedSet1 上，将 AlphaProof 的蒙特卡洛树搜索步数从 1k 扩展到 16k 时，解题率从 45.0% 稳步跃升至 50.0%，显示该基准能敏锐反映算力放大带来的推理增益。
- **智能体架构展现代际优势**：深度集成启发式推理的 DeepMind Prover Agent 达到了 66.0% 的解决率，大幅超越单纯依赖基础树搜索的 AlphaProof（50.0%），说明更强的大模型宏观推导与策略调用能力在复杂数学形式化中起主导作用。
- **开放猜想严守零基线**：在 FC100OpenSet1 上，所有现有系统当前的解决率均为 0%，展现了其作为衡量真实科研数学突破的坚固前沿性；而在整个开放库的历史演进中，基准已经协助人类数学家与 Aristotle、AlphaProof 等工具成功攻克并验证了多项真实猜想（例如 Erdős 124 猜想与 Sidon 子集问题），证实了其作为科研催化剂的现实价值。
- **形式化失误以命题歪曲为主**：在 291 例修复中，命题歪曲（48.11%）与语义映射失误（35.40%）合计占比超 83%，说明大模型与人类在将自然语言转化为 Lean 代码时最易犯的并非低级拼写或括号错误，而是对深层数学概念内涵及 Lean 基础代数系统的理解偏差。

## 亮点与洞察

- **构建了首个真正零污染的研究级形式化数学基准**：通过将 1029 个真正的未解决科研猜想纳入核心评测，从根本上杜绝了当前评测界普遍头疼的数据污染与答案记忆作弊，树立了完全客观的科学突破标尺。
- **首创 answer(sorry) 求解与证明解耦机制**：巧妙运用 Lean 4 自定义 term elaborator 宏，不仅防范了类型推导漏洞，更首次统一了「数值/猜想答案发掘」与「多步逻辑内核机验」的工程接口。
- **AI 系统与基准质量的双向审计闭环**：不仅用基准测 AI，更开创性地利用 AlphaProof 等证明器在库内跑出的「异常容易证明」或「反例成立」来反查并清洗形式化代码漏洞，将形式化基准维护带入自动化时代。

## 局限与展望

- **学科覆盖受限于 Mathlib 发展进度**：当前基准命题高度集中于数论（1545 篇）和组合数学（923 篇），在拓扑、偏微分方程、高维几何等前沿领域的覆盖度仍受制于 Mathlib 对应底层理论的完备程度。
- **形式化保真度与修正成本**：虽然有测试集与 AI 巡检，未解决猜想在未得到完整证明前仍可能隐匿极其微妙的形式化偏差；一旦上游版本更新或纠错，可能对长周期的跨版本对比带来一致性挑战。
- **高昂的评测推理开销**：在 Lean 4 环境中执行高深度树搜索和交互式形式化验证需要强大的编译集群与算力支撑，普通学术机构复现大规模评测仍面临计算成本壁垒。

## 相关工作与启发

- **vs FrontierMath / Humanity's Last Exam**：后者依赖专家构造且主要采用最终数值匹配或黑盒私密评测，缺乏多步严格逻辑的自动全链条核验；Formal Conjectures 全面形式化并开源，直接由 Lean 4 严格内核判别，杜绝答案猜解。
- **vs MiniF2F / PutnamBench**：MiniF2F 面向高中奥数且已近饱和（>99%），PutnamBench 面向本科数学竞赛且正被快速攻克；Formal Conjectures 跨越至未解科研级数学与猜想探索，构筑了当前不可逾越的推理上限。
- **vs SorryDB / FATE**：SorryDB 侧重于常规工程性定理填补，FATE 局限于代数领域特定难度梯度；Formal Conjectures 跨越 10 余个数学大类，提供包含开放猜想与自动形式化双轨的演进生态。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次建立大规模开放未解数学猜想的 Lean 4 形式化基准，设计了优雅的 `answer(sorry)` 解耦机制。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 2615 个命题的大规模语料分析，详尽解构 291 例形式化错误，并在冻结子集上完成了顶级证明器的全面定量基线测定。
- 写作质量: ⭐⭐⭐⭐⭐ 论述清晰严谨，形式化错误分类学极具启发性，附录案例代码详实。
- 价值: ⭐⭐⭐⭐⭐ 极大推动了形式化数学与 AI 自动科学发现的前沿结合，是连接形式化社区与现代大模型推理的重要里程碑。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] FATE: A Formal Benchmark Series for Frontier Algebra of Multiple Difficulty Levels](../../ICLR2026/llm_reasoning/fate_a_formal_benchmark_series_for_frontier_algebra_of_multiple_difficulty_level.md)
- [\[NeurIPS 2025\] RealMath: A Continuous Benchmark for Evaluating Language Models on Research-Level Mathematics](../../NeurIPS2025/llm_reasoning/realmath_a_continuous_benchmark_for_evaluating_language_models_on_research-level.md)
- [\[NeurIPS 2026\] LLMs Improving LLMs: Agentic Discovery for Test-Time Scaling](llms_improving_llms_agentic_discovery_for_test_time_scaling.md)
- [\[NeurIPS 2026\] ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation](ecg_reasoning_benchmark_a_benchmark_for_evaluating_clinical_reasoning_capabiliti.md)
- [\[ICLR 2026\] Mathesis: Towards Formal Theorem Proving from Natural Languages](../../ICLR2026/llm_reasoning/mathesis_towards_formal_theorem_proving_from_natural_languages.md)

</div>

<!-- RELATED:END -->
