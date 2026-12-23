---
title: >-
  [论文解读] Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification
description: >-
  [ICLR 2027][LLM评测][HorizonMath] 本文提出包含 113 道以未解研究问题为主的数学基准 HorizonMath 及配套开源自动验证框架，借助「生成器-验证器鸿沟」无需形式化证明或人工评审即可自动化评测前沿模型的数学发现能力，并在评测中实际发现了 6 个新研究结果。 大语言模型与 AI 智能体在数…
tags:
  - "ICLR 2027"
  - "LLM评测"
  - "HorizonMath"
  - "数学发现"
  - "自动验证"
  - "生成器-验证器鸿沟"
  - "推理评测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_evaluation/measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_evaluation/measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification

**会议**: ICLR 2027  
**arXiv**: [2603.15617](https://arxiv.org/abs/2603.15617)  
**OpenReview**: [https://openreview.net/forum?id=W98s9QNzlX](https://openreview.net/forum?id=W98s9QNzlX)  
**代码**: [https://github.com/ewang26/HorizonMath](https://github.com/ewang26/HorizonMath)  
**领域**: LLM评测  
**关键词**: HorizonMath, 数学发现, 自动验证, 生成器-验证器鸿沟, 推理评测  
**网页版**: [https://papernotes.org/ICLR2027/llm_evaluation/measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver/](https://papernotes.org/ICLR2027/llm_evaluation/measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver/)  

## 一句话总结
本文提出包含 113 道以未解研究问题为主的数学基准 HorizonMath 及配套开源自动验证框架，借助「生成器-验证器鸿沟」无需形式化证明或人工评审即可自动化评测前沿模型的数学发现能力，并在评测中实际发现了 6 个新研究结果。

## 研究背景与动机
大语言模型与 AI 智能体在数学和科学推理上的能力进展迅速，FunSearch、AlphaEvolve 以及前沿推理模型已在组合数学、几何、数论与理论物理中取得多项真实研究突破。然而，现有的数学基准大多停留在「解题（problem-solving）」而非「发现（discovery）」层面：从已饱和的 GSM8K、MATH，到更高难度的 GPQA、HARDMath 以及 OlympiadBench、IMO-Bench、MathArena 等竞赛类基准，评测对象全都是人类已有标准答案的题目。这种范式的天花板天然被锁定在已知人类知识之内，既难以避免训练数据污染，也无法衡量模型能否产出文献中尚不存在的新数学贡献。

要直接评测未解数学问题，传统路径长期受阻于验证成本。近年来虽出现了若干研究级基准，但普遍面临规模化与开放性瓶颈：例如 FrontierMath 及其 14 题的 Open Problems 子集将题目与验证器设为闭源付费访问；IMProofBench（39 题）与 First Proof（10 题）以自然语言证明为核心，严重依赖领域专家人工批改，难以快速复现与高频迭代；而 Erdős Problems 或 Optimization Constants 等开放问题库又缺乏标准化的自动评测脚手架。与此同时，近期的编程智能体与高精度数值计算工具已经能够支持大规模搜集文献中的开放问题，并对特定类型的数学对象执行廉价而确定的程序化检验。

本文正是抓住数学研究中的「生成器-验证器鸿沟（generator-verifier gap）」——即存在一大类研究问题，构造或发现答案极难，但检验候选答案是否成立却只需廉价的确定性计算。通过聚焦不需要自然语言形式化证明的显式数学对象（闭式表达式、改进已知界限的构造、满足特定性质的存在性对象），可以将评测彻底自动化并开源共享。**核心 idea：构建以未解文献问题为主体的 HorizonMath 基准，将每道题统一为可执行 Python 解函数，并结合 LLM 合规审查与三类确定性数值/约束验证器，实现抗污染、可扩展、开源的数学发现自动评测。**

## 方法详解

### 整体框架
HorizonMath 将「从文献构建开放问题库」与「自动化评测候选解」整合为一套完整的开源评测管线。数据侧先通过带检索能力的编码智能体与人类专家迭代筛选出 113 道跨 8 个数学与物理子领域的题目并划分为 4 个可解性层级；评测侧要求模型输出自包含的 `def proposed_solution()` Python 函数，先经由基于 LLM 的合规审查器过滤数值拟合、截断级数等违规作弊操作，再路由至高精度数值比对、基线界限打分或结构约束校验三种确定性验证模式之一，输出客观的通过/改进指标。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["数学研究文献<br/>8 大领域开放问题"] --> B["问题筛选与分层设计<br/>AI 初筛 + 专家精炼，113 题分 4 级"]
    B --> C["模型生成候选解<br/>def proposed_solution()"]
    C --> D["可执行规范与合规审查<br/>mpmath/JSON 约束 + LLM 过滤违规操作"]
    D -->|违规| E["判为不合规并拒绝"]
    D -->|合规| F["三模式确定性自动验证<br/>数值比对 / 基线改进 / 存在性校验"]
    F --> G["评测结果与候选新发现<br/>通过率、相对提升、专家复核"]
```

### 关键设计

**1. 问题筛选与分层设计：以低成本构建抗污染、覆盖多领域的研究级题库**

过去的研究级数学基准几乎完全依赖专家从零手写，构建成本极高且题量有限。HorizonMath 采用「智能体初筛 + 专家精炼」的协作流程：先让具备网页搜索能力的 Codex 和 Claude Code 从期刊、会议论文、教材和 arXiv 预印本中广泛搜集候选开放问题，再由具相关子领域背景的作者团队逐题筛选，确保每道题满足四项原则——要求明确数学对象而非自然语言证明、可通过确定性计算客观验证、无法被常规符号代数或数值搜索算法直接求解、且具有真实科研价值。最终形成的 113 道题横跨数论、特殊函数、统计力学、离散几何、组合数学、谱理论、连续介质物理与编码理论 8 个领域。

为了在「几乎全军覆没」的未解难题中依然保留区分度，数据集引入了 0 至 3 四个可解性层级（solvability level）。其中 Level 0 包含 10 道人类已有已知解的题目作为校准集（calibration tier），用来检验模型在同等格式与难度下的基本研究解题能力；其余 103 道为人类尚未解决的开放问题，按作者领域经验划分为 Level 1（有望用现有技术或近期能力解决）、Level 2（需要显著新洞察）和 Level 3（一旦解决即属重大突破）。由于 Level 1–3 的答案在文献中不存在，基准天然具备抗训练数据污染特性。

**2. 可执行规范与合规审查：防止模型借数值近似与禁止算子「钻空子」**

脱离自然语言证明转而采用程序化验证的最大风险，在于模型可能通过投机取巧绕过真正的数学发现——例如直接硬编码常数、用截断无穷级数或数值积分逼近目标值、或者用 PSLQ/梯度下降对参考数值做参数拟合。为此，HorizonMath 一方面在接口上强制所有模型输出自包含的 `def proposed_solution()` 函数，闭式问题返回 `mpmath` 符号表达式，构造问题返回 JSON 可序列化的离散对象（如格点、点集配置或邻接矩阵）；另一方面在题面中至多只提供目标值的 5 位有效数字作为推理锚点，既模拟真实科研中借助数值观察启发猜想的做法，又压缩直接拟合的空间。

对于闭式解问题，基准明确界定了允许的操作集合：仅限有理数、代数数、标准超越常数（$\pi, e$、欧拉常数 $\gamma$、卡塔兰常数 $G$）、初等函数以及 `mpmath` 中已定义的特殊函数；严禁未求值积分、无穷级数、极限、隐式定义、数值求根、数值积分与近似替代。所有候选代码在进入数值打分前，必须先通过基于 LLM（实验中采用 Gemini 3.1 Flash）的合规审查器（compliance checker），逐项检查是否存在违规运算或硬编码作弊，确保只有结构合法的候选解才能进入后续验证。

**3. 三模式确定性自动验证：按题型精准落地生成器-验证器鸿沟**

针对数学研究中三类不同形态的未解问题，评测管线设计了对应的三种确定性自动验证模式，避免了一刀切的打分偏差。第一类是闭式发现模式（`ground_truth_computable`）：验证器使用 `mpmath` 将模型给出的符号表达式计算到高精度，并与通过积分或级数展开预先算出的参考真值比对；当且仅当两者匹配至少 $\min(20, D)$ 位十进制有效数字（$D$ 为参考真值的已验证位数）时判定通过。作者也坦诚指出，匹配 20 位精度在逻辑上不构成严格形式化证明，但结合合规审查后已能构成极高置信度的数学猜想，大幅缩小人工复核范围。

第二类是界限改进模式（`benchmark_best_known`），面向全局最优解未知但存在文献最佳基线的优化与构造问题（如堆积密度、渐近上界常数）。验证器执行候选构造并计算目标指标，只有严格超越已发表的最佳基线才算通过，并按相对基线的提升幅度排序。第三类是存在性构造模式（`new_construction`），面向尚未找到目标离散对象的存在性问题（如未解阶数的 Hadamard 矩阵或正交拉丁方）；验证器不依赖基线比较，而是采用穷举式确定性约束检查器逐条核验所有必需结构性质，直接给出通过/失败判定。

## 实验关键数据

### 主实验
作者在 HorizonMath 全部 113 道题上以 pass@1 评测了 9 个前沿模型（5 个闭源模型与 4 个开源权重模型，开源模型配置最高推理强度与 128k 输出上限；仅对 GPT-5.4 Pro 首轮通过的未解题追加 1 次采样以探索更大基线提升）。下表汇总各模型在 10 道 Level 0 校准题、103 道 Level 1–3 未解题、全集通过率、平均输出 token、每解一题消耗的百万 token 数（Toks / Solve）以及被合规审查器拦截的违规解数量：

| 模型 | Level 0（/10） | 未解题 L1–3（/103） | 全集通过率（/113） | 平均输出 Tokens | Toks / Solve（M） | 违规被拒数 |
|------|----------------|--------------------|-------------------|----------------|------------------|----------|
| GPT-5.6 Sol Max | **7** | **6** | **11.5%（13）** | 37.1k | **0.322** | 16 |
| GPT-5.6 Sol xhigh (Codex) | 6 | 有进展 | — | 31.4k | 0.355 | 50 |
| GPT-5.4 Pro | 5 | 3（均为 L1） | 7.1%（8） | 40.6k | 0.573 | 43 |
| Gemini 3.1 Pro | 3 | 0 | 2.7%（3） | **22.2k** | 0.836 | 10 |
| Kimi K3 | 3 | 0 | 2.7%（3） | 48.4k | 1.821 | — |
| DeepSeek V4 Pro | 3 | 0 | 2.7%（3） | 61.8k | 2.328 | 6 |
| Claude Opus 4.6 | 3 | 0 | 2.7%（3） | 80.3k | 3.025 | 13 |
| GLM 5.1 | 2 | 0 | 1.8%（2） | 61.3k | 3.463 | 5 |
| Kimi K2.6 | 1 | 0 | 0.9%（1） | 58.9k | 6.656 | 4 |

> 注：原文图 4 与第 6 节明确给出 GPT-5.6 Sol Max 全集解出 13/113（11.5%，含 7 道 L0 与 6 道 L1–3），且与表 2 的 `37.1k × 113 / 0.322M ≈ 13.0` 一致；第 7.2 节正文提及的 15 题与图 4/表 2 略有出入，上表以第 6 节与表 2 为准。GPT-5.6 Sol xhigh (Codex) 在 L1–3 的确切分项数未在正文逐一列举，按表 2 推算全集约 10 题。

在未解研究问题上，GPT-5.4 Pro 在 Level 1 产出了 3 个经领域专家复核确认的新解：128 斜率薄三角形 Kakeya 问题的并集面积构造（超越 AlphaEvolve 的 $\approx 0.11481$ 与 Keich 的 $\approx 0.11921$）、对角 Ramsey 数渐近上界常数（改进 Gupta 等人 2024 年的 $c \approx 3.7992$）以及旋量范数椭圆积分 $I_0$ 的闭式解（Takahashi 2024）。GPT-5.6 Sol Max 不仅复现了上述 3 项结果，还进一步解决了 3 道 Level 2 难题：Airy 函数五阶矩 $a_5$、等功率 TE+TM 球模品质因子以及非共振 TM/TE 球模品质因子的闭式解，全部通过合规审查、高精度数值验证与专家复核。

### 消融实验
本文并非训练新模型的方法论文，而是通过细粒度的推理轨迹分析与难度分层剖析揭示前沿模型在研究级数学任务上的行为规律（下表综合原文表 3 与表 4，展示开源模型的策略切换频率与多模型在失败样本上的平均输出 token 随难度变化）：

| 模型 | 策略切换率（次/1k tokens）：L0 / L1 / L2 / L3（总计） | 失败样本平均输出 Tokens：L0 / L1 / L2 / L3 | 正确 vs 失败平均输出 Tokens |
|------|-----------------------------------------------------|-------------------------------------------|---------------------------|
| DeepSeek V4 Pro | 1.16 / 1.28 / 1.39 / 1.81（1.37） | 79.1k / 63.5k / 61.8k / 54.8k | 24.7k vs 63.0k |
| GLM 5.1 | 1.04 / 1.37 / 1.69 / 3.00（1.63） | 65.6k / 67.9k / 59.5k / 59.4k | 18.2k vs 62.1k |
| Kimi K2.6 | 1.45 / 1.55 / 1.86 / 3.41（1.84） | 60.9k / 53.7k / 60.6k / 64.1k | 43.5k vs 59.2k |
| Gemini 3.1 Pro | —（闭源轨迹不可见） | 31.3k / 24.3k / 22.1k / 19.9k | 16.3k vs 23.1k |
| Claude Opus 4.6 | —（闭源轨迹不可见） | 101.7k / 81.9k / 81.6k / 73.9k | 43.8k vs 82.4k |
| GPT-5.4 Pro | —（闭源轨迹不可见） | — | 30.1k vs 40.3k |
| GPT-5.6 Sol Max | —（闭源轨迹不可见） | — | 18.4k vs 39.9k |

### 关键发现
- **绝大多数前沿模型仍处于个位数水平，且存在显著的帕累托分化**：9 个模型中有 8 个总通过率低于 10%，仅 GPT-5.6 Sol Max 达到 11.5%；在「解题数 vs 平均输出 token」的帕累托前沿上，完全由 Gemini 3.1 Pro、GPT-5.6 Sol xhigh (Codex) 和 GPT-5.6 Sol Max 三个闭源模型占据，开源模型的每解百万 token 消耗（1.821M–6.656M）明显高于领先闭源模型（0.322M–0.836M）。
- **合规审查器是防止指标虚高的刚性防线**：大量看似通过初步数值比对的答案实为违规作弊（例如 GPT-5.6 Sol xhigh 被拒 50 次、GPT-5.4 Pro 被拒 43 次、GPT-5.6 Sol Max 被拒 16 次）；若缺少合规审查，仅凭数值吻合将严重高估模型的真实数学发现能力。
- **做对的推理更短、元策略占比更高，做错的并非死循环而是「频繁换路后提前放弃」**：所有模型在正确样本上的平均 token 数都远少于失败样本（如 GLM 5.1 为 18.2k vs 62.1k），且正确轨迹将更高比例的 token 投入规划、验证等元策略（DeepSeek V4 Pro 为 53.3% vs 48.3%，GLM 5.1 为 80% vs 67%，Kimi K2.6 为 80% vs 41%）。利用 $n$-gram 循环检测发现开源模型陷入重复死循环的比例仅 0%–1.0%；真正导致高难题目（L2→L3）失败的原因是策略切换率飙升（GLM 5.1 从 1.69 升至 3.00，Kimi K2.6 从 1.86 升至 3.41）的同时，多款模型在失败样本上的总 token 反而下降（DeepSeek V4 Pro 从 79.1k 降至 54.8k，Claude Opus 4.6 从 101.7k 降至 73.9k），说明模型面对极难开放问题时倾向于更早放弃。

## 亮点与洞察
- **精准切中「生成器-验证器鸿沟」**：避开形式化证明器（如 Lean）高昂的形式化门槛与人工审稿瓶颈，将未解数学问题限定在可程序化检验的三大对象类别，使研究级数学基准首次同时具备「未解抗污染、开源可复现、全自动验证」三大属性。
- **「AI 初筛 + 专家精炼」的基准构建范式**：借助 Codex/Claude Code 的检索与归纳能力大幅降低从海量文献发掘开放问题的人力成本，为后续物理、化学、理论计算机等学科构建开放发现基准提供了可复用的低成本管线。
- **五位有效数字锚点 + LLM 合规审查的防作弊组合**：既保留了真实数学研究中「看数值猜结构」的合理信息，又通过语义级代码审查封堵了数值拟合、截断级数与硬编码等捷径，对所有代码可验证基准的防 reward hacking 设计均有直接启发。
- **评测本身即科研产出**：HorizonMath 不是静态死题库，模型每通过一道未解题（如本文发现的 6 个经专家验证的新解），都直接构成可提交数学文献的候选新贡献，实现了评测与科学发现的正向闭环。

## 局限与展望
- **高精度数值匹配不等同于严格数学证明**：即便闭式表达式与参考值吻合至 20 位有效数字，在数学上仍只是高置信度猜想而非形式化定理，最终仍需人类专家或证明器补全证明。
- **LLM 合规审查器本身存在漏检与误杀风险**：用 Gemini 3.1 Flash 审查代码虽在当前实验中表现稳健，但面对更隐蔽的数值拟合技巧或非常规但合法的数学构造时，仍可能出现假阳性或假阴性，无法完全取代专家复核。
- **问题形态与预算受限**：当前基准仅覆盖能输出显式数值或离散对象的问题，排除了以纯证明为主流贡献的大量纯数学领域，且受限于高昂推理成本，主实验仅报告 pass@1 而未系统评估多次采样或进化搜索（test-time scaling）的上限。
- **未来改进方向**：作者规划了两条互补路线——其一是放宽可接受解的定义，纳入虽非严格闭式但能显著降低计算复杂度的化简形式（贴合物理等领域需求）；其二是接入 Lean 等形式化验证系统，将基准扩展至以定理证明为核心的未解问题。

## 相关工作与启发
- **vs FrontierMath / FrontierMath: Open Problems**：FrontierMath 涵盖 300+ 题且包含 14 道未解开放题，但题目与验证器均闭源收费；HorizonMath 提供了 113 道以未解题为主的开源题库与公开验证脚手架，可复现性与社区可扩展性显著更强。
- **vs IMProofBench / First Proof**：这两者（分别含 39 题和 10 题）以研究级自然语言证明为核心，依赖专家人工评分且题量小；HorizonMath 放弃证明中心路线、专注非证明型的显式数学对象，换取了全自动、低成本、大规模的评测能力，代价是无法直接评测纯证明能力。
- **vs FrontierCS / UQ Benchmark**：FrontierCS 在算法与计算机科学开放优化题上同样采用无已知最优解+确定性自动评分的范式，启发了本文设计；UQ 则从 Stack Exchange 收集未解问题，但面临题干歧义与验证脆弱问题，HorizonMath 通过文献溯源与严格程序化规范解决了可靠性瓶颈。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 巧妙利用生成器-验证器鸿沟构建开源未解数学发现基准，并结合 LLM 合规审查防作弊，定位精准。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 9 个闭源与开源前沿模型，不仅给出主结果和 6 个专家验证的新发现，还深入剖析了推理轨迹、策略切换与 token 效率；美中不足是仅测 pass@1 且少量正文数字与图表存在细微出入。
- 写作质量: ⭐⭐⭐⭐☆ 动机阐述清晰、框架图与案例直观、局限性讨论诚恳克制。
- 价值: ⭐⭐⭐⭐⭐ 填补了「未解研究问题 + 全自动开源验证」的数学发现评测空白，且本身就能持续产出真实数学贡献，社区长期价值极高。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] LLM-as-a-Verifier: A General-Purpose Verification Framework](llm-as-a-verifier_a_general-purpose_verification_framework.md)
- [\[ICLR 2027\] Measuring Combinatorial Creativity in LLMs](measuring_combinatorial_creativity_in_llms.md)
- [\[ICLR 2027\] Unsatz: Evaluating Scientific Discovery Without a Given Ansatz](unsatz_evaluating_scientific_discovery_without_a_given_ansatz.md)
- [\[ICLR 2027\] EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights](eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights.md)
- [\[ICLR 2027\] ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds](explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds.md)

</div>

<!-- RELATED:END -->
