---
title: >-
  [论文解读] LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving
description: >-
  [NeurIPS 2026][信息检索/RAG][Lean 4] 针对 Lean 4 形式化证明中跨模块前提检索难题，提出包含标准模式（基于层次化非形式化语料与重排）与推理模式（基于草图-检索-反思循环）的 LeanSearch v2，大幅提升全局前提召回率及下游证明成功率。 在 Lean 4 及其核心数学库 Mathlib…
tags:
  - "NeurIPS 2026"
  - "信息检索/RAG"
  - "Lean 4"
  - "全局前提检索"
  - "Mathlib"
  - "定理证明"
  - "多轮推理检索"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving

**会议**: NeurIPS 2026  
**arXiv**: [2605.13137](https://arxiv.org/abs/2605.13137)  
**OpenReview**: [https://openreview.net/forum?id=5RERl0ybCa](https://openreview.net/forum?id=5RERl0ybCa)  
**代码**: [https://github.com/frenzymath/LeanSearch-v2](https://github.com/frenzymath/LeanSearch-v2)  
**领域**: 信息检索/RAG  
**关键词**: Lean 4、全局前提检索、Mathlib、定理证明、多轮推理检索  
**网页版**: [https://papernotes.org/NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving/](https://papernotes.org/NeurIPS2026/information_retrieval/leansearch_v2_global_premise_retrieval_for_lean_4_theorem_proving/)  

## 一句话总结
针对 Lean 4 形式化证明中跨模块前提检索难题，提出包含标准模式（基于层次化非形式化语料与重排）与推理模式（基于草图-检索-反思循环）的 LeanSearch v2，大幅提升全局前提召回率及下游证明成功率。

## 研究背景与动机
在 Lean 4 及其核心数学库 Mathlib 中进行交互式定理证明时，高效复用现有库定理不仅能将冗长推导折叠为单步策略调用，更是社区严格遵循的编码规范。然而，在形式化研究生及以上水平的前沿数学时，一个完整的证明往往依赖分散在 Mathlib 多个遥远模块中的若干定理。更关键的是，这些前置定理与当前待证目标在词表和表层符号上几乎完全不重合，它们仅通过证明策略的深层逻辑架构产生关联。

现有的检索工具均无法有效解决这一全局前提检索（Global Premise Retrieval）任务：传统的 Mathlib 语义搜索引擎仅针对单一自然语言查询返回单个匹配项，缺乏对整篇证明全局依赖关系的建模；而形式化领域的局部前提选择（Premise Selection）方法则局限于给定局部证明状态下的单步策略预测，无法跨越中间状态重塑去寻找全剧终局所需的核心引理集合。同时，通用推理密集型检索基准也仅孤立评估单篇文档的相关性，忽略了多个分散引理共同支撑一个逻辑闭环的结构性约束。

为了填补这一空白，本文的目标是直接面向完整定理证明进行全局依赖推理与检索。本文的核心 idea 是**将全局前提检索显式解耦为“草图分解-分步检索-可行性反思”的推理闭环（推理模式），并以非形式化增强与类别感知的两阶段检索器（标准模式）作为底层黑盒支撑，在保持独立模块化演进的同时实现从证明策略到完整引理组的高精度恢复。**

## 方法详解

### 整体框架
LeanSearch v2 采用两层模式设计：标准模式（Standard Mode）作为底层独立的检索基座与通用搜索引擎，负责单查询到 Mathlib 声明的精确检索；推理模式（Reasoning Mode）构建在标准模式之上，将目标定理输入后通过“草图生成 → 分步检索 → 候选过滤 → 可行性评审与反思修正”的多轮循环，迭代装配出支撑全局证明的引理闭环。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["目标定理输入<br/>形式化语句 + 非形式化描述"] --> B["草图生成与反思修正<br/>分解为数学步骤与检索子查询"]
    B --> C["分步标准模式检索<br/>层次非形式化语料 + 类别感知重排"]
    C --> D["文档语义过滤<br/>逐候选检验并允许输出空集 ∅"]
    D --> E{"可行性仲裁<br/>全剧逻辑是否闭环支持?"}
    E -->|未通过 / 结构化反馈| B
    E -->|通过 / 耗尽轮次| F["位置折扣聚合排序<br/>导出全局引理候选集"]
```

### 关键设计

**1. 层次化依赖感知非形式化与类别感知重排：构建高精度的单查询底层检索基座**

标准模式旨在解决 Mathlib 声明的精细语义匹配问题。传统方法直接对扁平的形式化代码做嵌入，难以捕获深层抽象概念且在非定理声明（如定义、实例）上检索表现极差。为此，系统利用静态分析工具 Jixia 提取 Mathlib 的完整常数与显式/隐式声明依赖图，对有向无环图（DAG）进行拓扑排序，并自底向上调用 LLM 生成非形式化描述，使顶层概念自然继承依赖项的高层数学语义。在检索阶段，系统采用通用的 Qwen3-Embedding-8B 进行初始向量检索，针对候选集（Top-50）采用 Qwen3-Reranker-8B 计算相关性概率 $P(\text{yes})$ 进行精细重排。重排阶段引入针对定义项（def、class、instance）的专门指令并保留其包含核心语义的取值字段（value），从而在无需领域内微调的情况下全面超越以往微调基线。

**2. 草图-检索-反思推理循环：从局部单步匹配升维到全局策略寻路**

针对全局前提在表层词表上脱节的挑战，推理模式将策略寻优与实体检索显式解耦。草图生成器（基于 Claude Sonnet 4.5）并不直接生成 Lean 4 代码或猜测库引理名称，而是规划出高层证明策略并拆解为带有自然语言数学意图的检索子查询。每个子查询独立调用标准模式，并经由文档过滤器（基于 Kimi K2 Instruct）依据元数据和目标语义进行严格筛选。关键在于，过滤器被显式赋予返回空集 $\emptyset$ 的能力：当某步在库中找不到合适工具时如实反馈，使后续的仲裁器能准确识别该证明路线在现有库中不可行，进而触发结构化反思，驱动草图修正器调换证明策略，绕开技术可行但库内缺乏工具支撑的死胡同。

**3. 位置折现排名聚合：跨子查询消除校准漂移的多源结果融合**

在仲裁器批准草图或达到最大修正上限（通常 3 轮）后，推理模式需要将各个子查询过滤后的保留列表融合成唯一的全局推荐集。由于不同子查询下的语义分布和查询指令截然不同，各子步骤返回的原始余弦相似度或重排模型得分 $P(\text{yes})$ 并不具备跨列表的可比性。系统舍弃原始模型连续打分，完全依据相对排名引入基于倒数对数的非线性位置折现打分机制：

$$s(d) = \sum_{j: d \in L_j} \frac{1}{\log_2(i_j(d) + 2)}$$

其中 $i_j(d)$ 表示声明 $d$ 在第 $j$ 个子查询保留列表 $L_j$ 中的从零索引排名。若某个声明在多个子步骤中作为核心枢纽被反复命中，其打分将自然累加提升。这种纯位置排名的聚合机制彻底消除了不同子查询之间的评分校准偏差，在保持轻量计算的同时显著拉升了低位候选项（Top-5 到 Top-10）的命中精度。

### 一个完整示例
以 Eisenstein 判别法扩展问题为例：证明多项式 $(x^p - 1)/(x - 1)$ 在有理数域上的不可约性。草图生成器在第一轮可能尝试按照经典初等变换思路拆解（变量替换 $x = y + 1$、二项式展开与 Eisenstein 判别法），但子查询检索 Mathlib 时发现缺乏直接对应的通用判别引理，文档过滤器针对该步骤返回空集 $\emptyset$。仲裁器捕获该断裂信号后判定草图不可行，反馈“缺少初等代数判别直接工具，建议转向分圆多项式机械”。第二轮草图修正器转向分圆多项式视角，成功检索出分圆多项式不可约性定理、分圆多项式与几何级数的代数等价性引理以及整系数多项式 Gauss 引理三个跨模块定理，过滤器全部判定保留，仲裁器裁定闭环成立并聚合输出，最终证明仅需单步代数化简即可闭合目标。

## 实验关键数据

### 主实验
评估涵盖两大基准：在 MathlibQR 基准（810 个公平子集查询，对比单查询搜索能力）与 MathlibMPR 基准（69 个源自真实 Mathlib 合并 PR 的全局前提检索任务，平均每题含 2.96 个前提组）。

在 MathlibQR 搜索任务上，标准模式（重排版）显著超越现有的专用与微调引擎：

| 系统 | nDCG@1 | nDCG@5 | nDCG@10 | Recall@10 | Recall@50 | Recall@100 | LLM Judge 平均排名 (↓) |
|---|---|---|---|---|---|---|---|
| LeanExplore | 0.246 | 0.358 | 0.393 | 0.569 | 0.743 | 0.789 | 3.32 |
| LeanFinder | 0.370 | 0.514 | 0.533 | 0.698 | 0.824 | 0.875 | 2.87 |
| LeanSearch v2 (仅检索) | 0.340 | 0.472 | 0.494 | 0.657 | 0.790 | 0.830 | 2.18 |
| **LeanSearch v2 (含重排)** | **0.470** | **0.601** | **0.623** | **0.780** | **0.847** | **0.858** | **1.63** |

在 MathlibMPR 全局前提检索任务中，推理模式相比通用推理检索模型与形式化单步前提选择系统展现出压倒性优势：

| 系统类别 / 具体系统 | Recall@5 (组) | Recall@10 (组) | Recall@20 (组) | Covered@5 | Covered@10 | Covered@20 |
|---|---|---|---|---|---|---|
| **推理检索基线** | | | | | | |
| INF-X-Retriever | 21.2% | 28.2% | 33.9% | 15.9% | 18.8% | 21.7% |
| INF-X (+ 查询重写器) | 13.2% | 17.4% | 25.2% | 10.1% | 10.1% | 17.4% |
| ReasonIR | 23.9% | 26.9% | 33.3% | 17.4% | 18.8% | 20.3% |
| DIVER (完整流水线) | 27.7% | 38.0% | 46.6% | 18.8% | 24.6% | 29.0% |
| **前提选择基线** | | | | | | |
| ReProver | 3.0% | 5.5% | 7.6% | 0.0% | 1.4% | 2.9% |
| LeanPremise | 4.1% | 4.8% | 8.0% | 1.4% | 1.4% | 4.3% |
| LeanStateSearch | 6.5% | 9.3% | 12.5% | 2.9% | 2.9% | 7.2% |
| **本文方法** | | | | | | |
| **LeanSearch v2 (推理模式)** | **36.7%** | **46.1%** | **50.8%** | **27.5%** | **30.4%** | **34.8%** |

在下游定理证明（Prove 任务，固定 8 轮简单反思循环）中，不同检索器对最终证明通过率具有决定性影响：在 FATE-H 代数基准（100 题）上，无检索成功率为 4.0%，LeanFinder 为 12.0%，INF-X 为 16.0%，而 LeanSearch v2 推理模式达到 **20.0%**；在 MathlibMPR-Prop（50 题）上，无检索仅为 4.0%，而推理模式达到 **14.0%**（相比次优系统提高 4 个百分点）。

### 消融实验
为验证各模块的实际贡献，论文对标准模式的重排与类别感知设计、以及推理模式的反思轮次进行了严格消融：

| 配置 / 阶段 | 整体 R@10 | 整体 nDCG@10 | 定理 (def) nDCG@10 | 实例 (instance) nDCG@10 | 说明 |
|---|---|---|---|---|---|
| 仅向量检索 (无重排) | 0.657 | 0.494 | 0.657 | 0.839 | 纯 Qwen3-Embedding-8B |
| 重排 (无类别感知) | 0.774 | 0.598 | 0.720 | 0.825 | 引入 Qwen3-Reranker-8B，重排贡献约 75% 提升 |
| 生产配置 (含重排 + 类别感知) | **0.780** | **0.623** | **0.764** | **0.846** | 类别感知在 def 上带来额外 +0.044 nDCG@10 显著提升 |

在推理模式反思循环的消融中（FATE-H 基准）：
- **绕过仲裁反思（rfl=0，单次草图直出）**：证明成功率由基线状态直接测得为 16.0%（解出 16 题）；
- **完整生产反思（rfl=3，最多 3 轮动态修正）**：证明成功率提升至 **20.0%**（解出 20 题），净提升 4 个题目，表明反思修正机制能有效引导生成器逃离错误策略陷阱。

### 关键发现
- **重排器是单检索质量跃升的核心驱动力**：在标准模式下，重排阶段为整体指标贡献了近四分之三的增益，而针对数学库独特结构的“类别感知”提示则关键性地修复了长期以来在定义（def）与类型类实例（instance）检索上的性能低谷。
- **任务错配导致传统前提选择在全局任务上溃败**：ReProver 和 LeanStateSearch 仅针对单个 tactic 执行状态优化局部引理命中，其 Covered@10 仅在 1%~3% 徘徊；当面对完整定理的战略性前提需求时，必须依赖具备宏观规划能力的推理检索体系。
- **检索增益在下游证明器中无损传递**：在固定证明循环下，检索召回率的系统排序与下游 Lean 编译通过率完全吻合，证明检索不是证明器的次要辅助，而是决定高难度数学证明成败的根本上游基础设施。

## 亮点与洞察
- **解耦式两层设计**：推理模式将底层检索视为黑盒 API，仅专注于高层数学规划、批判与查询提炼，既避免了昂贵且容易破坏通用泛化能力的端到端微调，又使双层系统能够独立享用基础大模型与专用嵌入模型的迭代红利。
- **基于空信号（∅）的策略转向机制**：文档过滤器被赋予明确输出空集的能力，使系统能精准捕获“现有数学库中缺乏此工具”的显式信号，从而驱动证明策略的根本性变轨，而不是在死胡同里无意义地强行匹配相似度极低的无关引理。
- **纯位置排名的分步聚合准则**：巧妙采用 nDCG 式的倒数对数折现累加得分，彻底避开了不同子查询间语义距离量纲不一致的天然缺陷，兼顾了多步交叉前提的加权强化与低 rank 噪声的快速衰减。

## 局限与展望
- **跨证明系统迁移性尚未实证**：当前语料构建流水线高度依赖 Lean 4 的静态分析器 Jixia 及 Mathlib 特有的依赖拓扑，向 Coq、Isabelle 或 HOL Light 等其他形式化系统的泛化能力仍待验证。
- **下游证明循环相对简化**：实验中证明器仅采用单定理级别的简单反思循环，而在处理包含多模块重构、自定义局部引理构建的真实代码库级（Repository-level）智能体中，全局检索与动态代码生成的复杂互动机制仍需进一步探索。
- **暂未覆盖构造性类型论的特殊交互**：当前系统主要针对定理证明中的引理检索，尚未深入研究构造证明声明本身时针对类型类继承层级的导航与元编程宏查询。

## 相关工作与启发
- **vs. LeanExplore / LeanFinder**: LeanExplore 与 LeanFinder 主要针对人机交互界面下的单句自然语言或语法模式查询进行设计，并在特定语料快照上微调；LeanSearch v2 标准模式无需任何领域内微调，完全依靠高质量依赖感知非形式化与类别感知重排在各测试切片上全面领先，且进一步衍生出面向多步骤的推理模式。
- **vs. ReProver / LeanStateSearch**: 后者是标准的前提选择系统，依赖 Lean REPL 提取的局部证明状态输入并预测单步动作；LeanSearch v2 面向全局前提检索，从定理起点直接规划跨领域的前提组合，弥补了局部前提选择“只见树木不见森林”的缺陷。
- **vs. BRIGHT / DIVER**: BRIGHT 系列推理检索主要处理非形式化问答与科学文本，文档间相对独立；LeanSearch v2 首次将推理检索技术引入形式化数学领域，应对的是多引理强耦合、多重路径并存、且需要大幅变换表层接口的结构化前提集合恢复问题。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出形式化证明中的全局前提检索任务，提出了草图-反思的推理检索范式与位置折现聚合方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 构造了 MathlibQR 与 MathlibMPR 两大基准，涵盖单查询搜索、全局前提集合召回及下游实际证明通过率三层完整验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑极为清晰严密，实验消融与各切片对比详尽客观，对任务差异的本质剖析十分透彻。
- 价值: ⭐⭐⭐⭐⭐ 开辟了形式化定理证明中从局部选择走向全局战略检索的重要新方向，开源了高质量基准与工具，实用性极强。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Lean Finder: Semantic Search for Mathlib That Understands User Intents](../../ICLR2026/information_retrieval/lean_finder_semantic_search_for_mathlib_that_understands_user_intents.md)
- [\[ICLR 2026\] Deep Global-sense Hard-negative Discriminative Generation Hashing for Cross-modal Retrieval](../../ICLR2026/information_retrieval/deep_global-sense_hard-negative_discriminative_generation_hashing_for_cross-moda.md)
- [\[CVPR 2025\] GOAL: Global-Local Object Alignment Learning](../../CVPR2025/information_retrieval/goal_global-local_object_alignment_learning.md)
- [\[ICLR 2026\] KaLM-Embedding-V2: Superior Training Techniques and Data Inspire A Versatile Embedding Model](../../ICLR2026/information_retrieval/kalm-embedding-v2_superior_training_techniques_and_data_inspire_a_versatile_embe.md)
- [\[NeurIPS 2026\] Is Dimensionality a Barrier for Retrieval Models?](https://papernotes.org/NeurIPS2026/information_retrieval/is_dimensionality_a_barrier_for_retrieval_models/)

</div>

<!-- RELATED:END -->
