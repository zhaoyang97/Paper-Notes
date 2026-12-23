---
title: >-
  [论文解读] OmniToM: Benchmarking Theory of Mind in LLMs via Explicit Belief Modeling
description: >-
  [NeurIPS 2026][LLM评测][心智理论] 针对传统终端问答（Endpoint QA）无法观测中间心理状态表征的问题，本文提出显式信念结构建模基准 OmniToM，包含 895 个故事与 22,343 条七维标注信念命题，揭示出当前 LLM 在将叙事事实转化为角色特定信念时的关键信息追踪瓶颈。
tags:
  - "NeurIPS 2026"
  - "LLM评测"
  - "心智理论"
  - "显式信念建模"
  - "大语言模型评测"
  - "认知推理"
  - "递归信念归因"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_evaluation/omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_evaluation/omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# OmniToM: Benchmarking Theory of Mind in LLMs via Explicit Belief Modeling

**会议**: NeurIPS 2026  
**arXiv**: [2605.26322](https://arxiv.org/abs/2605.26322)  
**OpenReview**: [https://openreview.net/forum?id=wm4vgQFJmq](https://openreview.net/forum?id=wm4vgQFJmq)  
**领域**: LLM评测  
**关键词**: 心智理论, 显式信念建模, 大语言模型评测, 认知推理, 递归信念归因  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_evaluation/omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling/](https://papernotes.org/NeurIPS2026/llm_evaluation/omnitom_benchmarking_theory_of_mind_in_llms_via_explicit_belief_modeling/)  

## 一句话总结
针对传统终端问答（Endpoint QA）无法观测中间心理状态表征的问题，本文提出显式信念结构建模基准 OmniToM，包含 895 个故事与 22,343 条七维标注信念命题，揭示出当前 LLM 在将叙事事实转化为角色特定信念时的关键信息追踪瓶颈。

## 研究背景与动机
心智理论（Theory of Mind, ToM）是推断自身与他人心理状态（包括知识、意图、情感与虚假信念）的核心认知能力，也是实现多智能体协作与人类-AI 深度交互的基石。然而，当前大语言模型（LLM）心智理论能力的评估范式严重依赖终端问答（Endpoint QA）——即输入一段叙事或对话，仅根据模型对最终社会推理问题（例如“Bob 会去哪里找球？”）的最终选项是否正确来评分。这种端到端答案打分范式将极其复杂的社会心理推理过程完全压缩为单一标量，使模型底层的心理状态表征处于完全未被观测的“黑箱”状态。

这种终端打分模式带来了严重的评测盲区与捷径风险。首先，模型完全可能凭借语料浅层统计关联、常识捷径或问题框架提示蒙对最终答案，而在其内部根本没有维护正确的角色心理状态追踪；其次，人类心智理论并非单一的机械能力，而是涉及事实对齐、递归嵌套归因、信息通道获取、语用推断与时间信念更新等高度解耦且相互作用的复杂维度。当模型在终端问答中答错时，评测者完全无法定位模型究竟是遗漏了关键角色、更新了错误的信念、混淆了信息的私有与公开状态，还是未能完成非字面意图的语用推断。

解决这一矛盾的切入点在于将心智理论评测从“黑盒终端选词”转向“白盒显式表征建模”，直接考察模型是否能恢复支撑社会推理的多角色信念网络。**核心 idea：将叙事心智推理形式化为显式信念结构建模，解耦为“信念命题提取”与“七维属性标注”两阶段任务，利用基于认知心理学 ATOMS 分类法的细粒度属性框架，全面审计 LLM 在角色特定信念追踪中的表征瓶颈。**

## 方法详解

### 整体框架
OmniToM 将心智推理评测重构为两阶段显式建模流水线。给定输入故事文本 $\mathcal{S}$，第一阶段为信念提取（Stage 1: Belief Extraction），模型通过函数 $f_{ext}(\mathcal{S}) \to \mathbf{B}$ 提取出驱动故事社会动态演化的所有信念命题集合 $\mathbf{B}$，涵盖客观世界事实与各个特定角色的各阶信念；第二阶段为信念标注（Stage 2: Belief Labeling），模型通过函数 $f_{label}(\mathcal{S}, \mathbf{B}_{ab}) \to \mathbf{V}$ 为每个信念命题分配一个七维属性向量 $\mathbf{s}_i = (o_i, t_i, k_i, r_i, c_i, m_i, x_i)$，全面刻画该信念的认知与语用特征。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入叙事故事 S<br/>涵盖多角色交互与动态认知演化"] --> B["阶段 1：信念提取<br/>递归析出世界事实与角色信念三元组"]
    B --> C["双向语义对齐评估<br/>MatchCount 容忍多对一与复合表达"]
    B --> D["阶段 2：信念标注<br/>七维认知特征统一多维表征"]
    D --> E["细粒度瓶颈诊断<br/>定位角色信息访问与显式表征缺陷"]
```

### 关键设计

**1. 显式信念命题表征体系：统一多角色的多阶心理状态**
为了彻底跳出终端问答的黑箱局限，OmniToM 将故事中的所有心理状态形式化为最小信念命题（Belief Propositions），构建结构化集合 $\mathbf{B} = \{(a_i, b_i, o_i)\}_{i=1}^n$。其中 $a_i$ 表示信念持有者（特定角色、群组或代表客观叙事事实的特殊主体 `world`），$b_i$ 为极简命题陈述文本，$o_i \in \{0, 1, 2, 3\}$ 为递归信念阶数。具体而言，0 阶保留给叙事者直接叙述的客观世界事实；1 阶为角色对客观世界的信念（如“Bob 相信球在箱子里”）；2 阶为角色对另一角色心理状态的嵌套推理（如“Alice 认为 Bob 相信球在箱子里”）；3 阶为深层嵌套归因。这一设计将以往分散在不同任务中的事实、意图、情感、知识不对称与虚假信念统一在同构的三元组框架下。

**2. 基于 ATOMS 的七维信念标注体系：解耦多维认知推理属性**
OmniToM 借鉴儿童心智理论权威分类体系 ATOMS（Abilities in Theory of Mind Space），将任务层面的能力宏观分类下沉拆解为命题层面的七维操作属性，使得任何一条信念命题都被映射为一个七维向量 $\mathbf{s}_i = (o_i, t_i, k_i, r_i, c_i, m_i, x_i)$：
- **递归阶数（Order, $o_i \in \{0, 1, 2, 3\}$）**：衡量心智归因的递归嵌套深度；
- **真实状态（Truth Status, $t_i \in \{\text{True}, \text{False}, \text{Unknown}\}$）**：脱钩信念持有与客观真实性，精确捕捉虚假信念与表象-现实差异；
- **知识访问（Knowledge Access, $k_i \in \{\text{Private}, \text{Shared}, \text{Public}\}$）**：刻画信息在角色间的分布与共享范围，用于分析信息不对称、无知与欺骗；
- **表征形式（Representation, $r_i \in \{\text{Explicit}, \text{Implicit}\}$）**：严格区分文本直接明述的信念与需要语用、动作线索推断的隐含信念；
- **内容类型（Content Type, $c_i \in \{\text{Location}, \text{Contents/Physical State}, \text{Identity/Relation}, \text{Epistemic}, \text{Desire/Intention}, \text{Emotion}, \text{Trait/Value}, \text{Action/Event}\}$）**：区分心理状态指涉的语义范畴；
- **心理来源（Mental Source, $m_i \in \{\text{Narration}, \text{Perception}, \text{Memory}, \text{Testimony}, \text{Inference}, \text{Imagination}, \text{Unknown}\}$）**：追溯信念形成的认知通道（叙述、直接感知、记忆回忆、言语告知、情境推断等）；
- **语境框架（Context, $x_i \in \{\text{Deceptive}, \text{Temporal}, \text{Counterfactual}, \text{Neutral}\}$）**：标记欺骗、时间过时、反事实假想等特殊情境约束。

**3. 人类校准的 LLM 辅助标注与双向语义对齐评估协议**
构建密集信念标注基准需要极高的认知成本。研究团队首先在保留的 7 大 ToMBench 分类中抽取 21 个故事构建黄金校准集，投入超过 1,100 人时的人工精细标注与多轮专家裁决（三标注员一致率达 92.23%）。随后使用 TELeR Level-4 结构化提示工程筛选出校准精度最高的 Claude-Sonnet-4.5（Stage 1 F1 达 72.88%，Stage 2 准确率达 93.62%）执行规模化自动标注，最终构建出包含 895 个故事、22,343 条信念命题和 156,401 个属性标签的基准集。在评测协议上，Stage 2 采用严格的精确匹配准确率；针对 Stage 1 开放式文本生成的表述多样性，设计了基于校准判别模型（GPT-5 作为 Judge，与人类判断一致性达 72.03%）的双向 MatchCount 机制：

$$m_{cP}(b) = \begin{cases} 0, & \text{预测命题 } b \text{ 未匹配任何黄金命题} \\ 1, & \text{预测命题 } b \text{ 精确匹配 1 条黄金命题} \\ 2 \text{ 或 } 3, & \text{预测命题 } b \text{ 为复合命题，覆盖 2 或 3 条独立黄金命题} \end{cases}$$

同理计算黄金命题的反向匹配数 $m_{cR}(b)$，进而计算故事级别的查准率 $P^{(s)} = M_P^{(s)} / |\hat{\mathbf{B}}^{(s)}|$ 与查全率 $R^{(s)} = M_R^{(s)} / |\mathbf{B}^{*(s)}|$，并求取 Macro-F1。这既杜绝了同义复述骗取召回，又合理兼容了命题切分粒度差异。

## 实验关键数据

### 主实验
在零样本设置下，采用 TELeR Level 3 提示对 9 款主流闭源与开源大模型进行了全面基准测试。Stage 1 评估各模型在 7 大任务类别下的信念提取 Macro F1（GPT-5 作为语义裁判不参与 Stage 1 评分）；Stage 2 评估七个维度及全维度的标注准确率。

| 模型 | 参数量 | Stage 1: Overall F1 (%) | Order (%) | Truth (%) | Access (%) | Repr (%) | CType (%) | Source (%) | Context (%) | Stage 2: Overall Acc (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| **Gemini-2.5 Flash** | N/A | 54.97 | 95.56 | 84.97 | 71.34 | **87.58** | 85.97 | 84.10 | 92.14 | **85.95** |
| **GPT-5** | N/A | – (裁判) | 95.18 | 82.72 | 66.85 | 83.42 | 79.96 | 83.02 | 88.83 | 82.85 |
| **Mistral-Large 123B** | 123B | 54.10 | **97.25** | **86.53** | 74.14 | 72.87 | 82.83 | **86.32** | **92.97** | 84.70 |
| **Mistral-Small 24B** | 24B | 56.00 | 95.13 | 82.22 | **74.59** | 62.79 | 76.01 | 84.82 | 91.90 | 81.06 |
| **Llama-3.3 70B** | 70B | 47.24 | 92.74 | 83.55 | 67.41 | 72.43 | 72.35 | 76.71 | 91.69 | 79.55 |
| **Qwen3 32B** | 32B | 51.63 | 96.42 | 82.43 | 73.91 | 62.45 | 71.27 | 76.84 | 90.81 | 79.16 |
| **Gemma-3 27B** | 27B | **57.69** | 96.56 | 82.44 | 71.57 | 54.33 | 73.50 | 78.72 | 92.07 | 78.46 |
| **Qwen3 8B** | 8B | 43.41 | 73.38 | 67.17 | 57.94 | 63.77 | 51.43 | 61.49 | 74.62 | 64.26 |
| **Llama-3.1 8B** | 8B | 37.42 | 71.90 | 65.59 | 56.13 | 64.40 | 48.63 | 55.18 | 76.81 | 62.66 |

### 阶数敏感度分析与消融发现
下表展示了不同信念阶数下模型的提取召回表现与标注准确率分布：

| 信念阶数 (Order) | 命题占比 (%) | 典型表征形态 | Stage 1 提取难度 | Stage 2 均值准确率 (%) | 核心失分维度 |
|---|---|---|---|---|---|
| **Order 0 (世界事实)** | 32.6% | 客观叙事事件、实体物理状态 | 容易（事实直接抽取） | ~95.2% | Context (过时状态混淆) |
| **Order 1 (角色信念)** | 57.1% | 角色单向认知、愿望、过时信念 | 困难（事实→信念转化脱落） | 71.2% | Access (58.9%), Repr (57.3%) |
| **Order 2+ (多阶嵌套)** | 10.3% | 角色对他人心理的递归表征 | 极高（嵌套归因易遗漏） | 74.4% | Access, Source (推断链过长) |

### 关键发现
- **角色特定信念转化的系统性瓶颈**：在 Stage 1 中，所有模型提取 0 阶世界事实时均表现平稳，但一旦要求将事实分配到具体角色的 1 阶或 2 阶内部信念状态时，F1 大幅跌落；在 Stage 2 中，1 阶角色信念的标注准确率也是最低的（71.2%），直接暴露了模型难以跟踪信息如何在智能体间流动与沉淀。
- **知识访问（Access）与表征形式（Repr）是核心死穴**：所有被测模型在 Knowledge Access（56.13%–74.59%）与 Representation（54.33%–87.58%）维度上的准确率显著垫底。模型极难判断某项信息属于角色的私有认知（Private）、部分共享（Shared）还是全局公知（Public），并频繁混淆直接说明的显式信念（Explicit）与需要语用反思的隐式信念（Implicit）。
- **生成体量不等于表征质量**：输出体积审计（Extraction Volume Audit）表明，生成命题较多的模型（如 Gemini-2.5 Flash 生成超 2.2 万条命题）能获得更高的召回率，但引入了大量无支撑的冗余假设；而精简模型（如 Gemma-3 27B）通过更准的边界控制在 Stage 1 夺得最佳 F1（57.69%），证明了准确划分角色认知边界比盲目堆砌命题更重要。

## 亮点与洞察
- **跳出终端黑箱的白盒评测新范式**：本文彻底摒弃了以最终选择题选项为唯一裁判的评测旧例，通过结构化提取命题与多维认知打标，使得心智推理的内部失败机理清晰可见。
- **认知科学理论向计算工程指标的高保真落地**：成功将心理学领域宏观的 ATOMS 心智理论分类法转化为可操作的七维细粒度标注 Schema，为后续心智大模型设计提供了结构化的监督与评测坐标系。
- **可迁移的中间状态显式追踪机制**：这种将“世界状态”与“各角色局部认知状态”解耦跟踪的思想，不仅适用于心理评测，还能直接迁移到多智能体协作、角色扮演对话系统以及具备欺骗防范需求的安全对齐场景中。

## 局限与展望
- **文本叙事与任务覆盖局限**：数据源受限于 ToMBench 的 7 大纯文本故事任务，篇幅偏短且场景相对静态，尚未覆盖多模态感知输入（如具身视觉感知）、动态交互式对话以及长程时间演化追踪。
- **极深阶数归因受限**：数据集最高仅覆盖到 3 阶信念（占比 0.5%），在实际人类政治博弈或策略对抗中更深层次的意图归因（如 4 阶及以上）未有涉及。
- **语义裁判存在评测方差**：Stage 1 依赖 GPT-5 语义裁判进行 MatchCount 匹配，尽管其与人类标注员一致性达 72.03%，但仍存在约 28% 的评测噪声，无法完全替代大规模人工盲审。

## 相关工作与启发
- **vs ToMi / Hi-ToM / FANToM**: 此类基准主要采用端到端问答形式（Synthetic/Recursive/Dialogue QA），模型哪怕蒙对答案也无法证明其维护了正确的信念表征；OmniToM 将中间信念显式结构化，不仅能测出“对不对”，更能解释“为什么错”。
- **vs SymbolicToM / Perceptions-to-Beliefs**: SymbolicToM 虽引入了多角色追踪器，但其本质是作为下游问答的外挂脚手架（Scaffold），并未将其本身作为基准打分对象；Perceptions-to-Beliefs 仅评测了“感知到信念”的前置窄通道；OmniToM 则直接将完整的全生命周期信念结构作为第一评测标的。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立全显式多智能体信念结构与七维认知特征建模的 ToM 评测范式。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 895 个故事、2.2 万条信念命题，对比 9 款前沿开源与闭源 LLM，包含细粒度阶数与维度消融。
- 写作质量: ⭐⭐⭐⭐⭐ 形式化定义严谨清晰，评测流程设计自洽，图表与附录细节极其实在。
- 价值: ⭐⭐⭐⭐⭐ 对破除 LLM 心智理论“假繁荣”、推动具备稳健社交常识与透明信念推理的新一代 Agent 具有重大指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Can We Trust Item Response Theory for AI Evaluation?](can_we_trust_item_response_theory_for_ai_evaluation.md)
- [\[ACL 2025\] Towards Dynamic Theory of Mind: Evaluating LLM Adaptation to Temporal Evolution of Human States](../../ACL2025/llm_evaluation/towards_dynamic_theory_of_mind_evaluating_llm_adaptation_to_temporal_evolution_o.md)
- [\[NeurIPS 2026\] RxnOptBench: Benchmarking LLMs for Reaction-Condition Optimization in Organic Methodology](https://papernotes.org/NeurIPS2026/llm_evaluation/rxnoptbench_benchmarking_llms_for_reaction-condition_optimization_in_organic_met/)
- [\[ICML 2025\] Position: Theory of Mind Benchmarks are Broken for Large Language Models](../../ICML2025/llm_evaluation/position_theory_of_mind_benchmarks_are_broken_for_large_language_models.md)
- [\[NeurIPS 2026\] DiscoverPhysics: Benchmarking LLMs for Out-of-the-Box Scientific Thinking](discoverphysics_benchmarking_llms_for_out_of_the_box_scientific_thinking.md)

</div>

<!-- RELATED:END -->
