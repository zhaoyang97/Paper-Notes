---
title: >-
  [论文解读] The Ouroboros of Benchmarking: Reasoning Evaluation in an Era of Saturation
description: >-
  [NeurIPS 2025][LLM推理][基准饱和] 本文通过对OpenAI、Anthropic和Google三大模型家族在52个推理基准上的系统分析，揭示了一种"衔尾蛇"循环模式——旧基准被快速饱和→新基准被创建以维持区分度→新基准又被迅速饱和，由此质疑基准分数的提升是否真正代表了推理能力的泛化进步，还是仅仅反映了对特定评测集的过拟合。
tags:
  - "NeurIPS 2025"
  - "LLM推理"
  - "基准饱和"
  - "推理评估"
  - "大语言模型"
  - "排行榜"
  - "衔尾蛇循环"
  - "benchmark saturation"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/the_ouroboros_of_benchmarking_reasoning_evaluation_in_an_era_of_saturation/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/the_ouroboros_of_benchmarking_reasoning_evaluation_in_an_era_of_saturation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Ouroboros of Benchmarking: Reasoning Evaluation in an Era of Saturation

**会议**: NeurIPS 2025  
**arXiv**: [2511.01365](https://arxiv.org/abs/2511.01365)  
**代码**: 无  
**领域**: 视频理解  
**关键词**: 基准饱和, 推理评估, 大语言模型, 排行榜, 衔尾蛇循环, benchmark saturation  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/the_ouroboros_of_benchmarking_reasoning_evaluation_in_an_era_of_saturation/](https://papernotes.org/NeurIPS2025/llm_reasoning/the_ouroboros_of_benchmarking_reasoning_evaluation_in_an_era_of_saturation/)  

## 一句话总结

本文通过对OpenAI、Anthropic和Google三大模型家族在52个推理基准上的系统分析，揭示了一种"衔尾蛇"循环模式——旧基准被快速饱和→新基准被创建以维持区分度→新基准又被迅速饱和，由此质疑基准分数的提升是否真正代表了推理能力的泛化进步，还是仅仅反映了对特定评测集的过拟合。

## 研究背景与动机

大语言模型（LLM）和大推理模型（LRM）的快速崛起催生了同样快速增长的评测基准生态系统。然而，一个令人不安的现象正在浮现：由于模型能力在规模扩展和训练技术创新的双重驱动下不断提升，加之许多评测数据集可能已经被纳入预训练或后训练数据，基准测试的结果正在以前所未有的速度达到饱和。这种饱和迫使研究社区不断开发新的、更具挑战性的替代基准，形成了一个看似无穷无尽的循环。

这一现象引发了一系列深层的研究问题：**超越一个基准是否真正证明了推理能力？还是我们仅仅在追踪与所声称的能力完全脱节的数字？** 在当前的评测实践中，模型在某个基准上取得了接近甚至超越人类水平的分数，但这是否真的意味着该模型"掌握"了基准旨在评估的推理类型？抑或这种高分更多地归因于数据泄漏（data contamination）、过度优化评测信号（benchmark gaming），以及针对特定题型格式的过拟合？

从更宏观的视角来看，这种"基准军备竞赛"的本质值得深思。模型开发者竞相在排行榜上刷新分数，而一旦某个模型家族在特定基准上取得高分，后续模型往往会减少使用该基准，甚至完全弃用。这种选择性报告（selective reporting）行为不仅破坏了跨模型比较的公正性，也使得基准作为"共享能力度量标准"的核心功能丧失殆尽。因此，本文的核心动机在于：通过系统化地追踪三大模型家族在不同基准上的表现演变趋势，揭示当前基准评测实践的根本性缺陷，并为未来构建更有意义的推理评估框架提供实证依据。

## 方法详解

### 基准分类与数据收集框架

本文首先构建了一套系统化的基准分析框架。在模型家族选择上，作者聚焦于当前最具代表性的三大模型家族——OpenAI（从GPT-3.5到GPT-5 Pro，涵盖22个模型版本）、Anthropic（从Claude 3 Haiku到Claude Opus 4.1，涵盖10个模型版本）和Google DeepMind（从Gemini Ultra到Gemini 2.5 Flash Lite，涵盖10个模型版本）。数据来源为各模型家族的官方技术报告和公开发布的性能数据，确保数据的权威性和可比性。

在基准分类方面，作者收集了这三个模型家族在评估中使用的全部52个基准，并按照其旨在评估的推理能力类型将其划分为以下7大类别：

1. **常识和逻辑推理**（Commonsense and Logical Reasoning）：如HellaSwag（2019），要求模型选择最合理的句子续写。这类基准测试模型对日常世界运作规律的理解。

2. **数学推理**（Mathematical Reasoning）：涵盖从GSM8K（小学数学，2021）到FrontierMath（前沿数学，2024）的广泛难度谱，包括MATH、MATH-500、MGSM、MathVista、AIME 2024/2025等。这类基准测试从基础运算到竞赛级别数学的推理链能力。

3. **多模态推理**（Multimodal Reasoning）：包括MMMU、AI2D、ChartQA、EgoSchema、DocVQA、TextVQA、VideoMMMU、Vibe-Eval、ZeroBench、CharXiv、MMMU Pro、ActivityNet、ERQA共13个基准，测试视觉-语言、图表理解、视频理解等跨模态推理。

4. **编程和编码**（Programming and Coding）：涵盖HumanEval、SWE-bench Verified、Terminal-bench、LiveCode Bench、Aider Polyglot、SWE-Lancer及其Diamond子集共7个基准。

5. **阅读理解和问答**（Reading Comprehension and QA）：包括ARC、ECLeKTic、DROP三个基准。

6. **通用知识推理**（Reasoning with General Knowledge）：包括MMLU、BBH、MMMLU、HLE、Global MMLU Lite、GPQA Diamond、MMLU Pro共7个基准。

7. **LLM特定能力**：进一步细分为工具使用（TAU-bench、TAU²-bench、ComplexFunc Bench）、约束文本生成（COLLIE）、事实性（SimpleQA、FACTS Grounding、BrowseComp）、指令遵循（IFEval、Multi-IF）、长上下文（LOFT、Graphwalks）、多轮对话（Multi Challenge）和安全（HealthBench）。

在时间趋势方面，论文观察到一个显著的结构性变化：2023年之后，多模态推理、数学推理、编程和LLM特定能力类基准的新增采纳量大幅增加，反映了社区对这些方向评估需求的急剧增长。与之形成鲜明对比的是，阅读理解和常识推理领域在此期间没有任何新基准被三大主要模型家族所采纳——尽管学术文献中存在WinoGrande、CommonsenseQA 2.0、PIQA等多个此类基准。这一选择性采纳模式揭示了模型开发者对"什么值得评估"的理解正在发生根本性转变，而商业应用场景（如编码和工具使用）的直接需求也在驱动评估重心的偏移。

### 饱和度量化与趋势分析方法

在定量分析层面，作者提出了一套清晰的饱和判定标准。核心定义为：**当至少一个模型家族在某个基准上达到了80%的准确率时，该基准被视为"饱和"或"已解决"**。这一阈值的设定具有实际意义——当多数题目已被正确回答时，基准的区分性能力（discriminative power）急剧下降，继续在该基准上报告提升幅度的边际价值有限。

在时间趋势分析上，作者追踪了每个模型家族内部不同版本在相同基准上的得分变化，观察性能提升的方向性一致性。具体而言，在同一推理类型内的多个基准之间，如果一个模型在某个基准上表现出改进，是否在同类其他基准上也呈现类似改进？这种相关性分析有助于判断模型能力提升的真实性和泛化性——如果改进是泛化的，同类基准应呈现协同提升；如果改进仅针对特定基准，则更可能是过拟合或数据污染的信号。

此外，作者还系统分析了基准的采纳和弃用模式。当模型家族在某基准上取得高分后，后续迭代是否继续报告该基准的成绩？各家族之间在基准选择上的重叠程度如何？这些分析揭示了评测实践中的一个结构性问题：基准不是被用作稳定的度量标尺，而是被当作一次性的"成就勋章"——获得高分后即被丢弃，换用新的基准来展示进步。

## 实验关键数据

### 基准饱和全局统计

| 指标 | 数值 |
|------|------|
| 分析的基准总数 | 52 |
| 覆盖的模型家族 | 3（OpenAI, Anthropic, Google） |
| 推理类型分类数 | 7 |
| 被超越（≥80%准确率）的基准数 | 27（51.9%） |
| 未被超越的基准数 | 25（48.1%） |
| OpenAI模型版本数 | 22（GPT-3.5至GPT-5 Pro） |
| Anthropic模型版本数 | 10（Claude 3 Haiku至Claude Opus 4.1） |
| Google模型版本数 | 10（Gemini Ultra至Gemini 2.5 Flash Lite） |

### 未饱和基准的时间分布与推理类型分析

| 分析维度 | 已饱和基准（≥80%） | 未饱和基准（<80%） |
|----------|-------------------|-------------------|
| 2023年前发布占比 | 高（大部分旧基准已解决） | 极低（仅ActivityNet 2015和EgoSchema 2023） |
| 2024年发布占比 | 中 | 32% |
| 2025年发布占比 | 低 | **60%** |
| 常识和逻辑推理 | 高饱和（几乎全部已解决） | 极低 |
| 数学推理 | 高饱和（GSM8K、MATH等均超越） | 中等（FrontierMath、AIME 2025仍具挑战） |
| 阅读理解和问答 | 高饱和 | 低 |
| 通用知识推理 | 高饱和（MMLU等经典指标均超越） | 中等（HLE仍具挑战） |
| 多模态推理 | 中等 | 中等（ZeroBench、VideoMMMU等较新基准仍难） |
| 编程和编码 | **低饱和** | **高**（大部分编码基准未被超越） |
| LLM特定能力 | **低饱和** | **高**（工具使用、多轮对话等仍具挑战） |

### 各模型家族的关键性能趋势

| 趋势发现 | 详细描述 |
|----------|----------|
| 正向相关性 | 同一推理类型内的基准表现呈正相关——一个基准上的提升通常伴随同类基准的提升 |
| 选择性报告 | 模型家族在取得高分后倾向于减少或停止使用该基准；基准选择在家族间高度不一致 |
| 小模型差距 | OpenAI家族中的较小模型（如GPT-4o mini、o1-mini）在困难基准上与大模型差距显著 |
| 新基准重置效应 | 引入更具挑战性的新基准时，即使是最新模型也会出现显著性能下降 |
| 2023年前基准命运 | 几乎所有2023年前发布的基准已被至少一个模型家族超越80%阈值 |
| 基准采纳趋势 | 2023年后，多模态、数学、编程和LLM特定能力类基准的新增采纳量大幅增加；阅读理解和常识推理领域无新基准被主要家族采纳 |

### 典型饱和案例分析

| 基准名称 | 推理类型 | 发布年份 | 饱和状态 | 说明 |
|----------|----------|----------|----------|------|
| HellaSwag | 常识推理 | 2019 | 已饱和 | 多个模型家族均超越95% |
| MMLU | 通用知识 | 2021 | 已饱和 | 催生了MMLU Pro（2024）和Global MMLU（2025）等更难版本 |
| GSM8K | 数学推理 | 2021 | 已饱和 | GPT-4级别模型普遍超越90% |
| HumanEval | 编程 | 2021 | 已饱和 | 推动了更难的SWE-bench等替代基准出现 |
| MATH → MATH-500 | 数学推理 | 2021→2024 | 部分饱和 | 从完整集缩减为500题子集作为新标准 |
| FrontierMath | 数学推理 | 2024 | 未饱和 | 前沿数学推理仍极具挑战 |
| ZeroBench | 多模态 | 2025 | 未饱和 | 设计为"对当前LMM不可能"的基准 |
| SWE-Lancer | 编程 | 2025 | 未饱和 | 真实世界自由职业软件工程任务 |
| BrowseComp | 事实性 | 2025 | 未饱和 | 需要持续互联网导航寻找难以发现的信息 |
| ActivityNet | 多模态 | 2015 | 未饱和 | 极少数2023年前仍未被超越的基准之一 |

## 亮点与洞察

**1. "衔尾蛇"隐喻的精准性**。论文标题中的"Ouroboros"（衔尾蛇）隐喻极为贴切——基准评测系统正在"自食其尾"。旧基准被解决后催生新基准，新基准很快又被解决，循环往复。这不仅仅是一个学术观察，更是对整个AI评估范式的根本性质疑：如果基准的生命周期如此短暂，那么基于基准得分所声称的"推理能力进步"究竟有多大的实际意义？这种循环的加速（2023年前基准几乎全部被解决、2025年基准占未解决基准的60%）暗示着，我们可能正在构建一个越来越快但实际价值越来越低的评测飞轮。

**2. 基准选择的碎片化揭示了行业隐性问题**。论文揭示的一个关键洞察是：不同模型家族倾向于选择性地报告对自身有利的基准分数。当模型在某基准上取得高分后，后续版本可能不再报告该基准，转而采用新基准。这种"基准购物"（benchmark shopping）行为使得跨模型比较丧失了意义——如果基准的初衷是提供共享的能力度量标准，碎片化和选择性使用从根本上破坏了这一目标。

**3. "表象推理"vs"真实推理"的深刻区分**。论文通过引用多项前沿研究（如GSM-Symbolic、The Illusion of Thinking等）强调了一个核心论点：基准高分可能仅反映"表象推理"——即模型学会了在特定题型格式下产生正确输出的模式，而非真正掌握了底层的推理机制。当引入更具挑战性的新基准时性能出现显著下降的现象，有力地支持了这一论断。特别是在组合推理（compositional reasoning）和归纳推理（inductive reasoning）方面，模型仍然表现出系统性的脆弱性。

**4. 7类推理能力的差异化饱和速度提供了有价值的路线图**。常识推理和阅读理解基准最早饱和（且无新基准被采纳），暗示这些领域要么已经被真正解决，要么是评估方法论本身已经过时。而编程和LLM特定能力基准饱和速度最慢，反映了这些领域对真实世界应用场景的建模更加复杂和多样化，更难被简单的模式匹配所攻克。

**5. 对形式化推理框架的呼吁具有前瞻性**。论文不仅指出问题，还提出了改进方向——发展形式化的推理定义、分层评估程序和任务特定指标。尽管这些建议目前仍停留在概念层面，但它们指向了一个重要方向：评估应关注推理的过程和中间步骤质量，而不仅仅是最终答案的正确性。这与认知科学中Johnson-Laird的心智模型理论和Lake等人关于"像人一样学习和思考"的框架一脉相承。

## 局限性

1. **分析范围有限**：仅覆盖三个模型家族和52个基准。作者自己也承认，还有超过200个来自其他模型家族和研究的基准未被纳入分析。例如Llama、Qwen、DeepSeek等重要开源模型家族完全缺席，这限制了结论的普适性。纳入开源模型可能会揭示不同的饱和模式，特别是在数据污染方面。

2. **因果关系未建立**：论文观察到基准饱和的现象，但未能区分饱和的两大原因——真实能力提升还是数据污染——的各自贡献。80%阈值的选择也较为随意，作者未提供该阈值的敏感性分析（如改为70%或90%时结论是否变化）来验证结论的鲁棒性。

3. **缺乏可操作的解决方案**：论文的核心贡献在于问题诊断，但在解决方案层面仅提出了较为抽象的方向性建议（如"形式化推理定义"、"分层评估"），未提供具体的替代评估框架、工具或协议。读者在读完论文后知道了问题所在，但不清楚该如何改进自身的评估实践。

4. **定性为主的分析**：大部分分析依赖于趋势观察和分布统计，缺乏严格的统计检验。例如，"同一推理类型内基准性能正相关"的发现未报告相关系数或显著性水平，"性能提升幅度因基准难度而异"的观察也未提供量化证据。

5. **时间因素的混杂**：新基准往往更难是设计使然，因此"2025年基准大多未被超越"的发现可能部分归因于基准本身的难度设计，而非仅仅因为模型尚未有时间学习或被训练。论文未在分析中充分控制这一混杂因素，这使得"基准快速被解决"的结论需要更谨慎的解读。

6. **对"推理"本身的定义缺失**：论文讨论了推理评估的问题，但讽刺的是，并未给出一个明确的、可操作的"推理能力"定义。7类推理分类是基于现有基准的任务类型，而非基于认知科学或逻辑学中对推理的理论定义。这使得"基准分数是否反映推理能力"的讨论缺乏清晰的判断标准。

## 相关工作

本文的工作与以下几条研究脉络紧密相关：

**基准评估的元分析**：Liao等人（2021）的元综述首次系统化地揭示了机器学习评估中的普遍失败模式，为本文的分析提供了方法论基础。本文在此基础上聚焦推理评估领域，进行了更深入的纵向分析。

**LLM推理能力的质疑研究**：GSM-Symbolic（Mirzadeh et al., 2025）通过符号化变体揭示了LLM在数学推理上的系统性局限——简单改变数值即可导致性能大幅波动。The Illusion of Thinking（Shojaee et al., 2025）通过问题复杂度透镜分析推理模型的优势与局限。RELIC（Petty et al., 2025）评估了组合指令遵循能力。Valmeekam等人（2025）系统评估了o1模型在规划与调度任务上的能力，揭示了推理模型在这些核心AI任务上的不足。这些工作共同从不同角度支持了"基准高分≠推理能力"的核心论点。

**特定领域的推理评估**：Bedi等人（2025）揭示了LLM在医学推理中的忠实度问题——模型可能给出正确答案但推理过程存在重大缺陷。Dziri等人（2023）的"Faith and Fate"分析了Transformer在组合性上的根本限制。这些领域特定的评估研究表明，推理能力的缺陷并非个别现象，而是在不同应用场景中均有体现的系统性问题。

**基准设计方法论**：WinoGrande（Sakaguchi et al., 2021）提出了基于对抗性数据收集和众包过滤的方法来提高基准质量和抗污染能力。CommonsenseQA 2.0（Talmor et al., 2022）尝试通过游戏化方式暴露AI的极限。然而本文的分析表明，即使采用这些改进方法，基准的有效生命周期仍然在不断缩短。

**认知科学视角**：Johnson-Laird（1986）的心智模型理论和Lake等人（2017）关于"像人一样学习和思考"的框架为理解推理本质提供了理论基础，本文呼吁将这些认知科学洞见整合到评估框架设计中，以实现对推理过程（而非仅推理结果）的评估。

## 评分

⭐⭐⭐

- **创新性**：★★★☆☆ — "衔尾蛇"隐喻生动，跨三大家族追踪52个基准的系统化分析视角具有新颖性，但基准饱和问题本身并非全新发现。
- **实用性**：★★☆☆☆ — 问题诊断有价值，但缺乏具体的替代方案或可操作的评估工具，对从业者的直接指导有限。
- **实验设计**：★★★☆☆ — 数据来源权威（官方技术报告），基准分类体系清晰完整，但定量分析较浅，未控制关键混杂因素，缺乏统计检验。
- **写作质量**：★★★★☆ — 论述流畅、结构清晰、隐喻贴切，附录中的基准分类表和性能趋势图表直观有效。
- **影响力**：★★★☆☆ — 对推理评估方法论的元反思有长远价值，但需要后续工作提出具体解决方案才能产生实质性变化。本文更像是一篇立场论文（position paper），为后续更具建设性的工作奠定了问题意识基础。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] I-RAVEN-X: Benchmarking Generalization and Robustness of Analogical and Mathematical Reasoning in Large Language and Reasoning Models](i-raven-x_benchmarking_generalization_and_robustness_of_analogical_and_mathemati.md)
- [\[NeurIPS 2025\] CoRe: Benchmarking LLMs' Code Reasoning Capabilities through Static Analysis Tasks](core_benchmarking_llms_code_reasoning_capabilities_through_static_analysis_tasks.md)
- [\[ACL 2026\] Scaling Evaluation-Time Compute with Reasoning Models as Evaluators](../../ACL2026/llm_reasoning/scaling_evaluation-time_compute_with_reasoning_models_as_evaluators.md)
- [\[ACL 2025\] Beyond the Answer: Advancing Multi-Hop QA with Fine-Grained Graph Reasoning and Evaluation](../../ACL2025/llm_reasoning/beyond_the_answer_advancing_multi-hop_qa_with_fine-grained_graph_reasoning_and_e.md)
- [\[ACL 2026\] MTR-Bench: A Comprehensive Benchmark for Multi-Turn Reasoning Evaluation](../../ACL2026/llm_reasoning/mtr-bench_a_comprehensive_benchmark_for_multi-turn_reasoning_evaluation.md)

</div>

<!-- RELATED:END -->
