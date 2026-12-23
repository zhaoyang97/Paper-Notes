---
title: >-
  [论文解读] Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks
description: >-
  [NeurIPS 2026][医疗 LLM][医疗大模型评测] Medmarks 提出了一个完全开源且覆盖 30 个医疗任务基准的自动化评测套件（划分可验证任务 Medmarks-V 与开放式推理任务 Medmarks-OE），系统评测了 61 个模型与 71 种配置，并将 8 个具备训练/测试集切分的环境构建为支持医疗强化学习后训练的 Medmarks-T 环境。
tags:
  - "NeurIPS 2026"
  - "医疗 LLM"
  - "医疗大模型评测"
  - "开源基准测试"
  - "临床推理"
  - "强化学习验证环境"
  - "LLM-as-a-Judge"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/medical_nlp/medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/medical_nlp/medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks

**会议**: NeurIPS 2026  
**arXiv**: [2605.01417](https://arxiv.org/abs/2605.01417)  
**代码**: [https://github.com/MedARC-AI/Medmarks](https://github.com/MedARC-AI/Medmarks)  
**领域**: 医疗 LLM  
**关键词**: 医疗大模型评测, 开源基准测试, 临床推理, 强化学习验证环境, LLM-as-a-Judge  
**网页版**: [https://papernotes.org/NeurIPS2026/medical_nlp/medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks/](https://papernotes.org/NeurIPS2026/medical_nlp/medmarks_a_comprehensive_open_source_llm_benchmark_suite_for_medical_tasks/)  

## 一句话总结
Medmarks 提出了一个完全开源且覆盖 30 个医疗任务基准的自动化评测套件（划分可验证任务 Medmarks-V 与开放式推理任务 Medmarks-OE），系统评测了 61 个模型与 71 种配置，并将 8 个具备训练/测试集切分的环境构建为支持医疗强化学习后训练的 Medmarks-T 环境。

## 研究背景与动机
随着大语言模型（LLM）被广泛探索并嵌入至医院日常行政、临床决策支持和电子病历交互等关键流程中，准确跟踪并评估前沿大模型的医疗专业能力、理解其风险边界显得尤为关键。然而，现有的医疗评测基准普遍面临性能饱和、任务代表性欠缺或生态封闭等严峻瓶颈。例如早期的 MultiMedQA 大多由基础医学多项选择题构成，目前前沿通用模型已普遍逼近性能上限；而近年来推出的基准要么高度局限于患者端对话单项场景（如 HealthBench），要么过度依赖闭源数据集或需要严格资质准入的非公开数据（如 MedHELM 仅有不足半数数据集完全开源），导致学术社区无法进行端到端的研究复现。

这一领域目前的核心矛盾在于：真实的医疗临床工作流高度复杂，既涵盖确定性的医学知识抽取、精准医学剂量与指标计算、复杂结构化病历编码，又包含非确定性的开放式临床诊疗推导、医患对话和罕见病多轮智能体探索；但社区长期缺乏一个能够兼顾「完全开源可复现」、「任务广度多样化」以及「可直接赋能后训练反馈闭环」的大规模统一评测平台。

为了填补这一空白，本文由 MedARC 与合作机构联合构建了 Medmarks 开源医疗评测套件，通过整合 30 个公开基准并引入健壮的选择题鲁棒解析器、严谨的多模型 LLM-as-a-Judge 评测机制，搭建了连接前沿模型能力横向对比与领域强化学习后训练（RLVR）的完整生态。**核心 idea：构建首个完全开源、集成 30 个基准且覆盖 61 款模型 71 种配置的医疗大模型评测套件，将任务结构化拆解为可验证评测（Medmarks-V）、开放式推断（Medmarks-OE）以及原生支持强化学习后训练环境的 Medmarks-T 闭环。**

## 方法详解

### 整体框架
Medmarks 采用模块化、易扩展的系统架构，通过统一集成 verifiers 环境框架，实现了从数据接入、提示工程、模型推理、结果裁决到强化学习反馈的全流程支持。整个流水线首先将 30 个医疗数据集标准化为统一任务接口，根据评测反馈的性质划分为确定性可验证子集（Medmarks-V，包含 19 个数据集）与开放式临床生成子集（Medmarks-OE，包含 11 个数据集）。在执行端，系统通过统一接入 Prime Intellect 推理 API 与本地高效 vLLM 实例，对 61 种大模型进行标准化推理，并经过专用的格式容错解析器和双模型评审网络完成得分汇总与赢率加权计算。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：30个完全开源医疗基准数据集"] --> B["任务分类与环境抽象<br/>基于 verifiers 库封装"]
    B --> C["分支调度：评测任务划分"]
    C --> D["确定性任务：Medmarks-V<br/>涵盖医学考试/医学计算/病历抽取"]
    C --> E["开放式任务：Medmarks-OE<br/>涵盖医患对话/诊断推理/多轮智能体"]
    D --> F["鲁棒多项选择题解析引擎<br/>思维链剥离与否定词检测"]
    E --> G["双模型 LLM-as-a-Judge 评审机制<br/>GPT-5 mini + Grok 4.1 Fast / Gemini 3 Flash"]
    F --> H["数据集规模对数加权平均胜率<br/>MWR_logN 综合指标汇总"]
    G --> H
    B -.->|包含训练/测试切分| I["Medmarks-T 强化学习环境<br/>支持 GRPO / RLVR 领域后训练"]
```

### 关键设计

**1. 鲁棒多项选择题解析引擎：解决格式不合规导致的假阴性评分**
在评估大模型处理选择题时，评测系统常因模型输出未能严格遵循格式指示而将其误判为答错。实验观察显示，不仅参数量较小的模型和特定医疗微调模型易忽略简短格式约束，即便是顶尖的前沿思考模型（如 GPT-5.1），也偶见在被要求单字母输出时生成大段推理分析。为此，Medmarks 构建了多层防御的选择题判分函数：首先自动剥离模型输出末尾悬挂的思维链痕迹（thinking traces），统一规范化大小写、标点和空白符；随后依次匹配纯选项字母、带选项标签的完整文本、常见回答引导前缀（如 "the answer is:"、"in conclusion"）以及末尾无否定修饰的选项字母；最后利用上下文否定词检测引擎（排除诸如 "C is incorrect" 等干扰项），最大程度消除格式错误带来的评测噪声。

**2. 双模型 LLM-as-a-Judge 评审机制：规避单评审模型的系统性偏见**
传统的开放式文本生成评测依赖 ROUGE-L 等字面重合指标或 BERTScore，在面对医学同义词、缩写及复杂临床语义时极易失效；而单一模型作为裁判则会引入自身偏好偏置与打分膨胀。Medmarks 借鉴了 MedHELM 框架并进行升级，建立双裁判裁决机制。经过对十余款现代中小模型的众包盲测评估，团队选定平衡性最佳的 GPT-5 mini 作为基础评审模型，并在数值评分任务中配对 Grok 4.1 Fast（防止分数漂移），在其他开放式生成任务中配对 Gemini 3 Flash Preview。对于个别专业数据集（如 MedCaseReasoning），根据人类专家打分偏好特别选用 GPT-5 nano，确保开放式评测的准确性与低成本复现性。

**3. 对数样本规模加权胜率指标：统一跨难度与跨题量基准的综合排名**
为了在多达 30 个不同题量、不同难度的子基准上公平衡量模型综合能力，Medmarks 采用了数据集样本量对数加权的平均胜率（Weighted Mean Win Rate）。设针对数据集 $d \in \mathcal{D}$，模型 $m$ 与模型 $m'$ 的原始评测得分为 $s_{m,d}$ 和 $s_{m',d}$，定义胜者指示函数 $\mathbb{I}_{m,m',d} \in \{1, 0.5, 0\}$ 分别表示胜、平、负。模型 $m$ 在单数据集上的胜率定义为：
$$\mathrm{WR}_d(m) = \frac{1}{|\mathcal{M}| - 1} \sum_{m' \in \mathcal{M}} \mathbb{I}_{m,m',d}$$
在聚合跨数据集的总成绩时，采用基于样本数 $N_d$ 的对数加权平均，既避免了样本量庞大的单个数据集主导排名，又合理体现了大规模数据集的统计置信度：
$$\mathrm{MWR}_{\log N}(m) = \frac{\sum_{d \in \mathcal{D}} \log(N_d) \, \mathrm{WR}_d(m)}{\sum_{d \in \mathcal{D}} \log(N_d)}$$

**4. Medmarks-T 医疗强化学习环境：打通评测基准到模型推理进化的闭环**
Medmarks 并不局限于静态被动评测，其核心创新之一是将 8 个具备明确训练集/测试集切分的数据集（MedQA、MedMCQA、PubMedQA、MedCalc-Bench、MeQSum、MEDEC、MedDialog、MedCaseReasoning）标准化封装为可交互的 `verifiers` 强化学习环境集合（Medmarks-T）。每个环境均配备显式定义的奖励函数——涵盖规则计算验证器（容差 $5\%$）、离散选择题正确性判定以及 LLM-as-a-Judge 动态打分。研究团队基于 Prime-RL 框架与 GRPO 变体算法，直接展示了利用 Medmarks-T 对 Qwen-3-4B-Instruct 进行多任务强化学习后训练（RLVR）的可行性，为医疗专业推理能力的飞轮迭代提供了直接的基础设施支持。

## 实验关键数据

### 主实验
论文对 61 款模型进行了系统评测，涵盖专有前沿商业 API、开源权重模型、通用底座及医疗专用微调模型。以下展示可验证任务子集 Medmarks-V 与开放式子集 Medmarks-OE 的核心模型表现对比：

| 模型分类与名称 | 模型规模 | Medmarks-V 胜率 (MWR) | Medmarks-OE 胜率 (MWR) | 综合特性与表现总结 |
|----------------|----------|-----------------------|------------------------|--------------------|
| Gemini 3 Pro Preview | API | 0.6628 | 0.4713 | 结构化客观题第一；开放式任务得分明显落后 |
| GPT-5.1 (med reasoning) | API | 0.6395 | 0.6244 | 双榜综合极度均衡，客观与开放式推理皆处顶尖 |
| Grok 4 | API | 0.6343 | — | 依赖大量思考 token 换取高胜率，选项顺序敏感 |
| Claude Sonnet 4.5 | API | 0.6258 | 0.4998 | 非思考模式下表现稳健，token 生成效率极高 |
| GPT-5.2 (med reasoning) | API | 0.6236 | 0.6389 | 开放式任务 Medmarks-OE 榜首 |
| GLM 4.7 FP8 | Large | 0.6199 | 0.4519 | 开源大模型第一梯队，客观题接近专有前沿 |
| Qwen3 235B-A22B Thinking | Large | 0.6032 | 0.5161 | 开源思考模型最优之一，跨任务泛化稳定 |
| Baichuan M3 235B | Large | 0.5983 | 0.5678 | 医疗微调大模型，开放式任务显著超越通用基底 |
| gpt-oss 120b (high reasoning) | Large | 0.5865 | 0.5507 | 西方开源模型中最强，高思考预算提升显著 |
| Baichuan M2 32B | Medium | 0.5520 | 0.4761 | 医疗专用中等模型，击败多款更大参数通用模型 |
| Qwen3 30B-A3B Thinking | Medium | 0.5587 | 0.4130 | 显著越级超越同尺寸均值，轻量化推理代表 |
| Qwen3 8B (Thinking) | Small | 0.5019 | 0.3634 | 小型开源模型表现优异，胜率破 0.50 |

### 关键机制与消融分析
论文对模型尺寸越级效应、医疗微调收益、思考预算控制（gpt-oss）以及多项选择题顺序鲁棒性展开了深入的消融对比分析：

| 评估维度 / 模型对比配置 | 胜率 (MWR) | 胜率变动 / 差值 | 机制说明与核心结论 |
|-------------------------|------------|-----------------|--------------------|
| 尺寸基准：Tiny 平均水平 | 0.3730 | 基准 | 参数量直接制约基础医学常识与指令遵循能力 |
| 尺寸基准：Small 平均水平 | 0.4550 | +0.0820 | 相比 Tiny 跃升明显 |
| 尺寸越级：Qwen3 4B Thinking | 0.4891 | +0.0341 vs Small | 4B 思考模型大幅超越 Small 档位整体平均水平 |
| 尺寸越级：Qwen3 14B Thinking | 0.5367 | +0.0347 vs Medium | 14B 思考模型越级超越 Medium 档位整体平均水平 |
| 通用基底：Gemma 3 4B | 0.3214 | 基准 | 缺少医疗领域专业数据注入的通用基础模型 |
| 医疗微调：MedGemma 4B | 0.3779 | +0.0565 | 医疗领域自适应显著提升医学概念理解 |
| 医疗微调：MedGemma 27B vs Gemma 3 27B | 0.5024 vs 0.4610 | +0.0414 | 27B 尺度下领域微调依然带来稳定帕累托增益 |
| 思考预算：gpt-oss 120b (low) | 0.5524 | -0.0247 vs med | 低思考 token 预算下推理链条受限 |
| 思考预算：gpt-oss 120b (med) | 0.5771 | 基准 | 默认中等思考预算 |
| 思考预算：gpt-oss 120b (high) | 0.5865 | +0.0940 vs low | 提升思考 token 几乎在除特定反事实外的全部数据集单调涨点 |
| 量化分析：Qwen3 30B FP8 vs 8-bit vs 4-bit | 0.5601 / 0.5591 / 0.5481 | -0.0120 (4-bit) | 8-bit/FP8 量化性能几乎无损，4-bit 开始产生稳定性能惩罚 |

### 关键发现
- **前沿专有模型具有巨大的 Token 效率优势**：GPT-5.1、GPT-5.2 以及非思考模式下的 Claude Sonnet 4.5 在实现高于 0.62 胜率的同时，平均单题生成 Token 数维持在 500 以内。相比之下，部分开源大模型（如 GLM 4.7 FP8）需要消耗超过 2,700 个 Token 才能逼近类似胜率，Token 计算代价高出 5 倍以上。
- **思考模型存在普遍的「错误过度思考（Overthinking）」现象**：统计显示，模型在最终答错的题目上生成的推理 Token 数显著多于答对的题目（例如 Mirothinker 1.5 30B 在错误题目中有高达 13% 触及 32K 截断上限）。这表明过长的推理链多源于模型面对陌生高难知识时的无效推导，而非思考导致了答错。
- **选项顺序偏差与干扰项脆弱性普遍存在**：通过对选择题选项顺序随机打乱并重复评测（3 次 rollout），所有模型均展现出不同程度的分数抖动，且参数越小的模型受选项顺序影响越严重。在专有模型中，Grok 4 的顺序波动方差明显偏高；而在引入额外干扰项的 MedBullets 测试中，模型表现出现显著下滑，暴露了临床事实信心的不足。

## 亮点与洞察
- **完全开源的 30 任务全景评估生态**：不同于以往部分闭源、受限于资格认证的基准，Medmarks 首次实现了所有 30 个基准代码和数据的彻底公开，确立了医疗 AI 领域公开透明的新评测标杆。
- **将评测基准转化为 RLVR 训练场**：通过 verifiers 框架将 Medmarks-T 具象化为强化学习环境，把原本被动的能力打分器转变为能够利用规则和模型奖励直接演进临床推理策略的交互闭环。

## 局限与展望
- **单轮文本主导与多模态维度缺失**：作者指出 Medmarks 当前虽然囊括了 AgentClinic 等探索性环境，但主体仍偏向单轮文本问答，且目前完全缺乏对医学影像（如 X-ray、CT、病理切片）等多模态关键临床能力的支持。
- **安全伦理与偏见评估不足**：当前评测主要关注认知推理的正确率，针对医疗建议的去偏见、临床安全性边界、患者伦理合规等维度的覆盖仍处于起步阶段。

## 相关工作与启发
- **vs MedHELM**：MedHELM 覆盖了 35 个真实世界医疗任务，但其仅有 14 个数据集完全公开，其余多数依赖 PhysioNet 资格审查或完全私有；Medmarks 实现了 30 个基准全部开源，并且纳入了 61 个模型的超大规模横向对比。
- **vs MultiMedQA / HealthBench**：MultiMedQA 结构单一且已被现代前沿大模型全面打爆饱和；HealthBench 仅专注于医患开放对话。Medmarks 同时融合了可验证客观任务、深层次开放临床诊断及智能体环境，建立了更具挑战性的梯度。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立兼顾全开源、跨客观/开放式双评测体系并原生支持 RLVR 环境的医疗评估套件。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 61 款模型、71 种配置、横跨 Token 消耗、量化、选项顺序敏感度与多轮强化学习验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨清晰，实验分类合理且各模块深入详实。
- 价值: ⭐⭐⭐⭐⭐ 为开源医疗大模型演化指明了从被动测评走向强化学习主动进化的明确路径。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] Measuring Stability Beyond Accuracy in Small Open-Source Medical Large Language Models for Pediatric Endocrinology](../../AAAI2026/medical_nlp/measuring_stability_beyond_accuracy_in_small_open-source_medical_large_language_.md)
- [\[NeurIPS 2026\] MedZERO: Self-Evolving Agents for Open-Ended Medical Reasoning Through Controlled Knowledge Accumulation](https://papernotes.org/NeurIPS2026/medical_nlp/medzero_self_evolving_agents_for_open_ended_medical_reasoning_through_contr/)
- [\[ICLR 2026\] MedAraBench: Large-scale Arabic Medical Question Answering Dataset and Benchmark](../../ICLR2026/medical_nlp/medarabench_large-scale_arabic_medical_question_answering_dataset_and_benchmark.md)
- [\[NeurIPS 2026\] EHRNote-ChatQA: A Benchmark for Evidence-Grounded Multi-Turn Clinical Question Answering over Longitudinal Discharge Summaries](https://papernotes.org/NeurIPS2026/medical_nlp/ehrnote-chatqa_a_benchmark_for_evidence-grounded_multi-turn_clinical_question_an/)
- [\[ACL 2026\] HeteroRAG: A Heterogeneous Retrieval-Augmented Generation Framework for Medical Vision Language Tasks](../../ACL2026/medical_nlp/heterorag_a_heterogeneous_retrieval-augmented_generation_framework_for_medical_v.md)

</div>

<!-- RELATED:END -->
