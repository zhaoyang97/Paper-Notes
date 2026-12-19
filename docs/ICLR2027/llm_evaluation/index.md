---
title: >-
  ICLR2027 LLM评测论文汇总 · 23篇论文解读
description: >-
  23篇ICLR2027的 LLM 评测方向论文解读，涵盖 LLM、布局/合成、对抗鲁棒、人脸/视线、Agent、对齐/RLHF等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "ICLR2027"
  - "LLM 评测"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "布局/合成"
  - "对抗鲁棒"
  - "人脸/视线"
  - "Agent"
  - "对齐/RLHF"
item_list:
  - u: "are_near-tied_llm_rankings_robust_to_family-dif-guided_benchmark_recomposition/"
    t: "Are Near-Tied LLM Rankings Robust to Family-DIF-Guided Benchmark Recomposition?"
  - u: "beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte/"
    t: "Beneath the Surface: Investigating LLMs' Capabilities for Communicating with Subtext"
  - u: "beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr/"
    t: "Beyond Tables: Doc2DB-Bench for Relationally Faithful Document-to-Database Construction"
  - u: "calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges/"
    t: "Calibrate, Don't Curate: Label-Efficient Estimation from Noisy LLM Judges"
  - u: "chronicles-ocr_a_cross-temporal_perception_benchmark_for_the_evolutionary_trajec/"
    t: "Chronicles-OCR: A Cross-Temporal Perception Benchmark for the Evolutionary Trajectory of Chinese Characters"
  - u: "civworldbench_evaluating_language_world_models_in_structured_multi-agent_sandbox/"
    t: "CivWorldBench: Evaluating Language World Models in Structured Multi-Agent Sandbox Worlds"
  - u: "dataset_signatures_in_human-llm_interactions_and_user_modeling/"
    t: "Dataset Signatures in Human-LLM Interactions and User Modeling"
  - u: "does_steering_break_your_model_a_multi-dimensional_evaluation_suite_for_llm_stee/"
    t: "Does Steering Break Your Model? A Multi-Dimensional Evaluation Suite for LLM Steering Methods"
  - u: "eudaimonia_evaluating_undesirable_dynamics_in_ai/"
    t: "EUDAIMONIA: Evaluating Undesirable Dynamics in AI"
  - u: "eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights/"
    t: "EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights"
  - u: "evaluating_alignment_of_behavioral_dispositions_in_llms/"
    t: "Evaluating Alignment of Behavioral Dispositions in LLMs"
  - u: "explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds/"
    t: "ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds"
  - u: "fastkernels_benchmarking_gpu_kernel_generation_in_production/"
    t: "FastKernels: Benchmarking GPU Kernel Generation in Production"
  - u: "interaction-as-a-judge/"
    t: "Interaction-as-a-Judge"
  - u: "judgeprofile_understanding_and_steering_subjectivity_in_llm_judges/"
    t: "JudgeProfile: Understanding and Steering Subjectivity in LLM Judges"
  - u: "llm-as-a-verifier_a_general-purpose_verification_framework/"
    t: "LLM-as-a-Verifier: A General-Purpose Verification Framework"
  - u: "measuring_combinatorial_creativity_in_llms/"
    t: "Measuring Combinatorial Creativity in LLMs"
  - u: "measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver/"
    t: "Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification"
  - u: "oracle_gaps_in_reliability_coverage_sampling_noise_or_policy_specialization/"
    t: "Oracle Gaps in Reliability Coverage: Sampling Noise or Policy Specialization?"
  - u: "predictable_performance_is_suboptimal_and_what_it_means_for_model_routing/"
    t: "Predictable performance is suboptimal, and what it means for model routing"
  - u: "spurious_prompts_can_irrelevant_prompts_steer_large_language_models/"
    t: "Spurious Prompts: Can Irrelevant Prompts Steer Large Language Models?"
  - u: "unsatz_evaluating_scientific_discovery_without_a_given_ansatz/"
    t: "Unsatz: Evaluating Scientific Discovery Without a Given Ansatz"
  - u: "you_dont_need_to_run_every_eval/"
    t: "You Don't Need to Run Every Eval"
item_total: 23
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📊 LLM 评测

**🔬 ICLR2027** · **23** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (4)](../../AAAI2027/llm_evaluation/index.md) · [🧠 NeurIPS2026 (36)](../../NeurIPS2026/llm_evaluation/index.md) · [💬 EMNLP2026 (10)](../../EMNLP2026/llm_evaluation/index.md) · [🔬 ICLR2026 (132)](../../ICLR2026/llm_evaluation/index.md) · [💬 ACL2026 (100)](../../ACL2026/llm_evaluation/index.md) · [🧪 ICML2026 (40)](../../ICML2026/llm_evaluation/index.md)

🔥 **高频主题：** LLM ×7

**[Are Near-Tied LLM Rankings Robust to Family-DIF-Guided Benchmark Recomposition?](are_near-tied_llm_rankings_robust_to_family-dif-guided_benchmark_recomposition.md)**

:   本文提出基于无家族标签谱 MIRT 与所有者隔离交叉拟合的家族 DIF 基准重构审计框架，在五个主流 LLM 基准上证明：即便整体排行榜高度相关（$\tau_b = 0.900\text{--}0.948$），在四个基准中初始分差在 1 个百分点以内的跨家族近邻模型仍有 30.9%–47.1% 发生排名翻转，超出蓝图匹配随机子测验 16.9–28.6 个百分点（$p = 0.001$）。

**[Beneath the Surface: Investigating LLMs' Capabilities for Communicating with Subtext](beneath_the_surface_investigating_llms_capabilities_for_communicating_with_subte.md)**

:   本文提出了一套包含多智能体桌游与长文本寓言的四环境评测套件，系统量化了前沿大语言模型运用和理解「潜台词」的能力，发现当前模型普遍过度直白、难以隐式推断共同背景，且在信息不对称下的深度隐喻写作中成功率极低。

**[Beyond Tables: Doc2DB-Bench for Relationally Faithful Document-to-Database Construction](beyond_tables_doc2db-bench_for_relationally_faithful_document-to-database_constr.md)**

:   本文提出面向文档到关系数据库构建（Doc2DB）的评测基准 Doc2DB-Bench，通过双支柱能力分类体系与可控的 DB2Doc 逆向合成管线生成 203 篇跨 7 大领域的长文档实例，系统揭示了当前前沿 LLM 在局部实体抽取之外仍难以胜任跨表关系对齐、多跳结构推理与完整性约束检验。

**[Calibrate, Don't Curate: Label-Efficient Estimation from Noisy LLM Judges](calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges.md)**

:   本文证明在拥有标注校准集的多评审成对比较任务中，先聚合全部评审再做正则化 Beta 校准（而非按准确率筛选 Top-k 强评审）能在四个 LLM 评测与奖励模型基准上一致降低校准负对数似然（NLL），在 RewardBench 2 上将 NLL 从 Top-5 的 0.013 降至 0.006，并给出信息论单调性与校准陪审团定理的理论解释及可操作的诊断边界。

**[Chronicles-OCR: A Cross-Temporal Perception Benchmark for the Evolutionary Trajectory of Chinese Characters](chronicles-ocr_a_cross-temporal_perception_benchmark_for_the_evolutionary_trajec.md)**

:   本文构建了首个覆盖汉字“七体”完整演变轨迹的跨时代视觉感知基准 Chronicles-OCR（2,800 张均衡图像），通过阶段自适应标注与四项解耦评测任务揭示了当前主流 VLLM 在古文字定位、释读及成熟书体细粒度笔画辨识上的系统性瓶颈。

**[CivWorldBench: Evaluating Language World Models in Structured Multi-Agent Sandbox Worlds](civworldbench_evaluating_language_world_models_in_structured_multi-agent_sandbox.md)**

:   本文基于开源策略游戏引擎 Freeciv 构建了多智能体语言世界模型评测基准 CivWorldBench（475 个世界、1,900 个决策点、18,499 条提示），在同一演化动力学下同步评测关联预测、隐状态信念推断与配对干预预测，并发现当前前沿模型擅长趋势外推但普遍缺乏因果模拟与效应幅度校准能力。

**[Dataset Signatures in Human-LLM Interactions and User Modeling](dataset_signatures_in_human-llm_interactions_and_user_modeling.md)**

:   本文系统检验了七大主流人机对话数据集中的「数据集签名」，发现仅凭用户侧文本即可远高于随机概率识别对话来源且该差异无法被人工分类体系解释，进而证明这些签名会遗传给用户模型、显著改变助手评测结论与用户模型排名，并提出基于分类器重要性重采样的目标域数据选择方法。

**[Does Steering Break Your Model? A Multi-Dimensional Evaluation Suite for LLM Steering Methods](does_steering_break_your_model_a_multi-dimensional_evaluation_suite_for_llm_stee.md)**

:   本文提出面向大语言模型激活引导方法的双轴多维评测套件 SteerScope，通过 15 项指标系统刻画 23 种方法在目标效果、多维副作用、跨语言泛化与数据依赖性上的权衡，发现现有激活引导方法在综合权衡上仍未超越 Prompt Steering 基线。

**[EUDAIMONIA: Evaluating Undesirable Dynamics in AI](eudaimonia_evaluating_undesirable_dynamics_in_ai.md)**

:   本文提出面向人机社交边界的 Social AI Design Code，并基于 WildChat 真实对话通过弱到强级联过滤、多模型联合重标注与受控改写构建了包含 969 条首轮查询（3,147 项违规检测）及 229 段留存多轮对话（728 项检测）的 EUDAIMONIA 基准，在 26 个主流 LLM 上揭示了能力提升与延伸思考均不能自动消除社交对齐风险。

**[EurekaBench: Measuring Agentic Ability to Discover New Scientific Insights](eurekabench_measuring_agentic_ability_to_discover_new_scientific_insights.md)**

:   本文提出跨领域科学发现基准 EurekaBench（覆盖 6 大学科、26 个长程实验任务与 306 个专家核验科学洞察问题），揭示当前前沿 AI 智能体虽在预测精度上逼近人类科学家（47.4% vs 48.8%），但在满足基础科学约束与产出可外推科学洞察上仍大幅落后（综合条件得分最高仅 29.8%，远低于人类的 63.7%）。

**[Evaluating Alignment of Behavioral Dispositions in LLMs](evaluating_alignment_of_behavioral_dispositions_in_llms.md)**

:   本文提出 Star 评测框架，将心理测量问卷改编为 2,262 道经人工验证并附带 23k 条人类偏好标注的情境判断测验（SJT），评测 25 个大语言模型后发现：高共识场景下前沿模型仍有 15–20% 与人类共识相悖，低共识场景下模型建议高度趋同（跨模型一致性仍超 83%），且模型自报问卷结果无法预测其真实建议行为。

**[ExplorationBench: Measuring AI Systems' Exploration in Verifiable Alien Worlds](explorationbench_measuring_ai_systems_exploration_in_verifiable_alien_worlds.md)**

:   本文提出 ExplorationBench，通过构建语义反直觉且可精确执行的异星编程语言（AlienCode）与自然演绎系统（AlienLogic）两大沙盒，系统评测 10 个前沿 AI 系统在多轮自主探针实验后发现未知规则并闭卷迁移到新任务的能力，揭示了前沿模型虽能借探索大幅提分（AlienCode 最高达 89.0%），但轨迹波动高达 73.3 个百分点且存在「知道规则却用不对」的显著执行鸿沟。

**[FastKernels: Benchmarking GPU Kernel Generation in Production](fastkernels_benchmarking_gpu_kernel_generation_in_production.md)**

:   本文提出面向生产级推理系统的 GPU 核函数生成基准 FastKernels（涵盖 8 大类 47 个真实架构、384 个组合式 L1–L4 任务及跨架构端到端指标 MacroEval），在对 5 个代表性 Agent 共计 6,900 Agent-小时的评测中揭示：孤立算子级 1.6–6.6× 的加速在端到端部署中萎缩至最高 1.25×，仅 20% 的获胜核函数集能直接正确运行，且孤立算子级榜单会错误排序 Agent。

**[Interaction-as-a-Judge](interaction-as-a-judge.md)**

:   本文系统提出并研究了 Interaction-as-a-Judge 范式，让计算机操作智能体（CUA）直接与网页和游戏等交互式应用交互并产出多模态轨迹作为评判依据，在人类偏好预测、需求验证、推理时迭代修复和无代码强化学习后训练四条链路上均显著优于静态代码或截图评测。

**[JudgeProfile: Understanding and Steering Subjectivity in LLM Judges](judgeprofile_understanding_and_steering_subjectivity_in_llm_judges.md)**

:   本文提出 JudgeProfile 框架，将 LLM 裁判的成对偏好分解为「属性感知」与「优先级加权」两个阶段，在涵盖 50,013 对回复、21 个模型与 87 个属性的 SubjectiveSet 上发现裁判分歧背后存在高达 85.9% 的「隐性感知共识」，并证明仅重加权固定属性判断即可将平均参考标签一致率从 66.48% 提升至 71.97%，在少样本下全面超越 LoRA 微调，在同属性预算下优于准则提示（rubric prompting）。

**[LLM-as-a-Verifier: A General-Purpose Verification Framework](llm-as-a-verifier_a_general-purpose_verification_framework.md)**

:   本文提出免训练的通用验证框架 **LLM-as-a-Verifier**，通过计算评分词元完整 logits 分布的期望值得到连续奖励，沿评分粒度、重复评估与准则分解三个维度扩展验证能力，并结合概率枢轴锦标赛（PPT）将多候选排序复杂度从 $\mathcal{O}(N^2)$ 降至 $\mathcal{O}(Nk)$，在 Terminal-Bench V2（86.5%）、SWE-Bench Verified（78.2%）、RoboRewardBench（87.4%）和 MedAgentBench（73.3%）上均取得 SOTA。

**[Measuring Combinatorial Creativity in LLMs](measuring_combinatorial_creativity_in_llms.md)**

:   本文提出面向大语言模型与人类的开放式组合创造力评测基准 **Kombine**，涵盖远距联想、结构类比与概念融合三项任务及基于结构映射的新概念发明，在 35 个 LLM 与 75 名人类受试者上揭示了模型的抽象瓶颈、发明同质化现象以及人机语义空间的显著互补性。

**[Measuring Progress in Reasoning Toward Mathematical Discovery with Automatic Verification](measuring_progress_in_reasoning_toward_mathematical_discovery_with_automatic_ver.md)**

:   本文提出包含 113 道以未解研究问题为主的数学基准 HorizonMath 及配套开源自动验证框架，借助「生成器-验证器鸿沟」无需形式化证明或人工评审即可自动化评测前沿模型的数学发现能力，并在评测中实际发现了 6 个新研究结果。

**[Oracle Gaps in Reliability Coverage: Sampling Noise or Policy Specialization?](oracle_gaps_in_reliability_coverage_sampling_noise_or_policy_specialization.md)**

:   本文提出基于已有采样响应的双零假设重分配检验与路由/混合理论界，证明在轻量后训练的视觉语言模型策略池中，看似可观的可靠性覆盖率 Oracle 差距绝大部分源自有限采样的“赢家诅咒”，只有在更强跨数据集训练产生真实特化且处于专家分化的高阈值区间时，路由器才能稳定回收增益。

**[Predictable performance is suboptimal, and what it means for model routing](predictable_performance_is_suboptimal_and_what_it_means_for_model_routing.md)**

:   本文从理论和实验两方面证明，独立性能预测器相对模型自身置信度的优势完全受限于候选模型的次优性与预测器新增参数带来的容量增益，这一上界同样支配两模型级联路由中可额外捕获的弱模型错误，且任务微调会显著削弱独立预测器与学习型路由器的边际收益。

**[Spurious Prompts: Can Irrelevant Prompts Steer Large Language Models?](spurious_prompts_can_irrelevant_prompts_steer_large_language_models.md)**

:   本文提出「虚假提示（Spurious Prompts）」概念及一套纯黑盒演化搜索流程，证明表面上与目标任务毫无语义关联的自然语言系统提示，不仅能在推理与问答基准上追平甚至超越 Zero-Shot CoT 与 PromptWizard（在 Qwen3.5-27B 七项基准均值上达 73.24%，领先 PromptWizard 5.25 个百分点），还能在不做显式指令的情况下将模型隐蔽操控至选错、恒选 A 选项或输出特定数值属性。

**[Unsatz: Evaluating Scientific Discovery Without a Given Ansatz](unsatz_evaluating_scientific_discovery_without_a_given_ansatz.md)**

:   本文提出面向 LLM 智能体的交互式科学发现基准 `unsatz`，要求智能体在预算约束下自主购买实验、在无给定试探形式（ansatz）的前提下用可执行建模语言构造含隐状态与噪声通道的系统模型，并仅以域外、干预与长时程隐藏测试的预测表现打分；评测 9 个前沿模型覆盖 20 个领域共 80 个系统后发现，最强模型也仅解出 60%，且多数失败源于模型结构与方程形式缺陷而非实验数据不足。

**[You Don't Need to Run Every Eval](you_dont_need_to_run_every_eval.md)**

:   本文整理了一个涵盖 84 个前沿模型与 133 个基准的公开分数矩阵，发现其有效秩为 2，并据此提出基于 logit 空间偏置分解交替最小二乘（Logit Bias ALS）的分数预测器 BenchPress：在 100% 覆盖率下将留出分数的中位绝对误差压至 4.63 分，仅运行 5 个精选探针基准即可将整体成绩单预测误差降至 3.93 分，并配套混合可靠性估计器为每次预测提供可信度与保形预测区间。
