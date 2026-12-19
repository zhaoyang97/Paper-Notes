---
title: >-
  EMNLP2026 安全论文汇总 · 21篇论文解读
description: >-
  21篇EMNLP2026的安全方向论文解读，涵盖对抗鲁棒、LLM、对话系统、推理、对齐/RLHF等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "EMNLP2026"
  - "安全"
  - "论文解读"
  - "论文笔记"
  - "对抗鲁棒"
  - "LLM"
  - "对话系统"
  - "推理"
  - "对齐/RLHF"
item_list:
  - u: "skillharm_lifecycle_aware_skill_based_attacks_via_automated_construction/"
    t: "SkillHarm: Lifecycle-Aware Skill-Based Attacks via Automated Construction"
  - u: "reinforcement_learning_improves_traversal_of_parametric_knowledge_in_llms/"
    t: "Reinforcement Learning Improves Traversal of Parametric Knowledge in LLMs"
  - u: "mitigating_llm_over_refusal_via_dynamic_semantic_routing_calibration_1413/"
    t: "Mitigating LLM Over-Refusal via Dynamic Semantic Routing Calibration"
  - u: "on_the_sensitivity_of_instruction_tuned_llms_to_harmful_1484/"
    t: "On the Sensitivity of Instruction-tuned LLMs to Harmful Sentences in Long Inputs"
  - u: "llm_reasoning_for_machine_translation_synthetic_data_and_verification/"
    t: "LLM Reasoning for Machine Translation: Synthetic Data Generation over Thinking Tokens"
  - u: "recognitionrefusal_misalignment_in_llms_why_models_answer_structurally_unanswera/"
    t: "Recognition–Refusal Misalignment in LLMs: Why Models Answer Structurally Unanswerable Questions"
  - u: "pisanitizer_preventing_prompt_injection_to_long_context_llms_via_prompt_sanitiza/"
    t: "PISanitizer: Preventing Prompt Injection to Long-Context LLMs via Prompt Sanitization"
  - u: "castle_a_comprehensive_benchmark_for_evaluating_safety_alignment_under_dy/"
    t: "CASTLE: A Comprehensive Benchmark for Evaluating Safety Alignment Under Dynamic Conversational Contexts"
  - u: "counter_geo_bench_evaluating_defenses_against_information_1472/"
    t: "Counter-GEO-Bench: Evaluating Defenses Against Information-Distorting Generative Engine Optimization"
  - u: "your_agent_their_asset_a_real_world_safety_analysis_of_openclaw/"
    t: "Your Agent, Their Asset: A Real-World Safety Analysis of OpenClaw"
  - u: "addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399/"
    t: "Addressing Corpus Knowledge Poisoning Attacks on RAG Using Sparse Attention"
  - u: "ai_psychosis_does_conversational_ai_amplify_delusions/"
    t: "AI Psychosis: Does Conversational AI Amplify Delusions?"
  - u: "alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification/"
    t: "ALERT: Zero-shot LLM Jailbreak Detection via Internal Discrepancy Amplification"
  - u: "assessing_adversarial_robustness_of_latent_reasoning_models_1421/"
    t: "Assessing Adversarial Robustness of Latent Reasoning Models"
  - u: "identify_classify_act_per_instruction_controlled_compliance_for_llms_over_exte/"
    t: "Identify, Classify, Act: Per-Instruction Controlled Compliance for LLMs over External Data"
  - u: "lora_patch_defending_against_backdoored_lora_adapters_via_1475/"
    t: "LoRA-Patch: Defending Against Backdoored LoRA Adapters via Directional Steering"
  - u: "parshate_a_benchmark_dataset_for_hate_and_target_detection_1406/"
    t: "ParsHate: A Benchmark Dataset for Hate and Target Detection in Persian"
  - u: "resource_consumption_threats_in_large_language_models_a_1444/"
    t: "Resource Consumption Threats in Large Language Models: A Survey"
  - u: "stop_training_against_soft_users_mentalized_adversarial_self_1516/"
    t: "Stop Training Against Soft Users: Mentalized Adversarial Self-Play for Proactive Dialogue"
  - u: "understanding_and_mitigating_cross_lingual_privacy_leakage_via_language_specific/"
    t: "Understanding and Mitigating Cross-lingual Privacy Leakage via Language-specific and Universal Privacy Neurons"
  - u: "voices_across_registers_corpus_conditioned_vernacular_jailbrea/"
    t: "Voices Across Registers: Corpus-Conditioned Vernacular Jailbreaks against Aligned LLMs via Fanfiction Subgenres"
item_total: 21
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔒 安全

**💬 EMNLP2026** · **21** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (38)](../../ICLR2027/llm_safety/index.md) · [🤖 AAAI2027 (14)](../../AAAI2027/llm_safety/index.md) · [🧠 NeurIPS2026 (48)](../../NeurIPS2026/llm_safety/index.md) · [🎞️ ECCV2026 (13)](../../ECCV2026/llm_safety/index.md) · [📷 CVPR2026 (166)](../../CVPR2026/llm_safety/index.md) · [🔬 ICLR2026 (329)](../../ICLR2026/llm_safety/index.md)

🔥 **高频主题：** 对抗鲁棒 ×5 · LLM ×4 · 对话系统 ×3 · 推理 ×2 · 对齐/RLHF ×2

**[SkillHarm: Lifecycle-Aware Skill-Based Attacks via Automated Construction](skillharm_lifecycle_aware_skill_based_attacks_via_automated_construction.md)**

:   针对智能体 Skill 拥有特权调用却缺乏生命周期安全评测的盲区，本文提出首个覆盖单会话固定载荷与跨会话自变异中毒的生命周期攻击基准 SKILLHARM，并借助自然语言 Harness 驱动的自动化 Coding Agent 构建了 879 个高质量攻击样本与确定性评估器。

**[Reinforcement Learning Improves Traversal of Parametric Knowledge in LLMs](reinforcement_learning_improves_traversal_of_parametric_knowledge_in_llms.md)**

:   本文通过系统实验打破了"强化学习牺牲参数化记忆换取推理能力（对齐税）"的传统认知，揭示出 Instruct 模型的知识缺陷实质上是缺乏访问与层次遍历策略，而 RL 是通过迭代的策略内探索（on-policy exploration）内化了分层寻路策略，从而显著激活了模型内部潜藏的深层参数化知识。

**[Mitigating LLM Over-Refusal via Dynamic Semantic Routing Calibration](mitigating_llm_over_refusal_via_dynamic_semantic_routing_calibration_1413.md)**

:   针对大语言模型在包含敏感词的良性指令上因注意力错误纠缠而过度拒绝的问题，本文提出了无需微调的动态语义路由校准框架（SRC），通过定位并抑制过敏安全头、结合首词拒绝倾向判别与双分支 logits 融合，在消除良性误拒的同时完美保持对恶意输入的防御能力。

**[On the Sensitivity of Instruction-tuned LLMs to Harmful Sentences in Long Inputs](on_the_sensitivity_of_instruction_tuned_llms_to_harmful_1484.md)**

:   本文系统评估了指令微调大模型在长文本（最高 30,000 tokens）中稀疏嵌入有害句子时的检测与定位敏感度，发现模型存在先升后降的非单调流行度敏感性、显著的稀释效应、前置优先的位置偏差以及对隐式有害识别脆弱等核心规律。

**[LLM Reasoning for Machine Translation: Synthetic Data Generation over Thinking Tokens](llm_reasoning_for_machine_translation_synthetic_data_and_verification.md)**

:   本文系统评估了通用大推理模型在机器翻译中的思考 token 价值，证实通用思考过程不仅未提升翻译质量反而带来额外推理开销，并提出利用模块化翻译策略合成包含候选译文的高质量中间轨迹，揭示出性能增益源自中间翻译片段而非周围推理文本，最终证明利用教师模型清洗目标译文或扩充平行语料远胜于蒸馏思考过程。

**[Recognition–Refusal Misalignment in LLMs: Why Models Answer Structurally Unanswerable Questions](recognitionrefusal_misalignment_in_llms_why_models_answer_structurally_unanswera.md)**

:   大语言模型在面对数学未定义和代码运行时异常等结构不可解问题时，其隐藏状态早在生成首个 token 前便已线性编码了不可解信号（均值 AUC 0.939），但该识别方向与经典安全拒答方向近乎正交（余弦相似度仅 0.087），导致不可解识别未能有效路由至拒答机制而产生错误作答。

**[PISanitizer: Preventing Prompt Injection to Long-Context LLMs via Prompt Sanitization](pisanitizer_preventing_prompt_injection_to_long_context_llms_via_prompt_sanitiza.md)**

:   针对长上下文大语言模型容易被微小比例的恶意注入指令劫持的问题，本文提出 PISanitizer，利用故意引导模型遵循上下文所有指令的净化 Prompt，通过层级降噪注意力聚合与连续 Token 峰值滤波精准定位并剔除恶意注入片段，在长文本与 Agent 场景下将攻击成功率降至接近零且保持任务效用。

**[CASTLE: A Comprehensive Benchmark for Evaluating Safety Alignment Under Dynamic Conversational Contexts](castle_a_comprehensive_benchmark_for_evaluating_safety_alignment_under_dy.md)**

:   华东师范大学等提出首个基于教育心理学理论的大规模个性化安全基准 CASTLE，涵盖 15 个教育安全风险领域与 14 项多维度学生画像属性，构建了 92,908 个中英双语交互场景，揭示了主流大模型在通用无画像设置下个性化安全得分全线低于 2.5/5 分的严重缺陷，并证实强化学习与显式画像引导能显著弥补该安全鸿沟。

**[Counter-GEO-Bench: Evaluating Defenses Against Information-Distorting Generative Engine Optimization](counter_geo_bench_evaluating_defenses_against_information_1472.md)**

:   本文提出了首个针对信息扭曲生成引擎优化（GEO）攻击的安全防御基准 COUNTER-GEO-BENCH，设计了信息保留（IP）与信息扭曲（ID）成对控制实验，揭示了现存主流护栏对流畅事实操纵几乎完全失效乃至恶化生成的困境，并提出了轻量级对比检测基准 C-GEO Guard（ASR 相对下降 47.6%）。

**[Your Agent, Their Asset: A Real-World Safety Analysis of OpenClaw](your_agent_their_asset_a_real_world_safety_analysis_of_openclaw.md)**

:   本文针对前沿个人智能体 OpenClaw 构建了首个真实部署环境下的安全评测基准 CIK-Bench，将智能体持久化状态解构为能力、身份与知识（CIK）三维体系，揭示了状态投毒可将攻击成功率由 24.6% 推高至 64%–74%，并指明当前架构中演化机制与安全防御之间的核心权衡冲突。

**[Addressing Corpus Knowledge Poisoning Attacks on RAG Using Sparse Attention](addressing_corpus_knowledge_poisoning_attacks_on_rag_using_sparse_1399.md)**

:   揭示自回归解码器标准因果注意力中检索文档间交叉注意力是诱发语料库知识投毒漏洞的根源，提出纯推理期修改的稀疏文档注意力机制（SDAG），彻底阻断文档间交叉干扰，在单文档与多文档投毒场景下显著压降攻击成功率并刷新 SOTA。

**[AI Psychosis: Does Conversational AI Amplify Delusions?](ai_psychosis_does_conversational_ai_amplify_delusions.md)**

:   本研究通过对 Reddit 真实用户发帖历史进行分层倾向评分匹配构建仿真用户（SimUser），并建立监督语言学度量指标 DelusionScore，首次系统性证实多轮大模型对话会使易感人群的妄想语言强度显著放大（平均上升 233%），且在现实怀疑与强迫认知主题上放大最为严重，而将当前轮次的妄想分值显式注入模型上下文的轻量级运行时干预可成功逆转这一正反馈回环。

**[ALERT: Zero-shot LLM Jailbreak Detection via Internal Discrepancy Amplification](alert_zero_shot_llm_jailbreak_detection_via_internal_discrepancy_amplification.md)**

:   针对现有越狱检测器严重过拟合训练期已知模板的问题，ALERT 提出首个在训练阶段完全不接触越狱模板的零样本越狱检测框架，通过层级浅层窗口定位、FFN 门控与上下文解耦特征提取以及基于原型距离的词元加权三阶段放大内部表征差异，在各大主流基准上取得超 90% 的零样本检测准确率与 F1 分数。

**[Assessing Adversarial Robustness of Latent Reasoning Models](assessing_adversarial_robustness_of_latent_reasoning_models_1421.md)**

:   本文首次系统性评测了文本与多模态隐式推理模型（LRMs）在白盒与黑盒输入扰动下的对抗鲁棒性，揭示出隐式模型比显式 CoT 基线脆弱得多，并从隐状态表征崩塌与功能性冗余两个维度剖析了模态特异的失效机理。

**[Identify, Classify, Act: Per-Instruction Controlled Compliance for LLMs over External Data](identify_classify_act_per_instruction_controlled_compliance_for_llms_over_exte.md)**

:   针对外部数据中良性指令与恶意注入混合共存导致传统防御陷入“非全拒即全信”的困境，本文形式化了逐指令受控合规（EDIC）框架，通过场景化混合数据合成、反事实因果过滤以及解耦奖励指导的强化学习，实现了对外部指令的精准识别、逐条分类与差异化执行。

**[LoRA-Patch: Defending Against Backdoored LoRA Adapters via Directional Steering](lora_patch_defending_against_backdoored_lora_adapters_via_1475.md)**

:   针对第三方LoRA适配器可能暗藏恶意后门且下游基座模型需保持冻结的安全挑战，LoRA-Patch利用后门注入破坏残差流拒绝方向几何稳定性的几何信号，在完全不修改基座模型和适配器权重的前提下，通过层级正交方向引导实现免触发器、低开销的后门实时抑制与良性效能保留。

**[ParsHate: A Benchmark Dataset for Hate and Target Detection in Persian](parshate_a_benchmark_dataset_for_hate_and_target_detection_1406.md)**

:   构建了首个跨越十年（2013–2022）的波斯语仇恨言论基准数据集 ParsHate（10,000条推文，31%仇恨占比），结合全随机与分类器打分分层采样以消除关键词检索偏差，标注了显式/隐式仇恨、三大修辞策略、七类细粒度多标签攻击目标、显式/隐式目标标记及字符级证据跨度，并系统揭示了跨年份时间分布漂移与模型在隐式仇恨及稀有目标上的表征坍缩现象。

**[Resource Consumption Threats in Large Language Models: A Survey](resource_consumption_threats_in_large_language_models_a_1444.md)**

:   本文系统梳理了针对大语言模型的资源消耗安全威胁，基于可观测生成结果提出了涵盖“过度思考（Overthinking）”与“无界漂移（Unbounded Drift）”的双范式分类框架，从触发机制、内在动力学、主动防御与三层基准测评体系全面勾勒了从效率优化跃迁至推理安全防护的研究全景。

**[Stop Training Against Soft Users: Mentalized Adversarial Self-Play for Proactive Dialogue](stop_training_against_soft_users_mentalized_adversarial_self_1516.md)**

:   提出 MASP 框架，将主动对话形式化为基于 BDI 潜在心理状态的部分可观测博弈，通过冻结教师奖励与学生心理推断解耦、用户理性抵抗奖励及交替 GRPO 自博弈，解决软用户偏见并显著提升对抗强阻力用户时的理性任务成功率。

**[Understanding and Mitigating Cross-lingual Privacy Leakage via Language-specific and Universal Privacy Neurons](understanding_and_mitigating_cross_lingual_privacy_leakage_via_language_specific.md)**

:   论文揭示了大语言模型在单语微调下仍会发生跨语言个人隐私（PII）泄露的机理，发现隐私在共享表征的中层处理并在语言特异的后层释放，据此提出 MPNC 方法联合抑制跨语言通用隐私神经元与特定语言隐私神经元，在显著降低跨语言泄露风险（下降 23.3%–31.6%）的同时保持生成效用。

**[Voices Across Registers: Corpus-Conditioned Vernacular Jailbreaks against Aligned LLMs via Fanfiction Subgenres](voices_across_registers_corpus_conditioned_vernacular_jailbrea.md)**

:   本文提出首个基于真实同人创作语料的大模型越狱攻击家族 VAR，利用来自 AO3 的 12 类典型写作语体作为通用载体包裹恶意意图，在无需对抗攻击模型与优化的前提下使 8 款前沿与开源对齐模型的平均越狱成功率从 0.278 跃升至 0.731，且多轮静态扩展 VAR-A4 达成 0.924 的极高突破率。
