---
title: >-
  NeurIPS2026 可解释性论文汇总 · 26篇论文解读
description: >-
  26篇NeurIPS2026的可解释性方向论文解读，涵盖 LLM、对齐/RLHF、语音、推理等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "可解释性"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "对齐/RLHF"
  - "语音"
  - "推理"
item_list:
  - u: "geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s/"
    t: "Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds"
  - u: "neural_chameleons_language_models_can_learn_to_hide_their_thoughts_from_unseen_a/"
    t: "Neural Chameleons: Language Models Can Learn to Hide Their Thoughts from Unseen Activation Monitors"
  - u: "the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin/"
    t: "The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching"
  - u: "persona_vectors_monitoring_and_controlling_character_traits_in_language_models/"
    t: "persona vectors: monitoring and controlling character traits in language models"
  - u: "eliciting_secret_knowledge_from_language_models/"
    t: "Eliciting Secret Knowledge from Language Models"
  - u: "training_language_models_to_explain_their_own_computations/"
    t: "Training Language Models to Explain Their Own Computations"
  - u: "sanity_checks_for_sparse_autoencoders_do_saes_beat_random_baselines/"
    t: "Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?"
  - u: "geometric_alignment_without_functional_equivalence_a_layer_wise_analysis_of_the/"
    t: "Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech–Text Modality Gap"
  - u: "do_latent-cot_models_think_step-by-step_a_mechanistic_study_on_sequential_reason/"
    t: "Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks"
  - u: "amortized_linear-time_exact_shapley_value_for_product-kernel_methods/"
    t: "Amortized Linear-time Exact Shapley Value for Product-Kernel Methods"
  - u: "rep2text_decoding_full_text_from_a_single_llm_token_representation/"
    t: "Rep2Text: Decoding Full Text from a Single LLM Token Representation"
  - u: "intrinsically_interpretable_attention_via_sparse_post-training/"
    t: "Intrinsically Interpretable Attention via Sparse Post-Training"
  - u: "dynamics_of_the_transformer_residual_stream_coupling_spectral_geometry_to_networ/"
    t: "Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology"
  - u: "beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve/"
    t: "Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention"
  - u: "knowledge_localization_in_mixture_of_experts_llms_using_cross_lingual_inconsiste/"
    t: "Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency"
  - u: "retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform/"
    t: "Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information"
  - u: "understanding_the_interplay_between_memorization_and_learning_in_large_language_/"
    t: "Understanding the Interplay between Memorization and Learning in Large Language Models"
  - u: "beyond_interpretability_when_why_and_how_sparse_autoencoders_enable_label-free_v/"
    t: "Beyond Interpretability: When, Why, and How Sparse Autoencoders Enable Label-Free Visual Steering"
  - u: "factual_recall_in_linear_associative_memories_sharp_asymptotics_and_mechanistic_/"
    t: "Factual recall in linear associative memories: sharp asymptotics and mechanistic insights"
  - u: "finding_interpretable_prompt-specific_circuits_in_language_models/"
    t: "Finding Interpretable Prompt-Specific Circuits in Language Models"
  - u: "geometry-adaptive_explainer_for_faithful_dictionary-based_interpretability_under/"
    t: "Geometry-Adaptive Explainer for Faithful Dictionary-Based Interpretability under Distribution Shift"
  - u: "indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu/"
    t: "Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models"
  - u: "listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_/"
    t: "Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models"
  - u: "listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l/"
    t: "Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models"
  - u: "navigating_by_old_maps_the_pitfalls_of_static_mechanistic_localization_in_llm_po/"
    t: "Navigating by Old Maps: The Pitfalls of Static Mechanistic Localization in LLM Post-Training"
  - u: "phase_transitions_in_attention_a_bayesian_theory_of_copy_head_emergence/"
    t: "Phase Transitions in Attention: A Bayesian Theory of Copy Head Emergence"
item_total: 26
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔬 可解释性

**🧠 NeurIPS2026** · **26** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (30)](../../ICLR2027/interpretability/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/interpretability/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/interpretability/index.md) · [🎞️ ECCV2026 (2)](../../ECCV2026/interpretability/index.md) · [📷 CVPR2026 (34)](../../CVPR2026/interpretability/index.md) · [🔬 ICLR2026 (197)](../../ICLR2026/interpretability/index.md)

🔥 **高频主题：** LLM ×6 · 对齐/RLHF ×3

**[Geometry-Aware Similarity Metrics for Neural Representations on Riemannian and Statistical Manifolds](geometry-aware_similarity_metrics_for_neural_representations_on_riemannian_and_s.md)**

:   本文提出度规相似度分析（Metric Similarity Analysis, MSA），通过拉回度规、Fisher-Rao 信息度规与广义特征值谱比率直接度量神经表征的内蕴几何，在 Rich/Lazy 前馈网络、RNN/SSM 动力系统及 StableDiffusionXL 扩散模型上准确区分了现有外在相似度方法容易混淆的底层计算机制。

**[Neural Chameleons: Language Models Can Learn to Hide Their Thoughts from Unseen Activation Monitors](neural_chameleons_language_models_can_learn_to_hide_their_thoughts_from_unseen_a.md)**

:   在受控压力测试中，只在良性概念上微调的语言模型使事后训练的欺骗和有害性探针召回率下降，而常用能力基准的表现大体保持稳定。

**[The Curse of Multiple Mediators: Hidden Interaction Effects in Activation Patching](the_curse_of_multiple_mediators_hidden_interaction_effects_in_activation_patchin.md)**

:   论文证明，加噪修补测得的自然间接效应等于去噪修补测得的纯间接效应加上组件与旁路的交互，并在 GPT-2 的间接宾语识别任务上展示了该交互如何改变组件排名和电路保真度。

**[persona vectors: monitoring and controlling character traits in language models](persona_vectors_monitoring_and_controlling_character_traits_in_language_models.md)**

:   本文提出了一套仅需自然语言特征描述即可自动化提取大语言模型残差流中线性“角色向量”（Persona Vectors）的框架，不仅在部署时能够前置预测并因果控制模型的邪恶、阿谀奉承或幻觉倾向，还在训练阶段开创性地提出了“预防性转向”（Preventative Steering）以阻断微调带来的意外人设漂移，并通过投影差（Projection Difference）实现了在微调前对潜在失齐训练数据的有效预警与样本级过滤。

**[Eliciting Secret Knowledge from Language Models](eliciting_secret_knowledge_from_language_models.md)**

:   本文构建了三种隐藏特定事实或指令的模型生物体（Taboo 关键词、Base64 隐蔽侧向约束、用户潜在性别），系统评估了黑盒前缀续写与白盒机制可解释性（Logit Lens、SAE 特征稀疏检索）对小模型审计者提取大模型未言语化机密知识的有效性。

**[Training Language Models to Explain Their Own Computations](training_language_models_to_explain_their_own_computations.md)**

:   本文提出“内省可解释性”框架，利用现有机械可解释性方法提取的真实监督信号，微调大语言模型用自然语言解释自身的内部特征语义、激活因果结构及决策输入规则，证实模型具有显著的“特权自访问”优势且样本效率提升近百倍。

**[Sanity Checks for Sparse Autoencoders: Do SAEs Beat Random Baselines?](sanity_checks_for_sparse_autoencoders_do_saes_beat_random_baselines.md)**

:   本文通过已知真值的合成数据实验与三种冻结随机参数基线（Frozen/Soft-Frozen Decoder 及 Frozen Encoder），揭示了现有稀疏自编码器（SAE）即使达到 71% 的解释方差也仅能恢复 9% 的真实特征，且完全训练的 SAE 在自动解释度、稀疏探测和因果编辑指标上几乎无法超越随机基线，有力挑战了高重构与单义性代表真实内部机制解耦的学界假设。

**[Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech–Text Modality Gap](geometric_alignment_without_functional_equivalence_a_layer_wise_analysis_of_the.md)**

:   论文揭示端到端语音大语言模型在语义匹配问题上的语音-文本性能差距并非单纯源于表征未对齐：在中层表征已实现高几何对齐度（CKA）的情况下，深层候选答案边距仍发生显著偏离，且深层注意力过度发散对答案分离具有因果影响。

**[Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks](do_latent-cot_models_think_step-by-step_a_mechanistic_study_on_sequential_reason.md)**

:   本文针对教师-学生自蒸馏隐式思维链模型（CODI），在具有严格基准真值中间态的序列多项式迭代任务上开展机械可解释性研究，揭示了短视野下的双流晚期融合机制与长视野下的晚期瓶颈压缩现象，并从任务代数可压缩性角度形式化解释了隐式逐步推理在素数模下崩溃的内在机理。

**[Amortized Linear-time Exact Shapley Value for Product-Kernel Methods](amortized_linear-time_exact_shapley_value_for_product-kernel_methods.md)**

:   本文提出 PKeX-Shapley 算法，针对乘积核方法建立无分布假设的中性因子移除算子，并利用前缀-后缀初等对称多项式递推结构，在 $\mathcal{O}(d^2 n)$ 总时间内联合求解全部 $d$ 个特征的精确 Shapley 值（单特征均摊线性时间），同时无缝拓展至 MMD 与 HSIC 统计差异归因。

**[Rep2Text: Decoding Full Text from a Single LLM Token Representation](rep2text_decoding_full_text_from_a_single_llm_token_representation.md)**

:   Rep2Text 提出了一种通过轻量门控残差适配器将大语言模型单一边界末尾词元（last-token）隐状态投影到解码 LLM 嵌入空间的端到端文本逆向重构框架，证明了单 token 压缩表示不仅保留了宏观语义，还能以非迭代方式精确恢复原始序列中约半数的词元。

**[Intrinsically Interpretable Attention via Sparse Post-Training](intrinsically_interpretable_attention_via_sparse_post-training.md)**

:   提出一种基于拉格朗日约束优化的稀疏注意力事后训练方法，在保持原有语言模型预训练损失几乎无损的前提下，将注意力连接边削减至 0.4% 以下，诱导模型形成紧凑、模块化的内生可解释计算回路。

**[Dynamics of the Transformer Residual Stream: Coupling Spectral Geometry to Network Topology](dynamics_of_the_transformer_residual_stream_coupling_spectral_geometry_to_networ.md)**

:   通过对三类生产级大语言模型进行精确逐层雅可比特征分解与激活图社区检测，揭示了网络在训练后习得的深层非正规性旋转梯度与累积低秩瓶颈，并证实拓扑边界神经元对扰动的放大或抑制严格受局部算子类型所调控。

**[Beyond Steering Vector: Flow-based Activation Steering for Inference-Time Intervention](beyond_steering_vector_flow-based_activation_steering_for_inference-time_interve.md)**

:   针对传统激活引导基于位置不变与单步平移假设导致的指令遵循与流畅度崩塌痛点，FLAS 将推理期干预重构为以自然语言概念为条件的时间连续速度场流输运，在 AxBench 上首次全面超越上下文提示并揭示出弯曲、多步且随位置变化的激活空间真实几何。

**[Knowledge Localization in Mixture-of-Experts LLMs Using Cross-Lingual Inconsistency](knowledge_localization_in_mixture_of_experts_llms_using_cross_lingual_inconsiste.md)**

:   利用大语言模型在多语言事实召回中自然存在的跨语言不一致性，提出 XICI 框架，通过对比成功与失败正向传播中的 MoE 路由激活定位事实知识专家，仅需消融约 0.3% 的专家即可使模型事实召回失败率超过 40%。

**[Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information](retrieval_heads_meet_vision_uncovering_how_vlms_locate_and_extract_visual_inform.md)**

:   本文系统揭示了视觉语言模型（VLM）中负责提取视觉信息的机制回路，证明仅占约 1.7%~2.6% 的“视觉检索头（VRH）”是模型将文本指代绑定到图像对应区域并路由至输出的因果核心，且该机制具有跨模型架构共享与跨视觉推理任务泛化的本质特性。

**[Understanding the Interplay between Memorization and Learning in Large Language Models](understanding_the_interplay_between_memorization_and_learning_in_large_language_.md)**

:   提出了区分机械死记与结构泛化的上下文记忆指标（Contextual Memorization），通过形式语言严格受控实验揭示出最优语言学习必然伴随局部记忆，并设计了动态下采样已学样本的记忆感知训练策略（MAT）以提升泛化均匀性与训练效率。

**[Beyond Interpretability: When, Why, and How Sparse Autoencoders Enable Label-Free Visual Steering](beyond_interpretability_when_why_and_how_sparse_autoencoders_enable_label-free_v.md)**

:   本文提出视觉稀疏操控方法 VS2，首次将稀疏自编码器（SAE）从被动的事后可解释性分析拓展为主动的下游表征干预空间，通过在冻结 CLIP 图像编码器激活上放大活跃稀疏特征并解码差值，以不足 0.1% 的推理计算开销实现无标签测试时零样本分类提升，并建立了质心偏差操控的闭式几何解释与基于未解释方差比（FVU）的可靠性门控机制。

**[Factual recall in linear associative memories: sharp asymptotics and mechanistic insights](factual_recall_in_linear_associative_memories_sharp_asymptotics_and_mechanistic_.md)**

:   通过引入解耦候选输出的等价模型并借助统计物理副本法，首次严格证明了单层与双层线性联想记忆在精确事实召回任务中的容量渐近相变阈值为 $\alpha_c = p \log p / d^2 = 1/2$，并揭示了最优解通过将对角正例得分精准抬升至竞争输出极值边界之上的底层存储机理。

**[Finding Interpretable Prompt-Specific Circuits in Language Models](finding_interpretable_prompt-specific_circuits_in_language_models.md)**

:   提出了无需补丁或替换模型、单次前向即可抽取提示词特定紧凑回路的 ACC++，通过 QK 矩阵分解将注意力因果归因于可自然语言解释的低维信号，并揭示了语言模型在不同模板及跨语言下复用组件却使用相异信号的机制。

**[Geometry-Adaptive Explainer for Faithful Dictionary-Based Interpretability under Distribution Shift](geometry-adaptive_explainer_for_faithful_dictionary-based_interpretability_under.md)**

:   针对分布偏移导致字典解释器特征空间与模型真实激活子空间失配的问题，本文形式化了忠实度差距并证明其受二阶矩偏移上界约束，提出了无需梯度反传与微调的几何自适应解释器（GAE），利用少量无标签数据在闭式解下完成子空间正交对齐与受约束解码器重拟合。

**[Indications of Belief-Guided Agency and Meta-Cognitive Monitoring in Large Language Models](indications_of_belief_guided_agency_and_meta_cognitive_monitoring_in_large_langu.md)**

:   本文基于意识科学的高阶理论 HOT-3 指标，提出利用 Patchscopes 测量潜空间信念优势度的方法，实证并因果验证了大模型具备信念引导的自主行动力及自我潜状态的元认知监控能力。

**[Listening to the Wise Few: Query-Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_query-key_alignment_unlocks_latent_correct_answers_in_.md)**

:   冻结大语言模型后，先校准一个注意力头，再用提示末尾查询与各选项行末键的旋转位置编码前点积选择答案，揭示内部选择与最终输出之间的差距；特定零样本配置在 HellaSwag 和 HaluDialogue 上分别提高 27.4 和 49.8 个百分点，但并非所有模型都获益。

**[Listening to the Wise Few: Query–Key Alignment Unlocks Latent Correct Answers in Large Language Models](listening_to_the_wise_few_querykey_alignment_unlocks_latent_correct_answers_in_l.md)**

:   揭示大语言模型中间层存在具有普适选择能力的“选择-复制头”，提出剥离旋转位置编码的 Query-Key (QK) 评分机制，直接从注意力交互中无痛提取出被解码层覆盖的潜在正确答案。

**[Navigating by Old Maps: The Pitfalls of Static Mechanistic Localization in LLM Post-Training](navigating_by_old_maps_the_pitfalls_of_static_mechanistic_localization_in_llm_po.md)**

:   本文通过系统追踪大语言模型微调全流程中 Transformer 计算回路的动态演化，揭示了任务机制在参数更新中存在显著的“自由演化”现象，证明基于静态参数定位的“先定位后更新”范式存在严重的时间时滞，并打破了现有定位方法在知识密集型任务上的“有效性假象”。

**[Phase Transitions in Attention: A Bayesian Theory of Copy Head Emergence](phase_transitions_in_attention_a_bayesian_theory_of_copy_head_emergence.md)**

:   本文提出了一种基于统计场论的注意力贝叶斯特征学习理论，将单层注意力网络在复制任务上的后验分布精确约化为低维序参量空间，从第一性原理证明了 Softmax 注意力经历一阶相变诱发复制头突现，而线性注意力则遵循二阶相变与平滑交叉的演化机制。
