---
title: >-
  ICML2025 预训练论文汇总 · 33篇论文解读
description: >-
  33篇ICML2025的预训练方向论文解读，涵盖 LLM、对齐/RLHF、对抗鲁棒等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICML2025"
  - "预训练"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "对齐/RLHF"
  - "对抗鲁棒"
item_list:
  - u: "revisiting_continuity_of_image_tokens_for_cross-domain_few-shot_learning/"
    t: "Revisiting Continuity of Image Tokens for Cross-Domain Few-Shot Learning"
  - u: "the_double-ellipsoid_geometry_of_clip/"
    t: "The Double-Ellipsoid Geometry of CLIP"
  - u: "algebra_unveils_deep_learning_--_an_invitation_to_neuroalgebraic_geometry/"
    t: "Algebra Unveils Deep Learning -- An Invitation to Neuroalgebraic Geometry"
  - u: "evaluating_morphological_alignment_of_tokenizers_in_70_languages/"
    t: "Evaluating Morphological Alignment of Tokenizers in 70 Languages"
  - u: "position_the_future_of_bayesian_prediction_is_prior-fitted/"
    t: "Position: The Future of Bayesian Prediction Is Prior-Fitted"
  - u: "how_to_synthesize_text_data_without_model_collapse/"
    t: "How to Synthesize Text Data without Model Collapse?"
  - u: "language_model_developers_should_report_train-test_overlap/"
    t: "Language Model Developers Should Report Train-Test Overlap"
  - u: "metadata_conditioning_accelerates_language_model_pre-training/"
    t: "Metadata Conditioning Accelerates Language Model Pre-training"
  - u: "chameleon_a_flexible_data-mixing_framework_for_language_model_pretraining_and_fi/"
    t: "Chameleon: A Flexible Data-mixing Framework for Language Model Pretraining and Finetuning"
  - u: "whitened_clip_as_a_likelihood_surrogate_of_images_and_captions/"
    t: "Whitened CLIP as a Likelihood Surrogate of Images and Captions"
  - u: "does_data_scaling_lead_to_visual_compositional_generalization/"
    t: "Does Data Scaling Lead to Visual Compositional Generalization?"
  - u: "when_can_in-context_learning_generalize_out_of_task_distribution/"
    t: "When Can In-Context Learning Generalize Out of Task Distribution?"
  - u: "provable_maximum_entropy_manifold_exploration_via_diffusion_models/"
    t: "Provable Maximum Entropy Manifold Exploration via Diffusion Models"
  - u: "scaling_inference-efficient_language_models/"
    t: "Scaling Inference-Efficient Language Models"
  - u: "dipllm_fine-tuning_llm_for_strategic_decision-making_in_diplomacy/"
    t: "DipLLM: Fine-Tuning LLM for Strategic Decision-Making in Diplomacy"
  - u: "language_models_over_canonical_byte-pair_encodings/"
    t: "Language Models over Canonical Byte-Pair Encodings"
  - u: "a_square_peg_in_a_square_hole_meta-expert_for_long-tailed_semi-supervised_learni/"
    t: "A Square Peg in a Square Hole: Meta-Expert for Long-Tailed Semi-Supervised Learning"
  - u: "inductive_gradient_adjustment_for_spectral_bias_in_implicit_neural_representatio/"
    t: "Inductive Gradient Adjustment for Spectral Bias in Implicit Neural Representations"
  - u: "llm_data_selection_and_utilization_via_dynamic_bi-level_optimization/"
    t: "LLM Data Selection and Utilization via Dynamic Bi-level Optimization"
  - u: "on_the_role_of_label_noise_in_the_feature_learning_process/"
    t: "On the Role of Label Noise in the Feature Learning Process"
  - u: "counting_in_small_transformers_the_delicate_interplay_between_attention_and_feed/"
    t: "Counting in Small Transformers: The Delicate Interplay between Attention and Feed-Forward Layers"
  - u: "on_the_clean_generalization_and_robust_overfitting_in_adversarial_training_from_/"
    t: "On the Clean Generalization and Robust Overfitting in Adversarial Training from Two Theoretical Views: Representation Complexity and Training Dynamics"
  - u: "tokenized_bandit_for_llm_decoding_and_alignment/"
    t: "Tokenized Bandit for LLM Decoding and Alignment"
  - u: "towards_robust_influence_functions_with_flat_validation_minima/"
    t: "Towards Robust Influence Functions with Flat Validation Minima"
  - u: "in-context_adaptation_to_concept_drift_for_learned_database_operations/"
    t: "In-Context Adaptation to Concept Drift for Learned Database Operations"
  - u: "large_language_models_are_demonstration_pre-selectors_for_themselves/"
    t: "Large Language Models are Demonstration Pre-Selectors for Themselves"
  - u: "meek_models_shall_inherit_the_earth/"
    t: "Meek Models Shall Inherit the Earth"
  - u: "benign_overfitting_in_token_selection_of_attention_mechanism/"
    t: "Benign Overfitting in Token Selection of Attention Mechanism"
  - u: "density_ratio_estimation-based_bayesian_optimization_with_semi-supervised_learni/"
    t: "Density Ratio Estimation-based Bayesian Optimization with Semi-Supervised Learning"
  - u: "bayesian_neural_scaling_law_extrapolation_with_prior-data_fitted_networks/"
    t: "Bayesian Neural Scaling Law Extrapolation with Prior-Data Fitted Networks"
item_total: 33
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📚 预训练

**🧪 ICML2025** · **33** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (20)](../../ICLR2027/llm_pretraining/index.md) · [🧠 NeurIPS2026 (17)](../../NeurIPS2026/llm_pretraining/index.md) · [🎞️ ECCV2026 (2)](../../ECCV2026/llm_pretraining/index.md) · [📷 CVPR2026 (6)](../../CVPR2026/llm_pretraining/index.md) · [🔬 ICLR2026 (79)](../../ICLR2026/llm_pretraining/index.md) · [💬 ACL2026 (13)](../../ACL2026/llm_pretraining/index.md)

🔥 **高频主题：** LLM ×4 · 对齐/RLHF ×2 · 对抗鲁棒 ×2

**[Revisiting Continuity of Image Tokens for Cross-Domain Few-Shot Learning](revisiting_continuity_of_image_tokens_for_cross-domain_few-shot_learning.md)**

:   发现破坏 ViT 图像 token 的连续性（使相邻 patch 像素不再平滑过渡）在源域性能显著下降但在目标域仅略降，揭示连续性帮助学习的大空间模式更难跨域迁移，据此提出简单有效的 ReCIT 方法来缩小域差距。

**[The Double-Ellipsoid Geometry of CLIP](the_double-ellipsoid_geometry_of_clip.md)**

:   通过数据驱动分析发现CLIP的L2归一化前primary embedding呈现双椭球壳几何——图像和文本分别在偏离原点的可线性分离椭球壳上，引入conformity概念解释该结构如何帮助缓解false negatives并解释modality gap的成因。

**[Algebra Unveils Deep Learning -- An Invitation to Neuroalgebraic Geometry](algebra_unveils_deep_learning_--_an_invitation_to_neuroalgebraic_geometry.md)**

:   本文提出 **neuroalgebraic geometry（神经代数几何）** 这一新研究方向，系统地利用代数几何的工具（维度、度、奇异点、纤维、临界点理论等）来分析深度学习模型参数化的函数空间（neuromanifold），建立起代数几何不变量与机器学习核心问题（样本复杂度、表达能力、训练动力学、隐式偏差）之间的对应字典。

**[Evaluating Morphological Alignment of Tokenizers in 70 Languages](evaluating_morphological_alignment_of_tokenizers_in_70_languages.md)**

:   扩展 MorphScore 评估框架至 70 种语言，系统研究分词器的形态边界对齐程度与下游任务性能之间的相关性，发现形态对齐仅能解释极少量的性能方差，且呈负相关，挑战了"形态对齐分词有利于模型性能"的主流假设。

**[Position: The Future of Bayesian Prediction Is Prior-Fitted](position_the_future_of_bayesian_prediction_is_prior-fitted.md)**

:   本文是一篇 position paper，主张 **Prior-Data Fitted Networks (PFNs)**——在随机生成的合成数据集上训练神经网络以近似贝叶斯后验预测分布——代表了贝叶斯推断的未来方向，因为它在实现简洁性、先验定义灵活性、推理速度上全面超越传统 MCMC/VI/GP 方法，并已在表格学习 (TabPFN) 中证明了超越 XGBoost 的实力。

**[How to Synthesize Text Data without Model Collapse?](how_to_synthesize_text_data_without_model_collapse.md)**

:   提出 Token-level Editing (ToEdit)，通过对人类数据进行 token 级别的局部重采样（而非完全生成合成数据），在理论上证明测试误差存在有限上界，从而避免 model collapse，并在预训练、持续预训练和微调三个阶段验证了有效性。

**[Language Model Developers Should Report Train-Test Overlap](language_model_developers_should_report_train-test_overlap.md)**

:   本文系统性地调研了30个语言模型开发者在训练-测试重叠（train-test overlap）方面的报告实践，发现仅9个模型提供了足够的重叠信息，并呼吁所有开发者在发布评估结果时必须同时报告训练-测试重叠统计数据或公开训练数据。

**[Metadata Conditioning Accelerates Language Model Pre-training](metadata_conditioning_accelerates_language_model_pre-training.md)**

:   提出 MeCo（Metadata Conditioning then Cooldown），在预训练时将文档的 URL 等元数据前置拼接到文本中，帮助模型区分异质数据源，最后 10% 训练用标准数据做 cooldown，使 1.6B 模型用 **33% 更少的数据**即可达到同等下游性能，同时解锁了通过条件推理引导生成的能力。

**[Chameleon: A Flexible Data-mixing Framework for Language Model Pretraining and Finetuning](chameleon_a_flexible_data-mixing_framework_for_language_model_pretraining_and_fi.md)**

:   提出 Chameleon 框架，利用 kernel ridge leverage scores（KRLS）在代理模型的嵌入空间中量化各训练域的重要性，以仅 DoReMi 1/10 的计算成本达到同等或更优的数据混合效果，且支持新域引入时无需重训代理模型、统一处理预训练和微调场景。

**[Whitened CLIP as a Likelihood Surrogate of Images and Captions](whitened_clip_as_a_likelihood_surrogate_of_images_and_captions.md)**

:   提出 Whitened CLIP (W-CLIP)，通过对 CLIP 嵌入做可逆 PCA 白化变换使其近似 i.i.d. 标准正态分布，从而用欧氏范数的平方直接估计图像和文本的对数似然，在伪影检测、域偏移分析和全圆 SLERP 图像操控中展现了有效性。

**[Does Data Scaling Lead to Visual Compositional Generalization?](does_data_scaling_lead_to_visual_compositional_generalization.md)**

:   本文通过受控实验系统研究了数据规模与数据多样性对视觉模型组合泛化能力的影响，发现组合泛化的关键驱动力是数据多样性而非数据量，并证明当表示呈线性分解结构时仅需每个概念值2个组合样本即可完美泛化。

**[When Can In-Context Learning Generalize Out of Task Distribution?](when_can_in-context_learning_generalize_out_of_task_distribution.md)**

:   通过在线性回归ICL任务上系统改变训练任务分布的覆盖范围（超球面帽的半角 $\phi$），发现transformer存在从"专用解"到"通用解"的sharp phase transition：当任务多样性超过临界阈值（$\phi \gtrsim 120°$）时，模型能泛化到整个任务空间，甚至超越贝叶斯最优估计器的OOD性能。

**[Provable Maximum Entropy Manifold Exploration via Diffusion Models](provable_maximum_entropy_manifold_exploration_via_diffusion_models.md)**

:   提出 S-MEME 算法，将扩散模型的探索问题形式化为近似数据流形上的熵最大化，通过利用 score 函数与熵一阶变分的内在联系绕开密度估计，以镜像下降方式迭代微调预训练扩散模型，并证明收敛到最优探索策略。

**[Scaling Inference-Efficient Language Models](scaling_inference-efficient_language_models.md)**

:   本文提出了推理感知的 Scaling Law，通过在 Chinchilla 损失函数中引入模型宽高比（aspect ratio）项来联合优化参数量、训练 token 数和模型形状，训练 63 个模型拟合该定律后指导设计了 Morph-1B 模型，在保持下游任务精度的同时实现 1.8× 推理延迟提升。

**[DipLLM: Fine-Tuning LLM for Strategic Decision-Making in Diplomacy](dipllm_fine-tuning_llm_for_strategic_decision-making_in_diplomacy.md)**

:   提出 DipLLM，通过自回归分解框架将外交博弈的指数级组合动作空间分解为单元级决策序列，并微调 LLM 学习均衡策略，仅用 Cicero 1.5% 的训练数据即超越其性能。

**[Language Models over Canonical Byte-Pair Encodings](language_models_over_canonical_byte-pair_encodings.md)**

:   揭示 BPE 分词下自回归语言模型给指数级数量的非规范 (noncanonical) token 编码分配了不必要的概率质量，提出基于有限状态自动机 (FSA) 的条件化与构造化两套修复方案，在多种模型和语料上一致提升 held-out 似然。

**[A Square Peg in a Square Hole: Meta-Expert for Long-Tailed Semi-Supervised Learning](a_square_peg_in_a_square_hole_meta-expert_for_long-tailed_semi-supervised_learni.md)**

:   提出 Meta-Expert 算法，通过动态专家分配（DEA）模块根据样本的类别归属（头/中/尾）自动选择最擅长的专家生成伪标签，并利用多深度特征融合（MFF）模块缓解模型对头类的偏向，实现"方枘方凿"——让每个专家处理它最擅长的样本区间。

**[Inductive Gradient Adjustment for Spectral Bias in Implicit Neural Representations](inductive_gradient_adjustment_for_spectral_bias_in_implicit_neural_representatio.md)**

:   本文从 NTK 线性动力学模型出发，提出 Inductive Gradient Adjustment (IGA) 方法，通过归纳泛化 eNTK 梯度变换矩阵，**有目的性**地缓解 MLP 的频谱偏差，使 INR 在百万级数据点上也能高效学习高频细节。

**[LLM Data Selection and Utilization via Dynamic Bi-level Optimization](llm_data_selection_and_utilization_via_dynamic_bi-level_optimization.md)**

:   提出动态数据加权模型(DWM)，通过双层优化在LLM训练过程中实时调整每批数据的权重，捕捉模型动态变化的数据偏好，比静态数据选择方法一致提升性能且可迁移到不同模型规模。

**[On the Role of Label Noise in the Feature Learning Process](on_the_role_of_label_noise_in_the_feature_learning_process.md)**

:   从特征学习理论视角严格分析了两层ReLU CNN在标签噪声下的训练动态，揭示清晰的二阶段行为——Stage I模型学信号拟合干净样本（泛化好），Stage II损失收敛后模型记忆噪声过拟合噪声样本（泛化退化）——并为早停和小损失样本选择提供严格理论保证。

**[Counting in Small Transformers: The Delicate Interplay between Attention and Feed-Forward Layers](counting_in_small_transformers_the_delicate_interplay_between_attention_and_feed.md)**

:   通过直方图计数任务，揭示了小型Transformer中注意力层与前馈层之间的精细分工：注意力擅长关系比较（relation-based counting），前馈层负责字典记忆（inventory-based counting），两种策略的出现由嵌入维度 $d$、隐层大小 $p$ 和词表大小 $T$ 的相对关系决定。

**[On the Clean Generalization and Robust Overfitting in Adversarial Training from Two Theoretical Views: Representation Complexity and Training Dynamics](on_the_clean_generalization_and_robust_overfitting_in_adversarial_training_from_.md)**

:   本文从**表示复杂度**和**训练动态**两个视角，理论解释了对抗训练中"干净泛化与鲁棒过拟合共存"(CGRO)现象：CGRO分类器仅需额外 $\tilde{O}(ND)$ 参数即可通过鲁棒记忆实现，而真正的鲁棒泛化在最坏情况下需要指数级模型容量；在结构化数据上，对抗训练的三阶段相变过程会使网络部分学习真特征、完全记忆噪声，从而可证地收敛到CGRO状态。

**[Tokenized Bandit for LLM Decoding and Alignment](tokenized_bandit_for_llm_decoding_and_alignment.md)**

:   将 LLM 解码与对齐问题形式化为 **tokenized bandit**（token化老虎机）问题，提出 DDMC（Diminishing Distance with More Commons）假设，证明在该假设下贪心解码近似最优，并设计了具有次线性遗憾的在线学习算法 EOFUL 和 GreedyETC。

**[Towards Robust Influence Functions with Flat Validation Minima](towards_robust_influence_functions_with_flat_validation_minima.md)**

:   揭示影响函数 (IF) 在含噪训练数据上失效的根本原因不在于 Hessian 逆近似不准（先前研究的焦点），而在于验证损失的**尖锐度**导致损失变化估计失真，理论推导出 IF 误差上界与验证风险尖锐度的联系，并设计出专用于平坦验证极小值的新 IF 形式 (FVM)。

**[In-Context Adaptation to Concept Drift for Learned Database Operations](in-context_adaptation_to_concept_drift_for_learned_database_operations.md)**

:   提出 FLAIR 框架，利用数据库执行结果作为上下文实现 in-context adaptation，无需运行时参数更新即可应对 concept drift，在基数估计等任务上实现 5.2× 加速和 22.5% 误差降低。

**[Large Language Models are Demonstration Pre-Selectors for Themselves](large_language_models_are_demonstration_pre-selectors_for_themselves.md)**

:   提出 FEEDER（FEw yet Essential Demonstration prE-selectoR），一个基于"充分性"和"必要性"度量的示例预选框架，利用 LLM 自身能力从训练数据中识别代表性子集，在 ICL 和微调两个场景下均可减少 20%+ 数据量同时保持甚至提升性能。

**[Meek Models Shall Inherit the Earth](meek_models_shall_inherit_the_earth.md)**

:   基于 Chinchilla 缩放定律的数学建模，证明在固定分布的 next-token 目标下，计算缩放的递减收益将导致 SOTA 大模型相对于低计算预算"弱模型"（meek models）的能力优势最终收敛趋零，论证 AI 能力的民主化是当前缩放范式下的必然趋势，现有基于算力的 AI 治理策略需要根本性重新设计。

**[Benign Overfitting in Token Selection of Attention Mechanism](benign_overfitting_in_token_selection_of_attention_mechanism.md)**

:   本文首次从理论上证明了注意力机制中 token 选择的良性过拟合现象，表明一层注意力网络通过梯度下降可以完美拟合含噪标签的训练数据，同时在信号学习与噪声记忆之间保持平衡时仍能泛化。

**[Density Ratio Estimation-based Bayesian Optimization with Semi-Supervised Learning](density_ratio_estimation-based_bayesian_optimization_with_semi-supervised_learni.md)**

:   提出 DRE-BO-SSL，将半监督学习（标签传播/标签扩散）引入密度比估计型贝叶斯优化，通过无标签数据点缓解监督分类器的过度利用(over-exploitation)问题，在探索与利用之间取得更好平衡。

**[Bayesian Neural Scaling Law Extrapolation with Prior-Data Fitted Networks](bayesian_neural_scaling_law_extrapolation_with_prior-data_fitted_networks.md)**

:   首个面向神经缩放定律(Neural Scaling Law)的贝叶斯外推方法，通过设计专门的先验分布（覆盖Down/Down-Down/Down-Up-Down三种功能族），利用PFN (Prior-data Fitted Networks) meta-learn外推能力，在点估计精度和不确定性质量上均优于现有方法。

**[Machine Learning from Explanations](machine_learning_from_explanations.md)**

:   提出一种用简单解释信号（重要输入特征）引导机器学习的方法——通过交替优化预测准确率和注意力对齐的两阶段训练循环，在小数据、类不平衡、虚假特征场景下显著提升性能和稳定性。

**[The Sharpness Disparity Principle in Transformers for Accelerating Language Model Pre-Training](the_sharpness_disparity_principle_in_transformers_for_accelerating_language_mode.md)**

:   揭示了 Transformer 中不同类型模块（Emb、QK、FFN、VO、Norm）存在显著且持久的**锐度差异**（sharpness disparity），并据此提出 Blockwise LR 策略，为低锐度模块分配更大学习率，在不损失稳定性的前提下实现 LLM 预训练近 **2× 加速**。

**[WikiBigEdit: Understanding the Limits of Lifelong Knowledge Editing in LLMs](wikibigedit_understanding_the_limits_of_lifelong_knowledge_editing_in_llms.md)**

:   本文提出 WikiBigEdit，一个包含 50 万+ 真实 Wikidata 知识编辑的大规模终身知识编辑基准，揭示了现有知识编辑方法在实际规模下的严重局限性——检索增强和持续微调+模型合并等通用方法反而表现更优。
