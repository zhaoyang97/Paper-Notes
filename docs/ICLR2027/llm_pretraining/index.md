---
title: >-
  ICLR2027 预训练论文汇总 · 20篇论文解读
description: >-
  20篇ICLR2027的预训练方向论文解读，涵盖持续学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "预训练"
  - "论文解读"
  - "论文笔记"
  - "持续学习"
item_list:
  - u: "broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t/"
    t: "Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training"
  - u: "convergent_emergence_of_in-context_learning_across_modalities/"
    t: "Convergent Emergence of In-Context Learning Across Modalities"
  - u: "copy-paste_language_models/"
    t: "Copy-Paste Language Models"
  - u: "cortex_learning_to_share_and_specialize_in_dense_language_models/"
    t: "CORTEX: Learning to Share and Specialize in Dense Language Models"
  - u: "delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms/"
    t: "Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs"
  - u: "effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining/"
    t: "Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining"
  - u: "hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi/"
    t: "Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width"
  - u: "latent_taxonomies_how_property_induction_develops_in_language_model_pre-training/"
    t: "Latent Taxonomies: How Property Induction Develops in Language Model Pre-training"
  - u: "linmix_data_mixing_as_linear_domain_attribution/"
    t: "LinMix: Data Mixing as Linear Domain Attribution"
  - u: "matryoshka_language_model_suites/"
    t: "Matryoshka Language Model Suites"
  - u: "nested_sparsity_for_scalable_pretraining_and_continual_learning/"
    t: "Nested Sparsity for Scalable Pretraining and Continual Learning"
  - u: "pretraining_latent_information_feedback_transformers_with_teacher_supervision/"
    t: "Pretraining Latent Information Feedback Transformers with Teacher Supervision"
  - u: "scaling_laws_for_looped_mixture_of_experts/"
    t: "Scaling Laws for Looped Mixture of Experts"
  - u: "self-play_pretraining_with_zero-data/"
    t: "Self-Play Pretraining with Zero Data"
  - u: "skaling_chinchillas_exponents_meet_kaplans_coupling/"
    t: "Skaling: Chinchilla's Exponents Meet Kaplan's Coupling"
  - u: "small-scale_experiments_are_we_there_yet/"
    t: "Small-Scale Experiments: Are We There Yet?"
  - u: "smelt_scaling_laws_for_compute-matched_moe_looped_transformers/"
    t: "SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers"
  - u: "synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior/"
    t: "Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior"
  - u: "tapered_language_models/"
    t: "Tapered Language Models"
  - u: "ultrabert_beyond_the_limit_of_bert_pre-training/"
    t: "UltraBERT: Beyond the Limit of BERT Pre-Training"
item_total: 20
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📚 预训练

**🔬 ICLR2027** · **20** 篇论文解读

📌 **同领域跨会议浏览：** [🧠 NeurIPS2026 (53)](../../NeurIPS2026/llm_pretraining/index.md) · [💬 EMNLP2026 (9)](../../EMNLP2026/llm_pretraining/index.md) · [🎞️ ECCV2026 (15)](../../ECCV2026/llm_pretraining/index.md) · [📷 CVPR2026 (6)](../../CVPR2026/llm_pretraining/index.md) · [🔬 ICLR2026 (79)](../../ICLR2026/llm_pretraining/index.md) · [💬 ACL2026 (12)](../../ACL2026/llm_pretraining/index.md)

**[Broken Symmetry in BF16 Attention: Why FlashAttention Gradients Blow Up Late in Training](broken_symmetry_in_bf16_attention_why_flashattention_gradients_blow_up_late_in_t.md)**

:   本文揭示了 BF16 FlashAttention-3 在预训练后期出现千倍梯度爆炸的根源——分数梯度舍入破坏了 softmax 反向传播的零行和守恒律并沿均值 Key 泄漏误差，并提出仅增加 4.7% 单步开销的规范投影方法 GProj，将 Query/Key 梯度误差降至与 FP32 注意力相当的水平并恢复从头训练的最终损失。

**[Convergent Emergence of In-Context Learning Across Modalities](convergent_emergence_of_in-context_learning_across_modalities.md)**

:   本文构建了一套跨模态受控评测框架，将同一组 100 个抽象 8 比特变换任务映射到多种数据模态，证明基于配对映射的少样本上下文学习（ICL）可在语言、基因组、整数序列、图像、时间序列与蛋白质六种模态中自发涌现，并在其中五种非图像模态上呈现出显著正相关的任务难度结构。

**[Copy-Paste Language Models](copy-paste_language_models.md)**

:   本文提出 Copy-Paste Language Models（CPLM），在标准 LM 头旁并联一个轻量级 Copy-Paste 指针头，以不到 1% 的参数与吞吐开销绕开 LM 头的低秩梯度瓶颈，在 135M 至 1.7B 规模的全注意力、滑动窗口、混合及 Gated DeltaNet 主干上全面提升预训练收敛速度、困惑度、SFT 推理与长上下文检索表现。

**[CORTEX: Learning to Share and Specialize in Dense Language Models](cortex_learning_to_share_and_specialize_in_dense_language_models.md)**

:   CORTEX 在不修改稠密语言模型架构的前提下，将权重矩阵划分为参数组并依据跨领域梯度相似度与幅值在训练中联合学习共享模块与领域特化模块的软分配，在 160M、Qwen3-8B 和 Qwen3-32B 上均取得了比稠密基线和多种 MoE 变体更低的平均困惑度与更清晰的模块特化结构。

**[Delta-Matching: Closing the Final Gap of Native 8-bit Training for LLMs](delta-matching_closing_the_final_gap_of_native_8-bit_training_for_llms.md)**

:   本文揭示了原生 FP8 注意力训练失败的根因——FlashAttention 复用前向保存输出的反向行修正快捷方式在量化下产生「陈旧 $\delta$（Stale Delta）」并破坏 Softmax 梯度的零行和不变式，进而提出 Delta-Matching，利用未量化概率与 FP8 反向操作数的 FP32 乘积直接重构行修正项，在全部七个注意力核心矩阵乘法均采用原生分块缩放 FP8 的条件下，跨架构、跨规模与长上下文扩展阶段全面追平 BF16/FP32 混合精度训练。

**[Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining](effective_learning_rate_governs_loss_dynamics_in_language_model_pretraining.md)**

:   本文揭示了语言模型预训练中的「有效学习率（ELR）坍缩」宏观规律：只要匹配学习率与参数范数的比值（ELR），不同学习率调度和范数控制策略下的训练损失轨迹就会在 $10^{-3}$ 量级上重合，并借此实现了泛函缩放律跨范数控制方法的零重拟合迁移以及对「延迟加速」现象的定量解释与主动调控。

**[Hierarchical Residuals: A Minimalist Decoupling of Residual Width from Compute Width](hierarchical_residuals_a_minimalist_decoupling_of_residual_width_from_compute_wi.md)**

:   本文提出极简架构 Hierarchical Residuals（HiRes），将 Transformer 按层分块，在块内维持标准 $d$ 维 PreNorm 残差流、在块间维护更宽的 $D$ 维 PostNorm 外层残差流并通过可学习读写投影衔接，在仅使用标准稠密矩阵乘与归一化的前提下实现 1.30x 预训练算力效率提升，并在 500B token 的 OLMoE-1B-7B 预训练上降低 0.0208 训练损失、提升 1.14 个百分点下游平均准确率。

**[Latent Taxonomies: How Property Induction Develops in Language Model Pre-training](latent_taxonomies_how_property_induction_develops_in_language_model_pre-training.md)**

:   本文通过将完全可控的伪词分层分类体系注入 Pythia 和 OLMo 2（70M 至 7B）的持续预训练流，证明仅凭下一词元预测目标即可涌现出符合潜在类别结构的属性归纳能力，并揭示了其表征可恢复性、随模型规模增大反而减弱的记忆-压缩权衡，以及权重与上下文分类体系的交互规律。

**[LinMix: Data Mixing as Linear Domain Attribution](linmix_data_mixing_as_linear_domain_attribution.md)**

:   本文把回归式预训练数据配比重新表述为线性领域归因问题，提出无超参的截断单纯形配对顶点采样方法 LinMix，仅用普通最小二乘线性模型即可高效求解最优配比，在 1B OLMo2（288 细粒度领域平均准确率提升 11%）与 4B Qwen3.5（MBPP 相对提升 46.1%、GSM8K 相对提升 14.4%）上全面超越 RegMix 与 Olmix。

**[Matryoshka Language Model Suites](matryoshka_language_model_suites.md)**

:   本文提出 Matryoshka 语言模型套件预训练框架，将不同宽度与深度的多个子模型端到端嵌套在单一架构中联合训练，在 500M/1.5B/3B 套件上以减少 36% 的训练算力达到与独立训练基线几乎持平的基准精度和更优的域外困惑度，同时将推测解码吞吐量提升 14%–26%。

**[Nested Sparsity for Scalable Pretraining and Continual Learning](nested_sparsity_for_scalable_pretraining_and_continual_learning.md)**

:   本文提出具有嵌套稀疏性的 Transformer 架构 NESTOR，通过按块进行的列路由同时实现注意力权重稀疏、注意力图稀疏与专家稀疏的层级组合，在 100M 至 1B 激活参数规模的语言模型预训练中相比同稀疏度 MoE 节省 1.13–1.29× 算力，并在持续预训练的领域适配与长上下文扩展中显著降低遗忘且随长度扩大算力优势。

**[Pretraining Latent Information Feedback Transformers with Teacher Supervision](pretraining_latent_information_feedback_transformers_with_teacher_supervision.md)**

:   本文提出 LIFT（Latent Information Feedback Transformer），通过将循环状态学习转化为由现成预训练语言模型提供 Top-$k$ 输出分布的教师强制预测问题，在保持预训练完全并行的同时为 Transformer 引入深层到浅层的信息反馈通道，在 135M–1B 规模的语言建模、下游推理与过程性任务上持续超越同词元及同算力基线。

**[Scaling Laws for Looped Mixture of Experts](scaling_laws_for_looped_mixture_of_experts.md)**

:   本文提出首个联合建模模型规模、数据量、循环深度与 MoE 稀疏度的 Loop Scaling Laws，通过有界稀疏条件化有效参数映射精准预测循环 MoE 的预训练损失并指导算力/显存受限下的架构设计，在万亿 token 规模上验证了循环 MoE 可以一半参数匹配 2 倍大非循环 MoE 的推理能力并支持按需测试时扩展。

**[Self-Play Pretraining with Zero Data](self-play_pretraining_with_zero-data.md)**

:   本文提出从随机初始化出发、完全不依赖自然数据的零数据自博弈预训练框架：让生成器在通用图灵机程序空间中通过学习进度奖励自适应搜索可执行程序，训练字节级学习器预测程序输出，在文本、图像、音频、乐谱、DNA 与代码等自然模态上实现了可预测的零样本算力缩放定律与上下文学习能力。

**[Skaling: Chinchilla's Exponents Meet Kaplan's Coupling](skaling_chinchillas_exponents_meet_kaplans_coupling.md)**

:   本文提出仅增加单个外层耦合指数 $k$ 的广义缩放定律 Skaling，在保留 Chinchilla 独立内指数与闭式算力最优解的同时消除加性定律在极端配比边界的系统偏差，将外推误差降低 $1.5$–$3\times$，并配合 L 形低算力边界采样以约 $10\times$ 更低的探索算力准确恢复全网格规律。

**[Small-Scale Experiments: Are We There Yet?](small-scale_experiments_are_we_there_yet.md)**

:   本文揭示小规模语言模型缩放定律屡屡失效的真正症结在于超参数调优不足：小模型对超参数高度敏感，而随规模扩大超参数损失面趋于低维、调优变易；基于此，作者提出一套结合噪声二次极限、缩放定律与困惑度-能力对应的诊断式小规模实验方法论，并推导出计算最优的跨尺度调优预算分配法则，在 4M–134M 参数规模上成功复现了 Pre-Norm 优于 Post-Norm 的结论。

**[SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers](smelt_scaling_laws_for_compute-matched_moe_looped_transformers.md)**

:   本文在同时对齐单 token FLOPs、总非嵌入参数量与 KV 缓存三项预算的条件下，提出将 MoE Transformer 中间半数层循环执行两次的 SMELT 配方，并在 0.1B–54B 参数规模上拟合分离式缩放律，证明其在计算最优前沿可节省 6.8–18.0% 的训练 FLOPs，且下游收益超出验证损失本身的预测。

**[Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](synthetic_pre-pretraining_survives_scale_but_not_as_a_grammatical_prior.md)**

:   本文首次在 500M–7B 参数量、最高 100B 预训练 token、4 种真实多领域数据配比和 5 类合成任务上系统评估了合成预预训练（PPT），证明其下游收益和 token 效率提升在规模化后依然稳健（3B 规模至少节省 21B token），但收益机制并非此前认为的“语法先验”，而是由长程位置检索能力驱动。

**[Tapered Language Models](tapered_language_models.md)**

:   本文提出渐缩语言模型（TLM），在不增加总参数量和计算量（FLOPs）的前提下，通过余弦衰减调度将 MLP 中间维度随网络深度从宽到窄平滑递减，在 4 种主流语言模型架构与 3 个参数规模上稳定降低了困惑度并提升了下游常识推理表现。

**[UltraBERT: Beyond the Limit of BERT Pre-Training](ultrabert_beyond_the_limit_of_bert_pre-training.md)**

:   本文在数万亿 token 规模下重审双向编码器的预训练配方，提出单 batch 混合 5%/50% 双掩码比例并解耦 LM Head、且仅在低掩码侧实施级联剪枝与 Logit 蒸馏的 UltraBERT，首次让单个编码器在分类（GLUE 91.0）与检索（BEIR 47.7）两大任务族上同时达到 SOTA。
