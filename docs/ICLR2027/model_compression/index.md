---
title: >-
  ICLR2027 模型压缩论文汇总 · 23篇论文解读
description: >-
  23篇ICLR2027的模型压缩方向论文解读，涵盖模型压缩、LLM、压缩/编码、目标跟踪、域适应等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "模型压缩"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "压缩/编码"
  - "目标跟踪"
  - "域适应"
item_list:
  - u: "carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres/"
    t: "Carve VFM: Carving Specialists out of Generalists, Automatic Task-Specific Compression of Vision Foundation Models"
  - u: "disaggregated_quantization_specializing_llm_prefill_and_decode/"
    t: "Disaggregated Quantization: Specializing LLM Prefill and Decode"
  - u: "do_vision_transformers_need_all-to-all_attention_global_communication_through_el/"
    t: "Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores"
  - u: "do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod/"
    t: "Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?"
  - u: "does_the_vggt_family_need_all_its_layers/"
    t: "Does the VGGT Family Need All Its Layers?"
  - u: "from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio/"
    t: "From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation"
  - u: "hilbert_operator_for_progressive_encoding_hope_a_mathematical_framework_for_deco/"
    t: "Hilbert Operator for Progressive Encoding (HOPE): A Mathematical Framework for Deconstructing Learned Representations in Deep Networks"
  - u: "jarq_joint_alternating_refinement_for_quantization/"
    t: "JARQ: Joint Alternating Refinement for Quantization"
  - u: "leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization/"
    t: "LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization"
  - u: "linquant_functional_invariances_for_low-precision_linear_recurrences/"
    t: "LinQuant: Functional Invariances for Low-Precision Linear Recurrences"
  - u: "looptrack_a_simple_baseline_for_parameter-efficient_transformer_tracking/"
    t: "LoopTrack: A Simple Baseline for Parameter-Efficient Transformer Tracking"
  - u: "matgptq_efficient_and_accurate_inference_over_nested_quantized_models/"
    t: "MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models"
  - u: "not_how_many_but_which_parameter_placement_in_low-rank_adaptation/"
    t: "Not How Many, But Which: Parameter Placement in Low-Rank Adaptation"
  - u: "on_state_reduction_in_linear_attention/"
    t: "On State Reduction in Linear Attention"
  - u: "parameter-efficient_temporal_domain_generalization/"
    t: "Parameter-Efficient Temporal Domain Generalization"
  - u: "recal_calibrating_structured_pruning_for_on-policy_distillation_recovery/"
    t: "ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery"
  - u: "routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data/"
    t: "Routing the Lottery: Adaptive Subnetworks for Heterogeneous Data"
  - u: "sage_pushing_2-bit_vector-quantized_llms_toward_real-world_usability/"
    t: "SAGE: Pushing 2-Bit Vector-Quantized LLMs toward Real-World Usability"
  - u: "sparsesam_structured_sparsification_of_activations_in_segment_anything_models/"
    t: "SparseSAM: Structured Sparsification of Activations in Segment Anything Models"
  - u: "understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q/"
    t: "Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization"
  - u: "up-mopd_update_projection_in_multi-teacher_on-policy_distillation/"
    t: "UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation"
  - u: "waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w/"
    t: "WaterKron and FlipFlop Hessian: Information-Theoretically Grounded Quantization with Kronecker-Factored Hessians"
  - u: "xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre/"
    t: "XOR-Trellis: Ultra-Low-Complexity Dequantization and Curvature-Aware Hadamard-Free LLM Quantization"
item_total: 23
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📦 模型压缩

**🔬 ICLR2027** · **23** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (10)](../../AAAI2027/model_compression/index.md) · [🧠 NeurIPS2026 (223)](../../NeurIPS2026/model_compression/index.md) · [💬 EMNLP2026 (98)](../../EMNLP2026/model_compression/index.md) · [🎞️ ECCV2026 (97)](../../ECCV2026/model_compression/index.md) · [📷 CVPR2026 (111)](../../CVPR2026/model_compression/index.md) · [🔬 ICLR2026 (242)](../../ICLR2026/model_compression/index.md)

🔥 **高频主题：** 模型压缩 ×9 · LLM ×4

**[Carve VFM: Carving Specialists out of Generalists, Automatic Task-Specific Compression of Vision Foundation Models](carve_vfm_carving_specialists_out_of_generalists_automatic_task-specific_compres.md)**

:   本文提出 Carve VFM，在给定参数预算与少量校准样本下，通过联合搜索层间容量分配与注意力剪枝算子，并结合可恢复损伤评估与可合并的闭式低秩修复，无需重新训练骨干即可从预训练视觉基础模型中雕琢出紧凑稠密的任务专用编码器，在 7/8 组结构化剪枝设定中取得最高平均精度并带来 1.3–2.0 倍 GPU 吞吐提升。

**[Disaggregated Quantization: Specializing LLM Prefill and Decode](disaggregated_quantization_specializing_llm_prefill_and_decode.md)**

:   本文提出解耦量化（Disaggregated Quantization, DQ），针对大语言模型推理中预填充（prefill）计算受限与解码（decode）访存受限的异质特性，分别对两阶段的计算格式、权重参数及存储驻留进行特化，在 1–4 bit 量化下同时显著提升精度与推理速度，并通过 SSD 流式卸载实现单卡零额外显存开销。

**[Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores](do_vision_transformers_need_all-to-all_attention_global_communication_through_el.md)**

:   本文提出 VECA（Visual Elastic-Core Attention），通过一小组可学习的弹性「核心（core）」token 替代全连接的 patch-to-patch 自注意力，在保留并逐层更新全部稠密 patch 表征的同时将注意力复杂度从 $O(N^2)$ 降至 $O(N)$，在 7 项全局分类与稠密预测基准中的 6 项超越所有受控线性复杂度基线，并支持推理期无需重训的弹性算力调节。

**[Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)**

:   本文证明大语言模型在线策略蒸馏（OPD）并不需要精确的逆向 KL 散度幅度，仅保留极少数高分歧 token 朝向教师的二值更新方向即可复现甚至超越标准 OPD，并据此提出共识多教师在线蒸馏（C-MOPD），在数学与代码多领域融合上全面优于传统 MOPD。

**[Does the VGGT Family Need All Its Layers?](does_the_vggt_family_need_all_its_layers.md)**

:   本文系统探测了 VGGT、$\pi^3$ 和 VGGT-$\Omega$ 三个前馈 3D 几何 Transformer 的层冗余分布，发现其普遍存在「早宽晚窄」的双冗余区间，并据此提出基于近似可加性与 CKA 代理的双区间层剪枝及自适应 token 类型感知闭式恢复，仅用 100 个校准场景即可零重训删去至多 44.5% 聚合器参数且几乎不损相机位姿与稠密重建精度。

**[From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation](from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio.md)**

:   本文系统剖析了多教师在线策略蒸馏（MOPD）中从教师监督信号到学生参数更新与任务能力的完整传导链条，揭示了损失平均规则的隐式响应加权效应、Adam 一阶动量对教师差异的掩盖、BF16 舍入造成的伪稀疏表象，以及更高精度的词表梯度近似并不必然转化为更优任务能力的反直觉现象。

**[Hilbert Operator for Progressive Encoding (HOPE): A Mathematical Framework for Deconstructing Learned Representations in Deep Networks](hilbert_operator_for_progressive_encoding_hope_a_mathematical_framework_for_deco.md)**

:   本文提出无数据、无超参数的渐进式编码框架 HOPE，将单个神经元建模为连续函数空间中的秩-1 Hilbert-Schmidt 算子，从而在同一失真率准则下统一结构化剪枝、神经元合并与残差块驱逐，并在 ImageNet ResNet-50 压缩与 CIFAR-100 到 SVHN 跨领域迁移（DEFT）中验证了其有效性。

**[JARQ: Joint Alternating Refinement for Quantization](jarq_joint_alternating_refinement_for_quantization.md)**

:   JARQ 是一种无需反向传播的即插即用后训练量化精修器，它在保持宿主量化器位宽、分组、零点与推理开销完全不变的前提下，交替执行跨组联合缩放因子最小二乘拟合与有界 Babai 多码块更新，在 96 组主实验对比中降低了 90 组困惑度，并将 3-bit RTN 困惑度最高压低 36.2%。

**[LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization](leapquant_efficient_linear_attention_with_accurate_recurrent_state_quantization.md)**

:   LeapQuant 提出了一种无需训练、无需校准数据的线性注意力循环状态量化方法，通过按窗口量化、高精补偿 Token 与残差平滑协同消除误差累积与行列离群值，在 8-bit 乃至 6-bit 状态精度下追平 FP32 准确率，同时取得平均 2.05–3.70× 的核函数加速和 1.51× 的端到端推理加速。

**[LinQuant: Functional Invariances for Low-Precision Linear Recurrences](linquant_functional_invariances_for_low-precision_linear_recurrences.md)**

:   提出 LinQuant 框架，系统刻画了适用于线性、门控与 Delta-rule 递推架构的七种全精度功能不变性（四类基变换与三类衰减/写入因子吸收），并在 INT8/INT4 分块并行核函数中落地，在 Nemotron-H、Qwen3.5 和 Kimi Linear 等模型上恢复 65%–86% 的朴素 INT8 困惑度损失，同时实现最高 2.0× 的递推预填充加速。

**[LoopTrack: A Simple Baseline for Parameter-Efficient Transformer Tracking](looptrack_a_simple_baseline_for_parameter-efficient_transformer_tracking.md)**

:   本文提出无需教师蒸馏的参数高效 Transformer 跟踪框架 LoopTrack，通过循环复用少量共享参数的 Transformer 块，并结合目标感知循环（TAL）与门控目标记忆（GTM），在仅 6.4M 参数下于 LaSOT 取得 69.3% SUC（单块 3.4M 变体达 66.2% SUC），全面超越同等甚至更大参数规模的轻量级跟踪器。

**[MatGPTQ: Efficient and Accurate Inference over Nested Quantized Models](matgptq_efficient_and_accurate_inference_over_nested_quantized_models.md)**

:   本文提出端到端的嵌套训练后量化与推理框架 MatGPTQ，通过跨比特误差补偿将 GPTQ 推广至单份共享缩放因子的多精度父模型，并配套真前缀切片格式与支持多批量和预填充的位平面 CUDA 内核，在 8 GB 最紧凑权重体积下匹配独立 GPTQ 精度并在 vLLM 低比特推理中实现最高 3.5 倍加速。

**[Not How Many, But Which: Parameter Placement in Low-Rank Adaptation](not_how_many_but_which_parameter_placement_in_low-rank_adaptation.md)**

:   本文揭示了极稀疏 LoRA 中「训练哪些参数」在 SFT 与 RL 下的根本分化：通过初始化阶段仅 50 次前向反向传播计算梯度幅度或对角 Fisher 得分，挑选不到 0.05% 的 $\mathbf{B}$ 矩阵元素即可在基座模型的 GRPO 强化学习中完全恢复全量 LoRA 性能，而随机选参则彻底失效。

**[On State Reduction in Linear Attention](on_state_reduction_in_linear_attention.md)**

:   本文从理论与实证两方面剖析了预训练线性注意力模型循环隐藏状态的低秩冗余问题，并提出一种兼容深度因果卷积与现有高速算子的轴对齐结构化剪枝框架及基于强秩揭示 QR 分解的联合通道选择方法 DRRQR，在 DeltaNet、Gated DeltaNet、Mamba-2 与 Qwen3.5 9B 上可将循环状态减半并带来最高约 1.47 倍的端到端解码加速，同时仅造成轻微的语言建模困惑度上升。

**[Parameter-Efficient Temporal Domain Generalization](parameter-efficient_temporal_domain_generalization.md)**

:   本文提出低秩时变核方法 LoTiC，将时序域更新分解为跨时间共享的低秩基底与随时间演化的 $r \times r$ 紧凑核矩阵，在仅增加 0.13%–0.51% 可训练参数的情况下将参数动力学从全适配器维度解耦，在 66M 至 8B 骨干模型的 15 项评测中取得 14 项第一，且训练速度比现有参数动力学基线快 1.8–7.1 倍。

**[ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](recal_calibrating_structured_pruning_for_on-policy_distillation_recovery.md)**

:   本文提出即插即用的恢复感知校准方法 ReCal，利用未剪枝教师模型与剪枝探针在教师轨迹上的 token 级前向 KL 散度对校准统计量重加权，在不改变基础剪枝准则和 SFT-OPD 恢复流程的前提下，显著提升结构化剪枝模型在数学推理与代码生成任务上的蒸馏恢复上限（AIME 最高提升 16.7 个百分点）。

**[Routing the Lottery: Adaptive Subnetworks for Heterogeneous Data](routing_the_lottery_adaptive_subnetworks_for_heterogeneous_data.md)**

:   本文提出自适应剪枝框架 Routing the Lottery (RTL)，从同一随机初始化权重中为不同类别、语义簇或声学环境分别提取并联合重训练多个专用稀疏子网络，在图像分类、隐式神经表示和语音增强任务上全面超越单模型及多模型 IMP 基线，且参数量较独立多模型减少近 10 倍。

**[SAGE: Pushing 2-Bit Vector-Quantized LLMs toward Real-World Usability](sage_pushing_2-bit_vector-quantized_llms_toward_real-world_usability.md)**

:   SAGE 提出面向球面 2-bit 向量量化的能量分层分组（ESG）与逐矩阵自适应比特分配（ABS），配合融合 CUDA 推理内核，在 5 个主流 LLM 的 6 项真实生成基准上刷新 2-bit VQ 的 SOTA（Qwen3-30B-A3B 保留 95.3% 的 BF16 均分），并在 RTX 4090 上实现相对 FP16 最高 2.55× 的非流式端到端加速。

**[SparseSAM: Structured Sparsification of Activations in Segment Anything Models](sparsesam_structured_sparsification_of_activations_in_segment_anything_models.md)**

:   本文提出免训练结构化激活稀疏框架 SparseSAM，通过一次性确定性重排驱动的条纹排序注意力（Stripe-Sort Attention）与残差一致性 MLP（Residual-Consistency MLP）联合加速 SAM 的注意力层与 MLP 层，在保持完整 token 空间网格的前提下实现约 2× 推理加速与 2.8× 显存降低，40% 密度下仅损失 0.004 mIoU。

**[Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)**

:   本文将 LLM 预训练中的权重平均形式化为「时间滞后（保留训练进度）」与「空间噪声（抗量化扰动）」之间的帕累托权衡，推导出闭式核族 LNWA 与基于简化 GPTQ 的量化误差理论框架，揭示了固定精度下的噪声容忍阈值及随量化比特数反转的最优平均偏好。

**[UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation](up-mopd_update_projection_in_multi-teacher_on-policy_distillation.md)**

:   针对多教师在策略蒸馏（M-OPD）中 AdamW 优化器的动量、自适应缩放与权重衰减会导致「梯度无冲突但实际参数更新损害某一领域」的错配问题，本文提出 UP-MOPD，在参数提交前对违背约束的候选更新位移做最小欧氏投影，在医疗-通用整合（60.03）和数学-代码-指令遵循公开基准（32.67）上均取得最优综合表现。

**[WaterKron and FlipFlop Hessian: Information-Theoretically Grounded Quantization with Kronecker-Factored Hessians](waterkron_and_flipflop_hessian_information-theoretically_grounded_quantization_w.md)**

:   本文将信息论注水精度分配推广至双侧 GPTQ（提出 WaterKron），通过刻画全 Hessian 几何下的高码率失真推导出 Kronecker-Hessian 失配因子 $\Phi$，并据此提出基于高斯协方差拟合的 FlipFlop Hessian 近似，在 2-bit LLM 后训练量化上持续优于输入侧、边缘及 Frobenius 近似方案。

**[XOR-Trellis: Ultra-Low-Complexity Dequantization and Curvature-Aware Hadamard-Free LLM Quantization](xor-trellis_ultra-low-complexity_dequantization_and_curvature-aware_hadamard-fre.md)**

:   本文面向大语言模型极低比特权重量化，提出硬件友好的 XOR-Trellis FP4 反量化器与基于 LDL 分解对角曲率的无 Hadamard 旋转 Viterbi 路径优化，在约 2.25 bit 下实现了极简并行反量化并超越带旋转的 QTIP/YAQA/LLVQ 基线。
