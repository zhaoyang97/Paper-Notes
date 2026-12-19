---
title: >-
  ICLR2027 多模态VLM论文汇总 · 15篇论文解读
description: >-
  15篇ICLR2027的多模态 VLM 方向论文解读，涵盖多模态、扩散模型、LLM、布局/合成等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "多模态 VLM"
  - "论文解读"
  - "论文笔记"
  - "多模态"
  - "扩散模型"
  - "LLM"
  - "布局/合成"
item_list:
  - u: "agrovg_a_large-scale_multi-source_benchmark_for_agricultural_visual_grounding/"
    t: "AgroVG: A Large-Scale Multi-Source Benchmark for Agricultural Visual Grounding"
  - u: "confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi/"
    t: "Confidence Falls Short: Asymmetric Certainty Gains from Optimization Hinder Multimodal Classification"
  - u: "moground_measuring_and_mitigating_modality_distraction_in_vision-language_models/"
    t: "MoGround: Measuring and Mitigating Modality Distraction in Vision-Language Models"
  - u: "polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles/"
    t: "PolyGen: Fully Synthetic Vision-Language Training via Multi-Generator Ensembles"
  - u: "preserve-and-compose_training_for_composed_image_retrieval/"
    t: "Preserve-and-Compose Training for Composed Image Retrieval"
  - u: "region-level_policy_optimization_for_fine-grained_mllm_perception/"
    t: "Region-Level Policy Optimization for Fine-grained MLLM Perception"
  - u: "rise_reliable_improvement_in_self-evolving_vision-language_models/"
    t: "RISE: Reliable Improvement in Self-Evolving Vision-Language Models"
  - u: "self-correction_optimization_for_interleaved_multimodal_generation/"
    t: "Self-correction Optimization for Interleaved Multimodal Generation"
  - u: "simit_self-improving_vision-language_models_via_imagination_at_test-time/"
    t: "SIMIT: Self-Improving Vision-Language Models via Imagination at Test-Time"
  - u: "visexmem_visual_evidence-based_explainable_multimodal_evaluation_metric/"
    t: "VisExMEM: Visual Evidence-Based Explainable Multimodal Evaluation Metric"
  - u: "vision_as_unified_multimodal_generation/"
    t: "Vision as Unified Multimodal Generation"
  - u: "visual_information-guided_parallel_decoding_for_diffusion_multimodal_large_langu/"
    t: "Visual Information-Guided Parallel Decoding for Diffusion Multimodal Large Language Models"
  - u: "where-opd_spatially_guided_on-policy_self-distillation_of_mllms_with_synthetic_s/"
    t: "Where-OPD: Spatially Guided On-Policy Self-Distillation of MLLMs with Synthetic Scenes"
  - u: "where_mllms_fail_and_why_causal_task_decomposition_for_capability_failure_diagno/"
    t: "Where MLLMs Fail and Why: Causal Task Decomposition for Capability Failure Diagnosis"
  - u: "which_negatives_matter_ask_your_text_encoder_adaptive_similarity_margins_for_den/"
    t: "Which Negatives Matter? Ask Your Text Encoder: Adaptive Similarity Margins for Dense-Caption Retrieval"
item_total: 15
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧩 多模态 VLM

**🔬 ICLR2027** · **15** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (12)](../../AAAI2027/multimodal_vlm/index.md) · [🧠 NeurIPS2026 (220)](../../NeurIPS2026/multimodal_vlm/index.md) · [💬 EMNLP2026 (170)](../../EMNLP2026/multimodal_vlm/index.md) · [🎞️ ECCV2026 (240)](../../ECCV2026/multimodal_vlm/index.md) · [📷 CVPR2026 (427)](../../CVPR2026/multimodal_vlm/index.md) · [🔬 ICLR2026 (214)](../../ICLR2026/multimodal_vlm/index.md)

🔥 **高频主题：** 多模态 ×9

**[AgroVG: A Large-Scale Multi-Source Benchmark for Agricultural Visual Grounding](agrovg_a_large-scale_multi-source_benchmark_for_agricultural_visual_grounding.md)**

:   本文提出面向农业视觉定位的大规模多源基准 AgroVG（10,071 个图文查询对、10 个数据源、6 大目标家族），将农业指代定位形式化为兼顾边界框（T1）与实例掩码（T2）及单目标、多目标、无目标三类场景的广义集合预测问题，并对 26 个代表性模型配置开展零样本评测，揭示了当前模型在多目标完整性、无目标拒答校准与精细掩码定位上的系统性短板。

**[Confidence Falls Short: Asymmetric Certainty Gains from Optimization Hinder Multimodal Classification](confidence_falls_short_asymmetric_certainty_gains_from_optimization_hinder_multi.md)**

:   本文揭示了多模态分类中因单模态固有歧义导致的「优化-确定性解耦」现象，并提出基于非线性稀疏度监控的最大置信度正则化方法 MaxCR，通过分别抑制强模态与激励弱模态的 Top-1 置信度，在六个主流多模态基准上实现了领先的分类精度与更优的置信度校准。

**[MoGround: Measuring and Mitigating Modality Distraction in Vision-Language Models](moground_measuring_and_mitigating_modality_distraction_in_vision-language_models.md)**

:   本文发布跨四类视觉领域的单模态可答性验证数据集 MoGround，首次精准隔离并度量了视觉语言模型（VLM）的“模态干扰”现象，发现更易受干扰的模态由模型自身在该模态上的锚定强度决定（$r=-0.90$），并基于任务算术式的权重空间鲁棒向量将七个开源 VLM 的视觉模态干扰降低 29%–51%，且通用多模态能力平均仅损失 0.1 个百分点。

**[PolyGen: Fully Synthetic Vision-Language Training via Multi-Generator Ensembles](polygen_fully_synthetic_vision-language_training_via_multi-generator_ensembles.md)**

:   PolyGen 通过将四个架构异构的文生图扩散模型组成「多样性专家 + 可识别性专家」集成，并结合程序化困难负样本与线性课程调度器进行对比预训练，在同等 50 万图像预算下较单一生成器的 SynthCLIP 基线取得 +19.0% 的综合多任务提升（$\Delta_{MTL}$），在组合推理基准上最高取得 +9.1% 的相对提升（$\Delta_{MTL}^{HN}$）。

**[Preserve-and-Compose Training for Composed Image Retrieval](preserve-and-compose_training_for_composed_image_retrieval.md)**

:   本文提出 PACT（Preserve-and-Compose Training）框架和免训练的 Chord 评分规则，在无需目标图像监督和图库重编码的前提下，用目标描述监督修改、用源图像监督跨修改共享的视觉证据，在 CIRCO（ViT-L/14 test mAP@5 达 23.59）和 CIRR（R@1 达 31.24）等组合图像检索基准上取得 SOTA 或领先表现。

**[Region-Level Policy Optimization for Fine-grained MLLM Perception](region-level_policy_optimization_for_fine-grained_mllm_perception.md)**

:   本文提出面向多模态大语言模型细粒度感知的区域级策略优化框架 Vision-RL2，利用冻结 MLLM 阅读器的答案似然变化对轻量级候选区域预测器进行减法剪枝与加法补全，并结合稀疏视觉编码，在无需区域标注且仅微调极少量参数的情况下，以约 $4\times$ 更少的视觉 token 超越满预算基座模型及全参微调 SOTA。

**[RISE: Reliable Improvement in Self-Evolving Vision-Language Models](rise_reliable_improvement_in_self-evolving_vision-language_models.md)**

:   本文提出面向视觉语言模型（VLM）的可靠自演化框架 RISE，通过细粒度角色交替、共享参数的质量监督器与技能感知动态平衡三大机制，仅依赖无标注图像即可在七个多模态基准上稳定提升 Qwen2.5-VL-7B（+4.09 AVG）与 Qwen3-VL-8B（+3.99 AVG）。

**[Self-correction Optimization for Interleaved Multimodal Generation](self-correction_optimization_for_interleaved_multimodal_generation.md)**

:   本文提出一种无需训练的测试时自校正优化方法 SCO，通过构造互补的新事件约束与状态保持约束，在原始 CFG 更新空间中求解有界二维最小投影，从而在交错图文生成与长时程视频生成中同时提升事件实现度、主体一致性和物理合理性。

**[SIMIT: Self-Improving Vision-Language Models via Imagination at Test-Time](simit_self-improving_vision-language_models_via_imagination_at_test-time.md)**

:   SIMIT 提出一种不依赖标注或外部模型的测试时自改进框架，让统一多模态模型先为目标测试查询想象相似问题并预先敲定答案，再通过原生图像生成与结构化渲染技能库合成并校验配对图像，进而以 ICL 或微调方式提升自身表现，在 17 个多模态基准上相对 BAGEL-7B 取得最高 +7.20% 的平均相对增益。

**[VisExMEM: Visual Evidence-Based Explainable Multimodal Evaluation Metric](visexmem_visual_evidence-based_explainable_multimodal_evaluation_metric.md)**

:   提出无参考多模态图文对齐评测指标 VisExMEM，通过「原子声明分解→局部视觉证据定位→声明级验证聚合→事后绑定解释」与三阶段渐进训练（多任务 SFT + 反事实精炼 + 证据感知 GDPO），在 8 个基准上以 9B 开源模型超越 VQAScore 11.7 分并逼近 GPT-5.6 Sol，同时发布支持全局与声明级双层评测的 AGITA-Bench。

**[Vision as Unified Multimodal Generation](vision_as_unified_multimodal_generation.md)**

:   本文将检测、OCR、分割、深度/法线估计以及多视角 3D 重建与相机位姿估计等异构视觉任务统一映射到统一多模态模型（UMM）原生的文本与图像生成空间中，借助构建的 SN-VC 语料（含 5000 万开源子集 SN-VC-50M）微调 Bagel-7B-MoT 得到单一无专用解码头的 SenseNova-Vision 模型，在四大视觉任务族上全面逼近或超越各领域专用模型，并涌现出跨任务组合的零样本语言定义视觉能力。

**[Visual Information-Guided Parallel Decoding for Diffusion Multimodal Large Language Models](visual_information-guided_parallel_decoding_for_diffusion_multimodal_large_langu.md)**

:   本文提出免训练的扩散多模态大语言模型并行解码采样器 VIG-Sampler，利用最后一层自注意力中的图像注意力质量对候选 token 置信度重加权，并通过去中心化的图像注意力相似度惩罚抑制并行提交集合内的信息冗余，在 7 个图文描述与 VQA 基准及 3 个开源 dMLLM 上持续超越现有采样器，在大步长并行解码下优势尤为显著。

**[Where-OPD: Spatially Guided On-Policy Self-Distillation of MLLMs with Synthetic Scenes](where-opd_spatially_guided_on-policy_self-distillation_of_mllms_with_synthetic_s.md)**

:   本文提出 Where-OPD，在程序化生成的合成计数场景上为冻结教师提供指出目标位置的空间文本提示，仅用 3,000 张无标注几何图形场景做在线策略自蒸馏，就将 Qwen3.5-4B 在 15 个真实世界视觉感知与理解基准上的平均准确率提升了 4.45 个百分点。

**[Where MLLMs Fail and Why: Causal Task Decomposition for Capability Failure Diagnosis](where_mllms_fail_and_why_causal_task_decomposition_for_capability_failure_diagno.md)**

:   提出基于结构因果模型与三态输入干预的因果分解诊断框架及 33,000+ 题的 CADET 基准，将多模态大语言模型在组合任务中的“固有能力缺陷”与“上游级联错误”剥离，揭示认知任务 54% 的自然错误源于前置依赖且单个关键前置即可恢复 84% 的全前置收益。

**[Which Negatives Matter? Ask Your Text Encoder: Adaptive Similarity Margins for Dense-Caption Retrieval](which_negatives_matter_ask_your_text_encoder_adaptive_similarity_margins_for_den.md)**

:   本文提出 HN-CLIP，利用双编码器自身文本编码器的文本间余弦相似度构造截断梯度的逐负样本自适应间隔，无需额外模块、难负样本挖掘或推理开销，在四大稠密字幕检索基准上超越最强基线 +2.5 至 +4.0 R@1 且训练提速 2.4–5.4 倍。
