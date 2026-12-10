---
title: >-
  AAAI2027 图像生成论文汇总 · 9篇论文解读
description: >-
  9篇AAAI2027的图像生成方向论文解读，涵盖文生图、扩散模型、图像编辑等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "图像生成"
  - "论文解读"
  - "论文笔记"
  - "文生图"
  - "扩散模型"
  - "图像编辑"
item_list:
  - u: "agent2figure_evidence-grounded_scientific_figure_generation_via_geometry_compila/"
    t: "Agent2Figure: Evidence-Grounded Scientific Figure Generation via Geometry Compilation to Editable Vectors"
  - u: "beyond_token-level_cross-entropy_fréchet_distributional_post-training_for_autore/"
    t: "Beyond Token-Level Cross-Entropy: Fréchet Distributional Post-Training for Autoregressive Image Generation"
  - u: "calibrate_what_you_ship_post-selection_risk_control_for_verifier-guided_text-to-/"
    t: "Calibrate What You SHIP: Post-Selection Risk Control for Verifier-Guided Text-to-Image Generation"
  - u: "defaultshift_auditing_semantic_default_shift_in_accelerated_text-to-image_models/"
    t: "DefaultShift: Auditing Semantic Default Shift in Accelerated Text-to-Image Models"
  - u: "optimality_diagnostics_for_corrected_diffusion_and_flow_models/"
    t: "Optimality Diagnostics for Corrected Diffusion and Flow Models"
  - u: "reggraft_region-aware_block_reuse_in_diffusion_transformers/"
    t: "RegGraft: Region-Aware Block Reuse in Diffusion Transformers"
  - u: "region-constrained_group_relative_policy_optimization_for_flow-based_image_editi/"
    t: "Region-Constrained Group Relative Policy Optimization for Flow-Based Image Editing"
  - u: "sage_subpopulation-aware_generative_enhancement_for_mitigating_spurious_correlat/"
    t: "SAGE: Subpopulation-Aware Generative Enhancement for Mitigating Spurious Correlations"
  - u: "training-free_hidden-state_refinement_for_flow-matching_image_generators/"
    t: "Training-Free Hidden-State Refinement for Flow-Matching Image Generators"
item_total: 9
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎨 图像生成

**🤖 AAAI2027** · **9** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (56)](../../ECCV2026/image_generation/index.md) · [📷 CVPR2026 (490)](../../CVPR2026/image_generation/index.md) · [🔬 ICLR2026 (352)](../../ICLR2026/image_generation/index.md) · [💬 ACL2026 (5)](../../ACL2026/image_generation/index.md) · [🧪 ICML2026 (141)](../../ICML2026/image_generation/index.md) · [🤖 AAAI2026 (79)](../../AAAI2026/image_generation/index.md)

🔥 **高频主题：** 文生图 ×2 · 扩散模型 ×2

**[Agent2Figure: Evidence-Grounded Scientific Figure Generation via Geometry Compilation to Editable Vectors](agent2figure_evidence-grounded_scientific_figure_generation_via_geometry_compila.md)**

:   Agent2Figure 让语言模型依据论文证据编写无绝对坐标的图形规范，再用几何编译和规范级修订生成可编辑矢量方法图；在 PaperBananaBench 的同评审协议下，总体分为 63.9，对照 PaperBanana 的 57.4。

**[Beyond Token-Level Cross-Entropy: Fréchet Distributional Post-Training for Autoregressive Image Generation](beyond_token-level_cross-entropy_fréchet_distributional_post-training_for_autore.md)**

:   本文把离散图像生成器实际采样的图像用作 Fréchet 分布匹配的训练对象，在 ImageNet-1K 的八组配对配置中平均降低 41.4% 的 FID，且不增加参数或推理轮数。

**[Calibrate What You SHIP: Post-Selection Risk Control for Verifier-Guided Text-to-Image Generation](calibrate_what_you_ship_post-selection_risk_control_for_verifier-guided_text-to-.md)**

:   SHIP 校准文本到图像系统完整搜索后实际交付的图像；在 FLUX.1-dev 的 GenEval2 测试中，固定网格认证点覆盖 37.0% 的提示，交付图像的平均目标损失为 0.101，目标预算为 0.30。

**[DefaultShift: Auditing Semantic Default Shift in Accelerated Text-to-Image Models](defaultshift_auditing_semantic_default_shift_in_accelerated_text-to-image_models.md)**

:   DefaultShift 用同提示的重复采样估计参考模型和少步替代模型的属性分布，发现 14 对模型的校正颜色差异为 0.054–0.303，而离线筛选使三个高漂移方案的人工测得差异相对随机筛选减少 10.3%–35.1%。

**[Optimality Diagnostics for Corrected Diffusion and Flow Models](optimality_diagnostics_for_corrected_diffusion_and_flow_models.md)**

:   本文从已记录轨迹检验扩散与流模型的校正是否以最低代价产生其实际端点分布，并用该诊断在不重训生成器的条件下筛选可行的图像重建校正策略。

**[RegGraft: Region-Aware Block Reuse in Diffusion Transformers](reggraft_region-aware_block_reuse_in_diffusion_transformers.md)**

:   RegGraft 用供体内部的表征相似性挑出连续中段，再以整块复制或张量重叠复制初始化目标扩散 Transformer，使 ImageNet 上 SiT-XL/2 在目标训练 80 轮时的 FID 从 17.97 降至 10.47（不计供体预训练）。

**[Region-Constrained Group Relative Policy Optimization for Flow-Based Image Editing](region-constrained_group_relative_policy_optimization_for_flow-based_image_editi.md)**

:   RC-GRPO-Editing 在流式图像编辑器的后训练中约束组内初始噪声的空间变化，并奖励采样过程中集中于编辑区域的注意力，在不增加推理步骤的情况下，让两个基础编辑器在 CompBench 上同时改善前景编辑和背景保留。

**[SAGE: Subpopulation-Aware Generative Enhancement for Mitigating Spurious Correlations](sage_subpopulation-aware_generative_enhancement_for_mitigating_spurious_correlat.md)**

:   SAGE 从类内视觉聚类中学习扩散生成条件，用同一个生成器补充稀有训练样本并构造均衡的末层重加权集，在不用训练或验证组标签的条件下，将三个图像分类基准的最差组准确率提高到 89.5%、85.7% 和 79.1%。

**[Training-Free Hidden-State Refinement for Flow-Matching Image Generators](training-free_hidden-state_refinement_for_flow-matching_image_generators.md)**

:   本文在冻结的流匹配图像生成器内部按采样进度重算部分 Transformer 层，并可沿重算前后的预测差做循环引导，从而提高所测 RAE 生成器在 GenEval 和 DPG-Bench 上的得分，但收益未稳定迁移到 VAE 生成器或更难的 GenEval2。
