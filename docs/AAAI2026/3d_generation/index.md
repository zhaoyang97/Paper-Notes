---
title: >-
  AAAI2026 3D生成与编辑论文汇总 · 8篇论文解读
description: >-
  8篇AAAI2026的 3D 生成与编辑方向论文解读，涵盖点云、3D 高斯渲染、形状补全等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2026"
  - "3D 生成与编辑"
  - "论文解读"
  - "论文笔记"
  - "点云"
  - "3D 高斯渲染"
  - "形状补全"
item_list:
  - u: "nurbgen_high-fidelity_text-to-cad_generation_through_llm-driven_nurbs_modeling/"
    t: "NURBGen: High-Fidelity Text-to-CAD Generation through LLM-Driven NURBS Modeling"
  - u: "4dstr_advancing_generative_4d_gaussians_with_spatial-tempora/"
    t: "4DSTR: Advancing Generative 4D Gaussians with Spatial-Temporal Rectification for High-Quality and Consistent 4D Generation"
  - u: "learning_conjugate_direction_fields_for_planar_quadrilateral_mesh_generation/"
    t: "Learning Conjugate Direction Fields for Planar Quadrilateral Mesh Generation"
  - u: "anchords_anchoring_dynamic_sources_for_semantically_consiste/"
    t: "AnchorDS: Anchoring Dynamic Sources for Semantically Consistent Text-to-3D Generation"
  - u: "dapointmamba_domain_adaptive_point_mamba_for_point_cloud_completion/"
    t: "DAPointMamba: Domain Adaptive Point Mamba for Point Cloud Completion"
  - u: "debiasing_diffusion_priors_via_3d_attention_for_consistent_gaussian_splatting/"
    t: "Debiasing Diffusion Priors via 3D Attention for Consistent Gaussian Splatting"
  - u: "class-partitioned_vq-vae_and_latent_flow_matching_for_point_cloud_scene_generati/"
    t: "Class-Partitioned VQ-VAE and Latent Flow Matching for Point Cloud Scene Generation"
  - u: "dance_density-agnostic_and_class-aware_network_for_point_cloud_completion/"
    t: "DANCE: Density-Agnostic and Class-Aware Network for Point Cloud Completion"
item_total: 8
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🪄 3D 生成与编辑

**🤖 AAAI2026** · **8** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/3d_generation/index.md) · [🤖 AAAI2027 (2)](../../AAAI2027/3d_generation/index.md) · [🧠 NeurIPS2026 (3)](../../NeurIPS2026/3d_generation/index.md) · [🎞️ ECCV2026 (9)](../../ECCV2026/3d_generation/index.md) · [📷 CVPR2026 (93)](../../CVPR2026/3d_generation/index.md) · [🔬 ICLR2026 (23)](../../ICLR2026/3d_generation/index.md)

🔥 **高频主题：** 点云 ×3 · 3D 高斯渲染 ×2 · 形状补全 ×2

**[NURBGen: High-Fidelity Text-to-CAD Generation through LLM-Driven NURBS Modeling](nurbgen_high-fidelity_text-to-cad_generation_through_llm-driven_nurbs_modeling.md)**

:   首次提出基于NURBS表面表示的文本到CAD生成框架NURBGen，通过微调LLM将自然语言描述转换为结构化的NURBS参数JSON，并引入混合表示（untrimmed NURBS + 解析原语）和大规模partABC数据集，在几何保真度和尺寸精度上显著超越现有方法。

**[4DSTR: Advancing Generative 4D Gaussians with Spatial-Temporal Rectification for High-Quality and Consistent 4D Generation](4dstr_advancing_generative_4d_gaussians_with_spatial-tempora.md)**

:   提出4DSTR框架，通过基于Mamba的时序关联校正（修正高斯点的尺度和旋转）以及逐帧自适应稠密化与裁剪策略，显著提升4D高斯生成的时空一致性和对快速时序变化的适应能力。

**[Learning Conjugate Direction Fields for Planar Quadrilateral Mesh Generation](learning_conjugate_direction_fields_for_planar_quadrilateral_mesh_generation.md)**

:   提出一种基于DGCNN的数据驱动方法高效生成共轭方向场（CDF），避免了传统非线性优化的高计算开销，支持用户笔画引导的可控CDF生成，将CDF生成速度提升了1-2个数量级，同时配套发布了包含50000+自由曲面的大规模数据集。

**[AnchorDS: Anchoring Dynamic Sources for Semantically Consistent Text-to-3D Generation](anchords_anchoring_dynamic_sources_for_semantically_consiste.md)**

:   揭示 SDS 中源分布是动态演化而非静态的关键问题，提出 AnchorDS，通过将当前渲染图像作为图像条件输入双条件扩散模型来锚定源分布，解决了 SDS 的语义过度平滑和多视角不一致问题，在 T3Bench 上全面超越 SDS/VSD/SDS-Bridge。

**[DAPointMamba: Domain Adaptive Point Mamba for Point Cloud Completion](dapointmamba_domain_adaptive_point_mamba_for_point_cloud_completion.md)**

:   首次将 Mamba（SSM）引入无监督域自适应点云补全（UDA PCC），提出 DAPointMamba 框架，通过跨域 Patch 级扫描、空间 SSM 对齐和通道 SSM 对齐三个模块，在保持线性复杂度和全局感受野的同时实现了跨域高质量点云补全。

**[Debiasing Diffusion Priors via 3D Attention for Consistent Gaussian Splatting](debiasing_diffusion_priors_via_3d_attention_for_consistent_gaussian_splatting.md)**

:   提出 TD-Attn 框架，通过 3D 感知注意力引导（3D-AAG）和层级注意力调制（HAM）两个模块，解决 T2I 扩散模型中先验视角偏差导致的 3D 生成/编辑多视图不一致问题（Janus problem），可作为通用插件集成到现有 3DGS 框架。

**[Class-Partitioned VQ-VAE and Latent Flow Matching for Point Cloud Scene Generation](class-partitioned_vq-vae_and_latent_flow_matching_for_point_cloud_scene_generati.md)**

:   提出类别分区的 VQ-VAE（CPVQ-VAE）和潜空间流匹配模型（LFMM），实现了首个无需外部数据库检索的纯点云场景生成方法，在复杂客厅场景上将 Chamfer 距离降低了 70.4%。

**[DANCE: Density-Agnostic and Class-Aware Network for Point Cloud Completion](dance_density-agnostic_and_class-aware_network_for_point_cloud_completion.md)**

:   提出 DANCE 框架，通过基于射线的候选点采样和 opacity 预测机制实现密度无关的点云补全，并引入分类头提供语义先验，在 PCN 和 MVP 基准上取得 SOTA。
