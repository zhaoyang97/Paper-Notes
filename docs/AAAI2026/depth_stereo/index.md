---
title: >-
  AAAI2026 3D深度与立体论文汇总 · 4篇论文解读
description: >-
  4篇AAAI2026的 3D 深度与立体方向论文解读，涵盖立体匹配、深度估计、域适应等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2026"
  - "3D 深度与立体"
  - "论文解读"
  - "论文笔记"
  - "立体匹配"
  - "深度估计"
  - "域适应"
item_list:
  - u: "geometry_meets_light_leveraging_geometric_priors_for_universal_photometric_stere/"
    t: "Geometry Meets Light: Leveraging Geometric Priors for Universal Photometric Stereo under Limited Multi-Illumination Cues"
  - u: "enhancing_generalization_of_depth_estimation_foundation_model_via_weakly-supervi/"
    t: "Enhancing Generalization of Depth Estimation Foundation Model via Weakly-Supervised Adaptation with Regularization"
  - u: "generalized_geometry_encoding_volume_for_real-time_stereo_matching/"
    t: "Generalized Geometry Encoding Volume for Real-time Stereo Matching"
  - u: "domain_generalized_stereo_matching_with_uncertainty-guided_data_augmentation/"
    t: "Domain Generalized Stereo Matching with Uncertainty-guided Data Augmentation"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📏 3D 深度与立体

**🤖 AAAI2026** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (4)](../../ECCV2026/depth_stereo/index.md) · [📷 CVPR2026 (43)](../../CVPR2026/depth_stereo/index.md) · [🔬 ICLR2026 (10)](../../ICLR2026/depth_stereo/index.md) · [🧠 NeurIPS2025 (5)](../../NeurIPS2025/depth_stereo/index.md) · [📹 ICCV2025 (15)](../../ICCV2025/depth_stereo/index.md) · [📷 CVPR2025 (23)](../../CVPR2025/depth_stereo/index.md)

🔥 **高频主题：** 立体匹配 ×2

**[Geometry Meets Light: Leveraging Geometric Priors for Universal Photometric Stereo under Limited Multi-Illumination Cues](geometry_meets_light_leveraging_geometric_priors_for_universal_photometric_stere.md)**

:   提出 GeoUniPS，首次将大规模3D重建模型（VGGT）的几何先验引入通用光度立体网络，通过光照-几何双分支编码器，在多光照线索不足时利用几何先验补偿，同时引入透视投影训练数据集 PS-Perp 弥合正交投影假设与真实场景的差距。

**[Enhancing Generalization of Depth Estimation Foundation Model via Weakly-Supervised Adaptation with Regularization](enhancing_generalization_of_depth_estimation_foundation_model_via_weakly-supervi.md)**

:   提出 WeSTAR 框架，通过语义感知的分层归一化自训练 + 稀疏成对序数弱监督 + LoRA 权重正则化三者协同，以参数高效的方式提升深度估计基础模型（Depth Anything V2）在未见域和损坏数据上的泛化能力，在多个 OOD 基准上达到 SOTA。

**[Generalized Geometry Encoding Volume for Real-time Stereo Matching](generalized_geometry_encoding_volume_for_real-time_stereo_matching.md)**

:   提出 GGEV，将单目深度基础模型（Depth Anything V2）的深度先验以轻量方式融入代价聚合过程，通过深度感知动态代价聚合（DDCA）自适应增强不同视差假设的匹配关系，在实时速度下实现强泛化能力。

**[Domain Generalized Stereo Matching with Uncertainty-guided Data Augmentation](domain_generalized_stereo_matching_with_uncertainty-guided_data_augmentation.md)**

:   提出 UgDA-Stereo，通过对 RGB 图像逐通道均值和标准差施加基于批次统计量的高斯不确定性扰动来模拟多种未知域的视觉风格，并结合特征一致性约束，以即插即用方式显著提升立体匹配模型的跨域泛化能力。
