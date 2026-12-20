---
title: >-
  AAAI2027 3D重建与渲染论文汇总 · 5篇论文解读
description: >-
  5篇AAAI2027的 3D 重建与渲染方向论文解读，涵盖 3D 高斯渲染、三维重建、多模态、对抗鲁棒等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "3D 重建与渲染"
  - "论文解读"
  - "论文笔记"
  - "3D 高斯渲染"
  - "三维重建"
  - "多模态"
  - "对抗鲁棒"
item_list:
  - u: "from_unified_scene_tokens_to_adaptive_gaussians_for_compact_3d_reconstruction_an/"
    t: "From Unified Scene Tokens to Adaptive Gaussians for Compact 3D Reconstruction and Understanding"
  - u: "frugal-gs_democratizing_large-scale_3dgs_training_via_locality-diversity_aware_i/"
    t: "Frugal-GS: Democratizing Large-Scale 3DGS Training via Locality-Diversity Aware Image Reordering and Attribute-wise Sparse Adam"
  - u: "gaussflaw_fine-grained_perceptual_diagnosis_for_3d_gaussian_splatting/"
    t: "GaussFlaw: Fine-Grained Perceptual Diagnosis for 3D Gaussian Splatting"
  - u: "physically_based_neural_inverse_rendering_for_reflectance-aware_non-line-of-sigh/"
    t: "Physically Based Neural Inverse Rendering for Reflectance-Aware Non-Line-of-Sight Reconstruction"
  - u: "robust3r_feed-forward_3d_reconstruction_from_unreliable_multimodal_data/"
    t: "Robust3R: Feed-Forward 3D Reconstruction from Unreliable Multimodal Data"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧱 3D 重建与渲染

**🤖 AAAI2027** · **5** 篇论文解读

🔥 **高频主题：** 3D 高斯渲染 ×3 · 三维重建 ×2

**[From Unified Scene Tokens to Adaptive Gaussians for Compact 3D Reconstruction and Understanding](from_unified_scene_tokens_to_adaptive_gaussians_for_compact_3d_reconstruction_an.md)**

:   USTAG 从无相机参数的多视角 RGB 图像重建可渲染场景，先合并冗余场景词元、再按局部复杂度分配高斯，在 ScanNet 上用约 9K 高斯获得 27.32 dB 的新视角 PSNR 和 67.38 的语义 mIoU。

**[Frugal-GS: Democratizing Large-Scale 3DGS Training via Locality-Diversity Aware Image Reordering and Attribute-wise Sparse Adam](frugal-gs_democratizing_large-scale_3dgs_training_via_locality-diversity_aware_i.md)**

:   Frugal-GS 用兼顾缓存复用与视角差异的图像重排，以及只对部分属性启用稀疏更新的 Adam，加速单 GPU 大场景 3D 高斯泼溅（3DGS）训练：六场景吞吐几何平均相对 CLM 为 1.57 倍、相对 GS-Scale 为 1.26 倍，整体渲染质量相近。

**[GaussFlaw: Fine-Grained Perceptual Diagnosis for 3D Gaussian Splatting](gaussflaw_fine-grained_perceptual_diagnosis_for_3d_gaussian_splatting.md)**

:   GaussFlaw 用像素级伪影标注训练融合 RGB 与深度线索的 GeoCritic，定位并区分八种 3DGS 渲染缺陷（AUC-J 为 0.9507、Acc@1 为 80.08%），再把诊断用于局部高斯修正。

**[Physically Based Neural Inverse Rendering for Reflectance-Aware Non-Line-of-Sight Reconstruction](physically_based_neural_inverse_rendering_for_reflectance-aware_non-line-of-sigh.md)**

:   论文以固定的实验室几何估计为基础，从间接光的瞬态响应拟合反射属性；在合成场景中，虚拟波域版本提高了结构相似度和瞬态重叠，但峰值信噪比不是最高。

**[Robust3R: Feed-Forward 3D Reconstruction from Unreliable Multimodal Data](robust3r_feed-forward_3d_reconstruction_from_unreliable_multimodal_data.md)**

:   Robust3R 用深度接替缺失的 RGB，并让当前观测和递归场景状态共同修正几何先验；在 NeuralRGBD 的联合强扰动下，其 Chamfer 距离仅比干净条件退化 6%。
