---
title: >-
  NeurIPS2025 3D深度与立体论文汇总 · 5篇论文解读
description: >-
  5篇NeurIPS2025的 3D 深度与立体方向论文解读，涵盖深度估计、扩散模型、自监督学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2025"
  - "3D 深度与立体"
  - "论文解读"
  - "论文笔记"
  - "深度估计"
  - "扩散模型"
  - "自监督学习"
item_list:
  - u: "3d_visual_illusion_depth_estimation/"
    t: "3D Visual Illusion Depth Estimation"
  - u: "dualfocus_depth_from_focus_with_spatio-focal_dual_variational_constraints/"
    t: "DualFocus: Depth from Focus with Spatio-Focal Dual Variational Constraints"
  - u: "jasmine_harnessing_diffusion_prior_for_self-supervised_depth_estimation/"
    t: "Jasmine: Harnessing Diffusion Prior for Self-Supervised Depth Estimation"
  - u: "mvsmamba_multi-view_stereo_with_state_space_model/"
    t: "MVSMamba: Multi-View Stereo with State Space Model"
  - u: "pixel-perfect_depth_with_semantics-prompted_diffusion_transformers/"
    t: "Pixel-Perfect Depth with Semantics-Prompted Diffusion Transformers"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📏 3D 深度与立体

**🧠 NeurIPS2025** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (4)](../../ECCV2026/depth_stereo/index.md) · [📷 CVPR2026 (43)](../../CVPR2026/depth_stereo/index.md) · [🔬 ICLR2026 (10)](../../ICLR2026/depth_stereo/index.md) · [🤖 AAAI2026 (4)](../../AAAI2026/depth_stereo/index.md) · [📹 ICCV2025 (15)](../../ICCV2025/depth_stereo/index.md) · [📷 CVPR2025 (23)](../../CVPR2025/depth_stereo/index.md)

🔥 **高频主题：** 深度估计 ×2 · 扩散模型 ×2

**[3D Visual Illusion Depth Estimation](3d_visual_illusion_depth_estimation.md)**

:   揭示了3D视觉错觉（如墙面彩绘、屏幕重播、镜面反射等）会严重欺骗现有SOTA单目和双目深度估计方法，构建了包含约3k场景/200k图像的大规模数据集，并提出基于VLM常识推理的单目-双目自适应融合框架，在各类错觉场景下达到SOTA。

**[DualFocus: Depth from Focus with Spatio-Focal Dual Variational Constraints](dualfocus_depth_from_focus_with_spatio-focal_dual_variational_constraints.md)**

:   提出 DualFocus，通过空间变分约束（利用焦距相关梯度模式区分深度边缘与纹理伪影）和焦距变分约束（强制单峰单调的对焦概率分布）双重约束，实现从焦距堆栈中鲁棒精确的深度估计。

**[Jasmine: Harnessing Diffusion Prior for Self-Supervised Depth Estimation](jasmine_harnessing_diffusion_prior_for_self-supervised_depth_estimation.md)**

:   首次将Stable Diffusion的视觉先验引入自监督单目深度估计框架，提出Mix-Batch Image Reconstruction（MIR）代理任务保护SD先验不被重投影噪声损坏，并设计Scale-Shift GRU（SSG）桥接SD的尺度-偏移不变性（SSI）与自监督的尺度不变性（SI）深度分布，在KITTI上AbsRel=0.090达到所有SSMDE方法SOTA，且零样本泛化全面超越Marigold、E2E FT、Lotus等有监督SD方法。

**[MVSMamba: Multi-View Stereo with State Space Model](mvsmamba_multi-view_stereo_with_state_space_model.md)**

:   提出MVSMamba，首个基于Mamba架构的多视图立体(MVS)网络，通过参考视角中心的动态扫描策略实现高效的视内和视间全局全方向特征聚合，在DTU和Tanks-and-Temples上以最优效率达到SOTA性能。

**[Pixel-Perfect Depth with Semantics-Prompted Diffusion Transformers](pixel-perfect_depth_with_semantics-prompted_diffusion_transformers.md)**

:   提出Pixel-Perfect Depth——在像素空间（而非潜空间）直接做扩散生成的单目深度估计模型，通过语义提示DiT（SP-DiT）引入视觉基础模型的高层语义表示和级联DiT设计，生成无飞点（flying-pixel-free）的深度图，在五个benchmark上超越所有已发表的生成式模型。
