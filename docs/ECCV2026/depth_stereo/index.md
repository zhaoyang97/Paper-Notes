---
title: >-
  ECCV2026 3D深度与立体论文汇总 · 4篇论文解读
description: >-
  4篇ECCV2026的 3D 深度与立体方向论文解读，涵盖深度估计、遥感、少样本学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ECCV2026"
  - "3D 深度与立体"
  - "论文解读"
  - "论文笔记"
  - "深度估计"
  - "遥感"
  - "少样本学习"
item_list:
  - u: "aerialmetric_benchmarking_and_adapting_uav_monocular_metric_depth_estimation_in_/"
    t: "AerialMetric: Benchmarking and Adapting UAV Monocular Metric Depth Estimation in the Real World"
  - u: "gaussian_belief_propagation_network_for_depth_completion/"
    t: "Gaussian Belief Propagation Network for Depth Completion"
  - u: "reper-360_releasing_perspective_priors_for_360circ_depth_estimation_via_self-mod/"
    t: "RePer-360: Releasing Perspective Priors for 360$^\\circ$ Depth Estimation via Self-Modulation"
  - u: "zero-shot_depth_from_defocus/"
    t: "Zero-Shot Depth from Defocus: 从对焦堆栈零样本估计度量深度"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📏 3D 深度与立体

**🎞️ ECCV2026** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [📷 CVPR2026 (43)](../../CVPR2026/depth_stereo/index.md) · [🔬 ICLR2026 (10)](../../ICLR2026/depth_stereo/index.md) · [🤖 AAAI2026 (4)](../../AAAI2026/depth_stereo/index.md) · [🧠 NeurIPS2025 (5)](../../NeurIPS2025/depth_stereo/index.md) · [📹 ICCV2025 (15)](../../ICCV2025/depth_stereo/index.md) · [📷 CVPR2025 (23)](../../CVPR2025/depth_stereo/index.md)

🔥 **高频主题：** 深度估计 ×2

**[AerialMetric: Benchmarking and Adapting UAV Monocular Metric Depth Estimation in the Real World](aerialmetric_benchmarking_and_adapting_uav_monocular_metric_depth_estimation_in_.md)**

:   本文构建了包含四个互补子集的大规模无人机航拍单目度量深度基准 AerialMetric（52K 真实 + 16K 合成图像-深度对），系统性揭示了现有 SOTA 模型在空域视角下 δ1 接近 0 的严重域差距，并通过 LoRA 参数高效微调 MoGe2 在几乎不损失地面泛化能力的前提下将空域 δ1 提升至 84% 以上。

**[Gaussian Belief Propagation Network for Depth Completion](gaussian_belief_propagation_network_for_depth_completion.md)**

:   GBPN 把深度补全重新表述为「在一张由网络动态构建的马尔可夫随机场上做高斯置信传播」——网络不直接回归深度，而是学出 MRF 的势函数、边权和非局部边结构，再用可微的高斯 BP 迭代推理出稠密深度分布（均值当深度、精度当置信度），在 NYUv2 / KITTI 上达到 SOTA，尤其在极稀疏输入下鲁棒性远超纯回归网络。

**[RePer-360: Releasing Perspective Priors for 360$^\circ$ Depth Estimation via Self-Modulation](reper-360_releasing_perspective_priors_for_360circ_depth_estimation_via_self-mod.md)**

:   RePer-360 提出一种基于归一化调制的自条件框架，在不覆盖预训练透视先验的前提下，利用互补投影（CP 与 ERP）的特征作为几何对齐的引导信号来调制深度基础模型，从而以极少量全景数据（约 1%）实现 SOTA 的全景深度估计。

**[Zero-Shot Depth from Defocus: 从对焦堆栈零样本估计度量深度](zero-shot_depth_from_defocus.md)**

:   本文提出 FOSSA，一个基于 Transformer 的零样本对焦深度估计网络，通过新颖的堆栈注意力层高效聚合焦点堆栈中的散焦线索，并在大规模合成数据上训练后实现了跨数据集、跨场景的强零样本泛化；同时发布了 ZEDD——一个包含 100 个场景、4K 分辨率、LiDAR 真值的高质量对焦深度实测基准。
