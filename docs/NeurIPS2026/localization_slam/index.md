---
title: >-
  NeurIPS2026 3D定位与SLAM论文汇总 · 1篇论文解读
description: >-
  1篇NeurIPS2026的 3D 定位与 SLAM 方向论文解读，收录 MoSE3等。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "3D 定位与 SLAM"
  - "论文解读"
  - "论文笔记"
item_list:
  - u: "mose3_learning_world_space_se3_at_every_pixel/"
    t: "MoSE3: Learning World-Space SE(3) at Every Pixel"
item_total: 1
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧭 3D 定位与 SLAM

**🧠 NeurIPS2026** · **1** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/localization_slam/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/localization_slam/index.md) · [🎞️ ECCV2026 (10)](../../ECCV2026/localization_slam/index.md) · [📷 CVPR2026 (100)](../../CVPR2026/localization_slam/index.md) · [🔬 ICLR2026 (12)](../../ICLR2026/localization_slam/index.md) · [🧪 ICML2026 (2)](../../ICML2026/localization_slam/index.md)

**[MoSE3: Learning World-Space SE(3) at Every Pixel](mose3_learning_world_space_se3_at_every_pixel.md)**

:   本文提出了首个从单目RGB视频以纯前向方式预测像素级世界坐标系6-DoF刚体变换的MoSE3模型，通过将SE(3)分解为稠密3D轨迹与刚体嵌入并采用可微加权Horn拟合闭式求解，在大规模合成铰接数据集Art-Kubric上联合训练，在刚体与铰接场景中均取得了SOTA的SE(3)姿态恢复与3D点追踪性能。
