---
title: >-
  NeurIPS2026 3D表示与场景理解论文汇总 · 2篇论文解读
description: >-
  2篇NeurIPS2026的 3D 表示与场景理解方向论文解读，涵盖点云、扩散模型等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "3D 表示与场景理解"
  - "论文解读"
  - "论文笔记"
  - "点云"
  - "扩散模型"
item_list:
  - u: "instruct-particulate_scaling_feed-forward_3d_object_articulation_with_kinematic_/"
    t: "Instruct-Particulate: Scaling Feed-Forward 3D Object Articulation with Kinematic Control"
  - u: "diffusion_masked_pretraining_for_dynamic_point_cloud/"
    t: "Diffusion Masked Pretraining for Dynamic Point Cloud"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🗺️ 3D 表示与场景理解

**🧠 NeurIPS2026** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (3)](../../ICLR2027/3d_understanding/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/3d_understanding/index.md) · [🎞️ ECCV2026 (6)](../../ECCV2026/3d_understanding/index.md) · [📷 CVPR2026 (101)](../../CVPR2026/3d_understanding/index.md) · [🔬 ICLR2026 (21)](../../ICLR2026/3d_understanding/index.md) · [🧪 ICML2026 (4)](../../ICML2026/3d_understanding/index.md)

**[Instruct-Particulate: Scaling Feed-Forward 3D Object Articulation with Kinematic Control](instruct-particulate_scaling_feed-forward_3d_object_articulation_with_kinematic_.md)**

:   针对三维铰接物体标注数据匮乏及部件粒度歧义难题，提出 Instruct-Particulate 模型，通过引入包含文本、点提示及拓扑树的运动学规范指令实现前向部件分割与关节参数估计，并在构建的超 15 万异构三维数据集上完成大规模训练。

**[Diffusion Masked Pretraining for Dynamic Point Cloud](diffusion_masked_pretraining_for_dynamic_point_cloud.md)**

:   针对动态点云自监督预训练中时空管中心位置泄漏及确定性运动回归导致的均值坍缩问题，提出扩散掩码预训练框架（DiMP），通过对掩码管中心进行扩散去噪阻断位置作弊，并引入分层时间步 DDPM 建模多模态帧间位移分布，在 4D 动作分割与点级语义分割上取得显著突破。
