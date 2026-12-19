---
title: >-
  ICLR2027 自动驾驶论文汇总 · 4篇论文解读
description: >-
  4篇ICLR2027的自动驾驶方向论文解读，涵盖自动驾驶、压缩/编码等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "自动驾驶"
  - "论文解读"
  - "论文笔记"
  - "压缩/编码"
item_list:
  - u: "drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving/"
    t: "Drive3R: Block-wise Streaming Geometric Foundation Models for Autonomous Driving"
  - u: "geowam_visual_geometry_world_action_models_for_autonomous_driving/"
    t: "GeoWAM: Visual Geometry World Action Models for Autonomous Driving"
  - u: "grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence/"
    t: "Grounding What Shapes the Plan: Rethinking Groundedness for Physical Intelligence in Autonomous Driving"
  - u: "maplightning_online_vectorized_hd_map_construction_with_1d_map_tokens/"
    t: "MapLightning: Online Vectorized HD Map Construction with 1D Map Tokens"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🚗 自动驾驶

**🔬 ICLR2027** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (3)](../../AAAI2027/autonomous_driving/index.md) · [🧠 NeurIPS2026 (60)](../../NeurIPS2026/autonomous_driving/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/autonomous_driving/index.md) · [🎞️ ECCV2026 (162)](../../ECCV2026/autonomous_driving/index.md) · [📷 CVPR2026 (176)](../../CVPR2026/autonomous_driving/index.md) · [🔬 ICLR2026 (54)](../../ICLR2026/autonomous_driving/index.md)

🔥 **高频主题：** 自动驾驶 ×3

**[Drive3R: Block-wise Streaming Geometric Foundation Models for Autonomous Driving](drive3r_block-wise_streaming_geometric_foundation_models_for_autonomous_driving.md)**

:   Drive3R 提出一种面向长时程自动驾驶视频流的块级流式几何基础模型，通过块内双向、块间 KV 缓存因果注意力与置信度感知的动态 $\mathrm{SE}(3)$ 重锚定机制，在保持在线流式可扩展性的同时显著抑制尺度漂移与轨迹断裂，在 nuScenes、Waymo 与 KITTI 上全面超越离线、逐帧流式与分块对齐基线。

**[GeoWAM: Visual Geometry World Action Models for Autonomous Driving](geowam_visual_geometry_world_action_models_for_autonomous_driving.md)**

:   GeoWAM 将自动驾驶世界动作模型的状态空间从像素迁移到显式 3D 度量点云，通过大规模无轨迹标注的未来几何预训练学习时空动态，并以类逆动力学方式将预测的未来几何接入轨迹规划头，在 navhard（39.6 EPDMS）与 nuScenes 零样本规划（0.12% 碰撞率）上全面超越视频与占栅格基线。

**[Grounding What Shapes the Plan: Rethinking Groundedness for Physical Intelligence in Autonomous Driving](grounding_what_shapes_the_plan_rethinking_groundedness_for_physical_intelligence.md)**

:   本文提出面向物理智能自动驾驶的接地规划框架 GroundAct，通过 Token-as-Reference 接口将离散推理中提及的关键交通参与者直接绑定到模型内部可寻址的连续实体状态，并在流匹配规划阶段仅依据被引用实体的预测物理交互对轨迹速度场做选择性残差修正，使 3.9B 模型在开环与闭环基准上整体可匹敌并在多项指标上超越 34B 规模的 Alpamayo 2 Super。

**[MapLightning: Online Vectorized HD Map Construction with 1D Map Tokens](maplightning_online_vectorized_hd_map_construction_with_1d_map_tokens.md)**

:   MapLightning 用一组紧凑的可学习 1D 地图 Token 替代传统稠密 2D BEV 网格，通过自注意力映射器联合聚合多视角时序图像特征并在解码器中启用全交叉注意力，在不依赖相机内外参和深度估计的前提下，于 nuScenes 和 Argoverse 2 上同时实现了更优精度、1.73 倍实时推理加速和 53% 显存下降。
