---
title: >-
  NeurIPS2026 重建与渲染论文汇总 · 10篇论文解读
description: >-
  10篇NeurIPS2026的重建与渲染方向论文解读，涵盖三维重建、压缩/编码、动态场景、3D 高斯渲染等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "重建与渲染"
  - "论文解读"
  - "论文笔记"
  - "三维重建"
  - "压缩/编码"
  - "动态场景"
  - "3D 高斯渲染"
item_list:
  - u: "déjà_view_looping_transformers_for_multi-view_3d_reconstruction/"
    t: "Déjà View: Looping Transformers for Multi-View 3D Reconstruction"
  - u: "point4d_long-range_4d_motion_reconstruction/"
    t: "Point4D: Long-Range 4D Motion Reconstruction"
  - u: "horizon-stream_long-horizon_attention_for_streaming_3d_reconstruction/"
    t: "Horizon-Stream: Long-Horizon Attention for Streaming 3D Reconstruction"
  - u: "genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction/"
    t: "GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction"
  - u: "r3_3d_reconstruction_via_relative_regression/"
    t: "$R^3$: 3D Reconstruction via Relative Regression"
  - u: "no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_/"
    t: "No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos"
  - u: "regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr/"
    t: "RegimeVGGT: Layer-Wise Spatially Preserving Redundancy Removal for Visual Geometry Grounded Transformer"
  - u: "monophysics_estimating_geometry_appearance_and_physical_parameters_from_mon/"
    t: "MonoPhysics: Estimating Geometry, Appearance, and Physical Parameters from Monocular Videos"
  - u: "ghost_geometry-hierarchical_online_streaming_token_eviction_for_efficient_3d_rec/"
    t: "GHOST: Geometry-Hierarchical Online Streaming Token Eviction for Efficient 3D Reconstruction"
  - u: "turbovggt_fast_visual_geometry_reconstruction_with_adaptive_alternating_attentio/"
    t: "TurboVGGT: Fast Visual Geometry Reconstruction with Adaptive Alternating Attention"
item_total: 10
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧱 重建与渲染

**🧠 NeurIPS2026** · **10** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (11)](../../ICLR2027/3d_reconstruction/index.md) · [🤖 AAAI2027 (5)](../../AAAI2027/3d_reconstruction/index.md) · [🎞️ ECCV2026 (23)](../../ECCV2026/3d_reconstruction/index.md) · [📷 CVPR2026 (221)](../../CVPR2026/3d_reconstruction/index.md) · [🔬 ICLR2026 (77)](../../ICLR2026/3d_reconstruction/index.md) · [🧪 ICML2026 (6)](../../ICML2026/3d_reconstruction/index.md)

🔥 **高频主题：** 三维重建 ×4 · 压缩/编码 ×2

**[Déjà View: Looping Transformers for Multi-View 3D Reconstruction](déjà_view_looping_transformers_for_multi-view_3d_reconstruction.md)**

:   提出显式循环多视角三维重建架构 DéjàView，仅使用单一共享 Transformer 块循环迭代精炼多视角特征，参数量仅 117M，支持按需选择推理步数，并在五个基准的平均 IR 与 AUC@30 上超过所列大型模型。

**[Point4D: Long-Range 4D Motion Reconstruction](point4d_long-range_4d_motion_reconstruction.md)**

:   提出基于三维坐标查询的前馈式长视频 4D 运动重建模型 Point4D，将运动轨迹预测与像平面可见性解耦，通过在视窗重叠区直接重查询三维端点实现免重投影自回归串接，在论文的三个长视频基准上均取得最高存活率。

**[Horizon-Stream: Long-Horizon Attention for Streaming 3D Reconstruction](horizon-stream_long-horizon_attention_for_streaming_3d_reconstruction.md)**

:   针对流式 3D 重建中因历史信息同质化衰减引发的长序列漂移与崩溃问题，HorizonStream 将几何传播形式化为证据影响核并做时空解耦，通过可学习通道级衰减率的几何线性注意力维持有界循环状态，仅用 48 帧片段训练即稳定外推至万帧序列。

**[GenRecon: Bridging Generative Priors for Multi-View 3D Scene Reconstruction](genrecon_bridging_generative_priors_for_multi-view_3d_scene_reconstruction.md)**

:   将多视角三维场景重建构建为基于重叠空间分块的条件 3D 生成任务，通过基于投影的空域锚定与置换不变融合机制将 Trellis.2 物体级生成先验提升至场景级，直接输出带 PBR 材质的高保真连续网格。

**[$R^3$: 3D Reconstruction via Relative Regression](r3_3d_reconstruction_via_relative_regression.md)**

:   $R^3$ 将前馈三维重建重塑为两两相对位姿回归与全局聚合框架，利用轻量级 MLP 预测解耦的旋转与平移置信度，以统一原语驱动损失加权、流式轨迹聚合及有界关键帧库管理，在保持 372M 紧凑参数的同时支持无界长流式与离线全上下文重建。

**[No Pose, No Problem in 4D: Feed-Forward Dynamic Gaussians from Unposed Multi-View Videos](no_pose_no_problem_in_4d_feed-forward_dynamic_gaussians_from_unposed_multi-view_.md)**

:   针对无已知相机位姿、多视角动态视频的 4D 重建空白，NoPo4D 首次提出完全前馈的 4D 高斯泼溅架构，通过将高斯运动解耦为图像平面位移与深度变化并利用光流监督，实现了秒级高质量动态新视角合成。

**[RegimeVGGT: Layer-Wise Spatially Preserving Redundancy Removal for Visual Geometry Grounded Transformer](regimevggt_layer-wise_spatially_preserving_redundancy_removal_for_visual_geometr.md)**

:   针对视觉几何Transformer（VGGT）二次方跨帧注意力开销巨大且层间异质性显著的问题，本文通过谱分析与因果干预揭示浅层无结构、中层驱动几何对齐、深层冗余但支配位姿的三阶段规律，提出了双轴U形免训练加速方案（显著性引导分段合并与选择性保护K/V下采样），在保持密集重建精度的同时实现高达6.7倍的端到端推理加速。

**[MonoPhysics: Estimating Geometry, Appearance, and Physical Parameters from Monocular Videos](monophysics_estimating_geometry_appearance_and_physical_parameters_from_mon.md)**

:   针对单目视频中缺失多视角几何约束导致尺度模糊、几何欠准与物理解耦失效的难题，MonoPhysics 结合可微 MPM 仿真与 3D 高斯溅射，提出全局尺度重参数化、物态感知几何精化与可微位置图三大视觉-物理桥梁，实现单目动刚/弹塑性物体几何、外观与物理参数的联合优化与高精度未来预测。

**[GHOST: Geometry-Hierarchical Online Streaming Token Eviction for Efficient 3D Reconstruction](ghost_geometry-hierarchical_online_streaming_token_eviction_for_efficient_3d_rec.md)**

:   针对长序列单目流式3D重建中KV Cache线性膨胀的显存瓶颈，GHOST提出一种无需训练的几何层级Token驱逐框架，利用模型自身的位姿、深度与点图置信度进行双尺度动态淘汰，结合特殊标记特权保护与余弦相似度层间预算分配，在显存削减近半的同时实现1.75倍推理加速且重建精度无损。

**[TurboVGGT: Fast Visual Geometry Reconstruction with Adaptive Alternating Attention](turbovggt_fast_visual_geometry_reconstruction_with_adaptive_alternating_attentio.md)**

:   针对前馈视觉几何Transformer在多视角3D重建中全局注意力计算复杂度随Token数二次方爆炸的问题，TurboVGGT提出自适应交替注意力机制，动态按层与按帧分配稀疏度预算，并通过生成压缩代表性Token进行跨视角全局交互，在保持或超越基线重建精度的同时实现高达18×推理加速与更低显存占用。
