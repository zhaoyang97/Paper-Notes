---
title: >-
  ICLR2027 3D重建与渲染论文汇总 · 11篇论文解读
description: >-
  11篇ICLR2027的 3D 重建与渲染方向论文解读，涵盖 3D 高斯渲染、三维重建、人脸/视线等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "3D 重建与渲染"
  - "论文解读"
  - "论文笔记"
  - "3D 高斯渲染"
  - "三维重建"
  - "人脸/视线"
item_list:
  - u: "gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s/"
    t: "Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction"
  - u: "light_field_primitive_for_novel_view_synthesis/"
    t: "Light Field Primitive for Novel View Synthesis"
  - u: "locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning/"
    t: "LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning"
  - u: "rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr/"
    t: "RayCo4D: Ray-Conditioned Continuous Motion Model for Monocular 4D Dynamic Reconstruction"
  - u: "redt_resolution-decoupled_visual_geometry_transformer/"
    t: "ReDT: Resolution-Decoupled Visual Geometry Transformer"
  - u: "revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction/"
    t: "ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction"
  - u: "rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting/"
    t: "RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting"
  - u: "t3lescope_arbitrary-resolution_high-fidelity_generative_surface_reconstruction_f/"
    t: "T3lescope: Arbitrary-Resolution High-Fidelity Generative Surface Reconstruction from Images"
  - u: "usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f/"
    t: "USDCraft: Geometrically Grounded Programmatic Modeling of Articulated 3D Assets for Simulation"
  - u: "vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering/"
    t: "VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering"
  - u: "worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention/"
    t: "WorldRoPE: Probabilistic World-Centric Rotary Embedding for Multi-View Attention"
item_total: 11
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧱 3D 重建与渲染

**🔬 ICLR2027** · **11** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (5)](../../AAAI2027/3d_reconstruction/index.md) · [🧠 NeurIPS2026 (60)](../../NeurIPS2026/3d_reconstruction/index.md) · [🎞️ ECCV2026 (168)](../../ECCV2026/3d_reconstruction/index.md) · [📷 CVPR2026 (221)](../../CVPR2026/3d_reconstruction/index.md) · [🔬 ICLR2026 (77)](../../ICLR2026/3d_reconstruction/index.md) · [🧪 ICML2026 (6)](../../ICML2026/3d_reconstruction/index.md)

🔥 **高频主题：** 3D 高斯渲染 ×3 · 三维重建 ×2 · 人脸/视线 ×2

**[Gaussian Stippling: Efficient Sorting-Free 3D Gaussian Rendering through Hybrid Sampling and Spatiotemporal Reconstruction](gaussian_stippling_efficient_sorting-free_3d_gaussian_rendering_through_hybrid_s.md)**

:   本文提出无需修改已有 3DGS 资产的免排序渲染与重建框架 Gaussian Stippling，通过代价感知的混合随机采样将 1080p 渲染吞吐量提升至标准 3DGS 的 7.2–9.2 倍，再结合轻量级高斯感知时空网络抑制低采样噪声，在 1-spp 下实现 2.3–2.7 倍端到端加速与移动端 73.2 FPS 交互渲染。

**[Light Field Primitive for Novel View Synthesis](light_field_primitive_for_novel_view_synthesis.md)**

:   本文提出光场原语（Light Field Primitives, LFP），用定义在双平面 4D 光线空间中的紧凑可微原语替代传统稠密光场表，在实现与 3DGS 相当的实时渲染与更优标准 NVS 指标的同时，仅靠微调或零修改同一渲染器即可统一支持多尺度抗锯齿、散焦去模糊与重聚焦、鱼眼相机及透明折射物体重建。

**[LoCoSplat: Real-Time Feed-Forward 3D Gaussian Splatting with Minimal 3D Reasoning](locosplat_real-time_feed-forward_3d_gaussian_splatting_with_minimal_3d_reasoning.md)**

:   LoCoSplat 用无参数的双尺度网格局部平均和仅 0.14M 参数的逐点 MLP 替代前馈 3DGS 中沉重的稀疏 3D U-Net，使整个编码器得以作为单个 fp16 CUDA 图以 30.3 FPS 实时运行，在 RealEstate10K、ACID 和 ScanNet 上全面超越 VolSplat，并在 24 视角下取得 +3.3 PSNR 的领先优势。

**[RayCo4D: Ray-Conditioned Continuous Motion Model for Monocular 4D Dynamic Reconstruction](rayco4dray-conditioned_continuous_motion_model_for_monocular_4d_dynamic_reconstr.md)**

:   RayCo4D 将 2D 长程轨迹视为射线约束的视觉观测量而非运动状态本身，通过多对多局部关联约束带 WNOA 过程先验的稀疏连续时间 $\mathrm{SE}(3)$ 位姿-速度节点，并辅以参考帧锚定的逐高斯局部残差，在 DyCheck 与 NVIDIA 上刷新单目 4D 重建的新视角合成、运动对应与中间时刻插值效果。

**[ReDT: Resolution-Decoupled Visual Geometry Transformer](redt_resolution-decoupled_visual_geometry_transformer.md)**

:   ReDT 通过自适应四叉树分块、面积加权基向量投影（DIVA）与隐空间测试时训练（TTT），将视觉几何 Transformer 的内部特征交互与输入分辨率解耦，在 ETH3D 2K 上相对 VGGT-$\Omega$ 实现 16.17 倍加速、34% 峰值显存下降和 33% 倒角距离降低。

**[ReVar3R: Gauge-Aware Perturbation Uncertainty for Feed-Forward 3D Reconstruction](revar3r_gauge-aware_perturbation_uncertainty_for_feed-forward_3d_reconstruction.md)**

:   针对冻结前馈 3D 点云重建模型因输出坐标系存在未观测的 $\mathrm{Sim}(3)$ 规范自由度而导致朴素扰动方差失效的问题，本文推导出随场景尺度增长的闭式规范污染项，并提出免训练的输出侧估计器 ReVar3R，在计算逐点方差前通过鲁棒相似变换将多次扰动预测对齐到同一参考系，在 3 个主流主干和 6 个数据集的 15/18 组设定中降低了 AUSE。

**[RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting](rlsplat_resource-linear_budget_control_for_feed-forward_3d_gaussian_splatting.md)**

:   RLSplat 将预算可控的前馈 3D 高斯泼溅（FF3DGS）从「先密集预测再剪枝」重构为「按预算直接分配并局部精炼」，在全预算区间超越现有方法，并在低预算下实现最高 4.1 倍推理加速与 9.6 倍峰值显存下降。

**[T3lescope: Arbitrary-Resolution High-Fidelity Generative Surface Reconstruction from Images](t3lescope_arbitrary-resolution_high-fidelity_generative_surface_reconstruction_f.md)**

:   T3lescope 通过在推理期将同一个固定分辨率 3D 网格流匹配生成器按「由粗到精」级联复用，并配合与单元解耦的多尺度图像特征库与体素查询注意力，无需逐场景优化即可从多视角带位姿图像重建出任意分辨率、从单物体到城市街区尺度的高保真 3D 表面网格。

**[USDCraft: Geometrically Grounded Programmatic Modeling of Articulated 3D Assets for Simulation](usdcraft_geometrically_grounded_programmatic_modeling_of_articulated_3d_assets_f.md)**

:   USDCraft 将可交互铰接 3D 资产重建表述为基于局部几何证据的程序化建模任务，让预训练 LLM 借助轴向几何文本编码、迭代几何复核与视觉反馈直接编写并修订可编译为 Isaac Sim USD 资产的程序，在 USDCraft-bench 与 Lightwheel 上取得领先的部件与关节恢复精度，并显著缩小 real-to-sim-to-real 机器人操作迁移落差。

**[VolS-GS: Relightable Gaussian Splatting With Volumetric Subsurface Scattering](vols-gs_relightable_gaussian_splatting_with_volumetric_subsurface_scattering.md)**

:   VolS-GS 直接以 3D 高斯云的占据场为计算域构建可微有限体积扩散求解器，首次在 3D 高斯泼溅框架内显式模拟穿过物体内部的次表面光传输，在三个 OLAT 重光照基准上全面刷新 SOTA 并实现 64.5 FPS 实时渲染。

**[WorldRoPE: Probabilistic World-Centric Rotary Embedding for Multi-View Attention](worldrope_probabilistic_world-centric_rotary_embedding_for_multi-view_attention.md)**

:   本文提出 WorldRoPE，在多视角 Transformer 的每一层将图像 patch token 反投影为共享世界坐标系下的体素化高斯混合原语，并在投影至查询视角后对旋转位置编码求闭式期望，在不做特征光栅化或重采样的前提下，在新视角合成（RE10K 上 PSNR 较最强基线提升 0.49 dB）、立体深度估计和前馈 3D 重建上均取得全面领先。
