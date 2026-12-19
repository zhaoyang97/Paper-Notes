---
title: >-
  ECCV2026 3D生成与编辑论文汇总 · 9篇论文解读
description: >-
  9篇ECCV2026的 3D 生成与编辑方向论文解读，涵盖 3D 高斯渲染、风格迁移、Text-to-3D等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ECCV2026"
  - "3D 生成与编辑"
  - "论文解读"
  - "论文笔记"
  - "3D 高斯渲染"
  - "风格迁移"
  - "Text-to-3D"
item_list:
  - u: "gaussiangpt_towards_autoregressive_3d_gaussian_scene_generation/"
    t: "GaussianGPT: Towards Autoregressive 3D Gaussian Scene Generation"
  - u: "ac3s_adaptive_conditioning_for_3d-aware_synthetic_data_generation/"
    t: "AC3S: Adaptive Conditioning for 3D-Aware Synthetic Data Generation"
  - u: "capacity-controlled_multi-view_stylization_of_3d_gaussian_splatting/"
    t: "Capacity-Controlled Multi-View Stylization of 3D Gaussian Splatting"
  - u: "gena3d_generative_amodal_3d_modeling_by_bridging_2d_priors_and_3d_coherence/"
    t: "GENA3D: Generative Amodal 3D Modeling by Bridging 2D Priors and 3D Coherence"
  - u: "geometry-aware_style_transfer_in_3d_gaussian_splatting/"
    t: "Geometry-Aware Style Transfer in 3D Gaussian Splatting"
  - u: "interact3d_compositional_3d_generation_of_interactive_objects/"
    t: "Interact3D: Compositional 3D Generation of Interactive Objects"
  - u: "janusmesh_fast_and_zero-shot_3d_visual_illusion_generation_via_cross-space_denoi/"
    t: "JanusMesh: Fast and Zero-Shot 3D Visual Illusion Generation via Cross-Space Denoising"
  - u: "shellmaker_language-guided_exterior_completion_under_structural_constraints/"
    t: "ShellMaker: Language-Guided Exterior Completion under Structural Constraints"
  - u: "sk-adapter_skeleton-based_structural_control_for_native_3d_generation/"
    t: "SK-Adapter: Skeleton-Based Structural Control for Native 3D Generation"
item_total: 9
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🪄 3D 生成与编辑

**🎞️ ECCV2026** · **9** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/3d_generation/index.md) · [🤖 AAAI2027 (2)](../../AAAI2027/3d_generation/index.md) · [🧠 NeurIPS2026 (3)](../../NeurIPS2026/3d_generation/index.md) · [📷 CVPR2026 (93)](../../CVPR2026/3d_generation/index.md) · [🔬 ICLR2026 (23)](../../ICLR2026/3d_generation/index.md) · [🧪 ICML2026 (5)](../../ICML2026/3d_generation/index.md)

🔥 **高频主题：** 3D 高斯渲染 ×2 · 风格迁移 ×2 · Text-to-3D ×2

**[GaussianGPT: Towards Autoregressive 3D Gaussian Scene Generation](gaussiangpt_towards_autoregressive_3d_gaussian_scene_generation.md)**

:   GaussianGPT 将 3D 高斯场景压缩为离散 token 序列，用带 3D 旋转位置编码的因果 Transformer 做逐 token 自回归预测，首次在 3D 高斯场景生成上实现纯自回归范式，在形状合成和场景生成上达到或超越扩散模型 SOTA，并天然支持场景补全和外扩。

**[AC3S: Adaptive Conditioning for 3D-Aware Synthetic Data Generation](ac3s_adaptive_conditioning_for_3d-aware_synthetic_data_generation.md)**

:   本文提出AC3S，通过自适应视觉提示调制器动态衰减ControlNet的条件注入强度，并辅以多智能体VLM系统生成与几何结构一致的文本提示，在保持3D姿态精确对齐的前提下大幅提升合成图像的逼真度和多样性，FID相较基线3D-DST降低15.95点，下游分类和姿态估计任务均取得显著提升。

**[Capacity-Controlled Multi-View Stylization of 3D Gaussian Splatting](capacity-controlled_multi-view_stylization_of_3d_gaussian_splatting.md)**

:   本文提出基于容量控制最优传输的3D高斯泼溅多视角风格化框架：用半平衡最优传输替代贪心最近邻匹配，通过列容量约束抑制many-to-one问题，同时引入跨视角匹配引导保证相邻视角的风格一致性，辅以几何正则化增强重建质量，在风格质量、内容保真和多视角一致性上全面超越现有方法。

**[GENA3D: Generative Amodal 3D Modeling by Bridging 2D Priors and 3D Coherence](gena3d_generative_amodal_3d_modeling_by_bridging_2d_priors_and_3d_coherence.md)**

:   GENA3D 提出一种生成式非模态 3D 建模框架，通过 View-Wise Cross Attention 并行融合多视图 2D 补全特征、Stereo-Conditioned Cross Attention 将 MVS 点云作为几何门控注入注意力 logits，在稀疏遮挡输入下同时实现生成多样性与几何一致性，在 GSO 数据集上 FID 达 30.73（4视图），相比 Amodal3R 提升 4.4，且可见区域 SSIM 达到 0.838。

**[Geometry-Aware Style Transfer in 3D Gaussian Splatting](geometry-aware_style_transfer_in_3d_gaussian_splatting.md)**

:   本文提出一种几何感知的 3DGS 风格迁移框架，通过解耦优化交替更新颜色和几何参数，并引入多模态（RGB + 深度 + 边缘）对比特征匹配损失 GCFM 来引导风格结构和几何纹理的迁移，在风格保真度和多视图一致性上显著优于现有 3DGS 风格迁移方法。

**[Interact3D: Compositional 3D Generation of Interactive Objects](interact3d_compositional_3d_generation_of_interactive_objects.md)**

:   Interact3D 提出无需训练的"先生成再组合"框架，利用 2D/3D 生成模型的空间先验将 3D 组合生成转化为结构化配准问题，通过两阶段组合管线（全局到局部几何对齐锚定主物体 + SDF 碰撞感知优化放置剩余物体）和 VLM 驱动的智能体闭环迭代修正，从单张图像和文本提示自动生成物理合理、无碰撞的交互式 3D 组合场景，并发布 8,000+ 对交互式 3D 数据集。

**[JanusMesh: Fast and Zero-Shot 3D Visual Illusion Generation via Cross-Space Denoising](janusmesh_fast_and_zero-shot_3d_visual_illusion_generation_via_cross-space_denoi.md)**

:   JanusMesh 提出一个零样本两阶段框架，利用 TRELLIS 结构化 3D 隐空间的双分支去噪与 SDF 融合生成多语义几何体，再通过视角约束的纹理合成赋予各视角对应的外观，在 3–5 分钟内即可生成高质量 3D 视觉幻觉网格。

**[ShellMaker: Language-Guided Exterior Completion under Structural Constraints](shellmaker_language-guided_exterior_completion_under_structural_constraints.md)**

:   ShellMaker 提出语言引导的建筑外观补全框架：给定建筑脚手架（室内生成器/CityGML/CAD 输出的墙体+门窗开洞布局）和一句风格提示词，通过参数化屋顶生成、LLM 部件感知提示词精化、兼容性感知的墙-屋顶纹理联合检索、几何感知装配四个模块，产出完整 PBR 外立面网格，在严格保持足迹和开洞布局的前提下匹配任意建筑风格，足迹 IoU 达 0.992，开洞中心误差仅 0.091。

**[SK-Adapter: Skeleton-Based Structural Control for Native 3D Generation](sk-adapter_skeleton-based_structural_control_for_native_3d_generation.md)**

:   SK-Adapter 提出将 3D 骨架作为第一类控制信号，通过轻量级 adapter 网络（GRPE 拓扑编码 + 骨骼交叉注意力）注入冻结的 3D 流匹配生成骨干（Trellis），在保留预训练生成先验的前提下实现面向原生 3D 空间的精确骨架结构控制，同时配套构建了 24k 图文-网格-骨架三元组数据集 Objaverse-TMS。
