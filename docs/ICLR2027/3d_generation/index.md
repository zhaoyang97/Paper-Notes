---
title: >-
  ICLR2027 3D生成与编辑论文汇总 · 4篇论文解读
description: >-
  4篇ICLR2027的 3D 生成与编辑方向论文解读，涵盖多模态、布局/合成等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "3D 生成与编辑"
  - "论文解读"
  - "论文笔记"
  - "多模态"
  - "布局/合成"
item_list:
  - u: "cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation/"
    t: "CADBench: A Multimodal Benchmark for AI-Assisted CAD Program Generation"
  - u: "gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation/"
    t: "GAE: Learning a Geometry-Native Latent Space for 3D-Consistent World Generation"
  - u: "procedura_agentic_3d_modeling_with_procedural_control/"
    t: "Procedura: Agentic 3D Modeling with Procedural Control"
  - u: "worldsculpt_generating_compositional_worlds_from_grounded_videos/"
    t: "WorldSculpt: Generating Compositional Worlds from Grounded Videos"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🪄 3D 生成与编辑

**🔬 ICLR2027** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (2)](../../AAAI2027/3d_generation/index.md) · [🧠 NeurIPS2026 (19)](../../NeurIPS2026/3d_generation/index.md) · [🎞️ ECCV2026 (50)](../../ECCV2026/3d_generation/index.md) · [📷 CVPR2026 (93)](../../CVPR2026/3d_generation/index.md) · [🔬 ICLR2026 (23)](../../ICLR2026/3d_generation/index.md) · [🧪 ICML2026 (5)](../../ICML2026/3d_generation/index.md)

**[CADBench: A Multimodal Benchmark for AI-Assisted CAD Program Generation](cadbench_a_multimodal_benchmark_for_ai-assisted_cad_program_generation.md)**

:   本文提出面向多模态 CAD 程序生成的统一评测基准 CADBench，涵盖 6 个来源家族、18,000 个复杂度分层与多样性采样样本、5 种洁净/扰动 2D 与 3D 输入模态及 6 项互补指标，并在 11 个专用与通用模型上生成超 140 万份 CAD 程序，系统揭示了复杂度退化、模态偏移脆弱性与指标排序分歧三大核心失败模式。

**[GAE: Learning a Geometry-Native Latent Space for 3D-Consistent World Generation](gae_learning_a_geometry-native_latent_space_for_3d-consistent_world_generation.md)**

:   GAE 将冻结几何基础模型（DA3）的四层特征金字塔重参数化为一个 64/128 通道的紧凑几何原生潜在空间，支持同一状态联合解码 RGB 与 3D 几何；在相同流匹配生成器下，将 RealEstate10K 与 DL3DV 的 FVD 分别降低 12.7% 和 23.1%，并使 RealEstate10K 相机轨迹误差减半。

**[Procedura: Agentic 3D Modeling with Procedural Control](procedura_agentic_3d_modeling_with_procedural_control.md)**

:   Procedura 利用冻结的大语言模型将 3D 物体编写为带类型化配合（typed mates）约束的参数化 CSG 装配程序，通过逐部件求解位姿、确定性校验与解耦视觉评审，在无需任何 3D 训练的条件下，在 MechBench-36 与 P3D-Bench 上全面超越原生 3D 生成模型和现有 3D 代码智能体，并直接产出可编辑、带部件材质且可在 Isaac Sim 验证的关节化资产。

**[WorldSculpt: Generating Compositional Worlds from Grounded Videos](worldsculpt_generating_compositional_worlds_from_grounded_videos.md)**

:   WorldSculpt 将单图单物体的原生 3D 生成先验 Pixal3D 扩展出多视角条件通路，仅在规范空间的单物体数据上微调即可零样本泛化到含数百个重度遮挡物体的复杂场景，生成独立可编辑的世界坐标系物体网格，并在 UE-MeshyScene 上将 F-Score 从 ShapeR 的 0.813 提升至 0.951。
