---
title: >-
  ICLR2027 医学图像论文汇总 · 4篇论文解读
description: >-
  4篇ICLR2027的医学图像方向论文解读，涵盖语义分割、人脸/视线、语音、动态场景、医学影像等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "医学图像"
  - "论文解读"
  - "论文笔记"
  - "语义分割"
  - "人脸/视线"
  - "语音"
  - "动态场景"
  - "医学影像"
item_list:
  - u: "a_common_measure_of_communication_for_speech_brain-computer_interfaces/"
    t: "A Common Measure of Communication for Speech Brain-Computer Interfaces"
  - u: "ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru/"
    t: "LD-RSVIS: A Large-Scale and Diverse Benchmark for Referring Surgical Video Instrument Segmentation"
  - u: "scope-4d_endoscopic_4d_geometry_foundation_models/"
    t: "SCOPE-4D: Endoscopic 4D Geometry Foundation Models"
  - u: "structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta/"
    t: "Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation"
item_total: 4
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🏥 医学图像

**🔬 ICLR2027** · **4** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (5)](../../AAAI2027/medical_imaging/index.md) · [🧠 NeurIPS2026 (96)](../../NeurIPS2026/medical_imaging/index.md) · [💬 EMNLP2026 (5)](../../EMNLP2026/medical_imaging/index.md) · [🎞️ ECCV2026 (114)](../../ECCV2026/medical_imaging/index.md) · [📷 CVPR2026 (182)](../../CVPR2026/medical_imaging/index.md) · [🔬 ICLR2026 (86)](../../ICLR2026/medical_imaging/index.md)

🔥 **高频主题：** 语义分割 ×2

**[A Common Measure of Communication for Speech Brain-Computer Interfaces](a_common_measure_of_communication_for_speech_brain-computer_interfaces.md)**

:   本文提出**开放词汇互信息（OVMI）**，通过在显式参考通信分布上以词表覆盖率加权词表内互信息，首次将不同记录模态、数据集与词表规模的异构语音脑机接口（speech BCI）系统映射到统一通信尺度，并证明以 OVMI 为目标选择词表可在三个语音域上将解码准确率相对提升最高 16.3%。

**[LD-RSVIS: A Large-Scale and Diverse Benchmark for Referring Surgical Video Instrument Segmentation](ld-rsvis_a_large-scale_and_diverse_benchmark_for_referring_surgical_video_instru.md)**

:   针对现有指代手术视频器械分割（RSVIS）基准规模小且仅支持单目标指代的问题，本文构建了包含 3,536 段视频、109 万帧并覆盖无目标/单目标/多目标三种指代场景的大规模基准 LD-RSVIS，并提出基于 SAM 2 的两阶段基线 Cascade-RSVIS，在 LD-RSVIS 测试集上取得 37.4% 的 $\mathcal{J}\&\mathcal{F}$，领先次优方法 FlowRVS 4.3 个百分点。

**[SCOPE-4D: Endoscopic 4D Geometry Foundation Models](scope-4d_endoscopic_4d_geometry_foundation_models.md)**

:   SCOPE-4D 是首个面向单目内窥镜视频的前馈 4D 几何基础模型，通过构建包含约 5,000 个片段的 SCOPE-5K 数据集并提出公共-残差运动（CRM）分解，在单次前向传播中联合预测相机参数、稠密 3D 几何与 3D 组织轨迹，在域内和跨域内窥镜基准上均显著刷新几何重建与跟踪精度。

**[Structure as State, Not Skip: Bridging Semantic Representation and Structural Detail for 3D Medical Image Segmentation](structure_as_state_not_skip_bridging_semantic_representation_and_structural_deta.md)**

:   本文提出多流架构 Flumina，彻底移除编码器-解码器跳跃连接，转而将多尺度结构特征作为持久状态在共享 Vision Transformer 骨干中以恒等残差路径维持并通过非对称动态读写门控交互，在 5 个 3D 医学分割基准上全面超越强卷积及 Transformer 基线。
