---
title: >-
  AAAI2027 遥感论文汇总 · 6篇论文解读
description: >-
  6篇AAAI2027的遥感方向论文解读，涵盖遥感、多模态、扩散模型等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "遥感"
  - "论文解读"
  - "论文笔记"
  - "多模态"
  - "扩散模型"
item_list:
  - u: "changeflow_-_generative_remote_sensing_change_detection_using_latent_rectified_f/"
    t: "ChangeFlow - Generative Remote Sensing Change Detection Using Latent Rectified Flow"
  - u: "ground3_large_multimodal_model_for_grounded_detection_across_optical_sar_and_tex/"
    t: "Ground3: Large Multimodal Model for Grounded Detection across Optical, SAR, and Text Modalities"
  - u: "gtpbd-mm_a_global_terraced_parcel_and_boundary_dataset_with_multi-modality/"
    t: "GTPBD-MM: A Global Terraced Parcel and Boundary Dataset with Multi-Modality"
  - u: "rsvideo_are_your_vision-language_models_ready_for_remote_sensing_videos/"
    t: "RSVideo: Are Your Vision-Language Models Ready for Remote Sensing Videos?"
  - u: "spoc_training-free_selective_positional_control_for_high-resolution_remote-sensi/"
    t: "SPoC: Training-Free Selective Positional Control for High-Resolution Remote-Sensing Diffusion"
  - u: "structgeo_beyond_element_similarity_via_scene_structure_consistency_for_uav-sate/"
    t: "StructGeo: Beyond Element Similarity via Scene Structure Consistency for UAV-Satellite Geo-Localization"
item_total: 6
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🛰️ 遥感

**🤖 AAAI2027** · **6** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (1)](../../ECCV2026/remote_sensing/index.md) · [📷 CVPR2026 (63)](../../CVPR2026/remote_sensing/index.md) · [🔬 ICLR2026 (11)](../../ICLR2026/remote_sensing/index.md) · [🧪 ICML2026 (3)](../../ICML2026/remote_sensing/index.md) · [🤖 AAAI2026 (7)](../../AAAI2026/remote_sensing/index.md) · [🧠 NeurIPS2025 (12)](../../NeurIPS2025/remote_sensing/index.md)

🔥 **高频主题：** 遥感 ×3 · 多模态 ×2

**[ChangeFlow - Generative Remote Sensing Change Detection Using Latent Rectified Flow](changeflow_-_generative_remote_sensing_change_detection_using_latent_rectified_f.md)**

:   ChangeFlow 将同一地区的双时相遥感影像转为条件信号，用潜空间整流流生成整张变化掩码，在四个二值基准上取得 80.4% 平均 F1，并在 SECOND 上达到 65.9 的语义变化 Fscd。

**[Ground3: Large Multimodal Model for Grounded Detection across Optical, SAR, and Text Modalities](ground3_large_multimodal_model_for_grounded_detection_across_optical_sar_and_tex.md)**

:   Ground3 用统一的视觉语言模型表示图像示例和类别文本，在 Ground3-Bench 的训练模型对比中，视觉参考和文本参考的总体 F1 分别为 76.9% 和 75.6%。

**[GTPBD-MM: A Global Terraced Parcel and Boundary Dataset with Multi-Modality](gtpbd-mm_a_global_terraced_parcel_and_boundary_dataset_with_multi-modality.md)**

:   GTPBD-MM 将 25 个国家的梯田光学影像、描述、数字高程模型（DEM）与多级标注配对，三模态基线 ETTerra 在该基准上取得 68.73 mIoU 和 49.52 ODS。

**[RSVideo: Are Your Vision-Language Models Ready for Remote Sensing Videos?](rsvideo_are_your_vision-language_models_ready_for_remote_sensing_videos.md)**

:   RSVideo 用连续遥感视频五选一基准诊断视觉语言模型的证据缺失，再用证据监督与固定预算下的视觉压缩训练模型，在 RSVideo-Bench 的开源骨干对照中取得最高 40.64% 的准确率。

**[SPoC: Training-Free Selective Positional Control for High-Resolution Remote-Sensing Diffusion](spoc_training-free_selective_positional_control_for_high-resolution_remote-sensi.md)**

:   SPoC 不更新模型权重，而是在大画布去噪中选择性调整旋转位置编码对应的通道对与区域注意力，在主提示集的六种画幅上均取得对照中最高的 CLIP、美学与 HPSv2 分数。

**[StructGeo: Beyond Element Similarity via Scene Structure Consistency for UAV-Satellite Geo-Localization](structgeo_beyond_element_similarity_via_scene_structure_consistency_for_uav-sate.md)**

:   StructGeo 以局部元素之间的组织关系补充外观相似度，在公开合成基准 GTA-UAV 的跨区域切分中改善了图像检索表现。
