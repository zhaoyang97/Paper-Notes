---
title: >-
  AAAI2027 图像恢复论文汇总 · 5篇论文解读
description: >-
  5篇AAAI2027的图像恢复方向论文解读，涵盖图像恢复、动态场景、自监督学习、扩散模型、压缩/编码、对齐/RLHF等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "AAAI2027"
  - "图像恢复"
  - "论文解读"
  - "论文笔记"
  - "动态场景"
  - "自监督学习"
  - "扩散模型"
  - "压缩/编码"
  - "对齐/RLHF"
item_list:
  - u: "phost-field_self-supervised_continuous_4d_fluorescence_denoising_under_nonstatio/"
    t: "PhoST-Field: Self-Supervised Continuous 4D Fluorescence Denoising under Nonstationary Photon Statistics"
  - u: "rediffuse_rotation_equivariant_diffusion_model_for_multi-focus_image_fusion/"
    t: "ReDiffuse: Rotation Equivariant Diffusion Model for Multi-focus Image Fusion"
  - u: "roi-first_progressive_packetization_and_transmission_for_learned_image_codecs_ov/"
    t: "ROI-First Progressive Packetization and Transmission for Learned Image Codecs over Erasure Channels"
  - u: "scaling_event-based_deblurring_supervision_via_event-guided_reblurring/"
    t: "Scaling Event-Based Deblurring Supervision via Event-Guided Reblurring"
  - u: "where_displacement_evidence_survives_photon-limited_alignment_in_few-bit_quanta_/"
    t: "Where Displacement Evidence Survives: Photon-Limited Alignment in Few-Bit Quanta Video Restoration"
item_total: 5
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🖼️ 图像恢复

**🤖 AAAI2027** · **5** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (12)](../../ECCV2026/image_restoration/index.md) · [📷 CVPR2026 (135)](../../CVPR2026/image_restoration/index.md) · [🔬 ICLR2026 (61)](../../ICLR2026/image_restoration/index.md) · [🧪 ICML2026 (21)](../../ICML2026/image_restoration/index.md) · [🤖 AAAI2026 (10)](../../AAAI2026/image_restoration/index.md) · [🧠 NeurIPS2025 (26)](../../NeurIPS2025/image_restoration/index.md)

🔥 **高频主题：** 图像恢复 ×2

**[PhoST-Field: Self-Supervised Continuous 4D Fluorescence Denoising under Nonstationary Photon Statistics](phost-field_self-supervised_continuous_4d_fluorescence_denoising_under_nonstatio.md)**

:   PhoST-Field 按实际切片时间拟合连续四维荧光场，用带保护带的交叉拟合和非平稳泊松–高斯似然去噪，在有高信噪比结构参考的固定样本共聚焦数据上比 SINF 高 1.74 dB PSNR。

**[ReDiffuse: Rotation Equivariant Diffusion Model for Multi-focus Image Fusion](rediffuse_rotation_equivariant_diffusion_model_for_multi-focus_image_fusion.md)**

:   ReDiffuse 把四分之一圈旋转等变性写入多焦点图像融合的条件扩散过程，在共同旋转源图和初始噪声时保证输出随之旋转，并在四个基准的 24 项融合分数中取得 22 项最高值。

**[ROI-First Progressive Packetization and Transmission for Learned Image Codecs over Erasure Channels](roi-first_progressive_packetization_and_transmission_for_learned_image_codecs_ov.md)**

:   PASG 不重训图像编解码器，用确定性回放对齐重排后的熵编码上下文，让接收端先恢复感兴趣区域（ROI）；实测 LoRa 主测试中，两种顺序都采用窗口式不等差错保护时，半程高显著 ROI PSNR 提升 2.72 dB。

**[Scaling Event-Based Deblurring Supervision via Event-Guided Reblurring](scaling_event-based_deblurring_supervision_via_event-guided_reblurring.md)**

:   ReBlurED 用目标域真实三元组训练事件条件扩散模型，只替换外部三元组的模糊帧；在四组跨域 EFNet 实验中，比直接混入真实源数据高 0.17–0.59 dB。

**[Where Displacement Evidence Survives: Photon-Limited Alignment in Few-Bit Quanta Video Restoration](where_displacement_evidence_survives_photon-limited_alignment_in_few-bit_quanta_.md)**

:   论文用有限次二值曝光的统计模型解释低光视频里哪些区域还有法向位移证据，并在光子计数仿真中发现：中间尺度的单级可变形对齐能以约一半计算量保留多尺度级联的大部分恢复增益。
