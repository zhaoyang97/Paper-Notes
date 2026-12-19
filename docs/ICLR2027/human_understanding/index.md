---
title: >-
  ICLR2027 人体理解论文汇总 · 2篇论文解读
description: >-
  2篇ICLR2027的人体理解方向论文解读，涵盖动态场景、人体姿态等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "人体理解"
  - "论文解读"
  - "论文笔记"
  - "动态场景"
  - "人体姿态"
item_list:
  - u: "imu4d_4d_human-object_understanding_from_wearable_imus/"
    t: "IMU4D: 4D Human-Object Understanding from Wearable IMUs"
  - u: "pact_end-to-end_learning_of_human_pose_contacts_and_forces_from_video/"
    t: "PACT: End-to-End Learning of Human Pose, Contacts, and Forces from Video"
item_total: 2
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🧑 人体理解

**🔬 ICLR2027** · **2** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (3)](../../AAAI2027/human_understanding/index.md) · [🧠 NeurIPS2026 (49)](../../NeurIPS2026/human_understanding/index.md) · [💬 EMNLP2026 (3)](../../EMNLP2026/human_understanding/index.md) · [🎞️ ECCV2026 (172)](../../ECCV2026/human_understanding/index.md) · [📷 CVPR2026 (218)](../../CVPR2026/human_understanding/index.md) · [🔬 ICLR2026 (55)](../../ICLR2026/human_understanding/index.md)

**[IMU4D: 4D Human-Object Understanding from Wearable IMUs](imu4d_4d_human-object_understanding_from_wearable_imus.md)**

:   IMU4D 将预训练大语言模型（Phi-1.5 / Show-o）改造为无视觉时空推理器，仅凭耳机、手表、手机等日常穿戴设备上的 3 至 5 个稀疏 IMU 信号，在统一序列预测框架下联合恢复 4D SMPL-X 人体运动、活动文本描述及交互 3D 物体的类别与逐帧 6-DoF 轨迹，在人体运动、文本描述与动静态物体预测上全面超越级联 SOTA 管线。

**[PACT: End-to-End Learning of Human Pose, Contacts, and Forces from Video](pact_end-to-end_learning_of_human_pose_contacts_and_forces_from_video.md)**

:   PACT 在冻结的 SAM 3D Body 基础模型上引入可学习的接触-力提示 Token、世界坐标系运动特征、时序 Transformer 迭代细化与基于牛顿-欧拉方程的物理监督，首次实现从单目视频端到端联合估计 3D 人体姿态、全身接触状态与接触力，在攀岩基准 ForceWall 上将力估计 MAE 降至 85.5 N（相关系数 0.725），并可零样本泛化至 Parkour、OpenCap、RICH 与野外视频。
