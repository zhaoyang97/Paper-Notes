---
title: >-
  AAAI2027 自动驾驶论文汇总 · 3篇论文解读
description: >-
  3篇AAAI2027的自动驾驶方向论文解读，涵盖强化学习、对抗鲁棒等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "自动驾驶"
  - "论文解读"
  - "论文笔记"
  - "强化学习"
  - "对抗鲁棒"
item_list:
  - u: "learn_to_drive_then_drive_to_learn_re-querying_world-model_experts_for_one_close/"
    t: "Learn to Drive, Then Drive to Learn: Re-Querying World-Model Experts for One Closed-Loop Policy"
  - u: "robust_advisory_autonomy_for_traffic_optimization_via_hierarchical_adversarial_r/"
    t: "Robust Advisory Autonomy for Traffic Optimization via Hierarchical Adversarial Reinforcement Learning"
  - u: "swiftcrafter_convergence-aware_token_routing_for_efficient_lidar-guided_driving_/"
    t: "SwiftCrafter: Convergence-Aware Token Routing for Efficient LiDAR-Guided Driving Scene Reconstruction"
item_total: 3
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🚗 自动驾驶

**🤖 AAAI2027** · **3** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (33)](../../ECCV2026/autonomous_driving/index.md) · [📷 CVPR2026 (157)](../../CVPR2026/autonomous_driving/index.md) · [🔬 ICLR2026 (50)](../../ICLR2026/autonomous_driving/index.md) · [🧪 ICML2026 (8)](../../ICML2026/autonomous_driving/index.md) · [🤖 AAAI2026 (56)](../../AAAI2026/autonomous_driving/index.md) · [🧠 NeurIPS2025 (47)](../../NeurIPS2025/autonomous_driving/index.md)

**[Learn to Drive, Then Drive to Learn: Re-Querying World-Model Experts for One Closed-Loop Policy](learn_to_drive_then_drive_to_learn_re-querying_world-model_experts_for_one_close.md)**

:   Wander 把多位循环世界模型专家蒸馏成一个闭环驾驶策略，再让专家给学生实际驶入的状态重新标注，使五项 CARLA 任务的平均成功率从 76.8% 提高到 90.4%。

**[Robust Advisory Autonomy for Traffic Optimization via Hierarchical Adversarial Reinforcement Learning](robust_advisory_autonomy_for_traffic_optimization_via_hierarchical_adversarial_r.md)**

:   HA2 用跨智能体自回归解码协调自愿参与者的目标速度，并用分层遵从误差模型训练建议策略，在机场场面和道路模拟的极端误差组中取得所有学习型基线中更低的近碰率和更高的吞吐量。

**[SwiftCrafter: Convergence-Aware Token Routing for Efficient LiDAR-Guided Driving Scene Reconstruction](swiftcrafter_convergence-aware_token_routing_for_efficient_lidar-guided_driving_.md)**

:   SwiftCrafter 在流匹配修复中按采样步跳过暂时收敛的令牌，用 LiDAR 约束修复结果，再以这些新视角监督动态 3D 高斯泼溅；在 Waymo 上，带缓存的低预算配置把合成耗时从同方法的 5.09 秒/帧降至 1.94 秒/帧，但部分质量指标并非最优。
