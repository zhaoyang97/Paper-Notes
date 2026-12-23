---
title: >-
  [论文解读] Out of Sight, Out of Mind? Evaluating State Evolution in Video World Models
description: >-
  [CVPR 2025][视频生成][World Model评估] StEvo-Bench 提出了一个评估视频世界模型"不可观测状态演化"能力的 benchmark——测试当物理过程不被观察时（相机移开/遮挡/关灯），世界模型能否继续正确推理状态变化，结果发现当前所有前沿模型（Veo 3、Sora 2 Pro 等）的任务成功率均低于 10%，揭示了"眼不见，心不在"的严重缺陷。
tags:
  - "CVPR 2025"
  - "视频生成"
  - "World Model评估"
  - "状态演化"
  - "物理推理"
  - "benchmark"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/video_generation/out_of_sight_out_of_mind_evaluating_state_evolution_in_video_world_models/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/video_generation/out_of_sight_out_of_mind_evaluating_state_evolution_in_video_world_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Out of Sight, Out of Mind? Evaluating State Evolution in Video World Models

**会议**: CVPR 2025  
**arXiv**: [2603.13215](https://arxiv.org/abs/2603.13215)  
**代码**: 待确认  
**领域**: 视频世界模型  
**关键词**: World Model评估, 状态演化, 物理推理, 视频生成, benchmark  
**网页版**: [https://papernotes.org/CVPR2025/video_generation/out_of_sight_out_of_mind_evaluating_state_evolution_in_video_world_models/](https://papernotes.org/CVPR2025/video_generation/out_of_sight_out_of_mind_evaluating_state_evolution_in_video_world_models/)  

## 一句话总结
StEvo-Bench 提出了一个评估视频世界模型"不可观测状态演化"能力的 benchmark——测试当物理过程不被观察时（相机移开/遮挡/关灯），世界模型能否继续正确推理状态变化，结果发现当前所有前沿模型（Veo 3、Sora 2 Pro 等）的任务成功率均低于 10%，揭示了"眼不见，心不在"的严重缺陷。

## 研究背景与动机
**领域现状**：视频世界模型（Sora, Veo, Cosmos）在视觉质量上取得了巨大进步，但对其物理理解能力的评估仍不充分。

**现有痛点**：现有评估主要关注视觉质量（FVD, FID）和可见物体的物理一致性，但未测试"不可观测时的状态演化"——这是真正的世界理解vs视频生成的分水岭。

**核心矛盾**：真正的世界模型应该理解物理过程独立于观察者存在（水杯倒翻后即使看不到也会溢出），但视频生成模型可能只是"看到什么就生成什么"。

**本文目标** 如何测试视频世界模型是否真正理解状态会在不被观察时继续演化？

**切入角度**：设计控制观察条件的实验——遮挡/关灯/相机移开，然后恢复观察，检查状态是否正确演化。

**核心 idea**：遮挡/移开→恢复观察→检查状态是否正确推进 = 区分"有世界理解"vs"只做视频插值"。

## 方法详解

### 整体框架
StEvo-Bench = 225 个任务（覆盖多种物理过程：流体、碰撞、弹性、热力学等）+ 3 种观察控制方式（遮挡、关灯、相机移开）+ 5 个专家 VLM 验证器（评估状态进展、物理合理性、一致性）。

### 关键设计

1. **观察控制机制**:

    - **遮挡控制**：在物理过程开始后将物体遮挡，一段时间后移除遮挡
    - **光线控制**：关灯让场景变暗，一段时间后重新开灯
    - **相机控制**：相机移开一段时间后回到原始视角
    - 设计动机：三种方式测试不同层面的"不可观测"——遮挡是局部的，关灯是全局的，相机移开是视角的
    - 物理过程覆盖 9 大类别：流体动力学（水杯倾倒、液体蒸发）、碰撞与弹性（球弹跳、多米诺骨牌）、热力学（冰融化、水沸腾）、化学变化（生锈、变色）、重力（自由落体、沙漏）、弹性形变（弹簧压缩）、扩散（墨水扩散）、燃烧（蜡烛燃烧）、生物过程（种子发芽）。每类 25 个场景

2. **多维度 VLM 验证器**:

    - 功能：5 个专门的 VLM 判断器评估生成视频的不同方面
    - 核心思路：状态进展（物理过程是否推进）、物理合理性（推进方式是否正确）、时间一致性（恢复观察时状态是否与预期匹配）等
    - 设计动机：自动化评估避免人工标注成本，同时提供多维诊断

3. **失败模式分类**:

    - **演化停滞**：物理过程在不可观测期间完全停止——"看不见就冻结"，占失败案例的 ~60%
    - **不一致恢复**：恢复观察时状态与应有状态矛盾（如冰块应该融化了一半但仍完好），占 ~25%
    - **错误演化方向**：模型生成了状态变化但方向错误（如液体向上流），占 ~10%
    - **模型正确生成但对场景理解错误**：视觉上看似合理但违反物理因果（如火焰在关灯后消失），占 ~5%

## 实验关键数据

### 主实验

| 模型 | 任务成功率↑ | 状态进展↑ | 说明 |
|------|-----------|----------|------|
| Veo 3 | 8.7% | 17.4% | 最好的模型，仍然极差 |
| Sora 2 Pro | 8.1% | 13.1% | 接近 Veo |
| Cosmos-Predict1 | 5.3% | 9.8% | 开源最好 |
| Kling 2.0 | 4.2% | 8.1% | 亚洲商用模型 |
| 相机控制模型 | <5% | <5% | 最差类别 |

### 分观察方式结果

| 控制方式 | Veo 3 成功率 | Sora 2 Pro 成功率 |
|---------|-------------|------------------|
| 遮挡 | 12.3% | 11.2% |
| 关灯 | 8.1% | 7.6% |
| 相机移开 | 5.7% | 5.5% |

相机移开最难——因为模型需要在全新视角下推断不可见区域的状态变化，而遮挡至少保留了部分场景上下文。

### 关键发现
- **所有前沿视频世界模型成功率 <10%**——当前模型根本不具备真正的状态演化能力
- **演化停滞是最常见的失败模式**——模型在不可观测期间"冻结"物理过程
- **相机控制模型比遮挡/光线控制更差**——说明模型严重依赖连续视觉观察
- Veo 3 和 Sora 2 Pro 虽然视觉质量极高，但物理理解为零
- 这暴露了当前视频生成模型与真正"世界模型"之间的根本鸿沟

## 亮点与洞察
- **"眼不见，心不在"的精准诊断**：标题完美概括了发现——当前模型确实是"out of sight, out of mind"
- **评估范式的创新**：通过控制观察条件来区分"视频生成"和"世界理解"，这是一个简洁而深刻的实验设计
- **对 World Model 炒作的冷水**：量化证明了 Sora/Veo 等并非真正的世界模型，为该领域的未来研究指出了明确方向
- **VLM 验证器的可扩展性**：5 个专家 VLM 验证器的框架可以扩展到更多物理过程类型，不需要为每类现象设计专门的评估指标
- **与具身智能的关联**：如果视频世界模型无法维持不可观测状态的演化，那么基于这些模型的机器人规划将在物体被遮挡时失败——这对 WM-based 机器人策略是根本性警告

## 局限与展望
- 225 个任务规模有限，可能不足以覆盖所有物理过程类型
- VLM 验证器本身可能产生幻觉（判断不准确），作者报告 VLM 与人类判断的一致率为 ~85%
- 部分模型因生成伪影被排除，可能引入选择偏差
- 合成控制场景可能不完全反映真实世界的复杂性
- 仅测试了单物体的物理过程，多物体交互（如碰撞链）的测试缺失

## 相关工作与启发
- **vs PhysicsBench**: PhysicsBench 测试可见状态的物理一致性。StEvo-Bench 测试不可见状态的演化——更深层的理解
- **vs TOMATO**: TOMATO 测试时间推理但不控制观察条件
- **vs WorldSimBench**: WorldSimBench 侧重于交互式模拟的物理逼真度，而 StEvo-Bench 侧重于被动观察下的状态推理
- **启发**：真正的世界模型需要在潜在空间中维持物理状态的内部表征，而非仅仅做视频外推。这暗示未来的 WM 可能需要显式的状态变量跟踪机制，类似物理引擎的状态向量

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ "不可观测状态演化"的评估视角非常原创
- 实验充分度: ⭐⭐⭐⭐ 多个前沿模型、三种控制方式、五维验证
- 写作质量: ⭐⭐⭐⭐⭐ 标题精妙，论证有力
- 价值: ⭐⭐⭐⭐⭐ 对世界模型领域提出了根本性质疑，影响深远

## 补充说明
- 本文的核心哲学问题可追溯到 Piaget 的"客体永久性"（object permanence）——婴儿约 8 月龄获得此能力，但当前最强 AI 模型尚未具备
- 结果对 World Model 用于机器人规划的可行性提出了严重质疑——如果模型无法追踪被遮挡物体的状态，基于 WM 的规划将频繁失败

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Long-Context State-Space Video World Models](../../ICCV2025/video_generation/long-context_state-space_video_world_models.md)
- [\[CVPR 2025\] Navigation World Models](navigation_world_models.md)
- [\[CVPR 2025\] Mind the Time: Temporally-Controlled Multi-Event Video Generation](mind_the_time_temporally-controlled_multi-event_video_generation.md)
- [\[CVPR 2026\] Reasoning Diffusion for Unpaired Test Time Out-of-distribution Text-Image to Video Generation](../../CVPR2026/video_generation/reasoning_diffusion_for_unpaired_test_time_out-of-distribution_text-image_to_vid.md)
- [\[CVPR 2025\] World2Act: Latent Action Post-Training via Skill-Compositional World Models](world2act_latent_action_post-training_via_skill-compositional_world_models.md)

</div>

<!-- RELATED:END -->
