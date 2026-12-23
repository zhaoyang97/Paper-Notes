---
title: >-
  [论文解读] How Far is Video Generation from World Model: A Physical Law Perspective
description: >-
  [ICML 2025][视频生成][世界模型] 通过构建严格遵循经典力学定律的2D物理模拟视频数据集，系统性评估视频生成模型是否能从纯视觉数据中发现物理规律，揭示当前模型仅能记忆训练分布内的模式而无法泛化到新的物理条件。 领域现状：Sora等视频生成模型的出现引发了"视频生成模型=世界模型"的讨论。OpenAI曾声称视频生成…
tags:
  - "ICML 2025"
  - "视频生成"
  - "世界模型"
  - "物理定律"
  - "泛化能力"
  - "扩散模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/video_generation/how_far_is_video_generation_from_world_model_a_physical_law_perspective/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/video_generation/how_far_is_video_generation_from_world_model_a_physical_law_perspective/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# How Far is Video Generation from World Model: A Physical Law Perspective

**会议**: ICML 2025  
**arXiv**: [2411.02385](https://arxiv.org/abs/2411.02385)  
**代码**: 无（项目页面：[phyworld.github.io](https://phyworld.github.io)）  
**领域**: 视频生成  
**关键词**: 视频生成, 世界模型, 物理定律, 泛化能力, 扩散模型  
**网页版**: [https://papernotes.org/ICML2025/video_generation/how_far_is_video_generation_from_world_model_a_physical_law_perspective/](https://papernotes.org/ICML2025/video_generation/how_far_is_video_generation_from_world_model_a_physical_law_perspective/)  

## 一句话总结

通过构建严格遵循经典力学定律的2D物理模拟视频数据集，系统性评估视频生成模型是否能从纯视觉数据中发现物理规律，揭示当前模型仅能记忆训练分布内的模式而无法泛化到新的物理条件。

## 研究背景与动机

**领域现状**：Sora等视频生成模型的出现引发了"视频生成模型=世界模型"的讨论。OpenAI曾声称视频生成模型是"世界模拟器"，暗示它们可能理解了物理世界的运行规律。

**现有痛点**：现有评估主要关注视频质量指标（FVD、FID），缺乏对物理理解能力的定量评估。在真实视频上很难区分模型是"理解了物理"还是"记住了视觉模式"，因为真实世界的复杂性使得因果分析极为困难。

**核心矛盾**：视频生成模型在视觉质量上表现出色，营造了"理解物理"的假象，但目前没有严格的实验框架能区分"记忆+插值"和"真正的物理泛化"。

**本文目标** 在一个完全可控的环境中，定量回答视频生成模型能否从视觉观察中发现基本物理定律（牛顿力学），以及能力的边界在哪里。

**切入角度**：构建2D物理模拟器生成严格遵循经典力学的视频，通过控制训练和测试的物理参数分布，系统性地测试模型在分布内（ID）、分布外（OOD）和组合泛化三个层次的表现。

**核心 idea**：用精确可控的物理模拟替代真实世界视频，将"视频生成模型是否理解物理"这个模糊问题转化为可定量衡量的泛化测试。

## 方法详解

### 整体框架

研究设计包含三个核心组件：(1) 基于经典力学的2D物理模拟器，可生成匀速直线运动、弹性碰撞、抛体运动等严格遵循牛顿定律的视频；(2) 基于DiT架构的扩散视频生成模型，参数量从22M扩展到310M，训练数据从30K扩展到6M；(3) 定量评估流程——从生成视频中提取物体轨迹（像素追踪），拟合物理参数（如速度、加速度），与真实物理定律的理论值对比计算误差。

### 关键设计

1. **2D物理模拟测试集**:

    - 功能：提供严格遵循已知物理定律的可控视频数据，消除真实世界中的混杂因素
    - 核心思路：实现三个经典力学场景：匀速直线运动（$v = \text{const}$）、弹性碰撞（动量守恒 $m_1v_1 + m_2v_2 = m_1v_1' + m_2v_2'$）、抛体运动（$y = v_0t - \frac{1}{2}gt^2$），每个场景可精确控制物体的颜色、形状、大小、速度等属性
    - 设计动机：经典力学定律简单且完全确定，是物理理解的最基本要求；如果模型连牛顿定律都无法发现，更复杂的物理规律更无从谈起

2. **三层泛化测试框架**:

    - 功能：区分模型的记忆能力和真正的物理规律发现能力
    - 核心思路：ID测试（训练分布内的物理参数）→ OOD测试（训练分布外的速度/加速度范围）→ 组合泛化测试（PHYRE基准，训练中未见过的物体组合和场景构型），逐层递进地检验泛化能力
    - 设计动机：如果模型真正发现了 $F=ma$ 等物理定律，那么这些定律应当在任意合理的参数范围内成立，不应受限于训练时见过的具体数值

3. **像素级状态提取与物理量化评估**:

    - 功能：将视觉生成质量转化为可量化的物理误差指标
    - 核心思路：对生成视频中的每一帧进行物体检测和追踪，提取物体的位置-时间序列，拟合运动方程的参数（如速度、加速度），计算与理论值的绝对误差
    - 设计动机：传统视频评估指标（FVD、SSIM）只衡量视觉质量，无法反映物理正确性；基于轨迹的物理量化提供了直接且精确的衡量标准

### 损失函数 / 训练策略

模型采用标准的扩散训练损失（DDPM目标），在不同的数据规模（30K、300K、3M、6M）和模型规模（DiT-S 22M、DiT-B 60M、DiT-L 170M、DiT-XL 310M）上进行缩放实验。此外还在预训练的Stable Video Diffusion（SVD）上进行了微调实验，以验证预训练知识是否有助于物理泛化。训练策略上不做任何特殊的物理归纳偏置设计，目的是纯粹测试模型从数据中自动发现物理规律的能力。

## 实验关键数据

### 主实验

匀速直线运动场景——ID vs OOD速度误差：

| 模型 | 数据量 | ID 速度误差 | OOD 速度误差 | OOD/ID 比值 |
|:---|:---:|:---:|:---:|:---:|
| Ground Truth | - | 0.010 | 0.010 | 1.0x |
| DiT-S (22M) | 30K | 0.097 | 0.532 | 5.5x |
| DiT-B (60M) | 300K | 0.038 | 0.461 | 12.1x |
| DiT-L (170M) | 3M | **0.012** | 0.427 | **35.6x** |
| DiT-XL (310M) | 3M | 0.015 | 0.441 | 29.4x |
| SVD-ft | 3M | 0.019 | 0.398 | 20.9x |

组合泛化（PHYRE基准）——异常生成比例：

| 训练模板数 | 模型 | 异常视频比例 |
|:---|:---|:---:|
| 6 | DiT-B | 67% |
| 60 | DiT-B | **24%** |
| 60 | DiT-L | 10% |

### 消融实验

属性优先级实验（1400个测试用例，匀速运动场景）：

| 属性冲突对 | 模型偏好 | 例外数 |
|:---|:---|:---:|
| 颜色 vs 形状 | 颜色 >> 形状 | 0/1400 |
| 颜色 vs 大小 | 颜色 >> 大小 | 0/1400 |
| 颜色 vs 速度 | 颜色 >> 速度 | 0/1400 |
| 大小 vs 速度 | 大小 >> 速度 | 极少 |
| 大小 vs 形状 | 大小 >> 形状 | 极少 |

数据/模型缩放对OOD泛化的影响：

| 缩放维度 | 变化范围 | ID误差变化 | OOD误差变化 |
|:---|:---|:---:|:---:|
| 数据量 | 30K → 3M (100x) | 0.097 → 0.012 (↓87%) | 0.532 → 0.427 (↓20%) |
| 模型参数 | 22M → 310M (14x) | 0.012 → 0.015 (持平) | 0.427 → 0.441 (无改善) |
| 预训练 | 随机初始化 → SVD | 0.012 → 0.019 (持平) | 0.427 → 0.398 (微降) |

### 关键发现

- **ID表现近乎完美**：在训练分布内，最大模型的速度误差仅0.012，接近真实值的0.010，说明模型完全能够拟合训练分布内的物理模式
- **OOD泛化彻底失败**：OOD误差是ID误差的20-35倍，且不随数据量和模型规模的增加而改善，表明模型并未学到泛化的物理定律
- **属性优先级偏差**：模型处理冲突时的优先级为颜色 >> 大小 >> 速度 >> 形状，完全基于视觉显著性而非物理相关性（速度是最重要的物理量，但排名倒数第二）
- **基于案例的泛化**：模型在OOD场景中倾向于复制训练集中与输入条件最相似的样本，而非应用抽象的物理规则
- **视觉模糊性**：2D视频中的大小-距离模糊等固有限制使得精细物理建模在纯视觉信号下存在理论上限
- **预训练无显著帮助**：SVD微调后的OOD误差（0.398）与从头训练（0.427）相差无几，预训练的视觉先验对物理泛化贡献有限

## 亮点与洞察

- **实验设计精妙**：用"可控物理模拟"替代"真实世界视频"是解决"视频模型是否理解物理"这一争论的绝佳思路，将模糊的哲学问题转化为严格的科学实验
- **结论具有重要启示**：明确指出当前视频生成模型是"模式匹配器"而非"物理模拟器"，这对Sora式的"世界模拟器"叙事构成了有力反驳
- **缩放实验完整**：从22M到310M参数、从30K到6M数据的全面缩放实验，排除了"只是模型不够大"的反驳
- **属性优先级发现有趣**：揭示模型处理物理属性的方式完全基于视觉显著性（颜色优先），这与物理学家的直觉完全相反

## 局限与展望

- 2D模拟器过于简化，真实世界的3D物理、流体、柔性体等复杂场景未涉及
- 仅测试了扩散模型架构（DiT），自回归视频模型（如VideoGPT系列）可能有不同表现
- 评估指标依赖像素级追踪，对于视觉质量较差的生成结果可能引入追踪误差
- 未探索显式物理归纳偏置（如物理信息神经网络）对泛化的帮助
- 负面结论为主，缺少"如何让模型真正学会物理"的建设性方案

## 相关工作与启发

- **vs Sora/OpenAI"世界模拟器"叙事**: 本文直接挑战了这一说法——在最简单的牛顿力学设定下，视频模型就已经无法泛化，离真正的世界模型还有很长距离
- **vs PhysDreamer/UniSim**: 这些工作尝试在视频生成中引入物理先验，本文的结果为它们的必要性提供了实证支持
- **vs PHYRE基准**: 本文将PHYRE的组合泛化挑战与视频生成模型结合，展示了即使大规模训练也难以实现真正的组合物理泛化
- **vs Scaling Laws研究**: 本文发现物理泛化能力不遵循通常的scaling law——增大数据和模型并不能缩小OOD gap，这与语言模型中观察到的涌现能力形成对比

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次用严格可控的物理实验定量回答"视频生成是否理解物理"，实验设计极具创意
- 实验充分度: ⭐⭐⭐⭐⭐ 多模型规模、多数据规模、多任务场景、多泛化层次的全面覆盖，排除了几乎所有可能的反驳
- 写作质量: ⭐⭐⭐⭐ 论述逻辑清晰，结论表述准确，但负面结论部分可以更多讨论建设性方向
- 价值: ⭐⭐⭐⭐⭐ 对当前火热的"世界模型"研究方向具有重要的校正作用，为后续研究指明了关键瓶颈

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Physical Object Understanding with a Physically Controllable World Model](../../CVPR2026/video_generation/physical_object_understanding_with_a_physically_controllable_world_model.md)
- [\[CVPR 2025\] SAW: Toward a Surgical Action World Model via Controllable and Scalable Video Generation](../../CVPR2025/video_generation/saw_toward_a_surgical_action_world_model_via_controllable_and_scalable_video_gen.md)
- [\[NeurIPS 2025\] Photography Perspective Composition: Towards Aesthetic Perspective Recommendation](../../NeurIPS2025/video_generation/photography_perspective_composition_towards_aesthetic_perspective_recommendation.md)
- [\[ICLR 2026\] Lumos-1: On Autoregressive Video Generation with Discrete Diffusion from a Unified Model Perspective](../../ICLR2026/video_generation/lumos-1_on_autoregressive_video_generation_with_discrete_diffusion_from_a_unifie.md)
- [\[ICML 2025\] Ca2-VDM: Efficient Autoregressive Video Diffusion Model with Causal Generation and Cache Sharing](ca2-vdm_efficient_autoregressive_video_diffusion_model_with_causal_generation_an.md)

</div>

<!-- RELATED:END -->
