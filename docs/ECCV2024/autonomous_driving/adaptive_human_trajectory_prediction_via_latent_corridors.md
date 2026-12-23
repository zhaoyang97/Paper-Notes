---
title: >-
  [论文解读] Adaptive Human Trajectory Prediction via Latent Corridors
description: >-
  [ECCV 2024][自动驾驶][行人轨迹预测] 将prompt tuning思想引入行人轨迹预测，通过在预训练轨迹预测器的输入端添加可学习的低秩图像prompt（称为latent corridors），以不到0.1%的额外参数实现对部署场景特定行为模式的高效自适应，在合成和真实数据上分别取得最高23.9%和26.8%的ADE提升。
tags:
  - "ECCV 2024"
  - "自动驾驶"
  - "行人轨迹预测"
  - "自适应预测"
  - "测试时训练"
  - "提示学习"
  - "低秩表示"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/autonomous_driving/adaptive_human_trajectory_prediction_via_latent_corridors/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/autonomous_driving/adaptive_human_trajectory_prediction_via_latent_corridors/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Adaptive Human Trajectory Prediction via Latent Corridors

**会议**: ECCV 2024  
**arXiv**: [2312.06653](https://arxiv.org/abs/2312.06653)  
**代码**: [https://neerja.me/atp_latent_corridors/](https://neerja.me/atp_latent_corridors/) (项目页)  
**领域**: 自动驾驶  
**关键词**: 行人轨迹预测, 自适应预测, 测试时训练, 图像prompt tuning, 低秩表示  
**网页版**: [https://papernotes.org/ECCV2024/autonomous_driving/adaptive_human_trajectory_prediction_via_latent_corridors/](https://papernotes.org/ECCV2024/autonomous_driving/adaptive_human_trajectory_prediction_via_latent_corridors/)  

## 一句话总结
将prompt tuning思想引入行人轨迹预测，通过在预训练轨迹预测器的输入端添加可学习的低秩图像prompt（称为latent corridors），以不到0.1%的额外参数实现对部署场景特定行为模式的高效自适应，在合成和真实数据上分别取得最高23.9%和26.8%的ADE提升。

## 背景与动机
行人轨迹预测通常被建模为零样本泛化问题：在训练场景上训练后直接部署到新场景。然而这个范式有一个根本性假设——部署场景中的人类行为模式是恒定不变的。现实中，行人行为会因场景、时间、事件而剧烈变化：上下班高峰vs周末、白天vs夜晚、新建地铁入口改变人流方向、下雨天行人绕开水坑……当面对这些变化时，现有预测器的性能会立刻退化。

已有的轨迹预测适应方法要么聚焦于跨域迁移（如纽约→伦敦），要么需要专门的架构（如记忆库匹配），缺少一个简洁、轻量、即插即用的方案来让预训练模型快速适应部署场景的特定行为趋势。

## 核心问题
如何用极少量的新观测数据（如2个行人观察30秒），让预训练好的轨迹预测器快速适应部署场景中的特定人类行为模式？核心挑战在于：数据极少、需要保持原始模型能力、参数效率高、且能捕获场景几何和行为趋势的空间相关性。

## 方法详解
整体思路借鉴NLP中的prompt tuning：不改动预训练模型的主体参数，而是在输入端添加一个可学习的"提示"，让模型的输出对新场景做出适应。

### 整体框架
输入：行人历史轨迹热力图 $\mathbf{M}_{\tau-H:\tau}$（H步观测）+ 场景语义分割图 $S$（由Mask2Former生成，压缩为12个行人相关类别）。

基础预测器 $\mathcal{P}$ 采用YNet架构，分为编码器 $\mathcal{P}_E$、解码器 $\mathcal{P}_D$、预测头 $\mathcal{P}_P$ 三部分。轨迹坐标被转为与场景图像同尺寸的热力图，在图像空间中进行预测，最后通过soft-argmax采样得到2D坐标预测。

适应时，在输入热力图上逐元素加上一个场景特定的可学习prompt $p_k$，编码器和解码器冻结，只学习prompt和（可选地）预测头。

### 关键设计
1. **Latent Corridor Prompt**：对每个部署场景引入一个可学习的2D图像prompt $p_k \in \mathbb{R}^{h \times w}$，与输入轨迹热力图逐元素相加：$\tilde{\mathbf{M}} = \mathbf{M} \oplus p$。这个prompt在空间上与场景图像对齐，能编码"行人倾向走哪里"的空间信息——类似于一条非物理的"走廊"引导行为。

2. **低秩参数化**：直接学习$h \times w$（288×480=138K参数）的prompt代价太大。论文提出rank-1外积表示：将prompt参数化为一个$h$维向量和一个$w$维向量的外积，只需$h+w=768$个参数（不到0.1%的模型参数增量）。实验表明rank-1效果与全秩矩阵相当。

3. **三种部署配置**：

    - **LC（仅prompt）**：整个预测器完全冻结，只学prompt，最快速适应，适合短时瞬态事件
    - **LC + Joint FT**：K个场景各有独立prompt，但共享一个微调的预测头，更紧凑
    - **LC + Per-Scene FT**：每个场景独立学prompt和预测头，性能最强

### 损失函数 / 训练策略
- 使用与预训练相同的二值交叉熵损失：$\ell = \sum_\tau \text{BCE}(\mathcal{P}([\tilde{\mathbf{M}}_{\tau-H:\tau}, S]), \mathbf{M}_{\tau+1:\tau+T})$
- Prompt初始化采用Kaiming初始化
- 训练极快：在单张2080 Ti上几分钟内完成
- 数据量用"human-seconds"衡量（人数×观测秒数），即使<1分钟human-seconds也能有效适应

## 实验关键数据

| 数据集 | 指标 | 本文(LC+PSF) | Scene-aware基线 | 提升 |
|--------|------|-------------|----------------|------|
| MOTSynth (437场景) | ADE | 42.6 (Joint FT) | 47.3 | 9.9% |
| MOT (4场景) | ADE | 37.4 | 44.2 | 15.4% |
| WildTrack (3场景) | ADE | 27.4 | 33.6 | 18.5% |
| EarthCam (4场景) | ADE | 17.5 | 23.9 | 26.8% |
| ETH/UCY | ADE | 21.8 | 32.3 | 32.5% |

- LC + Per-Scene FT 相比纯finetuning（无prompt），在MOT/WildTrack上还有 **11.2%** 额外提升
- 部分MOTSynth场景ADE改善高达 **63.4%**，FDE改善高达 **91.4%**
- 在PECNet架构上也验证了有效性（ADE提升10.2%）

### 消融实验要点
- **Prompt位置**：加在所有输入热力图上效果最好（ADE 44.6），加在分割图上效果较弱（46.4）
- **组合方式**：逐元素加法优于乘法
- **低秩 vs 全秩**：rank-1表示（768参数）性能与全秩（138K参数）相当
- **数据量**：随着human-seconds增加，性能持续提升，但即使极少数据也有明显改善
- **架构无关性**：在PECNet上也成功适用，证明方法的通用性

## 亮点
- **极致的参数效率**：不到0.1%的参数增量带来显著性能提升，rank-1外积表示是非常巧妙的设计
- **Prompt tuning跨领域迁移**：首次将NLP中的prompt tuning思想成功应用于轨迹预测，且通过空间对齐的图像prompt保持了与场景的几何关系
- **学到了有意义的场景理解**：定性结果显示模型学会了3D地面平面感知（不再预测行人"飘到空中"）、楼梯结构、行人偏好路径等
- **实用性强**：不同场景的prompt可以像配置文件一样切换，白天/夜晚、工作日/周末可以用不同prompt

## 局限与展望
- 仅处理**单模态预测**（确定性未来），未建模多模态未来轨迹分布
- 假设场景有**静态相机**，不适用于移动视角
- 仅在**室外行人**场景验证，未扩展到车辆轨迹、室内导航等
- Rank-1约束虽然高效，但对复杂场景几何的表达能力值得探索（rank-2/3是否更好？）
- 未与更现代的轨迹预测方法（如Transformer-based）结合验证
- 适应数据的获取依赖tracking算法，tracking质量会影响适应效果

## 与相关工作的对比
- **vs Memory-based方法（MANTRA, MemoNet等）**：记忆库方法随数据增长内存线性增加，且需要额外的匹配/检索步骤；latent corridors用固定大小的prompt（768参数），更高效且不需要复杂匹配
- **vs 跨域迁移方法（Adaptive GNN等）**：跨域方法需要专门的架构设计来分离通用/域特定特征；本文方法架构无关，即插即用
- **vs Visual Prompt Tuning（VPT）**：VPT在ViT的token序列中插入prompt；本文在图像空间中加prompt，保持了空间对齐性，更适合需要空间理解的任务

## 启发与关联
- **低秩prompt的思路可以迁移到其他视觉任务的测试时适应**：比如语义分割、目标检测等场景变化敏感的任务，用低秩图像prompt做轻量适应
- prompt的空间对齐设计和外积低秩参数化值得借鉴到其他需要空间感知的适应任务中

## 评分
- 新颖性: ⭐⭐⭐⭐ 首次将prompt tuning引入轨迹预测，rank-1外积设计简洁优雅
- 实验充分度: ⭐⭐⭐⭐ 合成+真实+野外数据，消融充分，定性分析有洞察
- 写作质量: ⭐⭐⭐⭐⭐ 问题motivation清晰，方法描述精炼，图表质量高
- 价值: ⭐⭐⭐⭐ 实用性强，方法轻量即插即用，但限于单模态预测和静态相机场景

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] Progressive Pretext Task Learning for Human Trajectory Prediction](progressive_pretext_task_learning_for_human_trajectory_prediction.md)
- [\[CVPR 2025\] Certified Human Trajectory Prediction](../../CVPR2025/autonomous_driving/certified_human_trajectory_prediction.md)
- [\[ECCV 2024\] UniTraj: A Unified Framework for Scalable Vehicle Trajectory Prediction](unitraj_a_unified_framework_for_scalable_vehicle_trajectory_prediction.md)
- [\[ECCV 2024\] VisionTrap: Vision-Augmented Trajectory Prediction Guided by Textual Descriptions](visiontrap_vision-augmented_trajectory_prediction_guided_by_textual_descriptions.md)
- [\[ECCV 2024\] Optimizing Diffusion Models for Joint Trajectory Prediction and Controllable Generation](optimizing_diffusion_models_for_joint_trajectory_prediction_and_controllable_gen.md)

</div>

<!-- RELATED:END -->
