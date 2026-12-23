---
title: >-
  [论文解读] From Easy to Hard: Progressive Active Learning Framework for Infrared Small Target Detection with Single Point Supervision
description: >-
  [ICCV 2025][目标检测][红外小目标检测] 提出渐进式主动学习（PAL）框架，通过"模型预启动→模型增强→模型精炼"三阶段训练策略，驱动红外小目标检测网络从易到难地主动识别和学习困难样本，在单点监督条件下显著缩小了与全监督方法之间的性能差距（IoU 提升 8.53%–29.1%）。 问题定义 单帧红外小目标（SIR…
tags:
  - "ICCV 2025"
  - "目标检测"
  - "红外小目标检测"
  - "单点监督"
  - "渐进式主动学习"
  - "课程学习"
  - "伪标签演化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/object_detection/from_easy_to_hard_progressive_active_learning_framework_for_infrared_small_targe/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/object_detection/from_easy_to_hard_progressive_active_learning_framework_for_infrared_small_targe/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Easy to Hard: Progressive Active Learning Framework for Infrared Small Target Detection with Single Point Supervision

**会议**: ICCV 2025  
**arXiv**: [2412.11154](https://arxiv.org/abs/2412.11154)  
**代码**: [github.com/YuChuang1205/PAL](https://github.com/YuChuang1205/PAL)  
**领域**: 其他  
**关键词**: 红外小目标检测, 单点监督, 渐进式主动学习, 课程学习, 伪标签演化  
**网页版**: [https://papernotes.org/ICCV2025/object_detection/from_easy_to_hard_progressive_active_learning_framework_for_infrared_small_targe/](https://papernotes.org/ICCV2025/object_detection/from_easy_to_hard_progressive_active_learning_framework_for_infrared_small_targe/)  

## 一句话总结

提出渐进式主动学习（PAL）框架，通过"模型预启动→模型增强→模型精炼"三阶段训练策略，驱动红外小目标检测网络从易到难地主动识别和学习困难样本，在单点监督条件下显著缩小了与全监督方法之间的性能差距（IoU 提升 8.53%–29.1%）。

## 研究背景与动机

### 问题定义

单帧红外小目标（SIRST）检测是红外成像系统的关键技术，广泛应用于交通分析、环境观测和海上辅助等领域。然而：
- 红外小目标尺寸小、缺乏内在特征、标注数据不足
- 像素级密集标注代价昂贵
- 需要在单点监督条件下实现高性能检测

### 已有方法的不足

现有 LESPS（Label Evolution with Single Point Supervision）框架存在三个关键问题：

**训练不稳定**：直接使用所有带点标签的样本进行训练，低性能模型在早期可能产生错误的标签演化

**标签过度演化**：演化区域膨胀后无法收缩，导致目标标注区域持续扩大，偏离真实目标

**网络性能受限**：框架难以充分发挥嵌入网络的检测性能，单点监督与全监督之间存在巨大性能差距

### 核心动机

**关键洞察**：受生物体逐步适应环境并持续积累知识的启发——优秀的学习过程应当从易到难，且需考虑当前学习者（模型）的学习能力，而不是直接将所有任务（样本）一视同仁。具体到 SIRST 检测：
- 一些目标区域可被传统方法检测到（简单样本），应先用于建立基础能力
- 随着模型能力增强，再逐步引入更困难的样本
- 伪标签应被持续精炼，且需控制演化的膨胀与收缩平衡

## 方法详解

### 整体框架

PAL 框架将训练过程分为三个阶段（总训练 epochs 按 0.0–0.2、0.2–0.8、0.8–1.0 划分）：
1. **模型预启动**（0–20%）：自动选择简单样本，建立基础检测能力
2. **模型增强**（20%–80%）：渐进式引入困难样本，同时精炼伪标签
3. **模型精炼**（80%–100%）：充分学习所有样本，进一步精炼伪标签

### 关键设计

#### 1. **模型预启动（Model Pre-start）与 EPG 策略**

- **功能**：自动选择一部分简单样本并生成高质量伪标签，让模型在训练初期获得基础的任务特定学习能力
- **核心思路**：提出简单样本伪标签生成（EPG）策略：
  1. 以点标签为中心处理局部图像块（而非整幅图像），减少背景干扰
  2. 使用高斯滤波抑制噪声 → Canny 算子提取目标轮廓 → 形态学闭运算填充轮廓
  3. 利用点标签评估连通区域：包含标签点且面积低于阈值的区域视为正确检测，其余视为误检
  4. 计算目标级召回率 $\geq 0.8$ 的样本为简单样本，其余为困难样本
  5. 将简单样本的分割结果叠加到纯黑背景上生成伪标签，同时添加点标签补偿漏检

- **设计动机**：未训练的模型犹如新生儿，具有潜力但需要简单知识作为起步。直接使用所有弱标注样本训练会导致不稳定和低精度；先用简单样本建立基础能力可避免困难样本在早期引入过多噪声。

#### 2. **精细双更新策略（Fine Dual-Update Strategy）**

- **功能**：在模型增强阶段，既动态引入新的困难样本，又持续精炼已有伪标签
- **核心思路**：包含粗外更新（COU）和细内更新（FIU）两个互补操作

**粗外更新（COU）**：评估准备池中困难样本，将满足条件的样本转移到训练池
- 对模型的预测结果计算漏检率 $R_m$ 和误检率 $R_f$
- 当 $R_m \leq T_m$ 且 $R_f \leq T_f$ 时，样本被视为"可识别"，转移到训练池：

$$S = \begin{cases} I \in \text{Easy Sample} & \text{if } R_m \leq T_m \text{ \& } R_f \leq T_f \\ I \in \text{Hard Sample} & \text{otherwise} \end{cases}$$

- 消除与真实点标签无交集的预测目标区域（假阳性消除）：

$$\hat{P}_b = P_b \setminus \{A_f \in P_b | \text{Intersection}(A_f, L_{\text{true}}) = \emptyset\}$$

**细内更新（FIU）**：对训练池中所有样本的伪标签进行迭代精炼
- 候选区域提取：使用自适应阈值从预测结果中提取局部候选区域

$$T_{\text{adapt}} = \max(P_n^i) \cdot (T_b + k(1 - T_b) \cdot L_n^i / (hwr))$$

- 假区域消除：去除与伪标签中心无交集的候选区域
- 伪标签更新（引入衰减因子）：

$$L_{n+1} = \lambda L_n \odot (1 - N_n) + \frac{L_n + P_n}{2} \odot N_n$$

其中 $\lambda$ 为衰减因子，$N_n$ 为候选区域掩码

- **设计动机**：现有方法仅做标签演化，缺乏对样本难度的考量。COU 让模型渐进式地"主动"选择力所能及的困难样本学习；FIU 利用模型增强后的能力持续精炼伪标签。衰减因子 $\lambda$ 解决了标签过度演化问题，使目标标注区域在膨胀与收缩之间达到动态平衡。

#### 3. **边缘增强难例挖掘（EEDM）损失**

- **功能**：引导网络关注边缘像素和难以检测的目标区域
- **核心思路**：EEDM 损失包含两部分——边缘像素增强（加权边缘像素的损失）和难像素挖掘（过滤较大损失的像素），缓解正负像素不平衡问题
- **设计动机**：红外小目标缺乏内在特征，边缘信息和难例是提升检测精度的关键

### 损失函数 / 训练策略

- 使用 EEDM 损失（边缘增强 + 难例挖掘）
- AdamW 优化器，初始学习率 $1 \times 10^{-3}$，batch size 16
- 总训练 400 epochs，三阶段划分：预启动 0–80 epochs，增强 80–320 epochs，精炼 320–400 epochs
- COU 和 FIU 的周期设为 5 个 epochs
- $T_m$ 从初始 0.2 线性增长到 1.0

## 实验关键数据

### 主实验

**SIRST3 数据集上不同网络 + PAL vs LESPS 的性能对比（Coarse 点标签）**：

| 嵌入网络 | 方法 | IoU(%) | nIoU(%) | Pd(%) | Fa(×10⁻⁶) |
|---------|------|--------|---------|-------|-----------|
| ACM | Full Supervision | 64.93 | 64.89 | 94.88 | 20.97 |
| ACM | LESPS | 37.42 | 35.20 | 84.12 | 50.13 |
| ACM | **PAL (Ours)** | **51.51** | **54.07** | **92.89** | **39.18** |
| DNANet | Full Supervision | 81.96 | 85.90 | 97.54 | 9.11 |
| DNANet | LESPS | 57.52 | 55.09 | 91.30 | 19.04 |
| DNANet | **PAL (Ours)** | **67.20** | **70.20** | **96.15** | **10.86** |
| MSDA-Net | Full Supervision | 83.46 | 85.97 | 97.41 | 17.15 |
| MSDA-Net | LESPS | 46.26 | 45.73 | 85.38 | 36.16 |
| MSDA-Net | **PAL (Ours)** | **69.38** | **71.55** | **97.41** | **16.34** |

### 消融实验

**各组件贡献分析**（基于代表性网络在 SIRST3 上的表现）：

| 配置 | 关键变化 | 说明 |
|------|---------|------|
| 无模型预启动 | IoU 显著下降 | 早期直接用所有样本导致训练不稳定 |
| 无 COU（粗外更新） | IoU 下降 | 缺少渐进引入困难样本的机制 |
| 无 FIU（细内更新） | 精度降低 | 伪标签无法被持续精炼 |
| 无衰减因子 λ | 标签过度演化 | 目标区域持续膨胀无法回缩 |
| 完整 PAL | 最优性能 | 各组件互补，缺一不可 |

**与全监督的差距对比**：

| 网络 | LESPS-IoU | PAL-IoU | Full-IoU | PAL vs LESPS 提升 | PAL vs Full 差距 |
|------|----------|---------|----------|-----------------|----------------|
| ACM | 37.42 | 51.51 | 64.93 | +14.09 | -13.42 |
| ALCNet | 45.30 | 57.11 | 65.69 | +11.81 | -8.58 |
| DNANet | 57.52 | 67.20 | 81.96 | +9.68 | -14.76 |
| MSDA-Net | 46.26 | 69.38 | 83.46 | +23.12 | -14.08 |

### 关键发现

1. **PAL 显著优于 LESPS**：在所有嵌入网络上 IoU 提升 8.53%–29.1%，曲线趋势与全监督基本一致
2. **有效缩小与全监督的差距**：PAL 为单点监督和全监督之间搭建了高效稳定的桥梁
3. **衰减因子至关重要**：没有衰减因子时，LESPS 框架的标签区域在膨胀后无法收缩，PAL 引入衰减因子有效解决了这一问题
4. **通用性强**：PAL 可以适配所有现有 SIRST 检测网络（ACM、ALCNet、MLCL-Net、DNANet 等共 8 个网络），无需修改网络架构
5. **在三个独立数据集上一致有效**：NUAA-SIRST、NUDT-SIRST 和 IRSTD-1K 上均取得了 SOTA 结果

## 亮点与洞察

1. **从易到难的课程学习思想**：首次将自动课程学习引入单点监督 SIRST 检测，设计了适配单点标签的难度衡量器和训练调度器
2. **EPG 策略的巧妙之处**：利用红外小目标"高亮度"的领域先验，结合传统图像处理方法（高斯滤波+Canny+形态学）自动选择简单样本，不需要任何手工标注
3. **双更新策略的互补性**：COU 负责"扩展"——引入新样本；FIU 负责"精炼"——改善已有标签，两者协同工作
4. **衰减因子的洞察**：发现标签演化中目标区域"只膨胀不收缩"的问题并提出解决方案，这是对 LESPS 框架的关键改进
5. **即插即用**：PAL 是端到端框架，可直接适配现有 SIRST 检测网络，实用性强

## 局限与展望

1. **EPG 依赖领域先验**：高斯滤波 + Canny 的组合假设目标具备高亮度特性，在复杂背景或低对比度场景下可能失效
2. **阈值设置**：$T_m$、$T_f$、$T_b$ 等多个阈值需要人工设定，虽然论文给出了合理的设置依据，但不同场景可能需要调整
3. **固定的阶段划分**：三个阶段的比例（20%–60%–20%）是固定的，自适应的阶段划分可能更好
4. **仅限单帧检测**：未利用时序信息，将 PAL 扩展到视频序列检测可能带来进一步提升
5. **计算开销**：COU 和 FIU 的周期执行增加了训练时间，特别是在大规模数据集上

## 相关工作与启发

- 与 LESPS 的本质区别：LESPS 对所有样本做均等的标签演化，PAL 则根据样本难度和模型能力做差异化处理
- 与自动课程学习的关系：相较于现有自动 CL 方法关注全监督场景，PAL 是首次探索其在单点监督任务中的应用
- EPG 策略启发：传统图像处理方法虽然不鲁棒，但可以作为深度学习的"引导者"来筛选简单样本

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 课程学习与单点监督 SIRST 检测的结合新颖，EPG 和双更新策略设计巧妙
- **实验充分度**: ⭐⭐⭐⭐⭐ — 8 个嵌入网络 × 4 个数据集的全面评估，消融实验详尽
- **写作质量**: ⭐⭐⭐⭐ — 方法描述清晰，类比生物学习过程帮助理解动机
- **价值**: ⭐⭐⭐⭐ — 为弱监督小目标检测提供了高效稳定的训练框架，即插即用的设计增强了实用性

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Rethinking Evaluation of Infrared Small Target Detection](../../NeurIPS2025/object_detection/rethinking_evaluation_of_infrared_small_target_detection.md)
- [\[CVPR 2026\] Target-Aware Invertible Encoder with Reconstruction Guidance for Infrared Small Target Detection](../../CVPR2026/object_detection/target-aware_invertible_encoder_with_reconstruction_guidance_for_infrared_small_.md)
- [\[CVPR 2025\] Small Target Detection Based on Mask-Enhanced Attention Fusion of Visible and Infrared Remote Sensing Images](../../CVPR2025/object_detection/small_target_detection_based_on_mask-enhanced_attention_fusion_of_visible_and_in.md)
- [\[CVPR 2026\] CHAL: Causal-guided Hierarchical Anomaly-aware Learning for Moving Infrared Small Target Detection](../../CVPR2026/object_detection/chal_causal-guided_hierarchical_anomaly-aware_learning_for_moving_infrared_small.md)
- [\[ICCV 2025\] Uncertainty-Aware Gradient Stabilization for Small Object Detection](uncertainty-aware_gradient_stabilization_for_small_object_detection.md)

</div>

<!-- RELATED:END -->
