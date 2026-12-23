---
title: >-
  [论文解读] Do Vision-Language Models Have Internal World Models? Towards an Atomic Evaluation
description: >-
  [ACL 2025][多模态VLM][世界模型] 提出基于认知科学的双阶段框架（感知+预测），构建 WM-ABench 大规模基准（23 维度、6 模拟器、10 万+实例），通过 660 组实验系统揭示 15 个 SOTA VLM 在基本世界建模能力上的严重不足。 领域现状：世界模型（WM）使智能体能理解世界状态并预测转变…
tags:
  - "ACL 2025"
  - "多模态VLM"
  - "世界模型"
  - "VLM评估"
  - "感知-预测框架"
  - "直觉物理"
  - "原子化基准"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multimodal_vlm/do_vision-language_models_have_internal_world_models_towards_an_atomic_evaluatio/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multimodal_vlm/do_vision-language_models_have_internal_world_models_towards_an_atomic_evaluatio/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Do Vision-Language Models Have Internal World Models? Towards an Atomic Evaluation

**会议**: ACL 2025  
**arXiv**: [2506.21876](https://arxiv.org/abs/2506.21876)  
**代码**: [项目主页](https://wm-abench.maitrix.org/)  
**领域**: 多模态VLM  
**关键词**: 世界模型, VLM评估, 感知-预测框架, 直觉物理, 原子化基准  
**网页版**: [https://papernotes.org/ACL2025/multimodal_vlm/do_vision-language_models_have_internal_world_models_towards_an_atomic_evaluatio/](https://papernotes.org/ACL2025/multimodal_vlm/do_vision-language_models_have_internal_world_models_towards_an_atomic_evaluatio/)  

## 一句话总结

提出基于认知科学的双阶段框架（感知+预测），构建 WM-ABench 大规模基准（23 维度、6 模拟器、10 万+实例），通过 660 组实验系统揭示 15 个 SOTA VLM 在基本世界建模能力上的严重不足。

## 研究背景与动机

**领域现状**：世界模型（WM）使智能体能理解世界状态并预测转变，是高级审慎推理的基础。最新 VLM（如 OpenAI o3、GPT-4o、Gemini）封装了丰富的世界动态知识，被视为通用世界模型的潜在候选。

**现有痛点**：已有基准从单一维度（如视觉感知、直觉物理）评估 VLM，但**缺乏系统性的原子化评估**。一个鲁棒的世界模型必须整合感知和预测中的多个基本能力，孤立评测只能提供局部视角。

**核心矛盾**：VLM 在某些视觉和数量感知上表现优异，但在空间、时间、运动等基本维度上可能存在致命缺陷——例如几乎所有模型在区分运动轨迹时接近随机。更关键的是，它们可能缺乏解耦的世界表示（如错误地认为蓝色物体比绿色物体移动更快）。

**本文目标**：建立从第一性原理出发的系统化评估框架，全面诊断 VLM 作为世界模型的基本能力及其交互。

**切入角度**：借鉴比较心理学和认知科学中关于动物/人类认知的研究，将世界模型的功能分解为感知和预测两个阶段，每个阶段下设多个正交的子维度。

**核心 idea**：用认知科学启发的双阶段框架（5 维感知 + 3 维预测 = 23 细粒度维度），通过模拟器中的受控反事实实验，原子化诊断 VLM 的世界建模能力。

## 方法详解

### 整体框架

**双阶段概念框架**：

**阶段一：感知（Perception）** — 从多感官线索中提取和组织关键信息
- **空间**：位置（position）、延展（extension）、关系（relations）
- **时间**：位置、延展、关系
- **运动**：方向（direction）、速度（speed）、轨迹（trajectory）
- **数量**：离散（discrete）、连续（continuous）、关系（relations）
- **视觉**：颜色（color）、形状（shape）、材质（material）

**阶段二：预测（Prediction）** — 基于感知表示预测未来状态
- **机械模拟（Mechanistic Simulation）**：直觉物理动力学和意图性行为的因果理解
- **传递推理（Transitive Inference）**：多步预测，链接中间状态
- **组合推理（Compositional Inference）**：合并已知机制预测新组合的结果

### 关键设计

**6 个模拟环境**：
1. **CARLA**（自动驾驶）
2. **Habitat**（室内导航/操作）
3. **ManiSkill**（机器人操作）
4. **ThreeDWorld (TDW)**（3D 物理世界）
5. **PHYRE/Physion**（直觉物理）

**受控反事实生成**：通过两种方式生成困难负样本：
- **反事实动作**：固定正确前状态，扰动动作 → $(S_t^*, a', S_{t+1}')$
- **反事实前状态**：固定正确动作，扰动前状态 → $(S_t', a^*, S_{t+1}'')$

生成的错误选项与正确状态视觉高度相似，要求模型具有真正的世界动态理解才能区分。

**人类基线验证**：测量人类性能以确保问题的公平性和可解性。

### 评估指标

所有任务均为多选题，使用准确率作为评估指标。

## 实验关键数据

### 感知阶段主实验（准确率 %）

**空间和时间感知**：

| 模型 | 空间关系(Mani) | 空间关系(TDW) | 时间位置(Mani) | 时间位置(TDW) |
|------|---------------|---------------|---------------|---------------|
| OpenAI o3 | **88.0** | **88.0** | **60.0** | **72.0** |
| Gemini-2.5-pro | 97.0 | 90.0 | 54.0 | 65.0 |
| GPT-4.5 | 72.0 | 79.0 | 47.0 | 66.0 |
| QWen2.5-VL-72b | 57.8 | 70.6 | 48.4 | 52.9 |
| 随机基线 | 25.0 | 25.0 | 33.3 | 33.3 |
| **人类** | 90.0 | 100.0 | 80.0 | 82.0 |

**运动感知**（最弱维度）：

| 模型 | 速度(Mani) | 速度(TDW) | 方向(Mani) | 方向(TDW) | 轨迹(Mani) | 轨迹(TDW) |
|------|-----------|-----------|-----------|-----------|-----------|-----------|
| OpenAI o3 | 27.0 | 63.0 | 89.0 | 100.0 | 83.0 | 89.0 |
| 最佳开源 | 47.6 | 74.7 | 85.4 | 85.4 | 71.1 | 84.4 |
| 随机 | 33.3 | 33.3 | 25.0 | 25.0 | 25.0 | 25.0 |
| **人类** | 84.0 | 90.0 | 100.0 | 98.0 | 96.0 | 98.0 |

**关键发现：几乎所有模型在运动轨迹区分上接近随机**（尤其 Mani 环境中的速度仅 ~25-48%）。

### 预测阶段

| 模型 | 直觉物理 | 导航 | 操作 | 传递推理 | 组合推理 |
|------|---------|------|------|---------|---------|
| OpenAI o3 | 48.0-70.0 | 85.0-90.0 | 83.0-89.0 | 85.0-96.0 | 93.0-92.0 |
| Gemini-2.5-pro | 36.0-51.0 | 81.0-92.0 | 46.0-60.0 | 81.0-89.0 | 92.0-93.0 |
| 多数模型 | 24-36 | 57-84 | 25-52 | 31-81 | 49-77 |
| 随机 | 25.0 | 25.0 | 25.0 | 25.0-50.0 | 33.3 |
| **人类** | 76.0-100.0 | 98.0-100.0 | 96.0-98.0 | 98.0 | 98.0-100.0 |

### 解耦分析——关键洞察

**VLM 缺乏独立的世界表示**：
- 某些模型倾向于认为**蓝色物体比绿色物体移动更快**
- 改变物体颜色会导致模型错误感知尺寸
- 这揭示了 VLM 学到的是虚假的跨维度关联，而非解耦的世界表示

### 关键发现

1. **视觉和数量感知较强**（颜色识别 ~95-100%），但**空间、时间、运动感知严重不足**
2. **物理因果知识薄弱**：直觉物理任务大多接近随机
3. **传递和组合推理有限**：多步预测准确率急剧下降
4. **闭源模型（尤其 o3）显著领先**，但仍远低于人类
5. **虚假关联普遍**：颜色影响速度判断、尺寸判断等

## 亮点与洞察

- **认知科学驱动的框架设计**：从比较心理学和认知科学出发，系统分解世界模型功能，设计维度保证正交性和实测性
- **受控反事实实验**：通过模拟器精确控制变量，可得出因果结论
- **"解耦缺失"的深刻发现**：VLM 学到的不是独立的物理属性，而是属性间的虚假关联——这对理解 VLM 的内部表示有深远意义
- **规模空前**：23 个细粒度维度、6 个模拟器、660 组实验、15 个 VLM

## 局限与展望

1. 仅覆盖有限的感知维度（未含温度、声音、本体感觉等），可能遗漏重要方面
2. 所有任务基于模拟环境，与真实世界存在域差距
3. 多选题格式可能低估模型的开放式推理能力
4. 子集评估（*标记模型仅用 100 实例）统计显著性较弱
5. 可纵向追踪模型版本更新后世界建模能力的变化

## 相关工作与启发

- **Physion / PHYRE**：专注直觉物理，WM-ABench 扩展到完整的 23 维度框架
- **视频生成世界模型**（Sora 等）直接生成未来帧，而 VLM 通过语言推理预测——两条路径互补
- 启发：(a) VLM 预训练中加入物理模拟数据；(b) 显式的解耦表示学习目标；(c) 细粒度世界模型能力作为 VLM 发展的新 checklist

## 评分

- **新颖性**: ⭐⭐⭐⭐⭐ — 首个从认知科学视角系统化原子评估 VLM 世界建模能力的框架
- **实验充分度**: ⭐⭐⭐⭐⭐ — 15 个模型、6 个模拟器、23 维度、660 组实验+人类基线
- **写作质量**: ⭐⭐⭐⭐ — 框架逻辑严密，但论文较长、信息密度大
- **价值**: ⭐⭐⭐⭐⭐ — 为 VLM 世界建模研究提供系统性诊断工具，"解耦缺失"等发现具有高影响力

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Words or Vision: Do Vision-Language Models Have Blind Faith in Text?](../../CVPR2025/multimodal_vlm/words_or_vision_do_vision-language_models_have_blind_faith_in_text.md)
- [\[CVPR 2025\] Taxonomy-Aware Evaluation of Vision-Language Models](../../CVPR2025/multimodal_vlm/taxonomy-aware_evaluation_of_vision-language_models.md)
- [\[ACL 2025\] SPHERE: Unveiling Spatial Blind Spots in Vision-Language Models Through Hierarchical Evaluation](sphere_unveiling_spatial_blind_spots_in.md)
- [\[NeurIPS 2025\] JailBound: Jailbreaking Internal Safety Boundaries of Vision-Language Models](../../NeurIPS2025/multimodal_vlm/jailbound_jailbreaking_internal_safety_boundaries_of_vision-language_models.md)
- [\[NeurIPS 2025\] Adapting Vision-Language Models for Evaluating World Models](../../NeurIPS2025/multimodal_vlm/adapting_visionlanguage_models_for_evaluating_world_models.md)

</div>

<!-- RELATED:END -->
