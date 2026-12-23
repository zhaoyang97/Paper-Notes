---
title: >-
  [论文解读] DynRefer: Delving into Region-level Multimodal Tasks via Dynamic Resolution
description: >-
  [CVPR 2025][多模态VLM][区域级理解] 模拟人眼"注视+扫视"的动态分辨率机制，围绕目标区域构建多层嵌套视图并在训练时随机采样、推理时根据任务或图像先验选择性组合，以 4.2B 参数在区域描述、属性检测、密集描述等任务上全面超越 7B+ 模型。 领域现状：区域级多模态任务（区域描述、属性检测、区域识别）是 VL…
tags:
  - "CVPR 2025"
  - "多模态VLM"
  - "区域级理解"
  - "动态分辨率"
  - "多视图融合"
  - "人眼注视仿生"
  - "dense captioning"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/multimodal_vlm/dynrefer_delving_into_region-level_multimodal_tasks_via_dynamic_resolution/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/multimodal_vlm/dynrefer_delving_into_region-level_multimodal_tasks_via_dynamic_resolution/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DynRefer: Delving into Region-level Multimodal Tasks via Dynamic Resolution

**会议**: CVPR 2025  
**arXiv**: [2405.16071](https://arxiv.org/abs/2405.16071)  
**代码**: [https://github.com/callsys/DynRefer](https://github.com/callsys/DynRefer)  
**领域**: 多模态VLM  
**关键词**: 区域级理解、动态分辨率、多视图融合、人眼注视仿生、dense captioning  
**网页版**: [https://papernotes.org/CVPR2025/multimodal_vlm/dynrefer_delving_into_region-level_multimodal_tasks_via_dynamic_resolution/](https://papernotes.org/CVPR2025/multimodal_vlm/dynrefer_delving_into_region-level_multimodal_tasks_via_dynamic_resolution/)  

## 一句话总结
模拟人眼"注视+扫视"的动态分辨率机制，围绕目标区域构建多层嵌套视图并在训练时随机采样、推理时根据任务或图像先验选择性组合，以 4.2B 参数在区域描述、属性检测、密集描述等任务上全面超越 7B+ 模型。

## 研究背景与动机

**领域现状**：区域级多模态任务（区域描述、属性检测、区域识别）是 VLM 的重要应用方向。现有方法如 GLaMM、RegionGPT、Alpha-CLIP 等使用固定分辨率处理目标区域，将裁剪的区域图或全图统一送入视觉编码器。

**现有痛点**：不同任务对区域周围上下文信息的需求差异很大——属性检测需要聚焦区域本身的细节（如颜色、纹理），而区域描述需要一定的上下文来理解空间关系和场景语义。固定分辨率策略无法同时满足这两种需求：裁剪太紧丢失上下文，裁剪太宽引入无关噪声。

**核心矛盾**：区域级任务中"细节关注"和"上下文理解"之间的矛盾——人眼通过注视点的高分辨率区域和外围的低分辨率区域自然地解决这个问题，但现有模型缺乏这种自适应能力。

**本文目标** 让模型像人眼一样根据任务需要动态调整对目标区域的"观看方式"——需要细节时聚焦，需要上下文时拉远。

**切入角度**：围绕目标区域用插值系数 $t \in [0,1]$ 构建多个嵌套视图（$t=0$ 是仅区域，$t=1$ 是全图），训练时随机采样模拟动态注视，推理时根据任务类型或图像信息量选择最优视图组合。

**核心 idea**：用多层嵌套视图的随机采样训练 + 选择性推理替代固定分辨率区域处理，实现任务自适应的动态分辨率区域理解。

## 方法详解

### 整体框架
输入为图像 + 目标区域 bounding box。围绕区域构建多个嵌套视图（不同缩放级别），每个视图 resize 到 224×224 后经冻结 ViT 编码，通过 RoI-Align 提取区域表征，经 Align 模块对齐后拼接融合，再通过 Q-Former 压缩成固定长度的区域表征 $x_v$，同时送入三个解码器（标签、对比、LLM）对齐视觉和语言。

### 关键设计

1. **嵌套视图构建与随机采样训练**:

    - 功能：模拟人眼的动态分辨率注视机制
    - 核心思路：用插值系数 $t$ 控制裁剪范围，$t=0$ 给出仅包含目标区域的紧密裁剪，$t=1$ 给出完整图像。训练时随机采样 $n$ 个视图（始终包含 $t_1=0$ 的区域视图），构成多视图输入。这种随机性使模型学会从不同缩放级别提取有用信息
    - 设计动机：固定 2 视图训练的效果不如随机采样（消融实验 line 5 vs 6），因为随机性增加了训练数据多样性，使模型对不同上下文级别更鲁棒

2. **动态卷积空间对齐模块（Align Module）**:

    - 功能：修正不同视图间因裁剪/缩放造成的空间错位
    - 核心思路：将每个视图的区域表征 $r_i$ 与基准视图 $r_1$（$t=0$）拼接，通过卷积计算 2D 偏移图，根据偏移重采样特征。灵感来自动态卷积——通过学习的偏移量自适应地对齐不同缩放级别的特征
    - 设计动机：不同 $t$ 值下同一区域在 224×224 中的位置和尺度完全不同，直接拼接会导致空间语义不对应

3. **选择性多模态推理（Selectively Multimodal Referring）**:

    - 功能：推理时根据先验选择最优视图组合
    - 核心思路：提供两种模式——(1) 任务先验：已知任务类型时，按经验选择最优 $t$ 值（属性检测用 $t_2=0.1$ 紧密视图，描述用 $t_2=0.4-0.5$ 中等上下文）；(2) 图像先验：任务未知时，用感知哈希（pHASH）贪心搜索最大化视图间的信息差异 $\frac{\sum \text{pHASH}(x(t_1)) \oplus \text{pHASH}(x(t_i))}{t_i}$，其中 $1/t_i$ 降权过度上下文化的视图
    - 设计动机：不同任务对上下文的需求不同，推理时自适应选择比统一策略更有效

### 损失函数 / 训练策略
三个解码器联合训练：$D_{tag}$ 用非对称损失做多标签标签预测（4585 个预定义标签）；$D_{rtc}$ 用 Sigmoid 对比损失做区域-文本对齐；$D_{llm}$ 用 FlanT5-XL 做区域描述生成（交叉熵损失）。三者互相增强——消融实验显示去掉任何一个都会降低其余任务的性能。

## 实验关键数据

### 主实验

| 方法 | 参数 | RefCOCOg CIDEr | VG CIDEr | OVAD mAP | COCO Acc |
|------|------|---------------|----------|----------|----------|
| GLaMM | 7.4B | 106.0 | 180.5 | - | - |
| RegionGPT | 7.4B | 109.9 | 145.6 | - | 80.6 |
| ControlCap | 4.2B | 111.4 | 181.9 | - | - |
| Alpha-CLIP | 7.4B | 109.2 | 160.3 | - | - |
| **DynRefer** | **4.2B** | **115.7** | **190.9** | **29.2** | **89.4** |

### 消融实验

| 配置 | OVAD mAP | COCO Acc | VG-COCO mAP | RefCOCOg CIDEr |
|------|----------|----------|-------------|---------------|
| 单裁剪图 | 23.0 | 77.0 | 40.0 | 107.3 |
| 提高分辨率 448 | 22.7 | 81.2 | 41.8 | 113.0 |
| 固定 2 视图 | 25.4 | 85.4 | 45.8 | 114.2 |
| 随机 2 视图 | 26.1 | 87.8 | 46.6 | 114.4 |
| 随机 3 视图+图像先验 | **28.7** | **90.3** | **47.4** | 118.6 |

### 关键发现
- **多视图远优于高分辨率**：从 224→448 提升有限（OVAD 22.7 vs 23.0），但双视图直接跳到 25.4，说明多视角比单视角高分辨率更有效
- **3 视图最优**：2→3 视图显著提升，但 4 视图反而下降——$C_{10}^3$ 的组合空间使表征流形过于复杂难以优化
- **区域基准视图（$t_1=0$）不可或缺**：去掉后 COCO Acc 从 90.3 暴降到 74.0，说明区域本身的细节信息是基础
- **上下文过多有害**：$t_2 > 0.5$ 时所有任务性能下降，属性检测最优 $t_2=0.1$（几乎只看区域），描述最优 $t_2=0.4-0.5$

## 亮点与洞察
- **仿生思路的工程化实现**：人眼注视+扫视的动态分辨率机制被优雅地转化为"嵌套视图+随机采样+选择性推理"，这种仿生设计在 vision backbone 研究中也可以借鉴
- **4.2B 全面击败 7B+ 模型**：证明了智能的输入处理策略比暴力增加模型参数更有效。小模型+好策略 > 大模型+固定策略
- **pHASH 图像先验选择法**：不需要知道任务类型就能自动选择最优视图，实现了真正的任务无关推理

## 局限与展望
- 每个视图都需要独立过一次 ViT 编码器，3 视图意味着 3× 编码成本，限制了实时应用
- 嵌套视图策略假设目标区域已知（需要 bounding box 输入），无法处理无框区域理解
- 仅用 FlanT5-XL 作为 LLM 骨干，换成更强的 LLM（如 LLaMA-7B）可能进一步提升
- 图像先验的 pHASH 方法较为启发式，可以探索学习的视图选择策略

## 相关工作与启发
- **vs Alpha-CLIP**：Alpha-CLIP 通过 alpha 通道标注区域，仍然是单分辨率输入。DynRefer 的多分辨率策略提供了更丰富的视觉信息
- **vs ControlCap**：ControlCap（同为 4.2B）通过可控描述生成提升质量，DynRefer 从输入端的动态分辨率入手，两者思路正交可以结合
- **vs GLaMM**：GLaMM 是 7.4B 的 grounding 模型，在区域描述上不如 DynRefer 4.2B，说明智能的输入策略可以弥补参数量差距

## 评分
- 新颖性: ⭐⭐⭐⭐ 仿生的动态分辨率概念新颖，嵌套视图+随机采样的实现简洁
- 实验充分度: ⭐⭐⭐⭐⭐ 5 个任务、详尽的消融（18 行对照），每个设计选择都有数据支撑
- 写作质量: ⭐⭐⭐⭐ 方法讲解清晰，仿生动机吸引人，消融表格组织合理
- 价值: ⭐⭐⭐⭐ 对区域级多模态理解有重要贡献，动态分辨率思路可推广到视频理解等领域

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Mimic In-Context Learning for Multimodal Tasks](mimic_in-context_learning_for_multimodal_tasks.md)
- [\[CVPR 2025\] HiFICL: High-Fidelity In-Context Learning for Multimodal Tasks](hificl_high-fidelity_in-context_learning_for_multimodal_tasks.md)
- [\[ICCV 2025\] CLIPSym: Delving into Symmetry Detection with CLIP](../../ICCV2025/multimodal_vlm/clipsym_delving_into_symmetry_detection_with_clip.md)
- [\[CVPR 2025\] VideoGLaMM: A Large Multimodal Model for Pixel-Level Visual Grounding in Videos](videoglamm_a_large_multimodal_model_for_pixel-level_visual_grounding_in_videos.md)
- [\[CVPR 2026\] DRS-GUI: Dynamic Region Search for Training-Free GUI Grounding](../../CVPR2026/multimodal_vlm/drs-gui_dynamic_region_search_for_training-free_gui_grounding.md)

</div>

<!-- RELATED:END -->
