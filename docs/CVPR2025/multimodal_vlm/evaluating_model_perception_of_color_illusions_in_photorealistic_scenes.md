---
title: >-
  [论文解读] Evaluating Model Perception of Color Illusions in Photorealistic Scenes
description: >-
  [CVPR 2025][多模态VLM][颜色错觉] 本文提出了一套自动化框架生成包含 19,000 张真实感颜色错觉图像的 RCID 数据集，首次系统性揭示了 VLM 确实存在类人的颜色感知偏差，并通过混合训练方法使模型能同时理解人类感知和真实像素值。 领域现状：颜色错觉是人类视觉系统中被广泛研究的现象——我们感知到的颜色会…
tags:
  - "CVPR 2025"
  - "多模态VLM"
  - "颜色错觉"
  - "视觉感知"
  - "VLM 评估"
  - "人类视觉偏差"
  - "感知对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/multimodal_vlm/evaluating_model_perception_of_color_illusions_in_photorealistic_scenes/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/multimodal_vlm/evaluating_model_perception_of_color_illusions_in_photorealistic_scenes/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Evaluating Model Perception of Color Illusions in Photorealistic Scenes

**会议**: CVPR 2025  
**arXiv**: [2412.06184](https://arxiv.org/abs/2412.06184)  
**代码**: [https://github.com/mao1207/RCID](https://github.com/mao1207/RCID)  
**领域**: 多模态VLM  
**关键词**: 颜色错觉、视觉感知、VLM 评估、人类视觉偏差、感知对齐  
**网页版**: [https://papernotes.org/CVPR2025/multimodal_vlm/evaluating_model_perception_of_color_illusions_in_photorealistic_scenes/](https://papernotes.org/CVPR2025/multimodal_vlm/evaluating_model_perception_of_color_illusions_in_photorealistic_scenes/)  

## 一句话总结

本文提出了一套自动化框架生成包含 19,000 张真实感颜色错觉图像的 RCID 数据集，首次系统性揭示了 VLM 确实存在类人的颜色感知偏差，并通过混合训练方法使模型能同时理解人类感知和真实像素值。

## 研究背景与动机

**领域现状**：颜色错觉是人类视觉系统中被广泛研究的现象——我们感知到的颜色会受到周围环境、光照条件、条纹图案等因素的影响，与实际像素值不一致。随着 VLM 在各类视觉任务上表现出越来越接近人类的行为，一个自然的问题产生了：VLM 是否也会像人类一样被颜色错觉欺骗？

**现有痛点**：已有研究（如 IllusionVQA、GVIL）尝试回答这一问题，但存在关键缺陷：(1) 测试图像来自互联网，数量有限且大部分是经典错觉图（60%+ 是知名例子），VLM 很可能通过训练记忆了这些图像的"正确"答案而非真正感知错觉；(2) 简单形状组合的图像无法反映真实场景中的错觉；(3) 样本量不足以支持深入的影响因素分析。

**核心矛盾**：需要大规模、真实感、且模型从未见过的错觉图像来进行公平测试，但人工制作这样的图像成本极高。

**本文目标** (1) 如何自动化生成大规模真实感错觉图像？ (2) VLM 是否真的被颜色错觉欺骗，还是只是在猜测？ (3) 错觉的成因是什么——来自视觉系统、先验知识、还是两者兼有？ (4) 能否训练模型同时理解人类感知和像素真值？

**切入角度**：作者利用 ControlNet 将简单的几何错觉图案转化为真实感场景图像，保持错觉效果的同时获得真实感外观。通过程序化生成和人类验证的组合，构建了一个规模化、可控的评测数据集。

**核心 idea**：通过 ControlNet 将程序化生成的简单错觉图像映射为真实感场景，构建 19K 规模的 RCID 数据集，系统性揭示 VLM 的颜色感知偏差并提出混合训练方法。

## 方法详解

### 整体框架

整体流程分为三步：(1) 图像生成——程序化生成简单错觉图 → ControlNet 转为真实感图像（对比和条纹错觉）或直接对 COCO 图像施加滤镜（滤镜错觉）；(2) 问题生成——GPT-4o 根据图像内容生成颜色判断问题；(3) 人类验证——通过 Prolific 平台收集 241 名参与者的反馈，验证图像是否真正包含错觉。

### 关键设计

1. **ControlNet 驱动的真实感错觉图像生成**:

    - 功能：将简单几何错觉图转化为真实场景中的颜色错觉
    - 核心思路：首先在 COCO 2017 上训练 ControlNet，学习从 10×10 颜色网格到真实图像的映射。训练时将图像量化为颜色网格 $G_{x,y} = \frac{1}{|R_{x,y}|}\sum_{p \in R_{x,y}} I(p)$，以此为条件输入训练扩散模型。推理时，用程序化函数生成包含特定亮度差的简单色块图（对比错觉：不同亮度的背景 + 相同颜色的前景方块），或交替色带图（条纹错觉），再通过训练好的 ControlNet 生成真实感图像
    - 设计动机：直接在真实图像中嵌入受控的颜色错觉极为困难，而 ControlNet 允许精确控制颜色分布的同时生成高质量真实场景。程序化生成确保了可控性和可扩展性

2. **三类颜色错觉的系统化构建**:

    - 功能：覆盖三种主要颜色错觉机制，每类配有对照组
    - 核心思路：**对比错觉**——在亮暗不同的背景上放置相同颜色的前景物体，人类会感知前景颜色不同。用 $p(C, \mu) = (r \cdot \mu, g \cdot \mu, b \cdot \mu)$ 控制亮度。**条纹错觉**——彩色条纹与黑色条纹交替，影响对背景颜色的感知。**滤镜错觉**——对 COCO 图像应用对比色滤镜（在 HSV 空间移动色相），使实际不存在某种颜色的像素但人类仍能感知到该颜色。每类错觉均生成对照组（无错觉版本）用于基准比较
    - 设计动机：单一类型的错觉无法全面评估 VLM 的颜色感知。三种类型分别测试了亮度对比、空间频率干扰、色彩恒常性三种不同的感知机制

3. **人类验证与数据集构建**:

    - 功能：确保生成的错觉图像确实能欺骗人类
    - 核心思路：在 Prolific 平台招募 241 名参与者，每张图像分配 5 人评判。若 ≥3 人被欺骗则标记为错觉图像；若 5 人全部给出正确像素值答案则归入对照组。经过筛选后 Fleiss' kappa 从 0.648 提升至 0.806。最终数据集 RCID 包含 19,000 张图像（8,000 对比 + 9,000 条纹 + 2,000 滤镜），训练/验证/测试各占 9,500/4,750/4,750
    - 设计动机：程序化生成的理论错觉图像不一定在真实感转化后仍保持错觉效果，人类验证是确保数据质量的必要步骤

### 损失函数 / 训练策略

对 VLM 的评估采用 fine-tune → test 的范式：先在非错觉图像上微调模型提升基本颜色比较能力（>75% 准确率），然后在错觉图像上测试。混合训练方法将"基于像素值"和"基于人类感知"两种问答对混合训练，使模型学会根据提示区分两种回答模式。

## 实验关键数据

### 主实验

| 模型 | 非错觉准确率 | 对比错觉 Human-like 率 | 条纹错觉 Human-like 率 | 滤镜错觉 Human-like 率 |
|------|------------|----------------------|----------------------|----------------------|
| LLaVA-1.5 (7B) | >75% | 41.2% | 35.2% | 67.8% |
| InternVL2 | >75% | ~35% | ~30% | ~60% |
| CogVLM | >75% | ~38% | ~33% | ~65% |

所有 VLM 均在错觉图像上表现出显著的准确率下降，且部分响应呈现类人的感知偏差，但也有大量响应既不符合像素值也不符合人类感知（N/A 类别），说明模型的颜色感知并不完全类人。

### 消融实验

| 训练策略 | 对比错觉 No-Illusion 率 (像素提示) | 对比错觉 Human-like 率 (感知提示) |
|---------|----------------------------------|--------------------------------|
| LLaVA baseline | 35.4% | 37.4% |
| 混合训练 (Ours) | **83.9%** | **79.0%** |

混合训练使模型能根据不同提示切换回答模式：被问"基于像素值"时准确率从 35.4% 提升至 83.9%；被问"基于人类感知"时 Human-like 率从 37.4% 提升至 79.0%。

### 关键发现

- **所有 VLM 都会被颜色错觉影响**，但影响模式与人类不完全一致——大量响应属于 N/A（既非像素值也非人类感知）
- **模型越大越容易被欺骗**：OFA 系列中，模型规模增大时 Human-like 率上升、No-Illusion 率下降，暗示大模型学到了更多类似人类的感知偏差
- **纯视觉模型也受影响**：ResNet、ViT、VGG 等在错觉图像上准确率普遍下降，说明感知偏差部分来自视觉编码器本身
- **先验知识放大错觉效应**：复杂场景中的错觉比简单物体更容易欺骗模型和人类；语言中颜色词的描述多样性越高，模型对该颜色的辨别力越强
- **前景-背景颜色越接近，对比错觉越强**；条纹数量越多，条纹错觉越强——这些趋势在人类和 VLM 间保持一致

## 亮点与洞察

- **ControlNet 作为错觉图像生成器的创意应用**：程序化控制颜色分布 + 扩散模型生成真实感外观的两段式方法，既保证了实验可控性又获得了前所未有的规模。这种"受控属性 → 真实感图像"的范式可迁移到其他感知测试场景（深度错觉、运动错觉等）
- **揭示了 VLM 感知偏差的双重来源**：证明偏差部分来自视觉编码器（bottom-up），部分来自语言先验知识（top-down），与经典人类视觉理论的"bottom-up vs top-down"框架形成有趣映射
- **混合训练方法实用价值高**：使模型能根据用户意图灵活切换"理解人类感知"和"报告像素真值"两种模式，在医学图像分析（需要像素准确性）和人机交互（需要理解人类感知）等场景有直接应用价值

## 局限与展望

- **仅覆盖颜色错觉**：未涉及形状错觉（如 Müller-Lyer）、运动错觉、深度错觉等其他重要类型，评估的全面性有限
- **ControlNet 生成可能引入 artifacts**：真实感转化过程中颜色可能发生微妙漂移，影响错觉效果的精确控制
- **人类验证样本量有限**：每张图像仅 5 人评判，对于接近阈值的边界案例可能分类不稳定
- **闭源模型测试不足**：GPT-4o 和 Gemini 仅在附录中简要报告，主要结论基于开源模型

## 相关工作与启发

- **vs IllusionVQA (Shahgir et al., 2024)**：IllusionVQA 使用网络收集的经典错觉图像，60% 为知名案例，VLM 可能记忆了答案。本文通过自动化生成全新图像解决了数据污染问题，且规模大 10 倍以上
- **vs GVIL (2024)**：GVIL 也研究 VLM 的视觉错觉感知，但使用简单形状组合作为测试图像。本文的真实感图像更能反映现实场景中的感知挑战
- **vs Gomez-Villa et al. (2019, 2020)**：早期工作证明 CNN 在简单错觉图像上存在感知偏差，但局限于重建任务和简单图像。本文将这一研究扩展到 VLM 时代和真实感场景

## 评分

- 新颖性: ⭐⭐⭐⭐ 首个大规模真实感颜色错觉数据集和系统性 VLM 感知评估
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖多种 VLM、分析多个影响因素（模型大小、图像结构、提示方式、语言差异），极为全面
- 写作质量: ⭐⭐⭐⭐ 结构清晰、图表丰富、分析深入
- 价值: ⭐⭐⭐⭐ 为理解 VLM 的感知特性提供了重要工具和洞察，在安全关键领域（医学、自动驾驶）有警示意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Do VLMs Perceive or Recall? Probing Visual Perception vs. Memory with Classic Visual Illusions](../../CVPR2026/multimodal_vlm/do_vlms_perceive_or_recall_probing_visual_perception_vs_memory_with_classic_visu.md)
- [\[NeurIPS 2025\] Evaluating Multimodal Large Language Models on Core Music Perception Tasks](../../NeurIPS2025/multimodal_vlm/evaluating_multimodal_large_language_models_on_core_music_perception_tasks.md)
- [\[CVPR 2025\] CodePercept: Code-Grounded Visual STEM Perception for MLLMs](codepercept_code-grounded_visual_stem_perception_for_mllms.md)
- [\[CVPR 2025\] Revisiting Model Stitching in the Foundation Model Era](revisiting_model_stitching_in_the_foundation_model_era.md)
- [\[CVPR 2025\] Evaluating Vision-Language Models as Evaluators in Path Planning](evaluating_vision-language_models_as_evaluators_in_path_planning.md)

</div>

<!-- RELATED:END -->
