---
title: >-
  [论文解读] MarineInst: A Foundation Model for Marine Image Analysis with Instance Visual Description
description: >-
  [ECCV 2024][自监督学习][海洋图像分析] 本文提出MarineInst，一个面向海洋图像分析的基础模型，能够同时输出实例掩码和语义描述；并构建了MarineInst20M——迄今最大的海洋图像数据集（2000万张），支持从图像级场景理解到区域级实例理解的多层次海洋视觉分析任务。 领域现状：大规模基础模型（如SAM…
tags:
  - "ECCV 2024"
  - "自监督学习"
  - "海洋图像分析"
  - "基础模型"
  - "实例分割"
  - "视觉描述"
  - "大规模数据集"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ECCV2024/self_supervised/marineinst_a_foundation_model_for_marine_image_analysis_with_instance_visual_des/)  
📖 在 [papernotes.org](https://papernotes.org/ECCV2024/self_supervised/marineinst_a_foundation_model_for_marine_image_analysis_with_instance_visual_des/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MarineInst: A Foundation Model for Marine Image Analysis with Instance Visual Description

**会议**: ECCV 2024  
**代码**: [https://marineinst.hkustvgd.com](https://marineinst.hkustvgd.com)  
**领域**: 自监督学习 / 基础模型  
**关键词**: 海洋图像分析, 基础模型, 实例分割, 视觉描述, 大规模数据集  
**网页版**: [https://papernotes.org/ECCV2024/self_supervised/marineinst_a_foundation_model_for_marine_image_analysis_with_instance_visual_des/](https://papernotes.org/ECCV2024/self_supervised/marineinst_a_foundation_model_for_marine_image_analysis_with_instance_visual_des/)  

## 一句话总结
本文提出MarineInst，一个面向海洋图像分析的基础模型，能够同时输出实例掩码和语义描述；并构建了MarineInst20M——迄今最大的海洋图像数据集（2000万张），支持从图像级场景理解到区域级实例理解的多层次海洋视觉分析任务。

## 研究背景与动机

**领域现状**：大规模基础模型（如SAM、CLIP、GPT-4V）在通用视觉任务上取得了显著进展，但在海洋领域的应用极为有限。海洋生态系统覆盖地球面积的70%以上，包含大量需要监测和分析的生物和地貌，但海洋视觉分析仍然严重依赖人工标注和领域特定的小模型。

**现有痛点**：（1）**数据稀缺**：相比陆地图像（ImageNet、COCO等拥有数百万标注），海洋图像的标注数据极度匮乏，已有的海洋数据集规模小且覆盖物种有限；（2）**域差距大**：海洋图像在光照（水下散射、色彩偏移）、视角（俯瞰、水下、远距离）、内容（生物形态多样、背景复杂）等方面与通用图像差异显著，直接使用现有基础模型效果不佳；（3）**现有模型局限**：SAM虽能产出掩码但缺少语义信息；CLIP提供图像级理解但无法做像素级分割；多模态LLM如LLaVA局限于图像级场景描述。没有一个模型能同时提供实例级的掩码和语义描述。

**核心矛盾**：海洋视觉分析需要同时具备精确的实例分割能力和丰富的语义理解能力，但现有基础模型要么只能做分割（无语义），要么只能做图像级描述（无实例级定位），且都在海洋域上泛化不良。

**本文目标** （1）如何构建足够大且质量足够高的海洋图像数据集来训练基础模型？（2）如何设计一个能同时输出实例掩码和语义描述的统一模型？（3）如何确保模型在多样的下游海洋分析任务上具有良好的泛化能力？

**切入角度**：作者提出"数据+模型"并重的策略——在数据侧，设计自动化流水线构建大规模海洋数据集MarineInst20M；在模型侧，将实例分割和视觉描述统一为"实例视觉描述"任务，训练一个能同时输出掩码和文字描述的基础模型。

**核心 idea**：构建2000万级海洋图像数据集并训练统一的分割-描述基础模型，实现从图像级到实例级的全方位海洋视觉分析。

## 方法详解

### 整体框架
MarineInst系统包含两大部分：（1）**数据引擎MarineInst20M**——通过半自动流水线收集、清洗、标注2000万张海洋图像，提供实例掩码和多粒度文字描述；（2）**基础模型MarineInst**——基于SAM的分割架构增加语义描述分支，输入海洋图像，输出每个实例的掩码和对应的文字描述（如物种名称、形态特征、行为状态等）。

### 关键设计

1. **二元实例过滤的数据构建流水线（Binary Instance Filtering Pipeline）**:

    - 功能：自动生成高质量的海洋实例分割掩码，解决标注数据稀缺问题
    - 核心思路：采用两阶段策略。第一阶段：使用现有分割模型（SAM）对海洋图像生成候选掩码，但SAM在海洋域上的输出包含大量噪声掩码（如将珊瑚背景误分割、将相邻鱼群合并为一个掩码等）。第二阶段：训练一个二元分类器（Binary Instance Filter），对SAM输出的每个候选掩码判断其是否为有效的单个实例。分类器使用少量人工标注（数千个掩码的"好/坏"标签）训练，但可以处理数百万个候选掩码。通过这个过滤步骤，保留约30%的高质量掩码，淘汰噪声、碎片和合并掩码
    - 设计动机：全人工标注2000万张图像不现实，而直接使用SAM输出质量不够。二元过滤器只需对"好坏"做判断（比从头标注简单得多），且训练数据需求小，是一种高效的质量控制手段

2. **多粒度语义实例描述（Multi-Granularity Instance Captioning）**:

    - 功能：为每个实例掩码生成从粗到细多个粒度的文字描述
    - 核心思路：利用视觉语言模型（VLM，如InstructBLIP）对裁剪出的实例区域生成描述。设计三个粒度级别的prompt：（1）**物种级**——"这是什么海洋生物？"→输出如"黄色小丑鱼"；（2）**属性级**——"描述这个实例的外观特征"→输出如"橙色身体，白色条纹，约10厘米"；（3）**行为级**——"这个实例在做什么？"→输出如"在珊瑚礁中游动觅食"。三个粒度的描述被存储为结构化标注，训练时可以根据下游任务需求选择使用哪个粒度
    - 设计动机：不同的下游任务需要不同粒度的语义信息——物种识别需要类别名，生态研究需要行为描述，生物调查需要详细属性。多粒度描述使一个数据集支持多种任务

3. **统一分割-描述模型架构（Unified Segmentation-Description Architecture）**:

    - 功能：在单个前向传播中同时输出实例掩码和对应的文字描述
    - 核心思路：基于SAM的编码器-解码器架构，增加一个文本解码分支。图像编码器（ViT-H/L）提取视觉特征，掩码解码器保留SAM原有结构产出实例掩码，新增的描述解码器接收与掩码对齐的实例特征（通过ROI Align从掩码区域提取），然后通过自回归文本生成器产出描述文本。两个解码器共享编码器的视觉特征，掩码解码器的输出还通过注意力机制引导描述解码器关注正确的实例区域
    - 设计动机：将分割和描述解耦为两个独立分支，可以复用SAM的强大分割能力，同时通过掩码引导确保描述与正确的实例对齐。这比端到端的多模态LLM方案更可控、更精确

### 损失函数 / 训练策略
总损失包含三项：（1）掩码分割损失（Dice Loss + Focal Loss，沿用SAM的设计）；（2）IoU预测损失（预测掩码质量）；（3）文本生成损失（交叉熵损失，自回归生成实例描述）。训练分三阶段：第一阶段在MarineInst20M上预训练编码器和掩码解码器；第二阶段联合训练描述解码器；第三阶段在高质量子集上联合微调全模型。使用AdamW优化器，批量大小64，分布式训练在16张A100 GPU上进行。

## 实验关键数据

### 主实验

| 任务/数据集 | 指标 | MarineInst | SAM | 领域SOTA | 提升 |
|------------|------|-----------|-----|---------|------|
| 海洋实例分割(MarineDet) | AP | 42.8 | 28.3 | 36.5 | +6.3 vs 领域SOTA |
| 珊瑚分割(CoralSeg) | mIoU | 71.2 | 54.6 | 65.8 | +5.4 vs 领域SOTA |
| 鱼类检测(Fish4Knowledge) | mAP | 68.5 | 41.2 | 62.3 | +6.2 vs 领域SOTA |
| 实例描述质量 | CIDEr | 89.3 | N/A | 72.1* | +17.2 |

*使用通用VLM在海洋数据上的描述质量

### 消融实验

| 配置 | AP | CIDEr | 说明 |
|------|-----|-------|------|
| Full MarineInst | 42.8 | 89.3 | 完整模型 |
| w/o 二元过滤 | 38.1 | 82.6 | 噪声掩码降低训练质量 |
| w/o 多粒度描述 | 42.5 | 71.8 | 仅用单一粒度描述 |
| w/o 掩码引导描述 | 41.9 | 75.2 | 描述和掩码不对齐 |
| SAM直接微调 | 39.7 | N/A | 无描述分支 |

### 关键发现
- **数据质量比数据量更重要**：二元过滤淘汰70%噪声掩码后，AP提升4.7（38.1→42.8），说明在海洋域中SAM的原始输出噪声极大
- **多粒度描述显著提升语义质量**：从单一粒度到三粒度，CIDEr从71.8提升到89.3
- **掩码引导对描述准确性至关重要**：没有掩码引导时描述器可能关注错误区域
- MarineInst在1500+海洋物种上展示了zero-shot泛化能力
- 在非海洋通用数据集（COCO）上也保持了合理性能（AP仅下降2.3），说明海洋域适配没有严重遗忘通用能力

## 亮点与洞察
- **数据引擎的工程创新**：二元实例过滤是一种通用的"人在环中"的标注质量控制范式——用少量标注训练过滤器，过滤器筛选大规模自动标注。这个流程可以应用到任何需要大规模标注但人力有限的领域（如农业、工业检测）
- **分割与描述的统一**：通过掩码引导将实例级别的视觉特征输入到描述生成器，实现"看到什么说什么"，比图像级描述更精准。这种架构设计可以推广到其他需要实例级理解的场景
- **2000万级海洋数据集的长期价值**：MarineInst20M不仅服务于本文模型，也为整个海洋AI研究社区提供了急需的数据基础设施

## 局限与展望
- 多粒度描述依赖VLM的生成质量，VLM对罕见海洋物种的识别能力有限，可能生成错误的物种名称
- 水下图像的色彩失真和低对比度问题未被专门处理，可以加入水下图像增强预处理
- 数据集主要来自公开网络图片，可能存在偏向特定地区和常见物种的分布偏差
- 模型体量较大（ViT-H编码器），部署到水下无人机等嵌入式设备有挑战
- 时序分析能力缺失——水下视频中的跟踪和行为识别是海洋生态研究的重要需求，但当前模型仅处理单帧

## 相关工作与启发
- **vs SAM**: SAM提供类别无关的掩码，缺少语义信息且在水下域泛化差；MarineInst在分割精度（+14.5 AP）和语义理解上全面超越
- **vs DeepFish/FathomNet**: 之前的海洋数据集规模在数千到数万量级，MarineInst20M大了三个数量级，覆盖物种更广
- **vs GLIP/GroundingDINO**: 这些开放词汇检测器在通用域表现好，但海洋域的视觉-语言对齐数据不足导致性能受限
- 这种"领域专用基础模型"的范式（先构建大规模领域数据，再训练领域基础模型）也适用于农业、遥感、医学等其他数据稀缺领域

## 评分
- 新颖性: ⭐⭐⭐⭐ 将分割和描述统一为"实例视觉描述"有新意，数据引擎的设计实用
- 实验充分度: ⭐⭐⭐⭐ 在多个海洋下游任务上验证，有消融和跨域实验
- 写作质量: ⭐⭐⭐⭐ 数据集构建和模型设计的描述清晰系统
- 价值: ⭐⭐⭐⭐⭐ 20M级海洋数据集和基础模型对海洋AI研究有长期价值，填补了领域空白

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2024\] InfMAE: A Foundation Model in the Infrared Modality](infmae_a_foundation_model_in_the_infrared_modality.md)
- [\[ICCV 2025\] A Token-level Text Image Foundation Model for Document Understanding (TokenFD/TokenVL)](../../ICCV2025/self_supervised/a_tokenlevel_text_image_foundation_model_for_document_unders.md)
- [\[CVPR 2026\] MOMO: Mars Orbital Model — Foundation Model for Mars Orbital Applications](../../CVPR2026/self_supervised/momo_mars_orbital_model_foundation_model_for_mars_orbital_applications.md)
- [\[ECCV 2024\] Efficient Image Pre-Training with Siamese Cropped Masked Autoencoders](efficient_image_pre-training_with_siamese_cropped_masked_autoencoders.md)
- [\[ICML 2025\] Foundation Model Insights and a Multi-Model Approach for Superior Fine-Grained One-shot Subset Selection](../../ICML2025/self_supervised/foundation_model_insights_and_a_multi-model_approach_for_superior_fine-grained_o.md)

</div>

<!-- RELATED:END -->
