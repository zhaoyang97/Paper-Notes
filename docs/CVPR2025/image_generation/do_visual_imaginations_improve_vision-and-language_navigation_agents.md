---
title: >-
  [论文解读] Do Visual Imaginations Improve Vision-and-Language Navigation Agents?
description: >-
  [CVPR 2025][图像生成][视觉导航] 本文用 SDXL 为 VLN 指令中的视觉地标生成合成图像作为"想象"，通过 ViT 编码后拼接到文本指令 embedding 中输入 VLN agent，配合余弦相似度对齐损失，在 R2R 和 REVERIE 上一致提升导航成功率约 1%，初步验证了视觉想象作为语言与视觉之间桥梁的价值。
tags:
  - "CVPR 2025"
  - "图像生成"
  - "视觉导航"
  - "视觉想象"
  - "扩散模型"
  - "地标生成"
  - "多模态辅助"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/image_generation/do_visual_imaginations_improve_vision-and-language_navigation_agents/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/image_generation/do_visual_imaginations_improve_vision-and-language_navigation_agents/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Do Visual Imaginations Improve Vision-and-Language Navigation Agents?

**会议**: CVPR 2025  
**arXiv**: [2503.16394](https://arxiv.org/abs/2503.16394)  
**代码**: 待确认  
**领域**: Image Generation / Agent / VLN  
**关键词**: 视觉导航、视觉想象、扩散模型、地标生成、多模态辅助  
**网页版**: [https://papernotes.org/CVPR2025/image_generation/do_visual_imaginations_improve_vision-and-language_navigation_agents/](https://papernotes.org/CVPR2025/image_generation/do_visual_imaginations_improve_vision-and-language_navigation_agents/)  

## 一句话总结
本文用 SDXL 为 VLN 指令中的视觉地标生成合成图像作为"想象"，通过 ViT 编码后拼接到文本指令 embedding 中输入 VLN agent，配合余弦相似度对齐损失，在 R2R 和 REVERIE 上一致提升导航成功率约 1%，初步验证了视觉想象作为语言与视觉之间桥梁的价值。

## 研究背景与动机

**领域现状**：Vision-and-Language Navigation (VLN) 要求 agent 根据自然语言指令在 3D 环境中导航。当前方法（HAMT、DUET 等）直接将文本指令与观测图像做 cross-modal attention，但语言描述的地标（如"走到酒红色的沙发旁"）和实际视觉观测之间存在显著的模态鸿沟。

**现有痛点**：(1) 语义歧义——"counter" 可以是厨房台面也可以是柜台，仅靠文字无法消歧；(2) 文本描述的抽象性——agent 需要想象文本描述对应的视觉场景才能有效匹配当前观测；(3) 人类在导航时会自然地形成"心理图像"来辅助理解指令，但现有 agent 缺乏这种能力。

**核心矛盾**：VLN agent 需要在语言和视觉之间建立精确的对应关系，但二者的表征空间差距很大。能否引入第三种模态——合成的视觉想象——来桥接这个鸿沟？

**本文目标** 探索是否可以用文本生成图像的方式为 VLN 指令创建视觉辅助信息，以及这些"想象"是否真的能帮助导航。

**切入角度**：模仿人类阅读导航指令时的心理视觉化过程——为指令中提到的每个视觉地标生成一张合成图像，让 agent 在"看到"这些想象后更好地理解和执行指令。

**核心 idea**：用 SDXL 为导航子指令中的视觉地标生成合成图像，与文本指令一起输入 VLN agent 作为多模态辅助信号。

## 方法详解

### 整体框架
Pipeline 分两部分：(1) 想像生成——将导航指令分割为子指令，过滤出含视觉地标的子指令，用 SDXL 生成合成图像；(2) 想像集成——用 ViT-B/16 编码想象图像，拼接到文本 embedding 序列中，通过 VLN agent 的 cross-modal encoder 与视觉观测交互。训练时加余弦对齐损失。

### 关键设计

1. **视觉想象生成管线**:

    - 功能：从文本导航指令自动生成对应的视觉地标图像
    - 核心思路：用 FG-R2R 将指令分割为平均 3.66 条子指令；用 Spacy NLP 过滤掉无名词短语的子指令 + 黑名单过滤非视觉词（数字、方向词、代词），保留约 2.96 个视觉地标/指令；用 SDXL 生成 1024×1024 图像，正向提示加"indoor"、"real estate"，负向提示排除"humans"、"collage"。生成速度 3.2s/张（H100）
    - 设计动机：不是所有子指令都含有可视觉化的信息（如"转左"就不需要），过滤步骤确保只为有意义的地标生成想象。用 LangSAM 验证覆盖率：98.78% 子指令中至少有 1 个名词短语被检测到

2. **想象编码与集成**:

    - 功能：将想象图像融入 VLN agent 的决策流程
    - 核心思路：每个想象 $Z_i$ 通过预训练 ViT-B/16 编码，加 MLP 和类型 embedding $t_{Im}$ 得到 d 维表示 $h_i$。这些想象 embedding 拼接到文本指令 embedding 之后，一起进入 cross-modal encoder 与视觉观测交互：$f_X([f_T(W), \mathcal{H}], f_O(O_{\leq t}))$。应用到 HAMT 和 DUET 两种架构
    - 设计动机：将想象作为独立模态（而非替换文本）拼接，让 agent 同时有语言和视觉两种线索。ViT 不微调（off-the-shelf），避免小数据上的过拟合

3. **余弦对齐辅助损失**:

    - 功能：显式对齐想象 embedding 与对应子指令中名词短语的文本 embedding
    - 核心思路：$\mathcal{L}_{cos} = \frac{1}{N_{Im}} \sum (1 - \frac{h_i \cdot \bar{S}_i}{||h_i|| ||\bar{S}_i||})$，其中 $\bar{S}_i$ 是子指令 $i$ 中名词短语 token 的平均 embedding。总损失 $\mathcal{L} = \mathcal{L}_{base} + 0.5 \cdot \mathcal{L}_{cos}$
    - 设计动机：仅拼接 embedding 无法保证想象与对应文本的语义对齐。消融实验显示对齐损失贡献了 +0.5 SR / +0.4 SPL

### 损失函数 / 训练策略
3 阶段微调：Stage 1 只训练新增组件（MLP + 类型 embedding），冻结基模型；Stage 2 联合训练但基模型用低学习率；Stage 3 统一学习率全参数训练。100k 迭代，batch 8，Tesla V100，约 1.5 天。

## 实验关键数据

### 主实验

| 方法 | R2R Val-Unseen SR | R2R Val-Unseen SPL | R2R Test SR | REVERIE Val-Unseen SR |
|--------|------|------|------|------|
| HAMT baseline | 66.24 | 61.51 | 65 | - |
| **HAMT-Imagine** | **67.26** (+1.02) | **62.02** (+0.51) | 65 | - |
| DUET baseline | 71.52 | 60.41 | 69 | 46.98 |
| **DUET-Imagine** | **72.12** (+0.60) | **60.48** (+0.07) | **71** (+2) | **48.28** (+1.30) |

### 消融实验

| 配置 | SR | SPL |
|------|---------|---------|
| HAMT baseline | 66.24 | 61.51 |
| Null imaginations（测试时不用） | 66.92 | 61.89 |
| Wrong imaginations（随机打乱） | 66.24 | 61.02 |
| **Correct imaginations** | **67.26** | **62.02** |
| Goal-only imagination（仅最终地标） | 66.79 | 61.58 |
| **Sequential imaginations** | **67.26** | **62.02** |

### 关键发现
- **想象的正确性很重要**：错误想象（随机打乱）反而降低 SPL（61.02 < 61.51），而正确想象提升 SR +1.02，说明模型确实在利用想象的语义信息而非仅获得正则化效果
- **序列想象优于目标想象**：完整子指令序列的想象 > 只有最终地标的想象（+0.47 SR），因为中间路径的地标信息也有导航价值
- **训练时想象提供正则化**：即使测试时不用想象（Null），性能也比 baseline 高（+0.68 SR），说明想象训练让模型学到了更好的多模态对齐
- **想象质量很高**：98.78% 的子指令中至少有 1 个名词短语被 LangSAM 在合成图像中检测到，说明 SDXL 忠实生成了指令中描述的物体
- **改进幅度适度但一致**：约 1 点 SR 提升看似不大，但在 VLN 这种高度饱和的基准上已属不易

## 亮点与洞察
- **"认知辅助"的新范式**：不改 agent 架构、不加新模块（只有一个 MLP），只是给 agent 多一种输入——想象图像。这种"给模型看图帮助理解文字"的思路非常直觉，可以推广到任何需要语言-视觉对齐的任务
- **扩散模型作为知识外化工具**：SDXL 并非用于生成训练数据或做 data augmentation，而是作为"语义翻译器"把文字变成视觉表征。这种用法很新颖
- **Null imagination 的正则化效果**意味着想象训练可能帮助 agent 学到了更鲁棒的多模态表征，即使没有想象也能受益

## 局限与展望
- 提升幅度适中（~1 SR），说明当前生成的想象可能还不够 informative 或不够精确
- 想象不接地——合成图像不能反映实际环境中物体的外观/位置，无法处理环境特有的命名或独特物体引用
- 生成想象增加推理成本（3.2s/张），虽然可以预计算但在在线场景中仍有开销
- HAMT 在 test set 上无改善（65→65），泛化性存疑
- 没有探索让 agent 根据观测动态生成/更新想象的可能性

## 相关工作与启发
- **vs HAMT/DUET (baselines)**: 直接在这两个 SOTA 模型上 plug-in 即有效，证明方法的通用性
- **vs 世界模型方法**: 世界模型预测未来帧需要环境知识；视觉想象只依赖语言描述，更轻量
- **vs data augmentation**: 不是用生成图像扩充训练数据，而是作为额外输入模态，更优雅

## 评分
- 新颖性: ⭐⭐⭐⭐ "给 agent 看想象图片"的思路简单但新颖，首次系统验证
- 实验充分度: ⭐⭐⭐⭐ 多模型（HAMT+DUET）、多数据集（R2R+REVERIE）、详细消融
- 写作质量: ⭐⭐⭐⭐ 问题动机清晰，消融分析深入
- 价值: ⭐⭐⭐ 改进幅度有限，但提出了一个有趣的研究方向

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] Rethinking the Embodied Gap in Vision-and-Language Navigation: A Holistic Study of Physical and Visual Disparities](../../ICCV2025/image_generation/rethinking_the_embodied_gap_in_vision-and-language_navigation_a_holistic_study_o.md)
- [\[CVPR 2025\] Visual Lexicon: Rich Image Features in Language Space](visual_lexicon_rich_image_features_in_language_space.md)
- [\[CVPR 2025\] Yo'Chameleon: Personalized Vision and Language Generation](yochameleon_personalized_vision_and_language_generation.md)
- [\[CVPR 2025\] Enhancing Vision-Language Compositional Understanding with Multimodal Synthetic Data (SPARCL)](enhancing_vision-language_compositional_understanding_with_multimodal_synthetic_.md)
- [\[CVPR 2025\] CTRL-O: Language-Controllable Object-Centric Visual Representation Learning](ctrl-o_language-controllable_object-centric_visual_representation_learning.md)

</div>

<!-- RELATED:END -->
