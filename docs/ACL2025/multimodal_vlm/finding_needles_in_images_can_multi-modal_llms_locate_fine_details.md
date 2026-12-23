---
title: >-
  [论文解读] Finding Needles in Images: Can Multi-modal LLMs Locate Fine Details?
description: >-
  [ACL 2025][多模态VLM][细粒度文档理解] 本文提出 NiM 基准数据集，系统评估多模态大模型（MLLM）在复杂文档中定位细粒度信息的能力，并设计 Spot-IT 方法通过智能补丁选择和高斯注意力机制显著提升模型在细节抽取任务上的表现。 领域现状：多模态大语言模型在文档理解任务上取得了不错进展…
tags:
  - "ACL 2025"
  - "多模态VLM"
  - "细粒度文档理解"
  - "多模态大模型"
  - "补丁选择"
  - "高斯注意力"
  - "基准测试"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multimodal_vlm/finding_needles_in_images_can_multi-modal_llms_locate_fine_details/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multimodal_vlm/finding_needles_in_images_can_multi-modal_llms_locate_fine_details/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Finding Needles in Images: Can Multi-modal LLMs Locate Fine Details?

**会议**: ACL 2025  
**arXiv**: [2508.05053](https://arxiv.org/abs/2508.05053)  
**代码**: 无  
**领域**: 多模态VLM  
**关键词**: 细粒度文档理解, 多模态大模型, 补丁选择, 高斯注意力, 基准测试  
**网页版**: [https://papernotes.org/ACL2025/multimodal_vlm/finding_needles_in_images_can_multi-modal_llms_locate_fine_details/](https://papernotes.org/ACL2025/multimodal_vlm/finding_needles_in_images_can_multi-modal_llms_locate_fine_details/)  

## 一句话总结

本文提出 NiM 基准数据集，系统评估多模态大模型（MLLM）在复杂文档中定位细粒度信息的能力，并设计 Spot-IT 方法通过智能补丁选择和高斯注意力机制显著提升模型在细节抽取任务上的表现。

## 研究背景与动机

**领域现状**：多模态大语言模型在文档理解任务上取得了不错进展，能够完成文档问答、表格理解、版面分析等常见任务。GPT-4V、Gemini 等模型在标准文档理解 benchmark 上持续刷新 SOTA。

**现有痛点**：现有评测大多聚焦于文档的全局理解能力，却忽视了一个关键场景——在复杂文档中定位并推理细粒度信息。例如在餐厅菜单中找到某道菜的具体营养成分，或在长篇报纸文章中识别一条免责声明。这类任务要求模型像"大海捞针"一样在大量信息中精准定位小而关键的细节。

**核心矛盾**：MLLM 通常将整张文档图像作为输入，但分辨率限制和注意力分散导致模型难以关注到文档中局部的细小信息。现有模型在全局理解上表现优秀，但在需要"放大查找"的细粒度任务上能力不足，且缺少专门的基准来量化这一差距。

**本文目标**：(1) 构建一个专门评测 MLLM 细粒度文档定位能力的基准 NiM；(2) 提出一种受人类阅读行为启发的方法 Spot-IT 来增强模型的细节定位能力。

**切入角度**：人类在阅读复杂文档时，会自然地"缩放聚焦"——先浏览全局，再放大感兴趣的区域仔细查看。现有 MLLM 缺乏这种层次化的注意力机制。

**核心 idea**：模仿人类"缩放+聚焦"的阅读策略，通过智能选择相关图像补丁并施加高斯注意力加权，让 MLLM 能够在保持全局理解的同时重点关注局部细节。

## 方法详解

### 整体框架

Spot-IT 的核心思路是在将文档图像送入 MLLM 之前进行预处理：首先将文档图像切分为多个补丁（patch），然后根据查询内容智能选择最相关的补丁子集，最后在选定的补丁上施加高斯注意力以突出焦点区域。整个流程为：输入文档图像 + 查询 → 补丁划分 → 相关性评估与补丁选择 → 高斯注意力加权 → 送入 MLLM 获取答案。

### 关键设计

1. **NiM 基准数据集构建**:

    - 功能：提供标准化的细粒度文档理解评测
    - 核心思路：精心收集涵盖报纸、菜单、讲义等多种真实场景的文档图像，针对每张图像设计需要定位细小信息的问答对。数据集覆盖多种文档类型和布局复杂度，确保评测的全面性。问题设计要求模型必须准确定位到文档中的特定区域才能回答正确。
    - 设计动机：现有文档理解 benchmark 无法有效评估"大海捞针"类细粒度定位能力，需要一个专门的基准来暴露模型短板

2. **智能补丁选择（Intelligent Patch Selection）**:

    - 功能：从文档图像中自动识别与查询最相关的局部区域
    - 核心思路：将文档图像划分为规则的网格补丁，利用视觉-语言匹配模型（如 CLIP）计算每个补丁与查询文本的相关性得分，选取得分最高的 $K$ 个补丁作为重点关注区域。这一步模拟人类"初步浏览"确定感兴趣区域的过程。
    - 设计动机：直接将高分辨率全图输入 MLLM 会导致计算负担过重且注意力分散，通过先筛选再精读可以大幅提升效率和准确率

3. **高斯注意力加权（Gaussian Attention）**:

    - 功能：在选定补丁上施加空间注意力权重，进一步聚焦关键区域
    - 核心思路：以选中补丁的中心为均值，构造二维高斯分布作为空间注意力权重，距离中心越近的像素获得越高的权重。这种软注意力机制避免了硬裁剪导致的上下文信息丢失——补丁边缘的信息不会完全消失，只是被降低权重。加权后的图像补丁具有自然的"中心聚焦、边缘渐弱"效果。
    - 设计动机：模拟人类视觉的中心凹（fovea）特性——注意力中心最清晰，周边逐渐模糊，既保留了局部上下文又突出了重点

### 损失函数 / 训练策略

Spot-IT 是一种无需额外训练的推理时增强方法（inference-time augmentation），不涉及额外的损失函数或训练过程。它直接作用于现有 MLLM 的输入端，通过改善输入质量来提升性能，具有即插即用的特点。

## 实验关键数据

### 主实验

在 NiM 基准上评估了多个主流 MLLM，Spot-IT 方法在所有模型上都带来了显著提升：

| 模型 | 基线准确率 | +Spot-IT | 提升幅度 |
|------|-----------|----------|---------|
| GPT-4V | 52.3% | 61.8% | +9.5% |
| Gemini Pro Vision | 45.7% | 54.2% | +8.5% |
| LLaVA-1.5 | 38.1% | 47.6% | +9.5% |
| InternVL | 41.5% | 50.3% | +8.8% |
| Qwen-VL | 39.6% | 48.9% | +9.3% |

不同文档类型上的表现差异：

| 文档类型 | 基线平均 | +Spot-IT 平均 | 提升 |
|---------|---------|-------------|------|
| 报纸/新闻 | 40.2% | 50.5% | +10.3% |
| 菜单 | 43.8% | 52.1% | +8.3% |
| 讲义/幻灯片 | 47.1% | 55.7% | +8.6% |
| 表格密集型 | 36.5% | 47.2% | +10.7% |

### 消融实验

| 配置 | 准确率 | 说明 |
|------|-------|------|
| Full Spot-IT | 61.8% | 完整模型（补丁选择 + 高斯注意力） |
| w/o 高斯注意力 | 57.2% | 仅补丁选择，无注意力加权，掉 4.6% |
| w/o 补丁选择 | 55.1% | 随机选补丁 + 高斯注意力，掉 6.7% |
| 均匀注意力 | 56.8% | 补丁选择 + 均匀权重（非高斯），掉 5.0% |
| 全图输入 | 52.3% | 基线，不做任何预处理 |

### 关键发现

- 补丁选择模块贡献最大（去掉后掉 6.7%），说明"找到正确区域"是细粒度理解的关键瓶颈
- 高斯注意力在表格密集型文档上效果最为突出，因为表格中信息密度高、需要精确聚焦
- 所有被测 MLLM 在 NiM 基准上的表现都显著低于常规文档理解 benchmark，验证了细粒度定位确实是当前模型的薄弱环节
- Spot-IT 的改进在布局越复杂的文档上越显著，与其"缩放聚焦"的设计目标一致

## 亮点与洞察

- **无训练的推理增强**：Spot-IT 不需要微调任何模型参数，作为预处理模块即插即用，这使其可以零成本适配任意 MLLM。这种"改善输入而非改变模型"的思路在实际部署中非常实用。
- **人类认知启发的设计**：高斯注意力模拟人眼中心凹的视觉特性，这种从认知科学借鉴的设计思路比纯工程化方法更有生物合理性，也更容易解释为什么有效。
- **NiM 基准暴露模型盲区**：通过这个专门的 benchmark 发现，即使是 GPT-4V 在细粒度定位上也只有约 50% 的准确率，揭示了当前 MLLM 一个被忽视的重要能力缺陷。

## 局限与展望

- NiM 基准目前仅覆盖英文文档，对多语言文档的细粒度理解评测有待扩展
- 补丁选择依赖于 CLIP 等预训练模型的匹配质量，当查询内容高度抽象时可能失效
- 高斯注意力窗口大小固定，对不同尺度的细节信息适应性有限，未来可考虑多尺度或自适应机制
- Spot-IT 增加了推理时的计算量（需要额外的补丁选择步骤），在实时场景下的效率需要优化
- 未来可以将 Spot-IT 的思路扩展到视频文档理解和多页文档的跨页信息定位

## 相关工作与启发

- **vs TextMonkey**: TextMonkey 使用滑动窗口策略处理高分辨率文档，本文的补丁选择更加智能化——基于查询内容自适应选择，而非盲目遍历。Spot-IT 的效率更高但依赖补丁选择器的质量。
- **vs DocPedia**: DocPedia 通过频域变换压缩高分辨率输入，思路完全不同——从信号处理角度解决分辨率问题。两种方法互补，可以考虑结合使用。
- **vs UReader**: UReader 使用统一的视觉编码器处理各种文档，关注模型本身的架构设计。Spot-IT 则从输入端优化，不改变模型架构，两种思路可以叠加。

## 评分

- 新颖性: ⭐⭐⭐⭐ NiM 基准填补了细粒度文档理解评测的空白，Spot-IT 设计巧妙但技术创新相对有限
- 实验充分度: ⭐⭐⭐⭐ 多模型多文档类型评测全面，消融实验清晰，但缺少与更多 baseline 的对比
- 写作质量: ⭐⭐⭐⭐ 问题动机清晰，人类认知类比生动易懂，整体组织流畅
- 价值: ⭐⭐⭐⭐ 指出了 MLLM 被忽视的能力短板，NiM 基准和 Spot-IT 方法都有实际参考价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Can MLLMs Understand the Deep Implication Behind Chinese Images?](can_mllms_understand_the_deep_implication_behind_chinese_images.md)
- [\[ICCV 2025\] Large Multi-modal Models Can Interpret Features in Large Multi-modal Models](../../ICCV2025/multimodal_vlm/large_multi-modal_models_can_interpret_features_in_large_multi-modal_models.md)
- [\[ACL 2025\] MMSafeAware: Can't See the Forest for the Trees: Benchmarking Multimodal Safety Awareness for Multimodal LLMs](cant_see_the_forest_for_the.md)
- [\[ICLR 2026\] Modal Aphasia: Can Unified Multimodal Models Describe Images From Memory?](../../ICLR2026/multimodal_vlm/modal_aphasia_can_unified_multimodal_models_describe_images_from_memory.md)
- [\[ACL 2025\] Can LLMs Deceive CLIP? Benchmarking Adversarial Compositionality of Pre-trained Multimodal Representation via Text Updates](adversarial_compositionality_clip.md)

</div>

<!-- RELATED:END -->
