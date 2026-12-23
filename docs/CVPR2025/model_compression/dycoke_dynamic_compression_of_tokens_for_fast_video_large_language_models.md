---
title: >-
  [论文解读] DyCoke: Dynamic Compression of Tokens for Fast Video Large Language Models
description: >-
  [CVPR 2025][模型压缩][视频大语言模型] 提出DyCoke，一种免训练的动态视觉Token压缩方法，通过两阶段策略——时序Token合并（消除跨帧冗余50-60%）和KV Cache动态剪枝（在每个解码步动态保留最相关的token，进一步减少70-90%），将视频LLM的每帧平均token数降至15个，实现1.5倍加速且性能不降反微升。
tags:
  - "CVPR 2025"
  - "模型压缩"
  - "视频大语言模型"
  - "Token压缩"
  - "时序合并"
  - "KV Cache剪枝"
  - "免训练"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/model_compression/dycoke_dynamic_compression_of_tokens_for_fast_video_large_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/model_compression/dycoke_dynamic_compression_of_tokens_for_fast_video_large_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DyCoke: Dynamic Compression of Tokens for Fast Video Large Language Models

**会议**: CVPR 2025  
**arXiv**: [2411.15024](https://arxiv.org/abs/2411.15024)  
**代码**: [https://github.com/KD-TAO/DyCoke](https://github.com/KD-TAO/DyCoke)  
**领域**: 模型压缩  
**关键词**: 视频大语言模型、Token压缩、时序合并、KV Cache剪枝、免训练  
**网页版**: [https://papernotes.org/CVPR2025/model_compression/dycoke_dynamic_compression_of_tokens_for_fast_video_large_language_models/](https://papernotes.org/CVPR2025/model_compression/dycoke_dynamic_compression_of_tokens_for_fast_video_large_language_models/)  

## 一句话总结
提出DyCoke，一种免训练的动态视觉Token压缩方法，通过两阶段策略——时序Token合并（消除跨帧冗余50-60%）和KV Cache动态剪枝（在每个解码步动态保留最相关的token，进一步减少70-90%），将视频LLM的每帧平均token数降至15个，实现1.5倍加速且性能不降反微升。

## 研究背景与动机

**领域现状**：视频大语言模型（如LLaVA-OneVision）需要处理多帧输入，每帧产生数百视觉token，总token数可达数千，导致推理成本极高。

**现有痛点**：现有token剪枝方法（如FastV）采用一次性静态剪枝策略，但视频LLM的注意力在不同解码步（生成不同文字时）会动态关注不同的视觉token——某些token在当前步不重要但在后续步可能变得关键。一次性剪枝会永久删除这些"延迟重要"的token。

**核心矛盾**：视频token中存在大量时序冗余（相邻帧内容相似）和空间冗余（每帧大部分区域与问题无关），但哪些token相关取决于当前生成的文字内容，是动态的。

**本文目标** 在不重训模型的前提下，同时消除视频token的时序冗余和空间冗余，且保持动态的token选择能力。

**切入角度**：分两阶段——先通过帧间余弦相似度合并时序冗余，再在每个解码步根据交叉注意力动态选择最相关的token。

**核心 idea**：先合并相邻帧相似token消除时序冗余，再在每个解码步动态选择top-p%的高注意力token，被剪的token进入缓冲区可在后续步被重新激活。

## 方法详解

### 整体框架
输入视频帧的视觉token经两阶段压缩：（1）Temporal Token Merging（TTM）用滑动窗口将4帧一组，奇偶分组后计算帧间token余弦相似度，合并高相似token，减少50-60%；（2）KV Cache Dynamic Pruning在每个文字解码步计算视觉token的交叉注意力权重，仅保留top-p%参与注意力计算，被剪token的KV存入缓冲区供后续步重新检索。

### 关键设计

1. **时序Token合并（TTM）**:

    - 功能：消除多帧视频中的时序冗余
    - 核心思路：用滑动窗口（大小4帧）采样帧组，奇偶分组后计算相邻帧组对应位置token的余弦相似度，高于阈值K的token对合并为一个（取均值）。合并后token数减少50-60%
    - 设计动机：相邻帧内容高度相似（如几帧间背景不变），这些冗余token不提供新信息但占用大量计算

2. **KV Cache动态剪枝**:

    - 功能：在每个解码步动态选择最相关的视觉token
    - 核心思路：每个解码步计算当前预测token与所有视觉token的交叉注意力分数，仅保留top-p%的token参与后续注意力计算。关键创新是引入Dynamic Pruning (DP) Cache——被剪的token的KV不删除而是存入缓冲区，后续解码步可以重新检索和激活它们
    - 设计动机：不同解码步生成不同文字，需要关注不同的视觉区域。DP Cache保证了不会永久丢失信息

### 损失函数 / 训练策略
完全免训练（training-free），直接应用于已训练好的视频LLM。适用于LLaVA-OneVision等模型。超参数：TTM合并阈值K=0.5，剪枝层数L=3，保留比例P=0.7。

## 实验关键数据

### 主实验（LLaVA-OV-7B）

| 方法 | Token保留率 | FLOPs | 加速比 | ActivityNet-QA | NextQA |
|------|-----------|-------|-------|---------------|--------|
| Baseline | 100% | 41.4T | 1.0× | 51.93 | 2.86 |
| FastV | 35% | 17.9T | - | 50.93 | 2.80 |
| DyCoke | 18.75% | 24.1T | 1.54× | **52.08** | **2.88** |

DyCoke仅保留18.75%的token但性能反而微升（+0.15/+0.02），FLOPs减少41%。

### 消融实验

| K | L | P | 保留率 | FLOPs比 | ActivityNet |
|---|---|---|-------|---------|-------------|
| 0.3 | 3 | 0.7 | 23.25% | 75% | 51.80 |
| 0.5 | 3 | 0.7 | 18.75% | 59% | 52.08 |
| 0.7 | 3 | 0.7 | 14.25% | 43% | 51.80 |

### 关键发现
- 极致压缩（仅保留14.25%）性能仍保持稳定，说明视频token中确实存在巨大冗余
- DyCoke性能不降反微升，可能因为去除了干扰token后注意力更集中于关键信息
- 动态选择显著优于静态选择（vs FastV），验证了视频LLM注意力的动态特性

## 亮点与洞察
- **"动态>静态"的核心洞察**：视频LLM在不同解码步关注不同视觉内容，这个发现决定了必须用动态而非静态的token选择策略
- **DP Cache设计**：被剪token不丢弃而是缓存，使得信息不会永久丢失。这是动态剪枝能成功的关键保障
- **免训练的实用性**：即插即用，不需要重训视频LLM，部署成本为零

## 局限与展望
- 两阶段超参数（K、L、P）的最优组合可能因视频内容和问题类型而异
- 仅在LLaVA-OV系列上验证，其他视频LLM架构（如Video-ChatGPT）未测试
- DP Cache增加了额外存储开销，在极长视频上可能成为瓶颈

## 相关工作与启发
- **vs FastV**: FastV静态剪枝一次性丢弃token；DyCoke动态选择+缓存恢复，在更低保留率下性能反而更好
- **vs ToMe（图像Token合并）**: ToMe用于图像token空间合并；DyCoke增加了时序合并维度，更适合视频场景
- **vs 视频采样策略**: 直接减少帧数会丢失时序信息；DyCoke在保留所有帧的同时压缩每帧的token量

## 评分
- 新颖性: ⭐⭐⭐⭐ 时序合并+动态剪枝+DP Cache的组合简洁有效
- 实验充分度: ⭐⭐⭐⭐ 多指标、消融完整，但仅测试单一模型系列
- 写作质量: ⭐⭐⭐⭐ 动态注意力的可视化分析有说服力
- 价值: ⭐⭐⭐⭐ 免训练方法对视频LLM部署有直接价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] From Language Models over Tokens to Language Models over Characters](../../ICML2025/model_compression/from_language_models_over_tokens_to_language_models_over_characters.md)
- [\[ICML 2025\] DLP: Dynamic Layerwise Pruning in Large Language Models](../../ICML2025/model_compression/dlp_dynamic_layerwise_pruning_in_large_language_models.md)
- [\[CVPR 2026\] Ultra-Fast Neural Video Compression](../../CVPR2026/model_compression/ultra-fast_neural_video_compression.md)
- [\[CVPR 2025\] Good, Cheap, and Fast: Overfitted Image Compression with Wasserstein Distortion](good_cheap_and_fast_overfitted_image_compression_with_wasserstein_distortion.md)
- [\[CVPR 2025\] Towards Practical Real-Time Neural Video Compression](towards_practical_real-time_neural_video_compression.md)

</div>

<!-- RELATED:END -->
