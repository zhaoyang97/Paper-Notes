---
title: >-
  [论文解读] Lost in Translation, Found in Context: Sign Language Translation with Contextual Cues
description: >-
  [CVPR 2025][人体理解][手语翻译] 通过引入背景视频描述、历史翻译和伪词汇表三种上下文线索，结合Llama3-8B的LoRA微调，实现了连续手语到文本的精确翻译，在BOBSL数据集上相比SOTA提升40%以上。 核心矛盾 核心矛盾：领域现状：自动手语翻译(SLT)面临数据稀缺、空间上下文依赖强、同音异义手势频繁等…
tags:
  - "CVPR 2025"
  - "人体理解"
  - "手语翻译"
  - "上下文学习"
  - "LLM微调"
  - "多模态融合"
  - "伪词汇表"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/CVPR2025/human_understanding/lost_in_translation_found_in_context_sign_language_translation_with_contextual_c/)  
📖 在 [papernotes.org](https://papernotes.org/CVPR2025/human_understanding/lost_in_translation_found_in_context_sign_language_translation_with_contextual_c/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Lost in Translation, Found in Context: Sign Language Translation with Contextual Cues

**会议**: CVPR 2025  
**arXiv**: [2501.09754](https://arxiv.org/abs/2501.09754)  
**代码**: [https://www.robots.ox.ac.uk/~vgg/research/litfic/](https://www.robots.ox.ac.uk/~vgg/research/litfic/)  
**领域**: LLM预训练  
**关键词**: 手语翻译、上下文学习、LLM微调、多模态融合、伪词汇表  
**网页版**: [https://papernotes.org/CVPR2025/human_understanding/lost_in_translation_found_in_context_sign_language_translation_with_contextual_c/](https://papernotes.org/CVPR2025/human_understanding/lost_in_translation_found_in_context_sign_language_translation_with_contextual_c/)  

## 一句话总结
通过引入背景视频描述、历史翻译和伪词汇表三种上下文线索，结合Llama3-8B的LoRA微调，实现了连续手语到文本的精确翻译，在BOBSL数据集上相比SOTA提升40%以上。

## 研究背景与动机

### 核心矛盾

**核心矛盾**：**领域现状**：自动手语翻译(SLT)面临数据稀缺、空间上下文依赖强、同音异义手势频繁等挑战。现有方法主要基于孤立的句子级视频特征进行翻译。

**现有痛点**：手语有约1/3的句子需要上下文才能正确理解——空间索引（手指指向先前引入的概念）、话题-评论结构（先建立话题框架再评述）、同音字（如英国手语中"battery"和"uncle"手形相同）。

**核心洞察**：BOBSL数据集提供1400小时BBC广播视频，包含背景footage和说话人字幕。可系统利用三种自动提取的上下文线索：背景视频说明（BLIP2自动标注）、前一句预测翻译、伪词汇表（ISLR分类器自动生成）。

## 方法详解

### 整体框架
视频 → Video-Swin提取768维视觉特征 → MLP映射到Llama3的4096维空间 → 拼接多种上下文线索 → Llama3-8B LoRA微调生成翻译。

### 关键设计

1. **视觉特征映射**：2层MLP(GELU) 768→4096维，16帧滑窗覆盖视频序列
2. **伪词汇表**：ISLR分类器滑窗预测产生的词序列（含噪声），让LLM学会自动过滤
3. **背景描述**：BLIP2对背景帧1fps标注 → 去重去停用词 → 保留关键词
4. **历史上下文**：训练时50%真实翻译/50%模型预测，推理时自回归使用前句预测

### 损失函数 / 训练策略
- LoRA (rank=4, alpha=16)仅微调Q和V投影，冻结文本嵌入层
- 词级/线索级随机删除增强鲁棒性
- 4×H100 GPU，bfloat16,FlashAttention-2，lr=0.0001

## 实验关键数据

### 主实验：BOBSL测试集

| 方法 | BLEURT↑ | R-L↑ | CIDEr↑ | LLM Score↑ |
|------|---------|------|--------|-----------|
| Sign2GPT | 34.3 | 10.6 | 12.8 | 0.37 |
| 本文(仅视觉) | 37.8 | 15.6 | 37.5 | 0.95 |
| **本文(全模态)** | **40.3** | **16.9** | **41.9** | **1.20** |

### 消融实验

| 配置 | BLEURT↑ | IoU↑ | LLM分数↑ |
|------|---------|------|---------|
| 仅视觉 | 41.0 | 16.6 | 1.29 |
| +伪词汇表 | 41.8 | 17.5 | 1.40 |
| +历史句子 | 42.5 | 18.1 | 1.45 |
| +背景描述 | **43.5** | **18.8** | **1.56** |

### 关键发现
- 背景描述贡献最大(+1.0 BLEURT)，有助于消歧和指代理解
- LoRA微调比冻结LLM提升2.9 BLEURT，证明LLM需要适应手语特性
- How2Sign跨语言验证：R-L达32.5（vs SOTA 27.8），证明方法泛化性

## 亮点与洞察
- 首次系统集成多种上下文线索到LLM框架进行SLT
- 自动化提取无需人工标注（背景描述/伪词汇表全自动）
- 词级/线索级随机删除缩小训练-测试域差
- LLM评估指标比BLEU更能捕捉语义同义性

## 局限与展望
- 历史预测错误传播问题
- 难以区分疑问句/陈述句，频繁遗漏否定词
- Llama3-8B推理延迟可能限制实时应用

## 评分
- 新颖性: ⭐⭐⭐⭐ 上下文利用系统化但LLM微调非新概念
- 实验充分度: ⭐⭐⭐⭐⭐ 三层消融、两个数据集、多指标
- 写作质量: ⭐⭐⭐⭐⭐ 条理清晰，动机充分
- 价值: ⭐⭐⭐⭐⭐ 直接改进无障碍通信

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Learning Effective Sign Features without Text for Gloss-free Sign Language Translation](../../CVPR2026/human_understanding/learning_effective_sign_features_without_text_for_gloss-free_sign_language_trans.md)
- [\[CVPR 2026\] BoostSLT: Boosting Sign Language Translation via a Plug-and-Play Diffusion-Based Semantic Enhancer](../../CVPR2026/human_understanding/boostslt_boosting_sign_language_translation_via_a_plug-and-play_diffusion-based_.md)
- [\[ECCV 2024\] A Simple Baseline for Spoken Language to Sign Language Translation with 3D Avatars](../../ECCV2024/human_understanding/a_simple_baseline_for_spoken_language_to_sign_language_trans.md)
- [\[CVPR 2025\] SemGeoMo: Dynamic Contextual Human Motion Generation with Semantic and Geometric Guidance](semgeomo_dynamic_contextual_human_motion_generation_with_semantic_and_geometric_.md)
- [\[CVPR 2025\] GCE-Pose: Global Context Enhancement for Category-Level Object Pose Estimation](gce-pose_global_context_enhancement_for_category-level_object_pose_estimation.md)

</div>

<!-- RELATED:END -->
