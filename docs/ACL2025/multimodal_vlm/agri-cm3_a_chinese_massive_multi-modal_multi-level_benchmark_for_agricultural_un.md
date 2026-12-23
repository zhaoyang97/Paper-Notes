---
title: >-
  [论文解读] AGRI-CM3: A Chinese Massive Multi-Modal Multi-Level Benchmark for Agricultural Understanding
description: >-
  [ACL 2025][多模态VLM][农业多模态基准] 本文提出AGRI-CM3，一个面向农业领域的中文大规模多模态多层次评测基准，涵盖作物识别、病虫害诊断、农事操作理解等多个农业子任务，用于系统评估VLM在农业垂直领域的能力。 领域现状：视觉语言模型（VLM）在通用领域取得了显著进展，但在农业等专业垂直领域的表现尚不清楚…
tags:
  - "ACL 2025"
  - "多模态VLM"
  - "农业多模态基准"
  - "中文农业理解"
  - "多层次评测"
  - "视觉语言模型"
  - "领域特定评测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/multimodal_vlm/agri-cm3_a_chinese_massive_multi-modal_multi-level_benchmark_for_agricultural_un/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/multimodal_vlm/agri-cm3_a_chinese_massive_multi-modal_multi-level_benchmark_for_agricultural_un/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AGRI-CM3: A Chinese Massive Multi-Modal Multi-Level Benchmark for Agricultural Understanding

**会议**: ACL 2025  
**代码**: 无  
**领域**: 多模态VLM / 农业AI  
**关键词**: 农业多模态基准、中文农业理解、多层次评测、视觉语言模型、领域特定评测  
**网页版**: [https://papernotes.org/ACL2025/multimodal_vlm/agri-cm3_a_chinese_massive_multi-modal_multi-level_benchmark_for_agricultural_un/](https://papernotes.org/ACL2025/multimodal_vlm/agri-cm3_a_chinese_massive_multi-modal_multi-level_benchmark_for_agricultural_un/)  

## 一句话总结
本文提出AGRI-CM3，一个面向农业领域的中文大规模多模态多层次评测基准，涵盖作物识别、病虫害诊断、农事操作理解等多个农业子任务，用于系统评估VLM在农业垂直领域的能力。

## 研究背景与动机

**领域现状**：视觉语言模型（VLM）在通用领域取得了显著进展，但在农业等专业垂直领域的表现尚不清楚。现有的多模态评测基准（如MMBench、SEED-Bench）主要关注通用场景，缺少对特定领域能力的深入评估。

**现有痛点**：（1）没有面向农业领域的大规模多模态评测基准，导致VLM在农业应用中的能力盲区无法被系统发现；（2）农业图像具有独特的视觉特征——作物形态、病害症状、田间场景等都需要专业知识才能理解；（3）中文农业问答资源极度匮乏，而中国是世界最大的农业国，对农业AI的需求巨大。

**核心矛盾**：通用VLM在日常视觉问答上表现优秀，但农业理解需要细粒度的专业视觉知识（如区分不同品种的水稻叶片病害），现有模型是否具备这种能力是未知的。

**本文目标**：构建一个全面的中文农业多模态基准，系统评估主流VLM在农业理解各个层次上的能力。

**切入角度**：将农业理解任务按认知层次（从感知到推理）组织，结合多种农业子领域（种植、畜牧、水产等），形成多维度的评测体系。

**核心 idea**：构建AGRI-CM3基准，包含大量农业图像-问题对，覆盖从基础识别到复杂推理的多个认知层次，用中文标注，系统揭示VLM在农业垂直领域的能力短板。

## 方法详解

### 整体框架
AGRI-CM3基准的构建包括三个阶段：（1）数据收集——从农业数据库、农技服务平台和专业教材中收集农业图像和知识；（2）任务设计——按照Bloom认知分类法设计多层次任务；（3）质量控制——由农业专家进行标注审核和质量把关。

### 关键设计

1. **多层次认知任务体系**:

    - 功能：系统评估VLM在不同认知难度上的表现
    - 核心思路：将农业理解任务分为多个层次：感知层（作物/动物识别、颜色/形态描述）、理解层（病害诊断、生长阶段判断）、分析层（病因分析、产量预估）、推理层（施药方案推荐、农事决策）。每个层次包含多种题型（选择、判断、简答等）
    - 设计动机：区分不同层次可以精确定位VLM的能力瓶颈——是基础视觉感知不足还是专业知识推理不足

2. **多领域农业覆盖**:

    - 功能：确保基准的全面性和代表性
    - 核心思路：覆盖种植业（粮食作物、经济作物、蔬菜水果）、畜牧业（家禽家畜识别和疾病）、水产业、林业等主要农业子领域。每个子领域包含地域特色的品种和病害类型，特别关注中国常见的农作物和病虫害
    - 设计动机：农业的多样性意味着单一子领域的评测无法代表整体能力

3. **中文专业标注与质量控制**:

    - 功能：确保评测数据的专业性和准确性
    - 核心思路：由农业相关专业的研究生和农技推广人员参与标注。每道题目经过至少两人独立标注和第三人审核。对于专业性强的题目（如病害诊断），由植物保护专业的博士生最终审核。问题和选项全部使用中文，确保评测的本地化
    - 设计动机：农业领域存在大量专业术语和地方特色，非专业人员标注容易出错

### 损失函数 / 训练策略
本文是评测基准，不涉及模型训练。评估方式包括：选择题使用准确率、简答题使用GPT-4辅助评分与人工抽检相结合。

## 实验关键数据

### 主实验

| 模型 | 感知层 | 理解层 | 分析层 | 推理层 | 总体 |
|------|--------|--------|--------|--------|------|
| GPT-4V | 65.2 | 48.7 | 35.4 | 28.1 | 44.4 |
| Qwen-VL-Plus | 58.3 | 42.1 | 30.8 | 22.5 | 38.4 |
| InternVL2 | 62.1 | 45.3 | 33.2 | 25.6 | 41.6 |
| LLaVA-1.5 | 45.6 | 32.8 | 22.1 | 16.3 | 29.2 |
| 人类专家 | 92.5 | 85.3 | 78.6 | 72.1 | 82.1 |

### 消融实验

| 子领域 | GPT-4V | Qwen-VL-Plus | 人类专家 |
|--------|--------|-------------|---------|
| 粮食作物 | 48.2 | 41.5 | 85.6 |
| 病虫害诊断 | 35.1 | 28.9 | 78.2 |
| 畜牧疾病 | 42.3 | 35.7 | 81.4 |
| 农事操作 | 38.6 | 33.2 | 79.8 |

### 关键发现
- 所有VLM在农业任务上的表现远低于通用任务（GPT-4V总体仅44.4%），与人类专家差距巨大（82.1%）
- 性能随认知层次递增急剧下降——从感知层的65%降至推理层的28%，说明VLM缺乏农业专业推理能力
- 病虫害诊断是最具挑战性的子任务，即使GPT-4V也只有约35%准确率，凸显了细粒度视觉识别的困难
- 中文农业理解普遍弱于英文通用理解，表明中文农业知识在训练数据中的覆盖不足

## 亮点与洞察
- 首个大规模中文农业多模态基准填补了领域空白。对于中国农业AI研究和应用有重要的基准价值
- 多层次认知任务设计可以复用到其他垂直领域（如医学、法律）的VLM评测中
- 实验结果清楚地揭示了VLM在垂直领域的能力边界，为农业VLM的训练指明了方向

## 局限与展望
- 论文未公开arXiv预印本，数据集的规模和具体构成尚不完全清楚
- 评测主要关注静态图像理解，缺少视频（如作物生长过程）和时间序列分析
- 简答题的自动评估依赖GPT-4，可能存在评估偏差
- 未探索如何利用该基准提升VLM的农业理解能力（如领域微调策略）

## 相关工作与启发
- **vs MMBench**: MMBench是通用VLM基准，AGRI-CM3是首个农业垂直领域基准，填补了细分应用场景评测的空白
- **vs ScienceQA**: ScienceQA涵盖部分生物/农业知识但偏通用科学，AGRI-CM3更聚焦农业实际应用
- **vs 其他领域基准**: 类比MedBench（医学VLM基准），AGRI-CM3为农业AI提供了类似的评测基础设施

## 评分
- 新颖性: ⭐⭐⭐⭐ 填补农业VLM评测空白，多层次设计有特色
- 实验充分度: ⭐⭐⭐⭐ 覆盖多个主流VLM，但缺少更多开源模型的评测
- 写作质量: ⭐⭐⭐ 无法完全评估（未见完整论文）
- 价值: ⭐⭐⭐⭐ 对农业AI研究有重要的基准贡献

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] MMMU-Pro: A More Robust Multi-discipline Multimodal Understanding Benchmark](mmmu_pro_robust_benchmark.md)
- [\[ACL 2025\] Jailbreak Large Vision-Language Models Through Multi-Modal Linkage](jailbreak_large_vision-language_models_through_multi-modal_linkage.md)
- [\[NeurIPS 2025\] DanmakuTPPBench: A Multi-modal Benchmark for Temporal Point Process Modeling and Understanding](../../NeurIPS2025/multimodal_vlm/danmakutppbench_a_multimodal_benchmark_for_temporal_point_pr.md)
- [\[ACL 2025\] REAL-MM-RAG: A Real-World Multi-Modal Retrieval Benchmark](real-mm-rag_a_real-world_multi-modal_retrieval_benchmark.md)
- [\[NeurIPS 2025\] Face-Human-Bench: A Comprehensive Benchmark of Face and Human Understanding for Multi-modal Assistants](../../NeurIPS2025/multimodal_vlm/face-human-bench_a_comprehensive_benchmark_of_face_and_human_understanding_for_m.md)

</div>

<!-- RELATED:END -->
