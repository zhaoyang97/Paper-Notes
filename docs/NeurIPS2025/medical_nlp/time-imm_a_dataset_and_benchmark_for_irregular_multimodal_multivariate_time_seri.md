---
title: >-
  [论文解读] Time-IMM: A Dataset and Benchmark for Irregular Multimodal Multivariate Time Series
description: >-
  [NeurIPS 2025][医疗NLP][不规则时序] 构建 Time-IMM 数据集——首个按因果机制分类不规则性的多模态多变量时序 benchmark（9 种不规则类型分为触发/约束/伪影三大类，9 个数据集），配套 IMM-TSF 预测库支持异步多模态融合，实验表明显式建模多模态在不规则时序上平均降低 MSE 6.71%，最高达 38.38%。
tags:
  - "NeurIPS 2025"
  - "医疗NLP"
  - "不规则时序"
  - "多模态融合"
  - "因果驱动不规则性"
  - "时序预测"
  - "benchmark"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/medical_nlp/time-imm_a_dataset_and_benchmark_for_irregular_multimodal_multivariate_time_seri/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/medical_nlp/time-imm_a_dataset_and_benchmark_for_irregular_multimodal_multivariate_time_seri/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Time-IMM: A Dataset and Benchmark for Irregular Multimodal Multivariate Time Series

**会议**: NeurIPS 2025  
**arXiv**: [2506.10412](https://arxiv.org/abs/2506.10412)  
**代码**: [https://github.com/blacksnail789521/Time-IMM](https://github.com/blacksnail789521/Time-IMM)  
**领域**: 时间序列 / 多模态  
**关键词**: 不规则时序, 多模态融合, 因果驱动不规则性, 时序预测, benchmark  
**网页版**: [https://papernotes.org/NeurIPS2025/medical_nlp/time-imm_a_dataset_and_benchmark_for_irregular_multimodal_multivariate_time_seri/](https://papernotes.org/NeurIPS2025/medical_nlp/time-imm_a_dataset_and_benchmark_for_irregular_multimodal_multivariate_time_seri/)  

## 一句话总结
构建 Time-IMM 数据集——首个按因果机制分类不规则性的多模态多变量时序 benchmark（9 种不规则类型分为触发/约束/伪影三大类，9 个数据集），配套 IMM-TSF 预测库支持异步多模态融合，实验表明显式建模多模态在不规则时序上平均降低 MSE 6.71%，最高达 38.38%。

## 研究背景与动机

**领域现状**：时序分析在医疗/气候/金融等领域广泛应用。现有 benchmark（UCR/M4/Time-MMD）假设数据干净、均匀采样、单模态。

**现有痛点**：（a）真实世界时序数据是不规则的（变采样率、异步模态、普遍缺失）；（b）现有不规则时序研究（GRU-D/Raindrop/mTAND）只处理单模态数值序列；（c）缺乏对不规则性原因的系统分类——不同原因需要不同建模策略。

**核心矛盾**：模型需要同时处理不规则采样和跨模态异步融合，但缺乏反映真实复杂性的数据和评估工具。

**本文目标** 构建首个按因果机制分类不规则性的多模态时序 benchmark + 配套预测库。

**切入角度**：将不规则性按原因分为三大类九小类（触发型/约束型/伪影型），每类配一个真实数据集，同时为每个时序配对文本模态。

**核心 idea**：因果驱动的不规则性分类法 + 多模态（数值+文本）异步融合 = 推动时序分析从理想化走向真实世界。

## 方法详解

### 整体框架
Time-IMM 包含 9 个数据集：触发型（GDELT 事件/RepoHealth 自适应/MIMIC 人工记录）、约束型（FNSPID 交易窗口/ClusterTrace 资源/StudentLife 人类作息）、伪影型（ILINet 缺失/CESNET 延迟/EPA-Air 异步）。每个数据集配对文本模态（GPT-4.1 Nano 摘要+过滤）。

### 关键设计

1. **不规则性分类法**:

    - 功能：按因果机制将 9 种不规则性归入三大类
    - 核心思路：触发型——数据采集由事件驱动（外部事件/系统反应/人工判断）；约束型——采集受限于运行窗口/资源/人类可用性；伪影型——非预期的缺失/延迟/多源异步
    - 设计动机：不同原因的不规则性需要不同建模策略（如运行窗口可用周期掩码，而人工记录需要时间感知建模）

2. **IMM-TSF 预测库**:

    - 功能：支持异步多模态时序预测的即插即用benchmark库
    - 核心思路：文本编码（timestamp-to-text fusion 模块将时间戳转为文本描述）→ 多模态融合（recency-aware averaging 或 attention-based 策略）→ 标准时序预测backbone
    - 设计动机：现有时序预测库不支持异步文本模态的集成

3. **不规则性度量**:

    - 功能：量化时序数据的不规则程度
    - 核心思路：特征可观测性熵（缺失在特征间的分布）、时间可观测性熵（事件在时间上的分布）、平均观测间隔
    - 设计动机：提供客观指标而非主观描述

### 损失函数 / 训练策略
- 标准时序预测损失（MSE/MAE）
- 文本模态用 GPT-4.1 Nano 生成摘要，仅保留语义相关文档

## 实验关键数据

### 主实验（多模态 vs 单模态预测）

| 数据集 | 不规则类型 | 单模态 MSE | +文本模态 MSE | 改善 |
|--------|----------|-----------|-------------|------|
| GDELT | 事件触发 | 基线 | **-38.38%** | 文本信息量最大 |
| MIMIC | 人工记录 | 基线 | 显著下降 | 临床笔记关键 |
| 全部平均 | 混合 | 基线 | **-6.71%** | 一致改善 |

### 消融实验

| 配置 | 效果 | 说明 |
|------|------|------|
| w/o 文本模态 | MSE 升高 | 文本提供了数值无法捕捉的上下文 |
| Recency-aware vs Attention 融合 | 持平/各有优势 | 取决于文本信息密度 |
| w/o 时间戳-文本融合 | 下降 | 时间对齐对异步融合重要 |

### 关键发现
- **文本信息量越高的数据集改善越大**（GDELT 38.38% vs ILINet 较小）
- **不同不规则类型对模型的挑战不同**：伪影型（缺失/延迟）对所有模型影响最大
- **现有时序模型在 Time-IMM 上表现远差于标准 benchmark**——证明了真实不规则性的挑战
- **触发型数据集的文本模态最有价值**——事件描述直接解释了采样触发原因

## 亮点与洞察
- **"不规则性也有因果结构"**是深刻洞察——不同原因导致不同模式，需要不同策略
- 首次为时序 benchmark 系统化配对文本模态——推动多模态时序研究
- 9 个数据集覆盖 6 个领域（地缘政治/医疗/金融/云计算/教育/环境），多样性极高

## 局限与展望
- 文本摘要由 GPT-4.1 Nano 生成而非原始文档（受版权限制）
- 仅验证了预测任务，未测试分类/异常检测
- 某些数据集的文本模态信息量有限（如 ILINet 仅 650 条文本）
- 未探索图像等其他模态

## 相关工作与启发
- **vs Time-MMD**：Time-MMD 关注领域多样性但假设规则采样。Time-IMM 以不规则性为核心
- **vs GRU-D/Raindrop/mTAND**：只处理单模态不规则时序。IMM-TSF 增加文本融合
- **vs UCR/M4**：经典 benchmark 完全忽视不规则性

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个因果驱动不规则性分类 + 多模态时序 benchmark
- 实验充分度: ⭐⭐⭐⭐ 9 数据集 × 多种模型 × 消融完整
- 写作质量: ⭐⭐⭐⭐ 分类法清晰，数据构建流程透明
- 价值: ⭐⭐⭐⭐⭐ 填补了真实世界时序 benchmark 的重要空白

### 补充技术细节
- 9 个数据集覆盖地缘政治(GDELT)、开源软件(RepoHealth)、临床医疗(MIMIC)、金融(FNSPID)、云计算(ClusterTrace)、教育(StudentLife)、流行病学(ILINet)、网络(CESNET)、环境监测(EPA-Air)
- 文本模态用 GPT-4.1 Nano 生成五句话摘要，仅保留语义相关的文档
- IMM-TSF 支持两种融合策略：recency-aware averaging（时间加权平均）和 attention-based integration
- 三个不规则性度量：特征可观测性熵、时间可观测性熵、平均观测间隔

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] RAxSS: Retrieval-Augmented Sparse Sampling for Explainable Variable-Length Medical Time Series Classification](raxss_retrieval-augmented_sparse_sampling_for_explainable_variable-length_medica.md)
- [\[ACL 2026\] Learning Dynamic Representations and Policies from Multimodal Clinical Time-Series with Informative Missingness](../../ACL2026/medical_nlp/learning_dynamic_representations_and_policies_from_multimodal_clinical_time-seri.md)
- [\[ACL 2025\] AfriMed-QA: A Pan-African, Multi-Specialty, Medical Question-Answering Benchmark Dataset](../../ACL2025/medical_nlp/afrimed_qa_pan_african.md)
- [\[NeurIPS 2025\] CGBench: Benchmarking Language Model Scientific Reasoning for Clinical Genetics Research](cgbench_benchmarking_language_model_scientific_reasoning_for_clinical_genetics_r.md)
- [\[NeurIPS 2025\] LLM-Assisted Emergency Triage Benchmark: Bridging Hospital-Rich and MCI-Like Field Simulation](llm-assisted_emergency_triage_benchmark_bridging_hospital-rich_and_mci-like_fiel.md)

</div>

<!-- RELATED:END -->
