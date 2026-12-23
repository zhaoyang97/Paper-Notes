---
title: >-
  [论文解读] Guess or Recall? Training CNNs to Classify and Localize Memorization in LLMs
description: >-
  [AAAI 2026][LLM 其他][memorization taxonomy] 在 LLM 注意力权重上训练 CNN 来评估记忆化分类法与实际注意力机制的对齐程度，提出新的三类分类法（Guess/Recall/Non-Memorized），最小 F1 从 64.7% 提升至 89.0%，并定位了不同记忆类型分别依赖低层（Guess）和高层（Recall）注意力。
tags:
  - "AAAI 2026"
  - "LLM 其他"
  - "memorization taxonomy"
  - "注意力机制"
  - "CNN classifier"
  - "LLM privacy"
  - "verbatim memorization"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/llm_nlp/guess_or_recall_training_cnns_to_classify_and_localize_memorization_in_llms/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/llm_nlp/guess_or_recall_training_cnns_to_classify_and_localize_memorization_in_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Guess or Recall? Training CNNs to Classify and Localize Memorization in LLMs

**会议**: AAAI 2026  
**arXiv**: [2508.02573](https://arxiv.org/abs/2508.02573)  
**代码**: [https://github.com/orailix/cnn-4-llm-memo](https://github.com/orailix/cnn-4-llm-memo)  
**领域**: LLM/NLP  
**关键词**: memorization taxonomy, attention analysis, CNN classifier, LLM privacy, verbatim memorization  
**网页版**: [https://papernotes.org/AAAI2026/llm_nlp/guess_or_recall_training_cnns_to_classify_and_localize_memorization_in_llms/](https://papernotes.org/AAAI2026/llm_nlp/guess_or_recall_training_cnns_to_classify_and_localize_memorization_in_llms/)  

## 一句话总结
在 LLM 注意力权重上训练 CNN 来评估记忆化分类法与实际注意力机制的对齐程度，提出新的三类分类法（Guess/Recall/Non-Memorized），最小 F1 从 64.7% 提升至 89.0%，并定位了不同记忆类型分别依赖低层（Guess）和高层（Recall）注意力。

## 研究背景与动机

**领域现状**：LLM 会逐字记忆大量训练数据，引发隐私和法律问题。Prashanth et al. 提出四类分类法（Non-memorized/Recite/Reconstruct/Recollect），基于困惑度和 token 频率等高层特征区分记忆类型。

**现有痛点**：现有分类法基于高层语义特征定义，但未验证是否反映模型内部的不同注意力机制。CNN 分类实验揭示频繁的错分类。

**核心矛盾**：Recollect 类（少次记忆）并不对应独特注意力模式，很多样本应归入 Recite 或 Reconstruct。

**本文目标** 找到与 LLM 注意力机制真正对齐的记忆化分类法。

**切入角度**：将分类法评估转化为分类任务——好的分类法应让 CNN 轻松区分各类注意力权重模式。

**核心 idea**：用 CNN 分类性能作为分类法质量度量，系统搜索 54 种候选分类法找到最优。

## 方法详解

### 整体框架

1. 从 Pythia 模型的训练集 The Pile 中收集 32-extractable 样本
2. 提取所有层所有头的注意力权重矩阵 $\mathbf{A}_l^h \in \mathbb{R}^{64 \times 64}$
3. 在给定分类法下训练 CNN 分类器
4. 用最小 F1 评估分类法与注意力机制对齐程度
5. 系统搜索 54 种候选分类法找到最优

### 关键设计

1. **CNN 分类器架构**

    - 功能：在注意力权重上分类不同记忆类型
    - 核心思路：两层卷积 + ReLU + Dropout + MaxPooling + 两层全连接。输入通道数=模型层数（对 head 做 max-pooling）
    - 设计动机：记忆化样本中的注意力模式（重复子序列对角线、换行符垂直条）本质上是平移不变的，CNN 天然适合

2. **分类法参数化与系统搜索**

    - 功能：将分类法建模为决策树，系统探索所有候选
    - 核心思路：定义两类决策节点——Duplication-based（按训练集重复次数 $\delta$ 划分）和 Completion-based（按 ROUGE 分数 $\lambda, \gamma$ 判断 suffix 可预测性）。组合 54 种分类法
    - 设计动机：避免人工设计偏差，数据驱动找最优

3. **赢家分类法：Non-Memo / Guess / Recall**

    - Guess：suffix 大部分 token 可从 prefix 推断（ROUGE-1 > 0.5, ROUGE-L > 0.5）
    - Recall：真正从训练数据中回忆出来的样本
    - 关键发现：不需要按重复次数细分，重复不改变记忆本质

4. **定制可解释性技术**

    - 功能：定位注意力权重中对每种记忆类型贡献最大的区域
    - 核心思路：引导反向传播计算判别性贡献 $\mathbf{C}_l^h$，乘以实际注意力值后跨 head max-pooling、跨样本平均得到 $\Delta_l[t_0]$
    - 设计动机：标准 GradCAM 在 36 通道下失效，需定制方法

### 损失函数 / 训练策略

交叉熵损失。每个分类法训练 8 个 CNN × 3 个模型规模 × 3 个 epoch = 144,000 测试预测。有意用少量数据聚焦显著模式。

## 实验关键数据

### 主实验

| 分类法 | 类别数 | 最小 F1 | 归一化 F1 |
|--------|-------|---------|----------|
| Prashanth et al. | 4 | 64.7% | — |
| 最佳 4 类 | 4 | 72.8% | 63.7% |
| **本文 (3类)** | **3** | **89.0%** | **83.6%** |

### 记忆定位结果

| 记忆类型 | 关键层 | 注意力模式 | 说明 |
|---------|--------|-----------|------|
| Guess | 低层 (6-9) | 对角线模式 | 语法/模板依赖 |
| Recall | 高层 (31-36) | 对角线下方短程交互 | 用相邻 token 填充间隙 |
| Non-Memo | 中间层 | 广泛分布 | 通用语言建模能力 |

### 关键发现
- **少次记忆是假象**：Recollect 的低 F1 说明它不对应独特注意力机制
- **重复不改变记忆本质**：最优分类法不依赖重复次数
- **Guess 和 Recall 依赖不同层**：低层处理语法依赖，高层处理短程回忆

## 亮点与洞察
- **方法论创新**：用分类器性能评估科学分类法质量的思路可广泛迁移。
- **弥合对立发现**：Stoehr 发现低层重要、Menta 发现高层重要，本文统一解释——低层对应 Guess，高层对应 Recall。
- **隐私研究启示**：很多"被记忆"的样本实际是被猜出来的，对缓解策略有直接影响。

## 局限与展望
- 仅验证 Pythia 系列，受限于需要完整训练数据
- 仅分析注意力块，忽略 FFN 层
- 通过 CNN 间接定位，非直接消融
- 32-extractable 定义局限，近似记忆化未涵盖

## 相关工作与启发
- **vs Prashanth et al.**: 4 类分类法 F1 仅 64.7%，本文 3 类达 89.0%，Recollect 是假象
- **vs Stoehr et al.**: 他们发现低层注意力头重要，本文解释这主要是 Guess（代码占 54%）
- **vs Menta et al.**: 他们关闭高层减少记忆化，本文解释这主要影响 Recall

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 用分类器性能评估分类法的方法论是独创的
- 实验充分度: ⭐⭐⭐⭐ 54 种分类法系统搜索 + 3 种模型规模 + 定制可解释性
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑链条清晰，从问题到方法到发现衔接紧密
- 价值: ⭐⭐⭐⭐⭐ 对 LLM 记忆化理解有范式级贡献

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] UnSeenTimeQA: Time-Sensitive Question-Answering Beyond LLMs' Memorization](../../ACL2025/llm_nlp/unseentimeqa_time-sensitive_question-answering_beyond_llms_memorization.md)
- [\[ACL 2026\] VOYAGER: A Training Free Approach for Generating Diverse Datasets using LLMs](../../ACL2026/llm_nlp/voyager_a_training_free_approach_for_generating_diverse_datasets_using_llms.md)
- [\[ACL 2025\] Token Prepending: A Training-Free Approach for Eliciting Better Sentence Embeddings from LLMs](../../ACL2025/llm_nlp/token_prepending_training_free.md)
- [\[ACL 2025\] Lost in Literalism: How Supervised Training Shapes Translationese in LLMs](../../ACL2025/llm_nlp/lost_in_literalism_how_supervised_training_shapes_translationese_in_llms.md)
- [\[ICML 2025\] Regress, Don't Guess — A Regression-like Loss on Number Tokens for Language Models](../../ICML2025/llm_nlp/regress_dont_guess_--_a_regression-like_loss_on_number_tokens_for_language_model.md)

</div>

<!-- RELATED:END -->
