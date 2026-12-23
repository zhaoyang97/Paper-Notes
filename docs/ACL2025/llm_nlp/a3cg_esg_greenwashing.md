---
title: >-
  [论文解读] Towards Robust ESG Analysis Against Greenwashing Risks: A3CG
description: >-
  [ACL 2025][LLM 其他][ESG分析] 提出 A3CG 数据集和方面-行动分析任务（从可持续性声明中提取方面及其行动类型：已实施/计划中/不确定），通过跨类别泛化设置评估 NLP 方法抵御漂绿风险的鲁棒性，发现监督学习（GRACE F1=47.51）优于 LLM（Claude 3.5 F1=42.03）但泛化效率更差。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "ESG分析"
  - "漂绿检测"
  - "方面-行动分析"
  - "跨类别泛化"
  - "可持续性报告"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/a3cg_esg_greenwashing/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/a3cg_esg_greenwashing/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Towards Robust ESG Analysis Against Greenwashing Risks: A3CG

**会议**: ACL 2025  
**arXiv**: [2502.15821](https://arxiv.org/abs/2502.15821)  
**代码**: [https://github.com/keanepotato/a3cg_greenwash](https://github.com/keanepotato/a3cg_greenwash)  
**领域**: 其他  
**关键词**: ESG分析, 漂绿检测, 方面-行动分析, 跨类别泛化, 可持续性报告  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/a3cg_esg_greenwashing/](https://papernotes.org/ACL2025/llm_nlp/a3cg_esg_greenwashing/)  

## 一句话总结
提出 A3CG 数据集和方面-行动分析任务（从可持续性声明中提取方面及其行动类型：已实施/计划中/不确定），通过跨类别泛化设置评估 NLP 方法抵御漂绿风险的鲁棒性，发现监督学习（GRACE F1=47.51）优于 LLM（Claude 3.5 F1=42.03）但泛化效率更差。

## 研究背景与动机
**领域现状**：可持续性报告是评估企业 ESG 表现的关键工具。NLP 方法（主题分析、RAG 等）可自动提取 ESG 洞察，但现有方法未考虑漂绿（greenwashing）——企业发布误导性、夸大的可持续性声明。

**现有痛点**：现有 NLP 方法提取的洞察可能反映的是模糊修辞而非真实的可持续性行动。同时，企业可能策略性地改变报告内容以偏重某些领域，使训练于特定类别的模型失效。

**核心矛盾**：仅提取"方面"（如"碳排放"）不够——还需要判断企业对该方面采取的行动类型是"已实施"、"计划中"还是"含糊不清"。后者正是漂绿的典型特征。

**本文要解决**：(1) 如何从可持续性声明中细粒度提取方面-行动对？(2) 当报告涉及训练时未见的可持续性类别时，模型能否泛化？

**切入角度**：将 ABSA（方面级情感分析）的范式迁移到 ESG 领域，将"情感"替换为"行动类型"，同时引入跨类别泛化评估。

**核心idea**：通过将可持续性声明分解为（方面, 行动）对并区分三种行动类型，可以透明地标记出"不确定"类行动即潜在漂绿，使 ESG 分析基于可验证行动而非模糊修辞。

## 方法详解

### 整体框架
A3CG 任务：给定可持续性声明，提取所有（方面, 行动）对。方面是声明中提到的可持续性实体/目标/活动（如"碳排放减少"），行动是三分类：已实施（Implemented）、计划中（Planning）、不确定（Indeterminate）。后者标记模糊/非承诺性语言，关联漂绿风险。

### 关键设计

1. **数据集构建（A3CG）**:

    - 功能：从 1,679 份新加坡交易所上市公司可持续性报告（2017-2022）中收集 2,004 条声明
    - 核心思路：5 名可持续性领域的博士/博后标注者 + 3 名验证者。标注者先经过多轮试标注直至准确率≥95%，然后每日标注，每 3 天讨论不确定案例（多数投票），每 3 天抽查 20% 验证
    - 设计动机：2,723 个方面-行动对覆盖 10 个可持续性类别。33.2% 的声明不含方面-行动对（模拟真实场景）。行动分布：已实施 53.6%、不确定 32.5%、计划中 13.9%

2. **跨类别泛化评估设计**:

    - 功能：测试模型在训练时未见的可持续性类别上的表现
    - 核心思路：将数据集分为 3 折，每折排除 3-4 个类别构建未见测试集（US），同时构建已见类别的控制测试集（S）。3 折的排除类别不重叠，确保全面覆盖
    - 设计动机：企业可能在不同年份侧重不同 ESG 领域，模型需要对新出现的可持续性主题仍然有效。区别于跨域泛化，跨类别是同一领域内的分布偏移

3. **对比学习 vs 对抗学习**:

    - 功能：评估两种泛化策略在跨类别设置下的效果
    - 核心思路：对比学习（CL）用监督对比损失预训练，让同类别样本聚集、异类别分散；对抗学习（AL）用梯度反转层学习类别无关特征
    - 设计动机：CL 的泛化效果一致优于 AL（T5+CL US Avg=43.99 vs T5+AL=42.82），因为 CL 学到的类别区分性特征可迁移，而 AL 的特征坍缩可能抑制了有用的类别特异信息

## 实验关键数据

### 主实验
方面-行动分析（AAA）在未见类别上的平均 F1：

| 方法类型 | 方法 | US Avg F1 | Δ (US-S) |
|----------|------|-----------|----------|
| 监督 | GRACE | **47.51** | -14.45 |
| 监督 | CONTRASTE | 46.34 | -21.13 |
| 监督 | T5+CL | 43.99 | -22.91 |
| LLM | Claude 3.5+FS | 42.03 | -0.92 |
| LLM | DeepSeek V3 | 41.08 | -0.88 |
| LLM | GPT-4o+FS | 40.41 | +0.99 |
| LLM | Llama 3 70B | 20.67 | -0.64 |

### 子任务分析

| 发现 | 详情 |
|------|------|
| ATE vs AC 难度 | 行动分类（AC）F1 显著低于方面提取（ATE），跨所有方法 |
| 监督模型主要问题 | ATE recall 暴跌（未见类别中语义明显的可持续性方面也检测不到） |
| LLM 主要问题 | 环境类方面 recall 高于非环境类（预训练偏见），语用推理弱 |
| CL vs AL | CL 在 T5 上 US +2.87, BERT-ST 上 +11.87，一致优于 AL |

### 关键发现
- **监督模型绝对性能最佳但泛化效率最差**：GRACE 最高 F1=47.51 但 Δ=-14.45（从已见到未见掉 14.45 点），而 LLM 的 Δ 几乎为 0
- **LLM 存在环境类偏见**：ATE recall 在环境相关类别（资源优化、排放控制、生态保护）系统性高于非环境类别，可能因预训练数据中"可持续性≈环保"的刻板关联
- **LLM 语用推理是短板**：模态误读（把犹豫表述当确定承诺）、否定处理、未归因声明、未来依赖判断——这些都是漂绿中常见的语言策略
- **监督模型句法推理是短板**：省略、歧义句法导致行动分类错误

## 亮点与洞察
- **将 ABSA 范式迁移到 ESG 领域是一个自然且有效的设计**：将"情感极性"替换为"行动类型"，使得成熟的 ABSA 方法可以复用，降低了方法开发门槛
- **跨类别泛化是一个被忽视但重要的评估维度**：不同于跨域，同一领域内的类别偏移更难察觉但同样影响性能。这个设置可推广到其他领域
- **发现了监督模型和 LLM 互补的错误模式**：监督模型擅长语用但弱于句法，LLM 相反。提示可以通过混合方法取长补短

## 局限与展望
- 仅覆盖英文可持续性报告，缺乏多语言支持
- 未测试对小型 LLM（如 Llama 3 8B）进行 LoRA 微调的效果
- "不确定"行动类别不等于漂绿——真正的漂绿检测需要更多外部验证
- 数据来源限于新加坡交易所上市公司，行业和地区代表性有限

## 相关工作与启发
- **vs Stammbach et al. (2022)**：环境声明检测只做二分类（是否为环境声明），A3CG 更细粒度——同时提取方面和判断行动类型
- **vs 标准 ABSA 数据集（Rest15等）**：A3CG 规模相当（2,004 vs ~1,500），但领域和标签体系不同，验证了 ABSA 方法的可迁移性
- NLP 在金融/ESG 领域的应用日益重要，A3CG 填补了"抗漂绿鲁棒分析"的数据集空白

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个针对漂绿风险的 ESG 方面-行动分析数据集，跨类别泛化设计新颖
- 实验充分度: ⭐⭐⭐⭐ 监督+LLM全面对比，有学习范式消融和详细错误分析
- 写作质量: ⭐⭐⭐⭐ 结构清晰，错误分析深入，图表丰富
- 价值: ⭐⭐⭐ 应用领域较窄（ESG 报告分析），但方法论对其他领域有参考意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] SDD: Self-Degraded Defense against Malicious Fine-tuning](sdd_self-degraded_defense_against_malicious_fine-tuning.md)
- [\[ACL 2025\] Enabling LLM Knowledge Analysis via Extensive Materialization](enabling_llm_knowledge_analysis_via_extensive_materialization.md)
- [\[ACL 2025\] Concreteness Versus Abstractness: A Selectivity Analysis in LLMs](concreteness_versus_abstractness_a_selectivity_analysis_in_llms.md)
- [\[ACL 2025\] Beware of Your Po! Measuring and Mitigating AI Safety Risks in Role-Play Fine-Tuning of LLMs](sarft_roleplay_safety.md)
- [\[ACL 2025\] Robust Utility-Preserving Text Anonymization Based on Large Language Models](robust_utility-preserving_text_anonymization_based_on_large_language_models.md)

</div>

<!-- RELATED:END -->
