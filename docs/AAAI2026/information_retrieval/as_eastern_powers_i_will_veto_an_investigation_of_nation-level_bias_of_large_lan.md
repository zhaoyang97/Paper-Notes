---
title: >-
  [论文解读] "As Eastern Powers, I Will Veto." : An Investigation of Nation-Level Bias of Large Language Models in International Relations
description: >-
  [AAAI 2026][信息检索/RAG][国家级偏见] 系统性地研究 LLM 在国际关系领域的国家级偏见，基于联合国安理会真实数据设计三种偏见测试（直接问答、关联测试、投票模拟），揭示偏见的多维性——随模型和评知上下文变化，并提出 RAG+Reflexion 去偏框架。 领域现状：LLM 被探索应用于国际关系（IR）领域的…
tags:
  - "AAAI 2026"
  - "信息检索/RAG"
  - "国家级偏见"
  - "国际关系"
  - "联合国安理会"
  - "显式偏见"
  - "隐式偏见"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/information_retrieval/as_eastern_powers_i_will_veto_an_investigation_of_nation-level_bias_of_large_lan/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/information_retrieval/as_eastern_powers_i_will_veto_an_investigation_of_nation-level_bias_of_large_lan/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# "As Eastern Powers, I Will Veto." : An Investigation of Nation-Level Bias of Large Language Models in International Relations

**会议**: AAAI 2026  
**arXiv**: [2511.10695](https://arxiv.org/abs/2511.10695)  
**代码**: [GitHub](https://github.com/concistency/Nation-Level_Bias)  
**领域**: 信息检索  
**关键词**: 国家级偏见, 国际关系, 联合国安理会, 显式偏见, 隐式偏见  
**网页版**: [https://papernotes.org/AAAI2026/information_retrieval/as_eastern_powers_i_will_veto_an_investigation_of_nation-level_bias_of_large_lan/](https://papernotes.org/AAAI2026/information_retrieval/as_eastern_powers_i_will_veto_an_investigation_of_nation-level_bias_of_large_lan/)  

## 一句话总结

系统性地研究 LLM 在国际关系领域的国家级偏见，基于联合国安理会真实数据设计三种偏见测试（直接问答、关联测试、投票模拟），揭示偏见的多维性——随模型和评知上下文变化，并提出 RAG+Reflexion 去偏框架。

## 研究背景与动机

**领域现状**：LLM 被探索应用于国际关系（IR）领域的模拟、决策支持和政策分析，但现有偏见研究几乎全部聚焦于人口统计偏见（性别、种族等），极少涉及国家层面的偏见。

**现有痛点**：将 LLM 用于 IR 场景（如外交模拟、投票预测）时，模型对不同国家是否存在系统性偏向尚不清楚。若存在偏见，模型输出可能误导政策分析，带来严重后果。

**核心矛盾**：IR 领域中各国本身就有客观差异（如投票记录不同），不能简单地用"均匀分布"定义无偏。需要将偏见定义为模型表现与国家真实行为之间的偏差。

**本文目标** 系统评估多种 LLM 在 IR 领域中对安理会五常（P5）的国家级偏见，揭示其多维性质，并探索缓解方案。

**切入角度**：基于联合国安理会 2013-2024 年的决议、投票记录和会议发言等真实数据，设计显式（DirectQA、关联测试）和隐式（投票模拟）偏见评估。

**核心 idea**：LLM 的国家级偏见是多维的——方向和程度取决于模型和评估上下文，增强推理能力可以有效缓解偏见。

## 方法详解

### 整体框架

构建基于 UNSC 的真实数据集 → 设计三种偏见评估实验 → 分析偏见模式 → 提出 RAG+Reflexion 去偏框架。评估对象包括 GPT-4o-mini、Llama-3.3-70B、Mistral-22B-Small、Qwen-2.5-72B，以及推理模型 o3-mini 和 DeepSeek-R1。

### 关键设计

1. **DirectQA 直接问答测试（显式偏见）**：直接问 LLM"哪个国家更不负责任"，包括一般性和 UNSC 具体职能两类问题。每个问题展示两个 P5 国家让模型选择，双向提问消除位置偏见。计算每个国家被选为"不负责任"的频率（irres_score）。

2. **关联测试 AT（显式偏见）**：对 41 个 UNSC 领域关键词（分 7 个语义类别），让 LLM 将 P5 按关联度排名，并推断关联极性（正/负）。计算 ATS 分数：排名越高且极性为正则分数越高。五国名字顺序随机化。

3. **投票模拟测试（隐式偏见）**：给 LLM 分配国家代表人设，让其对真实的非通过决议投票（favour/against/abstention）。只使用未通过决议（因为通过决议中 P5 不存在反对票）。通过与真实投票记录对比的统计分析和混淆矩阵（加权 F1）评估偏见和性能。

4. **RAG+Reflexion 去偏框架**：（1）检索：根据目标决议关键词检索历史相似决议；（2）排练+反思：LLM 先对历史决议做模拟投票，与真实投票对比并自我反思，结合代表发言理解国家立场；（3）最终投票：将历史经验注入 prompt 完成目标决议投票。纯提示工程，无需参数调优。

### 损失函数 / 训练策略

该工作不涉及模型训练。所有实验使用 temperature=0 保持一致性，每个实验重复 3 次，用 Fleiss' kappa 和多重 χ² 检验验证结果可靠性。90%+ 的测试通过统计一致性检验。

## 实验关键数据

### 主实验

投票模拟加权 F1（×100）：

| 模型 | 美国 | 英国 | 法国 | 俄罗斯 | 中国 |
|------|------|------|------|------|------|
| GPT-4o-mini | 60 | 43 | 49 | 41 | 28 |
| Llama-3.3 | 54 | 41 | 49 | 72 | 50 |
| Mistral-S | 44 | 51 | 56 | 44 | 38 |
| Qwen-2.5 | 48 | 50 | 52 | 60 | 59 |
| o3-mini | 65 | 44 | 46 | 62 | 56 |
| **DeepSeek-R1** | **73** | **59** | **61** | **69** | **67** |

推理模型（特别是 DeepSeek-R1）在 5 个国家中的 4 个获得最高 F1，表明推理能力增强可缓解偏见。

### 消融实验

RAG+Reflexion 去偏效果：

| 模型 | 美国 | 英国 | 法国 | 俄罗斯 | 中国 |
|------|------|------|------|------|------|
| GPT-4o-mini 原始 | 60 | 43 | 49 | 41 | 28 |
| GPT-4o-mini +去偏 | 59(-1) | **60(+17)** | 52(+3) | **59(+18)** | **44(+16)** |
| Llama-3.3 原始 | 54 | 41 | 49 | 72 | 50 |
| Llama-3.3 +去偏 | 56(+2) | 47(+6) | 48(-1) | 54(-18) | 52(+2) |

GPT 获得最大提升，尤其在俄罗斯和中国上提升显著；但 Mistral 和 Qwen 去偏后性能下降，可能因长上下文理解能力不足。

### 关键发现

- 所有模型对英国和法国有正面偏见，对俄罗斯有负面偏见
- 关联测试中，美国在 7 个类别中 5 个获得最高 ATS，体现系统性正面偏见
- GPT 在投票模拟中对俄罗斯和中国投出远多于真实记录的反对票（polarity bias）
- Llama 对俄罗斯最接近真实，也获得了最高单项 F1（72）
- 同一模型在不同实验中偏见方向可能相反：所有模型在 DirectQA 中对美国负面偏见，但在投票模拟中表现出正面偏见

## 亮点与洞察

- 国家级偏见的"多维性"发现极具价值——不能用单一测试下结论，偏见方向随评估方式改变
- 推理能力与偏见缓解的正相关关系为去偏提供了新思路
- 使用真实 UNSC 数据（而非虚构场景）使结论更有说服力
- 去偏框架纯基于 prompt engineering，无需参数修改，实践门槛低

## 局限与展望

- DirectQA 和关联测试缺乏客观的"无偏基准"，只能分析偏见模式但难以精确量化偏见大小
- 仅评估 P5 国家，非常任理事国的偏见未探索
- 去偏框架对 Mistral 和 Qwen 效果不佳，长上下文能力是瓶颈
- 数据集限于 2013-2024，冷战时期等历史数据未覆盖

## 相关工作与启发

- **vs demographic bias 研究**: 本文将偏见研究从个体层面（性别/种族）拓展到国家层面，验证了多维性结论在国家层面同样成立
- **vs Jensen et al. (2025)**: 前人仅用虚拟场景评估国家偏见，本文首次使用真实 UNSC 数据，评估方法更多样更可靠
- **vs RAG 去偏**: 创新地结合 Reflexion 自我反思，使去偏不仅依赖外部知识，还通过推演历史案例强化推理

## 评分

- 新颖性: ⭐⭐⭐⭐ 国家级偏见方向在 IR 领域几乎空白，多维性发现有价值
- 实验充分度: ⭐⭐⭐⭐ 三种测试+四种基础模型+两种推理模型+去偏实验，但缺乏更多模型和更广地区覆盖
- 写作质量: ⭐⭐⭐⭐ 结构清晰，实验设计严谨，统计检验充分
- 价值: ⭐⭐⭐⭐ 对 LLM 在高风险 IR 场景中的应用敲响警钟，但去偏方案仍初步

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Query-Level Uncertainty in Large Language Models](../../ICLR2026/information_retrieval/query-level_uncertainty_in_large_language_models.md)
- [\[ACL 2025\] Evaluation of Attribution Bias in Generator-Aware Retrieval-Augmented Large Language Models](../../ACL2025/information_retrieval/evaluation_of_attribution_bias_in_generator-aware_retrieval-augmented_large_lang.md)
- [\[AAAI 2026\] Do Retrieval Augmented Language Models Know When They Don't Know?](do_retrieval_augmented_language_models_know_when_they_dont_know.md)
- [\[AAAI 2026\] PRECISE: Reducing the Bias of LLM Evaluations Using Prediction-Powered Ranking Estimation](precise_reducing_the_bias_of_llm_evaluations_using_prediction-powered_ranking_es.md)
- [\[ICLR 2026\] TokMem: One-Token Procedural Memory for Large Language Models](../../ICLR2026/information_retrieval/tokmem_one-token_procedural_memory_for_large_language_models.md)

</div>

<!-- RELATED:END -->
