---
title: >-
  [论文解读] Does Time Have Its Place? Temporal Heads Where Language Models Recall Time-specific Information
description: >-
  [ACL 2025][LLM 其他][时间头] 通过 EAP-IG 电路分析在 Llama-2/Qwen/Phi-3 中发现了专门处理时间条件知识的"时间头"（Temporal Heads），消融这些头只降低时间知识准确率（降 3-9%）而不影响时间无关知识和通用 QA，并展示了通过注入时间头激活值实现选择性时间知识编辑的可能性。
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "时间头"
  - "注意力头"
  - "知识电路"
  - "EAP-IG"
  - "时间知识编辑"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/does_time_have_its_place_temporal_heads_where_language_models_recall_time-specif/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/does_time_have_its_place_temporal_heads_where_language_models_recall_time-specif/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Does Time Have Its Place? Temporal Heads Where Language Models Recall Time-specific Information

**会议**: ACL 2025  
**arXiv**: [2502.14258](https://arxiv.org/abs/2502.14258)  
**代码**: [https://github.com/dmis-lab/TemporalHead](https://github.com/dmis-lab/TemporalHead)  
**领域**: LLM/NLP  
**关键词**: 时间头, 注意力头, 知识电路, EAP-IG, 时间知识编辑  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/does_time_have_its_place_temporal_heads_where_language_models_recall_time-specif/](https://papernotes.org/ACL2025/llm_nlp/does_time_have_its_place_temporal_heads_where_language_models_recall_time-specif/)  

## 一句话总结
通过 EAP-IG 电路分析在 Llama-2/Qwen/Phi-3 中发现了专门处理时间条件知识的"时间头"（Temporal Heads），消融这些头只降低时间知识准确率（降 3-9%）而不影响时间无关知识和通用 QA，并展示了通过注入时间头激活值实现选择性时间知识编辑的可能性。

## 研究背景与动机

**领域现状**：LLM 存储了大量随时间变化的事实知识（如某年的总统、CEO、运动员所在球队等），已有研究表明 LLM 具有一定的时间感知能力——给定 "In 1999, [X] was a member of sports team" 提示时能生成正确的时间相关答案。

**现有痛点**：知识编辑方法（如 ROME、MEMIT）作用于 MLP 层做全局性编辑，难以精准操作时间维度的知识——修改"2023年的 CEO"可能意外影响"2024年的 CEO"。现有工作主要通过外部评测研究时间知识，对模型内部如何编码和区分不同时间条件下的知识缺乏理解。

**核心矛盾**：LLM 似乎能区分不同年份的事实，但模型架构中到底哪些组件负责这种时间条件化的知识检索？是否存在专门的"时间处理单元"？

**本文目标**：(a) 定位 LLM 中处理时间知识的具体注意力头；(b) 验证这些头的选择性——只影响时间知识不影响通用能力；(c) 探索利用这些头进行定向时间知识编辑。

**切入角度**：将知识电路分析（Knowledge Circuit Analysis）从静态事实扩展到时间维度——对同一 (subject, relation) 在不同年份 $T_k$ 下构建 Temporal Knowledge Circuit (TKC)，找出在所有年份电路中反复出现但不出现在时间无关电路中的注意力头。

**核心 idea**：扩展 EAP-IG 电路分析到时间维度，发现并验证了 LLM 中专门处理时间条件知识的"时间头"。

## 方法详解

### 整体框架

输入：时间条件化的知识三元组 $(T_k, s, r) \to o_k$（如 "In 2004, David Beckham was a member of → Real Madrid"）。输出：识别出 Temporal Heads 的位置及其功能验证。整体 pipeline 分四个阶段：(1) 用 EAP-IG 构建多个年份的时间知识电路 TKC；(2) 对比 TKC 与时间无关知识电路 KC，找出时间专属节点（Temporal Heads）；(3) 通过消融实验验证时间头的选择性；(4) 通过注意力值注入实现时间知识编辑。

### 关键设计

1. **Temporal Knowledge Circuit (TKC) 构建**

    - 功能：为每个年份 $T_k$ 和知识类别分别构建知识电路子图
    - 核心思路：定义时间变体的边重要性评分 $S(e_i, T_k) = \log p_G(o_k | s, r, T_k) - \log p_{G/e_i}(o_k | s, r, T_k)$，其中 $p_{G/e_i}$ 是消融边 $e_i$ 后的预测概率。保留 $S(e_i, T_k) > \tau$ 的边构成 TKC
    - 设计动机：传统知识电路只分析静态三元组 $(s, r, o)$，无法捕捉时间条件化。通过引入 $T_k$ 参数，可以分离出专门响应时间条件的电路组件

2. **EAP-IG（Effective Attribution Pruning with Integrated Gradients）电路发现**

    - 功能：精确量化每条边/节点对正确预测的贡献
    - 核心思路：使用 TransformerLens 拦截模型组件，对每条边计算 Integrated Gradients 归因分数，然后剪枝低贡献边。对 clean prompt 和 corrupted prompt 分别前向传播，比较差异
    - 设计动机：相比简单的零化消融，IG 提供了更平滑的归因估计，能更准确地识别关键边。用 Circuit Reproduction Score (CRS) 评估剪枝后电路对原模型行为的复现程度

3. **Temporal Head 识别与验证**

    - 功能：从多个 TKC 的交集中找出时间专属注意力头
    - 核心思路：在所有年份（1999/2004/2009）和知识类别的 TKC 中反复出现、但不出现在时间无关电路中的注意力头被标记为 Temporal Head。Llama-2 中是 a15.h0 和 a18.h3；Qwen1.5 中是 a17.h15；Phi-3 中是 a10.h13
    - 设计动机：仅在单个电路出现的头可能是噪声，跨年份一致出现才是真正的时间处理机制

4. **消融推理（Ablation Inference）**

    - 功能：将时间头的输出权重设为零，测量模型行为变化
    - 核心思路：设时间头输出为零后，重新计算所有候选对象 $O$ 的 log 概率。用 softmax 归一化后的概率分布评估 Target（正确答案）vs Non-Target（其他年份答案）的概率变化
    - 与之前方法的区别：不是只看最终答案对不对，而是分析整个概率分布的偏移，能更细粒度地观察时间头对不同年份知识的差异化影响

5. **时间知识编辑（Temporal Knowledge Editing）**

    - 功能：通过注入时间头的注意力值来修正错误的时间知识
    - 核心思路：从 source_prompt（模型回答正确的时间查询）提取时间头 $\mathbf{a}_{\text{src}}$ 的激活值，对多个 source 取平均，然后以系数 $\lambda$ 缩放后注入 target_prompt（模型回答错误的时间查询）的对应位置。使用 forward hook 机制动态修改，不改变模型参数
    - 设计动机：如果时间头确实是时间知识的关键通道，那么操纵其激活值应该能定向修改时间知识。实验测试 $\lambda = 1, 3, 6$ 三种注入强度

### 训练策略
本文不涉及训练，所有实验在预训练模型上零样本进行，使用贪婪解码。

## 实验关键数据

### 主实验：时间头消融对不同知识类型的影响

| 模型 | 时间头位置 | 时间知识(%) | 时间无关(%) | QA (F1) |
|------|-----------|------------|------------|---------|
| Llama-2-7b (baseline) | a15.h0, a18.h3 | 29.7 | 61.8 | 55.4 |
| Llama-2-7b (消融) | — | 25.6 ↓4.1 | 61.7 | 54.9 |
| Qwen1.5-7B (baseline) | a17.h15 | 22.4 | 62.7 | 49.7 |
| Qwen1.5-7B (消融) | — | 19.8 ↓2.6 | 62.6 | 49.5 |
| Phi-3-mini (baseline) | a10.h13 | 35.4 | 59.8 | 46.8 |
| Phi-3-mini (消融) | — | 26.0 ↓9.4 | 60.6 | 46.2 |

### 消融实验：电路再现分数与 Prompt 变体鲁棒性

| 知识类型 | 类别 | 平均节点数 | 平均边数 | CRS |
|---------|------|----------|---------|-----|
| 时间知识 | Sports (Nicolas Anelka) | 29 | 37 | 74.14 |
| 时间知识 | Sports (David Beckham) | 43 | 80 | 39.53 |
| 时间知识 | Presidents (Argentina) | 42 | 102 | 60.97 |
| 时间知识 | Presidents (South Korea) | 46 | 110 | 65.55 |
| 时间知识 | CEO (Hewlett-Packard) | 52 | 115 | 53.49 |
| 时间知识 | 平均 | 42 | 87 | **54.56** |
| 时间无关 | Object Superclass | 43 | 56 | 44.47 |
| 时间无关 | Geometric Shape | 52 | 118 | 76.09 |
| 时间无关 | Roman Numerals | 43 | 135 | 95.70 |
| 时间无关 | 平均 | 54 | 110 | **67.33** |

| Prompt 格式 (Llama-2) | Baseline (%) | 消融 (%) | 下降 |
|------------------------|-------------|---------|------|
| "In XXXX, ..." (基础) | 29.7 | 25.6 | -4.1 |
| "In year XXXX, ..." (变体) | 33.4 | 30.0 | -3.4 |
| "In XXXX, which ..." (问答) | 34.5 | 30.1 | -4.4 |

### 关键发现
- **时间头的选择性极强**：消融时间头使时间知识下降 3-9%，但时间无关知识和 QA 几乎不受影响（下降 <0.6 F1）
- **不同年份受消融影响不同**：a18.h3 对 2004 年知识影响显著，但对 2002 年影响较小；在知识边界过渡期（如 2002→2003 总统换届）non-target 概率显著上升
- **时间头跨模型存在但位置不同**：Llama-2 的 a15.h0/a18.h3 vs Qwen 的 a17.h15 vs Phi-3 的 a10.h13
- **备份时间头在低阈值（70-80%）出现**：如 a0.h15, a20.h17, a31.h25，提供冗余保障
- **不存在时间无关知识专属头**：通用知识头被复用于时间任务，但反过来时间头不被通用任务使用
- **文本别名同样激活时间头**：用 "In the year the Summer Olympics were held in Athens" 替代 "In 2004"，时间头仍然出现（CRS 降到 40.3 但头仍可识别）
- **时间知识编辑有效**：通过注入 a18.h3 激活值，成功将错误回答（"Vladimir Putin"）修正为正确回答（"Dmitry Medvedev"），a18.h3 的编辑成功率最高

## 亮点与洞察
- **时间头的"选择性消融"范式**：这是首次系统性识别 LLM 中时间知识处理的专属组件。消融时间头只"关闭"时间知识通道而保留其他能力，说明 LLM 内部确实存在功能分化的注意力头
- **时间编辑的最小侵入性**：通过 forward hook 注入单个头的激活值就能修改时间知识，不需要重训练或修改参数。这为精准的时间知识更新提供了新路径
- **可迁移的方法论**：EAP-IG + 跨条件电路对比的范式可以直接迁移到其他条件化知识研究——例如地理条件知识（"In France, ..."）、身份条件知识（"As a doctor, ..."）等，只需替换条件变量

## 局限与展望
- **仅分析 7B 级小模型**：Llama-2-7B、Qwen1.5-7B、Phi-3-mini，更大模型（70B+）的时间头行为未知
- **EAP-IG 不支持 GQA**：无法直接分析 Llama-3 等使用 Grouped-Query Attention 的新模型（虽然作者补充分析发现 Llama-3 中也存在时间头 a18.h15/a23.h26，但电路质量不够好）
- **时间定义局限于年份**：只测试了 "In XXXX" 形式的年份条件，更复杂的时间推理（"before/after"、"during the Cold War"、季节/月份粒度）未覆盖
- **编辑成功率有限**：知识编辑在 prompt 变体下成功率降半（8→4），说明方法鲁棒性还不够。与 ROME/MEMIT 等方法的结合可能提升效果
- **单一时间条件位置**：时间条件总是放在 subject 前面，不同位置（如句末）是否影响时间头激活未测试

## 相关工作与启发
- **vs Knowledge Neurons (Dai et al., 2022)**：他们关注 MLP 层中存储知识的神经元，本文聚焦注意力头中的时间处理机制。两者互补——MLP 存储知识内容，注意力头路由时间条件
- **vs ROME/MEMIT (Meng et al., 2022)**：知识编辑方法作用于 MLP 层做广谱编辑，本文的时间头编辑更精准但仅限于时间维度
- **vs Retrieval Heads (Wu et al., 2024)**：他们发现检索头负责从上下文中复制信息，时间头则负责基于时间条件路由知识。两者可能存在功能交互
- **vs Subject/Relation Heads (Chughtai et al., 2024)**：他们发现主语头和关系头，本文的时间头可视为另一类语义头。三类头如何协作完成条件化知识检索是有趣的后续方向

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性发现并验证 LLM 中的时间头，方法论可迁移
- 实验充分度: ⭐⭐⭐⭐ 3 模型 + 多类知识 + 消融 + prompt 变体 + 别名测试 + 编辑应用，但模型规模受限
- 写作质量: ⭐⭐⭐⭐ 分析逻辑清晰，图表丰富，但部分英文写作有语法小错
- 价值: ⭐⭐⭐⭐ 对时间知识编辑和 LLM 可解释性有直接应用前景，但从发现到实用还有距离

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] ChronoSense: Exploring Temporal Understanding in Large Language Models with Time Intervals of Events](chronosense_exploring_temporal_understanding_in_large_language_models_with_time_.md)
- [\[ACL 2025\] DeAL: Decoding-time Alignment for Large Language Models](deal_decoding_time_alignment.md)
- [\[ACL 2025\] Improving Contextual Faithfulness of Large Language Models via Retrieval Heads-Induced Optimization](improving_contextual_faithfulness_of_large_language_models_via_retrieval_heads-i.md)
- [\[ACL 2025\] Nudging: Inference-time Alignment of LLMs via Guided Decoding](nudging_inference_time_alignment.md)
- [\[ACL 2025\] UnSeenTimeQA: Time-Sensitive Question-Answering Beyond LLMs' Memorization](unseentimeqa_time-sensitive_question-answering_beyond_llms_memorization.md)

</div>

<!-- RELATED:END -->
