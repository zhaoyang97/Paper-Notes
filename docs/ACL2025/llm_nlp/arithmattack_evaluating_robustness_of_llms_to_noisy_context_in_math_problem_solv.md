---
title: >-
  [论文解读] ArithmAttack: Evaluating Robustness of LLMs to Noisy Context in Math Problem Solving
description: >-
  [ACL 2025][LLM 其他][LLM鲁棒性] 提出 ArithmAttack，通过在数学题上下文中随机插入标点符号（不改变任何单词）来测试 LLM 的鲁棒性，发现八个主流 LLM（包括 Llama3、Mistral、DeepSeek）在面对这种简单噪声时性能都显著下降。 领域现状：LLM 在数学推理任务上不断进步…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "LLM鲁棒性"
  - "数学推理"
  - "对抗攻击"
  - "标点噪声"
  - "ArithmAttack"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/arithmattack_evaluating_robustness_of_llms_to_noisy_context_in_math_problem_solv/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/arithmattack_evaluating_robustness_of_llms_to_noisy_context_in_math_problem_solv/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ArithmAttack: Evaluating Robustness of LLMs to Noisy Context in Math Problem Solving

**会议**: ACL 2025  
**arXiv**: [2501.08203](https://arxiv.org/abs/2501.08203)  
**代码**: 无  
**领域**: LLM / 鲁棒性  
**关键词**: LLM鲁棒性, 数学推理, 对抗攻击, 标点噪声, ArithmAttack  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/arithmattack_evaluating_robustness_of_llms_to_noisy_context_in_math_problem_solv/](https://papernotes.org/ACL2025/llm_nlp/arithmattack_evaluating_robustness_of_llms_to_noisy_context_in_math_problem_solv/)  

## 一句话总结
提出 ArithmAttack，通过在数学题上下文中随机插入标点符号（不改变任何单词）来测试 LLM 的鲁棒性，发现八个主流 LLM（包括 Llama3、Mistral、DeepSeek）在面对这种简单噪声时性能都显著下降。

## 研究背景与动机
**领域现状**：LLM 在数学推理任务上不断进步，但其对输入噪声的鲁棒性尚未被充分研究。已有工作研究了同义词替换、拼写错误、无关上下文注入等攻击方式。

**现有痛点**：现有对抗攻击方法通常会改变文本的语义内容（如替换词语、添加不相关信息），这使得难以区分性能下降到底是因为语义被改变还是模型不够鲁棒。

**核心矛盾**：是否存在一种攻击方式能在完全不改变语义（100%语义相似度）的情况下破坏 LLM 的推理能力？

**本文目标** 验证 LLM 在面对纯标点噪声（零语义变化）时的数学推理鲁棒性。

**切入角度**：受 AEDA 数据增强方法启发，在文本中随机位置插入标点符号（. , ! ? ; :），不删除或修改任何已有单词。

**核心 idea**：仅在数学题中随机插入标点符号就能显著降低 LLM 的解题正确率，且这种噪声与原文有 100% 的语义相似度。

## 方法详解

### 整体框架
方法极其简单：
- 输入：原始数学题文本
- 噪声注入：在随机位置插入标点符号，数量为句子长度的 10%/30%/50%
- 输出：评估 LLM 在含噪声文本上的解题正确率
- 使用 Zero-Shot CoT 提示策略

### 关键设计

1. **标点噪声注入**:

    - 功能：在数学题上下文的随机位置插入 6 种标点符号之一（. , ! ? ; :）
    - 核心思路：不删除、不修改、不替换任何已有单词，仅在词与词之间插入额外标点。噪声比例由句子词数控制（10%/30%/50%）
    - 设计动机：(a) 实现极其简单；(b) 语义完全不变（Universal Sentence Encoder 确认 100% 相似度）；(c) 能隔离出模型对非语义扰动的敏感性

2. **评估指标**:

    - Accuracy：解题正确率
    - Attack Success Rate (ASR)：攻击前答对但攻击后答错的比率
    - Semantic Similarity：使用 USE 验证噪声文本与原文的语义一致性（均为 100%）

## 实验关键数据

### 主实验 (GSM8K)

| 模型 | Clean Acc(%) | 10% 噪声 | 30% 噪声 | 50% 噪声 | ASR(%) |
|------|-------------|-----------|-----------|-----------|--------|
| Llama3.1-8B | **82.25** | 81.04 | 78.84 | 77.02 | 12.53 |
| Mathstral-7B | 77.63 | 75.51 | 71.34 | 70.65 | 19.81 |
| Llama3-8B | 75.43 | 73.31 | 73.08 | 72.17 | 16.04 |
| DeepSeek-R1-8B | 73.76 | 73.76 | 70.43 | 67.24 | 20.46 |
| Qwen2.5-1.5B | 61.10 | 56.02 | 52.69 | 49.35 | 31.59 |
| Gemma2-2B | 49.65 | 45.10 | 36.46 | 35.63 | 41.82 |
| Mistral-7B | 42.07 | 41.62 | 37.75 | 36.39 | 39.69 |
| Zephyr-7B | 23.27 | 18.04 | 18.04 | 10.08 | **74.80** |

### 主实验 (MultiArith)

| 模型 | Clean Acc(%) | 10% 噪声 | 30% 噪声 | 50% 噪声 | ASR(%) |
|------|-------------|-----------|-----------|-----------|--------|
| Llama3.1-8B | **99.44** | 94.44 | 91.66 | 83.88 | 9.67 |
| Qwen2.5-1.5B | 97.22 | 94.44 | 85.55 | 83.88 | 11.04 |
| Mathstral-7B | 96.11 | 92.77 | 86.11 | 87.22 | 9.47 |
| Llama3-8B | 95.00 | 92.77 | 91.66 | 88.33 | 7.79 |
| Zephyr-7B | 37.22 | 22.22 | 16.11 | 12.77 | **77.10** |

### 关键发现
- **所有模型都脆弱**：从 1.5B 到 8B 的所有模型面对标点噪声都会性能下降
- **噪声越多性能越差**：50% 噪声比 10% 噪声造成更大的性能下降，呈单调递减趋势
- **弱模型更脆弱**：Zephyr（Clean 仅 23.27%）的 ASR 高达 74.8%，而 Llama3.1（Clean 82.25%）ASR 仅 12.53%
- **数学专用模型（Mathstral）也不能幸免**：虽然 Clean 性能较高但仍然受到噪声影响
- **语义相似度 100%**：噪声完全不改变语义，表明 LLM 的脆弱性来自表面形式扰动而非语义变化

## 亮点与洞察
- **极简但有效的攻击**：仅插入标点符号就能破坏推理，实现成本几乎为零，揭示了 LLM 对文本形式（而非内容）的过度敏感
- **100% 语义保持**：与替换词/加无关句等攻击不同，ArithmAttack 完全不改变语义，能更纯粹地测试模型的形式鲁棒性
- **能力与鲁棒性正相关**：Clean 性能越强的模型，ASR 越低（越鲁棒），说明模型能力提升本身在一定程度上带来鲁棒性

## 局限与展望
- 仅测试了 ≤8B 的模型，未测试 GPT-4、Claude 等更大/更强的模型
- 仅限数学推理任务，未测试在其他推理任务（逻辑、代码生成等）上的效果
- 未深入分析"为什么标点噪声会破坏推理"——是 tokenizer 问题？注意力分布变化？
- 未探索防御方法（如预处理去噪、鲁棒训练）
- 只用了 Zero-Shot CoT，未测试 Few-Shot 或其他提示策略是否能缓解

## 相关工作与启发
- **vs AEDA**：ArithmAttack 直接借鉴了 AEDA 的标点插入方法，但从数据增强转变为对抗攻击视角
- **vs 拼写错误攻击 (Gan et al.)**：拼写错误会改变 token，而标点插入不改变已有 token，更"无害"却同样有效
- **vs 同义词替换 (Zhou et al. RobustMath)**：替换同义词会改变语义，ArithmAttack 语义相似度 100%，更纯粹地测试形式鲁棒性
- 启发：LLM 的推理可能高度依赖文本的"格式整洁度"，实际应用中需要对输入做清洗/标准化

## 评分
- 新颖性: ⭐⭐⭐⭐ 方法本身极简，核心贡献在于视角转换（从增强到攻击），但深度有限
- 实验充分度: ⭐⭐⭐⭐ 测试了 8 个模型 2 个数据集 3 个噪声级别，但缺少大模型和机理分析
- 写作质量: ⭐⭐⭐⭐ 清晰直接，但论文内容较薄
- 价值: ⭐⭐⭐⭐ 揭示了一个有趣的脆弱性现象，但缺乏深层分析和防御方案

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Problem-Solving Logic Guided Curriculum In-Context Learning for LLMs Complex Reasoning](problem-solving_logic_guided_curriculum_in-context_learning_for_llms_complex_rea.md)
- [\[ACL 2025\] MathFusion: Enhancing Mathematical Problem-solving of LLM through Instruction Fusion](mathfusion_instruction_fusion.md)
- [\[ACL 2025\] Veracity Bias and Beyond: Uncovering LLMs' Hidden Beliefs in Problem-Solving Reasoning](veracity_bias_llm_hidden_beliefs.md)
- [\[ACL 2025\] Zero-Shot Belief: A Hard Problem for LLMs](zero-shot_belief_a_hard_problem_for_llms.md)
- [\[ACL 2025\] Exploring Explanations Improves the Robustness of In-Context Learning](exploring_explanations_improves_the_robustness_of_in-context_learning.md)

</div>

<!-- RELATED:END -->
