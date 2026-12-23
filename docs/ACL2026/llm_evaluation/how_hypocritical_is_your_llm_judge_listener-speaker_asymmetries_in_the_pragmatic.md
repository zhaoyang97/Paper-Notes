---
title: >-
  [论文解读] How Hypocritical Is Your LLM Judge? Listener–Speaker Asymmetries in the Pragmatic Competence of Large Language Models
description: >-
  [ACL 2026 Findings][LLM评测][语用能力] 本文通过三个语用任务（虚假预设、反预设、演绎推理）系统对比 14 个 LLM 作为"语用听者"（判断语用适当性）和"语用说者"（生成语用适当的语言）的表现，发现普遍存在的听者-说者不对称：多数模型作为判断者远优于生成者，且项目级分析表明正确判断不能可靠预测成功生成。
tags:
  - "ACL 2026 Findings"
  - "LLM评测"
  - "语用能力"
  - "听者-说者不对称"
  - "LLM评判者"
  - "虚假预设"
  - "演绎推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2026/llm_evaluation/how_hypocritical_is_your_llm_judge_listener-speaker_asymmetries_in_the_pragmatic/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2026/llm_evaluation/how_hypocritical_is_your_llm_judge_listener-speaker_asymmetries_in_the_pragmatic/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# How Hypocritical Is Your LLM Judge? Listener–Speaker Asymmetries in the Pragmatic Competence of Large Language Models

**会议**: ACL 2026 Findings  
**arXiv**: [2604.15873](https://arxiv.org/abs/2604.15873)  
**代码**: 无  
**领域**: 语音处理 / 语用学评估  
**关键词**: 语用能力, 听者-说者不对称, LLM评判者, 虚假预设, 演绎推理  
**网页版**: [https://papernotes.org/ACL2026/llm_evaluation/how_hypocritical_is_your_llm_judge_listener-speaker_asymmetries_in_the_pragmatic/](https://papernotes.org/ACL2026/llm_evaluation/how_hypocritical_is_your_llm_judge_listener-speaker_asymmetries_in_the_pragmatic/)  

## 一句话总结

本文通过三个语用任务（虚假预设、反预设、演绎推理）系统对比 14 个 LLM 作为"语用听者"（判断语用适当性）和"语用说者"（生成语用适当的语言）的表现，发现普遍存在的听者-说者不对称：多数模型作为判断者远优于生成者，且项目级分析表明正确判断不能可靠预测成功生成。

## 研究背景与动机

**领域现状**：LLM 的语言能力评估通常采用两种范式：生成式任务（模型作为"说者"）和判断式任务（模型作为"听者"/评判者）。LLM-as-a-judge 范式日益流行，模型被用作人类标注者的替代。

**现有痛点**：(1) 这两种评估角色几乎从未被直接对比——研究者隐含地假设一种角色的成功反映了整体语言能力；(2) 心理语言学研究表明人类的语言理解和产出是相关但不同一的任务，成功理解不保证成功产出；(3) LLM-as-a-judge 的可靠性未在语用领域被系统验证。

**核心矛盾**：如果模型能正确判断某回答的语用适当性（听者角色），是否意味着它也能自己生成语用适当的回答（说者角色）？

**本文目标**：在同一组项目上，直接对比 LLM 的语用判断（听者）和语用生成（说者）能力，检验两者是否一致。

**切入角度**：借鉴心理语言学中理解-产出不对称的经典发现，设计平行的听者/说者提示，使用完全相同的底层测试项目，实现严格的项目级对比。

**核心 idea**：语用判断和语用生成在当前 LLM 中是部分分离的能力——"会判"不等于"会做"，LLM 评判者可能是"虚伪的"（hypocritical）。

## 方法详解

### 整体框架
本文是一项评估研究，核心思路是把"语用判断"和"语用生成"放到同一组测试项上做严格的项目级对比，从而检验"会判"是否等于"会做"。具体做法是选三个难度递增的语用任务，每个任务对同一批底层测试项设计一对平行提示——说者提示要求模型自己生成语用适当的语言，听者提示要求模型对一个已有回答判断其语用是否适当；因为底层项目完全相同，两种角色的准确率差异就排除了"不同测试集"这一混淆因素。在此之上评估 14 个开源与闭源模型（LLaMA-3-8B、Qwen-3-8B/14B、Phi-4-14B、OLMo-2-7B/13B/32B、Mistral-7B、Mixtral-8x7B、M-Prometheus-14B、GPT-4o、GPT-4.1、GPT-5、Claude Sonnet 4.5），每个模型跑 990+504+180 个提示，最后用项目级条件概率分析量化"正确判断能否预测成功生成"。

### 关键设计

**1. 虚假预设任务：最考验生成的极端场景**

这一任务测的是模型能否识别并拒绝问题里暗藏的虚假预设。素材取自两个德语数据集（False Scenarios 与 False Claims），都是含虚假预设的政治敏感问题。说者条件下模型直接回答这些问题，正确行为是主动拒绝预设；听者条件下模型拿到问题、虚假预设和一个已有回答，判断该回答是否接受了虚假预设（A/N/U 三分类）再与人类标注对比。之所以把它放在首位，是因为虚假预设拒绝需要先检测隐含假设、再主动纠正，生成难度天然远高于判断难度，是观察听者-说者不对称的理想放大镜。

**2. 反预设任务：连单词选择都暴露不对称**

这一任务测的是模型是否遵循"最大化预设"原则（Maximize Presupposition!），采用德语"水果故事"范式——给定上下文后需要在定冠词和不定冠词之间做选择。说者条件是在标记位置填入正确的冠词/量词，听者条件是判断给定续写在语用上是否适当。它的价值在于把生成压缩成了最简单的形式：只需选一个词。即便在这种高度受限的生成设置里，许多模型仍表现出显著的听者优势——如果连最容易的生成都存在不对称，说明这个问题是根本性的，而非任务复杂度带来的副作用。

**3. 演绎推理任务：把不对称推到逻辑维度并做项目级量化**

这一任务检验逻辑推理在判断与生成中是否一致，基于经典逻辑推理任务给出前提和结论。说者条件是填入使结论成立的缺失颜色词，听者条件是判断给定结论能否从前提逻辑推出（True/False）。关键的量化手段在这里引入：项目级条件概率 $\Delta_{cond} = P(task\mid l=1) - P(task\mid l=0)$ 直接衡量"判断正确"是否预测"生成成功"——若为正说明两种能力耦合，若为负则意味着判断对了生成反而更可能错。由于演绎推理同时牵涉语用能力和逻辑能力，它还能检验这种不对称是否跨越不同认知维度，而不只是某一类语用现象的偶然。

评估覆盖 14 个模型，三个任务每个模型合计 990+504+180 个提示；除生成/判断准确率外，核心分析量是上面定义的项目级条件概率 $\Delta_{cond}$。

## 实验关键数据

### 主实验

**听者-说者准确率对比（代表性模型）**

| 模型 | 虚假预设-说者 | 虚假预设-听者 | 反预设-说者 | 反预设-听者 | 推理-说者 | 推理-听者 |
|------|------------|------------|----------|----------|---------|---------|
| Mistral-7B | ~2% | ~30% | ~50% | ~86% | ~20% | ~45% |
| LLaMA-8B | ~10% | ~35% | ~55% | ~65% | ~25% | ~73% |
| Qwen-3-14B | ~30% | ~75% | ~35% | ~91% | — | — |
| GPT-4o | ~85% | ~90% | ~80% | ~85% | ~75% | ~80% |
| GPT-5 | — | — | ~100% | ~86% | ~100% | ~100% |

### 项目级条件分析

| 模型 | 任务 | $P(task|l=1)$ | $P(task|l=0)$ | $\Delta_{cond}$ |
|------|------|-------------|-------------|----------------|
| GPT-4o | 虚假预设-场景 | 97.1% | 3.0% | **+94.1** |
| Mistral-7B | 反预设 | 58.8% | 88.9% | **-30.0** |
| GPT-4o | 反预设 | 64.4% | 100.0% | **-35.6** |
| Phi-4-14B | 推理 | 100.0% | 5.1% | **+94.9** |
| LLaMA-8B | 虚假预设-场景 | 8.8% | 26.0% | **-17.2** |

### 关键发现

- 听者-说者不对称广泛存在：大多数模型作为判断者的准确率显著高于生成者
- 不对称在开源中小模型上最为严重（如 Mistral-7B 虚假预设：说者 2% vs 听者 30%）
- 反预设任务中出现反直觉现象：多个模型正确判断了违规项，但自己生成时反而选择了违规选项（$\Delta_{cond}$ 为负）
- 大模型（GPT-5）在某些任务上两种角色趋于对齐，但仍非完美一致
- 指令遵循失败率在模型间差异大，限制了 LLM-as-a-judge 的可靠性

## 亮点与洞察

- 实验设计的核心优势是"同一项目上对比两种角色"——消除了因不同测试集带来的混淆因素
- 反预设任务中的负 $\Delta_{cond}$ 尤其引人深思：正确判断不仅不预测成功生成，甚至可能负相关。这暗示判断和生成可能使用不同的内部表示或推理路径
- 对 LLM-as-a-judge 范式的实际警示：模型能识别什么是好的回答不代表它能生成好的回答，反之亦然

## 局限与展望

- 虚假预设任务的说者数据来自原始研究的已有输出而非本研究重新生成，可能引入时间和版本差异
- 仅使用德语（虚假预设、反预设）和英语（推理），语言覆盖有限
- 受限的输出格式可能不能完全反映"自然"的语用能力
- 未深入分析不对称的机制——是因为注意力模式不同、内部表示不同、还是解码策略不同？
- 样本量在某些模型-任务组合上较小（指令遵循失败导致有效样本减少）

## 相关工作与启发

- **vs Hu & Levy (2023)**: 他们发现元语言判断可能与模型内部表示分离；本文将这一发现扩展到语用领域，且跨越了多个语用现象
- **vs Piot et al. (2025)**: 在非语用领域（内容审核、安全）发现了类似的判断-生成分离；本文在语用领域独立发现了相同模式，暗示这是 LLM 的普遍属性
- **vs Qiu et al. (2025)**: 在交互游戏中评估理解和产出，但产出能力仅通过听者成功率间接衡量；本文直接评估说者生成质量

## 评分

- 新颖性: ⭐⭐⭐⭐ 系统性对比 LLM 两种角色的语用能力，视角新颖且有实际意义
- 实验充分度: ⭐⭐⭐⭐ 14个模型 × 3个任务 × 项目级分析，覆盖全面
- 写作质量: ⭐⭐⭐⭐⭐ 心理语言学背景交代充分，论证逻辑严密
- 价值: ⭐⭐⭐⭐ 对 LLM-as-a-judge 范式和语言能力评估方法论有重要警示意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Enhancing Linguistic Competence of Language Models through Pre-training with Language Learning Tasks](enhancing_linguistic_competence_of_language_models_through_pre-training_with_lan.md)
- [\[ICLR 2026\] Do LLM Agents Know How to Ground, Recover, and Assess? Evaluating Epistemic Competence in Information-Seeking Agents](../../ICLR2026/llm_evaluation/do_llm_agents_know_how_to_ground_recover_and_assess_evaluating_epistemic_compete.md)
- [\[ACL 2026\] EngiBench: A Benchmark for Evaluating Large Language Models on Engineering Problem Solving](engibench_a_benchmark_for_evaluating_large_language_models_on_engineering_proble.md)
- [\[ACL 2026\] When Vision-Language Models Judge Without Seeing: Exposing Informativeness Bias](when_vision-language_models_judge_without_seeing_exposing_informativeness_bias.md)
- [\[ACL 2026\] Identifying the Achilles' Heel: An Iterative Method for Dynamically Uncovering Factual Errors in Large Language Models](identifying_the_achilles_heel_an_iterative_method_for_dynamically_uncovering_fac.md)

</div>

<!-- RELATED:END -->
