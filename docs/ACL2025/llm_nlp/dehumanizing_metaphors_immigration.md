---
title: >-
  [论文解读] When People are Floods: Analyzing Dehumanizing Metaphors in Immigration Discourse with Large Language Models
description: >-
  [ACL 2025][LLM 其他][隐喻检测] 提出结合 LLM 词级隐喻检测与 SBERT 篇章级语义关联的计算框架，在 40 万条美国移民推文上揭示保守派更多使用去人化隐喻、但生物类隐喻对自由派的用户互动效应更强的复杂图景。 隐喻是政治话语的核心修辞手段：概念隐喻理论 (Lakoff & Johnson…
tags:
  - "ACL 2025"
  - "LLM 其他"
  - "隐喻检测"
  - "去人化语言"
  - "移民话语"
  - "政治意识形态"
  - "社交媒体分析"
  - "LLM"
  - "文档嵌入"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_nlp/dehumanizing_metaphors_immigration/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_nlp/dehumanizing_metaphors_immigration/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When People are Floods: Analyzing Dehumanizing Metaphors in Immigration Discourse with Large Language Models

**会议**: ACL 2025  
**arXiv**: [2502.13246](https://arxiv.org/abs/2502.13246)  
**代码**: [github.com/juliamendelsohn/when_people_are_floods](https://github.com/juliamendelsohn/when_people_are_floods)  
**领域**: LLM/NLP  
**关键词**: 隐喻检测, 去人化语言, 移民话语, 政治意识形态, 社交媒体分析, LLM, 文档嵌入  
**网页版**: [https://papernotes.org/ACL2025/llm_nlp/dehumanizing_metaphors_immigration/](https://papernotes.org/ACL2025/llm_nlp/dehumanizing_metaphors_immigration/)  

## 一句话总结

提出结合 LLM 词级隐喻检测与 SBERT 篇章级语义关联的计算框架，在 40 万条美国移民推文上揭示保守派更多使用去人化隐喻、但生物类隐喻对自由派的用户互动效应更强的复杂图景。

## 研究背景与动机

**隐喻是政治话语的核心修辞手段**：概念隐喻理论 (Lakoff & Johnson, 1980) 指出隐喻通过构建概念映射来突出议题某些方面、隐藏另一些方面，从而影响公众态度和政策偏好。移民话题中大量存在将移民比作洪水、害虫、寄生虫等去人化隐喻。

**定性研究丰富但缺乏大规模计量手段**：批判话语分析领域已广泛记录了移民隐喻的七类源域 (animal, vermin, parasite, physical pressure, water, commodity, war)，但研究主要依赖人工小规模分析，难以在社交媒体量级上系统测量。

**隐喻与意识形态的关系存在争议**：保守派倾向使用威胁框架 (Mendelsohn et al., 2021)，但左右翼媒体的隐喻使用差异却不显著 (Porto, 2022)；意识形态极端程度对隐喻使用的影响也未被充分探索。

**隐喻的受众效应研究结论不一**：实验证据显示动物隐喻增加移民限制支持度 (Utych, 2018)，但也有研究发现保守派对极端隐喻产生抵触 (Hart, 2021; Boeynaems et al., 2023)，自由派反而更易受隐喻影响。

**现有 NLP 方法集中于词级二分检测**：主流方法将隐喻视为词级二分类问题 (BERT-based)，忽略了篇章级概念关联；且少有研究关注政治隐喻的大规模分析。

**本文提出四个研究问题**：H1: 保守派意识形态是否与更高隐喻使用相关；RQ1: 极端意识形态是否比温和派更多使用隐喻；H2: 隐喻使用是否与更高用户互动相关；RQ2: 意识形态如何调节隐喻与互动的关系。

## 方法详解

### 整体框架

系统包含三个核心组件：(1) 基于 LLM 的**词级隐喻检测**——识别文本中映射到七类源域的隐喻表达；(2) 基于 SBERT 的**篇章级隐喻关联**——计算文档与源域概念的语义相似度；(3) **组合打分 SUM**——将词级和篇章级分数相加得到综合隐喻得分。之后通过线性回归分析隐喻与意识形态、用户互动的关系。

### 关键设计

#### 模块一：LLM 词级隐喻检测

- **功能**：提示 LLM 识别文本中的隐喻词并映射到对应源域（或标记为 "none"）。
- **核心思路**：设计两种 zero-shot 提示策略——Simple（仅给出概念名称和基本指令）和 Descriptive（额外提供隐喻定义和概念描述）。测试 Llama3.1-70B、GPT-4-Turbo、GPT-4o 三种 LLM。
- **设计动机**：隐喻检测需要语义理解能力，LLM 的上下文理解能力天然适合此任务；Descriptive 提示通过提供更多语境信息帮助模型区分字面义与隐喻义。
- **词级得分计算**：$\text{LLM}_{\text{concept}} = \frac{C(\text{concept})}{\log(C(\text{words}) + 1)}$，其中 $C(\text{concept})$ 为检测到的隐喻表达数量，$C(\text{words})$ 为文档词数。使用对数归一化避免短文本与长文本间的线性失真。

#### 模块二：SBERT 篇章级语义关联

- **功能**：使用 SBERT (all-MiniLM-L6-v2) 计算推文与源域「载体句」(carrier sentences) 之间的余弦相似度。
- **核心思路**：即使文本不包含特定源域词汇，其整体语义逻辑仍可能隐式唤起某种隐喻概念。通过文档嵌入捕捉这种篇章级隐喻关联。
- **设计动机**：直接嵌入源域名称（如 "water"）会过度匹配字面用法（如移民过海），因此手工构建 104 条「载体句」来表征隐喻性用法（如 "they flood in"、"they hunt them down"），每个源域 8-22 条载体句。
- **篇章级得分**：$\text{EMB}_{\text{concept}} = \cos(\mathbf{e}_{\text{tweet}}, \bar{\mathbf{e}}_{\text{carriers}})$，即推文嵌入与载体句平均嵌入的余弦相似度。

#### 模块三：组合打分 SUM

- **功能**：将词级和篇章级得分直接相加得到综合隐喻得分。
- **核心思路**：$\text{SUM}_{\text{concept}} = \text{LLM}_{\text{concept}} + \text{EMB}_{\text{concept}}$，词级信号覆盖显式隐喻，篇章级信号覆盖隐式隐喻，两者互补。
- **设计动机**：SUM 自然偏重词级信号（因隐喻词较稀疏），但在无显式隐喻词时仍可通过篇章级信号检测隐喻。简单加法组合已优于各单独组件，更复杂的组合策略留待未来工作。

### 损失函数/训练策略

本方法**无需任何标注数据训练**，仅需：(1) 简短的概念描述；(2) 少量载体句示例。评估使用众包标注的 1600 条推文数据集（每条约 8 名标注者标注），将标注者判断的比例作为连续化 ground-truth。评估指标使用 Spearman 相关系数和不同阈值下的 ROC-AUC。分析阶段使用线性回归模型，控制消息/作者/时间变量，并用 Holm-Bonferroni 校正多重比较，以 $p=0.05$ 为显著性水平。

## 实验关键数据

### 主实验：隐喻检测模型对比（ROC-AUC, 30% 阈值）

| 模型组合 | 无 SBERT | + SBERT |
|---|---|---|
| Llama3.1 + Simple | 0.661 | 0.702 |
| Llama3.1 + Descriptive | 0.512 | 0.635 |
| GPT-4o + Simple | 0.681 | 0.715 |
| **GPT-4o + Descriptive** | **0.684** | **0.731** |
| GPT-4-Turbo + Simple | 0.643 | 0.682 |
| **GPT-4-Turbo + Descriptive** | **0.702** | **0.746** |

### 消融实验：SBERT 篇章信号的增益

| 模型 | 阈值 30% 增益 | 阈值 70% 增益 | 阈值 90% 增益 |
|---|---|---|---|
| GPT-4o + Descriptive | +0.047 | +0.053 | +0.017 |
| GPT-4-Turbo + Descriptive | +0.044 | +0.042 | +0.014 |
| Llama3.1 + Simple | +0.041 | +0.043 | +0.033 |

### 关键发现

- **H1 得到支持**：保守派意识形态与所有七类源域的更高隐喻得分显著相关，其中 war 和 water 效应最强，creature 类（parasite, vermin, animal）效应最弱。
- **RQ1 结果复杂**：保守派中极端程度越高，隐喻使用越多（全部源域）；自由派中极端程度与 water/commodity 隐喻负相关，但与 creature 类隐喻正相关——即左右两端均更多使用生物类隐喻。
- **H2 部分支持**：creature 类隐喻（vermin, parasite, animal）与更多转推显著相关；commodity 隐喻反而与更少收藏相关。
- **RQ2 互动效应**：creature 类隐喻对转推的正向效应主要由**自由派**驱动；water 隐喻对互动的方向在左右翼间相反（保守派正、自由派负）。
- **自由派使用隐喻的四种模式**：(1) 直接拥抱隐喻（如称移民为 "wave"）；(2) 同情性框架（如 "they cage them like animals"）；(3) 引用对手言论以批判（转述保守派的 "infestation"）；(4) 将去人化隐喻重定向至政治对手。
- **最佳模型**：GPT-4o + Descriptive + SBERT 在多数阈值上表现最优，且推理成本仅为 GPT-4-Turbo 的 1/4。
- **SBERT 始终有益**：加入篇章级信号在所有 LLM × 提示组合中均提升了 ROC-AUC，证明词级与篇章级信号互补。

## 亮点与洞察

1. **零标注方法论创新**：整个隐喻检测流程无需人工标注，仅需概念描述和载体句，大大降低了跨域迁移门槛。
2. **词级 + 篇章级双通道设计**：解决了仅词级检测遗漏隐式隐喻、仅篇章级检测缺乏精度的问题，简单相加即超越各单独组件。
3. **连续化隐喻度量取代二分类**：认识到隐喻的连续性本质，使用众包标注比例作为 ground-truth，更符合语言学直觉。
4. **揭示意识形态-隐喻-互动的三角关系**：发现自由派对 creature 类隐喻更敏感（更多转推）这一反直觉结论，暗示去人化隐喻的效应不分左右。
5. **定性分析补充定量发现**：识别出自由派使用去人化隐喻的四种模式，展示即便持亲移民立场，仍在隐性强化有害概念映射。

## 局限与展望

1. **因果推断缺失**：回归分析仅建立相关性，未做因果假设检验，用户互动的归因尚存模糊。
2. **单一嵌入模型**：篇章级关联仅测试了 all-MiniLM-L6-v2 一种 SBERT，未探索更大或领域适配模型的效果。
3. **载体句人工构建**：104 条载体句依赖人工设计，可能引入偏差；自动发现隐喻框架的方法值得探索。
4. **组合策略简单**：SUM 直接相加未必最优，可学习加权系数或使用更复杂融合策略。
5. **仅限英语、Twitter、美国**：方法在跨语言/跨平台/跨文化场景的泛化性未经验证。
6. **未考虑隐喻的语用意图**：未区分同情性使用、讽刺引用与直接去人化，不同使用意图的社会后果可能截然不同。
7. **互动数据有限**：仅有收藏/转推计数，无法得知谁在互动，限制了对受众易感性的推断。

## 相关工作与启发

- **概念隐喻理论 (Lakoff & Johnson, 1980)**：本文的理论根基，将隐喻视为认知结构而非修辞装饰。
- **Card et al. (2022)**：利用 BERT token 概率量化政治演讲中的去人化关联，本文扩展至社交媒体且引入篇章级信号。
- **Mendelsohn et al. (2020, 2021)**：使用 word2vec 估计群体标签与 vermin 的嵌入关联；提供了本文使用的移民推文数据集。
- **MelBERT (Choi et al., 2021) / FrameBERT (Li et al., 2023)**：BERT-based 隐喻检测的代表工作，但限于词级二分类且需大量标注。
- **Sengupta et al. (2024)**：发现自由派认为隐喻性更强的评论更有说服力，呼应本文的互动效应发现。
- **启发**：该框架可迁移至其他政治话题（如气候变化、枪支管控）的隐喻分析；载体句 + SBERT 的零标注概念关联方法值得推广至其他 NLP 隐含语义检测任务。

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 词级 + 篇章级双通道零标注框架有明确创新；但各组件（LLM 提示、SBERT 余弦相似度）均为已有技术的组合
- **技术深度**: ⭐⭐⭐ — 方法简洁有效但技术挑战有限，无模型训练，组合策略（直接加法）较简单
- **实验充分度**: ⭐⭐⭐⭐ — 三种 LLM × 两种提示 × 有无 SBERT 全面对比，众包评估集设计合理，回归分析控制了多种混淆变量
- **实用价值**: ⭐⭐⭐⭐⭐ — 方法无需标注即可迁移，代码开源，对计算社会科学和政治话语分析有直接应用价值

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] When Large Language Models Meet Speech: A Survey on Integration Approaches](when_large_language_models_meet_speech_a_survey_on_integration_approaches.md)
- [\[ACL 2025\] Enhancing Spoken Discourse Modeling in Language Models Using Gestural Cues](enhancing_spoken_discourse_modeling_in_language_models_using_gestural_cues.md)
- [\[ACL 2025\] Analyzing and Mitigating Inconsistency in Discrete Speech Tokens for Neural Codec Language Models](analyzing_and_mitigating_inconsistency_in_discrete_speech_tokens_for_neural_code.md)
- [\[ACL 2025\] When to Speak, When to Abstain: Contrastive Decoding with Abstention](when_to_speak_when_to_abstain.md)
- [\[ACL 2025\] Is It JUST Semantics? A Case Study of Discourse Particle Understanding in LLMs](is_it_just_semantics_a_case_study_of_discourse_particle_understanding_in_llms.md)

</div>

<!-- RELATED:END -->
