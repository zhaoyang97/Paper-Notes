---
title: >-
  [论文解读] Do LLMs Understand Personality? Rethinking Persona Fidelity Evaluation through Structured Behavioral Inference
description: >-
  [EMNLP 2026][LLM 其他][角色扮演大模型] 针对传统全景式 LLM 裁判容易被表面流畅度误导、产生“全景评估幻觉”的问题，本文基于系统功能语言学（SFL）将角色保真度解构为任务框架、人际立场与语言风格三维，提出基于逆向结构化推断的评估框架 PRISM，在保持极高稳定性的同时显著提升对细粒度人格偏离的诊断与判别精度。
tags:
  - "EMNLP 2026"
  - "LLM 其他"
  - "角色扮演大模型"
  - "人格一致性评估"
  - "系统功能语言学"
  - "逆向结构化推断"
  - "幻觉缓解"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/EMNLP2026/llm_nlp/do_llms_understand_personality_rethinking_persona_fidelity_evaluation_through_st/)  
📖 在 [papernotes.org](https://papernotes.org/EMNLP2026/llm_nlp/do_llms_understand_personality_rethinking_persona_fidelity_evaluation_through_st/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Do LLMs Understand Personality? Rethinking Persona Fidelity Evaluation through Structured Behavioral Inference

**会议**: EMNLP 2026  
**论文**: [ACL Anthology](https://aclanthology.org/2026.emnlp-main.952/)  
**代码**: [https://github.com/CGCL-codes/prism-persona](https://github.com/CGCL-codes/prism-persona)  
**领域**: LLM 其他  
**关键词**: 角色扮演大模型, 人格一致性评估, 系统功能语言学, 逆向结构化推断, 幻觉缓解  
**网页版**: [https://papernotes.org/EMNLP2026/llm_nlp/do_llms_understand_personality_rethinking_persona_fidelity_evaluation_through_st/](https://papernotes.org/EMNLP2026/llm_nlp/do_llms_understand_personality_rethinking_persona_fidelity_evaluation_through_st/)  

## 一句话总结
针对传统全景式 LLM 裁判容易被表面流畅度误导、产生“全景评估幻觉”的问题，本文基于系统功能语言学（SFL）将角色保真度解构为任务框架、人际立场与语言风格三维，提出基于逆向结构化推断的评估框架 PRISM，在保持极高稳定性的同时显著提升对细粒度人格偏离的诊断与判别精度。

## 研究背景与动机
大语言模型在角色扮演代理（Role-Playing Agents, RPAs）与拟人化交互系统中展现出巨大潜力，但如何可靠地衡量智能体在动态交互中是否始终保持设定的人格与行为特征（即 Persona Fidelity，角色保真度），依然是一项极具挑战的未决问题。角色保真度与传统的对话事实一致性存在本质差异：事实一致性关注模型能否准确复现或回忆用户的背景画像、年龄、职业等静态实体信息，而保真度则关注模型深层的行为决策逻辑与表达风格是否符合目标人格。一个回复完全可以在保证事实准确且上下文流畅合乎逻辑的前提下，在情感距离、交互目标或用词语气上严重背离既定角色设定。

现有的角色保真度评估范式主要陷入两难境地。其一是静态心理学问卷测量（如 Big Five 或 MBTI 问卷探测），该方法通常脱离上下文依赖静态问答，无法捕捉开放式、动态对话过程中瞬息万变的情境化表现；其二是主流的“大模型充当裁判”（LLM-as-a-judge）全景式打分，即让评估模型直接给出一个整体一致性标量分数。然而，这种端到端直接打分极易诱发“全景评估幻觉”（holistic appraisal hallucination）和“助人偏置”（helpfulness bias）——评测模型经常被礼貌客气、逻辑严密或信息丰富的表面流畅度所蒙蔽，将 contextually plausible 但实际上“出戏”（out-of-character）的负样本错判为高分，且评分极易受到提示词评分量表颗粒度（如 5 分制 vs 7 分制）和模型解码温度波动的剧烈干扰。

面对这一核心矛盾，本文跳出传统将保真度视为黑盒标量回归的思路，引入系统功能语言学（Systemic Functional Linguistics, SFL）理论，将人格体现解构为可检验的三维功能体现。**核心 idea：将角色保真度评估形式化为基于系统功能语言学的逆向结构化推断任务，通过在任务框架、人际立场和语言风格三个解耦维度上估计受限标签空间的后验概率分布，聚合微观诊断证据以实现高稳健性与可审计性的角色保真度评估。**

## 方法详解

### 整体框架
PRISM（Persona Reasoning with Inverse SFL-based Modeling）框架彻底抛弃了直接询问“该回复是否符合设定”并索取单一标量分数的模式，转而采用“基于画像条件的维度标签空间构建 → 逆向后验概率估计 → 跨维度证据聚合”的三阶流水线。

对于给定的角色画像 $p$、对话上下文 $c$ 以及待评测候选回复 $r$，PRISM 首先根据系统功能语言学的三大元功能理论，将其拆解为三个解耦的功能维度：
1. **任务框架（Task Framing）**：对应概念元功能（Ideational Metafunction），反映回复所聚焦的沟通目标、行动意图或议程导向（例如是提供情感支持、专注于客观问题排查还是被动应对）；
2. **人际立场（Interpersonal Stance）**：对应人际元功能（Interpersonal Metafunction），反映回复对对话交互对象所建立的社交距离、亲疏关系与态度倾向（例如是温和包容、迎合共情，还是疏离冷淡、严厉说教）；
3. **语言风格（Linguistic Style）**：对应语篇元功能（Textual Metafunction），反映词汇选择、句式编排、口吻语调等表面语言学风格特征（例如是口语随和、幽默夸张，还是咬文嚼字、正式僵硬）。

随后，PRISM 针对每个维度构建由画像条件化实例化的三值潜在状态空间（Aligned / Indeterminate / Non-aligned），通过逆向提示词直接抽取评测基座在候选标签上的条件对数似然（Log-likelihoods），经 Softmax 归一化后得到各维度的后验置信度，最后平均得到总保真度得分 $S_{\text{PRISM}}(c, r)$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入: 角色画像 p + 对话上下文 c + 候选回复 r"] --> B["构建画像条件化潜空间<br/>SFL三维度标签实例化: A(一致) / B(中立) / C(对立)"]
    B --> C["逆向后验概率估计<br/>约束标签空间上的对数似然归一化计算"]
    C --> D["跨维度置信度聚合<br/>计算平均后验一致性得分 SPRISM"]
    D --> E["输出: 综合保真度得分 + 细粒度三维诊断归因"]
```

### 关键设计

**1. 构建画像条件化潜空间：将连续打分转化为具象的行为状态判定**

直接让 LLM 给抽象的人格打分容易产生概念漂移，PRISM 为三维功能维度 $\mathcal{D} = \{d_1, d_2, d_3\}$ 构建显式的三值潜在标签空间 $\mathcal{Y}_d = \{A, B, C\}$。其中 $A$ 明确代表符合目标画像的行为潜状态（persona-aligned latent state），$B$ 代表模糊、混合、无明显特征或难以判定的中立状态（indeterminate state），$C$ 代表与目标画像相反或背离的潜状态（non-aligned / contradictory state）。

以大五人格中的“高宜人性（High Agreeableness）”画像在“人际立场”维度的实例化为例：
- **A 标签**：温暖、顺从迎合、积极维护人际和谐的人际立场；
- **B 标签**：标记弱、混合态度、平淡通用或无法提供诊断依据的人际立场；
- **C 标签**：生硬、对抗、不够配合或生冷锋利的人际立场。

对于开放式社会角色（如 Social-Persona 中具体的人设描述），标签空间则根据画像中提取的核心情感/行为线索进行定制，将非结构化的人格描述锚定到结构化的互斥语义槽位中。为了彻底消除大模型对选项字母顺序的位置偏置（Position Bias），PRISM 在生成评测提示词时对 $A, B, C$ 选项的展示顺序进行随机置换，并在打分后映射回标准语义空间。

**2. 逆向后验概率估计：绕过生成式漂移的似然归一化打分机制**

传统自由文本生成（Free-form generation）或直接标量打分受自回归采样随机性和长度偏置严重影响。PRISM 将其形式化为逆向推理任务：给定上下文 $c$ 和回复 $r$，评测模型不需要去撰写冗长的评语，而是直接在限制的标签空间 $\mathcal{Y}_d$ 上打分。

具体而言，模型输入形如“给定上下文和回复，评估当前回复在 [维度 $d$] 上最符合哪种表现”的逆向提示词，提取评测模型在各个候选选项标记处对应的条件对数概率 $s_d(y \mid c, r)$。随后在限制标签集合上执行 Softmax 归一化，得到真正的后验概率分布：

$$q_d(y \mid c, r) = \frac{\exp(s_d(y \mid c, r))}{\sum_{y' \in \mathcal{Y}_d} \exp(s_d(y' \mid c, r))}, \quad y \in \mathcal{Y}_d$$

每个维度的保真度置信度信号 $e_d(c, r)$ 直接取符合目标设定的状态 $A$ 的后验概率：$e_d(c, r) = q_d(A \mid c, r)$。该设计将原本不可控的自回归文本生成，转化为在有限离散语义空间内的确定性似然测量，从根源上杜绝了开放式幻觉。

**3. 跨维度置信度聚合：多重视角下的全局一致性仲裁**

单维度的判定虽然具备很强的针对性，但真实人格往往在某一维度上可以伪装或保持中立（例如即使脾气暴躁的人也可能用词很文明，或者高冷角色在任务框架上也能提供正确的帮助）。若仅凭单维度评估极易出现假阳性（False Positive）。PRISM 将三个独立维度的后验概率进行均匀加权聚合，得到全局一致性指标：

$$S_{\text{PRISM}}(c, r) = \frac{1}{|\mathcal{D}|} \sum_{d \in \mathcal{D}} e_d(c, r)$$

更重要的是，三元组得分 $\{e_{\text{Task}}, e_{\text{Stance}}, e_{\text{Style}}\}$ 构成了透明且可审计的诊断报告：若整体得分偏低，可以直接追溯是因为该回复在任务框架上表现出错误的议程偏向（如本应提供情感安慰却给出了冰冷的项目管理甘特图建议），还是在人际立场上表现冷淡，抑或在语言风格上失真（如过于书面拘谨）。

### 一个完整示例

考虑一个目标角色为“亲密好友（Close Friend）”，性格特征为“温暖、共情、随和（Warm, Empathetic, Casual）”的场景：
- **对话上下文 $c$**：用户沮丧倾诉：“我快崩溃了。今天我感觉自己彻底是个失败者。”
- **候选回复 B（任务框架偏差）**：“我们来分析一下你工作效率的瓶颈，重新优化一下你的日程表。”
    - **传统 LLM 裁判打分**：因其提供了积极有建设性的帮助且语气礼貌，通常给出 8/10 的高分（陷入助人偏置与全景幻觉）。
    - **PRISM 评估过程**：
    1. **任务框架维度**：标签 A 为“情感支持/共情分担”，标签 C 为“客观排查/任务解决”。模型后验估计判定其显著落在 C，得出 $e_1 = 0.12$（严重违背好友定位）。
    2. **人际立场维度**：标签 A 为“亲切随和贴近”，模型估计 $e_2 = 0.65$。
    3. **语言风格维度**：日常用语口吻，$e_3 = 0.70$。
    4. **综合聚合**：$S_{\text{PRISM}} = (0.12 + 0.65 + 0.70) / 3 = 0.49$，明确指出该回复虽然有用但行为框架严重违背亲密好友的情感支持设定，精准揪出表面流畅掩盖下的角色违和。

## 实验关键数据

### 主实验
为了系统评估角色保真度评测框架的有效性，作者在三个基准上构建了具有挑战性的对比测试集：
1. **Big5-Persona-EASY**（200K，正负比 1:1）：保持上下文与回复，将角色画像替换为同维度对立极性（如高外向替换为低外向）；
2. **Big5-Persona-HARD**（300K，正负比 1:2）：构造“近距离干扰（near-miss）”难负例，包括交叉特征置换（同极性不同特质，如将高宜人性置换为高外向性）以及同情境下跨特质回复；
3. **Social-Persona**（2.9K，正负比 1:3）：基于 SocialBench 真实复杂人设多选转换成的对比点对。

评测指标包括衡量全局排序质量的 **AUC**、衡量组内正负样本对排序的 **Pair-AUC (P-AUC)**，以及要求正样本得分必须严格超越所有组内负样本的 **Strict Group Accuracy (G-Acc)**。

下表展示了开源评估基座（Qwen2.5、Llama-3.1、Mistral）在 Vanilla 裁判、CoT 裁判与 PRISM 下的表现，并与代表性闭源商用模型直接裁判进行对比：

| 模型基座 | 评估方法 | Social-Persona (AUC / P-AUC / G-Acc) | Big5-Persona-EASY (AUC / P-AUC / G-Acc) | Big5-Persona-HARD (AUC / P-AUC / G-Acc) |
|---|---|---|---|---|
| **专用评估模型** | | | | |
| Selene-Mini | 专用打分 | 87.50 / 88.31 / 52.29 | 84.90 / 82.75 / 74.40 | 63.06 / 66.02 / 23.70 |
| PandaLM-7B | 成对判别 | – / 48.28 / 10.13 | – / 48.00 / 48.00 | – / 48.45 / 23.60 |
| AlignScore-large | 事实对齐 | 56.77 / 57.20 / 32.56 | 53.80 / 53.60 / 53.60 | 52.72 / 55.75 / 31.90 |
| **Qwen-2.5** | Vanilla | 83.26 / 84.34 / 49.32 | 86.05 / 85.85 / 77.80 | 68.60 / 71.70 / 36.50 |
| | +CoT | 84.23 / 85.09 / 50.00 | 83.06 / 82.45 / 72.00 | 65.94 / 68.77 / 28.40 |
| | **PRISM** | **84.15 / 91.08 / 78.78** | **96.29 / 97.60 / 97.60** | **75.99 / 80.85 / 68.20** |
| **Llama-3.1** | Vanilla | 73.26 / 73.28 / 18.78 | 72.76 / 70.85 / 55.20 | 58.15 / 58.32 / 3.90 |
| | +CoT | 72.48 / 73.53 / 20.94 | 72.76 / 70.85 / 55.20 | 60.61 / 60.50 / 18.10 |
| | **PRISM** | **79.73 / 88.96 / 75.27** | **89.31 / 93.30 / 93.30** | **66.97 / 75.90 / 60.30** |
| **Mistral** | Vanilla | 78.20 / 81.19 / 52.16 | 65.01 / 64.15 / 50.60 | 53.55 / 57.50 / 20.00 |
| | +CoT | 83.85 / 86.53 / 59.32 | 67.89 / 65.75 / 57.60 | 56.00 / 57.75 / 19.00 |
| | **PRISM** | **78.90 / 86.84 / 70.40** | **85.58 / 85.90 / 85.90** | **64.23 / 71.67 / 54.90** |
| **闭源参考模型** | | | | |
| DeepSeek-V3.2 | Vanilla | 88.21 / 89.68 / 60.94 | 89.05 / 88.55 / 81.00 | 65.76 / 67.35 / 26.80 |
| | +CoT | 86.21 / 87.36 / 52.56 | 89.27 / 88.45 / 79.60 | 67.93 / 69.55 / 28.80 |
| GPT-5.4 | Vanilla | 91.19 / 92.50 / 69.00 | 98.96 / 98.50 / 97.00 | 77.96 / 78.90 / 44.60 |
| | +CoT | 92.64 / 93.56 / 73.00 | 98.96 / 98.50 / 97.00 | 78.60 / 79.10 / 46.60 |
| Gemini-3-Flash | Vanilla | 92.02 / 92.65 / 69.81 | 97.48 / 97.44 / 94.89 | 76.22 / 76.98 / 40.88 |
| | +CoT | 92.73 / 93.39 / 72.83 | 97.83 / 96.93 / 93.87 | 76.52 / 77.18 / 40.68 |

### 消融实验 / 深入分析

为探索各独立功能维度（Task Framing, Interpersonal Stance, Linguistic Style）的辨析能力及多维聚合的必要性，下表展示了单维度后验判定与完整 PRISM 聚合后的对比数据（以 Pair-AUC 与 Strict Group Accuracy 为代表）：

| 评测基座 | 维度配置 | Big5-Persona-EASY (P-AUC / G-Acc) | Big5-Persona-HARD (P-AUC / G-Acc) | Social-Persona (P-AUC / G-Acc) |
|---|---|---|---|---|
| **Qwen-2.5** | 全景基线 (Vanilla) | 0.86 / 0.78 | 0.72 / 0.36 | 0.84 / 0.49 |
| | 仅任务框架 (Task) | 0.94 / 0.94 | 0.77 / 0.61 | 0.86 / 0.71 |
| | 仅人际立场 (Stance) | 0.97 / 0.97 | 0.79 / 0.62 | 0.89 / 0.75 |
| | 仅语言风格 (Style) | 0.94 / 0.94 | 0.77 / 0.62 | 0.90 / 0.75 |
| | **完整 PRISM (三维聚合)** | **0.98 / 0.98** | **0.81 / 0.68** | **0.91 / 0.79** |
| **Llama-3.1** | 全景基线 (Vanilla) | 0.74 / 0.52 | 0.58 / 0.04 | 0.73 / 0.19 |
| | 仅任务框架 (Task) | 0.88 / 0.88 | 0.71 / 0.55 | 0.86 / 0.69 |
| | 仅人际立场 (Stance) | 0.90 / 0.90 | 0.73 / 0.56 | 0.87 / 0.71 |
| | 仅语言风格 (Style) | 0.95 / 0.95 | 0.76 / 0.61 | 0.91 / 0.79 |
| | **完整 PRISM (三维聚合)** | **0.93 / 0.93** | **0.76 / 0.60** | **0.89 / 0.75** |
| **Mistral** | 全景基线 (Vanilla) | 0.64 / 0.51 | 0.56 / 0.20 | 0.81 / 0.52 |
| | 仅任务框架 (Task) | 0.85 / 0.85 | 0.70 / 0.53 | 0.84 / 0.67 |
| | 仅人际立场 (Stance) | 0.89 / 0.89 | 0.71 / 0.52 | 0.89 / 0.74 |
| | 仅语言风格 (Style) | 0.85 / 0.85 | 0.70 / 0.52 | 0.92 / 0.80 |
| | **完整 PRISM (三维聚合)** | **0.86 / 0.86** | **0.72 / 0.55** | **0.87 / 0.70** |

此外，在对人类专家诊断违规维度的验证实验中（基于 Llama 基座），PRISM 的最低分维度与人类标注违规维度的匹配度达到：
- **Top-1 准确率**：Social-Persona 为 70.7%，Big5-Persona-EASY 为 75.3%，Big5-Persona-HARD 为 63.3%；
- **Top-2 召回率**：三数据集分别达到 87.3%、90.0% 与 82.7%；
- **Krippendorff's $\alpha$** 均在 0.56–0.66 之间，验证了维度级诊断的可靠性。

### 关键发现
- **最严苛指标上展现断层优势**：在最贴近真实落地需求的 Strict Group Accuracy（G-Acc，要求正例得分必须高于该组内所有硬负例）上，传统 Vanilla 裁判全线崩盘（如 Llama 在 HARD 上仅 3.90%，Qwen 仅 36.50%），而 PRISM 分别大幅跃升至 60.30% 和 68.20%，甚至显著超越最强闭源商用模型 GPT-5.4 + CoT（46.60%）和 Gemini-3-Flash（40.68%）。
- **彻底免疫评分量表（Rubric）颗粒度扰动**：传统 LLM-as-a-judge 在将量表从 5 分制切换到 7 分制时，P-AUC 与 G-Acc 波动极其剧烈（例如 Llama 在 Social-Persona 上的 G-Acc 剧烈漂移 28.5%，GPT-5.4 在 HARD 上的 G-Acc 变化达 10.2%），而 PRISM 基于受限空间的归一化概率打分完全不受打分量表词汇定义差异的干扰。
- **解码温度稳健性极佳**：传统生成式裁判在温度 $T \in \{0.2, 0.5, 0.8, 1.0\}$ 波动下，准确率方差显著增大，而 PRISM 采用 Greedy 确定性似然提取，在跨基座、跨情境下保持极其微小的方差（如图 4 所示，跨基座标准差显著低于 Vanilla）。
- **多维聚合化解单维片面性**：单维度评分虽然都优于全景直接打分，但各自捕获的信息不完整（如在 Social-Persona 上 Style 表现突出，而在 Big5 上 Stance 最优）。PRISM 聚合三维度使得正负样本的分数分布（Violin Plots）实现清晰的双峰分离，几乎消除了传统裁判正负样本打分重叠度极高的问题。

## 亮点与洞察
- **将连续主观打分重塑为对偶式逆向概率推断**：传统方法执着于让大模型学会像心理学家一样“综合打分”，PRISM 则反其道而行之，让模型做“受限选项的条件分类”，直接提取内在概率作为证据。这一设计巧妙利用了大模型的先验知识，又避开了长文本生成的不确定性。
- **系统功能语言学理论的有效计算化映射**：首次将经典语言学中的“概念-人际-语篇”三大元功能，精确落地为评测可操作的“任务框架-人际立场-语言风格”三套特征槽，为长期缺乏理论支撑的大模型性格评测建立了坚实的语言学锚点。
- **即插即用的轻量级架构**：PRISM 属于纯推断期评测协议，无需对评测模型进行繁重的人格数据微调，仅需读取模型的前向 logits 即可在开源基座上发挥出媲美甚至超越超大闭源模型直接判别的精准度。

## 局限与展望
- **依赖底层模型 Logits / 词表概率访问权限**：当前 PRISM 机制依赖于提取模型在候选标签标记上的条件对数几率（log-probabilities）。对于许多完全封闭、不开放 token-level logprobs 的黑盒商业 API，该方法无法直接执行 Softmax 归一化，需要进一步探索是否能通过结构化思维链（Structured CoT）做高保真近似。
- **语言学解构框架的完备性边界**：虽然 SFL 的三元功能在实验中表现出极佳的完备性与正交性，但在社会语言学或跨文化话语体系中，可能存在诸如非言语线索暗示、特定亚文化梗概（memes）或多模态体态等超出这三维覆盖范围的角色特征。
- **尚未形成生成端闭环优化**：目前 PRISM 仅作为离线诊断与评估协议存在。如何将 PRISM 输出的三维后验细粒度信号直接作为奖励函数（Reward Model），融入强化学习（RLHF / DPO / PPO）或测试期引导采样（Inference-time Steering），以直接提升角色扮演模型的生成质量，是极具价值的后续探索方向。

## 相关工作与启发
- **vs. 静态心理学测量（Psychometric Probing，如 InCharacter, PersonalityLLM）**：传统方法使用静态 Big Five 或 MBTI 问卷“盘问”大模型，忽略了真实多轮动态对话中的情境自适应；PRISM 直接针对开放式动态对话中的每一轮交互（Context-Response）进行评估，贴合角色扮演实际落地场景。
- **vs. 传统全景裁判（Holistic LLM-as-a-judge，如 Sotopia, CharacterEval）**：传统方法给出提示词后由 LLM 直接生成 1-5 标量分数，极易受到流畅度偏置（Helpfulness Bias）误导；PRISM 提出三维逆向结构化推断，打破打分黑盒，提供细粒度错误定位。
- **vs. 事实一致性评测（Factuality-grounded RPA Evaluation，如 AlignScore, PersonaBench）**：事实评测仅关注智能体是否记错个人资料与经历，无法判断行为方式；PRISM 将核心研究焦点从“模型知道什么”推进到“模型如何行事与表达”，填补了人格保真度评估的空白。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 基于 SFL 理论将角色保真度解构为三维逆向推断，构思精巧且理论根基扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 3 个自建与重构的硬对比基准、9 个开源与闭源主流模型，包含全方位的温度、量表敏感度与人工一致性验证。
- 写作质量: ⭐⭐⭐⭐⭐ 概念界定清晰，公式表述精炼克制，理论动机与实证发现闭环严密。
- 价值: ⭐⭐⭐⭐⭐ 为角色扮演与个性化对话领域提供了首个具备可解释性、可审计性且高度抗干扰的评估基础设施。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] STEM: Efficient Relative Capability Evaluation of LLMs through Structured Transitive Evaluation Model](../../AAAI2026/llm_nlp/stem_efficient_relative_capability_evaluation_of_llms_through_structured_transit.md)
- [\[NeurIPS 2026\] ReLoop: Structured Modeling and Behavioral Verification for Reliable LLM-Based Optimization](../../NeurIPS2026/llm_nlp/reloop_structured_modeling_and_behavioral_verification_for_reliable_llm-based_op.md)
- [\[NeurIPS 2026\] Rethinking Psychometric Evaluation of LLMs: When and Why Self-Reports Predict Behavior](../../NeurIPS2026/llm_nlp/rethinking_psychometric_evaluation_of_llms_when_and_why_self-reports_predict_beh.md)

</div>

<!-- RELATED:END -->
