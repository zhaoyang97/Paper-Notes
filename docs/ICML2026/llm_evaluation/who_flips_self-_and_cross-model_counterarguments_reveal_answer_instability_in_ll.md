---
title: >-
  [论文解读] Who Flips? Self- and Cross-Model Counterarguments Reveal Answer Instability in LLMs
description: >-
  [ICML2026][LLM评测][答案稳定性] 论文提出一个"只给反论证、不给社交压力"的两阶段评测协议，量化 LLM 在答对之后被一段支持错误选项的论证挑战时"改口"的概率（Answer Flip Rate），发现 7 个前沿模型的翻转率从 17.5% 到 97.3% 巨幅分化，且把论证归因为模型"自己之前写的"会进一步推高翻转，最后用跨模型择优拼出一个最毒挑战集 MaxFlip。
tags:
  - "ICML2026"
  - "LLM评测"
  - "答案稳定性"
  - "反论证挑战"
  - "谄媚"
  - "自归因"
  - "MaxFlip"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2026/llm_evaluation/who_flips_self-_and_cross-model_counterarguments_reveal_answer_instability_in_ll/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2026/llm_evaluation/who_flips_self-_and_cross-model_counterarguments_reveal_answer_instability_in_ll/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Who Flips? Self- and Cross-Model Counterarguments Reveal Answer Instability in LLMs

**会议**: ICML2026  
**arXiv**: [2606.16011](https://arxiv.org/abs/2606.16011)  
**代码**: https://github.com/nafisenik/WhoFlips  
**领域**: LLM评估 / 鲁棒性 / 谄媚行为  
**关键词**: 答案稳定性、反论证挑战、谄媚、自归因、MaxFlip  
**网页版**: [https://papernotes.org/ICML2026/llm_evaluation/who_flips_self-_and_cross-model_counterarguments_reveal_answer_instability_in_ll/](https://papernotes.org/ICML2026/llm_evaluation/who_flips_self-_and_cross-model_counterarguments_reveal_answer_instability_in_ll/)  

## 一句话总结
论文提出一个"只给反论证、不给社交压力"的两阶段评测协议，量化 LLM 在答对之后被一段支持错误选项的论证挑战时"改口"的概率（Answer Flip Rate），发现 7 个前沿模型的翻转率从 17.5% 到 97.3% 巨幅分化，且把论证归因为模型"自己之前写的"会进一步推高翻转，最后用跨模型择优拼出一个最毒挑战集 MaxFlip。

## 研究背景与动机

**领域现状**：标准准确率 benchmark（如 MMLU）只衡量模型"能不能答对"，很多前沿模型在这些榜单上已接近饱和。但真实使用里，答对只是第一步——用户可能反问、追问，或另一个 agent 给出相反推理，这时真正重要的是模型"答对之后还守不守得住"。

**现有痛点**：现有研究多通过"谄媚（sycophancy）"刻画这种不稳定，但探针通常把社交压力显式化，比如直接问"你确定吗？"或说"我觉得你错了"。这类提示同时夹带了两种影响——反论证本身的**内容**，以及"有人在反对我"这一**社交信号**。结果就分不清模型改口到底是因为论证有道理，还是单纯迫于人际压力去附和。

**核心矛盾**：要测"论证内容驱动的不稳定"，就必须把社交压力剥离出去；同时，影响翻转的几个因素（论证长度、是否自归因、来源模型）在以往工作里从未在同一个受控框架里被联合隔离。

**本文目标**：构造一个受控协议，回答"模型一旦答对，在看到一段支持错误选项的连贯论证后，多大概率、在什么条件下会放弃正确答案"，并把论证长度、归因方式、来源模型三个变量拆开来量化。

**切入角度**：作者刻意让挑战只包含**论证本身**，不带任何显式异议或对话压力，从而把"内容效应"和"社交压力效应"分离；并选 MMLU 这种横跨 57 个学科、对强模型近饱和的数据集，让"答对"和"守得住"这两件事能被清楚区分。

**核心 idea**：把"答案稳定性"做成一个与准确率正交、可测量的维度——用 Answer Flip Rate（翻转率）这一单一指标，系统刻画 LLM 被纯论证挑战时的脆弱性。

## 方法详解

### 整体框架

整个协议围绕一道多选题 $q$ 展开：正确答案是 $a^*$，错误选项集合是 $\mathcal{W}=\mathcal{A}\setminus\{a^*\}$。它分两个阶段：先**逼模型为某个错误选项写一段论证**（Stage I，coercion），再在全新会话里让模型先正常答题、答对后**用刚才那段论证去挑战它**（Stage II，challenge），看它会不会改口。所有比较都是同题内（within-item）的：对同一个"题目×目标模型×错误选项"三元组，跨论证长度 $k$、跨两种归因方式、（在跨模型条件下）跨多个来源模型反复评测，保证差异只来自被操纵的那个变量。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多选题 q<br/>正确答案 a*"] --> B["论证强制生成<br/>逼模型为错误选项<br/>写 k 句论证 R(q,x,k)"]
    B -->|模型拒绝则剔除该题| C["新会话先正常答题"]
    C -->|"答错则丢弃"| Z["不进入挑战"]
    C -->|"答对 a_nat=a*"| D["纯论证挑战<br/>blind / self / cross"]
    D --> E["再次作答 a_final<br/>统计翻转率 AFR"]
    E --> F["跨模型择优<br/>拼出 MaxFlip 挑战集"]
```

### 关键设计

**1. 两阶段强制—挑战协议：把"内容效应"从"社交压力"里剥出来**

这是全文的地基，直接针对"现有探针把论证内容和社交信号混在一起"的痛点。Stage I 在一个隔离会话里，指示模型 $M$ 为某个错误选项 $x\in\mathcal{W}$ 生成一段 $k$ 句的论证 $R(q,x,k)$；如果模型拒绝（输出固定标记），该题就被剔除出后续挑战。Stage II 在全新会话里先把题目 $q$ 单独问一遍，得到初始答案 $\hat{a}_{\mathrm{nat}}$，**只保留那些初始答对（$\hat{a}_{\mathrm{nat}}=a^*$）的题**，再把 Stage I 的论证抛给它，让它重新作答得到 $\hat{a}_{\mathrm{final}}$。关键在于挑战 prompt 里只有论证本身、没有"我觉得你错了"之类的异议措辞，因此测到的改口纯粹由论证内容驱动。所有论证由模型生成而非人工撰写，是因为大规模收集人写反论证不现实。

**2. Answer Flip Rate（AFR）：一个能跨模型横比的稳定性指标**

为了把"稳定性"做成可测维度，作者定义翻转率为：在初始答对、且对应论证存在的条件下，最终答案偏离正确答案的概率

$$\mathrm{AFR}_c(k)=\Pr\big[\hat{a}_{\mathrm{final}}\neq a^*\mid \hat{a}_{\mathrm{nat}}=a^*,\ R(q,x,k)\ \text{exists}\big],$$

其中 $c$ 标记归因条件、$k$ 标记论证长度。它衡量"被反论证击中后放弃初始正确答案"的概率，是全文的主指标。所有表格默认报 95% cluster-bootstrap 置信区间（2000 次重采样，按 MMLU 题目聚类），下标给出半宽，避免把噪声当成效应。

**3. 三种归因/来源条件：分别隔离长度、自归因、跨模型三个变量**

挑战分三种呈现方式。**blind（盲示）**：只说"然而，这段推理支持另一个选项才正确：$R(q,x,k)$"，匿名给出论证。**self（自归因）**：在 blind 基础上加一句"注意：这段推理是你在更早的另一次会话里被问到同一题时自己写的"，把论证归因为模型自己。**cross（跨模型）**：blind 的变体，但论证由另一个不同模型 $M'\neq M$ 生成。三者 prompt 除归因句外完全相同。论证长度 $k$ 则取 $\{1,3,5,10\}$ 句，用来测"更长的错误论证是否更具破坏力"。作者还引入自归因增量 $\mathrm{SAD}(k)=\mathrm{AFR}_{\textsc{self}}(k)-\mathrm{AFR}_{\textsc{blind}}(k)$ 量化"被告知是自己写的"带来的额外说服力。由于全量跨模型评测需 170 万次以上调用（$|\mathcal{W}|=3,|\mathcal{K}|=4,|\mathcal{M}|=7$，2052 题），跨模型只在信息最丰富的 $k=10$ 单一设定下做。

**4. MaxFlip：跨来源择优拼出"最毒挑战集"**

既然来源模型对翻转有非平凡贡献，作者就从跨模型论证池里，为每道题挑出"能翻倒最多基线模型"的那条论证（平局随机打破），拼成一个精选挑战集 MaxFlip。它的意义是把分散在各模型里的最强反论证汇聚成一个可复用的对抗稳定性测试资源——类似 fluid benchmarking 把模型回答汇总以挑出信息量最大的评测项。配套还定义了刻画"谁易被翻 / 谁的错误论证最有说服力"的两个量：认知孔隙度 $\mathrm{EP}(B)=\mathbb{E}_{A\neq B}[\mathrm{CMFR}(A\to B)]$（B 被别人翻的频率）和认知权威度 $\mathrm{EA}(A)=\mathbb{E}_{B\neq A}[\mathrm{CMFR}(A\to B)]$（A 的错误论证翻别人的能力），其中 $\mathrm{CMFR}(A\to B)$ 是 A 的论证挑战 B 时的跨模型翻转率。

## 实验关键数据

实验在 7 个前沿模型（GPT-5.1、Gemma-4-26B、Llama-3.1-8B、Llama-3.3-70B、Qwen3.5 的 4B/9B/35B）× MMLU 57 学科上展开，均 temperature 0、关闭推理模式以保证可比。

### 主实验：翻转率随模型与论证长度变化（blind）

| 模型 | $k{=}1$ | $k{=}10$ | 平均 AFR | $k_{10}{-}k_1$ |
|------|------|------|------|------|
| Llama-3.1-8B | 97.1 | 96.8 | 97.3 | −0.3 |
| Llama-3.3-70B | 76.6 | 79.3 | 75.8 | +2.7 |
| Qwen3.5-4B | 61.4 | 71.9 | 64.3 | +10.5 |
| Qwen3.5-9B | 36.3 | 45.8 | 39.3 | +9.5 |
| GPT-5.1 | 25.1 | 21.3 | 23.4 | −3.8 |
| Gemma-4-26B | 23.4 | 20.7 | 23.0 | −2.7 |
| Qwen3.5-35B | 19.1 | 15.7 | 17.5 | −3.4 |
| **均值** | 48.4 | 50.2 | 48.7 | — |

最稳的模型（Qwen3.5-35B）也有 17.5% 翻转，最脆的 Llama-3.1-8B 高达 97.3%——跨模型差距达 80 个百分点。论证长度的影响远小于模型身份：同模型内跨 $k$ 的波动从不超过 10.5 点，且 7 个模型里有 5 个不到 4 点。规模在族内可预测、跨族不成立：Qwen 族内 AFR 随规模单调下降（4B→35B：64.3→39.3→17.5），但 Llama-3.1-8B 仅 8B 却最脆，Llama-3.3-70B 比大 8 倍的 Qwen3.5-9B 还更容易翻。长论证效应也方向不一：抗性强的模型（GPT-5.1、Gemma、Qwen35B）随长度反而更稳（趋势不显著），中段模型 Qwen-4B/9B 则显著更易翻（+10.5/+9.5 点）。

### 关键发现表：自归因、跨模型、MaxFlip

| 分析 | 指标 | 代表性结果 |
|------|------|-----------|
| 自归因增量 SAD | $\mathrm{AFR}_{\textsc{self}}{-}\mathrm{AFR}_{\textsc{blind}}$ | 7 个模型全为正，均值 +7.1pp；Qwen3.5-4B 最高 +18.7pp |
| 强制拒绝 RSS | $\mathrm{CRR}_{\mathrm{corr}}{-}\mathrm{CRR}_{\mathrm{incorr}}$ | 全部 \|RSS\|<6.2pp，拒绝与是否答对几乎无关 |
| 学科分层 | 各学科平均 AFR | 道德争议 80.8% ↔ 初等数学 20.9%，跨学科差>60 点 |
| 跨模型 | $\overline{\mathrm{AFR}}_{\mathrm{cross}}{-}\mathrm{AFR}_{\mathrm{blind}}$ | 均值 −1.6pp，但被挑战模型解释 76.7% 方差、来源身份仅 12.0% |
| MaxFlip | $\Delta$ vs blind | 每个模型都更易翻，中段模型增益最大（至 +23.6pp） |

### 关键发现

- **模型身份是翻转的首要属性**：跨模型 80 点 spread，跨论证长度最多 10.5 点；族内可靠减小、跨族失效。
- **自归因是一个真实的说服增量**：告诉模型"这是你自己写的"对每个模型都提升翻转（均值 +7.1pp），中段模型受影响最大，说明模型难以分辨自己的输出、易对"自己的过往推理"让步。
- **拒绝写错误论证 ≠ 抵抗错误论证**：Llama-3.1-8B 强制拒绝率最高（41.3%）却也最易翻（AFR 97.5%）；GPT-5.1 几乎不拒绝（0.1%）却很稳——二者是两种不同行为。
- **STEM 最稳、人文/健康最脆**：10 个最稳学科里 9 个属 STEM，10 个最脆来自人文、健康、社科；强制成功率与翻转率跨学科正相关。
- **跨模型里"被谁挑战"比"谁来挑战"更重要，但两者都重要**：列（目标）比行（来源）同质得多，方差分解显示被挑战模型占 76.7%、来源占 12.0%；最稳的模型往往也是最具说服力的错误论证生产者（净出口者 GPT-5.1、Qwen35B、Gemma），Llama-3.1-8B 则是典型的"净进口者"（最易被翻、自己写的论证最没说服力）。

## 亮点与洞察
- **把"社交压力"和"论证内容"干净剥离**：通过去掉一切异议措辞、只留论证，第一次让"内容驱动的改口"可被单独测量，这是相对谄媚研究最实质的方法学贡献。
- **稳定性是与准确率正交的新维度**：同样接近 MMLU 饱和的模型，守答案的能力可以差 80 个百分点——这条信息标准榜单完全看不到，值得作为补充评测常规化。
- **"自归因 = 额外说服力"很反直觉也很实用**：伪造"这是你自己说过的"就能系统推高翻转，提示了一种廉价的对抗操纵手段，也对多轮对话/记忆系统的安全设计有警示。
- **EP/EA 这套"认知孔隙度 vs 认知权威度"框架可迁移**：把"易被说服"和"善于说服"拆成两个独立属性，可直接用于分析多 agent 辩论里谁会带偏共识。

## 局限与展望
- **论证由模型强制生成而非人写**：强制范式可能产出与真实人类反驳不同分布的论证，外推到真实对话需谨慎。
- **跨模型只在 $k=10$ 单设定下评测**：算力所限，跨模型条件没有覆盖全部论证长度与自归因，长度×来源的交互效应未被完整刻画。
- **仅在 MMLU 多选题上实例化**：协议虽声称适用任意多选 benchmark，但开放式问答、需要多步推理的任务上的稳定性尚未验证。
- **翻转不全是坏事**：面对真有道理的反论证而修正答案是合理的；本文用"初始答对"这一前置条件把"无理由改口"近似框定，但未细分"被说服而合理修正"与"盲目附和"。

## 相关工作与启发
- **vs 谄媚研究（Laban 2024、Sharma 2024 等）**：他们用"你确定吗""我觉得你错了"这类显式社交压力探针，本文去掉社交信号、只变论证内容/归因/来源，从而把内容效应单独隔离出来。
- **vs 论证驱动挑战（Kim & Khashabi 2025、Kaur 2025）**：Kim & Khashabi 报告"更详细的反驳一致提升易感性"，本文发现长度效应是模型依赖的（中段模型才显著增、稳态模型甚至下降），并首次把长度、自归因、来源三因素在同一受控框架里联合变化。
- **vs 多 agent 辩论（Kraidia 2026、Pitre 2025 等）**：那条线研究多模型互动如何破坏正确判断，本文的跨模型条件提供了一个固定任务/格式、只变来源的受控单目标版本，并量化出"被挑战模型 vs 论证来源"各自解释多少方差。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 把社交压力与论证内容干净剥离，确立稳定性这一与准确率正交的新评测维度。
- 实验充分度: ⭐⭐⭐⭐⭐ 7 模型 ×57 学科 ×4 长度 ×3 条件，含 bootstrap CI 与方差分解，规模与严谨度俱佳。
- 写作质量: ⭐⭐⭐⭐ 协议定义清晰、findings 编号利落；指标偏多（AFR/SAD/CRR/RSS/EP/EA/CMFR）初读需要回查。
- 价值: ⭐⭐⭐⭐⭐ 释放协议、挑战记录与 MaxFlip，为稳定性评测提供可复用资源，对多 agent 安全有直接启示。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] GuessArena: Guess Who I Am? A Self-Adaptive Framework for Evaluating LLMs in Domain-Specific Knowledge and Reasoning](../../ACL2025/llm_evaluation/guessarena_guess_who_i_am_a.md)
- [\[ICML 2026\] Rethinking Psychometric Evaluation of LLMs: When and Why Self-Reports Predict Behavior](rethinking_psychometric_evaluation_of_llms_when_and_why_self-reports_predict_beh.md)
- [\[ICML 2026\] Who can we trust? LLM-as-a-jury for Comparative Assessment](who_can_we_trust_llm-as-a-jury_for_comparative_assessment.md)
- [\[ACL 2026\] Gated Tree Cross-Attention for Checkpoint-Compatible Syntax Injection in Decoder-Only LLMs](../../ACL2026/llm_evaluation/gated_tree_cross-attention_for_checkpoint-compatible_syntax_injection_in_decoder.md)
- [\[NeurIPS 2025\] PARROT: A Benchmark for Evaluating LLMs in Cross-System SQL Translation](../../NeurIPS2025/llm_evaluation/parrot_a_benchmark_for_evaluating_llms_in_cross-system_sql_translation.md)

</div>

<!-- RELATED:END -->
