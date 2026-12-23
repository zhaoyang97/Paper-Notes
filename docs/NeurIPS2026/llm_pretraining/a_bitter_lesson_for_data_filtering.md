---
title: >-
  [论文解读] A Bitter Lesson for Data Filtering
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][预训练][数据过滤] 通过对高算力、多轮迭代（epoching）和不同模型规模下预训练表现的系统缩放研究，证明随着算力与参数量增长，未经过滤的原始网页语料最终击败所有常见人工与分类器过滤子集，展现出数据过滤领域的“苦涩的教训”。 在大语言模型预训练的标准流程中，利用启发式规则或质量分类器对海量网…
tags:
  - "NeurIPS 2026"
  - "预训练"
  - "数据过滤"
  - "预训练缩放定律"
  - "苦涩的教训"
  - "噪声鲁棒性"
  - "Common Crawl"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_pretraining/a_bitter_lesson_for_data_filtering/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_pretraining/a_bitter_lesson_for_data_filtering/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Bitter Lesson for Data Filtering

**会议**: NeurIPS 2026  
**arXiv**: [2605.19407](https://arxiv.org/abs/2605.19407)  
**OpenReview**: [https://openreview.net/forum?id=1bGfOCtPWO](https://openreview.net/forum?id=1bGfOCtPWO)  
**代码**: [https://github.com/chrismohrii/bitter-lesson-data-filtering](https://github.com/chrismohrii/bitter-lesson-data-filtering)  
**领域**: 预训练  
**关键词**: 数据过滤, 预训练缩放定律, 苦涩的教训, 噪声鲁棒性, Common Crawl  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_pretraining/a_bitter_lesson_for_data_filtering/](https://papernotes.org/NeurIPS2026/llm_pretraining/a_bitter_lesson_for_data_filtering/)  

## 一句话总结
在对已抽取正文的 Common Crawl 样本进行的预训练实验中，保留整池在算力较低时并不占优，但在模型够大、训练够久时，验证损失可以低于五种受测过滤方案。

## 研究背景与动机
在大语言模型预训练中，启发式规则和质量分类器常用于从 Common Crawl 中挑选训练数据：算力只够读一小部分网页时，优先使用信息更密集的文本往往有利于降低验证损失。但在本文的 670M token 样本中，RefinedWeb 和 DCLM-Baseline 的复现流程分别只保留了 13% 和 2.1% 的 token。

训练预算扩大后，被过滤掉的文档就不再只是可以跳过的开销，也是小语料池里没有的新文本。训练可以在精选子集上多跑几轮，但重复读同一批文档，收益可能递减。**核心 idea：在同一个基础语料池上，分别改变模型大小和训练时长，检验低算力时过滤带来的优势何时会被更大的语料池反超。**

## 方法详解

### 整体框架
论文研究的是预训练数据的选择，而不是一种新的模型架构。作者从 DCLM-Pool 随机抽取不同大小的语料池；这里的“无过滤”指保留采样池内所有文档，不代表直接训练于原始 HTML（DCLM-Pool 已从 2023 年前的 Common Crawl 网页抽取正文）。**同池过滤对照**和**噪声注入**分别以同一个小池为起点，检验删去文档或加入额外文档的影响；**交叉点缩放**把其中的 RefinedWeb 对照扩展到更大语料池；**容量模型**是对实验现象的事后解释，不参与训练。

区别于固定预算内选数据，论文先问：如果模型参数量 $M$ 和训练步数 $N$ 都可调，同一数据集 $D$ 能达到多低的验证损失？其中 $\mathcal{A}$ 为训练过程，$\ell$ 为评估损失：

$$\mathcal{L}^{\star}(D) := \min_{M, N} \; \ell(\mathcal{A}(D, M, N))$$

实际只能在有限的模型规模和训练预算上取最优观测值，不能保证找到了这个无约束最小值。下图表示实验与分析的关系，不是模型的推理数据流。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["DCLM-Pool<br/>随机抽取语料池"] --> B["同池过滤对照<br/>整池与过滤子集"]
    A --> C["噪声注入<br/>小池与加料版本"]
    B --> D["交叉点缩放<br/>扩大语料池并外推"]
    D -.-> E["容量模型<br/>事后理论解释"]
    C -.-> E
```

### 关键设计

**1. 同池过滤对照：改变保留的文档，而不是另换语料来源**

作者在同一个约 670M token 池上，分别应用 fastText 英语分数阈值、行／段落／n-gram 等粒度的重复比例阈值，以及至少出现两次指定英文停用词的规则；这三项是独立对照，不是连续过滤的三个步骤。RefinedWeb 复现流程将这些规则和其他启发式规则组合起来，DCLM-Baseline 再加上去重和 fastText 质量过滤。固定采样来源并保留实际过滤比例，可以直接比较反复读较小子集和利用更多不同文档的效果。

每个步数预算对应一次独立训练，有自己的预热与余弦衰减日程，并非从一条长运行中直接截取不同预算的点。横轴是实际处理的累计 token 数（重复读入也计数）；以模型参数量乘累计 token 数再乘 6 来近似训练 FLOPs，可将同一批实验构成算力–损失帕累托前沿，区分低预算下的效率与更长训练后的最佳观测损失（§3，图 1–2）。

**2. 噪声注入：区分无词义的干扰与仍有文档词频的文本**

在不移除原池文档的前提下，分别添加两类数据。一类先用小写英文字母生成 10,000 个长度为 3–8 的随机词，再均匀抽词、用空格拼成文档；另一类取池外的 Common Crawl 文档，在每篇文档内部随机重排词序，保留该文档的词频和词汇共现，但破坏自然语序。打乱文档的最大添加量为原池的 8 倍（+800%）；原池本身仍是未经过这些过滤器的网页文本，不是另行清洗的基线。

两组实验分别检验模型能否耐受人工随机文本，以及能否从丢失词序的新文档获益。例如，两个词即便不再相邻，也仍可能在同一篇文档里共现。论文以此解释打乱词序后仍可能有用的信号，但并未直接测出模型使用了哪类统计量（§4，图 3–4）。

**3. 交叉点缩放：比较同一模型规模下整池与 RefinedWeb 的训练结果**

对每组模型大小 $M$ 和语料池大小 $m$，交叉点 $N^\star(M,m)$ 是整池训练首次严格低于同参数量 RefinedWeb 在其各步数预算下所得最佳验证损失的最小步数；两者不必用相同步数。扩大语料池到 10B token 后，固定参数量的交叉可能更晚，或像 80M 模型在最大池上那样没有预测到交叉；在给定语料池上，增大模型通常能减少达到交叉所需的轮数。图 5 的部分交叉点是从尚未交叉的损失曲线外推的，并非实测。

为估计完整 DCLM-Pool 上的算力需求，作者在拟合的交叉点曲线上分别施加两种约束：每个非嵌入参数对应 600 个累计训练 token，或整池恰好训练 4 轮。两组交点各自换算成 FLOPs，再分别拟合从语料池大小到算力的幂律。两者在拟合范围内的 $R^2$ 均高于 0.99，外推到 240T token 时都给出约 $10^{30}$ FLOPs；这是相对 RefinedWeb 的预测，不是全池训练结果，也未证明其他过滤器会在同一预算下落后（§5，图 5–6，附录 A.1）。

**4. 容量模型：用低秩线性预测解释可分任务间的竞争**

命题 7.1 假设各任务的输入协方差支撑子空间相互正交，每个任务由秩一映射与独立零均值噪声 $\xi$ 生成输出。用秩不超过 $r$ 的线性预测器拟合混合数据时，最小总体平方误差等于噪声底加上被截掉的奇异值平方和：

$$\min_{U, V} \mathbb{E}\left[ \|Y - UV^\top X\|^2 \right] = \sum_{j=r+1}^\rho \sigma_j^2 + \mathbb{E}\left[ \|\xi\|^2 \right]$$

其中 $\sigma_j$ 是合并后的任务映射经混合输入协方差加权后的正奇异值，$\rho$ 是其有效秩。$r \ge \rho$ 时，容量不足造成的误差项消失，但不可约噪声不消失。这是可分任务可能不互相拖累的例子，并未证明 Transformer 会把网页噪声路由到独立通道。附录 C.1 的另一个简化模型指出，若过滤器在相似样本中更倾向于保留正确标签，则过滤仍可能降低预测误差。

### 损失函数 / 训练策略
作者用 Meta Lingua 训练 Llama 风格的密集 Transformer，整篇研究覆盖 15M 至 7B 参数量，不使用专门的数据课程或数据权重。上下文窗口为 1024 token，批大小为 $2^{19} = 524,288$ token，预热 500 步。15M、80M／330M／1B、7B 的学习率分别为 $10^{-2}$、$5 \times 10^{-3}$、$10^{-3}$，权重衰减在 $[0.1, 0.5]$ 内调节。每次运行评估 5 次并报告最佳检查点，总成本超过 20,000 H200 GPU 小时（附录 A，表 2）。

主指标是 C4 英文部分、FineWeb-Edu 和 Cosmopedia 的平均负对数似然（NLL，越低越好）。附录 B 另测 PIQA、ARC-Easy 和 SocialIQA，趋势大致相同，但曲线波动更大。

## 实验关键数据

### 主实验
在同一个 670M token 池上，各方案留下的 token 比例如下（§3）。正文明确报告：1B 模型在无过滤池上测得最低平均 NLL 为 **3.37**，且随模型规模增大尚未见明显平台；其余曲线对照见图 1–2，不把图中走势写成精确的最终损失。

| 数据集 | 保留比例 | 处理方式 |
|--------|---------:|----------|
| Common Crawl 无过滤池 | 100% | 保留采样池内全部已抽取正文 |
| 英语过滤 | 28.2% | fastText 英语评分阈值 |
| 重复过滤 | 45.3% | 多粒度重复比例阈值 |
| 停用词过滤 | 50.4% | 指定停用词至少出现两次 |
| RefinedWeb 复现流程 | 13% | 组合启发式清洗 |
| DCLM-Baseline | 2.1% | 在组合清洗基础上去重并按质量过滤 |

### 消融实验
图 3 和图 7 分别给出整段平均损失和文档开头的诊断；两种指标不应混为一谈。

| 对照 | 条件 | 原文报告的结果 |
|------|------|----------------|
| 加入打乱词序文档 | 330M，累计训练约 11B token 后 | 除 +800% 外，其他受测比例的平均验证损失低于未添加数据的池 |
| 极端打乱词序比例 | 330M，+800%，累计训练至 100B token | 未观察到反超；更久训练会不会反超仍未知 |
| 加入随机字符串 | 比较不同模型大小 | 与未添加数据的池相比，损失差距随模型增大而缩小 |
| 仅预测首个 token | 330M，+200% 打乱词序，CC 验证集 | 在整段平均损失上的优势消失 |

### 关键发现
- **容量与训练预算都重要**：在 670M 池中，15M 模型即使训练到累计 100B token，仍未显示出比前四种过滤方案更低的损失；图 1 在 330M 及以上的受测模型上观测到整池反超。这个规模不是通用门槛。
- **下游趋势和额外对照**：附录 B 的问答基准支持大致相同的趋势，但更嘈杂。即便把 DCLM-Baseline 扩到 100M token，在模型足够大且训练足够久时，整池与较宽松的过滤版本仍能超过它（图 10–11）。
- **事实性证据有限**：表 1 只覆盖四个 MMLU 科目的关键词匹配文档，由 GPT-5-mini 判断是否支持或反驳相应问答。世界宗教类平均计数为 5.89 对 0.00；这不是对整个 Common Crawl 的事实错误率估计。

## 亮点与洞察
- **区分有限预算的效率与数据集的最佳观测表现**：同一批运行既能比较训练曲线，也能绘制算力–损失前沿，说明一种过滤方案在省算力时有用，并不意味着其子集在充分训练后仍然占优。
- **区分多样性与质量**：打乱池外文档保留了部分词汇信息，却没有保留自然语序；整段损失受益与首 token 不受益可以同时发生，平均指标会掩盖这种位置差异。

## 局限与展望
- **算力阈值是远距离外推**：实测语料池最大为 10B token，240T token 上相对 RefinedWeb 的 $10^{30}$ FLOPs 预测并未经实测；原始大池的重复分布也可能和小样本不同。算力受限时过滤依然有用。
- **架构限定于密集 Transformer**：专家混合模型（MoE）等架构是否呈现相同趋势仍待检验。
- **合成与后训练交互未测**：研究集中于不使用专门数据课程的基模预训练；关于当代网页中不断增多的生成式内容、后训练与对齐的影响，不能由这些实验直接推出。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Is a Document Educational or Just Wikipedia-Style? -- Pitfalls of Classifier-Based Quality Filtering](../../ACL2026/llm_pretraining/is_a_document_educational_or_just_wikipedia-style_--_pitfalls_of_classifier-base.md)
- [\[NeurIPS 2026\] Bridging Compute- and Data-Optimal Pretraining](https://papernotes.org/NeurIPS2026/llm_pretraining/bridging_compute_and_data_optimal_pretraining/)
- [\[NeurIPS 2026\] Extracting Training Data from Diffusion Language Models via Infilling](https://papernotes.org/NeurIPS2026/llm_pretraining/extracting_training_data_from_diffusion_language_models_via_infilling/)
- [\[NeurIPS 2026\] Z0-Inf: Zeroth Order Approximation for Data Influence](https://papernotes.org/NeurIPS2026/llm_pretraining/z0-inf_zeroth_order_approximation_for_data_influence/)
- [\[NeurIPS 2026\] Detecting RLVR Training Data via Structural Convergence of Reasoning](https://papernotes.org/NeurIPS2026/llm_pretraining/detecting_rlvr_training_data_via_structural_convergence_of_reasoning/)

</div>

<!-- RELATED:END -->
