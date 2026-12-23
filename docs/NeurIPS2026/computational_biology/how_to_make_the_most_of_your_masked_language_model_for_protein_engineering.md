---
title: >-
  [论文解读] How to make the most of your masked language model for protein engineering
description: >-
  [NeurIPS 2026][计算生物][蛋白质工程] 本文针对掩码蛋白质语言模型在抗体定向进化中难以兼顾似然度、多样性与湿实验多目标优化的难题，提出基于伪对数似然度快速邻域近似的随机束搜索算法，不仅实现多目标无梯度引导，更通过业内罕见的大规模湿实验闭环验证了其显著优势。 抗体作为生物医药领域最成功的一类生物大分子药物…
tags:
  - "NeurIPS 2026"
  - "计算生物"
  - "蛋白质工程"
  - "掩码语言模型"
  - "随机束搜索"
  - "抗体优化"
  - "多目标优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/computational_biology/how_to_make_the_most_of_your_masked_language_model_for_protein_engineering/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/computational_biology/how_to_make_the_most_of_your_masked_language_model_for_protein_engineering/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# How to make the most of your masked language model for protein engineering

**会议**: NeurIPS 2026  
**arXiv**: [2603.10302](https://arxiv.org/abs/2603.10302)  
**OpenReview**: [https://openreview.net/forum?id=b0V2pP79ls](https://openreview.net/forum?id=b0V2pP79ls)  
**领域**: 计算生物  
**关键词**: 蛋白质工程, 掩码语言模型, 随机束搜索, 抗体优化, 多目标优化  
**网页版**: [https://papernotes.org/NeurIPS2026/computational_biology/how_to_make_the_most_of_your_masked_language_model_for_protein_engineering/](https://papernotes.org/NeurIPS2026/computational_biology/how_to_make_the_most_of_your_masked_language_model_for_protein_engineering/)  

## 一句话总结
本文针对掩码蛋白质语言模型在抗体定向进化中难以兼顾似然度、多样性与湿实验多目标优化的难题，提出基于伪对数似然度快速邻域近似的随机束搜索算法，不仅实现多目标无梯度引导，更通过业内罕见的大规模湿实验闭环验证了其显著优势。

## 研究背景与动机
抗体作为生物医药领域最成功的一类生物大分子药物，其开发通常依赖于自免疫动物、体外噬菌体展示文库或从头设计获得的初始候选分子（种子序列）。然而初始种子往往存在亲和力不足、热稳定性差或成药性缺陷，必须经历多轮迭代序列突变与多目标优化。由于抗体可突变序列空间呈组合级爆炸，且体外湿实验筛选通量有限（单轮仅支持数百个序列）、周期长、成本高昂，利用蛋白质语言模型引导突变分布已成为加速药物发现的核心技术。由于蛋白质序列缺乏因果方向性，且工程优化中常需固定特定骨架区或互补决定区（CDR），双向上下文的掩码语言模型（MLM）是事实上的主流基础模型。

然而，现有蛋白质 MLM 的采样生成长期被局限于“以突变为中心”（mutation-centric）的迭代式策略，例如自回归去噪采样（Denoising sampling）或 Gibbs 采样。这类方法在每一步迭代中仅基于局部条件分布贪婪做出离散替换，缺乏对整条序列全局一致性的把握，往往使局部具吸引力但全局不连贯的致病突变被永久固化。更严峻的是，当工程任务需要引入湿实验预测模型（如结合亲和力分类器）或成药性指标（如非可导且仅接受完整无掩码序列的 OASis 免疫原性分值、等电点）进行多目标引导时，突变中心策略因其每步依赖部分掩码序列而难以直接挂载外部打分函数，导致逼近成本极高且退化严重。

本文打破了这一长期存在的思维定势，主张将 MLM 生成重构为“以全序列为中心”（sequence-centric）的全局评估与启发式搜索问题。**核心 idea：利用 MLM 在单次序列前向传播中能近乎零成本估算全序列 1-编辑邻域伪对数似然（PLL）的掩码边际近似特性，构建融合 Gumbel 扰动的随机束搜索（Stochastic Beam Search），并在全序列级别无缝集成非可导多目标引导，首次在真实抗体药物研发湿实验中建立系统基准。**

## 方法详解

### 整体框架
本文方法的输入为待优化的抗体初始种子序列 $\bm{x}$ 以及工程约束（如允许突变的最大编辑步数 $E$、可变区域掩码，以及可选的外部性质预测打分函数）；输出为一组兼具高模型先验、序列多样性且在多目标帕累托前沿上表现优异的突变序列批次。整体流程由全序列伪对数似然评估、1-编辑邻域快速边际近似、Gumbel 噪声注入随机束剪枝，以及多目标标量化引导四个核心阶段构成。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：抗体种子序列与工程约束<br/>指定突变预算 E 及可变区掩码"] --> B["阶段1：模板全序列单掩码前向计算<br/>获取精确条件概率矩阵 A 并计算模板 PLL"]
    B --> C["阶段2：1-编辑邻域快速边际近似<br/>以 O(L^3) 零额外开销估算 20L 个候选变体的 PLL"]
    C --> D["阶段3：无梯度多目标标量化整合<br/>无缝挂载非可导成药性评分并执行 Z-score 归一化"]
    D --> E["阶段4：Gumbel 随机束搜索采样<br/>注入极值分布扰动维护 Beam 状态直至达到目标编辑数"]
    E --> F["输出：高成药性突变候选批次<br/>供湿实验合成与结合活性验证"]
```

### 关键设计

**1. 掩码边际近似：1-编辑邻域伪对数似然的快速计算**

突变中心采样法生成单个序列的时间复杂度高达 $\mathcal{O}(EL^3)$，若生成 $N$ 个独立序列，代价为 $\mathcal{O}(NEL^3)$，计算瓶颈极大。本文指出，MLM 虽然无法直接给出因果自回归似然，但可通过逐位置掩码计算伪对数似然（PLL）。更关键的洞察在于：只要计算了模板序列 $\bm{x}$ 的 PLL，其所有单点置换候选序列 $\bm{x}'$（在位置 $k$ 发生突变）的 PLL 可以在同一步骤中以极小误差被近似估计出来。

具体而言，对于在位置 $k$ 替换为氨基酸 $x'_k$ 的候选序列 $\bm{x}'$，其近似 PLL 采用掩码边际近似（masked-marginal approximation）：在突变位点 $k$ 采用精确单掩码条件概率，而在其余位置 $i \neq k$ 则复用模板序列的掩码条件概率 $\bm{A}_{i,\text{index}(x_i)}$。计算公式为：
$$PLL_{\text{wt}}(\bm{x}'; \tau) = \sum_{i=1}^{L} \log \bm{A}_{i, \text{index}(x'_i)}$$
由于除位点 $k$ 外的所有项均与模板完全一致，该矩阵在评估模板时仅需 $L$ 次前向传播（复杂度 $\mathcal{O}(L^3)$），即可瞬间获得全体 $20L$ 个单点突变邻域的 PLL。在每轮束展开后，选出的新候选成为新模板并重新计算精确条件概率，从而彻底阻断了近似误差在 $E$ 步迭代间的累积。

**2. Gumbel 噪声注入的随机束搜索：兼顾全局先验与序列多样性**

标准贪婪束搜索（Beam Search）容易陷入局部极值，导致生成的序列同质化严重、缺乏抗体库所需的序列多样性。为解决此问题，本文引入并拓展了随机束搜索（Stochastic Beam Search, SBS）。在对束内候选变体进行排序前，对每个候选序列的对数概率引入独立的 Gumbel 极值扰动 $g \sim \text{Gumbel}(0, 1)$。

引入 Gumbel 噪声后，排序等价于在无需放回的情况下按照模型似然分布进行加权采样。更重要的是，softmax 温度超参数 $\tau$ 能够灵活调节似然项与 Gumbel 扰动项之间的相对权重：较低的 $\tau$ 强化模型的高似然先验，而较高的 $\tau$ 则放大探索随机性。通过在每个编辑深度维护大小为 $B$ 的搜索前沿，该机制允许被局部贪婪方法过早丢弃的高潜力分支得以保留，同时淘汰局部得分高但全局不协调的畸变序列。

**3. 平滑切比雪夫标量化：黑盒无梯度多目标引导**

抗体工程不仅要求突变体具备高亲和力，还必须严格满足免疫原性（如 OASis 风险分值）、等电点（pI）及表达合成性等多维约束，其中许多预测模型是非可导的，或者严格要求输入完整未掩码的序列。由于本文框架始终在完整候选序列上操作，任何黑盒性质打分器均可直接挂载。

针对传统非支配帕累托排序（NDS）无法对不同目标分配先验权重且排序粒度粗的缺陷，本文引入了平滑切比雪夫标量化（Smooth Tchebycheff Scalarization, STS）。对于由束搜索产生的候选变体，首先将扰动后的伪困惑度与外部各性质预测值标准化为当前编辑步数下的 Z-score 分值 $\tilde{f}_i$，随后通过带权重参数 $c_i$ 的对数和指数形式进行全局标量化聚合：
$$\text{Score}(\bm{x}') = \log \sum_{i} \exp(c_i \tilde{f}_i)$$
该标量化目标力求在所有维度上协同改善性质，避免单一指标的大幅退化，从而在离散序列搜索中实现了稳健的帕累托前沿推进。

### 损失函数 / 训练策略
本文方法属于即插即用的无梯度推理期采样与引导搜索算法，无需对预训练 MLM 进行参数微调或重训练。在实验中采用的预训练模型包含通用蛋白质模型（ESM2-650M、Amplify）、抗体专用模型（AbLang2、Sapiens、pIgGen、CloneLM）及结构逆折叠模型（ProteinMPNN、AbMPNN）。对于外部性质引导，实验采用了两类轻量级监督分类器：（1）在 Mason 及 Chinery 数据集上训练的 1D-CNN 亲和力预测器；（2）在 729 个真实湿实验反馈数据上训练的 5-模型集成 CARP/Bytenet 分类器（平均测试 AUROC 达 0.9342），用以预测合成性与结合成功率。

## 实验关键数据

### 主实验
论文在两个真实抗体体系中展开评估：（1）硅基（in silico）评估：对曲妥珠单抗（Trastuzumab）VH 结构域中的 CDR-H3 进行 1~7 步突变重设计，采用高精度 CNN Oracle（测试 AUROC 0.995）评估结合概率；（2）体外湿实验（in vitro）评估：针对全新抗原的 FAb 抗体研发管线，通过无细胞蛋白合成（CFPS）与生物膜干涉技术（BLI）对 14 种方法生成的 289 个物理样本进行端到端合成率与结合亲和力质检。

| 评估场景与模型配置 | 采样/引导方法 | 结合成功率 / 结合概率 | 序列多样性 / 评价指标 | 相比基线表现 |
|---|---|---|---|---|
| Trastuzumab CDR-H3 (E=6, 硅基 ESM2) | Denoising 采样 | 0.43 (p(binder)) | 宽泛分布 | 突变中心基线 |
| Trastuzumab CDR-H3 (E=6, 硅基 ESM2) | Gibbs 采样 | 0.44 (p(binder)) | 宽泛分布 | 突变中心基线 |
| Trastuzumab CDR-H3 (E=6, 硅基 ESM2) | **本文 Beam (无引导)** | **0.95** (p(binder)) | 聚集于高结合区 | **+0.51 结合概率** |
| Trastuzumab CDR-H3 (E=6, 硅基 ESM2) | **本文 Beam + STS (双目标)** | **0.98** (p(binder)) | 帕累托前沿主导 | 兼顾 OASis 人源化 |
| FAb 研发管线 (湿实验 14 组对比) | Sapiens (Gibbs) | 0.24 (湿实验成功率) | - | 表现较低 |
| FAb 研发管线 (湿实验 14 组对比) | ESM2-650M (Gibbs) | 0.43 (湿实验成功率) | - | 中等表现 |
| FAb 研发管线 (湿实验 14 组对比) | **ESM2-650M (本文 Beam)** | **0.71** (湿实验成功率) | 维持跨种子多样性 | **显著优于 Gibbs** |
| FAb 研发管线 (湿实验 14 组对比) | AbLang2 (Gibbs) | 0.52 (湿实验成功率) | - | 传统采样基线 |
| FAb 研发管线 (湿实验 14 组对比) | **AbLang2 (本文 Beam)** | **0.67** (湿实验成功率) | - | 无监督显著提升 |
| FAb 研发管线 (湿实验 14 组对比) | **AbLang2 + STS 多目标引导** | **1.00 (100% 成功率)** | 方差小、消灭弱结合 | **全样本 100% 达标** |

### 消融实验
论文围绕邻域伪对数似然近似精度、多目标引导机制及束搜索超参数展开了系统消融。

| 配置 / 消融设置 | 近似与真实 PLL 相关性 (Spearman) | 湿实验/预测成功率 | 说明 |
|---|---|---|---|
| ESM2-650M (Trastuzumab 1-edit 邻域) | 0.940 (仅近似) / 0.727 (+Gumbel) | - | 证实掩码边际近似高度保真 |
| AbLang2 (Trastuzumab 1-edit 邻域) | 0.869 (仅近似) / 0.729 (+Gumbel) | - | 近似精度与真实计算极其贴近 |
| AbLang2 (无引导 Beam) | - | 0.67 | 纯语言模型先验生成的湿实验成功率 |
| AbLang2 + 监督后置排序 | - | 0.86 | 引入监督打分重排序后显著提升 |
| AbLang2 + NDS 帕累托引导 | - | 0.95 | 非支配排序引导生成，成功率大幅跃升 |
| **AbLang2 + STS 切比雪夫引导** | - | **1.00** | 平滑切比雪夫引导达成全部样本 100% 达标 |

### 关键发现
- **采样算法对成药性结果具有决定性影响**：在相同的基础预训练模型（如 ESM2-650M 或 AbLang2）下，仅将采样算法从传统的 Gibbs 采样替换为本文的随机束搜索，体外湿实验成功率即可获得 15%~28% 的绝对提升，证明以往工作中采样策略的选择被严重低估。
- **全序列搜索有效打破了局部畸变**：传统突变中心采样（Denoising/Gibbs）不可逆地过早提交残基，导致高编辑步数（$E=6$）下结合概率暴跌至 43% 左右；而束搜索通过维护全局序列候选池，使未引导模型的结合概率仍稳定在 95% 以上。
- **平滑切比雪夫标量化在多目标优化中表现出众**：相较于仅保证非支配性的 NDS，带权重的 STS 能够协同提升亲和力与合成表达量，在湿实验中不仅达成了 100% 的质检合格率，还彻底消除了低结合力弱变体的生成。
- **通用蛋白质模型在抗体工程中表现强劲**：未经抗体专门数据微调的 ESM2-650M 在未引导设置下的湿实验成功率（71%）甚至略高于专用的 AbLang2（67%），展现出深厚的进化保守性先验。

## 亮点与洞察
- **将生成问题优雅重构为评估与搜索问题**：利用单次前向掩码边际近似获取整个 1-编辑邻域 PLL 的特性，在数学上实现了一个极高性价比的局部先验评估器，彻底规避了逐位置解码的繁重开销。
- **在工业界真实湿实验中验证算法价值**：超越了学术界普遍停留在硅基 Oracle 评测的局限，针对真实治疗性抗体管线投入了 289 个生化样本的合成与 BLI 亲和力测定，提供了极其可信的实验闭环。
- **揭示了抗体专用语言模型中生殖系记忆与景观悬崖的缺陷**：论文深入剖析了 AbLang2 在未突变共同祖先（UCA）序列上真实 PLL 异常崩溃的机理，发现其在生殖系构架区的记忆效应会导致概率景观出现非生物学的陡峭断崖，而掩码边际近似在此场景下反而过滤掉了过度拟合的伪信号。

## 局限与展望
- **湿实验测试集规模仍受实验成本约束**：虽然 289 个体外样本在计算生物学论文中已属大规模，但其仅来源于单一抗原的 FAb 治疗项目与单一初始种子序列，其结论向其他抗原表位或非抗体类球状蛋白迁移的普适性仍需更多独立管线验证。
- **种内序列多样性的收敛风险**：束搜索在围绕单一亲本种子扩展时，子代序列往往倾向于聚集在相似的突变热点（intra-seed 多样性低于 Gibbs），在实际应用中需结合多种子并行扩展策略以维持抗体库的多样化广度。
- **未来方向**：可进一步将该序列级束搜索范式拓展至基于物理动力学的全原子能量函数，或结合主动学习闭环实现多轮少样本贝叶斯突变引导。

## 相关工作与启发
- **vs Denoising Sampling (Hoogeboom et al., 2021; Hayes et al., 2025)**：去噪采样采用自回归逐步去掩码策略，计算开销大（$\mathcal{O}(EL^3)$）且不可逆地过早锁定局部突变；本文采用以全序列为中心的全局束搜索，复杂度分摊后可极速获取大量候选，且避免了全局不连贯序列。
- **vs Gibbs Sampling (Johnson et al., 2021)**：Gibbs 采样受限于随机游走性质，生成的变体容易漂移至低似然区域，且难以与黑盒非可导外部打分器集成；本文通过引入 Gumbel 扰动的随机束搜索，兼顾了生成多样性与强多目标约束能力。
- **vs PoE / MCTS Guidance (Raghu et al., 2025; Tang et al., 2025)**：以往引导方法要求模型为专家乘积形式或借助开销巨大的蒙特卡洛树搜索来逼近未掩码输入；本文方法完全将外部打分器视为整序列黑盒，无缝支持 OASis、pI 等不可导性质的即插即用优化。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 突破传统的突变中心掩码采样思路，精妙结合掩码边际近似与随机束搜索实现无梯度多目标蛋白质生成。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖高精度硅基评估与业内罕见的 289 样本真实抗体药物研发体外湿实验全流程闭环验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，对数学复杂度、多目标标量化公式及生殖系生物学机理的论述极具深度。
- 价值: ⭐⭐⭐⭐⭐ 为蛋白质与抗体药物计算辅助工程提供了极具实用价值、开箱即用的采样与多目标优化方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Interpreting Latent Protein Language Model Features with Geometric Annotations](https://papernotes.org/NeurIPS2026/computational_biology/interpreting_latent_protein_language_model_features_with_geometric_annotations/)
- [\[NeurIPS 2026\] How Post-Training Shapes Biological Reasoning Models](https://papernotes.org/NeurIPS2026/computational_biology/how_post_training_shapes_biological_reasoning_models/)
- [\[ICLR 2026\] ProTDyn: A Foundation Protein Language Model for Thermodynamics and Dynamics Generation](../../ICLR2026/computational_biology/protdyn_a_foundation_protein_language_model_for_thermodynamics_and_dynamics_gene.md)
- [\[ICLR 2026\] Reverse Distillation: Consistently Scaling Protein Language Model Representations](../../ICLR2026/computational_biology/reverse_distillation_consistently_scaling_protein_language_model_representations.md)
- [\[ICML 2025\] ExLM: Rethinking the Impact of \[MASK\] Tokens in Masked Language Models](../../ICML2025/computational_biology/exlm_rethinking_the_impact_of_mask_tokens_in_masked_language_models.md)

</div>

<!-- RELATED:END -->
