---
title: >-
  [论文解读] LinMix: Data Mixing as Linear Domain Attribution
description: >-
  [ICLR 2027][预训练][数据配比] 本文把回归式预训练数据配比重新表述为线性领域归因问题，提出无超参的截断单纯形配对顶点采样方法 LinMix，仅用普通最小二乘线性模型即可高效求解最优配比，在 1B OLMo2（288 细粒度领域平均准确率提升 11%）与 4B Qwen3.5（MBPP 相对提升 46.1%、GSM8K 相对提升 14.4%）上全面超越 RegMix 与 Olmix。
tags:
  - "ICLR 2027"
  - "预训练"
  - "数据配比"
  - "领域归因"
  - "最优实验设计"
  - "顶点采样"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_pretraining/linmix_data_mixing_as_linear_domain_attribution/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_pretraining/linmix_data_mixing_as_linear_domain_attribution/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# LinMix: Data Mixing as Linear Domain Attribution

**会议**: ICLR 2027  
**arXiv**: [2610.37390](https://arxiv.org/abs/2610.37390)  
**OpenReview**: [https://openreview.net/forum?id=VO8iMqGA6p](https://openreview.net/forum?id=VO8iMqGA6p)  
**领域**: 预训练  
**关键词**: 数据配比, 预训练, 领域归因, 最优实验设计, 顶点采样  
**网页版**: [https://papernotes.org/ICLR2027/llm_pretraining/linmix_data_mixing_as_linear_domain_attribution/](https://papernotes.org/ICLR2027/llm_pretraining/linmix_data_mixing_as_linear_domain_attribution/)  

## 一句话总结
本文把回归式预训练数据配比重新表述为线性领域归因问题，提出无超参的截断单纯形配对顶点采样方法 LinMix，仅用普通最小二乘线性模型即可高效求解最优配比，在 1B OLMo2（288 细粒度领域平均准确率提升 11%）与 4B Qwen3.5（MBPP 相对提升 46.1%、GSM8K 相对提升 14.4%）上全面超越 RegMix 与 Olmix。

## 研究背景与动机
大语言模型的下游能力高度依赖预训练语料中各领域数据的混合比例。当前主流的回归式数据配比方法（如 RegMix、Olmix）通常分为两步：先在随机采样的配比上训练一批小规模代理模型，再拟合一个回归代理模型（如 LightGBM 或指数混合律）来预测配比对应的验证损失，并在满足单域重复上限的截断单纯形上寻找最优配比。这类方法在领域数较少时效果显著，但代理配比究竟该从什么分布采样一直缺乏理论指导——现有工作普遍沿用基于先验比例退火的 Dirichlet 采样，却忽视了采样设计矩阵直接决定了有限代理预算下各领域效应的可辨识度。

当领域划分细化到数百个（例如 288 个主题-体裁组合）时，Dirichlet 采样的缺陷彻底暴露。为避免小领域在目标规模下过度重复，每个领域都存在比例上限约束；一旦领域数增多，小集中度参数产生的稀疏 Dirichlet 样本几乎全部触碰上限而被拒绝，默认超参（如 $\gamma \in [0.1, 10]$）甚至无法收敛。被迫调大集中度后，采样点又全部挤在先验配比附近，导致不同代理模型之间的验证指标变化极小、设计矩阵严重病态，无论换成梯度提升树还是指数律都难以拟合，且每个新语料或新划分都得重新手工调参。

本文跳出“换更复杂非线性代理模型”的惯性思路，转而将回归式数据配比与数据归因（尤其是线性 Datamodel）联系起来：领域配比本质上是以领域为粒度的归因估计，其误差瓶颈不在回归模型本身，而在实验设计矩阵的信息量。**核心 idea：借用经典最优实验设计思想，直接在截断单纯形的顶点上做无超参的配对采样以解耦各领域效应，使简单的最小二乘线性模型足以精准估计领域归因，并由此无需候选搜索即可直接构造最优数据配比。**

## 方法详解

### 整体框架
给定划分为 $d$ 个领域、具有自然先验比例 $\boldsymbol{\pi}_{\text{prior}}$ 与单域上限 $u_k = \min(1, \kappa (\boldsymbol{\pi}_{\text{prior}})_k)$ 的预训练语料，LinMix 首先在截断单纯形 $\mathcal{P}_{\text{cap}}$ 的顶点上生成 $m$ 组配对代理配比，组成设计矩阵 $\boldsymbol{\Pi} \in \mathbb{R}^{m \times d}$。随后在每组配比上训练小规模代理模型并在目标基准训练集上测得 bits-per-byte（BPB），用普通最小二乘拟合线性归因系数 $\hat{\boldsymbol{\beta}}$，最后在等弹性效用目标下直接求得目标模型的数据配比 $\hat{\boldsymbol{\pi}}_{\text{target}}$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练语料与上限约束<br/>d 个领域与截断单纯形 P_cap"] --> B["配对顶点采样<br/>随机排列与反序贪心填满上限"]
    B --> C["训练 m 个小代理模型<br/>在目标基准训练集测 BPB"]
    C --> D["线性领域归因<br/>最小二乘拟合零均值归因系数"]
    D --> E["等弹性效用优化<br/>线性贪心填满或闭式注水分配"]
    E --> F["目标数据配比 π_target<br/>用于大规模目标模型预训练"]
```

### 关键设计

**1. 配对顶点采样：用无超参的截断单纯形顶点解耦领域效应**

Dirichlet 采样在高维领域空间中面临两难：小集中度因违反单域上限 $u_k$ 而被大量拒绝，大集中度则使所有代理配比聚集在先验附近，令估计方差被严重放大。LinMix 基于 D-最优实验设计原则，彻底抛弃 Dirichlet 分布及其温度、集中度超参，改为直接在截断单纯形 $\mathcal{P}_{\text{cap}}$ 的顶点上采样。具体而言，对第 $i$ 次代理运行，随机抽取一个领域排列 $\sigma_i$，按该顺序逐一将每个领域填满至其上限，直到总预算 1 耗尽：

$$\pi_{i,\sigma_i(k)} = \min\!\Big(u_{\sigma_i(k)},\; 1 - \sum_{\ell < k} \pi_{i,\sigma_i(\ell)}\Big), \quad k = 1,\ldots,d$$

由此得到的每个顶点配比至多只有一个严格处于内部的分量，其余领域非满即零，因此在期望意义下近似正交。为进一步增大信息矩阵行列式 $\det(\boldsymbol{\Pi}^\top \boldsymbol{\Pi})$ 并改善条件数，LinMix 借鉴对偶变量思想将代理运行成对组织：第 $2i$ 次运行直接复用第 $2i-1$ 次排列的逆序 $\sigma_{2i}(k) = \sigma_{2i-1}(d-k+1)$，让前一次未被选中的领域在下一次优先填满。实践中算法会预先抽取 $10^4$ 个候选设计矩阵并保留条件数最优的一组。理论分析（Theorem 1 与 Theorem 2）表明，在等上限假设下，顶点采样在期望上同时达到 A-、D-、E-最优，而 Dirichlet 采样在退火后仍会因集中度过大（欠分散）和长尾领域样本稀缺（尾部饥饿）将归因估计误差放大数倍乃至数十倍。

**2. 线性领域归因：以最小二乘系数直接刻画领域边际贡献**

既有方法之所以依赖 LightGBM 或指数混合律，是因为病态的 Dirichlet 设计无法支撑线性回归；然而复杂非线性代理模型既丧失可解释性，在 288 领域下也无法挽回拟合崩溃。LinMix 直接对代理观测结果 $\boldsymbol{y}$（对 BPB 这类越小越好的指标先取负号）拟合线性模型 $f_{\boldsymbol{\beta}}(\boldsymbol{\pi}) = \boldsymbol{\beta}^\top \boldsymbol{\pi}$，通过闭式最小二乘得到归因估计 $\hat{\boldsymbol{\beta}} = (\boldsymbol{\Pi}^\top \boldsymbol{\Pi})^{-1}\boldsymbol{\Pi}^\top \boldsymbol{y}$，并将其中心化为零均值，使 $\hat{\beta}_k > 0$ 直观对应高于平均价值的领域。

作者从线性 Datamodel 出发证明（Proposition 2），当代理模型在各领域内均匀无放回抽样时，代理结果的期望严格是领域配比的线性函数，其真实系数恰好是该领域内样本级归因分数的预算缩放均值。换言之，领域归因是样本级数据归因与单一混合语料之间的连续插值。实验同样印证了这一结论：一旦换用顶点采样，简单线性模型在交叉验证中的 Spearman 相关系数与决定系数 $R^2$ 就已追平甚至超过 LightGBM 与指数模型，且在 30M 代理上拟合的线性排序能够以 $\rho \ge 0.95$ 直接迁移到 60M 和 100M 代理。

**3. 等弹性效用优化：从无搜索贪心填充到闭式注水分配**

非线性代理模型在选配比时通常需要在大量候选点上做近似搜索并取 Top-$K$ 平均，而纯线性目标在领域数较少（如 24 领域）时又容易把全部预算集中在少数几个顶格领域，导致训练分布过窄。LinMix 将目标配比选择统一表述为截断单纯形上的等弹性（isoelastic）效用最大化问题，由曲率参数 $r \in [0, 1]$ 控制边际收益递减程度：

$$\hat{\boldsymbol{\pi}}_{\text{target}} \in \arg\max_{\boldsymbol{\pi} \in \mathcal{P}_{\text{cap}}} \sum_{k=1}^{d} \hat{\beta}_k \frac{\pi_k^{1-r} - 1}{1-r}$$

当 $r \to 0$ 时，目标退化为线性规划 $\arg\max_{\boldsymbol{\pi} \in \mathcal{P}_{\text{cap}}} \langle \hat{\boldsymbol{\beta}}, \boldsymbol{\pi} \rangle$，无需任何搜索，只需按 $\hat{\beta}_k$ 从大到小贪心填满各领域上限即可求得精确解；并且该最优解本身仍是 $\mathcal{P}_{\text{cap}}$ 的顶点，与训练代理时采样的顶点几何一致，避免了 Dirichlet 采样在先验团簇之外外推的风险。当领域较粗、需要适度分散预算时，取 $r \in (0, 1]$（如 $r=0.5$ 对应 $\sqrt{\pi}$、$r=1$ 对应 $\ln \pi$），Proposition 1 证明最优配比的非零支撑集严格等于所有正归因领域集合 $\mathcal{A} = \{k : \hat{\beta}_k > 0\}$，绝不引入负归因领域；其 KKT 条件给出闭式截断注水分配 $\pi_k^\star = \min(u_k, (\hat{\beta}_k / \omega)^{1/r})$，仅需一维求解拉格朗日乘子 $\omega > 0$ 使权重和为 1。

### 损失函数 / 训练策略
实验覆盖两套预训练语料与两类模型架构，所有模型均超过 $20\times$ Chinchilla token-参数比训练以避免欠训练，统一采用 GPT-NeoX-20B 分词器（词表 50,277，序列长度 2048）与 AdamW 优化器（$\beta_1=0.9$，权重衰减 $0.1$，峰值学习率按参数量立方根倒数缩放，10% 线性预热 + 余弦衰减至 10% + 末尾 10% 线性归零）。单域重复上限统一设为 $\kappa \approx n / b_{\text{target}}$ 以保证目标规模下不重复采样：

- **1B OLMo2 实验（WebOrganizer 195B token 语料）**：24 领域（主题）使用 $512 \times 30\text{M}$ 代理模型（各 1B token，$\kappa=5.98$）；288 领域（取 $24 \times 24$ 主题-体裁对中较大的前一半，覆盖 94% 语料）使用 $1024 \times 60\text{M}$ 代理模型（各 2B token，$\kappa=5.63$）；目标模型均为 1.41B OLMo2，训练 32B token。表 1 中 LinMix 仅在 24 领域的 HellaSwag 使用 $\ln \pi$（$r=1$）、CPile 使用 $\sqrt{\pi}$（$r=0.5$），其余所有配置均直接采用默认线性目标 $\pi$（$r=0$）。
- **4B Qwen3.5 实验（416B token 扩展语料）**：在 24 个 WebOrganizer 主题基础上加入 168B Stack-Edu（15 种编程语言）与 53B Nemotron-CC-Math，共 40 个领域；使用 $512 \times 100\text{M}$ 混合注意力 Qwen3.5 代理模型（各 3.2B token，$\kappa=3.40$），目标模型为 3.70B Qwen3.5（训练 80B token），另在同批代理上训练 1.33B Qwen3.5（32B token）评测 Common Pile 验证损失。

## 实验关键数据

### 主实验

**表 1：1B OLMo2（32B token，23 次目标预训练）在 24 领域与 288 领域上的留出集表现**（相对提升均以最佳基线为参照）

| 规模与基准 | 指标 | Prior | RegMix | Olmix | LinMix | 相对最佳基线提升 |
|---|---|---|---|---|---|---|
| 24 领域 · ARC | Acc↑ | .437 | .496 | .486 | **.510** | +2.8% |
| 24 领域 · HellaSwag | Acc↑ | .543 | .563 | .550 | **.568** | +0.9% |
| 24 领域 · CPile | BPB↓ | .888 | **.842** | .860 | .847 | -0.6% |
| 288 领域 · ARC | Acc↑ / BPB↓ | .436 / .870 | .449 / .850 | .435 / .872 | **.511 / .757** | +13.8% / +10.9% |
| 288 领域 · HellaSwag | Acc↑ / BPB↓ | .541 / .788 | .547 / .784 | .550 / .783 | **.615 / .758** | +11.8% / +3.2% |
| 288 领域 · HS + PIQA | Acc↑ / BPB↓ | .634 / .902 | .638 / .896 | .641 / .892 | **.690 / .855** | +7.6% / +4.1% |
| 288 领域 · CPile | BPB↓ | .890 | .878 | .850 | **.834** | +1.9% |

**表 2：4B Qwen3.5（80B token，40 领域）在语言、代码与数学基准及其留出迁移基准上的表现**（CPile 为 1B Qwen3.5 32B token）

| 优化目标 → 评测基准 | 指标 | Prior | RegMix | Olmix | LinMix | 相对最佳基线提升 |
|---|---|---|---|---|---|---|
| HellaSwag → HellaSwag | Acc↑ | .632 | .659 | .667 | **.696** | +4.4% |
| HellaSwag → PIQA（迁移） | Acc↑ | .764 | .775 | **.783** | .782 | -0.1% |
| MBPP → MBPP | P@1↑ | .304 | .304 | .302 | **.444** | +46.1% |
| MBPP → HumanEval（迁移） | P@1↑ | .213 | .213 | .244 | **.280** | +15.0% |
| GSM8K → GSM8K | EM↑ | .214 | .135 | .294 | **.337** | +14.4% |
| GSM8K → MATH（迁移） | EM↑ | .162 | .124 | .202 | **.266** | +31.6% |
| CPile → CPile（1B） | BPB↓ | .814 | .808 | .801 | **.797** | +0.5% |

### 消融实验

**表 3：采样器、系数标准误缩放与等弹性效用曲率 $r$ 消融（1B OLMo2，HellaSwag 留出集）**

| 消融维度 | 配置 | Acc↑ | BPB↓ | 说明 |
|---|---|---|---|---|
| 采样与缩放（288 领域） | Dirichlet + $\hat{\beta}$ | .597 | .764 | 经条件数调优的 Dirichlet（$\gamma \in [40,4000]$） |
| 采样与缩放（288 领域） | Dirichlet + $\hat{\beta}/\mathrm{SE}$ | .602 | .761 | 除以标准误小幅提升（+0.5 pt） |
| 采样与缩放（288 领域） | Vertex + $\hat{\beta}$ | .615 | **.758** | LinMix 默认线性归因，显著优于 Dirichlet |
| 采样与缩放（288 领域） | Vertex + $\hat{\beta}/\mathrm{SE}$ | **.617** | .759 | 折扣高方差领域带来微弱增益（+0.2 pt） |
| 效用曲率（24 领域） | $\pi$（$r=0$） | .543 | .795 | 仅填满 4 个粗领域，对 32B 预算过窄 |
| 效用曲率（24 领域） | $\sqrt{\pi}$（$r=0.5$） | .565 | **.782** | 扩展至全部正归因领域后显著回升 |
| 效用曲率（24 领域） | $\ln \pi$（$r=1$） | **.568** | .785 | 在 24 领域 HellaSwag 上准确率最高 |
| 效用曲率（288 领域） | $\pi$（$r=0$） | **.615** | **.758** | 细粒度下默认线性贪心填充已是最优 |
| 效用曲率（288 领域） | $\sqrt{\pi}$（$r=0.5$） | .611 | .758 | 细粒度下分散权重反而轻微掉点 |
| 效用曲率（288 领域） | $\ln \pi$（$r=1$） | .610 | .759 | 同上，印证细粒度无需额外曲率调节 |

### 关键发现
- **高维领域数彻底放大采样设计差距**：在 24 领域下两种采样器都能良好拟合，但在 288 领域下，即便按条件数调优了 Dirichlet 集中度（$\gamma \in [40, 4000]$），LightGBM 与指数律的 10 折交叉验证 Spearman 相关系数仍不超过 $\rho \le 0.39$，原因在于近先验 Dirichlet 样本令 HellaSwag BPB 的变化幅度比顶点采样小 5 倍，缺乏回归信号；而顶点采样仅用一半代理预算就超越完整 Dirichlet 集群，最终在 288 领域三项基准上相对最佳非线性基线取得平均 11% 的准确率提升。
- **线性归因的跨尺度迁移仅在顶点采样下成立**：在 288 领域上用 30M 代理拟合的线性归因去预测 60M 和 100M 代理的 HellaSwag BPB 排序，顶点采样达到 $\rho \ge 0.95$，而 Dirichlet 采样只有 $\rho \le 0.42$，说明良好实验设计是小模型指导大模型的前提。
- **粗粒度需防支撑过窄，细粒度默认线性即可**：24 领域下线性目标（$r=0$）只选出 4 个顶格领域，HellaSwag 准确率掉到 .543，改为 $\ln \pi$ 后在正归因支撑集内平滑分配预算即升至 .568；但到 288 领域时，单域上限本身已足够细，默认无超参的 $r=0$ 反而取得最高分 .615。
- **对特定能力的目标区分度显著强于基线**：在 4B Qwen3.5 实验中，RegMix 对 HellaSwag、MBPP、GSM8K 给出的配比高度雷同（甚至在 GSM8K 上低于先验），而 LinMix 清晰地为语言建模降权代码/数学、为代码任务大幅上调编程语言与软件域、为数学任务上调数学与科学域，并成功迁移到未参与优化的 HumanEval（+15.0%）与 MATH（+31.6%）。

## 亮点与洞察
- **把“选什么回归模型”转化为“怎么设计采样矩阵”**：此前数据配比工作不断在代理模型形式上做文章（GBDT、指数律、缩放律），本文从最优实验设计出发指出真正瓶颈是设计矩阵 $\boldsymbol{\Pi}$ 的信息量与条件数。这一视角转换让最简单的线性回归在 288 领域下反超复杂非线性基线，堪称整篇论文最核心的“啊哈”时刻。
- **用线性 Datamodel 统一数据配比与数据归因**：论文证明领域配比就是把样本级 Datamodel 聚合到领域粒度，且等上限顶点采样对非线性目标对应的正是固定规模加权 Banzhaf 值的类似物。这不仅为线性回归提供了第一性原理依据，还直接产出了可解释的领域正负贡献度，便于人工审计语料质量。
- **顶点采样与顶点最优化的几何闭环**：因为线性目标在截断单纯形上的最优解必然落在顶点，而 LinMix 的代理采样本身就在顶点上，最优配比的预测属于几何内插而非外推。相比之下，Dirichlet 采样点挤在先验附近却要在边界附近找最优解，天然面临严重外推误差。
- **可迁移的配对随机排列顶点采样**：任何在带上限概率单纯形上做高维配比实验的场景（如多任务 SFT 混合、多模态 mid-training、多源数据质量权重搜索、检索器多路召回加权）都可以直接复用“随机排列贪心填满 + 逆序配对 + 多组候选取最小条件数”这一无超参设计，省去昂贵的采样分布调参。

## 局限与展望
- **代理集群的一次性训练成本**：作者坦言与所有回归式方法一样，训练数百至上千个小代理仍需可观算力（本文全部实验约 34k GPU-hours，含探索约 51k），尽管相对超大目标模型（如 4B/120B token 时 512×30M 代理仅占约 4% 成本）占比会迅速摊薄，但在中小预算下仍偏重。
- **理论最优性与目标单次运行限制**：Theorem 2 的最优性证明假设各领域上限相等（均匀先验），非均匀先验与不等上限情形尚未给出闭式证明，且理论界约束的是归因系数 $\hat{\boldsymbol{\beta}}$ 的估计误差而非最终目标模型的下游预测误差；此外受限于算力，每个目标模型仅跑了单次随机种子。
- **曲率 $r$ 仍依赖任务与粒度判断**：虽然采样与拟合阶段完全无超参，但 24 领域 HellaSwag 与 CPile 实验仍需根据领域粒度人为选择 $r \in \{0, 0.5, 1\}$ 来防止支撑集过窄；若能依据目标预算、领域数与上限分布自动确定 $r$（或将顶点采样与非线性代理 / 贝叶斯自适应采样结合），实用性会进一步提升。

## 相关工作与启发
- **vs RegMix (Liu et al., 2025)**：RegMix 用退火 Dirichlet 采样训练代理、拟合 LightGBM 并在大量 Dirichlet 候选上取 Top-$K$ 平均；LinMix 改用无超参配对顶点采样与普通最小二乘线性归因，无需候选搜索且具备可解释性，在 288 领域和 4B 代码/数学任务上大幅领先，仅在 24 领域 CPile BPB 上略逊 0.6%。
- **vs Olmix (Chen et al., 2026) / Data Mixing Laws (Ye et al., 2025)**：Olmix 同样采用 Dirichlet 采样，但用凸指数混合律替代 GBDT 以实现截断单纯形上的精确求解；LinMix 指出即使代理模型可精确求解，Dirichlet 采样本身在百级领域下仍会因欠分散导致回归失败，换用顶点采样后甚至不需要指数非线性即可在所有 288 领域和 4B 任务上胜出。
- **vs Datamodels (Ilyas et al., 2022) / DsDm (Engstrom et al., 2024)**：Datamodels 与 DsDm 在单样本粒度估计训练数据对模型输出的线性影响，通常依赖 TRAK 等梯度近似以应对百万级样本；LinMix 将这一框架提升到领域粒度，直接通过代理集群与最优实验设计精确估计领域归因并在上限约束下分配预训练 token 预算。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将数据配比从“挑代理模型”重塑为“最优实验设计下的线性领域归因”，视角简洁且切中要害。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 24/40/288 三种粒度与 1B OLMo2、4B Qwen3.5 两套架构及代码/数学迁移基准，唯目标模型为单次运行且 24 领域对 $r$ 有针对性选择。
- 写作质量: ⭐⭐⭐⭐⭐ 动机、算法、实验与定理环环相扣，从现象到证明的对应关系极清晰。
- 价值: ⭐⭐⭐⭐⭐ 无超参、易实现、可解释且在高维细粒度领域优势巨大，对大规模预训练数据配比有直接工程与理论指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Enhancing Training Data Attribution with Representational Optimization](../../NeurIPS2025/llm_pretraining/enhancing_training_data_attribution_with_representational_optimization.md)
- [\[ICML 2026\] Explaining Data Mixing Scaling Laws](../../ICML2026/llm_pretraining/explaining_data_mixing_scaling_laws.md)
- [\[NeurIPS 2025\] Final-Model-Only Data Attribution with a Unifying View of Gradient-Based Methods](../../NeurIPS2025/llm_pretraining/final-model-only_data_attribution_with_a_unifying_view_of_gradient-based_methods.md)
- [\[ICML 2025\] Chameleon: A Flexible Data-mixing Framework for Language Model Pretraining and Finetuning](../../ICML2025/llm_pretraining/chameleon_a_flexible_data-mixing_framework_for_language_model_pretraining_and_fi.md)
- [\[ACL 2026\] Data Mixing Agent: Learning to Re-weight Domains for Continual Pre-training](../../ACL2026/llm_pretraining/data_mixing_agent_learning_to_re-weight_domains_for_continual_pre-training.md)

</div>

<!-- RELATED:END -->
