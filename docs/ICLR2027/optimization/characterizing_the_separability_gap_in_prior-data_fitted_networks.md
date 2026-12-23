---
title: >-
  [论文解读] Characterizing the Separability Gap in Prior-Data Fitted Networks
description: >-
  [ICLR 2027][优化/理论][先验数据拟合网络] 本文揭示了主流先验数据拟合网络（PFN）在非可分先验下实际逼近的是「查询更新后验预测分布」而非文献默认假设的「上下文更新后验预测分布」，从理论与实证两方面刻画了由此产生的有限样本预测差距与失配最优性差距，并提出显式利用无标注上下文的 SemiTabICL 在半监督表格分类上显著超越监督基线。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "先验数据拟合网络"
  - "可分性差距"
  - "非可分先验"
  - "半监督上下文学习"
  - "贝叶斯后验预测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/characterizing_the_separability_gap_in_prior-data_fitted_networks/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/characterizing_the_separability_gap_in_prior-data_fitted_networks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Characterizing the Separability Gap in Prior-Data Fitted Networks

**会议**: ICLR 2027  
**arXiv**: [2610.14989](https://arxiv.org/abs/2610.14989)  
**OpenReview**: [https://openreview.net/forum?id=m51bD7lgjx](https://openreview.net/forum?id=m51bD7lgjx)  
**领域**: 优化/理论  
**关键词**: 先验数据拟合网络, 可分性差距, 非可分先验, 半监督上下文学习, 贝叶斯后验预测  
**网页版**: [https://papernotes.org/ICLR2027/optimization/characterizing_the_separability_gap_in_prior-data_fitted_networks/](https://papernotes.org/ICLR2027/optimization/characterizing_the_separability_gap_in_prior-data_fitted_networks/)  

## 一句话总结
本文揭示了主流先验数据拟合网络（PFN）在非可分先验下实际逼近的是「查询更新后验预测分布」而非文献默认假设的「上下文更新后验预测分布」，从理论与实证两方面刻画了由此产生的有限样本预测差距与失配最优性差距，并提出显式利用无标注上下文的 SemiTabICL 在半监督表格分类上显著超越监督基线。

## 研究背景与动机
以 TabPFN 和 TabICL 为代表的表格基础模型本质上是先验数据拟合网络（Prior-Data Fitted Networks, PFNs）：通过在模拟任务先验（典型如结构因果模型 SCM）生成的数据集上进行交叉熵预训练，Transformer 能够在单次前向传播中近似贝叶斯后验预测分布（PPD）。然而，现有 PFN 理论（如 Nagler, 2023）普遍默认预训练的目标是仅依据已标注上下文更新任务后验的「上下文更新预测分布」$\bar{\pi}(y\mid \bm{x}, d_n)$，却忽视了这一等价关系成立的前提——任务先验必须满足可分性（separability），即特征边际分布 $p_X$ 与条件标签机制 $p_{Y\mid X}$ 在先验下相互独立。

这一隐含假设与主流 PFN 的实际构造存在根本冲突。在实际使用的 SCM 先验中，特征和标签由同一随机图与节点函数联合生成；更进一步，TabPFN、TabICL、Mitra 等生产级模型还会混合多种数据生成机制。只要特征分布与标签机制在先验下存在耦合，交叉熵预训练的真实贝叶斯最优目标就不再是 $\bar{\pi}$，而是同时利用已标注上下文和无标注查询特征 $\bm{x}$ 来更新任务后验的「查询更新预测分布」$\pi(y\mid \bm{x}, d_n)$。如果继续沿用可分先验的直觉去评估、解释或部署 PFN，就会在可解释性归因、贝叶斯优化代理建模、摊销误差（amortization gap）度量以及鞅检验（martingale checks）中引入系统性偏差。

本文从「预训练到底在逼近哪一个预测分布」这一前置理论问题切入，将特征分布与标签机制的先验耦合统称为可分性差距（separability gap）的根源，同时指出这种耦合既是风险也是机遇——它天然赋予了 PFN 从无标注特征中学习的能力。**核心 idea：严格区分并刻画非可分先验下的有限样本预测差距与模型失配最优性差距，系统分析其对下游评估与诊断的影响，并将查询级隐式半监督机制扩展为显式接收无标注上下文池的 SemiTabICL。**

## 方法详解

### 整体框架
本文的研究框架包含一条从理论刻画到下游诊断、再到架构扩展的完整主线。给定任务先验 $\Pi$（定义在联合分布 $p = p_{Y\mid X} p_X$ 上）、已标注上下文 $d_n = \{(y_i, \bm{x}_i)\}_{i=1}^n$ 以及查询特征 $\bm{x}$，论文首先证明常见 SCM 先验与混合先验普遍违反可分性，从而导致预训练目标 $\pi$ 与文献假设目标 $\bar{\pi}$ 分离；接着在有限样本、渐近收敛和模型失配三个层次定量刻画这一「可分性差距」；随后将该理论映射到可解释性、贝叶斯优化、摊销误差估计、鞅检验与评测协议五大下游场景；最后顺着「无标注特征可更新任务后验」的推论，在 TabICL 架构中显式引入无标注上下文行 $\bm{v}$，构建半监督表格模型 SemiTabICL。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["任务先验 Π 与数据<br/>(上下文 d_n + 查询 x)"] --> B["非可分先验判定<br/>SCM 与混合先验耦合 p_X 和 p_{Y|X}"]
    B --> C["有限样本预测差距与渐近收敛<br/>协方差修正项 Δ_π 及其收敛边界"]
    C --> D["失配下的最优性差距<br/>联合 KL 权衡牺牲条件标签拟合"]
    D -->|风险与诊断| E["下游后果与评测规范<br/>可解释性 / BO / 摊销误差 / 鞅检验"]
    D -->|正向利用| F["SemiTabICL 半监督扩展<br/>显式拼接无标注上下文池 v"]
```

### 关键设计

**1. 非可分先验判定：证明 SCM 与多机制混合先验普遍不满足可分性**

现有 PFN 文献通常假设先验可分解为特征先验与条件标签先验的乘积 $\Pi = \Pi_X \otimes \Pi_{Y\mid X}$，此时查询特征的似然 $p_X(\bm{x})$ 在对 $p_X$ 边缘化时会完全消去，从而使查询更新预测 $\pi(y\mid \bm{x}, d_n)$ 退化为上下文更新预测 $\bar{\pi}(y\mid \bm{x}, d_n)$。然而作者证明，即便在最简单的线性高斯 SCM（随机 DAG 矩阵与随机标签节点）中，特征协方差行列式与标签条件方差的乘积被噪声行列式锁定，只要标签条件方差在先验下非常数，特征分布与标签机制就必然相关，可分性即告失效。

更具普遍意义的是关于混合先验的充要条件（Proposition 1）：当先验是两个可分机制的凸组合 $\Pi = (1-\lambda)\Pi_{X,0}\otimes\Pi_{Y\mid X,0} + \lambda\Pi_{X,1}\otimes\Pi_{Y\mid X,1}$ 时，混合先验可分当且仅当两个机制共享完全相同的特征先验（$\Pi_{X,0}=\Pi_{X,1}$）或完全相同的条件标签先验（$\Pi_{Y\mid X,0}=\Pi_{Y\mid X,1}$）。这意味着 TabPFN（SCM + BNN）、TabICL（70% 神经 SCM + 30% 树 SCM）、Mitra 及 TabICLv2 等几乎所有生产级 PFN 先验，无论单个子机制内部是否可分，其整体先验均必然是非可分的。

**2. 有限样本预测差距与渐近收敛：用后验协方差精确刻画 $\pi$ 与 $\bar{\pi}$ 之差**

为回答非可分先验在有限上下文下究竟会造成多大偏差，作者将上下文后验记为 $\Pi_n = \Pi(\cdot\mid d_n)$，将查询特征在上下文后验下的预测密度记为 $m(\bm{x}\mid d_n) = \mathbb{E}_{\Pi_n}[p_X(\bm{x})]$，推导出两种预测分布之间的精确恒等式（Corollary 1）：

$$\Delta_\pi(y\mid \bm{x}, d_n) := \pi(y\mid \bm{x}, d_n) - \bar{\pi}(y\mid \bm{x}, d_n) = \frac{\operatorname{Cov}_{\Pi_n}\bigl(p(y\mid \bm{x}),\, p_X(\bm{x})\bigr)}{m(\bm{x}\mid d_n)}$$

该公式清晰揭示了查询特征起作用的机制：观测到 $\bm{x}$ 会按 $p_X(\bm{x})$ 重新加权任务后验，当那些更可能生成 $\bm{x}$ 的候选任务同时更倾向于在 $\bm{x}$ 处预测标签 $y$ 时，协方差为正，$\pi$ 就会给出高于 $\bar{\pi}$ 的概率（例如反因果高斯聚类中，仅观测到类别 0 样本时，远离类 0 中心的查询点本身就暗示了类 1 中心的位置）。作者进一步证明（Proposition 2），只要联合任务后验 $\Pi_n$ 在 Hellinger 距离下向某个极限联合分布 $p^*$ 集中，那么 $\pi$ 与 $\bar{\pi}$ 在 $p_X^*$ 上的积分总变差距离都受限于 $2\delta_n$（二者之差不超过 $4\delta_n$），因此随着上下文规模 $n$ 增大，有限样本预测差距会对典型查询趋近于零。

**3. 失配下的最优性差距：揭示样本充足时仍可能牺牲标签拟合以换取特征拟合**

尽管 $\pi$ 与 $\bar{\pi}$ 在后验集中时会收敛到同一个极限 $p^*_{Y\mid X}$，作者指出这并不意味着非可分先验在大样本下就安全了。当真实数据分布 $p_0$ 落在先验支撑集之外（模型失配）时，后验会向支撑集内最小化联合 KL 散度的分布 $p^*$ 集中，而联合 KL 散度可分解为特征项与条件标签项之和：

$$D_{\mathrm{KL}}(p_0 \,\|\, p) = D_{\mathrm{KL}}(p_{0,X} \,\|\, p_X) + D_{\mathrm{KL}}^{Y\mid X}(p_0 \,\|\, p)$$

在可分先验下，特征支撑与标签支撑呈笛卡尔积结构，联合 KL 最优解必然同时达到支撑集内最优的条件标签拟合（Proposition 3(i)）。但在非可分先验下，这种耦合迫使后验在特征拟合与标签拟合之间妥协：即便先验支撑中同时包含真实的特征分布和真实的标签分布（只是没有将二者配对），极限模型仍可能为了显著降低特征 KL 散度而选择条件标签预测极差的任务，导致最优性差距可以任意大（Proposition 3(ii)）。这与生成式分类器在失配下劣于判别式分类器的经典现象一脉相承。

**4. 下游后果诊断与 SemiTabICL 半监督扩展：规避评估陷阱并显式释放无标注数据红利**

基于上述理论，作者系统剖析了非可分先验在五个实践环节的连锁反应：在可解释性（PD、ICE、条件/边际 SHAP）中，变动查询特征 $\bm{x}$ 会同时改变任务后验，使仅用于识别任务而与条件标签无关的特征也获得显著归因；在贝叶斯优化（BO）中，候选点与历史点由采集函数主动选择而非从 $p_X$ 独立采样，非可分 PFN 将其误当任务特征证据，导致 $\pi \neq \pi_{\mathrm{BO}}$；在摊销误差评估中，若用未按 $p_X(\bm{x})$ 加权的上下文 MCMC 样本近似 $\bar{\pi}$ 作为参考，会将真实近似误差与 $\Delta_\pi$ 混为一谈；在鞅检验（martingale checks）中，向序列追加外部指定特征并按预测分布采标签时，即使零近似误差的精确贝叶斯预测器 $\pi$ 也会发生系统性漂移；在评测协议上，一旦允许无标注行进入上下文或共享预处理，就必须严格界定归纳式（inductive）与直推式（transductive）边界。

反过来，既然预训练目标本身（Corollary A.1）就等价于把额外无标注特征行 $\bm{v} = (\bm{v}_1,\dots,\bm{v}_k)$ 的似然 $\prod_{j=1}^k p_X(\bm{v}_j)$ 纳入任务后验，作者提出 SemiTabICL 将其显式化。具体做法是在 TabICL 的三阶段架构（列嵌入、行交互、上下文 Transformer）中，将输入序列排布为 $[\,d_n \mid \bm{v} \mid \text{queries}\,]$，让列嵌入的诱导点注意力与上下文 Transformer 的注意力上下文同时覆盖前 $n+k$ 行（已标注行与无标注行相互关注，查询同时关注两者），并为所有无标注行引入一个共享的可学习嵌入向量替代标签嵌入，从而在不改动底层架构的前提下端到端学会利用无标注联合特征结构。

### 损失函数 / 训练策略
论文包含两套从头预训练实验。第一套在可控的「有序聚类先验」（ordered-cluster prior，36 对离散高斯类中心，$a < b \in \{-4,\dots,4\}$，标准差 0.5）上训练 2.6M 与 8.1M 参数的 TabICL，用于精确对比 $\pi$ 与 $\bar{\pi}$：采用 Muon 优化器、标准查询行交叉熵损失、学习率 $8\times 10^{-4}$、带重启的余弦退火与 2% 预热、梯度裁剪 10、批大小 64 个数据集，共训练 50,000 步；同时构造「解耦查询」（decoupled）对照组，其查询标签从上下文后验 $\Pi(\cdot\mid d_n)$ 重采样的新任务生成，使贝叶斯最优目标严格变为 $\bar{\pi}$。

第二套用于评估真实表格场景下的 SemiTabICL（8.5M 参数，列嵌入 2 层/128 维/128 诱导点、行交互 2 层/3 CLS token、上下文 Transformer 6 层/384 维/8 头）：在 TabICLv2 的原始图 SCM 先验（2–32 节点 DAG，1–100 特征，最多 10 类）上预训练，每个合成数据集的标注行数 $n\in[4,100]$（占序列长度 30%），额外采样 $k=\mathrm{round}(rn)$ 条无标注行（$r\in[1,9]$ 对数均匀采样，中位数 $n=20, k=59, m=47$）。损失仅在查询行上计算交叉熵，使用 bfloat16 精度、批大小 64、1% 预热训练 30,000 步，在 4 张 NVIDIA H200 GPU 上约 2 小时完成；监督基线 TabICL 采用完全相同的 $(n, m)$ 分布但不提供无标注池。

## 实验关键数据

### 主实验
在真实表格半监督分类评测中，作者将 TALENT 的 150 个分类数据集（特征 $\le 100$、类别 $\le 10$）构建为 semi-TALENT（标注量 $n\in\{16,32,64,96\}$，无标注倍数 $r\in\{2,4,8,10\}$，5 次重复），并在 Guo et al. (2010) 的 23 个 UCI 数据集（semi-UCI，10% 标注 + 90% 无标注，10 次 4 折交叉验证）上对比 SemiTabICL、监督基线 TabICL、列独立打乱的无标注池（shuffled）、自训练（ST，置信度阈值 0.75）以及使用真实标签的 Oracle。所有方法均采用 8 成员集成，且预处理仅在标注行上拟合。

| 对比配置 | semi-TALENT $\Delta$acc (pp) | semi-TALENT 胜率 / $p$ 值 | semi-TALENT $\Delta$NLL (nats) | semi-UCI $\Delta$acc (pp) | semi-UCI $\Delta$NLL (nats) |
|---|---|---|---|---|---|
| SemiTabICL vs. TabICL | +0.63 | 81% / $5\times 10^{-16}$ | +0.015 | +0.48 | +0.014 |
| SemiTabICL vs. shuffled | +0.66 | 67% / $1\times 10^{-10}$ | +0.017 | +0.47 | +0.017 |
| Shuffled vs. TabICL | -0.03 | 59% / 0.56 | -0.001 | +0.01 | -0.003 |
| TabICL ST vs. TabICL | -0.33 | 41% / $3\times 10^{-4}$ | -0.440 | -0.53 | -0.393 |
| GBDT ST vs. GBDT | +0.45 | 77% / $3\times 10^{-14}$ | -0.577 | +0.46 | -0.452 |
| Oracle vs. TabICL | +5.18 | 100% / $2\times 10^{-26}$ | +0.125 | +5.33 | +0.120 |

在 semi-TALENT 全部数据集平均上，监督基线 TabICL 准确率为 72.6%，SemiTabICL 提升至 73.3%（跨 $(n, r)$ 网格稳定提升 +0.4 至 +1.1 个百分点），Oracle 上界为 77.9%。

在可控的有序聚类先验（$n=2$）上，作者验证了标准预训练确实恢复 $\pi$ 而非 $\bar{\pi}$，以及显式引入无标注行后的贝叶斯最优损失降幅与网络逼近精度：

| 实验设定（有序聚类先验，$n=2$） | 核心观测指标 | 结果数值 | 说明 |
|---|---|---|---|
| 标准预训练 vs. $\bar{\pi}$ 误用参考 | 摊销误差高估倍数 | ~95$\times$ | 标准预训练贴合 $\pi$，误用 $\bar{\pi}$ 评估会严重夸大误差 |
| 无标注行 $k=1 / 8 / 32$ 理论收益 | 贝叶斯最优损失降幅 | 11% / 34% / 38% | Corollary A.1 精确枚举的理论下界降幅 |
| In-Context 访问无标注行（$k\ge 8, n\le 4$） | 相对收益的 KL 偏差 | < 2% | 几乎完全兑现无标注数据带来的贝叶斯收益 |
| 列嵌入访问无标注行（`embed_with_test`） | 相对收益的 KL 偏差 | < 5% | 较上下文注意力略差但仍逼近最优目标 |

### 消融实验
下表汇总了本文围绕无标注池结构消融、因果方向分组以及非可分先验下游诊断的核心分析结果：

| 实验维度 / 配置 | 关键指标 | 数值 / 现象 | 说明 |
|---|---|---|---|
| 无标注池列独立打乱（Shuffled vs. TabICL） | semi-TALENT $\Delta$acc / $\Delta$NLL | -0.03 pp / -0.001 nats | 破坏联合特征结构后增益完全消失，证明收益非来自边际归一化 |
| semi-UCI 按因果方向分组 | 反因果/混杂（11 集）vs. 因果（3 集） | +0.70 pp vs. +0.30 pp | 符合 Schölkopf 等人理论预期（因果集仅 3 个，$p=0.42$） |
| 常量标签先验可解释性（$c_{-1}=0.2, c_1=0.8$） | 边际 / 条件 SHAP 归因（$X_1, X_2, X_3$） | 0.134, 0.073, 0 / 0.133, 0.084, 0 | $\bar{\pi}$ 归因全为 0，而 $\pi$ 给仅指示任务的特征赋予显著权重 |
| 精确贝叶斯鞅检验（有序聚类，$n=2$，2000 组） | $\pi$ 与 $\bar{\pi}$ 累计期望漂移 RMS | 均出现显著非零漂移 | 无神经网络参与时精确贝叶斯预测器也会漂移，否定其作为单纯近似误差判据 |

### 关键发现
- **增益源自无标注数据的联合结构而非列边际统计**：在 semi-TALENT 与 semi-UCI 上，把无标注池按列独立打乱后，模型相对监督基线的优势瞬间归零（-0.03 pp，$p=0.56$），说明 SemiTabICL 确实在利用特征间的联合分布信息更新任务后验。
- **原生半监督显著优于事后自训练**：围绕 TabICL 做传统伪标签自训练（TabICL ST）几乎在所有标注规模下都损害性能（semi-TALENT -0.33 pp，NLL 恶化 0.440 nats），且随着标注量增加损害更重；而端到端预训练的 SemiTabICL 同时提升准确率与对数似然校准度。
- **单类上下文下预测差距最为剧烈**：在有序聚类实验中，当上下文仅包含单一类别样本时，未观测类中心高度不确定，查询特征成为定位另一类的关键证据，导致 $\pi$ 与 $\bar{\pi}$ 分歧极大；当上下文已覆盖两类后，差距显著缩小。
- **现有表格基准存在隐蔽的直推通道**：作者审计发现 TabArena、TALENT、ScoringBench 以及 TabPFN-v2.5、LimiX、SAINT 等实现常通过测试批归一化、特征过滤或跨样本注意力让测试行互相影响，亟需在评测协议中显式区分归纳与直推设定。

## 亮点与洞察
- **用极简协方差恒等式直击 PFN 理论盲区**：Corollary 1 将长期被混淆的 $\pi$ 与 $\bar{\pi}$ 之差凝练为条件标签概率与特征似然的后验协方差除以特征预测密度，不仅给出了直观的几何与统计解释，还把可解释性伪归因、BO 目标偏移、95 倍摊销误差误估和鞅漂移统一在同一根源之下。
- **用「列打乱无标注池」做对照消融非常精准**：在验证 SemiTabICL 时，额外构造保持单列边际分布不变但破坏跨列联合分布的 shuffled pool 对照组，干净地排除了「更多数据只是让特征缩放/嵌入更稳」的混杂解释，直接证实网络学到了 SCM 诱导的联合特征-任务耦合。
- **把先验耦合度提升为显式设计旋钮**：论文给出的构造思路极具可迁移性——若下游任务需要纯判别式行为（如 BO 或严格归因），只需在预训练阶段从两个独立 SCM 分别采样特征与标签即可构造可分先验；若面向半监督表格预测，则可主动设计耦合强度并引入可学习无标注嵌入。

## 局限与展望
- **生产级大模型上的净效应尚未量化**：作者坦承本文主要证明非可分性「可以」引发失配最优性差距和下游偏差，但在 TabPFN-v2.5、TabICLv2 这类大规模生产级模型上，非可分先验在真实基准中究竟利大于弊还是弊大于利，需在同等算力下重训可分对照先验才能定论。
- **SemiTabICL 的规模与场景覆盖有限**：SemiTabICL 目前为 8.5M 参数、在 4 张 H200 上训练 2 小时的验证模型，实验主要聚焦小样本分类（$n \le 96$、类别 $\le 10$），尚未在回归任务、大规模标注上下文或更深层的生产级 TabICLv2 规模上验证收益曲线。
- **未来改进方向**：一个直接方向是在预训练中显式混合不同耦合强度的先验（从完全可分到强耦合），或为推理时提供条件开关以按需切换归纳式与半监督模式；同时，针对 BO 等主动采样场景，可在预训练阶段模拟非 iid 的序贯采样策略以消除历史点特征似然的干扰。

## 相关工作与启发
- **vs Nagler (2023)（PFN 统计基础）**：Nagler 建立了 PFN 逼近贝叶斯后验预测的理论框架，并在 Remark 2.1 中提及可分性假设但认为查询依赖的 $\pi$ 不够直观；本文正面打破这一假设，证明 SCM 与混合先验普遍非可分，并补齐了有限样本差距与失配最优性差距的完整刻画。
- **vs Li et al. (2026)（ICL 中的半监督学习）**：Li 等人从线性注意力表达能力分析二元高斯混合先验下的无标注上下文利用，并在实验上用外部伪标签循环包裹现成 TabPFN；本文则从预训练目标本身出发，端到端训练原生支持无标注上下文的 SemiTabICL，并实证其显著优于外部自训练。
- **vs Falck et al. (2024) / Ng et al. (2026)（PFN 鞅检验）**：前人使用鞅漂移作为衡量上下文学习是否符合贝叶斯推断的诊断工具；本文证明在非可分先验下，即便零近似误差的精确贝叶斯预测器也会因外部特征更新任务后验而产生漂移，从而修正了该诊断工具的适用边界。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 精准抓住 PFN 领域长期被忽视的先验可分性假设，理论洞见深刻且统一了多个看似孤立的下游问题。
- 实验充分度: ⭐⭐⭐⭐☆ 从可控精确枚举先验到 150 个 semi-TALENT 数据集与 23 个 UCI 数据集均有扎实验证，若能补充生产级可分先验重训对照会更完备。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑递进极为清晰，数学推导简洁有力，直观反例与实践建议相得益彰。
- 价值: ⭐⭐⭐⭐⭐ 对 PFN 先验设计、表格基础模型评测协议规范以及半监督上下文学习均具有直接且长远的指导意义。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Bridging the Gap Between Homogeneous and Heterogeneous Asynchronous Optimization Is Surprisingly Difficult](bridging_the_gap_between_homogeneous_and_heterogeneous_asynchronous_optimization.md)
- [\[ICLR 2027\] Prior-Amortized In-Context Bayesian Inference for Generalized Linear Mixed-Effects Models](prior-amortized_in-context_bayesian_inference_for_generalized_linear_mixed-effec.md)
- [\[ICLR 2027\] Spectra: Exact Component Transport for Test-Time Prior Adaptation in Simulation-Based Inference](spectra_exact_component_transport_for_test-time_prior_adaptation_in_simulation-b.md)
- [\[ICML 2025\] Grokking at the Edge of Linear Separability](../../ICML2025/optimization/grokking_at_the_edge_of_linear_separability.md)
- [\[ICLR 2027\] Traversing the solution space of neural networks with Hessian Null Space Continuation](traversing_the_solution_space_of_neural_networks_with_hessian_null_space_continu.md)

</div>

<!-- RELATED:END -->
