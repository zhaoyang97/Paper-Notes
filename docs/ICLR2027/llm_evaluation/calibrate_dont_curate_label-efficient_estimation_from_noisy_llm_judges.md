---
title: >-
  [论文解读] Calibrate, Don't Curate: Label-Efficient Estimation from Noisy LLM Judges
description: >-
  [ICLR 2027][LLM评测][LLM-as-a-Judge] 本文证明在拥有标注校准集的多评审成对比较任务中，先聚合全部评审再做正则化 Beta 校准（而非按准确率筛选 Top-k 强评审）能在四个 LLM 评测与奖励模型基准上一致降低校准负对数似然（NLL），在 RewardBench 2 上将 NLL 从 Top-5 的 0.013 降至 0.006，并给出信息论单调性与校准陪审团定理的理论解释及可操作的诊断边界。
tags:
  - "ICLR 2027"
  - "LLM评测"
  - "LLM-as-a-Judge"
  - "概率校准"
  - "多评审聚合"
  - "Beta 校准"
  - "共形预测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_evaluation/calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_evaluation/calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Calibrate, Don't Curate: Label-Efficient Estimation from Noisy LLM Judges

**会议**: ICLR 2027  
**arXiv**: [2605.09702](https://arxiv.org/abs/2605.09702)  
**OpenReview**: [https://openreview.net/forum?id=FLA6ijL5BE](https://openreview.net/forum?id=FLA6ijL5BE)  
**领域**: LLM评测  
**关键词**: LLM-as-a-Judge, 概率校准, 多评审聚合, Beta 校准, 共形预测  
**网页版**: [https://papernotes.org/ICLR2027/llm_evaluation/calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges/](https://papernotes.org/ICLR2027/llm_evaluation/calibrate_dont_curate_label-efficient_estimation_from_noisy_llm_judges/)  

## 一句话总结
本文证明在拥有标注校准集的多评审成对比较任务中，先聚合全部评审再做正则化 Beta 校准（而非按准确率筛选 Top-k 强评审）能在四个 LLM 评测与奖励模型基准上一致降低校准负对数似然（NLL），在 RewardBench 2 上将 NLL 从 Top-5 的 0.013 降至 0.006，并给出信息论单调性与校准陪审团定理的理论解释及可操作的诊断边界。

## 研究背景与动机
使用多个 LLM 评审（LLM-as-a-judge）或奖励模型（reward model）进行成对比较，已经成为评估大语言模型能力、训练奖励模型与聚合众包标注的主流范式。然而不同评审的质量差异极大：LLM 评审普遍存在位置偏差与冗长偏差，奖励模型的准确率也从接近随机到接近专家分布不等。面对参差不齐的评审池，领域内的默认经验法则是「精选（curate）」——在验证集上按点准确率挑出最好的 Top-k 个评审，直接丢弃表现较弱的评审。这一做法在只追求点预测准确率时确实有效，因为移除低质量投票可以避免噪声拖累多数决。

但随着评测系统越来越多地服务于高风险决策、选择性弃权与置信度路由，评测目标不再只是「选出更好的回答」，而是需要回答「我们对这个判断有多大把握」，即输出经过校准的后验概率（满足 $\mathbb{P}(z_t=1 \mid \hat{p}_t = p) \approx p$）。这就引出了一个被忽视的核心矛盾：未校准的聚合器（如 Bayesian one-coin 或 Dawid-Skene EM）会因大量异质评审的叠加而严重过度自信，此时按准确率剪枝确实能让原始 NLL 和原始准确率看起来更好；但一旦引入标注校准集做后处理概率校准，丢弃弱评审反而会抹除它们在难样本上提供的「分歧信号」以及可学习、可翻转的系统性偏差。

本文从统计决策与严格恰当评分规则（strictly proper scoring rules）切入，在保持聚合器与校准器族完全一致的前提下，系统检验「全量纳入（inclusion）」与「精选剪枝（curation）」的优劣。**核心 idea：在有标注校准集的多评审评测中，不要仅凭点准确率丢弃弱评审，而应通过异质性感知聚合保留全量可解析、非冗余的评审信号，再配合弹性网正则化 Beta 校准与诊断性边界检验，以极低标注预算实现更优的概率校准与共形覆盖。**

## 方法详解

### 整体框架
给定 $K$ 个评审在 $N$ 对候选回答上的判决矩阵（允许缺失值 $-1$）以及一个独立的标注校准集，本文构建了一套四阶段统计流水线，其模型空间按 $\mathcal{M}_\omega \subset \mathcal{M}_{\omega,\delta} \subset \mathcal{M}_{\omega,\delta,G}$ 逐级嵌套扩张：首先对保留的评审池（默认为全量 $K$ 个评审）做异质性感知的贝叶斯聚合得到原始后验概率；随后可选地施加残差偏差校正以吸收全局尺度与特征相关偏移；接着通过弹性网正则化 Beta 校准将极端或非对称对数几率映射为良校准概率；最后可选地用独立切片上的分裂共形预测输出具备有限样本覆盖保证的预测集合，同时在上线前依据三项校准集诊断检查确认全量纳入的适用边界。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多评审成对判决矩阵<br/>+ 标注校准集"] --> B["操作边界诊断检查<br/>P1解析率 / P2饱和度 / P3缺失兼容"]
    B -->|通过默认保留全量| C["异质性感知贝叶斯聚合<br/>积分 One-Coin 对数几率加权"]
    C --> D["残差偏差校正<br/>Platt / 特征条件逻辑回归"]
    D --> E["正则化 Beta 分布校准<br/>非对称双斜率 + 弹性网约束"]
    E --> F["分裂共形预测包装<br/>有限样本 1-alpha 覆盖集合"]
    F --> G["校准概率与置信集合"]
```

### 关键设计

**1. 操作边界诊断检查：用纯校准集统计量界定何时适合全量纳入**

全量纳入并非盲目保留所有故障评审——当某个外部 LLM 评审大量输出无法解析的格式，或评审池已经高度冗余并触及校准下界时，硬塞噪声反而会损害校准。为此，本文提出三项完全在标注校准集上评估的保守检查：（P1）可解析性，要求单个评审的判决解析率至少达到 90%（严重低于 70% 或准确率显著低于随机基线 $\hat{a}_k < 0.5 - 2\widehat{\mathrm{se}}_k$ 时予以过滤）；（P2）非饱和性，检验当前评审池的校准 NLL 是否仍高于锐度下界 $\epsilon^\star \approx 0.005$；（P3）聚合器兼容性，核查新增评审的缺失模式是否与默认聚合器匹配（若大规模满覆盖池中混入部分缺失评审导致 Bayesian one-coin 波动，则切换为对缺失更稳健的 Dawid-Skene EM）。这套前置检查把「理论单调性」落成了工程上可控的默认策略。

**2. 异质性感知贝叶斯聚合：按可靠性对数几率自动加权并翻转反向专家**

简单的多数投票或直接按准确率线性加权会把强弱评审混为一谈，且把 1D 投票比例压成有损摘要，后续任何单变量校准器都无法找回丢失的评审可靠性信息。本文默认采用闭式积分的 Bayesian one-coin 模型（$\mathcal{M}_\omega$）：基于校准集上每个评审的正确次数与有效投票数，给其准确率赋予 Beta 后验分布 $a_k \sim \mathrm{Beta}(c_k+1, n_k-c_k+1)$，并对 $a_k$ 积分得到后验预测概率：

$$P(z_t=1 \mid \mathbf{y}_t) = \sigma\!\left(\sum_{k \in J_t} \log\frac{\mathbb{E}[a_k^{y_{tk}}(1-a_k)^{1-y_{tk}}]}{\mathbb{E}[a_k^{1-y_{tk}}(1-a_k)^{y_{tk}}]}\right)$$

等价地，评审 $k$ 投正票时贡献 $\log(\alpha_k/\beta_k)$、投负票时贡献 $\log(\beta_k/\alpha_k)$（其中 $\alpha_k=c_k+1, \beta_k=n_k-c_k+1$），缺失项自动跳过。其关键优势在于三点：接近随机猜测（准确率约 0.5）的评审权重自然趋近于 0；准确率低于 0.5 的「反向专家」会获得负权重从而自动翻转投票；而多评审之间的分歧直接缩小对数几率幅值，为下游校准保留难易度信息。文中同时用信息论单调性（Proposition 1）与校准陪审团定理（Theorem 1）证明：在恰当评分规则下增加条件互信息非零的评审永不增加神谕校准风险，且准确率 $p_k=0.3$ 与 $p_k=0.7$ 的评审具有完全相同的误差指数贡献 $C_k = -\frac{1}{2}\log(1-(2p_k-1)^2)$。

**3. 残差偏差校正：吸收聚合后残留的全局尺度与特征条件偏移**

即便经过异质性加权，真实评审之间的相关性（如共享基座模型或相似提示模板）仍会让 Step 1 输出的对数几率出现系统性过冲或全局偏置。Step 2 在校准集上拟合低容量逻辑回归 $\text{logit}(\hat{p}_t^{\text{corr}}) = a \cdot \text{logit}(\hat{p}_t) + b$（Platt 风格校正）；当具备样本级特征（如主题类别或评审一致度）时，进一步扩展为带特征线性项的条件校正 $\text{logit}(\hat{p}_t^{\text{corr}}) = a \cdot \text{logit}(\hat{p}_t) + \mathbf{x}_t^\top \boldsymbol{\gamma} + b$。由于原始模型空间 $\mathcal{M}_\omega$ 严格嵌套在校正后的空间 $\mathcal{M}_{\omega,\delta}$ 内，Theorem 2 保证这一扩展在渐近意义下不会增加恰当评分损失。

**4. 正则化 Beta 分布校准：以非对称双斜率修复过自信并防止小样本过拟合**

实验表明，多评审对数几率聚合后的主要误差来源并非排序错误，而是分布层面的严重过度自信——未校准 Bayesian one-coin 的 NLL 可高达 1.2 以上，且正负两端的失真往往不对称，单斜率的温度缩放或 Platt 缩放无法充分修正（Platt 在小嵌套子集上甚至常退化为恒等映射）。Step 3 采用三参数 Beta 校准映射：

$$g(p) = \sigma\!\left(a \cdot \log p + b \cdot \log(1-p) + c\right)$$

通过解绑正负对数项的斜率 $a$ 与 $b$，模型既包含 Platt 缩放（$b=-a$）与恒等映射（$a=1,b=-1,c=0$）作为特例，又能分别校正高置信正样本与负样本的尾部概率。为了避免多评审离散聚合分数导致无正则 Beta 或保序回归（isotonic regression）直接记忆校准集，作者对参数偏离恒等映射的程度施加弹性网正则项 $\lambda[\alpha(|a-1|+|b+1|+|c|) + (1-\alpha)((a-1)^2+(b+1)^2+c^2)]$（主实验固定 $\alpha=0.5, \lambda=0.01$）。这一步是整个流程的核心杠杆，能在保持原始排序（Spearman $\rho \approx 0.94$）的同时将 NLL 降低一至两个数量级。

**5. 分裂共形预测包装：为校准概率提供无分布假设的有限样本覆盖保证**

在需要严格统计保证的场景中，单点概率估计仍不足以控制误判风险。Step 4 从未参与前序聚合与校准拟合的独立校准切片上，基于 Step 3 的最终校准概率定义非一致性分数 $s_t = 1 - \hat{p}_t^{\text{final}}(z_t)$，取其经验 $\lceil(1-\alpha)(n_{\text{conf}}+1)\rceil / n_{\text{conf}}$ 分位数 $\hat{q}_{1-\alpha}$，构造预测集合 $\mathcal{C}(x_t) = \{z : 1 - \hat{p}_t^{\text{final}}(z) \le \hat{q}_{1-\alpha}\}$。该包装在不破坏前序点指标与概率校准的前提下，提供有限样本边际覆盖率不低于 $1-\alpha$ 的无分布保证。

### 损失函数 / 训练策略
所有校准参数均仅在标注校准集上通过最小化裁剪后的二元负对数似然（NLL，概率裁剪区间 $[0.001, 0.999]$ 以保证数值稳定）求解；为防止聚合器与校准器之间的信息泄漏，主对比消融采用嵌套 70/30 子划分（70% 校准数据拟合聚合器参数，30% 拟合校准器参数），并在全数据集上重复 100 次随机 50/50 校准-评测划分报告中位数结果与配对置换检验。此外，作者用二参数逻辑 IRT 模型 $P(\text{correct} \mid j,i)=\sigma(\alpha_j(\theta_j-\beta_i))$ 做独立的方差分解诊断（不参与训练），发现评审异质性贡献了总对数几率方差的 84.3%–99.8%，从侧面解释了为何显式建模评审可靠性至关重要。

## 实验关键数据

### 主实验
实验覆盖四个带真实标签的成对比较基准：JudgeBench（350 对，38 评审）、RewardBench（2,985 对，104 评审）、RewardBench 2（1,865 对，174 评审）与 LLMBar（419 对，53 评审），统一采用 100 次 50/50 随机划分与弹性网正则化 Beta 校准（$\lambda=0.01$）。下表汇总了校准后全量纳入（All）对比按准确率剪枝（Top-k）的配对置换检验结果（$\Delta = \text{NLL}_{\text{Top-}k} - \text{NLL}_{\text{All}}$，正值代表全量更优）：

| 数据集 | 评审总数 $K$ | Top-3 vs. All ($\Delta$ / $t$) | Top-5 vs. All ($\Delta$ / $t$) | Top-10 vs. All ($\Delta$ / $t$) | All 校准 NLL |
|--------|--------------|--------------------------------|--------------------------------|---------------------------------|--------------|
| JudgeBench | 38 | $+0.003$ ($t=11.7^{***}$) | $+0.003$ ($t=10.8^{***}$) | $+0.001$ ($t=4.0^{***}$) | 0.016 |
| RewardBench | 104 | $+0.003$ ($t=27.2^{***}$) | $+0.002$ ($t=18.3^{***}$) | $+0.001$ ($t=12.9^{***}$) | 0.006 |
| RewardBench 2 | 174 | $+0.009$ ($t=71.6^{***}$) | $+0.007$ ($t=57.8^{***}$) | $+0.006$ ($t=44.4^{***}$) | 0.006 |
| LLMBar | 53 | $+0.004$ ($t=16.6^{***}$) | $+0.003$ ($t=9.8^{***}$) | $-0.001$ ($t=-2.7^{\text{ns}}$) | 0.012 |

在更严格的「同流水线子集搜索」对比中（每个候选子集都重新拟合 Bayes + Beta 流水线），前向束搜索（beam width=3）在全部四个完整面板上均输给全量纳入（$\Delta \in [+0.0010, +0.0040]$），后向贪心消除最好也仅与全量打平且平均保留了 68%–91% 的评审；在 JudgeBench 按 9 个模型家族去重后（每家族只留最强 1 个），全量 38 评审（NLL 0.0157）依然显著优于家族去重代表集（$K=9$，NLL 0.0185，$t=10.0, p<0.001$）。

### 消融实验
下表展示嵌套 70/30 协议下「聚合器 $\times$ 校准器」的 NLL 对比（100 次划分），清晰揭示了「校准翻转排序」以及「校准器容量主导聚合器选择」两大现象：

| 配置（聚合器） | JB (未校准) | RB (未校准) | RB2 (未校准) | JB (+Beta $\lambda=0.01$) | RB (+Beta $\lambda=0.01$) | RB2 (+Beta $\lambda=0.01$) | 说明 |
|----------------|-------------|-------------|--------------|---------------------------|---------------------------|----------------------------|------|
| Majority Vote | 0.568 | 0.348 | 0.629 | 0.023 | 0.020 | 0.021 | 均匀投票丢弃可靠性信息，校准后仍落后 |
| Accuracy-Wt | 0.557 | 0.313 | 0.596 | 0.023 | 0.020 | 0.020 | 线性准确率加权与多数投票接近 |
| Log-Odds | 1.231 | 0.415 | 1.627 | 0.016 | **0.006** | 0.006 | 未校准严重过自信，校准后大幅领先 |
| Dawid-Skene EM | 1.682 | 0.470 | 1.876 | **0.014** | 0.006 | **0.005** | 对部分缺失评审最稳健，与 Bayes 接近 |
| Bayes One-Coin | 1.218 | 0.411 | 1.454 | 0.016 | 0.006 | 0.006 | 本文默认聚合器，闭式高效 |
| Top-3 + Bayes | 0.497 | 0.200 | 0.520 | 0.019 | 0.008 | 0.014 | 未校准最优，但校准后显著劣于全量 |
| Top-5 + Bayes | 0.583 | 0.214 | 0.679 | 0.019 | 0.007 | 0.013 | RewardBench 2 校准 NLL 为全量的 2 倍以上 |
| Top-10 + Bayes | 0.795 | 0.257 | 0.861 | 0.017 | 0.007 | 0.011 | 随 $k$ 增大逼近全量但仍不及全量 |

在 JudgeBench 的逐步流水线消融（Appendix H.10）中，单用 Bayesian One-Coin 的 NLL 为 1.219（Brier 0.230，ECE 0.261，GT Acc 74.1%），叠加 Beta 校准后 NLL 骤降至 0.084（降幅 93%，Brier 0.018，ECE 0.073），完整共形包装保持全部点指标不变并补齐覆盖保证；而在校准器设计消融（Appendix H.12）中，无正则 Beta 与保序回归因聚合分数值域离散而严重过拟合（校准集记忆导致排序区分度崩溃），温度缩放无法修正非对称偏差（JB NLL 0.545），唯有轻度弹性网正则 Beta（$\lambda=0.01$）兼顾最低 NLL 与排序保真度。

### 关键发现
- **后处理校准主导收益，但异质性聚合不可替代**：Beta 校准将所有聚合器的 NLL 压缩了 1–2 个数量级（0.20–1.88 降至 0.005–0.023）；同时在均配 Beta 校准后，异质性感知聚合（Bayes One-Coin / Dawid-Skene）仍比投票比例降低 30%–70% 的 NLL，证明聚合阶段必须保留逐评审可靠性信息。
- **极高标注效率与 $n_{\text{cal}} \approx 30$ 相变**：标注预算扫描显示全量纳入在所有预算下均占优，在 RewardBench 上全量评审仅用 75 条标注即达到 NLL 0.01，而 Top-5 需要超过 300 条；同时 $n_{\text{cal}} \approx 30$ 处的 NLL 断崖式下降仅出现在 Beta 校准中（Platt 与温度缩放曲线平坦），反映的是三参数 Beta 映射的可辨识阈值而非普适样本量规律。
- **收益集中在难样本并显著提升下游选择性预测**：按评审一致度分组后，JudgeBench 难样本（一致度最低三分位）的 NLL 从 3.47 降至 0.038（降幅 98.9%），易样本原本即接近 0.001；在下游选择性预测中，Beta 校准将所有基准上的 AUAC 提升至 0.994–0.999，远超未校准基线的 0.811–0.970。
- **明确的失败边界与主观偏好零效应**：LLMBar Top-10 是唯一未显著胜出的边界（$t=-2.7^{\text{ns}}$），源于两个低于随机水平的 GPU 评审（41%、45%）及一个解析率仅 54% 的 Llama 3.1 8B 评审；此外在 6 个主观人类偏好数据集（MT-Bench、PRISM、Arena 等）上，样本级外生可靠性权重经 TOST 检验与零无显著差异（$p<0.001$），说明本文方法的核心增益来自「逐评审可靠性建模」而非样本级难度特征。

## 亮点与洞察
- **反直觉的「校准翻转」现象与严谨统计检验**：多数多评审工程实践默认先按准确率剪枝再使用，本文通过严格控制变量的对比指出，未校准时剪枝更优只是过自信假象，一旦施加相同校准流程，排序会彻底翻转；作者还用项级配对置换检验与高斯乘子自助法（joint $p<10^{-4}$）避免了重复随机划分带来的虚假显著性。
- **把反向专家重新定义为可利用信息源**：校准陪审团定理表明，在恰当评分规则下只有严格等于 0.5 的纯噪声评审才无信息量，稳定偏向错误一侧的弱评审经过对数几率负权重翻转后同样能指数级压低错误率，这一直觉可直接迁移到弱监督集成、众包标签融合与多奖励模型路由中。
- **克制且可落地的工程边界诊断**：论文没有把「全量纳入」吹成无条件银弹，而是通过 IRT 方差分解拆穿了 RewardBench 2 的「冗余饱和」机制，并给出仅依赖校准集的 P1/P2/P3 三条检查与聚合器切换规则，非常适合直接嵌入生产级评测流水线。

## 局限与展望
- **依赖带真实标签的随机校准集**：方法仅适用于存在客观真值或高质量人工标注校准集的基准场景，不直接覆盖无真值的开放式偏好评测；而且作者在难度分组实验中发现，仅用简单样本校准向困难样本迁移时仍存在明显支撑集缺口（NLL 3.49 仅降至 0.49），要求校准集必须随机覆盖完整难度分布。
- **理论假设与真实评审相关性存在落差**：Proposition 1 与 Theorem 1 均基于给定真值下的条件独立 One-Coin 模型，虽然作者通过家族去重实验验证了结论在相关评审下的稳健性，但尚未将显式的评审相关结构（如共享基座协方差）直接纳入闭式聚合与理论界中。
- **成本与推理延迟的权衡未显式计入**：在真实线上评测中，运行 38 到 174 个评审的推理成本和延迟与只跑 Top-5 差距巨大；未来可将本文的校准增益与按成本加权的子集选择或早停路由（如先跑低成本多样性评审，高不确定样本再升级）结合，在「精度-校准-算力」三维空间寻找帕累托前沿。

## 相关工作与启发
- **vs Dawid-Skene EM / CARE**：经典众包聚合（Dawid-Skene）与近期的无监督 LLM 评审聚合（如 CARE）主要在无标签条件下估计评审可靠性与相关性；本文转向「少量标注校准预算」场景，发现只要配合后处理 Beta 校准，闭式 Bayesian one-coin 与 Dawid-Skene 在统计上几乎无差异，真正的决定因素在于是否保留全量评审与是否做分布级校准。
- **vs Prediction-Powered Ranking / Trust-or-Escalate**：这些工作同样利用小规模标注校准集提升评测效率，但分别聚焦于模型排名的置信区间构造或「廉价评审何时升级给强评审」的级联决策；本文与它们互补，回答了在给定多评审面板与固定校准预算时，应把预算花在全量校准而非准确率剪枝。
- **vs 单评审校准方法（如线性探针 / Token 熵校准）**：现有单评审校准关注如何从单个模型的隐状态或输出分布中提取更准的置信度，而本文聚焦于多评审面板层面的保留策略与聚合-校准协同，两者可自然串联（先改善单评审输出或保留其原始信号，再做面板级聚合与 Beta 校准）。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 反直觉地揭示并理论解释了多评审评测中的「校准翻转」现象，视角敏锐且问题切入精准，但核心组件基于现有统计工具组合。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖四个主流基准、更强子集搜索基线、家族去重、标注预算扫描、严格联合检验与主观偏好零结果对照，论证非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰、符号定义严谨、边界条件坦诚，主文与附录的统计推断细节堪称范本。
- 价值: ⭐⭐⭐⭐⭐ 对 LLM-as-a-Judge 与奖励模型评测实践具有直接指导意义，给出的默认流水线与 P1–P3 诊断规则开箱即用。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] JudgeProfile: Understanding and Steering Subjectivity in LLM Judges](judgeprofile_understanding_and_steering_subjectivity_in_llm_judges.md)
- [\[ECCV 2024\] Instance-dependent Noisy-label Learning with Graphical Model Based Noise-rate Estimation](../../ECCV2024/llm_evaluation/instance-dependent_noisy-label_learning_with_graphical_model_based_noise-rate_es.md)
- [\[ICLR 2027\] You Don't Need to Run Every Eval](you_dont_need_to_run_every_eval.md)
- [\[ICLR 2026\] Noisy but Valid: Robust Statistical Evaluation of LLMs with Imperfect Judges](../../ICLR2026/llm_evaluation/noisy_but_valid_robust_statistical_evaluation_of_llms_with_imperfect_judges.md)
- [\[ICLR 2026\] NAIPv2: Debiased Pairwise Learning for Efficient Paper Quality Estimation](../../ICLR2026/llm_evaluation/naipv2_debiased_pairwise_learning_for_efficient_paper_quality_estimation.md)

</div>

<!-- RELATED:END -->
