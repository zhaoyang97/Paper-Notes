---
title: >-
  [论文解读] Differentially Private Mixing of Public Datasets Improves Private Learning
description: >-
  [ICLR 2027][安全][差分隐私] 本文提出端到端差分隐私公开数据配比学习流程 DP-MixMin，将多源公开数据的配比搜索转化为低维概率单纯形上的私有凸优化问题，在医学影像（NIH ChestX-ray14 宏平均 AUC 最高提升 +0.037）和语言建模（Enron 用户级 DP 测试困惑度最高降低 16%）上稳定优于均匀预训练与随机搜索。
tags:
  - "ICLR 2027"
  - "安全"
  - "差分隐私"
  - "公开预训练"
  - "数据配比优化"
  - "DP-SGD"
  - "凸优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/differentially_private_mixing_of_public_datasets_improves_private_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/differentially_private_mixing_of_public_datasets_improves_private_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Differentially Private Mixing of Public Datasets Improves Private Learning

**会议**: ICLR 2027  
**arXiv**: [2610.06636](https://arxiv.org/abs/2610.06636)  
**OpenReview**: [https://openreview.net/forum?id=7CCTaMlmaj](https://openreview.net/forum?id=7CCTaMlmaj)  
**领域**: LLM 安全  
**关键词**: 差分隐私, 公开预训练, 数据配比优化, DP-SGD, 凸优化  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/differentially_private_mixing_of_public_datasets_improves_private_learning/](https://papernotes.org/ICLR2027/llm_safety/differentially_private_mixing_of_public_datasets_improves_private_learning/)  

## 一句话总结
本文提出端到端差分隐私公开数据配比学习流程 DP-MixMin，将多源公开数据的配比搜索转化为低维概率单纯形上的私有凸优化问题，在医学影像（NIH ChestX-ray14 宏平均 AUC 最高提升 +0.037）和语言建模（Enron 用户级 DP 测试困惑度最高降低 16%）上稳定优于均匀预训练与随机搜索。

## 研究背景与动机
在医疗影像、个人邮件等敏感场景下，模型训练必须满足差分隐私（Differential Privacy, DP）以防泄露个体信息，但直接用 DP-SGD 从零训练往往导致严重的性能下降。实践中广泛采用“先在公开数据上预训练、再用 DP 在私有数据上微调”的两阶段范式来缓解效用损失。然而，公开预训练的效果高度依赖公开源与目标私有任务的相关性；面对多个候选公开数据集时，目前主流做法仍是简单地按均匀权重混合所有公开源，缺乏针对目标任务自动、且本身满足差分隐私的数据配比方法。

直接用私有超参数搜索来挑选公开数据配比面临双重瓶颈。一方面，随着候选公开数据集数量 $k$ 增加，需要尝试的配比空间呈指数级膨胀，每次评估候选配比都要重新预训练并接触敏感数据，计算开销极大；另一方面，论文从理论上证明，在最坏情况下基于泊松采样的私有超参数搜索为达到固定超额误差，隐私预算 $\epsilon$ 至少需随 $k$ 线性增长（$\Omega(k)$），而已有私有数据选择方法如 GSD 在多源共享输入分布时直接失效，基于 DP 领域分类器的筛选方法在 GPT-2 Medium 规模上也难以维持优势。

本文的切入角度是借助非私有数据配比方法 MixMin 的凸归约性质：当各公开源上的代理模型逼近贝叶斯最优时，寻找最优预训练配比等价于在 $k$ 维概率单纯形上拟合一个线性组合的凸目标，而低维私有随机凸优化（DP-SCO）的隐私代价至多按 $O(\sqrt{k})$ 增长。**核心 idea：将敏感数据按平行组合划分为互不相交的两份，先在第一份上用带梯度裁剪和高斯噪声的熵梯度下降私有求解公开代理模型的线性组合权重，再按学到的配比预训练并在第二份上做 DP 微调，从而以极低隐私代价获得端到端差分隐私保障。**

## 方法详解

### 整体框架
DP-MixMin 面向 $k$ 个共享输入输出空间的候选公开数据集和一个敏感目标数据集，输出满足端到端 $(\epsilon, \delta)$-DP 的下游模型。整个流程分为三个阶段：首先在纯公开数据上训练代理模型并预计算其在私有配比子集上的预测，这一步不消耗任何隐私预算；随后在私有数据的配比子集上运行私有熵梯度下降（DP-MixMin）求解概率单纯形上的最优混合权重 $\lambda \in \Delta_k$；最后按 $\lambda$ 加权在公开数据上预训练下游模型，并在互不相交的另一份私有微调子集上执行 DP-SGD 微调。由于两个接触敏感数据的阶段作用于互斥子集，平行组合保证整体隐私代价取两者最大值而非相加。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多源公开数据集 + 敏感数据集"] --> B["多源代理模型构建<br/>公开数据训练并预计算预测"]
    A --> C["互斥数据划分与平行组合<br/>配比子集 vs 微调子集"]
    B --> D["私有凸配比优化<br/>DP 梯度裁剪加噪 + 熵梯度下降"]
    C --> D
    D --> E["按最优配比 λ 加权公开预训练"]
    C --> F["DP-SGD 下游微调<br/>输出端到端 DP 模型"]
    E --> F
```

### 关键设计

**1. 多源代理模型构建：用纯公开预测替代贝叶斯最优模型并压缩分类开销**

MixMin 的理论归约依赖每个公开源上的贝叶斯最优模型，但实际中无法获得。DP-MixMin 用在各公开数据集上独立训练的经验代理模型替代贝叶斯最优模型，并利用这些只见过公开数据的模型对私有配比子集预先计算预测结果，因而不产生任何隐私泄露。

当候选公开源数量较多时，为每个分类源单独训练和存储一个代理模型成本高昂。针对多标签或共享输入空间的分类任务（如胸片中的 14 个疾病任务），论文将所有 $k$ 个公开任务的标签空间拼接起来，仅训练单个多输出代理模型联合预测全部 $k$ 维概率向量，再取第 $i$ 维输出作为第 $i$ 个源的代理预测。在理论达到贝叶斯最优时，这种联合输出与逐源训练等价，大幅降低了代理阶段的训练与存储成本；而对于生成式语言建模，则沿用为每个公开领域训练独立小模型（GPT-2 Small）的做法。

**2. 私有凸配比优化：在单纯形上用 DP 熵梯度下降实现 $O(\sqrt{k})$ 隐私缩放**

传统私有超参数搜索需要反复完整训练模型并在高维单纯形里盲搜，论文的 Lemma 4.1 证明其在最坏 Lipschitz 配比目标下需要 $\epsilon = \Omega(k)$ 才能以常数概率达到固定超额误差 $\alpha$。相反，基于 MixMin 的凸归约，在交叉熵或均方误差损失下，寻找最优配比只需最小化关于混合权重 $\lambda \in \Delta_k$ 的凸经验风险：

$$\min_{\lambda \in \Delta_k} \; \frac{1}{|D_{\lambda}^{\text{priv}}|} \sum_{(x,y) \in D_{\lambda}^{\text{priv}}} L\!\left(\sum_{i=1}^{k} \lambda_i \hat{f}_i(x), \; y\right)$$

由于决策变量仅为 $k$ 维向量，论文将 DP-SGD 与镜像下降结合：每一步先计算每个样本（或用户）关于 $\lambda$ 的梯度，逐条裁剪至范数上限 $C$，聚合后加入校准到 $(\epsilon, \delta)$-DP 的高斯噪声，再对含噪平均梯度 $\bar{g}$ 执行乘法权重更新 $\lambda_i \leftarrow \lambda_i e^{-\eta \bar{g}_i}$ 并归一化投影回概率单纯形 $\Delta_k$。对于用户级 DP（如 Enron 邮件），算法按用户边界划分数据，每步采样 $B$ 个用户，每个用户最多子采样 $G_{\text{ULS}}$ 条记录并在用户内部先求平均梯度，再做逐用户裁剪与加噪，从而在用户粒度上严格控制灵敏度。该凸优化通过 DP-SCO 理论仅需 $\epsilon = O(\sqrt{k})$，在源数量增加时具有显著渐近优势。

**3. 互斥数据划分与平行组合：用少量数据换取更优配比而不叠加隐私预算**

如果同时用全量敏感数据既学配比又做微调，按顺序组合需要拆分隐私预算，可能削弱微调阶段的信噪比。DP-MixMin 按比例 $\rho$ 将敏感训练集切分为互不相交的配比子集（占比 $\rho$）与微调子集（占比 $1-\rho$），两阶段分别以完整目标 $(\epsilon, \delta)$ 运行私有机制。根据差分隐私的平行组合定理，整体端到端保障仍为 $(\epsilon, \delta)$-DP，学习配比消耗的是少量微调数据而非额外隐私预算。

为指导实践者提前选择 $\rho$，论文依据 DP-SCO 误差界推导了先验样本量下界：配比子集大小需同时满足统计误差项 $4/\alpha^2$ 与隐私噪声项 $2\sqrt{k\ln(1/\delta)}/(\epsilon \alpha)$。在常见 $\epsilon \ge 1$ 区间，误差主要受统计项主导，因此 $\rho=0.1$ 在影像和样本级语言任务中即可稳定恢复接近非私有最优解的权重；而在用户数很少的用户级 DP 任务（如仅 148 个用户的 Enron）中，适当提高 $\rho$（如 0.3）可显著降低权重估计方差，使更精准的公开预训练远超微调数据略微减少的代价。

### 损失函数 / 训练策略
- **医学影像分类**：代理模型为 ResNet-50（CheXpert 训练 4 epoch，MIMIC-CXR 训练 10 epoch）；DP-MixMin 裁剪范数 $C=13.0$，批大小 1000，切分比例 $\rho=0.1$；下游模型为随机初始化 ResNet-18，按混合目标 $\sum_{c=1}^{14} \lambda_c y_c$ 用二元交叉熵预训练，再在剩余 90% 私有数据上以 $C=2.0$、学习率 $10^{-4}$ 运行 36,000 步 DP-SGD 微调。
- **语言建模**：从 The Common Pile 选取 16 个领域，各训练一个 GPT-2 Small（124M，约 45M tokens）作为代理；下游模型为随机初始化 GPT-2 Medium（355M），按学到的配比预训练 $7.1\times 10^9$ tokens，再用 DP-SGD 微调最后两层与输出头。Enron 采用用户级 DP（有效批大小 100 用户，$G_{\text{ULS}}=15$，微调裁剪范数 $0.5$，25M tokens）；OpenWebMath 采用样本级 DP（批大小 500，50M tokens）。所有实验均在 $\delta=10^{-5}$ 下评测 $\epsilon \in \{1, 2, 5\}$，使用 Opacus 会计工具追踪隐私预算。

## 实验关键数据

### 主实验
在医学影像迁移（CheXpert / MIMIC-CXR $\rightarrow$ NIH ChestX-ray14 全部 14 个疾病二分类任务，宏平均 AUC，越高越好）和语言建模（The Common Pile $\rightarrow$ Enron 用户级 DP 与 OpenWebMath 样本级 DP，测试困惑度，越低越好）上，DP-MixMin 在所有隐私预算下均稳定击败随机初始化、均匀预训练和非私有随机搜索。

| 任务 / 数据集 | 指标 | 隐私预算 $\epsilon$ | DP-MixMin（本文） | Uniform（均匀预训练） | Random Search（非私有） | 相对 Uniform 提升 |
|---|---|---|---|---|---|---|
| CheXpert $\rightarrow$ NIH (14类) | Macro AUC ($\uparrow$) | 1 | **0.707** | 0.670 | 0.667 | +0.037 |
| CheXpert $\rightarrow$ NIH (14类) | Macro AUC ($\uparrow$) | 2 | **0.719** | 0.687 | 0.684 | +0.032 |
| CheXpert $\rightarrow$ NIH (14类) | Macro AUC ($\uparrow$) | 5 | **0.729** | 0.701 | 0.698 | +0.029 |
| MIMIC-CXR $\rightarrow$ NIH (14类) | Macro AUC ($\uparrow$) | 1 | **0.712** | 0.679 | 0.670 | +0.033 |
| MIMIC-CXR $\rightarrow$ NIH (14类) | Macro AUC ($\uparrow$) | 2 | **0.724** | 0.696 | 0.683 | +0.028 |
| MIMIC-CXR $\rightarrow$ NIH (14类) | Macro AUC ($\uparrow$) | 5 | **0.730** | 0.706 | 0.703 | +0.024 |
| Common Pile $\rightarrow$ Enron ($\rho=0.3$) | Test PPL ($\downarrow$) | 1 | **16.78** | 19.88 | 20.46 | -15.6% |
| Common Pile $\rightarrow$ Enron ($\rho=0.3$) | Test PPL ($\downarrow$) | 2 | **16.44** | 19.18 | 19.72 | -14.3% |
| Common Pile $\rightarrow$ Enron ($\rho=0.3$) | Test PPL ($\downarrow$) | 5 | **15.71** | 18.24 | 18.72 | -13.9% |
| Common Pile $\rightarrow$ OpenWebMath ($\rho=0.1$) | Test PPL ($\downarrow$) | 1 | **12.22** | 14.05 | — | -13.0% |

### 消融实验
下表汇总了 Enron 用户级 DP 下配比数据占比 $\rho$ 的影响、NIH 上 DP-MixMin 与非私有上界（不计配比隐私且全量微调）的差距，以及代理训练轮数与隐私组合方式的分析（均在 $\epsilon=1, \delta=10^{-5}$ 下评测）。

| 消融维度 / 配置 | 任务与指标 | 结果 | 说明 |
|---|---|---|---|
| 配比切分比例 $\rho=0.1$ | Enron Test PPL ($\downarrow$) | 17.97 $\pm$ 2.72 | 12 个用户估计配比，方差较大但仍优于 Uniform (19.88) |
| 配比切分比例 $\rho=0.2$ | Enron Test PPL ($\downarrow$) | 17.52 $\pm$ 1.55 | 24 个用户，困惑度与跨种子方差同步下降 |
| 配比切分比例 $\rho=0.3$ | Enron Test PPL ($\downarrow$) | **16.78 $\pm$ 0.55** | 35 个用户，配比更稳且总效用最佳 |
| DP-MixMin vs. Non-private MixMin | CheXpert $\rightarrow$ NIH Macro AUC | 0.711 vs. 0.712 | 仅落后非私有上界 0.001，余弦相似度达 0.97 |
| DP-MixMin vs. Non-private MixMin | MIMIC-CXR $\rightarrow$ NIH Macro AUC | 0.717 vs. 0.723 | 仅落后非私有上界 0.006，余弦相似度达 0.93 |
| 代理训练轮数 $E \in \{1, 2, 4, 6\}$ | NIH Atelectasis AUC ($\uparrow$) | 0.744 / 0.745 / 0.742 / 0.749 | 对代理模型欠训练高度鲁棒，均远超 Uniform (0.707) |
| 顺序组合 vs. 平行组合 | NIH Atelectasis AUC ($\uparrow$) | 0.740 vs. 0.747 | 两种组合方式表现接近，均逼近非私有结果 (0.746) |

### 关键发现
- **隐私预算越紧，配比优化的收益越大**：在 CheXpert $\rightarrow$ NIH 上，相对 Uniform 的增益从 $\epsilon=5$ 时的 +0.029 扩大到 $\epsilon=1$ 时的 +0.037；在 Enron 上，相对困惑度降幅从 $\epsilon=5$ 时的 13.9% 扩大到 $\epsilon=1$ 时的 15.6%。在 Cardiomegaly 类别上，$\epsilon=1$ 时相对 Uniform 的 AUC 提升高达 +22.8%（0.872 vs. 0.710）。
- **低频与无直接对应类别同样大幅受益**：即使针对 NIH 中没有直接 CheXpert/MIMIC 对应标签的罕见病（Group B，如 Hernia 阳性率仅 0.20%、Fibrosis 1.50%），DP-MixMin 在 $\epsilon=1$ 下依然取得 +0.034（CheXpert）和 +0.037（MIMIC-CXR）的组内平均 AUC 增益。
- **验证 $O(\sqrt{k})$ 缩放与真实隐私安全性**：在 ImageNet-1k $\rightarrow$ CIFAR-100 上把源数量 $k$ 从 2 扩到 1000，超额误差的对数斜率为 0.49，与理论 $\sqrt{k}$ 吻合。基于金丝雀（canary）的实证隐私审计显示，所有 14 个 NIH 任务的实测下界 $\epsilon_{\text{LB}} \le 0.131 \ll 1$，而去掉噪声后 $\epsilon_{\text{LB}}$ 高达 5.60，证实配比步骤确实存在隐私泄露风险且加噪有效。

## 亮点与洞察
- **低维凸归约撬动高维私有预训练**：直接对数亿参数模型做私有配比搜索代价极高，本文巧妙地把敏感数据上的私有学习压缩到一个 $k$ 维单纯形线性模型里，既保留了极高的信噪比，又把最坏隐私缩放从 $\Omega(k)$ 降到 $O(\sqrt{k})$。
- **用数据切分换取零额外隐私开销的端到端范式**：通过平行组合证明“把 10%–30% 的私有数据拿去学更好的公开预训练配比”比“把 100% 私有数据全拿去微调均匀预训练模型”更划算，这一实证结论打破了私有学习中“尽量不减少微调样本”的直觉。
- **多输出联合代理的工程技巧**：在共享输入空间的分类迁移任务中，用单个多标签模型代替 $k$ 个独立代理模型，在不牺牲理论等价性的前提下把代理训练与存储成本降低一个数量级，可直接迁移到多任务医疗、推荐和视觉属性分类等场景。

## 局限与展望
- **依赖无协变量偏移假设**：论文采用的简化 MixMin 归约假设各公开源具有相同的输入分布 $d_i(x)=d_j(x)$。正如作者在结论中指出的，对于特征空间或输入分布差异显著的表格数据或跨模态公开源，该假设不再成立，需要扩展到联合输入-输出分布匹配的更一般目标。
- **预训练计算开销与局部微调限制**：虽然代理阶段开销可控，但一旦学到新配比仍需从头按配比重新预训练下游模型（论文影像与语言实验分别消耗约 20,000 和 5,000 L40 GPU 小时）；此外受显存限制，语言实验中 GPT-2 Medium 仅对最后两层与输出头做了 DP 微调，全参数 DP 微调下的交互效应尚未充分验证。
- **优化算法仍有理论改进空间**：当前实现采用 DP 镜像下降（熵梯度下降），但依据 Bassily 等人的理论，对于单纯形上的广义线性凸目标，采用 DP Frank-Wolfe 等稀疏更新算法有望进一步降低维数依赖并提升大 $k$ 场景下的收敛效率。

## 相关工作与启发
- **vs MixMin (Thudi et al., 2025)**：MixMin 首次提出在贝叶斯最优极限下将数据配比归约为代理预测上的凸优化问题，但完全是非私有的；本文将其拓展为端到端差分隐私流程（涵盖样本级与用户级 DP），给出相对私有超参数搜索的渐近理论优势并完成金丝雀隐私审计。
- **vs GSD (Gu et al., 2025)**：GSD 通过随机标签梯度子空间距离挑选单一最相关的公开数据集，但在多源共享输入空间（仅标签分布不同）时距离恒为零而完全失效，且原文未做端到端私有验证；DP-MixMin 同时利用标签信息并学习连续混合权重，直接规避了这一结构性缺陷。
- **vs Selective Pre-training (Yu et al., 2024)**：该方法训练 DP 领域分类器对单个公开语料中的样本做排序筛选，但收益在 GPT-2 Medium（355M）规模上趋于消失；DP-MixMin 在源级别优化多语料配比，在 GPT-2 Medium 规模上依然带来 13%–16% 的困惑度下降。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个端到端差分隐私多源公开数据配比学习流程，将凸归约与平行组合结合得简洁有力。
- 实验充分度: ⭐⭐⭐⭐⭐ 跨医疗影像与语言建模双模态，覆盖样本级与用户级 DP、$O(\sqrt{k})$ 缩放验证、代理鲁棒性与金丝雀隐私审计。
- 写作质量: ⭐⭐⭐⭐⭐ 理论动机、算法伪代码、先验选 $\rho$ 指南与实验分析结构清晰、论证严密。
- 价值: ⭐⭐⭐⭐☆ 对医疗、金融等强隐私合规场景的私有模型训练有直接实用价值，但仍需针对每个任务重新预训练。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Differentially Private Synthetic Data from Sliced Chebyshev Moments](differentially_private_synthetic_data_from_sliced_chebyshev_moments.md)
- [\[ICLR 2027\] Tight End-to-End Accounting for Differentially Private Synthetic Data](tight_end-to-end_accounting_for_differentially_private_synthetic_data.md)
- [\[NeurIPS 2026\] SynBench: A Benchmark for Differentially Private Text Generation](../../NeurIPS2026/llm_safety/synbench_a_benchmark_for_differentially_private_text_generation.md)
- [\[NeurIPS 2025\] On the Sample Complexity of Differentially Private Policy Optimization](../../NeurIPS2025/llm_safety/on_the_sample_complexity_of_differentially_private_policy_optimization.md)
- [\[ICLR 2026\] Secret-Protected Evolution for Differentially Private Synthetic Text Generation](../../ICLR2026/llm_safety/secret-protected_evolution_for_differentially_private_synthetic_text_generation.md)

</div>

<!-- RELATED:END -->
