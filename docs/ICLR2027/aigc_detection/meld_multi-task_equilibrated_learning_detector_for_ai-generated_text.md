---
title: >-
  [论文解读] MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text
description: >-
  [ICLR 2027][AIGC检测][AI 生成文本检测] MELD 在共享多锚点人类风格空间上为每个生成器家族构建类别均衡的独立检测任务，在单次前向传播中同时输出文档检测、家族归因、改写任务识别与 AI 片段定位，在 RAID 公开榜单开源榜排名第一，并在未见前沿模型基准 MELD-eval 上零样本达到 99.7% TPR@1%FPR。
tags:
  - "ICLR 2027"
  - "AIGC检测"
  - "AI 生成文本检测"
  - "多任务学习"
  - "生成器家族归因"
  - "格式不变性"
  - "低误报率检测"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/aigc_detection/meld_multi-task_equilibrated_learning_detector_for_ai-generated_text/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/aigc_detection/meld_multi-task_equilibrated_learning_detector_for_ai-generated_text/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# MELD: Multi-Task Equilibrated Learning Detector for AI-Generated Text

**会议**: ICLR 2027  
**arXiv**: [2605.06903](https://arxiv.org/abs/2605.06903)  
**OpenReview**: [https://openreview.net/forum?id=U8T1slG6DL](https://openreview.net/forum?id=U8T1slG6DL)  
**领域**: AIGC 检测  
**关键词**: AI 生成文本检测, 多任务学习, 生成器家族归因, 格式不变性, 低误报率检测  
**网页版**: [https://papernotes.org/ICLR2027/aigc_detection/meld_multi-task_equilibrated_learning_detector_for_ai-generated_text/](https://papernotes.org/ICLR2027/aigc_detection/meld_multi-task_equilibrated_learning_detector_for_ai-generated_text/)  

## 一句话总结
MELD 在共享多锚点人类风格空间上为每个生成器家族构建类别均衡的独立检测任务，在单次前向传播中同时输出文档检测、家族归因、改写任务识别与 AI 片段定位，在 RAID 公开榜单开源榜排名第一，并在未见前沿模型基准 MELD-eval 上零样本达到 99.7% TPR@1%FPR。

## 研究背景与动机
随着大语言模型深度融入学术写作与日常内容生产，可靠的 AI 生成文本检测对学术诚信、内容审核和来源追踪愈发关键。然而，真实部署场景远非在干净的同分布基准上刷高整体 AUROC 那么简单：一方面，误报会给人类作者（尤其是非母语写作者）带来严重的不公指控，检测器必须在极低误报率（如 1% FPR）下保持高召回；另一方面，简单的改写、润色以及同形字、零宽空格、Markdown 排版等表面格式扰动，就能轻易击穿现有检测器。无论是依赖参考模型似然或跨困惑度的免训练方法（如 GLTR、Fast-DetectGPT、Binoculars），还是使用单一二分类头训练的监督式编码器（如 RoBERTa 系列、RADAR、ModernBERT-Detect），在面对跨模型迁移与对抗攻击时都暴露出明显脆弱性。

现有监督检测范式的核心矛盾在于「聚合式二分类目标」掩盖了生成器之间的细粒度结构差异。当训练目标把所有模型的输出笼统归入同一个「AI」类别时，模型只需抓住高频生成器或表面排版特征就能拿到很高的整体 AUROC，却缺乏显式监督去区分不同生成器家族与不同改写操作，导致其在稀有家族、高难度样本或全新未见模型上性能塌缩，也无法支持来源归因和低成本扩展。同时，由于人类文本和 AI 文本在训练语料中常带有换行符、Markdown 等伪相关格式信号，高检测精度并不等价于格式稳定性——例如 ModernBERT-Detect 在跨格式测试中的最差人类误报率会飙升至 7.7%。

本文从「拆解检测假设」与「剥离表面格式」两个维度切入：不再把所有 AI 混为一谈，而是让每个生成器家族各自与共享的人类写作模型进行均衡对抗，并把配对内容改写与确定性格式规范化融入训练和推理全流程。**核心 idea：将 AI 文本检测重构为共享多锚点人类风格空间上的多家族类别均衡检测任务，结合 Top-Quantile 池化与确定性格式规范化，实现单次前向的多任务检测归因、严格格式不变性以及免重训的新家族少样本注册。**

## 方法详解

### 整体框架
MELD 的核心目标是在极低误报率下实现跨生成器泛化、抗格式扰动且支持多粒度归因的文本检测。输入文档首先经过确定性的格式规范化模块消除同形字、不可见字符和排版差异，再由长上下文双向编码器 Ettin-1B 与轻量级投影头将每个 token 映射到 48 维风格空间；随后在共享的 8 个人类锚点与 7 个生成器家族中心构成的几何空间内计算 token 级家族边界分数与聚合 AI 分数，并通过 Top-Quantile 池化在单次前向传播中同步输出文档级检测分数、家族归因、改写任务预测及 Viterbi 解码的 AI 片段定位，部署阶段则通过纯人类校准集设定阈值并支持免重训的新家族中心注册。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入文本"] --> B["格式规范化与表面不变性<br/>清除同形字/不可见字符/排版"]
    B --> C["Ettin-1B 编码器 + 48 维投影头<br/>提取 token 风格表征"]
    C --> D["共享多锚点人类风格空间与家族均衡检测<br/>8 个人类锚点 vs 7 个家族中心"]
    D --> E["Top-Quantile 池化与单次前向多任务输出<br/>文档检测/家族与任务归因/Viterbi 片段定位"]
    E --> F["纯人类阈值校准与免重训新家族注册<br/>人类分位数定阈值 + 64 样本注册新中心"]
    F --> G["最终判决与多粒度归因结果"]
```

### 关键设计

**1. 格式规范化与表面不变性：切断排版与字符级伪相关攻击**

现有检测器极易受同形字替换、零宽空格、空白符改动以及 Markdown 标记等表面扰动影响，导致人类文本在不同格式下误报率剧增，或使 AI 文本轻易逃逸。MELD 在编码前引入确定性的规范化映射，统一替换视觉同形字、剥离不可见字符与标记语法并折叠空白符。对于所有建模的格式变换，先规范化再施加格式的操作满足幂等吸收性质 $R_k \circ R_j = R_k$，因此同一文本的任意重排版版本都会折叠为完全一致的规范化文本并获得零差异分数，无需像群等变方法那样显式构造群结构。

在 484,396 次格式组合测试中该方法实现零违例，完全吸收了 RAID 中的同形字与零宽字符攻击。为了防止模型在未启用规范化时仍依赖格式捷径，训练阶段还对 15% 的样本施加格式一致性损失，并对双类样本同步施加随机换行、Markdown 增删与轻度拼写微调，迫使编码器聚焦于写作风格而非排版表面特征。

**2. 共享多锚点人类风格空间与家族均衡检测：防止稀有与未见生成器被聚合目标淹没**

单一二分类头把所有生成器混为同一个正类，容易被高频模型主导，无法显式刻画不同家族的风格边界。MELD 采用支持 8192 上下文、隐藏维度 1792 的 ModernBERT 架构编码器 Ettin-1B，仅外接一个占骨干参数不足 0.01%（87,134 参数）的线性投影与 LayerNorm 头，将每个 token 映射到 48 维风格空间。该空间内维护 8 个可学习的人类锚点（用于覆盖学术、新闻、评审等多元人类文风）和每个生成器家族 1 个中心（将 78 个训练模型标签归并为 7 大家族），亲和度定义为带可学习温度的负平方距离，家族中心额外配备可学习偏置。

每个 token 对特定家族的边界分数等于它到该家族中心的亲和度减去它到最近人类锚点的亲和度，并裁剪到 $[-\kappa, \kappa]$（$\kappa=30$）以限制极端 token 的单点影响，再通过 log-sum-exp 聚合为综合 AI 分数：

$$s_{\ell g} = \operatorname{clip}\!\left(\varphi^{\mathrm{g}}_{g}(u_{\ell}) - \max_{k \le M}\varphi^{\mathrm{h}}_{k}(u_{\ell}), -\kappa, \kappa\right), \quad c_{\ell} = \tau_{\mathrm{agg}}\,\operatorname{LSE}_{g \le G}\!\left(s_{\ell g}/\tau_{\mathrm{agg}}\right)$$

训练时每个家族独立与批内全部人类样本组成类别均衡的二元交叉熵损失，并对所有家族取等权平均，确保样本较少的家族（如 Claude）与主流家族享有同等优化权重，从而迫使表征空间同时拉开人类与各家族以及不同家族之间的几何距离。

**3. Top-Quantile 池化与单次前向多任务输出：抗局部稀释并统一多粒度归因**

真实文档常为「人机混合」或仅局部经过 AI 润色，简单的全篇均值池化会被大量人类 token 稀释信号。MELD 对所有有效 token 的分数取前 $\rho=25\%$ 最高分数的均值（Top-Quantile Mean, $\operatorname{TQM}_{\rho}$）作为文档级家族分数与综合检测分数。这种多实例池化仅依赖文档级标签就能聚焦最像 AI 的片段，同时作者在理论上证明：修改至多 $m$ 个 token 分数对文档最终分数的影响严格有界，不超过 $2\kappa m / \lceil \rho n \rceil$（Proposition 1），从机制上增强了对局部扰动的鲁棒性。

同一风格空间内还并行学习了 6 个改写任务中心（generate、polish、paraphrase、humanize、summarize、expand），沿用相同的 Top-Quantile 池化输出任务归因分数；此外基于所有锚点与中心的 log-sum-exp 亲和度均值给出能量分数 $S_{\mathrm{energy}}$，用于识别远离已知分布的样本。在推理阶段无需额外片段级监督，直接以零边界基准 $\tau_{\mathrm{agg}}\log G$ 构造发射分数并配合转移代价为 4 的二状态 Viterbi 解码器，即可在单次前向传播中切分出文档中的人类与 AI 片段并给出对应家族与任务归因。

**4. 纯人类阈值校准与免重训新家族注册：面向真实部署的低成本演进**

检测器在不同领域、文体和长度分布下的误报率可能漂移，且新大语言模型不断涌现，频繁收集全量数据重训成本高昂。MELD 将目标误报率阈值定义为代表性人类校准集上的分数分位数（默认基于 9 类人类文体的 22,190 条样本存入权重），迁移到新业务域时只需收集该域的纯人类文本重新计算分位数，完全无需目标 AI 样本。

面对未见的新生成器家族，MELD 支持免梯度更新的少样本注册：仅需约 64 篇（最少 8 篇）该家族样本文档，计算其平均风格向量 $\mu$ 与平均离散度 $\varsigma$，沿远离最近人类锚点 $a_{k^*}$ 的方向推开后再向已有家族中心均值 $\bar{p}$ 适度收缩，即可得到新家族中心：

$$p_{G+1} = (1 - \lambda_{\mathrm{s}})\left[\mu + \alpha \varsigma \frac{\mu - a_{k^*}}{\lVert \mu - a_{k^*} \rVert}\right] + \lambda_{\mathrm{s}} \bar{p}$$

其中 $\alpha=1.5$、$\lambda_{\mathrm{s}}=0.1$，新偏置取已有家族偏置的中位数。整个过程在单卡数秒内完成，不改动编码器、人类锚点和任何旧家族测试，且只要新家族在人类文本上的边界低于原有综合分数 $\delta$，引起的分数增量呈指数级有界 $\tau_{\mathrm{agg}} e^{-\delta/\tau_{\mathrm{agg}}}$（Proposition 2）。

### 损失函数 / 训练策略
MELD 的总训练目标由四项损失加权组成：等权平均的类别均衡家族二元检测损失 $\mathcal{L}_{\mathrm{fam}}$（正类标签平滑 $\varepsilon=0.02$）、AI 样本上的 7 分类家族归因交叉熵 $\mathcal{L}_{\mathrm{famCE}}$、6 分类改写任务交叉熵 $\mathcal{L}_{\mathrm{op}}$，以及在 15% 样本上对同一文本两种随机排版原始分数之差施加的 Huber 格式一致性损失 $\mathcal{L}_{\mathrm{null}}$：

$$\mathcal{L} = \mathcal{L}_{\mathrm{fam}} + 0.15\,\mathcal{L}_{\mathrm{op}} + 0.15\,\mathcal{L}_{\mathrm{famCE}} + 0.10\,\mathcal{L}_{\mathrm{null}}$$

数据构建是另一关键支柱：完整训练混合语料达 10.30M 样本（覆盖 78 个原始生成器标签、9 类人类文体，并针对评估集去除 104,660 条近重复样本），其中包含作者基于 2021 年以前 3.09M 篇 arXiv LaTeX 源码构建的 3.07M 配对科学改写语料（含 1,476,558 对配对样本，经去重留存 1,246,160 对）。改写时用占位符严格保留原始公式与引用键，覆盖 9 种操作（映射到 6 个训练任务），使同一主题、领域、章节角色与长度区间下同时存在人类与 AI 版本，迫使模型学习「如何写」而非「写什么」。训练采用定 token 预算的长度分桶批次（单篇最长 8192 token，每批 50% 人类样本），使用 AdamW（编码器学习率 $4.5\times 10^{-5}$，投影头 $6\times 10^{-4}$，余弦退火）在 8 张 L40 GPU 上完成 1 个 7.06M 采样 epoch 的联合微调。

## 实验关键数据

### 主实验
在 RAID 公开榜单（Table 1）上，MELD 在所有开源检测器中排名第一，且在含攻击全场景下综合表现追平甚至小幅超越最强商业闭源检测器（AUROC/TPR@5%/TPR@1% 均值较次优开源高 6.3 个点，较最高商业产品高 0.4 个点）。

| 检测器 | 类别 | RAID 全场景 AUROC | RAID 全场景 TPR@5%FPR | RAID 全场景 TPR@1%FPR | RAID 无攻击 TPR@1%FPR |
|--------|------|-------------------|-----------------------|-----------------------|-----------------------|
| Grammarly | 商业闭源 | **99.87** | 99.47 | 98.21 | **99.69** |
| QuillBot | 商业闭源 | 99.62 | 99.62 | 98.10 | 99.24 |
| GPTZero | 商业闭源 | 99.25 | 97.24 | 92.93 | 95.72 |
| ModernBERT-Detect | 开源 | 97.65 | 94.14 | 88.23 | 98.18 |
| RADAR | 开源 | 81.92 | 63.91 | 43.12 | 48.09 |
| GLTR | 开源 | 70.90 | 51.48 | 36.48 | 45.57 |
| **MELD (ours)** | **开源** | 99.82 | **99.78** | **99.24** | 99.40 |

在 6 个完全未进入训练集的留出基准（Table 2）及作者构建的前沿模型零样本基准 MELD-eval（Table 3，含 GPT-5.4-Mini、Gemini-3-Flash、Claude-Haiku-4.5、Qwen-3.6-Plus 四模型，7,862 人类样本、31,448 干净与 188,688 攻击 AI 样本）上，MELD 在 5/6 数据集上持平或超过所有基线，并在 MELD-eval 上零样本达到 99.7% TPR@1%FPR。

| 检测器 | HC3 AUROC | MAGE AUROC | M4GT AUROC | Ghostbuster AUROC | DetectRL AUROC | MELD-eval AUROC | MELD-eval TPR@1%FPR |
|--------|-----------|------------|------------|-------------------|----------------|-----------------|---------------------|
| Fast-DetectGPT | 99.1 | 57.1 | 65.9 | 92.6 | 73.0 | 70.5 | 17.0 |
| Binoculars | 79.4 | 60.7 | 57.3 | 75.4 | 64.8 | 45.2 | 0.6 |
| RoBERTa-ChatGPT | **100.0** | 56.7 | 53.5 | 73.5 | 75.8 | 38.6 | 0.8 |
| RADAR | 55.0 | 61.2 | 71.7 | 73.4 | 76.5 | 76.1 | 1.3 |
| Human-as-Outlier | 99.3 | 98.0 | 76.1 | 94.0 | 87.7 | 65.8 | 1.6 |
| RepreGuard | 95.2 | 47.3 | 75.9 | 89.0 | 69.4 | 93.9 | 34.2 |
| ModernBERT-Detect | 98.6 | 97.9 | 76.9 | 94.8 | 87.9 | 99.7 | 95.5 |
| **MELD (ours)** | 99.90 | **99.1** | **77.5** | **99.4** | **99.8** | **99.90** | **99.7** |

此外，在训练集中完全缺席的 DeepSeek 家族（DeepSeek-V4-Flash / Pro）上，MELD 零样本 AUROC 均达 99.9，TPR@1%FPR 分别为 98.0% 与 98.3%；在 8,400 条验证样本上 7 家族归因 Top-1 准确率达 91.9%，6 类改写任务 Top-1 准确率达 95.6%。

### 消融实验
在固定语料与训练预算的 12,000 条验证子集上进行单组件消融（Table 9），同时比较「移除配对结构（unpaired）」与「保持配对但等量缩减 12% 数据（half pairs）」以剥离配对结构与数据量的独立贡献。

| 配置 | AUROC | TPR@1%FPR | 家族归因准确率 | 原始最差格式 FPR | 规范化后 FPR | SAR | 任务准确率 |
|------|-------|-----------|----------------|------------------|--------------|-----|------------|
| **MELD (full)** | **99.80** | **98.25** | **90.9** | **1.61%** | 0.54% | **144.8** | **95.6** |
| w/o 家族交叉熵 ($\mathcal{L}_{\mathrm{famCE}}$) | 99.52 | 96.10 | 62.6 | 2.15% | 0.54% | 121.9 | 94.9 |
| w/o 格式一致性 ($\mathcal{L}_{\mathrm{null}}$) | 99.61 | 96.84 | 89.7 | 8.60% | 0.54% | 57.8 | 95.1 |
| w/o 任务交叉熵 ($\mathcal{L}_{\mathrm{op}}$) | 99.70 | 97.45 | 89.9 | 1.61% | 0.54% | 131.2 | — |
| 无配对语料 (unpaired corpus, -12%) | 99.23 | 94.62 | 88.4 | 2.15% | 0.54% | 88.4 | 92.7 |
| 半数配对对照 (half pairs, -12%) | 99.58 | 96.71 | 89.8 | 2.15% | 0.54% | 118.6 | 93.8 |

### 关键发现
- **配对改写结构贡献最大**：在剔除同等规模（约 12%）训练数据后，破坏源-改写配对结构使 TPR@1%FPR 从 98.25% 骤降至 94.62%（-3.63%），而保留配对的等量缩减对照仍有 96.71%，说明「同内容双标签对照」本身是驱动模型学到写作过程特征的核心因素。
- **格式一致性与规范化互补**：去掉 $\mathcal{L}_{\mathrm{null}}$ 后，关闭规范化时的最差格式误报率从 1.61% 飙升至 8.60%，表面归因比 SAR 从 144.8 跌至 57.8；在 400 对留出 arXiv 跨 8 种格式测试（Table 4）中，MELD 未规范化时 SAR 达 31.7（ModernBERT-Detect 仅 0.9，即排版改动对分数的影响大于 AI 改写本身），开启规范化后全部检测器的最差格式误报率均压至 0.8%–1.0%。
- **多锚点与 Top-Quantile 池化不可替代**：在无需重训的几何消融中，将 8 个人类锚点减为 1 个会导致人类校准集分数中位数从 -5.5 暴涨至 +2.2（过零比例从 0.8% 升至 100%）；将 Top-Quantile 池化换为均值池化，在仅含 10% AI 文本的混合文档上 AUROC 下降 1.3 个点。
- **大规模科学文献实证（590 万篇，2016–2026）**：2016–2022 年 arXiv 章节标记率稳定在 0.8%–1.5%，2023 年起显著攀升（2023 年 4.1% → 2024 年 10.5% → 2025 年 23.0% → 2026 年 1–7 月 25.4%），其中超过 98% 的标记文本被归类为润色或改写而非从零生成；结论、讨论与相关工作偏移最大（+1.6 至 +3.4 SD），2025 年 ICLR 审稿总结标记率达 38.6%（为同期 arXiv 的 1.7 倍），且摘要得分最高十分位的投稿在 ICLR 2024/2025 中录用率明显低于前九个十分位。

## 亮点与洞察
- **表面归因比（SAR）量化检测器的「看排版还是看文风」**：作者提出的 $\mathrm{SAR}=\mathrm{median}|\Delta_p|/\mathrm{median}|\Delta_s|$ 无需访问模型内部，直接对比内容对齐的 AI 改写得分变化与纯格式变换得分变化。这一黑盒行为诊断指标揭示了 ModernBERT-Detect 等强基线「高 AUROC 却低格式稳定性（SAR=0.9）」的隐蔽缺陷，可直接迁移用于任何文本分类或安全审核模型的鲁棒性审计。
- **共享多锚点人类空间配合家族均衡目标的几何解耦**：用 8 个人类锚点刻画多文体人类分布、用每家族一个中心做对数似然比式的边界对比，使表征空间中生成器类间/类内距离比达到 2.2（最优基线仅 0.7），攻击下的源内/源间距离比压缩到 0.14（次优基线 0.62），既防止稀有家族被淹没，又天然解锁了免重训的少样本新家族注册与零监督 Viterbi 片段定位。
- **严格控制混杂因素的配对科学改写语料构建**：通过限定 2021 年前 arXiv 论文、占位符无损还原公式与引用、以及对换行符和 Markdown 做双类对齐增强，系统性地移除了话题、领域和 TeX 排版等捷径信号，为低误报率下的跨模型泛化提供了可复用的数据构造范式。

## 局限与展望
- **语言与任务范围受限**：当前训练与评测仅覆盖英文全篇 AI 生成或 AI 编辑文档，多语言文本、代码混合文档以及极短文本（192 词以下在验证集上名义 1% 阈值对应 5.5% 误报率）仍需专门数据与校准支持。
- **阈值跨分布不可直接复用**：虽然纯人类校准简化了适配，但论文明确指出存储的默认阈值无法在不同领域、文体和文本长度间保持固定误报率，实际部署仍需针对目标人群收集代表性人类文本进行本地重校准；此外对专家深度润色的混合文本（Beemo 基准 AUROC 81.77）和 2019 年早期生成文本（TuringBench AUROC 80.1）仍有明显提升空间。
- **未见家族的归因过自信问题**：在完全未见过的 DeepSeek-V4 上，虽然二分类检测达到 99.9 AUROC，但家族归因头仍会将 67%–82% 的样本高置信度错分给 OpenAI GPT 或 Qwen（即使设置 margin>2 仍仅拒识 22%–29%）；未来可结合能量分数 $S_{\mathrm{energy}}$ 做显式未知家族拒识，并在检测到分布漂移时自动触发少样本注册流程。

## 相关工作与启发
- **vs ModernBERT-Detect / RoBERTa 监督检测器**：传统监督检测器同样微调双向编码器，但采用单一聚合二分类头，既无法输出家族与任务归因，也在格式扰动下极不稳定（ModernBERT-Detect 的 SAR 仅 0.9、最差格式 FPR 7.7%）；MELD 通过多锚点风格空间、家族均衡损失与格式规范化，在 RAID 全场景 TPR@1%FPR 上领先 ModernBERT-Detect 超过 11 个百分点（99.24% vs 88.23%）。
- **vs Fast-DetectGPT / Binoculars 等免训练参考模型方法**：免训练方法利用参考 LM 的似然曲率或交叉困惑度，部署门槛低但严重依赖参考模型覆盖度，在前沿新模型 MELD-eval 上 TPR@1%FPR 崩塌至 0.6%–17.0%；MELD 需要大规模监督训练，但在未见前沿模型和对抗改写下展现出压倒性的低误报召回优势（99.7%）。
- **vs Human-as-Outlier / RepreGuard 等表征与单类检测方法**：这类方法从表征几何或 OOD 角度切入，在 MAGE、Ghostbuster 等旧基准上表现不俗，但在新前沿模型 MELD-eval 上 TPR@1%FPR 仅 1.6% 与 34.2%；MELD 将共享人类多锚点建模与多家族显式对比相结合，在保持强 OOD 检测能力的同时兼顾细粒度归因与可扩展注册。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将多家族均衡假设检验、共享多锚点人类风格空间、幂等格式规范化与免重训注册优雅整合，SAR 诊断指标也很有洞察。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 RAID 公开榜单、6 个留出基准、自建前沿基准 MELD-eval、未见 DeepSeek 家族、表征几何分析、完备消融以及 590 万篇科学文献的严谨实证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰克制，理论命题（有界影响与注册稳定性）与实证分析相互印证，对局限性与校准前提交代非常诚实。
- 价值: ⭐⭐⭐⭐⭐ 开源模型在 RAID 上追平商业闭源检测器，纯人类校准、单次前向多任务输出和少样本注册都直击真实部署痛点，实用与学术价值兼备。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ECCV 2026\] Multi-Task Bayesian In-Context Learning](../../ECCV2026/aigc_detection/multi_task_bayesian_in_context_learning.md)
- [\[ICLR 2027\] Relative Patch Response Learning for Generalizable AI-Generated Image Detection](relative_patch_response_learning_for_generalizable_ai-generated_image_detection.md)
- [\[ICLR 2027\] Verus-Insight: Towards Explainable Artifact Detection in AI-Generated Videos](verus-insight_towards_explainable_artifact_detection_in_ai-generated_videos.md)
- [\[ICLR 2027\] IVT-Guard: All-in-One Reasoning Model for AI-Generated Content Detection](ivt-guard_all-in-one_reasoning_model_for_ai-generated_content_detection.md)
- [\[ICLR 2027\] Tokens Change, Structure Endures: Spectral Watermarking for Generated Speech](tokens_change_structure_endures_spectral_watermarking_for_generated_speech.md)

</div>

<!-- RELATED:END -->
