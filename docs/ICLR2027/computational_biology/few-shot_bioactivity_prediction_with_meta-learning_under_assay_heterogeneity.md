---
title: >-
  [论文解读] Few-Shot Bioactivity Prediction with Meta-Learning under Assay Heterogeneity
description: >-
  [ICLR 2027][计算生物][少样本生物活性预测] 本文系统证实了元训练任务异质性会显著削弱少样本生物活性预测的元学习性能，并提出 MetaHeta 框架，通过将相关实验的辅助数据作为条件输入并结合精确上下文自注意力与 FAVOR+ 线性辅助自注意力，在 ChEMBL（FS-Mol）与 BindingDB 回顾性贝叶斯优化中取得全面领先。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "少样本生物活性预测"
  - "元学习"
  - "实验异质性"
  - "神经过程"
  - "线性注意力"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Few-Shot Bioactivity Prediction with Meta-Learning under Assay Heterogeneity

**会议**: ICLR 2027  
**arXiv**: [2610.07079](https://arxiv.org/abs/2610.07079)  
**OpenReview**: [https://openreview.net/forum?id=1kO8b2U6Uj](https://openreview.net/forum?id=1kO8b2U6Uj)  
**领域**: 计算生物  
**关键词**: 少样本生物活性预测, 元学习, 实验异质性, 神经过程, 线性注意力  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity/](https://papernotes.org/ICLR2027/computational_biology/few-shot_bioactivity_prediction_with_meta-learning_under_assay_heterogeneity/)  

## 一句话总结
本文系统证实了元训练任务异质性会显著削弱少样本生物活性预测的元学习性能，并提出 MetaHeta 框架，通过将相关实验的辅助数据作为条件输入并结合精确上下文自注意力与 FAVOR+ 线性辅助自注意力，在 ChEMBL（FS-Mol）与 BindingDB 回顾性贝叶斯优化中取得全面领先。

## 研究背景与动机
在早期药物发现中，准确预测候选化合物在生物实验（assay）中的活性是筛选先导化合物的核心环节。由于湿实验测定成本高昂，单个实验往往只有极少量观测样本，天然处于少样本学习（few-shot learning）场景。为缓解数据稀缺，元学习（meta-learning）被广泛用于在多个实验间共享结构信息而不直接混拼原始测量值，代表方法包括梯度适应类的 MAML、深度核高斯过程类（如 ADKF-IFT、DKT）以及基于注意力机制分摊推理的神经过程（如 TNP 与 PFN）。

然而，大规模生物活性数据库（如 ChEMBL、BindingDB）中的实验在靶点蛋白、实验条件、终点指标（如 $K_i$、$\mathrm{IC}_{50}$、$K_d$）与测定方案上高度异质。从贝叶斯视角看，标准元学习模型在高度异质的元数据集上训练出的单一共享先验会过于宽泛，导致面对新实验时仅靠极少量的任务内上下文样本（如 4 到 32 个分子）无法将后验有效集中到目标实验对应的函数分布上。先前研究也观察到，许多经典元学习方法在真实生物活性数据上甚至不如忽略上下文、直接全库池化训练的简单基线（Frequent Hitters），但实验异质性究竟如何系统性影响元学习表现、以及如何在不牺牲计算效率的前提下引入相关实验信息，此前缺乏受控验证与可扩展架构。

本文首先在基于激酶系统发育树构建的受控半合成基准上证实，随着元训练任务异质性增加，几乎所有主流元学习方法的性能都会持续恶化。基于这一发现，作者不再试图用单一全局先验覆盖所有实验，而是将实验分布建模为潜在实验机制（latent assay regimes）的混合。**核心 idea：提出 MetaHeta 框架，在预测目标实验活性时额外以相关辅助实验数据集为条件，灵活利用靶点同一性、同源关系或自然语言实验描述相似度检索辅助数据，并通过共享参数的双路 TNP 架构（上下文精确注意力 + 辅助数据 FAVOR+ 线性注意力）实现面向大规模辅助集的高效精确推断。**

## 方法详解

### 整体框架
MetaHeta 将每个生物实验 $\tau$ 建模为分子表示空间到连续活性值的回归任务，目标是在给定少量任务内上下文集 $\mathcal{D}^C$ 与若干相关辅助实验数据集 $\mathcal{D}^{\mathrm{aux}}$ 的条件下，输出目标分子 $X^T$ 的高斯预测分布 $p_\theta(Y^T \mid X^T, \mathcal{D}^C, \mathcal{D}^{\mathrm{aux}})$。整体流程分为三个阶段：首先根据当前可用的先验知识（靶点身份、同源蛋白家族或实验文本描述嵌入）为目标任务检索并规范排序辅助实验集；随后将上下文点、活性掩码置零的目标点以及带任务来源标识的拼接辅助点通过共享 MLP 映射为统一嵌入；最后送入多层耦合的 Transformer 神经过程编码器进行信息交互，并由解码 MLP 输出均值场高斯分布的均值与方差。当目标任务检索不到辅助数据时，模型自动跳过辅助分支，退化为标准 TNP。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    IN["目标任务上下文集、目标分子<br/>与元数据集实验池"] --> A["灵活的实验相关性检索<br/>靶点/同源关系/PubMedBERT 描述"]
    A --> B["带任务来源标识的共享嵌入<br/>拼接辅助集并规范排序，目标 y 置 0"]
    subgraph ENC["双路参数共享混合注意力编码器"]
        direction TB
        C1["辅助分支：FAVOR+ 线性自注意力"]
        C2["上下文分支：精确 Softmax 自注意力"]
        C3["上下文→辅助交叉注意力<br/>与目标→上下文交叉注意力"]
        C1 --> C3
        C2 --> C3
    end
    B --> C1
    B --> C2
    C3 --> OUT["输出解码 MLP<br/>均值场高斯预测分布"]
```

### 关键设计

**1. 灵活的实验相关性检索：用辅助实验收紧异质先验**

标准元学习在异质元数据集上学习单一混合先验，小样本上下文难以定位目标任务所属子分布。作者依据分层潜在机制模型指出，只要辅助数据集与目标任务来自同一潜在实验机制（或通过共享蛋白家族层级关联），在期望意义下，以辅助数据为条件的后验预测分布与真实分量后验之间的 KL 散度不会大于仅依赖任务内上下文的情形：

$$\mathbb{E}_{\xi_{\mathrm{family}},\xi_{\mathrm{prot}},\mathcal{D}^C,\mathcal{D}^{\mathrm{aux}}}\!\left[\mathrm{KL}\!\left(p_{\xi_{\mathrm{prot}}}(y \mid x,\mathcal{D}^C)\,\|\,p(y \mid x,\mathcal{D}^C,\mathcal{D}^{\mathrm{aux}})\right)\right] \le \mathbb{E}_{\xi_{\mathrm{family}},\xi_{\mathrm{prot}},\mathcal{D}^C}\!\left[\mathrm{KL}\!\left(p_{\xi_{\mathrm{prot}}}(y \mid x,\mathcal{D}^C)\,\|\,p(y \mid x,\mathcal{D}^C)\right)\right]$$

在实际构造辅助集时，MetaHeta 支持三种渐进放宽的相关性定义：当靶点已知且数据充足时，按分子输入 5-最近邻 Tanimoto 相似度降序选取同靶点实验；面对研究匮乏的新靶点时，依据 Proposition 1 从同源蛋白家族（如用 EPHA 辅助 EPHB）抽取辅助实验；而在靶点信息缺失或难以对齐的真实数据库场景下，则用 PubMedBERT 对实验自然语言描述编码，计算余弦相似度 $s_{\tau,\tau'}$，保留所有满足 $s_{\tau,\tau'} \ge \gamma$ 的高相似实验（每任务最多 5 个辅助实验，每个最多下采样至 512 条观测）。这种检索接口与下游网络解耦，既能利用生物学先验，也能在仅有非结构化实验文本时工作。

**2. 带任务来源标识的共享嵌入：无瓶颈拼接多辅助集并保持置换不变性**

在真实应用中，不同任务拥有的辅助实验数量波动很大，甚至可能为空。如果为辅助数据单独分配专属编码参数，空辅助集样本会导致这些参数频繁缺失梯度更新；而如果直接把多个辅助实验的分子混拼在一起，模型又会混淆不同实验的标度与测定偏差。为此，MetaHeta 让上下文点、目标点（活性值掩码置零）与辅助点共享同一个输入 MLP，同时为每条观测附加一个 one-hot 任务来源指示向量 $e_j$，使多份辅助实验可以无歧义地拼接为一条序列，直接进行跨实验观测级交互，摆脱了 ICICL-TNP 依赖伪 token 压缩带来的信息瓶颈。

为了保证预测结果对辅助数据集排列顺序以及各数据集内部样本顺序均严格不变，作者在分配任务来源指示向量前对辅助集施加规范排序（例如按相关性或活性方差排序）。论文在 Proposition 2 中证明，只要固定推理时的随机特征采样，规范排序后的拼接序列在双向 FAVOR+ 自注意力与交叉注意力下满足严格的样本与数据集双重置换不变性。

**3. 双路参数共享混合注意力编码器：兼顾辅助集扩展性与上下文精确度**

辅助实验集合并后可能包含数千条观测，标准二次复杂度注意力开销过大；而任务内上下文集通常只有 4 到 32 个分子，正是刻画目标实验特异性的关键，绝不能为了提速而做粗粒度近似。MetaHeta 在每一层编码器中并行维护上下文与辅助两条耦合分支，并让两路共享同一套注意力投影权重，但采用不同的自注意力算子：上下文分支保留标准精确 Softmax 自注意力，辅助分支则采用基于正交随机特征的线性时间注意力 FAVOR+。

由于 FAVOR+ 构造的正随机特征映射 $\phi(\cdot)$ 在期望上无偏逼近 Softmax 核，即 $\mathbb{E}[\phi(u)^\top \phi(v)] = \exp(u^\top v)$，两路分支共享投影参数在数学上对齐同一个底层注意力核，不会出现参数语义错位，且在辅助集为空时所有参数仍能通过上下文分支获得充分训练。完成各自自注意力后，上下文表示通过交叉注意力读取辅助表示中的先验信息，随后目标表示再对增强后的上下文做交叉注意力，最终送入单层解码 MLP 预测每个目标分子的高斯均值与标准差。

### 损失函数 / 训练策略
模型以最大化目标集上的期望对数似然（即最小化负对数似然 $\mathcal{L}_{\mathrm{NLL}} = -\log p_\theta(Y^T \mid X^T, \mathcal{D}^C, \mathcal{D}^{\mathrm{aux}})$）为端到端元训练目标。在受控激酶实验中，所有方法统一使用 1024 维半径 2 的 Morgan 指纹，MetaHeta 采用 6 层 128 维 8 头注意力、AdamW（学习率 $10^{-4}$、权重衰减 $0.01$、10% 余弦预热）、元批大小 32 训练 10 个 epoch。在 FS-Mol 真实基准上，分子输入采用 Hyformer 嵌入，网络扩展至 8 层 256 维 8 头注意力，学习率 $3\times 10^{-4}$、元批大小 16 训练 100 个 epoch，默认描述相似度阈值 $\gamma = 0.5$。针对少样本预测实验，作者为每个上下文规模 $|\mathcal{D}^C| \in \{4, 8, 16, 32\}$ 单独训练并验证对应模型，以按最低验证集 NLL 选出最优检查点；在回顾性贝叶斯优化中，则将训练上下文规模在 $\{4, \dots, 32\}$ 上均匀采样，以适配多轮迭代中观测集逐步增长的场景。

## 实验关键数据

### 主实验
在真实世界少样本生物活性基准 **FS-Mol**（基于 ChEMBL）上，作者使用出样本决定系数 $R^2_{\mathrm{os}}$（越高越好）与负对数似然 NLL（越低越好）评估 4 种上下文规模。MetaHeta 在 8 项指标-规模组合中拿下 7 项第一、1 项第二，并且是唯一在所有上下文规模下都击败 Frequent Hitters 的方法。

| 方法 | C=4 NLL ↓ | C=4 $R^2_{\mathrm{os}}$ ↑ | C=8 NLL ↓ | C=8 $R^2_{\mathrm{os}}$ ↑ | C=16 NLL ↓ | C=16 $R^2_{\mathrm{os}}$ ↑ | C=32 NLL ↓ | C=32 $R^2_{\mathrm{os}}$ ↑ |
|------|-----------|---------------------------|-----------|---------------------------|------------|----------------------------|------------|----------------------------|
| TNP | 7.406 | -0.070 | 2.381 | -0.048 | 1.537 | 0.153 | 1.303 | 0.199 |
| ICICL-TNP | 2.291 | 0.069 | 1.786 | 0.117 | 1.485 | 0.155 | 1.362 | 0.131 |
| ANP | 8.020 | -0.048 | 2.718 | -0.071 | 1.697 | 0.056 | 1.418 | 0.131 |
| CNP | 5.945 | -0.176 | 2.399 | -0.013 | 1.715 | 0.063 | 1.472 | 0.120 |
| ADKF-IFT | 22.605 | 0.060 | 4.509 | 0.110 | 2.235 | 0.173 | 1.582 | **0.265** |
| DKT | 37.880 | 0.022 | 6.682 | 0.068 | 3.075 | 0.148 | 2.059 | 0.224 |
| TabPFNv3 | - | 0.026 | - | 0.037 | - | 0.073 | - | 0.111 |
| TabICLv2 | - | -0.011 | - | -0.008 | - | -0.018 | - | 0.010 |
| ST-MAML | - | -0.048 | - | 0.043 | - | 0.061 | - | 0.062 |
| Frequent Hitters | - | 0.086 | - | 0.095 | - | 0.123 | - | 0.131 |
| RF-$\mathcal{D}^{\mathrm{aux}}$ | - | -0.228 | - | -0.196 | - | -0.194 | - | -0.213 |
| **MetaHeta** | **2.216** | **0.129** | **1.765** | **0.140** | **1.466** | **0.187** | **1.277** | 0.228 |

在跨同源靶点迁移实验中（仅在 EPHA 激酶核心任务上元训练，在未见过的 EPHB 激酶任务上测试，用 EPHA 作为辅助集），指标为相对真实 GP Oracle 的性能比值 $F_{\mathrm{NLL}}$ 与 $F_{R^2_{\mathrm{os}}}$（越接近 1 越好），MetaHeta 在所有上下文规模下均领先或持平所有基线，尤其在极小样本下优势悬殊：

| 方法 | C=4 $F_{\mathrm{NLL}}$ ↑ | C=4 $F_{R^2_{\mathrm{os}}}$ ↑ | C=8 $F_{\mathrm{NLL}}$ ↑ | C=8 $F_{R^2_{\mathrm{os}}}$ ↑ | C=16 $F_{\mathrm{NLL}}$ ↑ | C=16 $F_{R^2_{\mathrm{os}}}$ ↑ | C=32 $F_{\mathrm{NLL}}$ ↑ | C=32 $F_{R^2_{\mathrm{os}}}$ ↑ |
|------|--------------------------|-------------------------------|--------------------------|-------------------------------|---------------------------|--------------------------------|---------------------------|--------------------------------|
| TNP | 0.611 | -0.077 | 0.827 | 0.110 | 0.900 | 0.226 | 0.931 | 0.309 |
| CNP | 0.609 | 0.124 | 0.827 | 0.156 | **0.901** | 0.252 | 0.930 | 0.313 |
| ADKF-IFT | 0.262 | 0.028 | 0.760 | 0.079 | 0.882 | 0.174 | 0.925 | 0.282 |
| MAML | - | -0.101 | - | 0.108 | - | 0.257 | - | 0.314 |
| **MetaHeta** | **0.829** | **0.501** | **0.882** | **0.346** | **0.901** | **0.327** | **0.934** | **0.333** |

在 **BindingDB** 的 8 个专利来源实验回顾性贝叶斯优化（初始仅给 4 个低活性同骨架分子，LogEI 采样 10 轮）中，MetaHeta 平均排名 **1.875**（第二名 TabPFN 为 4.000，TNP 为 4.375，ICICL-TNP 为 5.000，单任务 GP 垫底为 7.750），且是唯一在全部 8 个实验中都成功检出前 5% 高活性化合物的方法。

### 消融实验
在 FS-Mol 上，作者系统消融了描述相似度阈值 $\gamma$、随机打乱辅助实验配对（MetaHeta-R）以及辅助集数量 $|\mathcal{D}^{\mathrm{aux}}|$ 对性能与推理速度的影响：

| 配置 | C=4 NLL ↓ | C=4 $R^2_{\mathrm{os}}$ ↑ | C=16 NLL ↓ | C=16 $R^2_{\mathrm{os}}$ ↑ | C=32 NLL ↓ | C=32 $R^2_{\mathrm{os}}$ ↑ | 说明 |
|------|-----------|---------------------------|------------|----------------------------|------------|----------------------------|------|
| MetaHeta ($\gamma=0.5$) | **2.216** | **0.129** | **1.466** | **0.187** | **1.277** | **0.228** | 完整模型（默认配置） |
| MetaHeta ($\gamma=0.7$) | 2.325 | 0.127 | 1.476 | 0.179 | **1.277** | 0.223 | 阈值收紧后小样本略降 |
| MetaHeta ($\gamma=0.8$) | 2.469 | 0.119 | 1.497 | 0.170 | 1.295 | 0.218 | 更多任务缺失可用辅助集 |
| MetaHeta ($\gamma=0.9$) | 4.423 | 0.098 | 1.585 | 0.151 | 1.422 | 0.204 | 大量任务无辅助集，NLL 明显恶化 |
| MetaHeta-R（随机配对） | 2.438 | -0.256 | 1.606 | 0.099 | 1.363 | 0.185 | 相关性失效导致 C=4 处 $R^2_{\mathrm{os}}$ 暴跌 |

### 关键发现
- **异质性确实会反噬元学习**：在受控激酶实验中，向 EPHA 核心集追加 5000 个同亚家族任务时，28 组方法-上下文组合中有 25 组 $F_{R^2_{\mathrm{os}}}$ 提升；但追加 5000 个其他酪氨酸激酶（TK）或非酪氨酸激酶（non-TK）任务后，分别有 24 组和 26 组性能下降，且 non-TK 造成的退化在 23 组对比中更严重。MetaHeta 即使在最异质的 EPHA+non-TK 环境下训练，表现也超过所有基线在最有利同质环境下的成绩。
- **相关性质量决定增益，简单拼数据有害**：MetaHeta-R 打乱辅助实验对应关系后，C=4 的 $R^2_{\mathrm{os}}$ 从 0.129 骤降至 -0.256，直接证明 PubMedBERT 文本描述相似度捕捉到了有预测价值的实验关联；同时 RF-$\mathcal{D}^{\mathrm{aux}}$ 在全部上下文规模下均为负值（约 -0.20），说明直接把相关实验数据与上下文混拼拟合传统模型会因实验系统偏差而失效。
- **单辅助集即显著提效，FAVOR+ 带来极低边际延迟**：仅引入 1 个辅助实验即可大幅抬升 $R^2_{\mathrm{os}}$，增加到 5 个辅助实验时主要进一步降低 NLL（校准不确定性）。虽然引入第 1 个辅助集使推理耗时增加约 2.3–2.5 倍，但之后每增加 1 个辅助集仅增耗时约 3 秒（从 1 个扩到 5 个仅增 20% 开销），处理 5 个辅助集的速度仍快于 ICICL-TNP 处理 1 个辅助集。
- **大上下文下保留精确注意力的价值**：当上下文从 16 增至 32 时，使用伪 token 压缩上下文的 ICICL-TNP 反而出现 $R^2_{\mathrm{os}}$ 下降（0.155 → 0.131），而保留精确自注意力的 MetaHeta 持续提升（0.187 → 0.228）；不过在 C=32 时，结合分子图特征与局部高斯过程适应的 ADKF-IFT 在点预测 $R^2_{\mathrm{os}}$ 上仍高于 MetaHeta（0.265 vs 0.228），而 MetaHeta 在概率校准（NLL）上优势显著（1.277 vs 1.582）。

## 亮点与洞察
- **用受控半合成基准解耦“数据量”与“异质性”**：作者用真实激酶筛选数据拟合 GP 后验并固定分子输入集合，仅替换生成活性的激酶 GP 来构造同质/跨亚家族/跨激酶组三种元训练机制，干净地排除了数据规模与化学空间差异的混杂因素，为“多任务不总是越好”提供了扎实证据。
- **共享权重的异构注意力设计（Exact + FAVOR+）**：利用 FAVOR+ 对 Softmax 核的无偏近似特性，在上下文与辅助两条分支之间共享同一套注意力投影权重，既解决了辅助集可能为空导致的参数欠训练问题，又避免了长辅助序列的二次计算瓶颈，是神经过程处理多尺度上下文的可复用范式。
- **从生物学层级到自然语言描述的统一检索视角**：在靶点标注缺失的真实筛选库中，用领域语言模型（PubMedBERT）编码实验方案文本以构建辅助集，使“实验相关性条件化”从理想化的同靶点设定平滑落地到真实 ChEMBL 与专利 BindingDB 数据，这一思路可直接迁移到材料性能测试、多中心临床检测等存在丰富实验元数据的小样本回归任务。

## 局限与展望
- **辅助数据集上限受 one-hot 维度固定**：由于模型用 one-hot 向量区分不同辅助实验来源，最大可容纳的辅助集数量在训练前即由输入维度锁定，无法在推理时无改动扩展（尽管实践中设较大上界并在推理时取子集可缓解）。
- **理论保证与真实启发式之间存在落差**：Proposition 1 依赖精确贝叶斯后验预测分布与条件独立假设，无法直接保证有限容量神经网络在有限元数据集与噪声文本描述检索下的严格单调提升。
- **未充分利用多模态靶点与多层级相关性**：当前文本描述检索仅依赖静态余弦相似度与单一阈值 $\gamma$，未来可引入蛋白序列/3D 结构嵌入、可学习检索器以及多层级系统发育相关性，并探索在上下文较大时与局部核适应方法结合以进一步提升点预测精度。

## 相关工作与启发
- **vs ICICL-TNP（Ashman et al., 2024）**：两者都通过耦合 TNP 分支引入辅助数据集来近似分量级后验，但 ICICL-TNP 使用 Perceiver 风格的伪 token 分别编码上下文与各辅助集，导致不同辅助集之间只能间接交互且上下文信息被压缩；MetaHeta 通过任务来源 one-hot 拼接与 FAVOR+ 线性注意力直接建模跨辅助集交互并保留上下文精确自注意力，速度更快且在 C=32 时不退化，代价是辅助集最大数量固定。
- **vs ADKF-IFT / DKT（Chen et al., 2023; Patacchiola et al., 2020）**：深度核高斯过程通过元学习共享特征与任务内精确 GP 推断在较大上下文（如 C=32）上具备很强的点预测拟合能力，但在极小样本（C=4/8）下不确定性估计严重失准（FS-Mol 上 NLL 高达 22.6 / 37.9）；MetaHeta 借助相关辅助实验收紧先验，在极低数据区和下游贝叶斯优化中表现出明显更好的校准度与采样效率。
- **vs ST-MAML 与混合元学习方法（Wang et al., 2022; Yao et al., 2019）**：传统异质元学习要么预设固定簇数，要么仅从稀缺上下文中推断任务隐变量；在生物活性预测中实验机制高度重叠且难以离散分簇，MetaHeta 改用外部相关实验数据作为显式条件信号，绕开了从 4 个样本反推任务簇的病态推断难题。
- **vs 表格基础模型（TabPFNv3 / TabICLv2）**：尽管通用表格基础模型在常规表格任务上表现出色，但在 FS-Mol 上因通用合成先验过于宽泛、缺乏分子与实验相关性先验而在极小样本下落后明显，凸显了领域特定相关性条件化的必要性。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 问题切入精准，将“实验异质性导致先验过宽”的直觉落到受控验证、层级理论分析与共享权重的精确+线性混合 TNP 架构上。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖受控激酶异质性、同源靶点迁移、ChEMBL 真实基准、BindingDB 回顾性贝叶斯优化以及阈值/随机配对/耗时消融，证据链完整。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑递进清晰，数学动机、架构权衡与实验设计交代清楚，附录细节翔实。
- 价值: ⭐⭐⭐⭐☆ 对早期药物发现的极少样本活性预测与贝叶斯优化具有直接实用价值，双路参数共享混合注意力设计也易于迁移到其他异质科学实验预测场景。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] CalibHyper: Chance-Corrected Relational Hypergraphs for Few-Shot Molecular Property Prediction](calibhyper_chance-corrected_relational_hypergraphs_for_few-shot_molecular_proper.md)
- [\[ICLR 2027\] Scalable Diffusion SBI for Compositional Inference under Simulator Misspecification](scalable_diffusion_sbi_for_compositional_inference_under_simulator_misspecificat.md)
- [\[AAAI 2027\] DiscoMol: A Novel Meta-Learning Framework for Discovering Training Rules of Molecular Property Predictors](../../AAAI2027/computational_biology/discomol_a_novel_meta-learning_framework_for_discovering_training_rules_of_molec.md)
- [\[ICLR 2026\] Meta-Learning Theory-Informed Inductive Biases using Deep Kernel Gaussian Processes](../../ICLR2026/computational_biology/meta-learning_theory-informed_inductive_biases_using_deep_kernel_gaussian_proces.md)
- [\[ICLR 2026\] Test-Time Adaptation without Source Data for Out-of-Domain Bioactivity Prediction](../../ICLR2026/computational_biology/test-time_adaptation_without_source_data_for_out-of-domain_bioactivity_predictio.md)

</div>

<!-- RELATED:END -->
