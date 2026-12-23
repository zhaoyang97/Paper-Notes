---
title: >-
  [论文解读] WOMBAT: Whitebox Oracle for Molecular Benchmarking and Attribution Testing
description: >-
  [ICLR 2027][可解释性][图神经网络] WOMBAT 构建了 14 个手工设定权重的白盒消息传递神经网络（MPNN），在数百万个真实 PubChem 分子上以 100% 经验准确率检测无环 SMARTS 化学模体，从而提供无模型-解释器歧义的精确归因真值，并据此定位和放大了 Integrated Gradients 与 PGExplainer 等主流事后解释器的具体失效机制。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "图神经网络"
  - "白盒预言机"
  - "分子归因评测"
  - "Integrated Gradients"
  - "PGExplainer"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# WOMBAT: Whitebox Oracle for Molecular Benchmarking and Attribution Testing

**会议**: ICLR 2027  
**arXiv**: [2610.00713](https://arxiv.org/abs/2610.00713)  
**OpenReview**: [https://openreview.net/forum?id=fPyMZ3IrSf](https://openreview.net/forum?id=fPyMZ3IrSf)  
**代码**: [https://github.com/gmum/wombat/](https://github.com/gmum/wombat/)  
**领域**: 可解释性  
**关键词**: GNN 可解释性, 白盒预言机, 分子归因评测, Integrated Gradients, PGExplainer  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing/](https://papernotes.org/ICLR2027/interpretability/wombat_whitebox_oracle_for_molecular_benchmarking_and_attribution_testing/)  

## 一句话总结
WOMBAT 构建了 14 个手工设定权重的白盒消息传递神经网络（MPNN），在数百万个真实 PubChem 分子上以 100% 经验准确率检测无环 SMARTS 化学模体，从而提供无模型-解释器歧义的精确归因真值，并据此定位和放大了 Integrated Gradients 与 PGExplainer 等主流事后解释器的具体失效机制。

## 研究背景与动机
图神经网络（GNN）已成为分子性质预测、虚拟筛选与药物发现的核心架构，但要确认模型依赖的是真实化学原理而非数据中的虚假捷径，必须借助事后可解释性（XAI）方法（如 GNNExplainer、PGExplainer、Integrated Gradients）定位关键子图。然而，真实分子数据上长期缺乏可靠的归因真值：以任务定义模体作为真值的评测范式（如 MUTAG、Benzene、B-XAIC）仍依赖黑盒训练模型，当解释器输出反常归因时，根本无法区分是解释器失效还是模型学到了捷径；而基于扰动的保真度（Fidelity）指标又可能把模型推入分布外输入区域，引入额外偏差。

为消除模型与解释器之间的归因歧义，Tttm（True-to-the-model）提出了用硬编码逻辑的白盒分类器来审计解释器的公理化思路，但其仅停留在抽象合成图的节点分类上，缺乏真实分子的化学复杂性与原子价态约束。另一方面，直接面向真实分子的基准（如 B-XAIC）虽包含大规模分子与负样本评测，却无法保证被解释的训练模型严格遵循预设模体规则。如何把白盒模型的精确可控性与真实分子图的化学真实性结合起来，是图 XAI 评测与诊断面临的核心空白。

本文选择将标准消息传递网络改造成可手工编排权重的逻辑电路，使每个白盒 MPNN 的决策规则在构造阶段即完全透明，且在大规模真实化学空间中可验证。**核心 idea：手工构造 14 个检测无环 SMARTS 模体的白盒 MPNN 并配合连续德摩根图读出函数，在数百万 PubChem 分子及 Tversky 困难负样本上验证零误判后，将其精确决策子图作为真值来基准评测并逐案诊断主流 GNN 解释器的失效机理。**

## 方法详解

### 整体框架
WOMBAT 的整体流程围绕「构造确定性化学预言机 → 精确评测与归因诊断」展开：首先从生物活性富集的 SMARTS 模体库中筛选 14 个无环子结构，并从 PubChem 过滤构建包含随机负样本与 Tversky 困难负样本的大规模验证集；随后通过手工设定消息权重与负偏置，将多层 MPNN 编排为逐层组合化学谓词的逻辑电路，并设计两种图级读出函数（$r_1$ 与 $r_2$）输出二值化预测；最后在正负样本双轨协议下评测 7 种事后解释器，并利用等价架构改写构造对抗性白盒，将罕见归因错误放大为可复现的机制案例。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["PubChem 分子库与<br/>4,860 个 KRFP SMARTS"] --> B["化学模体筛选与<br/>Tversky 困难负样本构建"]
    B --> C["逻辑电路式白盒 MPNN 与<br/>零基线掩码语义"]
    C --> D["连续德摩根图读出函数<br/>(r1 与 r2)"]
    D --> E["正负样本双轨归因评测与<br/>对抗性白盒诊断"]
    E --> F["解释器失效机理与<br/>诊断基准输出"]
```

### 关键设计

**1. 化学模体筛选与 Tversky 困难负样本构建：在真实分子上对齐 MPNN 表达能力并制造高难干扰**

标准 MPNN 在理论上难以通用地检测任意环结构，因此作者从 Klekota & Roth（2008）的 4,860 个生物活性 SMARTS 模体（其中 1,655 个无环，占 34.1%）中手工挑选了 14 个不同尺度的无环化学模体（最大模型 Pattern 3 需 7 层 MPNN），输入分子本身仍可包含任意环结构。为了与标准消息传递兼容，作者对含通配符的 SMARTS 放宽了邻居唯一性约束（并将 Pattern 3 和 5 的 `[NH]` 放宽为 `[N;H1,H2]`）；在 99,126 个样本中，原始与放宽版 SMARTS 的总体分歧率仅为 0.91%（Pattern 2、5、6 分歧较高，分别为 74.19%、29.41% 和 5.91%）。归因真值定义为所有匹配模体出现位置的节点并集（包含通配符或度数约束所需的邻居节点），无模体分子全标为 0。

验证集从 PubChem 全量 SMILES 经 RDKit 解析和最大价态过滤（C≤4、N≤4、O≤2、S≤6）后采样构建：每个模体最多采集 500 万正样本、500 万随机负样本以及 500 万困难负样本。困难负样本利用 ECFP4 指纹的 Tversky 指数（$\alpha=1, \beta=0$，阈值 $\ge 0.5$）筛选，即不含目标模体但共享至少一半活跃指纹比特的分子，专门用来逼迫模型和解释器区分局部高度相似的「伪模体」。

**2. 逻辑电路式白盒 MPNN 与零基线掩码语义：让消息传递精确执行化学谓词并天然适配归因基线**

每个非氢原子编码为 110 维向量（100 维原子序数 one-hot + 10 维连接氢原子数 one-hot），每条化学键编码为 4 维键型 one-hot（单键、双键、三键、芳香键）。手工设定权重矩阵 $W_{\mathrm{from}}, W_{\mathrm{to}}, W_e$ 后，节点 $v_i$ 发向 $v_j$ 的消息采用门控逐元素乘积，节点更新采用求和聚合加偏置与 ReLU 激活：

$$m_{ij} = \mathrm{ReLU}(x_i^T W_{\mathrm{from}}) \odot \mathrm{ReLU}(x_j^T W_{\mathrm{to}}) \odot \mathrm{ReLU}(e_{ij}^T W_e)$$

$$z_i = \mathrm{ReLU}\!\left(b + \sum_{v_j \in \mathcal{N}(v_i)} m_{ji}\right)$$

利用乘法门控与负偏置 $b$，网络可以精确实现「节点具备特征 $X$、经由键型 $Z$ 连接至少 $N$ 个特征 $Y$ 的邻居」的邻居计数逻辑；对于像 Pattern 4 中氮原子既可能连 3 个碳也可能连 4 个碳的情况，则通过拆分为两条互斥逻辑电路避免多倍消息引发误报。更重要的是，主测试套件中所有白盒均不含正偏置，一旦将某节点特征置零，其收发消息恒为零，在计算上完全等价于该节点从图中移除。这一「零基线掩码语义」保证了 Integrated Gradients 等方法使用全零基线时模型输出严格为 0，消除了基线选择不当带来的评测噪声。

**3. 连续德摩根图读出函数（$r_1$ 与 $r_2$）：消除最大池化的梯度路由偏差并打通 AUROC 与保真度**

经过最后一层 MPNN 后，若图中存在至少一个节点使其 $d$ 维输出特征全部严格为正，则判定分子包含目标模体。除了直观的最大池化读出 $r_1 = \max_{v_i \in V} \left(\prod_{j=1}^d \mathrm{ReLU}(x_{i,j})\right)$，作者重点提出了基于连续德摩根定律的读出函数 $r_2$：

$$r_2 = \mathrm{ReLU}\!\left(1 - \prod_{v_i \in V} \mathrm{ReLU}\!\left(1 - \prod_{j=1}^d \mathrm{ReLU}(x_{i,j})\right)\right)$$

内层连乘实现单节点特征的逻辑 AND，外层在未缩放的 one-hot 输入上将任意正激活精确压缩为二值输出 $\{0, 1\}$ 并实现全局逻辑 OR。相比 $r_1$，$r_2$ 既避免了输出无界干扰优化类解释器，又克服了 $\max$ 算子在分子含多个模体实例时只把梯度路由到单一实例的缺陷。作者还在附录 C 证明：在 $r_2$ 下，真实模体并集 $G_{\mathrm{GT}}$ 同时最大化 $\mathrm{Fidelity}^{+\mathrm{prob}}$（等于 1）并最小化 $\mathrm{Fidelity}^{-\mathrm{prob}}$（等于 0），且只要节点归因的 $\mathrm{AUROC}=1$，就必然存在阈值截断子图达到最优保真度（单模体情形下亦达到最优稀疏度）。

**4. 正负样本双轨归因评测与对抗性白盒诊断：从打分排名延伸到机制级失效复现**

归因评测集对每个模体最多抽取 10,000 个正样本和 10,000 个分层负样本（优先取最多 5,000 个 Tversky 困难负样本，不足由随机负样本补齐）。正样本上以逐分子宏平均 AUROC 和 Average Precision（AP）衡量模体节点排序能力（剔除全分子均为模体的样本）；负样本沿用 B-XAIC 的四分位距（IQR）均匀性检验，当且仅当分子中没有任何节点的归因分落在 $[Q_1 - 1.5\cdot\mathrm{IQR}, Q_3 + 1.5\cdot\mathrm{IQR}]$ 之外时判为通过。对于仅输出边重要性的解释器（如 PGExplainer），通过将节点关联边得分求和映射到节点级。

相比传统基准只停留在排行榜，WOMBAT 进一步利用「同一模体存在多种等价白盒实现」的性质构造诊断实验：针对 Pattern 12 手工构建了 4 个预测完全等价的白盒（原始版、pro-PGExplainer、anti-PGExplainer、以及通过 6 层冗余邻居激活 $C_i$ 在插值路径上制造梯度泄漏的 anti-IG），并额外用标准 PyG 的 `GINEConv` 层搭建了「氟+羰基」双模体白盒，以检验失效模式是否依赖特定自定义架构。

## 实验关键数据

### 主实验
所有 14 个白盒在各自超过 500 万负样本（及全部可用正样本）的 PubChem 验证集上，在阈值 0.5 下均取得 0 假阳、0 假阴的 100% 分类准确率。下表汇总了 7 种主流事后解释器在 14 个白盒上的正样本归因表现（数据来自原文表 2、表 S7、表 S8）及负样本 IQR 失败次数：

| 解释器 | Mean AUROC ($r_1$) | Mean AUROC ($r_2$) | Mean AP ($r_1$) | Mean AP ($r_2$) | 全完美模体数 ($r_1$ / $r_2$) | 负样本 IQR 失败数 |
|--------|--------------------|--------------------|-----------------|-----------------|------------------------------|-------------------|
| GNNExplainer | 0.534 | 0.536 | 0.402 | 0.404 | 0/14 / 1/14 | 0 / 140,000 |
| PGExplainer | 0.536 | 0.536 | 0.404 | 0.404 | 0/14 / 0/14 | 1 / 140,000 |
| Input × Gradient | 0.971 | 0.500 | 0.962 | 0.343 | 1/14 / 0/14 | 0 / 140,000 |
| Saliency | 0.972 | 0.500 | 0.963 | 0.343 | 1/14 / 0/14 | 0 / 140,000 |
| SubgraphX | 0.899 | 0.894 | 0.816 | 0.812 | 0/14 / 0/14 | N/A |
| SHAP Sampling (SVS) | 0.987 | 0.989 | 0.989 | 0.989 | 2/14 / 2/14 | 0 / 140,000 |
| Integrated Gradients (IG) | 0.971 | **0.999** | 0.962 | **0.999** | 1/14 / **11/14** | 0 / 140,000 |

注：AP 的随机基线均值为 0.343；SHAP Sampling 与 SubgraphX 因计算开销每类最多评测 100 个分子。全完美模体数指该模体所有正样本均达到 $\mathrm{AUROC}=1.0$。

### 消融实验
下表汇总了针对等价白盒实现改写（Pattern 12，读出函数 $r_2$）与标准 `GINEConv` 架构（氟+羰基任务，表 S2）的诊断性对照实验：

| 配置 / 白盒变体 | 测试解释器 | Mean AUROC | 完美归因率 ($\mathrm{AUROC}=1$) | 关键现象与说明 |
|-----------------|------------|------------|----------------------------------|----------------|
| Pattern 12 原始实现（1 层） | IG | 1.000 | 100.00% (9,999/9,999) | 常规实现下 IG 零失误 |
| Pattern 12 anti-IG（6 层冗余传播） | IG | 0.970 | **7.60%** | 决策函数完全等价，但冗余邻居依赖导致插值路径梯度泄漏 |
| Pattern 12 原始实现（1 层） | PGExplainer | 1.000 | <100%（2 正 1 负失败） | 学到 $A1 \Rightarrow B1$ 捷径，误归因甲酸根阴离子 |
| Pattern 12 pro-PGExplainer（2 层） | PGExplainer | 1.000 | **100.00%** | 将联合条件合并为单特征 $A2$ 后 MLP 无需学捷径 |
| Pattern 12 anti-PGExplainer（3 层） | PGExplainer | 0.983 | **5.00%** | 将激活扩散至碳的邻接节点，导致末层边特征歧义 |
| GINEConv 白盒（氟 + 羰基） | Saliency | 0.7884 | 0.03% (3/9,999) | 唯一有完美样本的方法，但氧原子归因属偶然梯度累积 |
| GINEConv 白盒（氟 + 羰基） | IG / Input×Grad | 0.7077 | 0.00% (0/9,999) | 无法归因纯拓扑依赖节点（氧零嵌入及氟邻居） |
| GINEConv 白盒（氟 + 羰基） | GNNExplainer | 0.7075 | 0.00% (0/9,999) | 仅归因氟原子与羰基碳，遗漏邻接拓扑原子 |
| GINEConv 白盒（氟 + 羰基） | PGExplainer | 0.5000 | 0.00% (0/9,999) | 训练坍缩为全零归因（负样本 IQR 1.0000 属平凡通过） |

### 关键发现
- **读出函数直接决定局部梯度法生死**：在 $r_1$ 下 Saliency 和 Input×Gradient 均能达到约 0.971 的平均 AUROC，但在理论性质更优的 $r_2$ 下骤降至 0.500（完全失效）。原因是 $r_2$ 的饱和特性导致局部梯度消失，暴露了不满足敏感性公理的局部梯度方法的根本短板，而路径积分法 IG 在 $r_2$ 下反升至 0.999。
- **Integrated Gradients 的路径瞬态梯度伪影**：即使在 $r_2$ 下，IG 仍在 Pattern 1（7,621/7,660）、Pattern 4（964/1,137，失败率约 15%）和 Pattern 5（29/31）上失手。追踪权重发现，非模体邻居原子虽然不影响 $r_2$ 的最终二值预测，但在插值接近决策边界（$\alpha \approx 0.96\text{--}0.98$）时会推高内部计数激活，产生短暂正梯度并在路径积分中被累积，从而错误压过真正的模体原子。
- **PGExplainer 与 GNNExplainer 的结构与优化双重瓶颈**：PGExplainer 依赖末层端点表示 $[z_i; z_j]$ 预测边重要性，而白盒末层绝大多数节点（含部分模体节点）激活为零，使模体边与无关边均收到 $[0;0]$ 输入，理论上即被上界锁死；即便在可区分的 Pattern 12 上，其 MLP 也因训练分布中 $A1 \Rightarrow B1$ 近似成立而学到捷径，在甲酸根阴离子上翻车。此外，两类优化解释器在 Pattern 14 上均极难收敛——PGExplainer 最优超参 7 次独立运行仅 1 次收敛，GNNExplainer 50,000 次随机超参搜索零成功，即便把乘法门控换成 $\min$ 缓和边界锐度也无济于事。
- **Shapley Value Sampling 对模体规模敏感**：SVS 在小模体上接近完美（Pattern 12、14 达 100%），但在大模体 Pattern 3 上默认 100 次采样仅 3/22（14%）完美，必须显著增加采样预算才能恢复排序。
- **标准 GINEConv 白盒暴露拓扑归因盲区**：在非连通双模体（F-* 与 C=O）上，所有特征掩码型解释器都漏掉了仅靠拓扑参与消息传递的氟邻居和零嵌入氧原子；同时负样本包含单一子模体时确实会抬高模型 logit，说明 IQR 均匀性不通过并不必然意味着解释器出错。

## 亮点与洞察
- **用「白盒逻辑电路 + 真实分子库」彻底解耦模型误差与解释器误差**：把 MPNN 权重手工编排成可逐层读懂的化学谓词，并在数百万 PubChem 分子上验证零误差，让研究者第一次能够在真实化学图上把「0.01% 的异常归因」精准追溯到具体某一层的某一条消息传播链。
- **从「现象观察」到「对抗性复现」的诊断闭环**：作者没有止步于报告 IG 在 Pattern 4/5 上偶发失误，而是通过分析 $\alpha \approx 0.98$ 处的瞬态梯度机制，反向构造出预测完全等价的 6 层 anti-IG 白盒，将 IG 完美率从 100% 打到 7.60%，这种「机理定位 → 最小反例构造」的方法论非常值得 XAI 评测工作借鉴。
- **连续德摩根读出与零基线掩码语义的工程巧思**：$r_2$ 用无 $\max$ 的连续逻辑 OR 规避多模体梯度垄断并建立 $\mathrm{AUROC}=1$ 到最优保真度的理论桥梁；全非正偏置设计确保特征置零严格等价于节点删除，这套白盒构造范式可迁移到图分类器鲁棒性测试、因果图归因或时序图 XAI 审计中。

## 局限与展望
- **局限于无环模体与人工定制架构**：受标准 MPNN 环检测能力限制，14 个模体排除了芳香环、杂环等药物化学中最核心的骨架，也未覆盖醇、伯胺、腈、脲等常见官能团；且主测试套件的白盒采用特制的乘法门控 MPNN，所暴露的失效模式在常规训练 GNN（如 GCN、GAT、Graph Transformer）中的发生频率仍是开放问题。
- **未做形式化验证与归因幅度校准评估**：白盒正确性依靠大规模经验验证而非 Lean 等形式化证明工具；同时评测核心聚焦于节点排序（AUROC/AP），正如作者在附录 C.3 指出，$\mathrm{AUROC}=1$ 仅保证存在完美截断阈值，并未衡量实际下游场景中无真值时的阈值选择难度与归因分数校准度。
- **未来改进方向**：可结合环感知架构（如子图 GNN 或显式环特征）将白盒库扩展至芳香族与杂环模体；针对 IG 的瞬态路径伪影，可在 WOMBAT 上直接验证自适应路径积分（如 Guided IG）或拓扑掩码型归因方法，并系统统计类似权重结构在真实训练分子 GNN 中的出现概率。

## 相关工作与启发
- **vs B-XAIC (Proszewska et al., 2025)**：B-XAIC 提供了 5 万真实分子、7 项任务及负样本 IQR 评测，但仍依赖训练后的黑盒 GNN，无法排除模型捷径学习导致的归因偏差；WOMBAT 沿用了其负样本评测思路，但用手工白盒 MPNN 彻底消除了模型侧不确定性，并将规模扩展至 14 项任务与数百万验证分子。
- **vs Tttm (Monti et al., 2024; Nerini et al., 2025)**：Tttm 首创用硬编码逻辑的白盒模型做「忠实于模型」的公理化 XAI 审计，但局限在合成图的节点分类；WOMBAT 将这一白盒范式推进到真实化学分子的图级分类，结合了 SMARTS 化学语义与 Tversky 困难负样本。
- **vs MUTAG / Benzene / Fluoride-Carbonyl**：这些经典分子 XAI 基准任务数少、规模小且同样受限于黑盒训练；WOMBAT 不仅提供更大规模的确定性预言机，还受 Fluoride-Carbonyl 启发构建了 `GINEConv` 双模体白盒，揭示了非连通子图与零嵌入拓扑节点对现有解释器的共同挑战。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将手工白盒 MPNN 逻辑电路与百万级真实 PubChem 分子结合，把图 XAI 基准从黑盒排行榜推进到机理级诊断工具。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 14 个模体、超 500 万负样本验证、7 种解释器、双读出函数，以及等价变体与 GINEConv 深度消融分析。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定克制诚实（明确指出不宣称失效频率等同于常规训练 GNN），数学推导与逐案梯度剖析条理清晰。
- 价值: ⭐⭐⭐⭐⭐ 开源白盒权重、数据与评测代码为下一代抗路径伪影、可处理稀疏末层表示的图解释器提供了极佳的单元测试套件。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Foundation Molecular Grammar: Multi-Modal Foundation Models Induce Interpretable Molecular Grammar](../../ICML2025/interpretability/foundation_molecular_grammar_multi-modal_foundation_models_induce_interpretable_.md)
- [\[ICLR 2027\] Interaction-Aware Influence Functions for Group Attribution](interaction-aware_influence_functions_for_group_attribution.md)
- [\[ICLR 2027\] Matryoshka attribution: Learning to attribute language model outputs to representations and weights](matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)
- [\[ICLR 2026\] SEED-SET: Scalable Evolving Experimental Design for System-level Ethical Testing](../../ICLR2026/interpretability/seed-set_scalable_evolving_experimental_design_for_system-level_ethical_testing.md)

</div>

<!-- RELATED:END -->
