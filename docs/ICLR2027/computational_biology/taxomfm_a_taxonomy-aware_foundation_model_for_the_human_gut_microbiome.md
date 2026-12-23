---
title: >-
  [论文解读] TaxoMFM: A Taxonomy-Aware Foundation Model for the Human Gut Microbiome
description: >-
  [ICLR 2027][计算生物][肠道微生物组基础模型] 本文提出分类学感知的人类肠道微生物组基础模型 TaxoMFM，将「种—属—科—目」生物分类层级融入关系偏置编码器与自顶向下层级成分解码器，并在新构建的 100,806 样本数据集 TaxoGut-HPP 上全面超越现有基础模型，在结直肠癌、2 型糖尿病和炎症性肠病的跨队列零样本迁移中分别取得 0.838、0.736 和 0.722 的 AUROC。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "肠道微生物组基础模型"
  - "分类学层级"
  - "成分数据"
  - "自监督预训练"
  - "跨队列迁移"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# TaxoMFM: A Taxonomy-Aware Foundation Model for the Human Gut Microbiome

**会议**: ICLR 2027  
**arXiv**: [2610.39316](https://arxiv.org/abs/2610.39316)  
**OpenReview**: [https://openreview.net/forum?id=Azyz6klPCa](https://openreview.net/forum?id=Azyz6klPCa)  
**领域**: 计算生物  
**关键词**: 肠道微生物组基础模型, 分类学层级, 成分数据, 自监督预训练, 跨队列迁移  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome/](https://papernotes.org/ICLR2027/computational_biology/taxomfm_a_taxonomy-aware_foundation_model_for_the_human_gut_microbiome/)  

## 一句话总结
本文提出分类学感知的人类肠道微生物组基础模型 TaxoMFM，将「种—属—科—目」生物分类层级融入关系偏置编码器与自顶向下层级成分解码器，并在新构建的 100,806 样本数据集 TaxoGut-HPP 上全面超越现有基础模型，在结直肠癌、2 型糖尿病和炎症性肠病的跨队列零样本迁移中分别取得 0.838、0.736 和 0.722 的 AUROC。

## 研究背景与动机
人类肠道微生物组丰度谱天然具有高维、稀疏与成分性（各物种相对丰度之和恒为 1）等特点，非常适合借助大规模无标注队列开展自监督预训练。近年来，Pope et al.、MGM、Waypoint、BiomeGPT、GUT-FORMer 与 MBEmbed 等微生物组基础模型相继出现，它们将物种或属视作独立的扁平 token，主要依靠共现统计学习微生物关联，并在公开病例—对照疾病分类任务上展现了迁移潜力。然而，与疾病和宿主表型相关的微生物变化往往发生在多个分类尺度上：有时是单个物种的增减，有时是整个属或科的总丰度变化，有时则是某个属总丰度不变、但内部物种构成发生替换。扁平表示既丢失了物种之间的已知演化与分类从属关系，也难以区分「谱系总丰度变化」与「谱系内部比例重排」。

与此同时，现有微生物组基础模型的评测长期局限于公开队列上的疾病二分类，对腹痛、腹胀、胃肠敏感等精细肠道健康症状，以及年龄、BMI、内脏脂肪量（VAT mass）和肝脏超声定量指标等连续宿主与临床表型关注不足。这就带来一个核心问题：已有的扁平预训练表征究竟只是记住了部分疾病的强信号，还是真正学到了能够刻画多尺度群落结构、跨队列泛化并抵御分类数据库版本更迭（如 MetaPhlAn 3 到 4 物种重命名或拆分）的通用微生物组表征？

为了同时打通结构建模与评测覆盖两个缺口，作者一方面构建了包含 231 个来源队列、100,806 份肠道微生物组样本及 48 项下游任务（40 分类 + 8 回归）的 TaxoGut-HPP 资源，另一方面在自监督预训练的编码与解码两端显式嵌入已知分类树结构。**核心 idea：利用物种丰度自底向上聚合构建「种—属—科—目」四级样本活跃树，通过带分类关系偏置的自注意力编码器提取多尺度样本表征，并借助自顶向下层级成分解码器联合优化多尺度 CLR 丰度重建与父节点内子代比例分布，使模型同时学到跨尺度群落丰度与谱系内相对构成。**

## 方法详解

### 整体框架
TaxoMFM 采用「编码器—解码器」自监督预训练范式，输入为单个样本的物种级相对丰度谱及各物种已知的分类学谱系，输出为固定维度的样本表征 $\mathbf{z}$。在预处理阶段，模型将同一祖先下的物种丰度自底向上求和，自动得到属、科、目三个更高层级的丰度，并与检测到的物种共同组成该样本的「四级活跃分类树」。预训练时，模型随机遮蔽部分物种或整棵分类子树，编码器在活跃树上借助分类关系偏置进行跨层级信息交互并按层级池化得到 $\mathbf{z}$；随后，层级成分解码器从虚拟根节点（总丰度为 1）出发，自顶向下递归预测每个父节点下各子节点的相对比例并还原四级完整丰度谱。预训练结束后丢弃解码器，仅保留分类学感知编码器与表征 $\mathbf{z}$ 用于下游预测任务。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：物种相对丰度谱 + 分类谱系<br/>自底向上聚合为四级活跃树"] --> B["分类树节点编码与关系偏置注意力<br/>四级节点嵌入 + 关系偏置交互 + 分层池化"]
    B --> C["样本表征 z"]
    C -->|下游任务| D["丢弃解码器，接预测头输出"]
    C -->|自监督预训练| E["自顶向下层级成分解码<br/>从根节点递归预测父内子代比例"]
    E --> F["多尺度 CLR 重建与父内成分联合预训练<br/>四级丰度重建损失 + 父内比例交叉熵"]
```

### 关键设计

**1. 分类树节点编码与关系偏置注意力：显式建模多尺度节点属性与分类学近邻关系**

扁平模型将所有物种等同看待，难以把同一属或科下的协同变化直接传递到高层节点，也无法让高层谱系信息反哺稀疏的叶子物种。TaxoMFM 首先将物种丰度沿谱系聚合为属、科、目丰度，对样本活跃树中的每个节点综合编码其分类单元身份、所属分类层级、经 MLP 映射的标量丰度，以及预训练阶段的遮蔽状态（完全观测、完全遮蔽或子树部分观测），形成初始节点表示：

$$\mathbf{h}_v = \mathbf{E}_{\mathrm{taxon}}[v] + \mathbf{E}_{\mathrm{rank}}[\ell_v] + \operatorname{MLP}(x_v) + \mathbf{E}_{\mathrm{state}}[s_v]$$

在 Transformer 编码器中，作者不再依赖纯粹的数据驱动注意力，而是为活跃树上任意有序节点对定义分类学关系类型 $r_{uv}$，涵盖自身、父、子、祖先、后代，以及分属不同分支时的最近公共祖先层级（属、科、目或仅在虚拟根相遇的无关对）。每个注意力头为不同关系类型学习独立标量偏置并加到原始注意力分数上，使信息传递同时受丰度共现与真实生物分类距离引导。最后，编码器在种、属、科、目四个层级分别执行注意力池化，将四个层级摘要拼接后经 MLP 映射为统一的样本表征 $\mathbf{z}$，避免某一层级节点过多而淹没其他尺度的信号。

**2. 自顶向下层级成分解码：按成分分解律保证重建丰度天然满足层级守恒**

如果用扁平解码器直接独立预测各层级的微生物丰度，不仅容易违背「子代丰度之和等于父代丰度」的数学约束，还很难把谱系总量的波动和谱系内部成员的此消彼长解耦开来。TaxoMFM 利用成分数据的条件分解关系 $x_c = x_p q_{c|p}$（其中 $q_{c|p} = x_c / x_p$ 为子代在父代中的相对比例），在跨样本共享的固定分类词表上设计了一个层级共享解码器。给定样本表征 $\mathbf{z}$ 以及父节点、子节点嵌入和层级跃迁边嵌入，解码器为每条父子边打分并在同一父节点的所有子代上做 softmax 归一化，得到预测条件比例 $\hat{q}_{c|p}$。

解码过程从虚拟根节点 $\hat{x}_{\mathrm{root}} = 1$ 出发，沿「根 → 目 → 科 → 属 → 种」逐层连乘 $\hat{x}_c = \hat{x}_p \hat{q}_{c|p}$ 得到全词表的四级丰度估计。由于每个父节点下的预测比例严格归一化为 1，任意父节点下所有子代的重建丰度之和天然严格等于该父节点的重建丰度，无需额外设计层级一致性惩罚项，即可在结构上保证跨尺度丰度自洽。

**3. 多尺度 CLR 重建与父内成分联合预训练：兼顾全局群落格局与谱系内物种替换**

单纯在全词表层面拟合丰度分布，容易被高丰度大类主导，忽略同一属或科内部细微的物种替换；反之，只监督局部父内比例又无法约束各谱系在全群落中的绝对占比。为此，预训练阶段对活跃树随机遮蔽单个物种或整棵分类子树（被部分遮蔽的祖先节点只保留可见子代的丰度之和并标记为「部分观测」），迫使编码器从残缺上下文中同时推断缺失谱系与内部比例，并用两个互补目标联合监督解码输出。

其一是多尺度成分重建损失 $\mathcal{L}_{\mathrm{rec}}$，在种、属、科、目四个层级上计算预测丰度谱与完整真实丰度谱之间平滑中心对数比（smoothed CLR）变换后的均方误差并加权求和，尊重微生物丰度的成分几何特性。其二是层级成分学习损失 $\mathcal{L}_{\mathrm{hier}}$，对所有真实丰度大于 0 的父节点（含虚拟根、目、科、属），计算其真实子代比例分布与预测比例分布之间的加权交叉熵：

$$\mathcal{L}_{\mathrm{hier}} = -\sum_{p \in \mathcal{P}: x_p > 0} \omega_p \sum_{c \in \mathcal{C}(p)} q_{c \mid p} \log \hat{q}_{c \mid p}$$

其中权重 $\omega_p \propto \sqrt{x_p}$ 并在同一父层级内归一化，既赋予高丰度谱系更高关注，又防止少数极优势谱系完全压制中低丰度谱系的梯度。

### 损失函数 / 训练策略
预训练总目标为多尺度重建损失与层级成分学习损失的加权和：

$$\mathcal{L} = \lambda_{\mathrm{rec}} \mathcal{L}_{\mathrm{rec}} + \lambda_{\mathrm{hier}} \mathcal{L}_{\mathrm{hier}}$$

两项损失共同通过层级解码器反向传播更新编码器参数，但测试和下游迁移时解码器被直接丢弃，仅使用编码器提取样本表征 $\mathbf{z}$ 接预测头进行微调或适配。在跨队列零样本迁移实验中，全部 1,107 份目标外部队列样本均被严格排除在预训练和下游训练之外，确保评测不存在数据泄露。

## 实验关键数据

### 主实验
在 TaxoGut-HPP（100,806 样本、231 个队列、40 项分类 + 8 项回归任务）上，TaxoMFM 与传统机器学习基线（Elastic Net、Random Forest、DeepMicro）、分类学感知监督模型（Ph-CNN、PopPhy-CNN、MDeep、DeepPhylo、DeepBiome、PhyloGCNE、MIOSTONE）以及通用/肠道微生物组基础模型（MGM、Waypoint-45M、Pope et al.、BiomeGPT、GUT-FORMer、MBEmbed）进行了系统对比。下表汇总了代表性分类任务（AUROC，腹痛频率为 macro-AUROC）与回归任务（Spearman $\rho$ / $R^2$）结果：

| 任务类别 | 任务 | 指标 | 本文 (TaxoMFM) | 之前最优基线 | 提升 |
|----------|------|------|----------------|--------------|------|
| 疾病分类 | 结直肠癌 (CRC) | AUROC | **0.953** | 0.933 (BiomeGPT) | +0.020 |
| 疾病分类 | 2 型糖尿病 (T2D) | AUROC | **0.934** | 0.917 (BiomeGPT / RF) | +0.017 |
| 疾病分类 | 炎症性肠病 (IBD) | AUROC | **0.985** | 0.966 (GUT-FORMer) | +0.019 |
| 疾病分类 | 肝硬化 (Liver cirrhosis) | AUROC | **0.996** | 0.984 (BiomeGPT) | +0.012 |
| 疾病分类 | 非酒精性脂肪肝 (NAFLD) | AUROC | **0.986** | 0.963 (Pope et al.) | +0.023 |
| 肠道健康 (HPP) | 当前腹痛 | AUROC | **0.776** | 0.741 (GUT-FORMer) | +0.035 |
| 肠道健康 (HPP) | 胃肠敏感 (GI sensitivity) | AUROC | **0.794** | 0.748 (BiomeGPT) | +0.046 |
| 肠道健康 (HPP) | 胃食管反流病 (GERD) | AUROC | **0.785** | 0.749 (MBEmbed) | +0.036 |
| 肠道健康 (HPP) | 当前腹胀 | AUROC | **0.803** | 0.789 (GUT-FORMer) | +0.014 |
| 宿主性状回归 | 年龄 (Age) | $\rho$ / $R^2$ | **0.382 / 0.173** | 0.366 / 0.134 (MBEmbed) | +0.016 / +0.039 |
| 宿主性状回归 | 内脏脂肪量 (VAT mass) | $\rho$ / $R^2$ | **0.414 / 0.202** | 0.391 / 0.183 (Pope et al.) | +0.023 / +0.019 |
| 肝脏超声回归 | 衰减系数 (Attenuation) | $\rho$ / $R^2$ | **0.347 / 0.136** | 0.329 / 0.128 (BiomeGPT) | +0.018 / +0.008 |
| 肝脏超声回归 | 声速 (Speed of sound) | $\rho$ / $R^2$ | **0.345 / 0.142** | 0.322 / 0.128 (BiomeGPT) | +0.023 / +0.014 |
| 肝脏超声回归 | 剪切波速度 (Velocity) | $\rho$ / $R^2$ | **0.287 / 0.101** | 0.258 / 0.077 (Pope et al.) | +0.029 / +0.024 |

在更贴近真实临床部署的跨队列零样本迁移（目标队列既不参与预训练也不参与下游微调）中，TaxoMFM 优势进一步扩大：

| 目标队列任务 | 指标 | 本文 (TaxoMFM) | 之前最优基线 | 提升 |
|--------------|------|----------------|--------------|------|
| CRC (Yang et al., 2021, $n=194$) | AUROC | **0.838** | 0.763 (BiomeGPT) | +0.075 |
| T2D (MetaCardis, 2020, $n=783$) | AUROC | **0.736** | 0.697 (Species-only) | +0.039 |
| IBD (HMP/IBDMDB, $n=130$) | AUROC | **0.722** | 0.693 (MIOSTONE) | +0.029 |

### 消融实验
作者在三类代表性任务组（3 项疾病分类、3 项肠道健康分类、3 项肝脏超声回归）上逐一验证了分类树结构、关系偏置、双预训练目标及 HPP 预训练数据的贡献（表中报告各任务组均值）：

| 配置 | 疾病分类均值 (AUROC) | 肠道健康均值 (AUROC) | 肝脏超声均值 ($\rho$) | 说明 |
|------|----------------------|----------------------|-----------------------|------|
| TaxoMFM (full) | **0.957** | **0.775** | **0.326** | 完整模型 |
| Species-only (flat) | 0.922 | 0.739 | 0.286 | 仅保留物种扁平输入，三组均显著下降 |
| w/o relation bias | 0.941 | 0.756 | 0.310 | 保留四级节点但去掉注意力关系偏置，下降 0.016–0.019 |
| Random taxonomy | 0.906 | 0.672 | 0.196 | 随机打乱父子连接（保持分支形状），表现甚至劣于扁平物种模型 |
| w/o hierarchical composition learning | 0.939 | 0.749 | 0.313 | 去掉父内比例监督，肠道健康掉点最明显 (-0.026) |
| w/o multiscale reconstruction | 0.933 | 0.752 | 0.301 | 去掉四级 CLR 重建，疾病与肝脏回归掉点明显 (-0.024 / -0.025) |
| w/o HPP pretraining | 0.951 | 0.747 | 0.288 | 去掉 HPP 样本预训练，公开疾病仅降 0.006，肠道健康与肝脏回归分别降 0.028 / 0.038 |

### 关键发现
- **真实生物分类关系才是增益来源，而非增加节点数**：保持层级规模和分支结构不变、仅随机打乱父子归属的 Random taxonomy 掉点最惨重（肝脏超声 $\rho$ 从 0.326 骤降至 0.196），甚至大幅落后于纯扁平的 Species-only 基线，说明模型确实在利用真实的生物学谱系归纳偏置。
- **精细症状与连续表型上提升最显著**：公开疾病分类中不少基础模型已接近饱和，TaxoMFM 的优势相对温和（+0.012 至 +0.023）；但在胃肠敏感（+0.046）、GERD（+0.036）、肝脏超声回归以及跨队列零样本 CRC（+0.075）等更难的任务上拉开明显差距。
- **多尺度扰动恢复与长尾物种补全能力突出**：在受控群落扰动测试中，TaxoMFM 的综合恢复误差为 1.598，较 Species-only、无层级成分学习和随机分类树分别降低 7.6%、18.1% 和 28.6%；在掩蔽 20% 物种的条件丰度恢复中，TaxoMFM 在从最稀有（Q1）到最常见（Q4）的四个流行度分位均取得最低绝对 $\log_2$ 比值误差，Q1 误差 4.139 较 BiomeGPT（5.881）降低 29.6%。
- **面对分类数据库升级具备强表征一致性**：在 9,044 份 HPP 样本构建的 MetaPhlAn 3→4 词表迁移测试中，TaxoMFM 将未匹配物种的丰度路由至共享的属/科/目祖先节点，使旧版丰度保留率从 45.79% 提升至 81.44%，双向 Recall@1 达 86.64%、Recall@5 达 96.06%（关闭祖先路由时 R@1 降至 67.69%，而随机分类树虽保留同等丰度但 R@1 崩溃至 1.23%）。
- **推理效率保持高效**：模型参数量为 18.25M，在 RTX PRO 6000 Blackwell GPU（BF16）上的单样本延迟为 0.759 ms、吞吐量达 3,852 samples/s，延迟低于 MGM（3.399 ms）、BiomeGPT（4.262 ms）、Waypoint-45M（5.732 ms）以及更轻量的 GUT-FORMer（0.951 ms）。

## 亮点与洞察
- **用结构化概率分解替代软性层级约束**：层级成分解码器通过预测父内条件比例并自顶向下连乘，从参数化形式上直接保证子代丰度之和等于父代丰度。这种设计既消除了多目标权衡的调参负担，又天然把「总量变化」和「内部重排」两个生物学维度解耦。
- **祖先路由赋予基础模型抗数据库演进的实用韧性**：微生物组领域长期受困于参考数据库（如 MetaPhlAn 3→4）更新导致的物种重命名与 SGB 拆分，TaxoMFM 因为在预训练中就显式建模了属、科、目节点，部署时只需将未匹配物种聚合到最近共享祖先即可保住 81.44% 的丰度信息与高检索一致性，这对真实临床管线非常有价值。
- **思路可迁移至任意带已知层次结构的成分数据**：诸如单细胞转录组的细胞类型本体树、宏基因组功能通路层级（如 KEGG/MetaCyc）或金融/电商类目占比数据，都具备「叶子加和等于父节点」的层级成分特性，可直接复用「关系偏置树注意力 + 自顶向下条件比例解码 + 多尺度 CLR 与父内交叉熵联合预训练」这一整套范式。

## 局限与展望
- **依赖固定共享词表且未纳入更高/更细生物层级**：当前层级解码器依赖跨样本共享的固定分类词表，且只建模到「种—属—科—目」四级，尚未将菌株/SGB 细粒度变异、门/纲等更高层结构或连续系统发育树枝长纳入编码与解码。
- **仅利用分类丰度而未融合功能通路与宿主多模态信息**：相比 GUT-FORMer 同时结合分类与功能谱，TaxoMFM 目前只使用物种分类丰度；在连续生理表型（如年龄、BMI、肝脏超声）上虽然优于基线，但整体 $R^2$ 仍处于 0.10–0.20 区间，说明仅凭分类丰度对宿主连续生理指标的解释力存在上限。
- **外部零样本迁移样本量与协议覆盖仍可扩展**：跨队列零样本迁移目前仅验证了 3 个疾病外部队列（样本量 130–783），未来有必要在更多跨地域、不同测序平台（如 16S 与宏基因组跨模态）及纵向干预队列中检验泛化能力，并结合功能基因丰度构建多组学层级基础模型。

## 相关工作与启发
- **vs BiomeGPT / GUT-FORMer / MBEmbed（现有肠道微生物组基础模型）**：它们均采用扁平的物种或分类/功能 token 序列进行自监督预训练，主要依赖共现关系；TaxoMFM 显式引入四级分类树与关系偏置注意力，并用层级成分解码联合监督多尺度丰度与父内比例，在精细肠道症状、连续表型、跨队列零样本迁移及词表版本切换上均展现更强优势，但目前未像 GUT-FORMer 那样纳入功能通路特征。
- **vs PopPhy-CNN / DeepPhylo / PhyloGCNE / MIOSTONE（分类学/系统发育感知监督模型）**：这些方法同样利用分类树或系统发育图指导特征提取，但均为面向单一任务的监督模型，缺少大规模无标注队列的预训练迁移能力；TaxoMFM 将分类树先验升级为可复用的自监督基础模型，并在所有 48 项下游任务上显著超越这些监督基线。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将已知分类层级深度耦合进关系偏置编码、层级成分分解解码与双尺度自监督目标，设计自然贴合微生物组成分数据的本质。
- 实验充分度: ⭐⭐⭐⭐⭐ 构建 10 万样本 48 任务基准，涵盖分类、回归、跨队列零样本、详尽消融、多尺度扰动、长尾恢复、跨词表一致性和推理效率评测。
- 写作质量: ⭐⭐⭐⭐☆ 结构清晰紧凑，动机与方法呼应明确，不过正文中缺少代码仓库直链且部分预训练超参细节较为简略。
- 价值: ⭐⭐⭐⭐⭐ 为微生物组基础模型提供了兼具生物学先验、跨队列迁移力与数据库版本鲁棒性的强力基线，方法范式易于向其他层级成分数据迁移。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] SToFM: a Multi-scale Foundation Model for Spatial Transcriptomics](../../ICML2025/computational_biology/stofm_a_multi-scale_foundation_model_for_spatial_transcriptomics.md)
- [\[ICLR 2026\] HEIST: A Graph Foundation Model for Spatial Transcriptomics and Proteomics Data](../../ICLR2026/computational_biology/heist_a_graph_foundation_model_for_spatial_transcriptomics_and_proteomics_data.md)
- [\[NeurIPS 2025\] Iterative Foundation Model Fine-Tuning on Multiple Rewards](../../NeurIPS2025/computational_biology/iterative_foundation_model_fine-tuning_on_multiple_rewards.md)
- [\[NeurIPS 2025\] JanusDNA: A Powerful Bi-directional Hybrid DNA Foundation Model](../../NeurIPS2025/computational_biology/janusdna_a_powerful_bi-directional_hybrid_dna_foundation_model.md)
- [\[CVPR 2025\] Unsupervised Foundation Model-Agnostic Slide-Level Representation Learning](../../CVPR2025/computational_biology/unsupervised_foundation_model-agnostic_slide-level_representation_learning.md)

</div>

<!-- RELATED:END -->
