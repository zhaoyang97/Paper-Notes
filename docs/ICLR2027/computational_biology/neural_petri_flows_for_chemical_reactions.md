---
title: >-
  [论文解读] Neural Petri flows for chemical reactions
description: >-
  [ICLR 2027][计算生物][神经 Petri 网] 本文提出 Neural Petri Flow（NPF），将 Petri 网的激发形式、使能规则与状态方程硬编码为无参层，仅学习跃迁速率律或分类读出，在化合价网与电子网上统一解决了原子映射、反应分类、正向产物预测与基元机理预测，并在任意权重下严格保证化合价与电子守恒。
tags:
  - "ICLR 2027"
  - "计算生物"
  - "神经 Petri 网"
  - "化学反应预测"
  - "原子映射"
  - "反应分类"
  - "酶学与反应机理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/computational_biology/neural_petri_flows_for_chemical_reactions/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/computational_biology/neural_petri_flows_for_chemical_reactions/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Neural Petri flows for chemical reactions

**会议**: ICLR 2027  
**arXiv**: [2610.08750](https://arxiv.org/abs/2610.08750)  
**OpenReview**: [https://openreview.net/forum?id=5hq5jNF4Bv](https://openreview.net/forum?id=5hq5jNF4Bv)  
**代码**: [https://github.com/daenuprobst/npf](https://github.com/daenuprobst/npf)  
**领域**: 计算生物  
**关键词**: 神经 Petri 网, 化学反应预测, 原子映射, 反应分类, 酶学与反应机理  
**网页版**: [https://papernotes.org/ICLR2027/computational_biology/neural_petri_flows_for_chemical_reactions/](https://papernotes.org/ICLR2027/computational_biology/neural_petri_flows_for_chemical_reactions/)  

## 一句话总结
本文提出 Neural Petri Flow（NPF），将 Petri 网的激发形式、使能规则与状态方程硬编码为无参层，仅学习跃迁速率律或分类读出，在化合价网与电子网上统一解决了原子映射、反应分类、正向产物预测与基元机理预测，并在任意权重下严格保证化合价与电子守恒。

## 研究背景与动机
化学反应建模长期存在三类主流范式：序列模型（如 Molecular Transformer、Graph2SMILES）直接生成 SMILES 字符串，容易产出语法或化合价非法分子；图编辑模型（如 MEGAN、GTPN）逐步修改分子图，却通常需要人为固定或监督学习编辑顺序；电子重排模型（如 NERF、FlowER、MAELLE）虽然能够保持总电子数守恒，却无法对每一个离散输出严格保证化合价规则（例如 FlowER 需要额外过滤约 5% 的非法样本，MAELLE 仅检查供电子端而未约束受电子端的剩余容量）。与此同时，现有的 Petri 图神经网络（如 PGNN）只是把 Petri 网当作消息传递的计算图，更新的隐藏向量并非真正的网标识（marking），因而并不满足 Petri 网的守恒律与可达性语义。

这一现状背后的核心矛盾在于：领域知识（原子化合价预算、八隅体规则、原子与电子守恒）本质上是确定性的结构约束，但现有神经网络要么试图仅靠数据去软学习这些规律，导致在分布外或小样本场景下出现违规；要么将约束与预测解耦，需要依赖外部原子映射器（如 RXNMapper）和固定的编辑顺序，难以在原子映射、反应分类与正向预测之间共享同一套结构化表征。

本文从 Petri 网理论本身寻找答案：离散、连续与随机三类 Petri 网语义共享相同的激发形式 $m' = m + C\sigma$、状态方程与使能规则，唯一留给领域数据的自由度只有决定各跃迁倾向的速率律。作者从理论上证明，保持所有 $P$-不变量守恒必然导出激发形式，而保持标识非负必然在局部连续速率律上导出使能规则。**核心 idea：提出 Neural Petri Flow（NPF），把单步化学反应建模为化合价网（键级为 token）或电子网（电子为 token），将状态方程与使能掩码硬编码为无参层，仅学习速率律或状态方程差分读出，从而在所有权重取值下严格保证产物合法性，并用同一个激发向量 $\sigma$ 统一原子映射、反应分类、正向预测与反应机理预测。**

## 方法详解

### 整体框架
NPF 将一次化学反应抽象为同一张无参 Petri 网上的两个标识：前体标识 $m_A$ 与产物标识 $m_B$，二者通过状态方程 $P_\pi m_B = m_A + C\sigma$ 关联，其中 $C$ 为固定关联矩阵，$\sigma$ 为无序的键变（或电子转移）激发计数向量。在化合价网（valence net）上，原子映射直接求解最小激发向量 $\sigma^*$（无任何可学习参数），为下游任务提供天然监督；反应分类通过状态方程差分读出或直接读取 $\sigma^*$ 完成；正向产物预测则以 token game 的形式由可学习速率律逐步激发单次键变，并用使能掩码实时拦截违反化合价的动作；若把 token 替换为电子、把使能规则替换为八隅体与电荷窗口，同一套 token game 即可无缝迁移至电子网（electron net），预测基元反应机理与完整反应路径。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["反应前体与产物<br/>(分子图 / Kekulé 结构)"] --> B["化合价网与电子网构建<br/>固定关联矩阵 C 与不变量"]
    B -->|逆问题: 原子映射| C["最小激发向量原子映射<br/>无参分支定界求解 σ*"]
    B -->|无映射分类| D["状态方程差分读出<br/>远端旁观原子精确抵消"]
    C -->|提供无序训练目标 Σ*| E["带使能掩码的 Token Game<br/>逐步激发键变或电子箭头"]
    C -->|有映射分类| D
    D --> F["反应类别 / EC 编号"]
    E --> G["合法产物分子 / 基元机理路径"]
```

### 关键设计

**1. 化合价网与电子网构建：把化学守恒律与化合价规则编译进无参 Petri 网**

为了让神经网络在任意权重（甚至随机初始化权重）下都无法产出违反化学规律的状态，作者先在重原子层面构造无参的化合价网。每对原子 $(i, j)$ 对应一个键库所 $B_{ij}$，存放键级 token（单键 1、双键 2、三键 3、芳香键 $3/2$）；每个原子 $i$ 对应一个松弛库所 $S_i$，存放该原子未用于重原子成键的自由化合价（由氢原子数、负电荷及元素额外容量组成，如 N/O/卤素为 1，S/P 为 2，C 为 0）。成键跃迁从 $S_i$ 和 $S_j$ 各消耗 $\delta$ 个 token 并向 $B_{ij}$ 注入 $\delta$ 个 token，断键跃迁则逆向执行。由此产生的关联矩阵 $C$ 天然满足 $P$-不变量 $x^{(i)\top} m = \sum_j b_{ij} + s_i$ 恒定，即每个原子的总化合价预算在任意激发序列下严格守恒（Proposition 1 证明，若要对任意标识保持所有 $P$-不变量，状态更新必然具有 $u(m)=Cv(m)$ 的激发形式）。

面向需要追踪氢原子与单/双电子移动的反应机理任务，作者进一步构建了电子网。此时分子以 Kekulé 结构输入，库所分为存放非键电子的原子库所和存放共享电子的键库所（单键 2 个电子），跃迁对应单电子鱼钩箭头或双电子弯箭头，总电子数构成 $P$-不变量，使能规则升级为按元素从训练集统计的电子层容量（八隅体/扩展八隅体）与形式电荷窗口，且仅当所有电荷为整数且键库所为整数电子对时才允许激发 STOP。这样一来，每一个终止标识在构造上必然是合法的 Lewis 结构，无需任何后处理过滤器。

**2. 最小激发向量原子映射：基于无参分支定界求得可证最优的键变集合**

现有正向预测模型大多强依赖 RXNMapper 等预训练原子映射器，在酶促反应或跨域数据上映射质量容易下滑。NPF 利用状态方程 $P_\pi m_B - m_A = C\sigma(\pi)$，把原子映射转化为寻找最小化学距离对应的最小激发向量 $\sigma$ 的组合优化问题，全程不含任何连续可学习参数。作者设计了三层字典序代价：第一层统计形成与断裂的化学键数（将碳上的 C-H 视为独立键库所，而忽略杂原子上易与溶剂交换的质子）；第二层对平局方案比较保留键的键级变化与形式电荷变化；第三层再用三个基于 200 条 Golden 反应选定的化学计数（碳氧化态变化绝对值和、芳碳-杂原子键变动数、电子汇与非碳原子的键变动数）打破剩余平局。

为避免阶乘级枚举，作者采用分支定界（branch and bound）逐个安放产物原子，并通过线性指派问题对未安放原子的邻域差异给出严格下界，同时对缺失反应物或副产物的非满射情况引入代价为 1 的源跃迁打开 Petri 网。该求解器在 Golden 数据集上 100% 在 60 秒内证明了全局最优（中位耗时仅 0.02 秒/反应），并直接输出最多 8 个并列最优的最小激发向量集合 $\Sigma^*$，免去了正向模型在等价映射中硬选其一的歧义。

**3. 状态方程差分读出：免原子映射且对远端修饰严格不变的反应分类器**

在反应分类（尤其是酶学 EC 编号预测）中，分子往往包含大量未参与反应的远端基团，普通图池化读出 $\rho(\sum_B \psi, \sum_A \psi)$ 会随旁观原子变化而漂移。作者利用状态方程的差分思想，用 $K$ 轮无注意力的局部键消息传递编码器分别计算产物与前体中每个原子及化学键的局部邻域描述子 $\psi$，再直接作差得到反应表示：

$$r = \sum_{i \in V_B} \psi_B(i) - \sum_{j \in V_A} \psi_A(j)$$

Proposition 3 证明，只要某个原子与反应中心及属性变化原子的图距离超过 $R$（原子项 $R=K$，键项 $R=K+1$），它在前体与产物中的 $R$-球局部环境完全同构，两项相减精确抵消为零。因此，读出向量 $r$ 在测试时完全不需要原子映射 $\pi$ 或激发向量 $\sigma$，却自动只聚焦于反应中心附近与离去原子，且对距离反应中心 $2R$ 以外的远端取代基严格不变。考虑到溶剂和催化剂在产物侧没有对应原子、无法自然抵消，作者额外引入由映射器监督训练的前体参与门控 $w_M \in (0,1)$ 将旁观分子分流到独立向量；此外，当测试时允许使用映射器时，NPF 还提供直接汇总激发向量 $\hat{\sigma}$ 中各跃迁嵌入的分类头。

**4. 带使能掩码的 Token Game：无序激发、等价合并且全程合法的产物生成**

在正向预测与机理预测中，作者没有采用一次性预测全部键变（one-shot）的做法，而是让 NPF 沿随机 Petri 网的嵌入跳链（embedded jump chain）每次只激发一条跃迁：

$$\operatorname{Pr}(t \mid m) = \frac{\lambda_{\theta,t}(m)\,[t \text{ enabled at } m]}{\lambda_{\theta,\mathrm{STOP}}(m) + \sum_{t'} \lambda_{\theta,t'}(m)\,[t' \text{ enabled at } m]}$$

速率律 $\lambda_\theta$ 由全图消息传递与多层自注意力构成，根据当前标识（含实时更新的氢计数与已激发标记）为每个原子对的可能跃迁和 STOP 动作打分。由于反应活性依赖全局分子环境，速率律不再局限于局部输入库所，因此作者直接以掩码强制施加使能规则：在化合价网上要求新增键级不超过两端松弛库所余量加 $1/2$（为芳香键 $3/2$ 留出的半个 token 容差），且每个键库所最多改型一次。Lemma 2 证明，只要目标产物在化合价预算内，先断键后成键的序列必然全部使能，因此使能掩码只会剔除非法顺序，绝不会剔除任何合法产物；Proposition 4 则保证任意权重下访问到的每个中间与终止标识都严格可达、碳原子绝不会长出第五根键。推理时束搜索以激发向量 $\sigma$ 为键合并计数等价的不同激发顺序并累加概率，最后由 5 条基于守恒律的解码规则把最终标识还原为带氢与形式电荷的产物分子（自动保留未在数据集标注的副产物）。

### 损失函数 / 训练策略
Token game 训练时无需人为规定编辑顺序：对每条反应，从映射器输出的并列最优激发向量集合 $\Sigma^*$（最多 8 个）中任取一条 $\sigma^*$，随机采样其子集 $\sigma_F \le \sigma^*$ 施加到 $m_A$ 得到中间状态 $m_A + C\sigma_F$，损失函数为 $-\log \sum_t \operatorname{Pr}(t \mid m_A + C\sigma_F)$，求和覆盖所有能延续任意包含 $\sigma_F$ 的最优向量的使能跃迁（若 $\sigma_F \in \Sigma^*$ 则包含 STOP）。这种集合级边缘化目标使模型无需在等价映射与不同激发顺序间强行二选一。优化器统一采用 AdamW 配合 one-cycle 学习率调度与梯度范数裁剪（上限 1.0）：USPTO-480K 正向模型宽 256（8 层消息传递 + 8 层注意力，9.8M 参数），训练 60 epoch，峰值学习率 $4\times 10^{-4}$；FlowER 电子网模型宽 256（6 层消息传递 + 6 层注意力，8.2M 参数），按原子对规模动态组 batch，训练 12 epoch，峰值学习率 $5\times 10^{-4}$；分类器不含注意力层以保持局部性（宽 128、3 层消息传递），参与门控以权重 0.5 的二元交叉熵监督。

## 实验关键数据

### 主实验

**表 1：正向产物预测（USPTO-480K）与基元反应机理预测（FlowER）主结果**

| 任务 / 数据集 | 模型 | 参数量 | Top-1 (%) | Top-3 (%) | Top-5 (%) | 路径 Top-1 (%) | 有效 SMILES (%) |
|---|---|---|---|---|---|---|---|
| USPTO-480K | Molecular Transformer | – | 88.6 | 93.5 | 94.2 | – | – |
| USPTO-480K | Graph2SMILES | – | 90.3 | 94.0 | 94.8 | – | – |
| USPTO-480K | MEGAN (图编辑) | – | 86.3 | 92.4 | 94.0 | – | – |
| USPTO-480K | NERF (电子编辑) | – | 90.7 | 93.3 | 93.7 | – | – |
| USPTO-480K | MAELLE (电子流) | – | 87.2 | 93.0 | 93.9 | – | – |
| USPTO-480K | **NPF (映射器目标, 本文)** | 9.8M | 87.7 | 92.7 | 93.7 | – | 99.897 (100% 满足化合价) |
| FlowER | Molecular Transformer | 12M | 88.75 | 98.42 | 98.92 | 88.31 | 70.2 |
| FlowER | Graph2SMILES | 18M | 89.09 | 98.08 | 98.66 | 92.51 | 76.3 |
| FlowER | FlowER-large | 16M | 89.74 | 98.66 | 99.13 | 92.50 | ~95 (需过滤) |
| FlowER | NPF 箭头网 (仅电子对) | 7.3M | 88.85±0.04 | 97.33±0.07 | 97.71±0.14 | 90.54±0.05 | **100** |
| FlowER | **NPF 电子网 (本文)** | 8.2M | **90.47±0.09** | **99.08±0.08** | **99.46±0.14** | **94.49±0.36** | **100** |

**表 2：原子映射（SynRXN / Golden / EnzymeMap）与反应/EC 分类（Schneider50k / ECREACT / CARE）主结果**

| 任务 / 基准 | 指标 | NPF (本文) | 强基线对比 | 提升 / 说明 |
|---|---|---|---|---|
| 原子映射 · Golden (1,760) | 完整 CGR 同构准确率 | **88.81%** | RXNMapper: 85.57% | +3.24 pp ($p<0.001$)，零学习参数 |
| 原子映射 · SynRXN Golden / Recon3D | 反应中心准确率 | **89.70%** / **57.85%** | GraphormerMapper: 89.59% / 34.82% | Recon3D 领先所有学习映射器 ≥7.1 pp |
| 原子映射 · EnzymeMap (41,510) | 反应中心准确率 | **88.70%** | RXNMapper: 77.92% | +10.78 pp ($p<0.001$) |
| 反应分类 · Schneider50k (50 类) | 准确率 | **98.80±0.04%** | PGNN (激发向量): 98.64% / DRFP+MLP: 95.52% | 激发向量较无映射读出 (97.68%) +1.12 pp |
| 酶学分类 · ECREACT (Enzyformer 划分) | EC3 / EC4 准确率 | **90.20%** / **75.75%** | Enzyformer: 84.6% / – | EC3 领先 5.6 pp；EC1/EC2 领先 4.5 / 4.3 pp |
| 酶学分类 · CARE Task 2 (easy) | EC4 准确率 | **70.23%** (加映射) / 67.85% (无映射) | DRFP 相似度: 59.3% / CREEP+text: 60.3% | 仅凭反应结构在完整 EC4 上领先约 10 pp |

### 消融实验

**表 3：Schneider50k 与 USPTO-MIT 上各 Petri 网组件的严格等参对照消融**

| 组件 / 变体配置 | 评测基准与指标 | NPF (带 Petri 组件) | 等参通用对照 / 消融 | 说明 |
|---|---|---|---|---|
| 逐步激发 (Token Game) | Schneider50k 正向 Top-1 (全量 / 1,995 条) | **93.34±0.28%** / **84.31±0.71%** | One-shot: 79.72% / 66.28% | 即使对 One-shot 做贪心化合价修复也仅升至 81.60% |
| 使能掩码 (Prop. 4) | Schneider50k 正向 Top-1 / 化合价合法率 | 93.34% / **100%** (任意权重) | 去掩码: 93.06% / 99.98% | 无精度损失 ($p=0.22$)；跨分布测 5k USPTO 样本去掩码违规率升至 0.16% |
| 映射器目标 $\Sigma^*$ | USPTO-MIT 10% 子集 Greedy / Beam Top-1 | **79.72%** / **80.08%** | 数据集自带映射: 78.57% / 79.05% | 仅取单个最优向量为 79.15%，集合边缘化额外贡献 +0.57 pp |
| 状态方程纯读出 (Prop. 3) | 远端接甲基改变率 / 250 标注分类准确率 | **0.00%** / **61.19%** | 通用池化读出: 0.27% / 32.14% | 小样本优势巨大；但大分子外推 (67.43%) 需参与门控拉平至 71.55% |
| 激发向量分类头 | Schneider50k 250 标注分类准确率 | **81.19%** | 通用头: 48.99% / CGR D-MPNN: 39.56% | 极低标注下显著领先等参 CGR D-MPNN ($p<0.001$) |

### 关键发现
- **顺序激发贡献最大，使能掩码提供“免费”的硬保证**：在正向预测中，把一次性预测改为逐步更新标识的 token game 带来了 +13.62 pp（79.72% → 93.34%）的最大增益；而使能掩码本身不以精度换合法性（$p=0.22$），却把“训练后大致学会的规律”变成了“对任意权重和分布偏移都成立的数学定理”（在 256 条测试反应上即使随机未训练权重也零违规）。
- **极低数据量下结构先验红利显著**：在仅使用 1% USPTO-480K（4,090 条反应）训练时，Molecular Transformer 的 Top-1 崩塌至 0.16%，而 NPF 仍能达到 67.44% Top-1 与 80.45% Top-5；在 250 条标注的 Schneider50k 分类任务中，纯状态方程读出和激发向量头分别比通用对照高出约 29 pp 和 32 pp。
- **单电子跃迁是电子网超越箭头网与 FlowER 的关键**：在 FlowER 测试集上，仅允许电子对移动的箭头网 Top-1 为 88.85%，完整电子网达到 90.47%（距理论上限 91.27% 仅差 0.8 pp），全部 1.62 pp 的差距恰好来自数据中 1.79% 的单电子/自由基及钯-膦配位键步，电子网在这部分单电子步骤上正确率高达 91.08%。
- **大分子尺寸分布偏移下读出不再天然占优**：当仅在小分子上训练并在最大四分位分子上测试时，纯状态方程读出反而略逊于通用读出（67.43% vs 71.76%），加入参与门控后才恢复持平（71.55%），说明结构不变量主要提升小样本泛化与远端抗干扰，而非自动解决尺度外推。

## 亮点与洞察
- **“只学理论留白的速率律”的严格架构设计**：作者没有停留在“把 Petri 网画成 GNN 消息传递图”的表面结合，而是通过 Proposition 1 与 Proposition 2 反向证明守恒律和非负性如何唯一迫使网络采用激发形式与使能规则，将神经组件严格限制在速率律上，这种把领域代数结构编译为无参层的方法论非常干净。
- **用一个无序激发向量 $\sigma$ 贯穿反应建模闭环**：无参分支定界映射器不仅在 Golden 与酶促反应上打败了 2.8M 反应预训练的 RXNMapper，还把并列最优的 $\Sigma^*$ 直接作为无序训练目标喂给 token game，并用计数等价合并消除编辑顺序歧义，彻底打破了图编辑模型对外部原子映射和固定顺序的依赖。
- **化合价网与电子网的统一抽象及可迁移性**：同一套 NPF 机制在附录 C 中还能以连续流层形式直接应用于大肠杆菌 $^{13}$C 代谢通量推断（质量平衡残差从 PGNN 的 1,009–2,216 降至 0.006 mmol/gDW/h），说明该框架可自然迁移到任意具有显式化学计量/资源守恒的系统（如催化动力学网络、代谢工程与离散资源调度）。

## 局限与展望
- **立体化学与多步非最小路径的表达缺口**：当前化合价网与电子网的产物均不保留立体化学信息；同时，最小化学距离映射器在多步或一锅法反应中会系统性偏离非最小真实机理（Golden 集中变动 ≥7 个库所时 12.7% 的人工标注并非最小激发向量），且键先成后断的循环落在 $\ker C$ 中对仅看始末状态的映射器不可见。
- **芳香键半 token 容差与规则解码的微小折损**：在化合价网的芳香表示中，为容纳 $3/2$ 键级引入的半 token 容差导致 USPTO-480K 上仍有约 0.10%（41/39,994）的预测无法通过 RDKit 合法化，且氢与电荷需依赖 5 条后处理守恒规则还原（USPTO-MIT 还原率 96.6%，无法覆盖 0.15% 发生特殊价态变化的原子）；未来可结合文中附录提到的 Kekulé 精确化合价网或全原子电子网进一步消除容差。
- **USPTO-480K 单步 Top-1 仍略落后于序列模型与非自回归电子模型**：在数据充足的 USPTO-480K 上，NPF 的 Top-1（87.7%）仍低于 NERF（90.7%）与 Graph2SMILES（90.3%），一方面源于训练集中部分反应无法由最小映射解码而被过滤，另一方面说明在大规模有机合成数据上可进一步探索更强的全局反应条件编码或与预训练分子表征结合。

## 相关工作与启发
- **vs PGNN (Ademovic Tahirovic et al., 2025)**：PGNN 将 Petri 网作为二分图在库所与跃迁间传递连续隐藏向量，既不保证 $P$-不变量守恒也不满足非负使能（代谢通量平衡残差超 1,000）；NPF 则始终在真实标识空间内按 $m' = m + C\sigma$ 演化，以硬约束换来跨碳源迁移与 100% 合法性。
- **vs FlowER (Joung et al., 2025) & MAELLE (Xuan-Vu et al., 2026)**：FlowER 通过流匹配重排键-电子矩阵、MAELLE 在无序电子移动集合上学习马尔可夫链，二者虽保持总电子数守恒，但 FlowER 需靠后过滤丢弃约 5% 非法分子，MAELLE 仅校验供电子端且依赖 RXNMapper；NPF 电子网把八隅体与电荷窗口编码进使能掩码，以约一半参数量（8.2M vs 16M）在 FlowER 基准上刷新步骤与路径 Top-1，并实现无过滤 100% 合法 Lewis 结构。
- **vs Graph2SMILES (Tu & Coley, 2022) & Molecular Transformer (Schwaller et al., 2019)**：序列模型在海量单步 USPTO 数据上 Top-1 更高，但在 1% 低资源下几乎失效（0.16% vs 67.44%），且在 FlowER 上仅 70%–79% 预测合法、仅 17%–33% 同时守恒原子/质子/电子；NPF 用强结构偏置显著提升了小样本效率与物理一致性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 Petri 网理论中的激发形式、使能规则与状态方程严格证明并编译为无参神经层，用单一激发向量贯通原子映射、分类、正向与机理预测，思想极为自洽。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖有机与酶促原子映射、多套分类与 EC 预测基准、USPTO-480K、FlowER 机理及大肠杆菌代谢通量，并对每个 Petri 组件做了严格等参对照与统计检验。
- 写作质量: ⭐⭐⭐⭐⭐ 理论命题、化学直觉与实证检验环环相扣，坦诚交代了半 token 容差、大分子外推短板及与序列模型的差距，行文克制严谨。
- 价值: ⭐⭐⭐⭐⭐ 兼具无参高性能原子映射器与 100% 合法机理预测器的实用价值，也为“如何让神经网络在任意权重下严格遵守守恒律”提供了可复用范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] CRNDiff: Count-Native Diffusion Framework via Chemical Reaction Networks](crndiff_count-native_diffusion_framework_via_chemical_reaction_networks.md)
- [\[NeurIPS 2025\] Beyond Chemical QA: Evaluating LLM's Chemical Reasoning with Modular Chemical Operations](../../NeurIPS2025/computational_biology/beyond_chemical_qa_evaluating_llms_chemical_reasoning_with_modular_chemical_oper.md)
- [\[NeurIPS 2025\] Amortized Sampling with Transferable Normalizing Flows](../../NeurIPS2025/computational_biology/amortized_sampling_with_transferable_normalizing_flows.md)
- [\[ICLR 2027\] BrainWideBench: Benchmarking large-scale pretraining and across-animal transfer in multi-region neural recordings](brainwidebench_benchmarking_large-scale_pretraining_and_across-animal_transfer_i.md)
- [\[ICLR 2026\] PETRI: Learning Unified Cell Embeddings from Unpaired Modalities via Early-Fusion Joint Reconstruction](../../ICLR2026/computational_biology/petri_learning_unified_cell_embeddings_from_unpaired_modalities_via_early-fusion.md)

</div>

<!-- RELATED:END -->
