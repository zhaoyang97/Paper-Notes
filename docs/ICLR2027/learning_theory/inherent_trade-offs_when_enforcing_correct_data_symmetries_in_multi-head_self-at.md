---
title: >-
  [论文解读] Inherent Trade-offs when Enforcing Correct Data Symmetries in Multi-head Self-attention
description: >-
  [ICLR 2027][学习理论][等变多头自注意力] 本文首次给出了群等变多头自注意力（MHSA）的完备结构刻画，并借代数几何证明任何在同规模下通过多项式参数化硬编码精确等变性的 MHSA 架构都只能覆盖等变轨迹中极庞大不可约分支集合里的至多一支，从而必然带来表达能力损失，同时在模加法与视觉 Transformer 实验中验证了理论预测的注意力头簇轨道结构会自然涌现。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "等变多头自注意力"
  - "表达能力权衡"
  - "神经代数几何"
  - "群表示论"
  - "机械可解释性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/inherent_trade-offs_when_enforcing_correct_data_symmetries_in_multi-head_self-at/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/inherent_trade-offs_when_enforcing_correct_data_symmetries_in_multi-head_self-at/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Inherent Trade-offs when Enforcing Correct Data Symmetries in Multi-head Self-attention

**会议**: ICLR 2027  
**arXiv**: [2608.30417](https://arxiv.org/abs/2608.30417)  
**OpenReview**: [https://openreview.net/forum?id=rGUbthevD0](https://openreview.net/forum?id=rGUbthevD0)  
**领域**: 学习理论  
**关键词**: 等变多头自注意力, 表达能力权衡, 神经代数几何, 群表示论, 机械可解释性  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/inherent_trade-offs_when_enforcing_correct_data_symmetries_in_multi-head_self-at/](https://papernotes.org/ICLR2027/learning_theory/inherent_trade-offs_when_enforcing_correct_data_symmetries_in_multi-head_self-at/)  

## 一句话总结
本文首次给出了群等变多头自注意力（MHSA）的完备结构刻画，并借代数几何证明任何在同规模下通过多项式参数化硬编码精确等变性的 MHSA 架构都只能覆盖等变轨迹中极庞大不可约分支集合里的至多一支，从而必然带来表达能力损失，同时在模加法与视觉 Transformer 实验中验证了理论预测的注意力头簇轨道结构会自然涌现。

## 研究背景与动机
在医学影像分割、遥感图像分析与分子性质预测等任务中，数据往往先验地服从旋转、反射或置换等群对称性。在神经网络中，遵循这类对称性被形式化为群等变性（equivariance）。过去三十年间，研究者先后构建了等变 MLP、等变 CNN（如群等变卷积与可操纵卷积），并在近几年转向等变注意力与 Transformer（如 Platonic Transformer、LieTransformer 与各类 $E(2)$/$\mathrm{O}(2)$ 等变 ViT）。直觉上，既然任务本身具备明确的群对称性，将其直接硬编码进架构似乎是百利而无一害的。

然而，先前关于 ReLU-MLP 与有秩约束线性映射的理论研究表明，硬编码对称性可能暗藏三类陷阱：一是不清楚如何参数化所有等变网络；二是像 ReLU-MLP 那样存在逐层不等变但整体等变的「意外配置」，导致逐层等变构造遗漏无约束基线可达的等变函数；三是像有秩约束线性网络那样，即便所有等变配置都容易写出来，它们也会分裂为大量彼此互斥的分支，迫使架构设计者必须做非此即彼的选择。对于现代深度学习的核心组件——多头自注意力（MHSA），究竟会落入哪种困境，此前一直缺乏全局、精确的数学刻画。

本文从全局可辨识性与神经代数几何切入，完整回答了 MHSA 面对精确等变性时的结构与表达能力问题。**核心 idea：利用 softmax 高阶导数与 Vandermonde 论证证明任意等变 MHSA 的 QK/OV 矩阵必然服从「部分 $G$-簇划分（partial $G$-clustering）」的头簇轨道置换约束，再通过等变向量丛将有秩约束的等变参数轨迹分解为大量 Zariski 不可约分支，从而严格定量刻画「同规模硬编码等变性」与「保留全部等变表达力」之间的固有权衡。**

## 方法详解

### 整体框架
本文研究输入输出为 $L$ 个 token 特征（$x \in \mathbb{R}^{L \times D_{\mathrm{in}}} \to \mathbb{R}^{L \times D_{\mathrm{out}}}$）、具有 $H$ 个头与头维度 $d$ 的标准多头自注意力层，其在数学上完全由各头的双线性矩阵决定：QK 矩阵 $M_h = W_q^{(h)\top} W_k^{(h)}$ 与 OV 矩阵 $R_h = W_o^{(h)} W_v^{(h)}$。假设对称群 $G$ 通过正交表示 $\rho_{\mathrm{in}}, \rho_{\mathrm{out}}$ 逐 token 作用在特征空间上，整个理论框架沿着三条主线推进：首先在约化参数空间（RMHSA，直接以 $(M_h, R_h)$ 为参数）中建立等变 MHSA 的充要结构定理（Theorem 1）；其次借助有限群上的等变向量丛，对受头维度秩限制的等变参数轨迹做 Zariski 不可约分解，给出覆盖全部等变 MHSA 所需多项式参数化模型数量的组合下界（Theorem 2），并用群平均构造给出 $H|G|$ 个头的覆盖上界；最后在合成教师-学生拟合、模加法以及近等变视觉 Transformer 三个场景中，用群不可约表示（irrep）子空间投影验证头簇与轨道结构是否会在真实训练中自发涌现。

### 关键设计

**1. 等变 MHSA 的全局结构定理：用「部分 $G$-簇划分」统一刻画头间置换与权重共享**

已有关于 MHSA 泛化可辨识性的工作通常要求各个头的 QK 矩阵互不相同，这在研究全局等变参数轨迹时并不够用——因为多个头完全可能共享同一个 QK 矩阵，此时单个头的 OV 矩阵不可辨识，真正决定函数行为的是共享同一 QK 矩阵 $m$ 的所有头之和 $R_m = \sum_{h: M_h = m} R_h$。作者把共享相同 QK 矩阵的头归为一个头簇（head cluster），把总 OV 矩阵为零的簇称为「死簇（dead cluster）」，非零的簇称为「活簇」。

当序列长度 $L \ge 3$ 且群作用正交时，Theorem 1 证明了三件事完全等价：（1）MHSA 在单个输出 token 上等变；（2）在所有输出 token 上等变；（3）对任意矩阵 $m$ 与群元素 $g \in G$ 满足：

$$R_{\rho_{\mathrm{in}}(g) m \rho_{\mathrm{in}}(g)^{-1}} = \rho_{\mathrm{out}}(g) R_m \rho_{\mathrm{in}}(g)^{-1}$$

证明的核心技巧非常凝练：令前 $L-1$ 个 token 取相同向量 $x$、仅一个 token 取 $x+y$，将等变等式化简为带偏移 sigmoid 函数 $\sigma_{L-1}(s) = e^s / (L-1+e^s)$ 的求和恒等式；再对 $x$ 在原点处求任意 $n$ 阶导数，并借助欧拉多项式证明 $\sigma_{L-1}^{(n)}(0)$ 对所有 $n \ge 0$ 永不为零（这正是需要 $L \ge 3$ 的根源）。由此得到对所有张量幂成立的线性恒等式，经 Vandermonde 矩阵可逆性与稠密性论证即推出上述纤维和等式。等价地说，群 $G$ 只能通过置换活头簇来作用，并且每个簇的 QK 与总 OV 矩阵必须与该群作用共轭协调（称为 partial $G$-clustering）。这一结论立即统一了现有文献中的两个极端特例：各头独立等变对应平凡簇划分，而 Platonic Transformer 则对应群在头集合上的自由左乘作用；同时对连通李群，由于连通分支只能平凡作用于有限簇集合，每个活头簇必然各自等变。

**2. 不可约分支分解与表达力下界：硬编码等变性为何必然引入额外归纳偏置**

既然 Theorem 1 表明所有等变 MHSA 都能通过清晰的头置换与权重共享规则实现（不像 ReLU-MLP 存在意外配置），那么是否能用一个统一的多项式参数化架构覆盖所有同规模 $(H, d)$ 的等变 MHSA？Theorem 2 给出了强烈的否定回答。在 RMHSA 参数空间中，每个头的 $M_h$ 与 $R_h$ 还受到头维度带来的秩约束 $\mathrm{rank} \le d$。作者引入有限 $G$-集合上的等变向量丛，把满足共轭等变条件与局部秩上界的参数集合表示为若干极大等变子丛对应集合的并。由于每个等变子丛对应一个 Zariski 闭且不可约的代数簇，整个等变轨迹 $\mathcal{E}$ 分裂成大量不可约分支。

因为任意固定的多项式参数化映射 $\beta(\Lambda)$ 的像在 Zariski 拓扑下都是不可约的，任何单一架构至多只能落入其中一个不可约分支。为了从参数空间过渡到函数空间，作者利用推广后的全局可辨识性定理（Theorem 3）模掉头指标的 $H!$ 种置换对称，仅统计平凡头作用对应的极大不可约分支，就得到了 $G$-完备架构族所需模型数量的下界：

$$|\mathbf{B}| \ge \frac{1}{H!} c_{G,d}(\rho)^{2H}$$

其中 $c_{G,d}(\rho)$ 表示特征表示 $\rho$ 中维数满足 $0 < \dim V \le d$ 的极大子表示（在包含关系下）的等价类个数。这个下界随特征维数剧烈爆炸：当 $G = D_4$ 通过 $C$ 份正则表示作用于 $\mathbb{R}^{8C}$、且采用 $H=8$ 个维度为 $C$ 的头时，$c_{D_4, C}(\rho_{\mathrm{reg}}^{\oplus C}) = \Theta(C^4)$，下界高达 $\Omega(C^{64})$；取典型 ViT 宽度 $8C = 768$（即 $C=96$）时，下界约为 $1.6 \times 10^{96}$。这意味着任何同规模等变注意力架构在选定一个分支的同时，都不可避免地编码了远超「等变性本身」的强归纳偏置。

**3. 群平均覆盖构造：用 $|G|$ 倍头数换取无损表达力**

为了说明这种权衡并非无解、而是存在于「固定宽度/头数」与「参数化自由度」之间，作者给出了一个简洁的覆盖模型（covering model）构造。对任意有限群 $G$ 与无约束 MHSA 权重，只需将头数扩大为 $H' = H|G|$（头维度 $d'=d$ 不变），并用群作用共轭复制权重：对每个 $(h, g)$ 令 $W_t^{(h,g)} = W_t^{(h)} \rho_{\mathrm{in}}(g)^{-1}$（$t \in \{q,k,v\}$），$W_o^{(h,g)} = \frac{1}{|G|} \rho_{\mathrm{out}}(g) W_o^{(h)}$。这等价于对原 MHSA 做群平均 $\bar{F}(x) = \frac{1}{|G|} \sum_{g \in G} \rho_{\mathrm{out}}(g) F(\rho_{\mathrm{in}}(g)^{-1}x)$。该覆盖模型具有与原无约束 MHSA 完全相同的独立参数量，且能无损表达全部 $H$ 头等变 MHSA；代价则是前向计算量放大至原来的 $|G|$ 倍，外加权重共享所需的共轭变换开销。

### 损失函数 / 训练策略
本文包含三类实验以验证不同层面的理论断言，训练设置各自针对任务特点设计。教师-学生分支隔离实验使用 $G=D_4$ 正则表示（$D_{\mathrm{in}}=D_{\mathrm{out}}=8, H=2, d=4, L=10$），以相对 MSE 为目标，在 4,000 步、batch size 64、余弦退火学习率（$10^{-2} \to 10^{-4}$）下对每对师生跑 5 个随机种子取最小评估损失（4,096 组高斯 token 序列）。模加法实验用单层无约束 32 头（$d=8$）自注意力学习 $(a,b,c) \mapsto (b+c, c+a, a+b) \pmod{p}$，采用 AdamW（$\beta=(0.9, 0.98)$，weight decay 1.0，学习率 10 步线性预热至 $10^{-3}$ 后恒定），总损失为交叉熵任务损失与归一化方差形式的显式等变损失 $l_{\mathrm{task}} + l_{\mathrm{eq}}$ 之和，其中 $l_{\mathrm{eq}}$ 在每步采样 $B=64$ 组高斯三元组与 $S=24$ 个群元素计算轨道方差。视觉 Transformer 向量场实验采用 11 层 $D_4$-等变 ViT 骨干（288 通道即 36 份正则表示，6 头）接 1 层无约束 6 头 MHSA 与线性读出（无残差、无 MLP、无归一化），在 40,000 张 $256\times 256$ 合成向量场图像上以纯 MSE 损失（不加显式等变损失）配合随机 $D_4$ 数据增强与颜色扰动训练 200 epoch（batch size 64，AdamW，weight decay 0.05，余弦学习率 $5\times 10^{-4} \to 10^{-5}$）。

## 实验关键数据

### 主实验
下表汇总了本文三类核心实验的关键配置与定量/结构观测结果，分别验证了不可约分支间的不可互学性（Theorem 2）以及无约束 MHSA 在等变压力下涌现的簇轨道结构（Theorem 1）。

| 实验任务 | 对称群与模型配置 | 训练压力 | 核心定量指标 | 观测到的结构 / 结论 |
|----------|------------------|----------|--------------|----------------------|
| 教师-学生分支互学 | $G=D_4$ 正则表示，$H=2, d=4$（6 种等变架构 vs 无约束学生） | 相对 MSE 蒸馏（5 种子最优） | 无约束学生在全部 6 个教师上均收敛至极低损失；等变学生仅在同分支（及 2 例 irrep 包含情形）收敛 | 直接印证单一等变架构只覆盖一个不可约分支，跨分支无法互相表达 |
| 三元模加法 ($p=24$) | $G=C_{24}$，单层无约束 MHSA（$H=32, d=8$） | $l_{\mathrm{task}} + l_{\mathrm{eq}}$，6,000 步 | 训练准确率 100%，测试准确率 100% | 涌现 12 头 $C_{24}/C_2$ 「皇冠」轨道与 8 头 $C_{24}/C_3$ 轨道，精确符合 $24/\omega$-边形交替结构 |
| 三元模加法 ($p=15$) | $G=C_{15}$，单层无约束 MHSA（$H=32, d=8$） | $l_{\mathrm{task}} + l_{\mathrm{eq}}$，40,000 步 | 训练准确率 100%，测试准确率 0%，$l_{\mathrm{eq}} \sim 10^{-4}$ | 26 头经 1 个 3 头簇与 9 个 2 头簇合成 15-轨道（OV 须按簇求和才成正 15 边形）；2 个单点簇；4 头形成仅占 0.48% 平方范数的伪轨道 |
| 三元模加法 ($p=17$) | $G=C_{17}$，单层无约束 MHSA（$H=32, d=8$） | $l_{\mathrm{task}} + l_{\mathrm{eq}}$，40,000 步 | 最终测试准确率 95% | 22 头经 5 对近似两头簇形成 17-轨道，另有 2 个单点轨道与 8 头正八边形伪轨道 |
| 向量场与导数预测 | $G=D_4$，11 层等变 ViT 骨干 + 末层无约束 MHSA（$D=288, H=6$） | 纯 MSE + $D_4$ 数据增强，无 $l_{\mathrm{eq}}$ | 输出 6 个 $D_4$ 等变物理量（$\mathbf{v}$ 及散度、旋度、剪切） | 末层 6 头自发分裂为 4 头 $D_4$-轨道 $\{0,1,2,4\}$ 与 2 个不变单点头 $\{3,5\}$，在数据加权范数下严格构成群同态 |

### 消融实验
在模加法任务与教师-学生实验中，作者重点分析了损失项构成以及不同不可约分支配置对结构涌现与表达能力的影响。

| 实验维度 / 配置 | 关键表现 | 说明 |
|-----------------|----------|------|
| 模加法：仅 $l_{\mathrm{task}}$（无 $l_{\mathrm{eq}}$） | 学到任务，但不具备全空间等变性 | 输入输出为 one-hot 编码，仅拟合任务无法迫使模型在 $\mathbb{R}^p$ 全空间等变，不会涌现理论轨道 |
| 模加法：仅 $l_{\mathrm{eq}}$（无 $l_{\mathrm{task}}$） | OV 矩阵常常坍缩为零 | 单纯施加等变惩罚容易退化到平凡零解，任务损失与等变损失缺一不可 |
| 模加法：$p=15$（测试 0%）vs $p=24$（测试 100%） | 两者均涌现清晰簇轨道结构 | 说明复杂的头簇与多边形轨道纯粹由等变约束驱动，而非由任务泛化本身产生 |
| 教师-学生：同分支 / 子表示包含（如 $D_4/C_4$ 下 $2B \oplus E_1$ 学 $2E_1$） | 相对 MSE 较低 | 仅当学生架构包含教师所需的全部 irrep 子表示时才能跨分支近似拟合 |
| 教师-学生：异分支且 irrep 不包含 | 相对 MSE 居高不下，无法拟合 | 即使同为 $D_4$-等变且参数规模相同，不同分支间的函数族也近乎互不相容 |
| 视觉 Transformer：欧氏范数 vs 数据分布加权范数 $\langle \cdot, \cdot \rangle_Y$ | 加权范数下群同态精确成立 | 末层无约束注意力只接触骨干输出的子空间，必须在骨干输出协方差诱导的范数下度量才能看清真实等变结构 |

### 关键发现
- **结构完全由等变性驱动，而非任务泛化**：在 $p=15$ 的模加法中，模型虽然达到 100% 训练准确率和 $\sim 10^{-4}$ 的极低等变损失，但测试准确率仅为 0%；即便如此，其 26 个头依然自发形成了包含 3 头簇与 9 个 2 头簇的严格 15 元轨道，并且单个头的 OV 矩阵杂乱无章、唯独按簇求和后才精准落成正 15 边形，这直接验证了 Theorem 1 中「只有纤维和 $R_m$ 才必须等变」的非平凡预言。
- **无显式等变损失也能自然涌现轨道**：在视觉 Transformer 向量场任务中，作者并未对末层无约束 MHSA 施加任何显式等变损失，仅靠前 11 层等变骨干与数据增强，末层 6 个头就自发组织成 $\{0,1,2,4\}$ 的 4 元 $D_4$-轨道与 $\{3,5\}$ 两个不变单点，且反射不变的头在 $A_2$/$B_2$ 轴上被精确钉在零点。
- **近似等变会催生「伪轨道」局部极小**：当头数无法整除群阶（如 $p=15$ 剩余 4 头形成正方形，$p=17$ 剩余 8 头形成正八边形）时，网络会构造出能量占比极小（如 $0.48\%$）或近似旋转不变（八边形逼近圆）的伪轨道，说明精确等变理论向近似等变推广时存在有趣的优化势垒。

## 亮点与洞察
- **从「逐头等变」跃升到「头簇轨道置换」的完整刻画**：此前研究往往默认等变注意力要么每个头各自等变、要么做类似 Platonic Transformer 的群正则复制，而本文用极短的导数与 Vandermonde 论证一次性证明了所有可能的等变 MHSA 都落入 partial $G$-clustering 的有限族中，且明确指出共享 QK 时只需约束 OV 纤维和，干净地补全了全局边界情况。
- **把工程架构选择翻译成神经代数几何计数问题**：借助等变向量丛将头维度秩约束转化为极大子丛的 Zariski 不可约分解，作者不仅定性指出「硬编码等变会丢表达力」，更给出了具体可算的下界 $\frac{1}{H!} c_{G,d}(\rho)^{2H}$——在常规 ViT 尺寸下算出 $1.6 \times 10^{96}$ 这样极具冲击力的数字，直观揭示了同规模等变架构背后隐藏的巨大隐式归纳偏置。
- **可迁移的机械可解释性分析范式**：利用群不可约表示（irrep）子空间投影，并在中间层引入由上游特征均值与协方差定义的分布加权范数 $\langle M, M' \rangle_Y$，使研究者能够在不加显式正则的真实深度网络中精准定位「有效子空间」里的对称结构。这一诊断工具可直接迁移到分析多模态或物理仿真 Transformer 是否真正学会了隐含对称性。

## 局限与展望
- **仅覆盖单层 MHSA，尚未推广至完整 Transformer 块与多层堆叠**：Theorem 1 严格针对单层 MHSA（不含残差连接、LayerNorm 与 MLP），在多层交互下是否存在类似 ReLU-MLP 那样的跨层抵消或意外等变配置仍是开放问题。
- **理论局限于精确等变，尚无近似等变的定量稳定性界**：代数几何分解严重依赖精确等变给出的代数方程，无法直接刻画「当模型 $\epsilon$-近似等变时，参数距离等变轨迹有多近」；因此对实验中观察到的正方形与八边形「伪轨道」目前仍只能给出启发式解释。
- **覆盖模型的计算效率与极小性未解**：群平均构造虽在参数量不变的前提下用 $H|G|$ 个头实现无损覆盖，但前向计算量膨胀 $|G|$ 倍，且并非已知的最小头数上界；未来值得探索在给定群 $G$ 与常用表示（如 $D_4$ 正则表示）下，实现无损覆盖所需的极小头数或更高效的傅里叶域参数化方案。
- **实验主要集中在合成与受控诊断任务**：虽然实验清晰展示了理论预言的几何现象，但并未在真实大规模视觉或科学计算基准上系统评估不同不可约分支（不同 partial $G$-clustering 与子表示选择）对下游泛化性能与样本效率的实际影响。

## 相关工作与启发
- **vs 等变注意力架构（Romero & Cordonnier, 2021; Platonic Transformers, Islam et al., 2025; Ông & Bökman, 2026）**：这些工作提出了具体的群等变自注意力实现，但基本只覆盖了本文理论家族中的两个极端特例（平凡头作用下的逐头等变，或自由群作用下的头复制）；本文指出在这两极之间还存在庞大的中间分支家族，且任何固定架构都在隐式地只押注其中一支。
- **vs 线性网络等变轨迹与神经代数几何（Kohn et al., 2025; Marchetti et al., 2025）**：Kohn 等人揭示了有秩约束两层线性网络的等变轨迹分裂为多个不可约分支；本文将这一现象推广至带非线性 softmax 的多头自注意力，证明其同样受限于头维度秩约束而产生组合爆炸的分支数，且同样可通过放宽宽度/头数（群平均）合并为单一覆盖模型。
- **vs ReLU-MLP 的非逐层等变配置（Agrawal & Ostrowski, 2023）与 MHSA 可辨识性（Henry, 2026; Shahverdi et al., 2026）**：与 ReLU-MLP 存在难以预料的全局等变配置不同，本文证明单层 MHSA 不存在「意外」等变参数化；同时相比 Henry (2026) 的泛化可辨识性结果，本文 Theorem 1/3 给出了允许 QK 矩阵重合的全局刻画，为计数极大不可约分支奠定了必要基础。
- **vs 模加法机械可解释性（Nanda et al., 2023; Zhong et al., 2023）**：先前工作发现单块 Transformer 在模加法中会学出傅里叶特征；本文进一步在单层多头注意力中揭示了群对称性如何在多头间以多边形、皇冠与头簇纤维和的形式进行几何组织。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次给出等变 MHSA 的完备全局结构刻画与不可约分支组合下界，立意尖锐且将神经代数几何与等变 Transformer 深度打通。
- 实验充分度: ⭐⭐⭐⭐ 三个受控实验（师生分支隔离、模加法、向量场 ViT）与理论高度契合且细节扎实，但缺少真实下游基准上不同分支的泛化对比。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、直觉与形式化证明衔接顺畅，正反两面的工程启示提炼清晰，附录证明（含 Lean 形式化校验）非常规范。
- 价值: ⭐⭐⭐⭐⭐ 为等变 Transformer 架构设计提供了根本性的理论边界认知，也为理解普通 Transformer 如何自发编码数据对称性提供了直接的几何工具。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Universal interpolation for deep residual self-attention networks](universal_interpolation_for_deep_residual_self-attention_networks.md)
- [\[AAAI 2027\] Exact Hessian-Commutant Learning of Orthogonal Multi-Head Softmax Attention](../../AAAI2027/learning_theory/exact_hessian-commutant_learning_of_orthogonal_multi-head_softmax_attention.md)
- [\[ICLR 2027\] Weighting Schedules Govern What and When Score-Based Generative Models Learn from Multimodal Data](weighting_schedules_govern_what_and_when_score-based_generative_models_learn_fro.md)
- [\[ICLR 2027\] When do data mixtures improve scaling laws? Insights from high-dimensional regression.](when_do_data_mixtures_improve_scaling_laws_insights_from_high-dimensional_regres.md)
- [\[ICLR 2026\] The Effect of Attention Head Count on Transformer Approximation](../../ICLR2026/learning_theory/the_effect_of_attention_head_count_on_transformer_approximation.md)

</div>

<!-- RELATED:END -->
