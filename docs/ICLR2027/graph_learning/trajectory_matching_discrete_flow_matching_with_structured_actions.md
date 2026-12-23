---
title: >-
  [论文解读] Trajectory Matching: Discrete Flow Matching with Structured Actions
description: >-
  [ICLR 2027][图学习][离散流匹配] 本文提出轨迹匹配（Trajectory Matching）框架，通过在训练时对连接源状态与目标状态的完整动作轨迹（而非仅端点对）进行条件化，将离散流匹配推广至可变尺寸、多组件协同且存在前置依赖的用户自定义动作空间，在树生成上实现 100% 构造级合法性，并将 MOSES 分子生成合法率从 92.8% 提升至 99.2%。
tags:
  - "ICLR 2027"
  - "图学习"
  - "离散流匹配"
  - "结构化动作空间"
  - "轨迹匹配"
  - "图生成"
  - "分子生成"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/graph_learning/trajectory_matching_discrete_flow_matching_with_structured_actions/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/graph_learning/trajectory_matching_discrete_flow_matching_with_structured_actions/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Trajectory Matching: Discrete Flow Matching with Structured Actions

**会议**: ICLR 2027  
**arXiv**: [2610.32602](https://arxiv.org/abs/2610.32602)  
**领域**: 图学习  
**关键词**: 离散流匹配, 结构化动作空间, 轨迹匹配, 图生成, 分子生成  
**网页版**: [https://papernotes.org/ICLR2027/graph_learning/trajectory_matching_discrete_flow_matching_with_structured_actions/](https://papernotes.org/ICLR2027/graph_learning/trajectory_matching_discrete_flow_matching_with_structured_actions/)  

## 一句话总结
本文提出轨迹匹配（Trajectory Matching）框架，通过在训练时对连接源状态与目标状态的完整动作轨迹（而非仅端点对）进行条件化，将离散流匹配推广至可变尺寸、多组件协同且存在前置依赖的用户自定义动作空间，在树生成上实现 100% 构造级合法性，并将 MOSES 分子生成合法率从 92.8% 提升至 99.2%。

## 研究背景与动机
在分子图、语法树与代码等结构化离散生成任务中，最符合领域规律的生成单元往往不是单个分量的独立修改，而是更丰富的结构化动作——例如向部分分子接上一个完整环状片段、同时插入新原子及其化学键，或在树结构中为已有节点挂载子节点。这类动作能够改变状态规模、一次性修改多个分量，且动作之间存在明确的前置依赖（如添加化学键前，其两端原子必须已经存在）。在自回归模型中，基于片段的分子生成（如 Junction Tree VAE）和插入式图生成（如 GraphRNN）早已证明了领域对齐动作空间的巨大收益，但自回归范式绑定了固定生成顺序与串行解码。

然而，现有的离散流匹配（DFM，如 DeFoG）与离散扩散模型（如 DiGress）却很难表达此类结构化动作。其根本矛盾源于「端点条件化」范式：标准 DFM 仅以源状态与目标状态这对端点为条件来定义连续时间马尔可夫链（CTMC）的条件速率；在组合爆炸的离散状态空间上，为了让条件速率可解析计算且易于采样，现有方法不得不假设状态尺寸固定、每次动作只改单个分量且各分量演化相互独立，从而将速率按分量因式分解。近期虽然有 Edit Flows、GrIDDD 等工作尝试放宽固定尺寸限制，但它们本质上是通过引入对齐增广空间或辅助尺寸预测头，将插入与删除再次规约为单分量的因式分解更新，依然无法原生支持多组件原子动作与通用前置依赖关系。

本文的切入点是跳出「仅对端点条件化」的束缚：既然直接从端点反推复杂动作的条件速率很困难，不妨显式引入一条连接端点的完整动作序列作为条件变量，让轨迹固定「执行哪些动作及先后顺序」，而条件流只需随机化「每个动作在何时发生」。**核心 idea：提出轨迹匹配（Trajectory Matching），以完整动作轨迹为条件构造免模拟、可解析的 CTMC 速率目标，并结合 Rao-Blackwell 化方差缩减与依赖 DAG 分层实例化，将离散流匹配的动作词表本身转化为可自由设计的建模选择。**

## 方法详解

### 整体框架
轨迹匹配将离散生成建模为在一般离散状态空间上的动作驱动 CTMC：在状态 $s$ 与时间 $t$，模型预测每个可用动作 $a \in A(s)$ 的触发速率 $u_t^\theta(s, a) \ge 0$。训练时，先从端点耦合分布采样源状态与目标状态，再按领域设计的依赖结构采样一条完整动作轨迹 $\tau$ 并通过二项分布直接抽取中间状态 $s_t$；接着构造闭式条件速率或其 Rao-Blackwell 化平均目标，用分解式 Bregman 损失训练图 Transformer 网络。采样阶段则从源分布出发，利用学到的边缘速率执行并行欧拉积分，单步即可同时触发多个兼容动作。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["源状态 s_I 与目标状态 s_F"] --> B["依赖 DAG 与层级动作分布<br/>定义动作词表 A 与轨迹分布 q(τ|s_I, s_F)"]
    B --> C["轨迹条件流与闭式路径<br/>抽样轨迹 τ 与步数 K_t~Bin(n,t) 得中间态 s_t"]
    C --> D["Rao-Blackwell 化方差缩减目标<br/>对经过 s_t 的轨迹后验取期望得稠密目标速率"]
    D --> E["稀疏速率分解与并行欧拉采样<br/>正性概率头 + 对数速率头训练，并行欧拉步生成"]
    E --> F["生成的结构化离散对象（树 / 分子图）"]
```

### 关键设计

**1. 依赖 DAG 与层级动作分布：把动作词表与前置约束统一纳入同一框架**

为了在保持训练可解析的同时覆盖从完全独立到强依赖的各类领域动作，论文将轨迹分布 $q(\tau \mid s_I, s_F)$ 划分为三个递增的通用层级。最基础的是「独立固定动作分布」：端点间所需动作集合固定且两两可交换，轨迹在其全排列上均匀分布；定理 4.4 证明，此时轨迹匹配与标准因式分解 DFM 具有完全相同的梯度与最优解，从而严格涵括既有 DFM 方法。

在此之上，论文引入「依赖固定动作分布」，用有向无环图（DAG）刻画动作间的前置约束（如添加子节点前必须存在父节点），并令轨迹在所有合法拓扑序上均匀分布。当依赖 DAG 为森林时（如树生成 `GrowHierarchy` 与通过 SSSR 环合并构造结构动作树的分子片段生成 `FragGrow`），每个当前可执行动作的速率可以按其在剩余子树中的后代规模闭式计算，从而自然在「无序独立」与「全序自回归」之间连续插值。对于存在多种分解路径的更一般场景（如分子成环既可由加原子也可由加键完成），论文进一步引入潜变量 $z$（例如随机生成树或 Edit Flows 中的序列对齐），将轨迹分布写成混合形式 $q(\tau \mid s_I, s_F) = \mathbb{E}_{z}[q(\tau \mid z, s_I, s_F)]$；针对 `AtomGrow` 和 `MolEdit` 中「森林 + 多父节点汇点（sink）」的依赖结构，论文推导出森林独立演化、汇点在其全部前置完成后于剩余时间均匀触发的精确条件路径，使得加键与删原子等双前置操作同样拥有闭式速率。

**2. 轨迹条件流与闭式路径：以完整动作序列换取免模拟训练**

传统端点条件化之所以难以处理多组件或可变尺寸动作，是因为同一对端点之间往往存在大量相互依赖的不同动作路径，无法直接写出合法的端点条件速率。轨迹匹配改为以一条具体动作序列 $\tau: s_0 \xrightarrow{a_1} s_1 \xrightarrow{a_2} \cdots \xrightarrow{a_n} s_n$ 为条件，并假设 $n$ 个动作的执行时刻服从 $[0,1]$ 上 $n$ 个独立均匀随机变量的次序统计量，由此得到仅在当前下一步动作上非零的闭式条件速率：

$$u_t(s, a \mid \tau) = \sum_{i=0}^{n-1} \mathbf{1}[s = s_i \land a = a_{i+1}] \cdot \frac{n - i}{1 - t}$$

该速率诱导的边缘路径具有极简闭式表达：截至时刻 $t$ 已执行的动作数 $K_t \sim \text{Bin}(n, t)$，因此训练时无需模拟整个 CTMC，只需采样整数 $K_t$ 即可直接定位中间状态 $s_{K_t}$。论文通过 Kolmogorov 前向方程证明（定理 3.2、命题 3.3 与推论 3.4），用 Bregman 散度拟合该条件速率所得到的梯度与直接拟合边缘速率完全一致，在模型容量充足时唯一最优解即可精确生成从源分布到目标分布的边缘流。

**3. Rao-Blackwell 化方差缩减目标：同时监督所有合法下一步动作**

单条轨迹条件下的监督信号非常稀疏——在中间状态 $s$ 处只有该轨迹的唯一后续动作具有正速率，导致随机梯度方差偏高。论文观察到，在给定端点 $(s_I, s_F)$ 下，往往有多条合法轨迹都会在时刻 $t$ 途经同一状态 $s$ 并指向不同的合理下一步动作。因此，可以通过对经过 $s$ 的轨迹后验 $p_t(\tau \mid s, s_I, s_F)$ 求期望，构造 Rao-Blackwell 化目标速率 $\bar{u}_t(s, a \mid s_I, s_F) = \mathbb{E}_{\tau \sim p_t(\cdot \mid s, s_I, s_F)}[u_t(s, a \mid \tau)]$。

利用全方差公式与 Bregman 散度梯度关于第一参数的线性性，论文证明该目标保持期望梯度与最优解不变，且逐分量严格降低梯度方差（命题 B.2、B.3）。在森林型依赖 DAG 上，该平均速率直接化简为闭式公式：

$$\bar{u}_t(s, a \mid s_I, s_F) = \mathbf{1}[a \in \text{roots}(\alpha(s, s_F))] \cdot \text{desc}_{\alpha(s, s_F)}(a) \cdot \frac{1}{1 - t}$$

直观上看，依赖链条更长、后续挂靠动作更多的根节点动作会获得更高的目标速率，从而引导模型优先搭建骨架、再填充末端细节；而在独立动作下每个后代数为 1，自动退化为标准 DFM 的均匀速率 $1/(1-t)$。

**4. 稀疏速率分解与并行欧拉采样：稳定拟合稀疏速率并保持并行解码**

即便经过 Rao-Blackwell 化，大规模图状态下的绝大多数候选动作目标速率仍为 0，直接回归原始速率容易出现数值不稳定。模型沿用 DiGress/DeFoG 的置换等变图 Transformer 骨干（额外加入当前节点数 $|V(s)|$ 的 RBF 编码以适配可变尺寸状态），并借鉴 OneFlow 将预测速率分解为「正性概率头」与「对数速率幅值头」的乘积 $u_t^\theta(s, a) = h_t^\theta(s, a) \cdot \exp(g_t^\theta(s, a))$，其中 $h_t^\theta$ 用二元交叉熵预测动作速率是否大于 0，幅值头仅在正样本上计算 Bregman 散度。命题 G.1 证明该分解损失的总体最优解仍精确等于边缘速率 $u_t(s, a)$。

采样阶段采用标准欧拉积分：在步长 $h$ 的每一步中，对每个可用动作独立以概率 $h \cdot u_t^\theta(s, a)$ 采样并同步执行兼容动作。虽然单条训练轨迹每次只监督一个动作，但模型学到的是对所有合法轨迹取边缘后的速率，因此在任意时刻都会给多个并行分支分配正质量，避免退化为逐个动作的串行自回归解码。

### 损失函数 / 训练策略
设训练目标速率为 $R$（可取单轨迹速率 $u_t$ 或 Rao-Blackwell 化速率 $\bar{u}_t$），记指示变量 $Y = \mathbf{1}[R > 0]$、幅值预测 $m^\theta = \exp(g_t^\theta(s,a))$，则每个动作的分解训练损失为：

$$\ell_{\mathrm{dec}}(\theta) = \mathbb{E}\!\left[\operatorname{BCE}(Y, h^\theta) + Y \cdot D(R, m^\theta) \mid t, s, a\right]$$

所有实例共用同一套训练与采样管线：单张 A100 GPU 上使用 Adam（固定学习率 $2 \times 10^{-4}$、无权重衰减、梯度 $L_2$ 裁剪 1.0、EMA 衰减 0.9999），时间 $t \sim \text{Uniform}(0,1)$，条件流时间调度采用线性或 DeFoG 的 `polydec` 调度。训练步数为 Tree 5,000 步（< 1 小时）、QM9/ZINC 200,000 步（约 8 / 24 小时）、MOSES 500,000 步（约 48 小时）；默认采样步数为 Tree 1,000 步、分子数据集 500 步，且未启用 DeFoG 的目标引导或时间扭曲等采样期技巧。此外，针对节点与边特征，论文默认采用「独立特征编辑动作」（Strategy B），允许模型在轨迹后续步骤中修正早期插入节点的属性。

## 实验关键数据

### 主实验
论文在树生成（Tree）以及分子图生成（QM9、ZINC250K、MOSES）上对比了固定尺寸与可变尺寸两类基线，并在同一领域实例化了四种不同动作空间（`BondEdit`、`MolEdit`、`AtomGrow`、`FragGrow`）。

| 数据集 / 模型 | 类别 | V.U.N. / Val. ↑ | Uniq. ↑ | FCD ↓ | Ratio / NSPDK ↓ | 说明 |
|------|------|------|------|------|------|------|
| **Tree** - DiGress | 固定尺寸扩散 | 90.0% | 100.0% | — | 1.6 | Ratio 指标 |
| **Tree** - DeFoG | 固定尺寸流匹配 | 96.5±2.6% | 100.0% | — | **1.6±0.4** | 10 步欧拉时合法率跌至 ~8% |
| **Tree** - HSpectre | 自回归+扩散 | 100.0% | 100.0% | — | 4.0 | 无构造级合法保证 |
| **Tree** - **GrowHierarchy (本文)** | 可变尺寸轨迹匹配 | **100.0±0.0%** | **100.0%** | — | 2.5±0.6 | 10–1000 步全程 100% 合法 |
| **ZINC** - DeFoG | 固定尺寸流匹配 | **99.2±0.1%** | 99.99% | 1.43±0.02 | 0.8±0.1 | NSPDK ($\times 10^3$) |
| **ZINC** - GrIDDD | 可变尺寸扩散 | 85.3% | 99.95% | 4.30 | 2.3 | 辅助尺寸预测头 |
| **ZINC** - **BondEdit (本文)** | 固定尺寸轨迹匹配 | 98.8±0.1% | 99.98% | 1.41±0.02 | 0.5±0.0 | 对标因式分解 DFM |
| **ZINC** - **AtomGrow (本文)** | 可变尺寸轨迹匹配 | 98.2±0.1% | **100.00%** | 1.24±0.03 | 0.6±0.1 | 单原子/单键生长 |
| **ZINC** - **FragGrow (本文)** | 可变尺寸轨迹匹配 | 98.9±0.0% | **100.00%** | **1.22±0.03** | **0.4±0.0** | 环片段原子动作 |
| **MOSES** - DiGress | 固定尺寸扩散 | 85.7% | 100.0% | 1.19 | — | Filters 97.1% |
| **MOSES** - Cometh | 固定尺寸扩散 | 90.5% | 99.9% | 1.27 | — | Filters 99.1% |
| **MOSES** - DeFoG | 固定尺寸流匹配 | 92.8% | 99.9% | 1.95 | — | Filters 98.9% |
| **MOSES** - GraphINVENT | 自回归 | 96.4% | 99.8% | 1.22 | — | Filters 95.0% |
| **MOSES** - GrIDDD | 可变尺寸扩散 | 79.6% | 99.9% | 1.67 | — | Filters 84.7% |
| **MOSES** - **AtomGrow (本文)** | 可变尺寸轨迹匹配 | 82.0% | **100.0%** | **0.94** | — | Filters 98.1%，FCD 最优 |
| **MOSES** - **FragGrow (本文)** | 可变尺寸轨迹匹配 | **99.2%** | 99.9% | 1.21 | — | Filters **99.3%**，合法率 +6.4% |

在零样本下游任务上，同一个在 ZINC 上用随机 1–2 个根原子训练的 `AtomGrow` 冻结模型直接将初始态 $s_I$ 设为给定片段即可执行子结构扩展与连接，显著超越需要预设目标尺寸并冻结条件的 `BondEdit`：

| 下游任务（ZINC 零样本） | 评测范围 | BondEdit (基线) | AtomGrow (本文) | 提升 |
|------|------|------|------|------|
| 子结构扩展（Valid & Connected ↑） | 11 种种子子结构（含 OOD） | 33.8% | **94.6%** | +60.8% |
| 子结构连接（Valid & Connected ↑） | 6 组不连通子结构对 | 57.0% | **78.8%** | +21.8% |

### 消融实验

| 实验组 | 配置 | 关键指标 | 说明 |
|------|------|------|------|
| 损失函数消融（Tree, GrowHierarchy） | Decomposed Loss（默认） | Deg 0.0006 / Spec 0.0072 / Val 100.0% | 与直接 Bregman 损失表现持平略优 |
| 损失函数消融（Tree, GrowHierarchy） | Direct Bregman Loss | Deg 0.0008 / Spec 0.0085 / Val 100.0% | 验证分解损失的一致性 |
| 轨迹策略消融（QM9, AtomGrow） | Random 顺序 | Val 98.8% / Uniq 97.0% / FCD 0.096 | 单轨迹训练目标下对排序策略鲁棒 |
| 轨迹策略消融（QM9, AtomGrow） | BFS 顺序 | Val 98.9% / Uniq 96.6% / FCD 0.092 | FCD 略优 |
| 轨迹策略消融（QM9, AtomGrow） | DFS 顺序 | Val 98.8% / Uniq 96.8% / FCD 0.098 | 与 Random 基本持平 |
| 低步数采样（ZINC, 5 步欧拉） | BondEdit vs FragGrow | 48% vs **78%** 合法率 | 片段动作大幅降低所需积分步数 |
| 方差缩减（ZINC, AtomGrow） | 单轨迹 $u_t$ vs Rao-Blackwell $\bar{u}_t$ | 达 ≥95% 合法率所需轮次减半 | 最终合法率相近（~97–99%），收敛更稳 |

### 关键发现
- **动作空间的领域归纳偏置直接决定低步数与复杂分布上限**：在 Tree 上，`GrowHierarchy` 的动作空间在构造上排除成环与断连，即使压缩到 10 步欧拉积分仍保持 100% 合法，而 DeFoG 崩塌至 ~8%；在 MOSES 上，`FragGrow` 将环系打包为原子动作，不仅将合法率从 92.8% 拉升至 99.2%，在 5 步极低采样预算下也比 `BondEdit` 高出约 30 个百分点。
- **框架通用性在因式分解场景下几乎无损**：`BondEdit` 在不加采样期技巧的情况下即追平甚至在 ZINC FCD（1.41 vs 1.43）与 QM9 FCD（0.085 vs 0.12）上优于 DeFoG，印证了定理 4.4 的等价性。
- **有意义的中间态解锁零样本可控生成**：因为 `AtomGrow` 的训练轨迹天然经过合法的部分分子，推理时只需把 $s_I$ 设为种子子结构（或两个不连通片段），并调节欧拉起始时间 $t \in \{0.2, 0.4, 0.6, 0.8\}$ 即可无训练地控制修饰幅度或连接桥长度。
- **计算开销可通过异步数据加载隐藏，但单步吞吐略降**：在 QM9 上 CPU 轨迹构造与 GPU 训练重叠后，数据加载等待时间低于 1 ms/step；端到端训练吞吐比 DeFoG 低 10–14%，500 步采样吞吐低 22–25%，但更强的归纳偏置允许使用更小模型或更少采样步数（如 Tree 训练总时长从 ~8 小时降至 <1 小时）。

## 亮点与洞察
- **把「端点条件化」升维为「轨迹条件化」，打破了 DFM 的因式分解紧箍咒**：通过让轨迹决定「做什么和先后依赖」、让 CTMC 仅决定「何时发生」，在不放弃免模拟训练和边缘流一致性的前提下，首次把 DFM 的动作词表开放为可自由设计的建模维度。
- **用依赖 DAG 统一了独立并行生成与串行自回归生成的光谱**：无边 DAG 退化为标准 DFM，链式 DAG 退化为固定顺序自回归，森林 DAG 则给出了「按剩余子树规模加权」的优雅闭式速率，天然鼓励先搭主干、再长分支。
- **「对齐训练中间态与下游条件态」的迁移思路极具复用价值**：过去大家只把流匹配的中间态当成噪声过渡，而本文展示了只要让轨迹经过有意义的合法部分结构，单一无条件模型就能直接零样本支持局部扩展、片段连接等条件生成任务，该思路可直接迁移到代码 AST 补全、3D 分子骨架生长与层次规划等领域。

## 局限与展望
- **依赖领域专属的动作空间与轨迹分布设计**：当任务超出独立固定动作与森林依赖 DAG 时（如复杂环系或双向编辑），高效采样 $q(\tau \mid s_I, s_F)$ 和推导闭式 Rao-Blackwell 速率（如森林+汇点构造）仍需一定的方法学设计工作；若任务本身适合分量独立编辑，复杂动作并无额外收益。
- **实验领域覆盖仍局限于 2D 图结构**：当前验证仅覆盖合成树和 2D 分子图（Tree、QM9、ZINC、MOSES），尚未在自然语言、代码 AST、蛋白质序列或 3D 分子构象等其他离散/混合模态上实证检验；此外，分子动作空间尚未在动作层面硬约束化学价态，仍可能出现少量价态违例。
- **轨迹分布 $q$ 目前由人工固定，未来可联合学习**：如论文附录所指出的，结合可学习的插入/生成顺序动力学（类似 LoFlexMDM）联合优化 $q(\tau \mid s_I, s_F)$，以及在采样期引入更高效的离散高阶求解器或冲突消解机制，是值得推进的方向。

## 相关工作与启发
- **vs DeFoG / DiGress（固定尺寸因式分解图流匹配与扩散）**：DeFoG 和 DiGress 仅对端点条件化并将速率按节点/边分量独立分解，因此必须固定图尺寸且无法表达动作前置约束；本文严格涵括此类方法（`BondEdit`），并通过 `FragGrow`/`AtomGrow` 证明结构化动作在复杂分子分布（MOSES）和低步数采样上的显著优势，代价是单步吞吐略低（10–25%）。
- **vs Edit Flows（文本可变长编辑流）**：Edit Flows 通过将序列映射到带空符号的对齐增广空间，使插入与删除规约为单分量因式分解更新；本文在附录 F.1 证明 Edit Flows 是轨迹匹配在潜对齐变量与均匀排列下的特例，并进一步突破了其无法处理多组件动作（如一次插入整个环片段）与显式前置依赖（如加键需两端原子存在）的限制。
- **vs GrIDDD（可变尺寸图扩散）**：GrIDDD 通过在固定尺寸图扩散外挂辅助尺寸预测模型来实现增删节点；本文直接将增删原子、化学键与片段纳入统一的 CTMC 动作速率中，避免了两套动力学失配，在 ZINC（合法率 98.9% vs 85.3%）与 MOSES（99.2% vs 79.6%）上均大幅领先。
- **vs GFlowNets / 自回归图生成（如 GraphINVENT、Junction Tree VAE）**：GFlowNets 同样在动作 DAG 上定义轨迹分布，但面向按奖励采样并通过流平衡损失训练；自回归模型虽擅长结构化动作却受限于固定顺序串行生成。轨迹匹配用免模拟的条件速率匹配精确拟合数据分布，同时保留非自回归并行采样能力。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将离散流匹配从端点条件化推广到完整轨迹条件化，理论严格统一了因式分解 DFM、Edit Flows 与带前置依赖的结构化动作生成，范式级创新清晰。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖树与三个主流分子基准（QM9/ZINC/MOSES）、四种动作空间、零样本下游任务及吞吐/步数/方差缩减消融，但尚未验证文本、代码或 3D 结构等非 2D 图领域。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严谨（从 Kolmogorov 前向方程到 Rao-Blackwell 方差缩减与森林+汇点构造脉络清晰），图示直观，局限与开销交代诚实。
- 价值: ⭐⭐⭐⭐⭐ 显著拓展了离散流匹配的设计空间，为需要结构约束、可变尺寸和局部条件补全的离散生成任务提供了通用且实用的蓝图。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Topological Flow Matching](../../ICLR2026/graph_learning/topological_flow_matching.md)
- [\[ICLR 2026\] Bures-Wasserstein Flow Matching for Graph Generation](../../ICLR2026/graph_learning/bures-wasserstein_flow_matching_for_graph_generation.md)
- [\[NeurIPS 2026\] DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation](../../NeurIPS2026/graph_learning/disrfm_polar_riemannian_flow_matching_for_structure-preserving_graph_domain_adap.md)
- [\[ICLR 2026\] Discrete Bayesian Sample Inference for Graph Generation](../../ICLR2026/graph_learning/discrete_bayesian_sample_inference_for_graph_generation.md)
- [\[ECCV 2024\] Synchronous Diffusion for Unsupervised Smooth Non-Rigid 3D Shape Matching](../../ECCV2024/graph_learning/synchronous_diffusion_for_unsupervised_smooth_non-rigid_3d_shape_matching.md)

</div>

<!-- RELATED:END -->
