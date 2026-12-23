---
title: >-
  [论文解读] Efficient Long-Horizon Learning for Learned Optimization
description: >-
  [ICLR 2027][优化/理论][学习优化器] 本文提出面向学习优化器的高效长时域元训练算法 ELO，结合按进度选点的恢复缓冲区与解耦方向和幅度的渐进式专家监督，仅需不到 7 小时单卡 H100 元训练即可让学习优化器在 ImageNet-1K 图像分类和 GPT-2 语言模型预训练上超越精心调参的 AdamW 与 Muon。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "学习优化器"
  - "长时域元训练"
  - "恢复缓冲区"
  - "渐进式专家监督"
  - "持续进化策略"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/efficient_long-horizon_learning_for_learned_optimization/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/efficient_long-horizon_learning_for_learned_optimization/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Efficient Long-Horizon Learning for Learned Optimization

**会议**: ICLR 2027  
**arXiv**: [2607.06772](https://arxiv.org/abs/2607.06772)  
**OpenReview**: [https://openreview.net/forum?id=xLkfjG1wVy](https://openreview.net/forum?id=xLkfjG1wVy)  
**代码**: [https://github.com/xiaol827/ELO](https://github.com/xiaol827/ELO)  
**领域**: 优化/理论  
**关键词**: 学习优化器, 长时域元训练, 恢复缓冲区, 渐进式专家监督, 持续进化策略  
**网页版**: [https://papernotes.org/ICLR2027/optimization/efficient_long-horizon_learning_for_learned_optimization/](https://papernotes.org/ICLR2027/optimization/efficient_long-horizon_learning_for_learned_optimization/)  

## 一句话总结
本文提出面向学习优化器的高效长时域元训练算法 ELO，结合按进度选点的恢复缓冲区与解耦方向和幅度的渐进式专家监督，仅需不到 7 小时单卡 H100 元训练即可让学习优化器在 ImageNet-1K 图像分类和 GPT-2 语言模型预训练上超越精心调参的 AdamW 与 Muon。

## 研究背景与动机
学习优化器（Learned Optimizers, LOs）希望用小型神经网络替代 AdamW、Muon 等手工设计优化器，通过跨任务元学习自动发现更优的参数更新规则。近年来，该方向在架构与归纳偏置上取得了持续进展，例如逐参数 MLP（如 `small_fc`）、结合牛顿-舒尔茨（Newton-Schulz）矩阵正交化的 `Celo2`，以及引入名义下降项和 $\mu$P 参数化等改进。然而，尽管架构日趋精巧，现有元训练管线在扩展到长时域优化时仍然效率低下，训练出的学习优化器在真实下游任务上常常难以与成熟的手工优化器匹敌。

问题的根源在于主流时域采样策略（对数均匀采样或课程学习采样）每次重置内层任务时都从随机初始化重新开始。在内层优化展开中，早期步数累积的更新误差小、元梯度干净，学习优化器很快就能学会前期下降行为；而在后期步数中，每一步的小误差会沿轨迹不断放大，导致训练发散或饱和。持续从零重启意味着大量元训练算力被反复消耗在已经学会的早期区间，而真正决定下游成败的长时域失败区间却严重训练不足。反过来，如果直接把未成熟的学习优化器推向长时域状态，累积误差又会引发剧烈的元梯度噪声甚至训练崩溃。

本文从“算力重分配”与“渐进稳定化”两个角度同时破局：一方面让内层展开能够从历史轨迹中濒临发散或饱和的关键状态直接续跑，避免重复刷早期步数；另一方面在元训练前期借助可靠的手工专家优化器稳住轨迹并提供干净的模仿信号，随后平滑过渡到纯任务驱动优化。**核心 idea：将记录历史最优进度点的恢复缓冲区与解耦方向、幅度监督的渐进式专家引导相结合，在固定算力预算下安全且高效地训练学习优化器应对长时域优化挑战。**

## 方法详解

### 整体框架
ELO（Efficient Long-hOrizon learning）在标准的持续进化策略（PES）截断元训练框架上构建了一个闭环的长时域外层更新流程。在每个外层步 $t$ 开始时，系统先以一定概率从恢复缓冲区中取出历史内层检查点续跑，否则从随机初始化启动；在随后的内层展开中，同时运行手工专家优化器与学习优化器，按线性进度 $\alpha_t$ 融合二者的参数更新以维持轨迹稳定，并计算解耦模仿损失与任务损失的加权元损失；展开结束后，系统挑出轨迹中累计降损最大的检查点写回缓冲区，最后用 PES 估计无偏元梯度并更新学习优化器参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["外层步 t 开始<br/>按概率 P_B 选择起点"] -->|续跑| B["恢复缓冲区<br/>取出历史最优进度点与 PES 状态"]
    A -->|重启| C["随机初始化内层状态"]
    B --> D["渐进式轨迹融合<br/>按 α_t 混合专家与 LO 参数更新"]
    C --> D
    D --> E["解耦模仿目标与架构匹配专家<br/>计算方向+幅度模仿损失与任务损失"]
    E --> F["写回本轮最优进度点至缓冲区<br/>并用 PES 更新 LO 参数"]
```

### 关键设计

**1. 恢复缓冲区：将元训练算力重分配至长时域失败区间**

传统随机重启之所以浪费算力，是因为当更新误差按步累积时（$\theta_m - \theta_m^\star \approx \sum_{n=0}^{m-1} C_{n,m}\epsilon_n$），早期区间早已收敛，而真正的失败发生在损失跌到谷底之后的发散或停滞阶段。ELO 在每次长度为 $N$ 的内层展开中实时追踪单步任务损失降幅 $\Delta_n^\ell = \mathcal{L}_{n-1}^{\text{task}} - \mathcal{L}_n^{\text{task}}$，并将其累加为进度分 $V_n = \mathcal{L}_K^{\text{task}} - \mathcal{L}_n^{\text{task}}$（$K$ 为本轮起始内层步）。展开结束后，算法选出进度分最高的步数 $n^\star = \arg\max_n V_n$——也就是本轮达到最低损失、紧接着即将发散或饱和的临界点——将该步的完整内层状态与 PES 扰动累积状态一同存入缓冲区 $\mathcal{B}$。

在新一轮外层迭代开始时，只要缓冲区非空，算法就以概率 $P_{\mathcal{B}}$ 从中均匀采样状态继续向后展开，否则才从随机初始化重新开始。默认将缓冲区容量设为 $C=1$，既实现简单又能避免采样到过时的旧参数轨迹。更重要的是，由于缓冲区完整保存并恢复了 PES 的扰动累加器，论文在附录中证明，从缓冲区续跑得到的元梯度在二次目标下与标准 PES-A 一样严格保持无偏。在基础展开长度仍为 $[100, 2000]$ 的前提下，把 $P_{\mathcal{B}}$ 从 $0.1$ 提高到 $0.9$ 即可让触达的最大内层步数从 $5{,}153$ 跃升至 $91{,}221$。

**2. 渐进式轨迹融合：用专家轨迹稳住长时域前向展开**

单靠高概率的恢复缓冲区会带来严重的训练不稳定：在元训练初期，学习优化器尚未学会可靠的更新策略，一旦频繁从长时域临界点续跑，误差迅速放大，导致 PES 损失差分的信噪比骤降、元梯度范数暴涨甚至彻底崩溃。为解决这一问题，ELO 在每个内层步同时计算专家优化器 $\mathcal{E}$ 与学习优化器 $\mathcal{O}$ 给出的候选参数 $\theta_{n+1}^{\mathcal{E}}$ 和 $\theta_{n+1}^{\mathcal{O}}$，并按线性进度 $\alpha_t = t/(T-1)$ 对下一步状态进行凸组合：

$$\theta_{n+1} = (1 - \alpha_t)\theta_{n+1}^{\mathcal{E}} + \alpha_t\theta_{n+1}^{\mathcal{O}}$$

在元训练最早期（$\alpha_t \approx 0$），内层优化轨迹主要由专家主导，保证了被优化模型始终处于高质量、未发散的参数区域；随着外层训练推进，$\alpha_t$ 平滑增大至 $1$，轨迹控制权逐步完全移交给学习优化器，使其能够独立驾驭长时域优化并摆脱对专家的依赖。

**3. 解耦模仿目标与架构匹配专家：先对齐方向再超越专家**

引入轨迹融合后会产生一个副作用：当 $\alpha_t = 0$ 时，内层状态完全由专家决定，单靠任务损失无法为学习优化器提供有效的元梯度。直接对专家更新量做均方误差（MSE）回归虽然简单，但会把更新方向误差与步长幅度误差耦合在一起，难以精细控制。ELO 将模仿损失显式拆解为余弦方向损失与 $L_2$ 范数幅度差，并以权重 $\lambda$ 平衡二者，再按同一进度 $\alpha_t$ 与内层任务损失混合构成最终元损失：

$$\mathcal{L}_n^{\mathrm{imt}} = \lambda \left(1 - \frac{\Delta\theta_n^{\mathcal{E}} \cdot \Delta\theta_n^{\mathcal{O}}}{\|\Delta\theta_n^{\mathcal{E}}\|_2 \|\Delta\theta_n^{\mathcal{O}}\|_2}\right) + (1 - \lambda)\left|\|\Delta\theta_n^{\mathcal{E}}\|_2 - \|\Delta\theta_n^{\mathcal{O}}\|_2\right|$$

$$\mathcal{L}_n^{\mathrm{meta}} = (1 - \alpha_t)\mathcal{L}_n^{\mathrm{imt}} + \alpha_t\mathcal{L}_n^{\mathrm{task}}$$

实验表明，方向主导的配比（$\lambda = 0.7$）显著优于耦合的 MSE 与幅度主导配置，说明先学准更新方向比精确复刻步长更关键。此外，专家优化器必须与学习优化器的归纳偏置相匹配：逐参数更新的 `small_fc` 搭配 Adam/AdamW 效果最好，而具备牛顿-舒尔茨矩阵正交化能力的 `Celo2` 则以 Muon 为最佳专家。当 $\alpha_t$ 升至 $1$ 时，模仿项完全退出，学习优化器在纯任务损失驱动下能够学会超越原专家的更新规则。

### 损失函数 / 训练策略
所有学习优化器均在 4 个极简 $8\times 8$ 图像分类任务（MNIST、Fashion-MNIST、CIFAR-10、SVHN）上元训练，被优化网络仅为单层、宽度 32 的 MLP。外层共训练 100K 步，批大小 64，外层优化器为 AdamW（余弦学习率在 $\{10^{-3}, 3\times 10^{-4}, 10^{-4}\}$ 中搜索，权重衰减 $10^{-4}$），并沿用 $[0.001, 1000]$ 范围的任务增强。元梯度采用截断长度 $R=50$ 的对抗采样 PES 估计；ELO 的基础展开长度从 $[100, 2000]$ 均匀采样，最终默认超参取方向权重 $\lambda = 0.7$、恢复概率 $P_{\mathcal{B}} = 0.8$、缓冲区容量 $C = 1$。在单卡 H100 上，全部 ELO 模型的元训练总耗时均不足 7 小时。

## 实验关键数据

### 主实验
下游图像分类实验在 $224\times 224$ 分辨率的 ImageNet-1K 上从零训练 ResNet-50 与 ViT-B/16（50K 步，批大小 2048，余弦学习率调度，3 个随机种子均值±标准差）。尽管 ELO 仅在 $8\times 8$ 单层 MLP 上元训练，但在三个验证集上全面超越同架构基线与精细调参的 AdamW。

| 方法 | ResNet-50 IN-1K | ResNet-50 IN-ReaL | ResNet-50 IN-V2 | ViT-B/16 IN-1K | ViT-B/16 IN-ReaL | ViT-B/16 IN-V2 | 6 项均值 |
|------|-----------------|-------------------|-----------------|----------------|------------------|----------------|----------|
| AdamW | 75.81±0.07 | 82.17±0.02 | 63.39±0.15 | 74.03±0.11 | 80.72±0.18 | 61.30±0.27 | 72.90 |
| `small_fc` | 65.31±0.10 | 73.66±0.03 | 53.51±0.11 | 32.10±0.94 | 37.09±1.10 | 25.69±0.88 | 47.89 |
| `CL-small_fc` | 71.91±0.30 | 79.23±0.26 | 59.58±0.30 | 67.65±0.22 | 74.88±0.16 | 54.73±0.27 | 68.00 |
| `Celo2` | 75.76±0.11 | 82.34±0.07 | 63.39±0.27 | 75.86±0.05 | 81.74±0.05 | 62.76±0.09 | 73.64 |
| `ELO-small_fc`（本文） | 74.08±0.16 | 81.13±0.12 | 62.10±0.30 | 75.15±0.07 | 81.69±0.05 | 62.08±0.10 | 72.70 |
| `ELO-Celo2`（本文） | **76.11±0.09** | **82.70±0.02** | **64.03±0.39** | **76.42±0.28** | **82.26±0.31** | **63.89±0.32** | **74.24** |

在分布外语言模型预训练任务（FineWeb 数据集）上，作者评测了 GPT-2（30M 训练 0.6B token、124M 训练 2.5B token）以及 GPT-3（1.3B 训练约 10B token）。在两个 GPT-2 规模上，`ELO-small_fc` 与 `ELO-Celo2` 均大幅优于对应基础学习优化器，且 `ELO-Celo2` 取得全场最低验证损失，同时击败了调优后的 AdamW 与 Muon；在 1.3B 规模的 GPT-3 上，`ELO-Celo2` 仍显著优于基础 `Celo2` 与 AdamW，仅次于专门针对矩阵层设计的 Muon。

### 消融实验
下表汇总了单卡 H100 上 100K 外层步的元训练开销（Table 2），以及针对核心组件与超参的消融结论（原文图 4、图 7、图 8）。

| 方法 / 配置 | 架构 | 单步中位耗时 (s) | 总耗时 | 相对基线开销 | 关键表现与说明 |
|-------------|------|------------------|--------|--------------|----------------|
| `small_fc` | `small_fc` | 0.116 | 3h14m | – | 随机重启基线，长时域泛化差（6 项均值 47.89） |
| `CL-small_fc` | `small_fc` | 0.122 | 3h23m | +4.6% | 课程学习+交替离线模仿，均值升至 68.00 |
| `ELO-small_fc` | `small_fc` | 0.158 | 4h23m | +35.6% | 完整 ELO，均值跃升至 72.70，逼近 AdamW |
| `Celo2` | `Celo2` | 0.187 | 5h11m | – | 矩阵正交化学习优化器基线，均值 73.64 |
| `ELO-Celo2` | `Celo2` | 0.231 | 6h25m | +23.8% | 完整 ELO，均值达 74.24，全面领先 |
| `ELO-small_fc-B` | `small_fc` | – | – | – | 仅用激进恢复缓冲区，元梯度噪声大、信噪比低且训练崩溃 |
| `ELO-small_fc-E` | `small_fc` | – | – | – | 仅用渐进式专家监督，训练稳定但后期长时域表现弱于完整 ELO |

### 关键发现
- **两组件缺一不可**：仅启用恢复缓冲区会导致元梯度范数飙升与训练崩溃；仅用渐进式专家监督能稳住训练并显著提点，但加上恢复缓冲区后，随着下游训练步数拉长，完整 ELO 的优势持续扩大。
- **专家选择需与架构归纳偏置匹配**：在 GPT-2（30M）上，逐参数的 `small_fc` 模仿 AdamW 效果最好，而含矩阵正交化操作的 `Celo2` 模仿 Muon 效果最好，说明架构无法表达的专家更新难以被有效模仿。
- **方向监督重于幅度监督**：在 $\lambda \in \{0.1, \ldots, 0.9\}$ 扫描中，$\lambda = 0.7$（70% 方向 + 30% 幅度）取得最低元验证损失，且解耦目标在下游 GPT-2（30M）上优于直接 MSE 回归。
- **恢复概率存在小规模与大规模的权衡**：在极小的 ImageNet-1K $32\times 32$ 元评测任务上，$P_{\mathcal{B}}=0.1$ 损失最低；但在真实的 GPT-2（124M, 2.5B token）长时域预训练上，更大的 $P_{\mathcal{B}}=0.8$ 带来更低的验证损失。
- **学习优化器需要更强的数据增强**：在 ImageNet-1K ViT-B/16 上，学习优化器在适配 AdamW 的中等增强（4 种随机操作）下容易过拟合，增强提高到 6 种随机操作后验证精度显著反超，而 AdamW 在强增强下反而退化。

## 亮点与洞察
- **用进度分精准定位“失败前夜”**：不按固定步数或随机切片存档，而是记录每次展开累计降损最大的最低点 $n^\star$，恰好把后续算力精准投放到即将发散或饱和的脆弱阶段，极大提升了单位算力的长时域覆盖深度。
- **缓冲区与 PES 状态的无偏兼容**：不仅保存模型权重，还一并保存 PES 扰动累加器，从理论上保证了续跑截断梯度依然无偏，避免了许多经验回放式元训练方法引入的梯度偏差隐患。
- **轨迹融合 + 解耦模仿的平滑退火**：同时对前向轨迹和元损失按同一进度 $\alpha_t$ 退火，既解决了早期模仿阶段任务梯度无效的问题，又让后期完全脱离专家束缚，真正学出超越专家的更新规则。这一范式可直接迁移到需要长时域展开的强化学习策略蒸馏、神经求解器与学习式采样器元训练中。

## 局限与展望
- **小规模元训练限制跨尺度泛化**：作者坦承所有模型仅在 4 个 $8\times 8$ 单层 MLP 任务上元训练，因此在扩展到 GPT-3（1.3B）等更大规模模型时，跨尺度泛化仍弱于 Muon 等手工优化器；未来结合 $\mu$P 或 CompleteP 参数化有望显著缓解该问题。
- **小任务上的实现开销偏高**：在 JAX 实现中，嵌套函数间的数据搬运使 `ELO-small_fc` 带来 +35.6% 的墙钟开销（`ELO-Celo2` 为 +23.8%），这是因为极小任务受限于 CPU 与内存带宽；随着元训练任务规模增大，GPU 计算占主导后该相对开销预计会明显下降。
- **缓冲区策略与语言评测数字呈现仍有拓展空间**：当前默认容量 $C=1$ 且按固定概率 $P_{\mathcal{B}}$ 采样，尚未探索自适应调整 $P_{\mathcal{B}}$ 或多任务分层缓冲策略；此外，原文语言模型预训练结果以曲线图（Figure 5）为主，未在表格中给出各模型精确的最终验证困惑度/损失数值。

## 相关工作与启发
- **vs `CL-small_fc`（Chen et al., 2020）**：两者都借助专家行为克隆来稳定学习优化器训练，但 `CL-small_fc` 采用课程递增展开长度并与离线模仿交替优化，不维护历史状态缓冲；ELO 将解耦模仿直接并入渐进元损失并融合前向轨迹，同时用恢复缓冲区直接复用长时域临界状态，在 ImageNet 6 项均值上比 `CL-small_fc` 高出 4.70 个百分点。
- **vs `Celo2`（Moudgil et al., 2026）**：`Celo2` 侧重架构侧创新，为逐参数 MLP 引入牛顿-舒尔茨矩阵正交化；ELO 则正交地改进元训练算法本身，二者叠加形成的 `ELO-Celo2` 在图像分类和 GPT-2/GPT-3 预训练上都带来了稳定提升。
- **vs 强化学习经验回放（PER / DQN）**：传统 RL 回放池存储历史转移样本以打破时序相关性，而 ELO 的恢复缓冲区存储的是内层优化问题检查点与 PES 状态，用于在固定短展开窗口下接力探索超长优化轨迹。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将失败感知恢复缓冲区与解耦渐进式专家监督有机结合，直击学习优化器长时域元训练效率与稳定性两大痛点，且有 PES 无偏性证明支撑。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖图像分类（ResNet-50、ViT-B/16）与语言预训练（GPT-2 30M/124M、GPT-3 1.3B）及完整组件、专家、超参和耗时消融，唯独语言模型缺少精确数值表。
- 写作质量: ⭐⭐⭐⭐☆ 动机阐述清晰，算法伪代码与消融分析逻辑连贯，图表信息密度高且易于复现。
- 价值: ⭐⭐⭐⭐⭐ 不到 7 小时单卡 H100 元训练即可让学习优化器在真实视觉与中等规模 LLM 预训练上击败 AdamW 与 Muon，为低成本扩展学习优化提供了极具实用价值的训练配方。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] A Schrödinger Eigenfunction Method for Long-Horizon Stochastic Optimal Control](../../ICLR2026/optimization/a_schrödinger_eigenfunction_method_for_long-horizon_stochastic_optimal_control.md)
- [\[ICLR 2026\] $\mu$LO: Compute-Efficient Meta-Generalization of Learned Optimizers](../../ICLR2026/optimization/mulo_compute-efficient_meta-generalization_of_learned_optimizers.md)
- [\[ICLR 2026\] Celo2: Towards Learned Optimization Free Lunch](../../ICLR2026/optimization/celo2_towards_learned_optimization_free_lunch.md)
- [\[ICLR 2027\] Equivariance Breaks the Learning Rate](equivariance_breaks_the_learning_rate.md)
- [\[ICLR 2027\] DCEmbed: Scalable Optimization over Neural Surrogates](dcembed_scalable_optimization_over_neural_surrogates.md)

</div>

<!-- RELATED:END -->
