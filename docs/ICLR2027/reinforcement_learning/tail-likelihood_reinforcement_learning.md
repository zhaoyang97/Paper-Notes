---
title: >-
  [论文解读] Tail-Likelihood Reinforcement Learning
description: >-
  [ICLR 2027][强化学习][尾部似然] 针对连续奖励强化学习中均值优化易丢失高奖励罕见轨迹覆盖的问题，本文提出 Tail-Likelihood Reinforcement Learning（TailRL），通过最大化策略超越均匀随机阈值的对数尾部概率，将目标分解为所有 Best-of-k 梯度的调和加权和，仅需替换优势函数即可在目标定位、迷宫导航、GUI 定位和代码加速四类任务中显著提升测试时扩展与反坍缩能力。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "尾部似然"
  - "连续奖励强化学习"
  - "Best-of-k"
  - "测试时扩展"
  - "策略梯度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/tail-likelihood_reinforcement_learning/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/tail-likelihood_reinforcement_learning/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Tail-Likelihood Reinforcement Learning

**会议**: ICLR 2027  
**arXiv**: [2609.02987](https://arxiv.org/abs/2609.02987)  
**OpenReview**: [https://openreview.net/forum?id=TEw9rDyXY7](https://openreview.net/forum?id=TEw9rDyXY7)  
**代码**: [https://zanette-labs.github.io/TailRL-website/](https://zanette-labs.github.io/TailRL-website/)  
**领域**: 强化学习  
**关键词**: 尾部似然, 连续奖励强化学习, Best-of-k, 测试时扩展, 策略梯度  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/tail-likelihood_reinforcement_learning/](https://papernotes.org/ICLR2027/reinforcement_learning/tail-likelihood_reinforcement_learning/)  

## 一句话总结
针对连续奖励强化学习中均值优化易丢失高奖励罕见轨迹覆盖的问题，本文提出 Tail-Likelihood Reinforcement Learning（TailRL），通过最大化策略超越均匀随机阈值的对数尾部概率，将目标分解为所有 Best-of-k 梯度的调和加权和，仅需替换优势函数即可在目标定位、迷宫导航、GUI 定位和代码加速四类任务中显著提升测试时扩展与反坍缩能力。

## 研究背景与动机
当前生成式策略的强化学习后训练（如 GRPO、RLOO 等基于组采样的无 critic 策略梯度方法）普遍以期望奖励最大化为目标。然而对于生成式模型而言，平均奖励只能刻画奖励分布的一阶统计量，往往掩盖了分布上尾的关键差异：两个平均奖励相近的策略，生成罕见但极高质量轨迹的概率可能相差悬殊。近期研究已表明，标准的期望奖励优化会导致策略熵单调下降、分布围绕均值过度尖锐化，从而逐步丧失对高奖励尾部的覆盖；这不仅使策略在训练中难以再次采到极优解、甚至陷入“稳妥但次优”的捷径，也使模型在推理时增加采样预算（Best-of-k 或 Pass@k）的收益大幅缩水。

这一困境的核心矛盾在于：二值奖励场景下已有 MaxRL 通过最大化成功概率的对数来放大罕见成功的权重，并将梯度自然分解为 Pass@k 梯度的调和级数，但在连续奖励任务中若强行设定单一阈值进行二值化，就会抹去阈值上下不同质量轨迹的细粒度排序信息——超过阈值后便不再激励进一步变好，低阈值二值化更会直接导致高标准指标崩塌。而 PKPO 等方法虽然能直接优化指定的 Best-of-k 目标，却需要预先绑定单一推理预算 $k_{\mathrm{opt}}$，且其梯度权重在尾部概率增大时会迅速衰减。

本文的切入角度是把连续奖励重新视为一族连续的二值事件：对奖励值域上的每一个阈值 $\tau$，策略能否超越该阈值都对应一个尾部概率事件，而期望奖励本质上只是对这些尾部概率做算术平均。**核心 idea：将 MaxRL 的对数似然原则推广至连续奖励的每一个阈值，提出 Tail-Likelihood Reinforcement Learning（TailRL），最大化超越均匀随机阈值的对数尾部概率，并推导出无需额外超参、可直接替换现有无 critic 算法优势函数的无偏有限样本估计器。**

## 方法详解

### 整体框架
TailRL 面向连续标量奖励 $r(x, z) \in [0, 1]$（并可无损推广至任意有界区间 $[r_{\min}, r_{\max}]$），在不引入价值网络（critic）、KL 正则或额外阈值超参的前提下，直接重塑策略的奖励上尾分布。整个流程从给定输入并行采样一组 $N$ 条独立轨迹开始：先计算各轨迹的连续奖励并将其视为全阈值上的二值超越事件，随后按奖励升序利用闭式递推计算尾部似然权重并做组内均值中心化得到优势值，最后按标准 score-function 策略梯度完成无偏更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入 x<br/>采样 N 条独立轨迹"] --> B["连续奖励与全阈值尾部事件<br/>r(x, z) > τ 构成尾部概率曲线"]
    B --> C["全阈值对数尾部似然目标<br/>等价于所有 Best-of-k 的调和组合"]
    C --> D["闭式有限样本优势估计<br/>奖励排序 → 递推累加 1/(N-i+1) → 均值中心化"]
    D --> E["无 critic 策略梯度更新<br/>替换 GRPO/RLOO 优势函数"]
```

### 关键设计

**1. 全阈值对数尾部似然目标：用几何聚合替代算术平均，按罕见度自动加权**

传统强化学习最大化期望奖励，按层饼恒等式（layer-cake identity）可写为尾部概率 $p_\theta(x, \tau) = \Pr_{z \sim \pi_\theta(\cdot \mid x)}(r(x,z) > \tau)$ 在 $[0,1]$ 上的积分，也就是对所有阈值上的通过率做等权算术平均，这导致罕见的高奖励阈值在梯度中几乎没有话语权。TailRL 将期望中的 $p_\theta(x, \tau)$ 替换为 $\log p_\theta(x, \tau)$，最大化超越均匀随机阈值的对数概率：

$$J_{\mathrm{TailRL}}(\theta; x) = \int_0^1 \log p_\theta(x, \tau)\,d\tau, \qquad \nabla_\theta J_{\mathrm{TailRL}}(\theta; x) = \int_0^1 \frac{1}{p_\theta(x, \tau)} \nabla_\theta p_\theta(x, \tau)\,d\tau$$

从概率解释上看，这相当于对 $[0,1]$ 上 $L$ 个等距阈值各抽一条独立轨迹做“独立质量审计”并在 $L \to \infty$ 时取归一化对数通过率；从优化上看，每个阈值的梯度都乘以尾部概率的倒数 $1/p_\theta(x,\tau)$，阈值越高、当前策略越难达到，梯度权重越大。同时它与固定单一阈值的二值化截然不同，保留了完整连续奖励排序，且在奖励退化为 $\{0,1\}$ 时精确还原为 MaxRL。此外，作者还在统一梯度权重视角 $J_\phi = \int_0^1 \phi(p_\theta(x,\tau))\,d\tau$ 下对比了各算法：标准 RL 对应 $\phi'(p)=1$，PKPO 对应 $k_{\mathrm{opt}}(1-p)^{k_{\mathrm{opt}}-1}$（受限于 $k_{\mathrm{opt}}$ 且随 $p$ 增大衰减），而 TailRL 对应 $1/p$。

**2. 面向测试时扩展的 Best-of-k 调和分解：无需预设推理预算，同时优化所有 k**

直接面向推理时采样的方法（如 PKPO）通常需要提前选定目标采样预算 $k_{\mathrm{opt}}$，导致策略在非目标预算下表现次优。作者证明（Theorem 1），TailRL 的总体目标与梯度均可精确展开为所有 Best-of-k 目标的调和级数：

$$J_{\mathrm{TailRL}}(\theta; x) = \sum_{k=1}^{\infty} \frac{\mathrm{Best\text{-}of\text{-}}k(\theta; x) - 1}{k}, \qquad \nabla_\theta J_{\mathrm{TailRL}}(\theta; x) = \sum_{k=1}^{\infty} \frac{1}{k}\,\nabla_\theta\,\mathrm{Best\text{-}of\text{-}}k(\theta; x)$$

由于 $1/k$ 的调和权重完全由对数函数的 Maclaurin 级数自然导出，模型既不会像单点优化那样牺牲 Pass@1/均值性能，又能在 $k$ 增大到数十乃至上千时持续释放收益。当训练采样预算有限为 $T$ 时，截断后的 $T$ 阶目标 $J_{\mathrm{TailRL}}^{(T)}$ 正好只保留 $k=1,\dots,T$ 的调和和，其阈值梯度权重为 $\frac{1-(1-p)^T}{p}$：$T=1$ 时精确退化为期望奖励梯度，$T \to \infty$ 时单调收敛到总体 TailRL 目标。

**3. 闭式有限样本优势估计：排序递推实现无偏估计，可直接替换现有 RL 优势函数**

总体目标中的真实尾部概率 $p_\theta(x,\tau)$ 在大动作空间中无法精确求得，为此作者构造了仅依赖单组 $N$ 条采样轨迹的无偏估计器。直觉上，在每一个阈值 $\tau$ 处，将 1 单位信用均分给该组内所有超过 $\tau$ 的轨迹，再对每条轨迹从 $0$ 积分到自身奖励 $r_i$。将组内奖励升序排列为 $0 = r_{(0)} \le r_{(1)} \le \cdots \le r_{(N)}$ 后，该积分可直接用 $O(N \log N)$ 的闭式递推精确算出：

$$\omega(r_{(i)}) = \omega(r_{(i-1)}) + \frac{r_{(i)} - r_{(i-1)}}{N - i + 1}, \qquad A_i = \omega(r_i) - \bar{\omega}$$

Theorem 2 证明未中心化的权重和 $\sum_{i=1}^N \omega(r_i) S(x, z_i)$ 是 $N$ 阶截断目标梯度 $\nabla_\theta J_{\mathrm{TailRL}}^{(N)}$ 的精确无偏估计；与 REINFORCE 中增大 $N$ 仅降方差不同，TailRL 中增大训练采样数 $N$ 会直接把优化目标向更高阶的 Best-of-k 推进。进一步地，所有权重之和恒等于组内最高奖励 $r_{(N)}$，因此减去组内均值 $\bar{\omega}$ 做方差缩减后，该中心化估计器恰好是 $N-1$ 阶目标 $\nabla_\theta J_{\mathrm{TailRL}}^{(N-1)}$ 的无偏估计。而且任意有界奖励 $[r_{\min}, r_{\max}]$ 的仿射缩放只会成比例缩放权重，不改变更新方向，可直接无缝接入 GRPO/RLOO 的纯 on-policy 训练管线。

### 损失函数 / 训练策略
全部四组实验均采用纯 on-policy 策略梯度（每批采样仅做一次参数更新，不使用重要性采样裁剪、不加 KL 散度正则、不设价值网络），通过将优势函数分别设为 RLOO、GRPO、PKPO 与 TailRL 进行严格控制变量对比。若采用均值归约损失（对组内 $N$ 条轨迹取平均），优势系数需乘以 $N$ 以保持梯度尺度一致；对于任意非均匀阈值密度 $w(\tau)$，作者还证明其等价于先对奖励做单调变换再应用均匀 TailRL（Proposition 9），因此全文统一使用无超参的均匀阈值分布。

## 实验关键数据

### 主实验
论文在四个互补场景验证理论预测：ImageNet 目标定位（ResNet-50 离散 50-bin 四头策略，可精确计算总体目标并对比监督损失）、17×17 Text-Maze 导航（33M 从头预训练 Transformer，测试极低初始成功率）、GUI 定位（Qwen2.5-VL-3B/7B 在 GTA1 训练、ScreenSpot-Pro 零样本评测，测试推理时扩展）、以及代码运行加速（Qwen3-1.7B 在 PIE C++ 数据集上用 gem5 确定性时钟计速，测试反捷径坍缩）。

| 任务 / 基准 | 模型与设置 | 关键指标 | TailRL | 基线对比（GRPO / RLOO / 其他） | 核心收益 |
|---|---|---|---|---|---|
| ImageNet 目标定位（验证集困难分桶） | ResNet-50，$N=1024$ | Hard 桶 Mean IoU（面积 $<0.10$ 或 $>0.95$） | **0.49** | GRPO / RLOO 均约 ~0.30 | 困难样本提升约 **+0.18 IoU**（Easy +0.09 / Medium +0.16）；总体目标超越 L1/GIoU 并匹敌 DETR 的 L1+GIoU |
| Text-Maze 导航（17×17 网格） | 33M Transformer，$N=16$ | 低覆盖起点（0.012%–0.024% 初始最短路率）Pass@1 | **显著学会并持续上升** | GRPO / RLOO 几乎停滞；PKPO 低于 TailRL | 在初始成功率低至 ~0.01% 时仍可稳定学习，且大 $k$ 测试时扩展全面领先 |
| GUI 定位（ScreenSpot-Pro） | Qwen2.5-VL-3B（GTA1 训练） | 追平 RLOO Pass@1024 所需推理样本数 | **8 rollouts** | RLOO 需 1024 rollouts；GRPO 劣于单次 TailRL | 测试时计算量缩减 **128×**；Pass@128 在 Dev 上领先最优基线达 **+12.0 分** |
| GUI 定位（ScreenSpot-Pro） | Qwen2.5-VL-7B（GTA1 训练） | 追平 RLOO Pass@1024 所需推理样本数 | **4 rollouts** | RLOO 需 1024 rollouts；GRPO 劣于单次 TailRL | 测试时计算量缩减 **256×**；Pass@128 在 CAD 上领先最优基线达 **+11.5 分** |
| 代码运行加速（PIE 878 测试题） | Qwen3-1.7B，$N=16$，1 epoch | 训练均值奖励 / 测试 Best-of-1024 加速比 | **2.92** / **7.7×** | GRPO：~1.0 / **0.98×**；RLOO：~1.0 / **0.96×** | 完全避开“原样复制输入拿 1.0 分”的捷径坍缩，测试集 Best-of-1024 达 7.7× |

### 消融实验
论文在 ImageNet 目标定位中重点消融了“连续奖励 vs 阈值二值化（MaxRL）”以及训练采样数 $N$ 的作用（其余各任务也做了 $N$ 与 $k$ 的扫描）：

| 配置 / 实验维度 | 关键指标与数值 | 说明 |
|---|---|---|
| TailRL（连续 IoU 奖励） | CorLoc@0.5 ≈ **0.78** / @0.75 ≈ **0.63** / @0.9 ≈ **0.39** | 无需人工选阈值，在所有质量门槛上同步保持最优 |
| MaxRL（二值化阈值 $\mathrm{IoU}>0.75$） | CorLoc@0.5 ≈ 0.78 / @0.75 ≈ 0.63 / @0.9 ≈ **0.24** | 超过 0.75 后失去继续优化动力，高标准指标 @0.9 大幅掉点 |
| MaxRL（二值化阈值 $\mathrm{IoU}>0.50$） | CorLoc@0.5 ≈ 0.78 / @0.75 ≈ **0.30** / @0.9 ≈ **0.02** | 低阈值二值化导致高标准定位几乎失效，且增大 $N$ 无法挽回 |
| 训练采样预算 $N$（ImageNet，$N=16$ vs $1024$） | TailRL($N=16$) > GRPO/RLOO($N=1024$) | 仅用 $1/64$ 训练采样量即超越大预算均值基线；增大 $N$ 时梯度余弦相似度单调逼近总体目标 |
| 训练采样预算 $N$（Text-Maze，初始 0.024%） | $N=4$ 停滞 → $N=16$ 急剧跃升 | 需达到足够 $N$ 使高奖励罕见轨迹在组内出现，GRPO/RLOO 增大 $N$ 仍无明显起色 |

### 关键发现
- **二值化损失无法通过算力弥补**：把连续奖励按固定阈值二值化后用 MaxRL 训练，策略只会在该阈值附近表现良好，高于阈值的质量排序信号被永久销毁，哪怕增大训练采样数 $N$ 也无法恢复。
- **训练采样数 $N$ 的双重角色**：在 TailRL 中，增大 $N$ 不仅是方差缩减，更是直接把截断阶数 $T=N$ 推向总体目标，使梯度方向单调收敛到无限采样下的尾部似然梯度。
- **越难的样本、越强的捷径诱惑，优势越明显**：在 ImageNet 上 TailRL 相对基线的增益随样本难度单调扩大（Easy +0.09 → Medium +0.16 → Hard +0.18）；在 PIE 代码优化中，初始策略有 23.5% 的输出是“正确但不加速（1×）”而仅 2.1% 真正加速，GRPO/RLOO 熵迅速坍缩 1–2 个数量级并彻底退化为逐字节复制代码，而 TailRL 维持高熵并持续探索高加速改写（如样例 p02318 达到 27.0× 加速）。
- **Pass@1 掩盖分布差异**：在 ScreenSpot-Pro 和高起点 Text-Maze 中，TailRL 与 RLOO 的单次采样表现相近，但随着推理预算 $k$ 增大，TailRL 维持的高尾部覆盖迅速拉开代差，且该优势从第一个 epoch 就稳定形成。

## 亮点与洞察
- **优雅的连续奖励“层饼对数化”推广**：把连续奖励看作全阈值二值事件族并做对数平均，既在理论上把 MaxRL 纳为二值特例、自然导出所有 Best-of-k 的调和分解，又等价于以 $r=1$ 为理想目标的序数交叉熵（Ordinal Cross-Entropy），数学结构极为自洽。
- **极简可复用的 $O(N\log N)$ 优势函数替换**：将组内奖励排序后按步长 $(r_{(i)}-r_{(i-1)})/(N-i+1)$ 累加再减均值，不需要改动策略网络、不需要 critic、不引入任何新超参，几乎可以零成本迁移到任何基于 GRPO/RLOO 的连续奖励后训练管线（如具身控制、视觉定位、代码性能调优、基于连续打分的推理任务）。
- **揭示了“均值坍缩”与“捷径锁死”的统一机制**：论文通过 PIE 代码优化的 1× 复制尖峰和训练熵曲线，直观展示了期望奖励优化为何会主动消灭高方差但高回报的探索行为，而按逆尾部概率加权能在无需人工调参的熵正则下内生维持探索覆盖。

## 局限与展望
- **依赖可验证、无明显作弊漏洞的连续奖励**：论文实验均基于确定性且可靠的奖励函数（IoU、迷宫距离、像素框距离、gem5 周期计数）；若换用存在奖励黑客（reward hacking）缺陷的学习型奖励模型，放大上尾罕见高分轨迹可能会加速对奖励漏洞的过拟合。
- **对训练组大小 $N$ 的下限敏感**：在极低初始成功率场景（如 Text-Maze 0.024% 起点），当 $N=4$ 时组内几乎遇不到高奖励轨迹，TailRL 也会停留在与基线相近的地板上，必须有足够大的 $N$（如 $N=16$）才能触发高尾学习信号。
- **部分评测设置存在局限**：PIE 代码加速只训练了 1 个 epoch（300 步，TailRL 仍在上升，属于等算力对比而非收敛对比）；GUI 定位每个方法仅跑了 1 个随机种子；此外论文统一采用纯 on-policy 无裁剪更新，与实际大规模系统中常用的 off-policy 复用、PPO/GRPO 裁剪及异步采样结合时的偏差与稳定性尚未验证。
- **奖励尺度重参数化留待探索**：虽然 Proposition 9 指出非均匀阈值分布等价于奖励单调变换，但在无界重尾奖励（如代码加速比）下，如何自适应设计奖励非线性缩放以兼顾极端异常值与常见改进幅度，是值得进一步研究的方向。

## 相关工作与启发
- **vs MaxRL（Tajwar et al., 2026）**: MaxRL 针对二值奖励最大化 $\log q_\theta(x)$，梯度分解为 Pass@k 调和和；TailRL 将其严格推广到连续奖励的全阈值积分，分解为 Best-of-k 调和和，在二值奖励下精确退化为 MaxRL，并避免了对连续奖励手工选阈值二值化导致的高质量信号丢失。
- **vs PKPO（Walder & Karkhanis, 2025）**: PKPO 针对预先选定的单一预算 $k_{\mathrm{opt}}$ 构造 Best-of-$k_{\mathrm{opt}}$ 的无偏估计，其梯度权重在尾部概率增大时衰减并受限于 $k_{\mathrm{opt}}$；TailRL 无需预设预算，以调和权重同时优化所有 $k$，在 ImageNet 和 Text-Maze 上于均值、CorLoc 及 Pass@1 上均帕累托占优于 PKPO。
- **vs GRPO / RLOO（Shao et al., 2024; Ahmadian et al., 2024）**: GRPO 与 RLOO 本质上都是期望奖励梯度的方差缩减或尺度归一化变体，在统一权重视角下对所有阈值均赋予平坦权重 $\phi'(p)=1$；TailRL 直接改变优化目标而非仅减方差，在不增加额外网络或超参的前提下显著提升了推理时扩展与抗捷径坍缩能力。
- **vs 分布强化学习 / CVaR 风险敏感 RL（Bellemare et al., 2017; Rockafellar & Uryasev, 2000）**: 分布 RL 与 CVaR 通常依赖学习的价值分布 critic 或固定单一风险分位水平，容易忽略极罕见成功；TailRL 完全无 critic、直接从单组采样估计权重，并积分覆盖全部奖励阈值。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将连续奖励视为全阈值二值事件族并最大化对数尾部似然，理论优雅且闭式无偏估计器极简。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖视觉定位、迷宫、VLM GUI 定位与代码加速四个差异化领域并验证总体收敛与二值化消融，仅在代码训练轮次、GUI 单 seed 及 off-policy 兼容性上略有留白。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导、统一权重视角与实验问题一一呼应，附录证明与细节详尽清晰。
- 价值: ⭐⭐⭐⭐⭐ 仅替换几行优势计算代码即可接入主流 RL 后训练框架，对连续奖励任务与测试时扩展具有直接实用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)
- [\[ICLR 2026\] All Roads Lead to Likelihood: The Value of Reinforcement Learning in Fine-Tuning](../../ICLR2026/reinforcement_learning/all_roads_lead_to_likelihood_the_value_of_reinforcement_learning_in_fine-tuning.md)
- [\[ICLR 2026\] Policy Likelihood-based Query Sampling and Critic-Exploited Reset for Efficient Preference-based Reinforcement Learning](../../ICLR2026/reinforcement_learning/policy_likelihood-based_query_sampling_and_critic-exploited_reset_for_efficient_.md)
- [\[ICLR 2027\] Using Reward Uncertainty to Induce Diverse Behaviour in Reinforcement Learning](using_reward_uncertainty_to_induce_diverse_behaviour_in_reinforcement_learning.md)
- [\[ICLR 2027\] Tropical Reinforcement Learning](tropical_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
