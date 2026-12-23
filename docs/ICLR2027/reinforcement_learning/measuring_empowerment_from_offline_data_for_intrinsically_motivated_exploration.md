---
title: >-
  [论文解读] Measuring Empowerment from Offline Data for Intrinsically Motivated Exploration
description: >-
  [ICLR 2027][强化学习][离线赋权估计] 本文提出首个仅从无标注离线轨迹估计连续控制环境最大赋权（potential empowerment）的方法：通过时序差分联合学习技能条件策略及其潜空间高斯折扣状态占据测度，并在在线阶段用轨迹最大赋权预测网络引导稀疏奖励目标条件 RL 探索。 在强化学习中…
tags:
  - "ICLR 2027"
  - "强化学习"
  - "离线赋权估计"
  - "内在动机探索"
  - "折扣状态占据测度"
  - "目标条件强化学习"
  - "离线到在线强化学习"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Measuring Empowerment from Offline Data for Intrinsically Motivated Exploration

**会议**: ICLR 2027  
**arXiv**: [2610.24461](https://arxiv.org/abs/2610.24461)  
**OpenReview**: [https://openreview.net/forum?id=9djgJUGgkg](https://openreview.net/forum?id=9djgJUGgkg)  
**代码**: [https://github.com/ishirgarg/offline-empowerment](https://github.com/ishirgarg/offline-empowerment)  
**领域**: 强化学习  
**关键词**: 离线赋权估计, 内在动机探索, 折扣状态占据测度, 目标条件强化学习, 离线到在线强化学习  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration/](https://papernotes.org/ICLR2027/reinforcement_learning/measuring_empowerment_from_offline_data_for_intrinsically_motivated_exploration/)  

## 一句话总结
本文提出首个仅从无标注离线轨迹估计连续控制环境最大赋权（potential empowerment）的方法：通过时序差分联合学习技能条件策略及其潜空间高斯折扣状态占据测度，并在在线阶段用轨迹最大赋权预测网络引导稀疏奖励目标条件 RL 探索。

## 研究背景与动机
在强化学习中，在线探索是稀疏奖励任务的核心瓶颈。传统探索方法往往对先验数据或状态空间中的所有状态一视同仁，迫使智能体遍历整张地图，样本复杂度极高。但在真实任务中，不同状态的战略价值差异巨大：例如在迷宫岔路口或球在脚边时，智能体可以通过不同动作序列抵达大量截然不同的未来状态；而在死胡同或单向传送门入口，动作几乎无法左右未来。赋权（empowerment）正是刻画这种控制力的信息论指标，定义为潜技能与未来状态分布之间的最大互信息，天然适合作为衡量状态探索价值的先验信号。

然而，将赋权从纯在线场景搬到「已有大量无标注离线轨迹」的离线到在线设定时，现有方法几乎全部失效。已有的赋权估计器（如 DIAYN、DADS、变分互信息下界方法等）都依赖技能条件策略在环境中持续在线采样，借此检验策略结果是否与技能意图一致；在静态离线数据集里，不仅无法执行新策略的 rollout，行为策略的意图本身也是未知的。若只是把在线互信息估计器配合行为克隆或对比学习直接套到离线数据上，模型要么只能估计未知行为策略的「动作赋权」而非最大可达赋权，要么因分布偏移、高方差或缺乏动作约束而出现饱和、发散或空洞。

本文观察到，一个策略的有效赋权完全由其折扣状态占据测度（discounted state occupancy measure）决定，而占据测度满足 Bellman 递推关系，天然可以用离线转移通过时序差分（TD）离策略学习。**核心 idea：仅利用无标注离线转移，通过 TD 联合学习技能条件策略及其潜空间高斯参数化的折扣状态占据测度，以局部修改赋权梯度迭代优化策略逼近最大赋权，再将冻结后的赋权估计器转化为轨迹级最大赋权探索奖励来加速在线稀疏奖励 RL。**

## 方法详解

### 整体框架
整个方法分为「离线赋权预训练」与「在线赋权引导探索」两个阶段。离线阶段只输入由未知行为策略采集的无标注转移数据集，先用 Bellman 备份学习技能条件折扣状态占据模型 $Q_\theta^z$ 与 $V_\theta^z$，再利用潜空间高斯参数化直接采样未来潜表征，计算单个技能改变动作分布引起的局部赋权变化梯度来更新带行为约束的技能条件策略；训练收敛后，直接从 $V_\theta^z$ 读出任意状态的赋权估计 $\hat{\mathcal{E}}(s)$。在线阶段冻结该估计器，不直接把它当作逐步奖励，而是训练一个轨迹最大赋权预测网络 $B_\omega(s,a)$ 作为策略目标的辅助探索项，无缝接入 CRL、RND 或 SUPE 等在线智能体。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    D["无标注离线数据集<br/>(s, a, s')"] --> OCC["TD 占据测度与潜空间高斯建模<br/>学习 Q_theta^z 与 V_theta^z"]
    OCC --> POL["局部修改赋权策略优化<br/>重要性采样 + BC 正则更新 pi(a|s,z)"]
    POL -->|联合交替更新| OCC
    OCC --> EST["冻结离线赋权估计器<br/>Monte Carlo 读出 E_hat(s)"]
    EST --> BONUS["轨迹最大赋权探索奖励<br/>训练 B_omega(s,a) 预测整条轨迹最大赋权"]
    BONUS --> ONLINE["在线稀疏奖励目标条件 RL<br/>CRL / RND / SUPE 策略优化"]
```

### 关键设计

**1. TD 占据测度与潜空间高斯建模：无需在线 rollout 即可学习并采样未来状态分布**

离线计算有效赋权的最大障碍在于既无法执行新策略去采样未来状态 $s^+$，又难以在高维连续状态空间直接建模概率密度。作者将技能条件策略的折扣状态占据测度写成类似值函数的 $Q_\theta^z(s^+\mid s,a)$ 与 $V_\theta^z(s^+\mid s)$，并利用几何折扣未来状态分布满足的 Bellman 递推关系，从离线转移 $(s,a,s')$ 与随机采样的未来状态 $s^+$ 上做离策略 TD 回归。由于连续空间中随机采样的 $s^+$ 几乎不可能恰好等于当前状态 $s$，递推式中的即时项 $(1-\gamma)\mathbf{1}(s^+=s)$ 会永远丢失；因此作者将 $Q$ 损失显式拆成等权的两项：一项用随机未来状态做自举备份，另一项专门令 $s^+=s$ 来补回 $(1-\gamma)$ 边界项。此外，为了让高维连续空间中的占据测度可采样，网络将 $(s,a,z)$、$(s,z)$ 和 $s^+$ 分别编码到 $d$ 维共享潜空间，并将对数占据测度参数化为缩放负欧氏距离：

$$\log Q^z(s^+\mid s,a) = -\frac{1}{d}\|\phi_Q(s,a,z) - \psi(s^+)\|^2, \qquad \log V^z(s^+\mid s) = -\frac{1}{d}\|\phi_V(s,z) - \psi(s^+)\|^2$$

这一参数化天然对应潜空间中的各向同性高斯分布 $p(\psi\mid \phi) = \mathcal{N}(\phi, \frac{d}{2}I)$。虽然无法从潜向量逆向解码出原始状态 $s^+$，但计算互信息只需要在采样潜向量 $\psi_{z,m}$ 上评估 $V_\theta^{z'}(\psi_{z,m}\mid s)$，因此直接从该高斯分布采样潜向量即可闭式完成所有期望估计。同时，作者为 $Q$ 与 $V$ 保留独立网络并采用 Polyak 目标网络，显著提升了训练稳定性。

**2. 局部修改赋权策略优化：通过重要性采样与行为正则逼近最大可达赋权**

仅有任意行为策略的占据测度只能得到有效赋权下界，远小于状态真正的最大赋权；但如果直接优化确定性策略，在确定性连续环境中不同技能轨迹只要不重合就会让互信息直接饱和到 $\gamma\log K$，丧失对未来分化程度的分辨力。为此，作者将策略类限定为带固定动作噪声标准差 $\sigma_a$ 的裁剪高斯策略（并在训练 $Q_\theta$ 时对数据集动作施加同等噪声以消除分布错配），使每条技能轨迹的占据测度在邻域内平滑展开，从而让互信息真实反映不同技能未来结果的分离距离。

为了把梯度传回动作分布，作者构造了局部修改占据测度 $\mathcal{M}^{z'}(s^+\mid s,\pi,z)$：仅在当前状态 $s$ 处让技能 $z$ 按待优化策略 $\pi(\cdot\mid s,z)$ 采样一步动作（对应 $\mathbb{E}_{a\sim\pi}[Q^z]$），其余技能仍沿用当前边际占据测度 $V^{z'}$，再把对应的修改赋权 $\mathcal{E}_\Delta(s;\pi,z)$ 通过重要性权重改写为对易采样的 $V^{z'}$ 的期望：

$$\mathcal{E}_\Delta(s;\pi,z) = \frac{1}{K}\sum_{z'\in\mathcal{Z}}\mathbb{E}_{s^+\sim V^{z'}(\cdot\mid s)}\left[\frac{\mathcal{M}^{z'}(s^+\mid s,\pi,z)}{V^{z'}(s^+\mid s)}\log\frac{\mathcal{M}^{z'}(s^+\mid s,\pi,z)}{\frac{1}{K}\sum_{z''\in\mathcal{Z}}\mathcal{M}^{z''}(s^+\mid s,\pi,z)}\right]$$

在离线设定中若放任策略自由最大化该目标，策略会外推到数据覆盖之外产生虚假高赋权，因此作者在策略目标中加入行为克隆二次正则项 $-\frac{\alpha_{\text{bc}}}{2}\|a - \mu_\theta(s,z)\|^2$，通过重参数化采样与 $Q,V$ 联合端到端迭代，最终将收敛后的有效赋权 $\hat{\mathcal{E}}(s)$ 作为最大赋权估计。

**3. 轨迹最大赋权探索奖励：鼓励抵达高赋权枢纽而不惩罚离开**

将冻结的离线赋权估计器 $\hat{\mathcal{E}}(s)$ 引入在线稀疏奖励目标条件 RL 时，如果直接把它加到逐步奖励里，智能体容易贪恋高赋权区域（例如一直停在迷宫岔口或球旁）而不愿继续向目标推进。为了既让智能体频繁经过高赋权枢纽、又不阻碍它从枢纽出发探索更远区域，作者不预测单步赋权，而是训练一个双头回归网络 $B_\omega(s,a)$ 去预测包含该转移的整条完整轨迹所达到的最大赋权：

$$\min_\omega \;\mathbb{E}_{\tau,\,t}\Big[\big(B_\omega(s_t,a_t) - \max_{0\le k\le T}\hat{\mathcal{E}}(s_k)\big)^2\Big]$$

由于最大值同时覆盖轨迹的过去与未来，导向高赋权状态的动作会获得更高预测值，而已经路过高赋权状态后再离开并不会遭到惩罚。在 CRL（配合 RLPD 离线在线 1:1 混合采样）的策略更新中，只需在对比 critic $f(s,a,g)$ 和自动调节熵项之外加上 $\beta B_\omega(s,a)$（推理取两头最小值，并在训练前 50% 步数内将 $\beta$ 线性退火至 0），即可直接作为即插即用的探索模块，也能与 RND 或 SUPE 叠加使用。

### 损失函数 / 训练策略
由于 $Q_\theta$ 与 $V_\theta$ 在对数空间输出，直接用普通均方误差回归指数空间密度容易产生数值不稳定与梯度爆炸。作者采用带截断阈值 $t=5$ 的线性指数损失 $\ell_{\text{linexp}}$（当预测与目标之差超过 $t$ 时改用线性外推），在每步训练中联合更新 $\mathcal{L}_Q + \mathcal{L}_V + \mathcal{L}_\pi$，目标网络以 $\tau=0.005$ 进行 Polyak 平均。离线预训练统一使用 $K=50$ 个离散技能、潜维度 $d=256$、折扣因子 $\gamma=0.99$、动作噪声 $\sigma_a=0.01$、行为正则系数 $\alpha_{\text{bc}}=0.001$、批次大小 1024、学习率 $3\times 10^{-4}$ 训练 $10^6$ 步。在线阶段每收集 50 步环境交互按每步 1 次的频率更新，计算 $\hat{\mathcal{E}}(s)$ 时每个技能采样 $M=64$ 个潜向量并减去离线数据集均值以稳定回归。

## 实验关键数据

### 主实验
论文在 OGBench 四个稀疏奖励目标条件环境（共 9 组离线数据集组合）上开展了两阶段评估：第一阶段定性对比离线赋权热力图与轨迹曲线，第二阶段以 5 个随机种子对比在线成功率曲线（原文以学习曲线图和热力图呈现，未提供数值汇总表）。

| 任务 / 环境 | 离线数据集 | 离线赋权定性表现 | 在线探索对比（CRL / RND / SUPE） |
|---|---|---|---|
| `antmaze-medium` (25 目标, H=1000) | `navigate`, `stitch`, `explore` | 在两个走廊岔口处达到峰值，死胡同与角落明显下降 | `navigate` 与 `stitch` 上显著优于 CRL；叠加 RND 与 SUPE 均进一步提升收敛速度与最终成功率；`explore` 上与 CRL 持平 |
| `pointmaze-teleport` (41 目标, H=1000) | `navigate`, `stitch` | 在单向随机传送门入口处赋权骤降（符合不可控直觉） | `stitch` 上明显优于 CRL；叠加 RND 后相比单用 RND 获得明显增益 |
| `cube-single` (30 目标, H=200) | `play`, `noisy` | 夹爪接近/抓取及放下释放方块时高，空中举起时因必须紧夹而下降 | `play` 与 `noisy` 上均快于且高于基线 CRL；叠加 RND 与 SUPE 均加速学习并抬高成功率 |
| `antsoccer-arena` (8 目标, H=500) | `navigate`, `stitch` | 紧贴球周达到峰值，踢飞球后骤降、重新控球盘带时回升 | 整体与基线 CRL 持平，不损害原策略性能 |

| 离线赋权估计基线 | 互信息形式 | 离线定性表现（`antmaze-medium` & `antsoccer-arena`） | 失败原因分析 |
|---|---|---|---|
| **本文方法（Offline Empowerment）** | 技能赋权 $I(s^+;z\mid s)$ | 清晰恢复走廊岔口与球周高赋权峰值，死胡同与不可控区域低 | 离策略 TD 占据测度 + 带 BC 约束的策略优化逼近最大赋权 |
| `DADS-Empowerment` | 技能赋权 $I(s^+;z\mid s)$ | 几乎全图饱和在理论上限 $\log K$ | 无动作与策略约束，软技能分配在离线对上退化饱和 |
| `CF-Empowerment` | 动作赋权 $I(s^+;a\mid s)$ | 仅能抓到粗粒度趋势且噪声大 | 仅度量固定行为策略的动作互信息，且依赖批内负样本 |
| `CF-FlowBC-Empowerment` | 动作赋权 $I(s^+;a\mid s)$ | 未能恢复合理赋权分布 | 学习到的流匹配行为策略与动力学模型误差叠加并引入偏差 |
| `DV-Empowerment` | 动作赋权 $I(s^+;a\mid s)$ | 估计值几乎无界发散 | Donsker-Varadhan 下界本身高方差，离线模型误差进一步放大 |

### 消融实验
原文在附录 A.2 对三个关键超参数进行了系统消融：

| 消融项 | 扫描范围 | 测试环境 / 数据集 | 关键观察与说明 |
|---|---|---|---|
| 动作噪声标准差 $\sigma_a$ | $\{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ | `antmaze-medium-navigate` | 收敛后的验证赋权估计在三个数量级范围内高度稳健 |
| 行为正则系数 $\alpha_{\text{bc}}$ | $\{3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}, 10^{-2}\}$ | `antsoccer-arena-stitch` | $\le 3\times 10^{-3}$ 时稳定；$\alpha_{\text{bc}}=10^{-2}$ 时崩溃，球所在位置反常出现赋权「空洞」 |
| 在线奖励权重 $\beta$ | $\{0, 3, 10, 30\}$ | `cube-single-play`, `antmaze-medium-navigate` | `antmaze` 上所有 $\beta>0$ 均优于 CRL；`cube-single` 呈非单调，$\beta=10$ 最优，$\beta=3$ 增益有限 |

### 关键发现
- **低覆盖数据集上 $\alpha_{\text{bc}}$ 存在典型空间失效模式**：在 `antsoccer-arena-stitch` 中，经过球附近的离线轨迹几乎全是单一的「盘带」行为；若 $\alpha_{\text{bc}}$ 过大（如 $10^{-2}$），策略在球旁会被强行拉向单一盘带动作，学不出「主动远离球」等可区分技能，导致球所在位置出现赋权空洞。作者发现所有环境下合适的 $\alpha_{\text{bc}}$ 大约落在一个数量级窗口内。
- **动作噪声不是脆弱超参，但机制不可或缺**：虽然 $\sigma_a$ 跨三个数量级都能收敛到相近的赋权值，但在连续确定性环境中引入固定动作噪声是防止互信息直接饱和为 $\gamma\log K$ 的关键前提。
- **与新颖性探索（RND）及技能探索（SUPE）高度互补**：RND 关注「没去过哪里」，离线赋权关注「哪里控制自由度高」，两者结合在 `cube-single`、`antmaze-medium` 和 `pointmaze-teleport` 上一致超过单独使用任一方法。

## 亮点与洞察
- **用 TD 占据测度绕开离线意图未知难题**：传统离线互信息估计器被困在「只能估计行为策略互信息」或「动力学模型 rollout 误差爆炸」的两难中；本文把有效赋权完全写成状态占据测度的泛函，再用离策略 Bellman 备份与局部修改占据测度直接对技能策略求梯度，首次在无环境交互条件下逼近最大赋权。
- **负欧氏距离对数占据测度的采样巧思**：把 $\log V^z(s^+\mid s)$ 参数化为 $-\frac{1}{d}\|\phi_V(s,z)-\psi(s^+)\|^2$，巧妙地把原本不可采样的高维状态密度转化为潜空间各向同性高斯分布，既避免了训练高维生成解码器，又能用极低开销做 Monte Carlo 互信息估计与重要性采样。
- **轨迹最大值回归解决「沉迷高赋权状态」陷阱**：很多内在动机方法（包括状态熵和逐步赋权）都会让智能体卡在枢纽状态原地打转；将辅助网络回归到整条轨迹的 $\max_k \hat{\mathcal{E}}(s_k)$ 让「路过枢纽再离开」与「停在枢纽」拥有同等上限，这一思路可直接迁移到其他基于状态价值的探索奖励设计中。
- **反直觉但物理自洽的机械臂赋权曲线**：在 `cube-single` 中，当机械臂把方块举到空中时赋权反而下降，因为夹爪必须保持闭合以防掉落、自由度变小；放下瞬间赋权重新升高。这说明估计器捕获的是多步动力学下的真实控制裕度，而非简单的物体距离启发式。

## 局限与展望
- **离线赋权估计缺少定量基准**：由于连续控制环境中的真实最大赋权不可精确求解，离线估计质量主要依赖二维热力图和轨迹曲线的定性评估；未来可先在低维离散或解析可控连续环境（如线性高斯系统）中与精确真值对比。
- **低覆盖离线数据对行为正则仍敏感**：在 `stitch` 等行为单一的数据集上，$\alpha_{\text{bc}}$ 只有一个数量级左右的可用区间，偏大就会压制高赋权反事实技能的发现，仍需针对数据集覆盖度做自适应正则或不确定性感知约束。
- **在线奖励依赖完整轨迹且需逐任务调权重**：$B_\omega(s,a)$ 需等在线 episode 结束后才能计算轨迹最大赋权标签（长时域或永不终止任务会延迟信号），且不同任务的奖励权重 $\beta$ 需在 $\{3,10,30\}$ 间搜索；结合在线微调赋权估计器或自适应 $\beta$ 调度是值得探索的方向。
- **适用场景聚焦于低维状态空间**：当前实验均基于状态向量观测的 OGBench 环境，尚未验证在像素观测、部分可观测或高维语言智能体轨迹上的扩展性。

## 相关工作与启发
- **vs DADS / DIAYN（在线技能发现与赋权估计）**: 它们通过在线 rollout 技能策略并最大化变分下界来发现可区分技能；本文完全离线训练，通过 TD 占据测度与局部修改赋权梯度摆脱了对环境交互的依赖，同时在离线设定下避免了 DADS-Empowerment 退化饱和到 $\log K$ 的问题。
- **vs EELMA / CF-Empowerment（对比学习离线赋权估计）**: 它们基于离线轨迹上的对比批评器估计固定行为策略的有效赋权或动作赋权 $I(s^+;a\mid s)$；本文显式联合优化技能条件策略来逼近最大可达赋权 $\max_\pi I^\pi(s^+;z\mid s)$，在低覆盖或单一行为数据上仍能识别潜在高控制力区域。
- **vs RND / SUPE（离线到在线探索方法）**: RND 通过预测误差驱动新颖性探索，SUPE 从离线数据预训练高层连续技能并用 RND 辅助在线探索；本文提供了正交的「状态控制力」先验，无需修改底层算法即可直接叠加到 CRL + RND 或 SUPE 上带来额外增益。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出纯离线连续空间最大赋权估计算法，潜空间高斯占据测度与局部修改赋权梯度的结合非常干净。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 4 个 OGBench 稀疏奖励环境与 9 组不同质量离线数据集，并对比 4 种离线赋权基线与 3 类在线算法，但缺少精确真值定量对比与论文内数值表格。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导清晰、直觉图景生动，附录把四个适配基线的公式与超参交代得极其详尽。
- 价值: ⭐⭐⭐⭐☆ 为离线到在线 RL 提供了 principled 的状态探索价值度量，轨迹最大赋权奖励模块也具备很强的工程复用性。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Automatic Reward Shaping from Confounded Offline Data](../../ICML2025/reinforcement_learning/automatic_reward_shaping_from_confounded_offline_data.md)
- [\[ICML 2025\] Leveraging Skills from Unlabeled Prior Data for Efficient Online Exploration](../../ICML2025/reinforcement_learning/leveraging_skills_from_unlabeled_prior_data_for_efficient_online_exploration.md)
- [\[ICML 2026\] Trajectory-Level Data Augmentation for Offline Reinforcement Learning](../../ICML2026/reinforcement_learning/trajectory-level_data_augmentation_for_offline_reinforcement_learning.md)
- [\[ICLR 2027\] Prior-Data Fitted Networks for In-Context Off-Policy Evaluation](prior-data_fitted_networks_for_in-context_off-policy_evaluation.md)
- [\[AAAI 2026\] Enhancing Robustness of Offline RL Under Data Corruption via SAM](../../AAAI2026/reinforcement_learning/enhancing_robustness_of_offline_reinforcement_learning_under_data_corruption_via.md)

</div>

<!-- RELATED:END -->
