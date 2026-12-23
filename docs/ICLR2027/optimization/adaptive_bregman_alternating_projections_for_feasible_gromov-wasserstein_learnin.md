---
title: >-
  [论文解读] Adaptive Bregman Alternating Projections for Feasible Gromov-Wasserstein Learning
description: >-
  [ICLR 2027][优化/理论][Gromov-Wasserstein] 针对固定惩罚 KL-BAPG 求解 Gromov-Wasserstein（GW）问题时遗留 $O(1/\rho)$ 边际不可行间隙且仅保证松弛问题平稳性的局限，本文提出结合有限固定惩罚预热与对数投影直径护栏回溯的 Adaptive KL-BAPG（A-KL-BAPG），在不引入内层投影子问题的前提下证明渐近可行性、$O(1/\log N)$ 修正残差率与原 GW 问题的平稳聚点存在性，并在图对齐与异构域适配任务上大幅压低可行性与平稳性残差。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "Gromov-Wasserstein"
  - "Bregman 交替投影"
  - "Sinkhorn 缩放"
  - "非凸优化"
  - "图对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Adaptive Bregman Alternating Projections for Feasible Gromov-Wasserstein Learning

**会议**: ICLR 2027  
**arXiv**: [2610.04264](https://arxiv.org/abs/2610.04264)  
**OpenReview**: [https://openreview.net/forum?id=mYWME88DoS](https://openreview.net/forum?id=mYWME88DoS)  
**领域**: 优化/理论  
**关键词**: Gromov-Wasserstein, Bregman 交替投影, Sinkhorn 缩放, 非凸优化, 图对齐  
**网页版**: [https://papernotes.org/ICLR2027/optimization/adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin/](https://papernotes.org/ICLR2027/optimization/adaptive_bregman_alternating_projections_for_feasible_gromov-wasserstein_learnin/)  

## 一句话总结
针对固定惩罚 KL-BAPG 求解 Gromov-Wasserstein（GW）问题时遗留 $O(1/\rho)$ 边际不可行间隙且仅保证松弛问题平稳性的局限，本文提出结合有限固定惩罚预热与对数投影直径护栏回溯的 Adaptive KL-BAPG（A-KL-BAPG），在不引入内层投影子问题的前提下证明渐近可行性、$O(1/\log N)$ 修正残差率与原 GW 问题的平稳聚点存在性，并在图对齐与异构域适配任务上大幅压低可行性与平稳性残差。

## 研究背景与动机
Gromov-Wasserstein（GW）距离通过比较分布内部几何结构来对齐跨空间数据，无需共享特征空间或已知对应关系，已被广泛用于图对齐、表示学习与异构域适配。然而，平方损失 GW 是传输多面体上的非凸二次规划问题。经典的 Frank-Wolfe（CG）、熵正则 Bregman 投影梯度（EPGD）、Bregman 近端点（PPA）以及近期提出的非精确投影梯度（iPG）等求解器，每步都需要求解线性最优传输或运行迭代投影子程序，在大规模问题中内层循环往往成为主要计算瓶颈。

为摆脱内层循环，Bregman 交替投影梯度（BAPG）将行、列边际约束拆分到两个变量 $(\pi, w)$ 上并用惩罚项 $\rho D_h(\pi, w)$ 约束二者一致。在 KL 散度几何下，每次半步更新退化为一次乘性 GW 梯度扰动加行/列归一化，单循环且高度适配 GPU。但这种速度是有代价的：在固定惩罚 $\rho$ 下，两个拆分变量之间始终存在 $O(1/\rho)$ 阶的不可行间隙，收敛保证也只落在松弛分裂问题而非原 GW 问题上；此外，既有 KL-BAPG 理论还依赖难以事前验证的有界累积非对称 Bregman 误差（AAE）假设。如果直接让惩罚 $\rho_k$ 递增（即步长 $\alpha_k = 1/\rho_k$ 递减），步长缩得太快会导致累积进展有限、优化提前停滞，缩得太慢或早期即施加强约束又会让正矩阵缩放映射在射影几何意义下变得病态。

本文的切入角度是把 KL-BAPG 视为带状态相关乘性梯度扰动的 Sinkhorn 交替缩放，借助 Hilbert 射影度量与 Birkhoff 压缩定理显式管住耦合矩阵的射影直径演化，从而在单循环框架内同时协调惩罚增长、累积步长进展与射影压缩性。**核心 idea：提出 Adaptive KL-BAPG（A-KL-BAPG），先执行有限步固定惩罚预热以充分推进早期目标下降，再切换至带对数扩展射影直径护栏与延迟幂次提议的自适应递增惩罚尾部，通过有限步回溯确保边际误差趋零、非对称 Bregman 误差绝对可和，并建立原 GW 约束问题的子列平稳收敛。**

## 方法详解

### 整体框架
给定源、目标域对称结构矩阵 $D_X \in \mathbb{R}^{n \times n}, D_Y \in \mathbb{R}^{m \times m}$ 与严格正边际分布 $(\mu, \nu)$，平方损失 GW 问题最小化 $F(\pi) = -\operatorname{Tr}(D_X \pi D_Y \pi^\top)$（融合版 FGW 可直接叠加线性特征代价项而不改变交替结构）。A-KL-BAPG 首先以固定惩罚 $\rho_0$ 运行 $k_0$ 步标准 KL-BAPG 完成粗优化预热；随后记录切换点耦合矩阵 $w^{k_0}$ 的初始射影直径 $\Delta_0$，进入受保护的递增惩罚尾部阶段：每步生成延迟幂次提议步长并结合下界保护，执行与 KL-BAPG 相同的闭式乘性梯度更新与行列 KL 归一化，并按常数因子回溯直至候选耦合满足对数扩张的射影直径护栏；最终通过修正残差与非活跃支集正则条件保证原 GW 问题的子列平稳性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：结构矩阵 (DX, DY)<br/>正边际 (mu, nu) 与初值 w0 > 0"] --> B["两阶段固定预热与延迟幂次步长<br/>前 k0 步固定 penalty 粗优化"]
    B --> C["记录初始射影直径 Delta0<br/>切换至递增惩罚尾部 t = 0,1,..."]
    C --> D["计算延迟幂次提议与安全步长下界<br/>确定单调初始试探步长 alpha"]
    D --> E["执行闭式 KL-BAPG 交替行列更新<br/>生成候选耦合 (pi_tilde, w_tilde)"]
    E --> F{"射影直径护栏回溯<br/>Delta(w_tilde) <= Delta0 + a*log(t+2)?"}
    F -->|否：步长缩减 alpha <- tau * alpha| E
    F -->|是：接受更新并递增 t| D
    F -->|收敛输出| G["输出渐近可行耦合与<br/>原 GW 问题平稳聚点"]
```

### 关键设计

**1. 两阶段固定预热与延迟幂次步长：兼顾早期目标下降与尾部渐近可行性**

如果在初始化时就立刻启用递减步长与几何护栏，迭代点尚处于远离平稳集的粗搜索阶段，目标驱动的乘性扰动会引发射影直径剧烈暂态变化，导致频繁回溯并过早将步长压向保守下界，最终出现「几乎可行但目标值和匹配精度很差」的现象（实验中的 $1/k$ 与纯幂次调度正是如此）。为此，A-KL-BAPG 在前 $k_0 < \infty$ 步保持固定惩罚 $\rho_0$（即常步长 $\alpha = 1/\rho_0$）执行标准 KL-BAPG 交替更新：先用梯度 $G(w) = D_X w D_Y$ 做乘性指数更新并按行归一化到 $\mu$ 得到 $\pi^{k+1}$，再对 $\pi^{k+1}$ 做乘性指数更新并按列归一化到 $\nu$ 得到 $w^{k+1}$。有限预热不影响任何渐近性质，却能先将迭代推进到低目标值区域。

切换至尾部（重置下标 $t = 0, 1, \dots$）后，算法采用带偏移的延迟幂次提议步长 $\bar{\alpha}_t = \alpha_0 \left(\frac{k_0+1}{t+k_0+1}\right)^\beta$，其中 $\beta \in (\frac{2}{3} + \frac{a}{2}, 1)$。分子分母同时加上 $k_0 + 1$ 避免了在切换点处步长发生断崖式缩小；同时通过与上一步已接受步长取小 $\min(\bar{\alpha}_t, \alpha_{t-1})$ 保证尾部步长单调非增，避免在已知过大的步长区间内重复试探。

**2. 射影直径护栏回溯：不引入内层子问题即可锁住 Sinkhorn 压缩几何**

KL-BAPG 的行、列归一化本质上是正矩阵的精确 Sinkhorn 缩放，而 Sinkhorn 对行比例误差的压缩速率由 Hilbert 射影直径 $\Delta(X) = \max_{i,i',j,j'} \log \frac{X_{ij} X_{i'j'}}{X_{ij'} X_{i'j}}$ 控制（Birkhoff 压缩因子为 $\tanh^2(\Delta(X)/4)$）。若每步乘性梯度扰动令 $\Delta(w^t)$ 增长过快，缩放压缩就会失灵，边际误差无法按多项式速率衰减。本文设置缓慢对数扩张的允许直径阈值 $\Gamma_t = \Delta_0 + a \log(t+1)$（护栏斜率 $a \in (0, 2/3)$），从而保证 $1 - \tanh^2(\Delta(w^t)/4) \ge c_\Delta (t+1)^{-a/2}$，始终保留多项式级的射影压缩能力。

$$
h_t := \frac{\Gamma_{t+1} - \Gamma_t}{B_\Delta} = \frac{a}{B_\Delta} \log\frac{t+2}{t+1}, \qquad \ell_t := \tau \min\{\bar{\alpha}_t, h_t\}, \qquad B_\Delta := 8 M_G
$$

由于行、列对角缩放不改变矩阵交比，单轮交替更新中两次指数扰动最多使射影直径增加 $B_\Delta \alpha = 8 M_G \alpha$（其中 $M_G = |D_X|_{\max}|D_Y|_{\max}$ 为梯度上界）。因此只要候选步长不超过安全步长 $h_t$，护栏 $\Delta(\tilde{w}) \le \Gamma_{t+1}$ 就必然成立。算法从 $\max\{\ell_t, \min(\bar{\alpha}_t, \alpha_{t-1})\}$ 出发，每次不满足护栏就将步长乘以 $\tau \in (0,1)$ 并重算闭式交替更新。这不仅保证了每步回溯必定在有限次内终止、无需任何辅助投影求解器，还将接受步长稳稳夹在 $\frac{c_-}{t+2} \le \alpha_t \le c_+ (t+1)^{-\beta}$ 之间：下界发散（$\sum \alpha_t = \infty$）确保优化持续推进，上界以幂次衰减配合射影压缩使边际误差以 $\eta_t = (t+1)^{-(\beta - a/2)}$ 速率消失。

**3. 无 AAE 假设的修正残差与原 GW 问题平稳性认证**

现有固定惩罚 KL-BAPG 的收敛分析需要直接假设累积非对称 Bregman 误差（AAE）有界，且只能证明聚点靠近松弛分裂问题的不动点集。在 A-KL-BAPG 的护栏控制下，作者利用精确行列投影恒等式与 Taylor 展开证明交叉 KL 散度呈二次衰减 $O(\eta_t^2)$，而正反向 KL 之差（非对称误差 $A_t$）在低阶项精确抵消后呈三次衰减 $|A_t| = O(\eta_t^3)$。当 $\beta > \frac{2}{3} + \frac{a}{2}$ 时，$\sum_t \rho_t |A_t| < \infty$ 自动成立，彻底消除了人为的 AAE 假设。

为直接刻画原约束 GW 问题的一阶 KKT 平稳性，本文定义加权修正残差：

$$
R_t := \rho_t \bigl(\nabla h(w^t) - \nabla h(w^{t+1})\bigr) + G(\pi^{t+1}) - G(w^t)
$$

其中权重矩阵为 $m_{ij}^t = \min\{w_{ij}^t, w_{ij}^{t+1}\}$。借助 Lyapunov 势函数 $\Lambda_t = f(\pi^t, w^t) + \rho_t D_h(\pi^t, w^t)$ 的可和性，定理 1 证明了 $\lim_{t\to\infty} (\|x^{t+1}-\pi^{t+1}\|_F + \|\pi^{t+1}-w^{t+1}\|_F) = 0$（$x^t$ 为欧氏投影到可行集 $\mathcal{C}$ 的影子耦合），且最佳迭代残差满足 $\min_{0 \le i \le N-1} \|R_i\|_{M_i}^2 = O(1/\log N)$。在非活跃支集上的非负极限残差条件（Assumption 1，排除边界处沿向内可行方向的下降，比严格互补性更弱）下，定理 2 通过活跃支集二分图连通分量上的势函数传播证明了归一化对偶势有界，从而确立原 GW 约束问题平稳聚点的存在性。此外，Proposition 2 构造了一个 $2 \times 2$ 反例证明仅靠对数射影直径护栏无法保证形如 $\alpha_t \ge c(t+1)^{-\beta}$ 的通用幂次下界，说明了 $O(1/\log N)$ 速率在仅依赖该护栏分析下的本质紧性。

### 损失函数 / 训练策略
算法直接作用于原平方损失 GW 目标 $F(\pi) = -\operatorname{Tr}(D_X \pi D_Y \pi^\top)$（或异构域适配中的融合目标 $F_{\mathrm{FGW}}(X) = -2\lambda \langle D_X X D_Y, X \rangle + (1-\lambda)\langle M, X \rangle$），无额外神经网络训练参数。关键超参数设置上，合成与真实图对齐实验采用总迭代 $K=4000$、预热 $k_0=1000$、前缀惩罚 $\rho_0=0.1$，尾部参数 $\alpha_0=1, \beta=0.75, a=0.1, \tau=0.5$；异构域适配实验（$\lambda = 0.01$）采用 $K=4000, k_0=500$（对比基线 KL-BAPG 使用 $\rho_k = 0.5$），尾部参数同为 $\alpha_0=1, \beta=0.75, a=0.1, \tau=0.5$。评估平稳性时先将输出矩阵缩放到可行集得到影子耦合 $\widehat{W}_t \in \mathcal{C}$，再以梯度 Lipschitz 步长 $\eta = (2\|D_X\|_2\|D_Y\|_2)^{-1}$ 计算投影梯度平稳残差 $r_{\mathrm{stat}}(\widehat{W}_t) = \frac{1}{\eta}\|\widehat{W}_t - \mathcal{P}_{\mathcal{C}}(\widehat{W}_t - \eta \nabla F(\widehat{W}_t))\|_F$。

## 实验关键数据

### 主实验
作者在合成图对齐（250 节点高斯随机分块图，加 30% 边噪声与 75 个噪声目标节点，30 次随机种子平均）、真实图对齐（TUDataset 的 ENZYMES 与 PROTEINS，加 10% 噪声边与 10% 噪声节点，Hungarian 一对一解码）以及异构域适配（4 个合成二分类任务与 HAR70+ 18 位受试者 540 组划分）上进行了系统对比。

| 任务 / 方法 | 匹配 / 分类准确率 (↑) | GW 目标值 (↓) | 边际可行性间隙 $r_{\mathrm{feas}}$ (↓) | 投影平稳残差 $r_{\mathrm{stat}}$ (↓) | 运行时间 (s) |
|---|---|---|---|---|---|
| **合成图对齐 (n=250 → 325)** | | | | | |
| KL-BAPG | 0.966 | -0.034 | 0.098 | 0.470 | 278.981 |
| KL-BAPG + Sinkhorn | 0.966 | -0.034 | 0.005 | 0.140 | 279.987 |
| **A-KL-BAPG (本文)** | **0.966** | **-0.034** | **$5.524 \times 10^{-6}$** | **0.011** | **225.242** |
| POT CG | 0.015 | -0.017 | $2.390 \times 10^{-17}$ | $7.730 \times 10^{-4}$ | 5.390 |
| POT PPA | 0.966 | -0.034 | $1.450 \times 10^{-5}$ | 0.002 | 2112.932 |
| iPG | 1.000 | -0.034 | $3.100 \times 10^{-10}$ | $3.090 \times 10^{-4}$ | 1927.503 |
| **ENZYMES 真实图对齐** | | | | | |
| KL-BAPG | 0.748 | -0.094 | 0.113 | 0.178 | 1.483 |
| KL-BAPG + Sinkhorn | 0.752 | -0.093 | 0.092 | 0.417 | 1.689 |
| **A-KL-BAPG (本文)** | **0.747** | **-0.091** | **0.043** | **0.130** | **2.445** |
| POT PPA | 0.731 | -0.092 | $2.21 \times 10^{-4}$ | 0.006 | 52.194 |
| iPG | 0.694 | -0.091 | $2.02 \times 10^{-5}$ | 0.002 | 2.681 |
| **PROTEINS 真实图对齐** | | | | | |
| KL-BAPG | 0.716 | -0.125 | 0.108 | 0.184 | 3.551 |
| KL-BAPG + Sinkhorn | 0.719 | -0.123 | 0.079 | 0.414 | 3.845 |
| **A-KL-BAPG (本文)** | **0.718** | **-0.120** | **0.041** | **0.132** | **4.056** |
| POT PPA | 0.693 | -0.121 | $2.20 \times 10^{-4}$ | 0.007 | 69.666 |
| iPG | 0.673 | -0.122 | $1.95 \times 10^{-5}$ | 0.002 | 4.060 |

在 HAR70+ 真实异构域适配任务（表 4）中，A-KL-BAPG 取得 $0.880 \pm 0.074$ 的目标域分类准确率，与 KL-BAPG（$0.880 \pm 0.074$）持平且高于 LAGB-FGW（$0.879$）、POT GB-FGW（$0.854$）、POT FGW（$0.827$）与 JDOT（$0.805$），仅次于依赖目标域伪标签与 RBF-SVM 训练的专用方法 DAEVS（$0.895$）；同时相比 KL-BAPG 将边际可行性间隙降低 99%、投影平稳残差降低 85%。

### 消融实验
论文通过对比不同步长调度与后处理策略，验证了「固定预热」与「护栏递增惩罚尾部」各自的必要性（下表汇总合成图对齐、ENZYMES 与 HAR70+ 上的核心调度对比）：

| 配置（步长调度 / 变体） | 合成图准确率 | 合成图 $r_{\mathrm{feas}}$ / $r_{\mathrm{stat}}$ | ENZYMES 准确率 | HAR70+ 准确率 | 说明 |
|---|---|---|---|---|---|
| **A-KL-BAPG (完整模型)** | **0.966** | **$5.52\times 10^{-6}$ / 0.011** | **0.747** | **0.880 ± 0.074** | 固定预热 + 护栏延迟幂次尾部，精度与可行/平稳性兼得 |
| KL-BAPG（仅固定惩罚，无尾部） | 0.966 | 0.098 / 0.470 | 0.748 | 0.880 ± 0.074 | 精度高但可行性间隙和平稳残差显著偏大 |
| KL-BAPG + Sinkhorn（事后缩放） | 0.966 | 0.005 / 0.140 | 0.752 | 0.880 ± 0.074 | 仅修边际不优化目标；真实图上平稳残差反升至 0.417 |
| Pure power（无预热，$k_0=0$） | 0.022 | $1.11\times 10^{-6}$ / 0.205 | 0.358 | 0.741 ± 0.068 | 早期即受护栏回溯压制，目标进展停滞、精度崩塌 |
| $1/k$ 调和调度（确定性递减） | 0.022 | $1.43\times 10^{-7}$ / 0.204 | 0.326 | 0.662 ± 0.068 | 步长衰减过快，几乎可行但对齐与分类性能严重退化 |

### 关键发现
- **预热阶段对非凸目标探索至关重要**：去掉固定惩罚预热（Pure power）或直接采用 $1/k$ 调度后，尽管边际误差可压至 $10^{-6} \sim 10^{-7}$，但合成图对齐准确率从 0.966 暴跌至 0.022，ENZYMES 从 0.747 跌至 0.326–0.358，HAR70+ 从 0.880 跌至 0.662–0.741，印证了早期需要较大步长跨越粗优化阶段。
- **事后 Sinkhorn 舍入无法替代优化期可行性控制**：在 ENZYMES 和 PROTEINS 上，对固定惩罚 KL-BAPG 的最终输出做 Sinkhorn 行列缩放虽然略微压低了可行性间隙，却把投影平稳残差从 0.178/0.184 恶化到 0.417/0.414；相比之下，A-KL-BAPG 在优化过程中同步收紧惩罚与护栏，在可行性与平稳性两项指标上全面优于事后缩放。
- **不同任务下的速度-精度权衡**：在合成图对齐上，A-KL-BAPG 速度比 POT PPA 和 iPG 快近 8–9 倍（225s vs 2113s / 1928s）且保持同等高精度；在 HAR70+ 域适配上，由于 $\lambda = 0.01$ 令线性特征代价占主导，A-KL-BAPG 运行时间（67.67s）明显长于线性化结构项的 POT FGW 族（0.03–0.06s）与固定 KL-BAPG（11.74s），但后一类线性化方法在纯结构图对齐上准确率远落后于 A-KL-BAPG。

## 亮点与洞察
- **用 Birkhoff 射影压缩打通 BAPG 与 Sinkhorn 的几何联系**：将 KL-BAPG 视为带状态相关梯度扰动的 Sinkhorn 缩放，把原本难以控制的递增惩罚稳定性问题转化为对 Hilbert 射影直径的对数增长约束，仅靠单循环回溯就锁住了多项式级压缩率。
- **通过三次非对称误差抵消自然去除 AAE 假设**：论文利用精确行列投影恒等式与 Taylor 展开，证明正反 KL 散度之差在二次项上精确抵消、只剩 $O(\eta_t^3)$ 高阶残余，使原本在文献中只能事后检验的 AAE 条件变成定理推论。
- **诚实刻画对数护栏的理论边界**：Proposition 2 通过一个简洁的 $2\times 2$ 对称实例证明，仅凭对数射影直径护栏不可能推出 $\alpha_t \ge c(t+1)^{-\beta}$ 的通用幂次步长下界，清晰解释了为何定理中的步长夹逼是不对称的 $[\frac{c_-}{t+2}, c_+(t+1)^{-\beta}]$ 以及为何速率停留在 $O(1/\log N)$。
- **可迁移的护栏设计范式**：这种「有限固定步长预热 + 几何量对数护栏回溯」的思路可直接迁移到其他基于 KL/熵几何的双边际或张量最优传输非凸交替优化算法（如多边际 GW、动态 OT 分裂求解器）中。

## 局限与展望
- **收敛保证仍为子列级别且依赖支集正则条件**：目前仅证明了存在收敛到原 GW 平稳点的子列，且需要 Assumption 1 排除非活跃边界处的向内下降；全序列收敛及在更弱条件下（如 Kurdyka-Łojasiewicz 性质）去除支集假设仍是开放问题。
- **回溯与直径计算的额外开销**：每步检查射影直径 $\Delta(\tilde{w})$ 及可能的多次回溯重算在 HAR70+ 上使运行时间达到固定 KL-BAPG 的约 5.8 倍（67.7s vs 11.7s），当样本规模进一步扩大时，$\Delta(X)$ 的计算与回溯次数可能成为瓶颈，未来可探索廉价上界代理或自适应松弛触发频率。
- **超参数与预热切换点敏感性未充分消融**：实验主要固定了一组 $(k_0, \rho_0, a, \beta, \tau)$，缺乏对切换点 $k_0$ 与护栏斜率 $a$ 如何影响收敛速度与最终解质量的细粒度敏感性分析。

## 相关工作与启发
- **vs 固定惩罚 KL-BAPG (Li et al., 2023)**：后者使用常数惩罚 $\rho$，单步开销极低但必然遗留 $O(1/\rho)$ 边际误差、需假设有界 AAE 且仅收敛到松弛分裂问题不动点；本文通过预热 + 护栏递增惩罚尾部去除了不可行下界和 AAE 假设，并升级为原 GW 问题的子列平稳保证，代价是尾部引入有限步回溯开销。
- **vs 内层投影类求解器 (POT PPA / iPG)**：Xu et al. (2019b) 的 PPA 与 Liang & Yang (2026) 的 iPG 能在每步强力维持可行性并获得极小平稳残差，但每步内层求解器在大规模图对齐上耗时高出近一个数量级；A-KL-BAPG 保持单循环显式缩放结构，在真实图对齐准确率上还略高于二者，同时把可行性与平稳性差距大幅缩小。
- **vs 线性化条件梯度 / 专用基线 (POT CG / LAGB-FGW / DAEVS)**：条件梯度类方法在线性特征主导的 FGW 域适配中速度极快，但在纯结构图对齐上容易陷入次优局部解；DAEVS 借助目标域伪标签与 SVM 拿到最高 HAR70+ 准确率，但依赖额外分类器与条件不变性假设，而 A-KL-BAPG 作为通用 GW/FGW 求解器无需任务专用模块即可在两类应用间保持稳健表现。

## 评分
- 新颖性: ⭐⭐⭐⭐ 将 Birkhoff 射影直径护栏引入 KL-BAPG 并以三次抵消去除 AAE 假设，算法与理论结合紧密。
- 实验充分度: ⭐⭐⭐⭐ 覆盖合成与真实图对齐及异构域适配，对比求解器家族全面，但缺少对 $k_0$、$a$、$\beta$ 的超参敏感性消融。
- 写作质量: ⭐⭐⭐⭐ 问题动机、算法构造、证明脉络与反例边界交代清晰，数学表述严谨规范。
- 价值: ⭐⭐⭐⭐ 为单循环 GW/FGW 优化器提供了兼具实用精度与原问题可行/平稳保证的清晰方案，对大规模最优传输求解具参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Vertical Sliced Wasserstein Distances for Meta-Measures](vertical_sliced_wasserstein_distances_for_meta-measures.md)
- [\[NeurIPS 2025\] Wasserstein Transfer Learning](../../NeurIPS2025/optimization/wasserstein_transfer_learning.md)
- [\[NeurIPS 2025\] Personalized Subgraph Federated Learning with Differentiable Auxiliary Projections](../../NeurIPS2025/optimization/personalized_subgraph_federated_learning_with_differentiable_auxiliary_projectio.md)
- [\[ICLR 2026\] Fast Frank–Wolfe Algorithms with Adaptive Bregman Step-Size for Weakly Convex Functions](../../ICLR2026/optimization/fast_frankwolfe_algorithms_with_adaptive_bregman_step-size_for_weakly_convex_fun.md)
- [\[ICLR 2027\] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming](ahead_adaptive_neural_acceleration_for_large-scale_linear_programming.md)

</div>

<!-- RELATED:END -->
