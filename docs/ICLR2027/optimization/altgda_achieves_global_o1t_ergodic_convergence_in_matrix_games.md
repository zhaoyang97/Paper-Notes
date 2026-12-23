---
title: >-
  [论文解读] AltGDA Achieves Global $O(1/T)$ Ergodic Convergence in Matrix Games
description: >-
  [ICLR 2027][优化/理论][交替梯度下降上升] 本文首次证明了交替梯度下降-上升（AltGDA）在任意有限二人零和矩阵博弈中，无需内部纳什均衡或局部初始化假设即可实现全局 $O(1/T)$ 遍历对偶间隙收敛，并用 Lean 4 完成机器验证，同时给出反例证明其末次迭代对偶间隙无法收敛到零。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "交替梯度下降上升"
  - "矩阵博弈"
  - "遍历收敛"
  - "性能估计规划"
  - "Lean 4 形式化验证"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# AltGDA Achieves Global $O(1/T)$ Ergodic Convergence in Matrix Games

**会议**: ICLR 2027  
**arXiv**: [2609.32995](https://arxiv.org/abs/2609.32995)  
**OpenReview**: [https://openreview.net/forum?id=GCJ61TFZDZ](https://openreview.net/forum?id=GCJ61TFZDZ)  
**代码**: [https://github.com/Shuvomoy/AltGDA-code](https://github.com/Shuvomoy/AltGDA-code)  
**领域**: 优化/理论  
**关键词**: 交替梯度下降上升, 矩阵博弈, 遍历收敛, 性能估计规划, Lean 4 形式化验证  
**网页版**: [https://papernotes.org/ICLR2027/optimization/altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games/](https://papernotes.org/ICLR2027/optimization/altgda_achieves_global_o1t_ergodic_convergence_in_matrix_games/)  

## 一句话总结
本文首次证明了交替梯度下降-上升（AltGDA）在任意有限二人零和矩阵博弈中，无需内部纳什均衡或局部初始化假设即可实现全局 $O(1/T)$ 遍历对偶间隙收敛，并用 Lean 4 完成机器验证，同时给出反例证明其末次迭代对偶间隙无法收敛到零。

## 研究背景与动机
在二人零和矩阵博弈与极小极大优化中，最基础的一阶学习动力学是同步梯度下降-上升（SimGDA），其均匀平均策略的对偶间隙仅保证 $O(1/\sqrt{T})$ 的遍历收敛率。相比之下，让两名玩家轮流更新策略、后手玩家立即利用对手最新策略的交替梯度下降-上升（AltGDA）在实践中表现远优于 SimGDA，在 CFR+ 等大规模博弈求解器中更是标配技巧。过去为获得 $O(1/T)$ 收敛率，主流理论通常依赖额外梯度（Extragradient）或乐观修正（OGDA、Mirror-Prox）等改造；而在纯粹的交替更新方面，既有理论要么局限于无约束双线性博弈，要么依赖 Legendre 正则子的交替镜像下降（如 Wibisono 等人的 $O(T^{-2/3})$ 与 Katona 等人的 $O(T^{-4/5})$），通过正则子本身避免迭代轨迹触碰单纯形边界。

真正卡住 AltGDA 理论分析的核心矛盾在于欧氏投影与单纯形边界的反复碰撞。无约束或严格内部轨迹中，经典 Lyapunov 能量函数每步的变化能够直接控制误差；但一旦采用欧氏投影，策略在更新过程中会频繁将正概率坐标截断至零（撞上单纯形边界），产生非负的边界碰撞残差项。此前 Nan 等人（ICLR 2026）虽然证明了投影 AltGDA 的 $O(1/T)$ 速率，却被迫绕开边界问题——要么假设博弈存在严格内部纳什均衡（全支撑混合策略），要么要求初始化落在最大支撑均衡的极小邻域内。然而大量实际矩阵博弈的均衡只落在单纯形的真面上，不存在内部均衡，有限步数 PEP 数值实验虽然猜想全局 $O(1/T)$ 成立，却缺乏对任意博弈、任意初始点和任意步长范围的严格解析证明。

本文直面边界碰撞残差无法单步抵消的难题，先借助性能估计规划（PEP）与算子插值构造自动化二次 Lyapunov 证书搜索（LMI），从数值可行解的结构中汲取灵感，再回到矩阵博弈的线性规划结构寻找解析抓手。**核心 idea：锚定任意矩阵博弈必存在的 Goldman-Tucker 严格互补鞍点，建立「交替修正能量—耗散—边界碰撞残差」的精确能量平衡恒等式，并利用支撑内外分离常数证明每步碰撞残差受控于耗散项的一半加有界伸缩项，从而保证跨任意步数的累计残差有常数上界并导出全局 $O(1/T)$ 遍历收敛率。**

## 方法详解

### 整体框架
本文研究有限二人零和矩阵博弈 $\min_{x \in \Delta_n} \max_{y \in \Delta_m} y^\top A x$ 上的固定步长投影 AltGDA 迭代：$x_{t+1} = \Pi_{\Delta_n}(x_t - \eta A^\top y_t)$、$y_{t+1} = \Pi_{\Delta_m}(y_t + \eta A x_{t+1})$，以均匀平均策略 $(\bar{x}_T, \bar{y}_T)$ 的对偶间隙 $\operatorname{Gap}(\bar{x}_T, \bar{y}_T)$ 衡量收敛速度。全文方法由三条紧密呼应的主线构成：其一是面向一般矩阵博弈的全局 $O(1/T)$ 解析证明（并已在 Lean 4.32.0 中完成机器核验）；其二是面向一般紧凸集双线性博弈的 PEP-LMI 二次 Lyapunov 证书数值搜索框架，用以发现并验证多步历史窗口下的下降结构；其三是基于有限步数 PEP 的末次迭代最坏情况分析，并由此提炼出紧凸集与矩阵博弈下的显式不收敛反例。

### 关键设计

**1. Goldman-Tucker 严格互补鞍点与分离常数：去掉内部均衡假设的解析锚点**

旧方法必须假设存在内部均衡，是因为一旦存在均衡概率为零的坐标，投影乘子与策略概率之间的耦合就很难统一放缩。本文把矩阵博弈写成一对原-对偶线性规划，依据 Goldman-Tucker 定理指出任意有限矩阵博弈都必然存在严格互补鞍点 $(x^\star, y^\star)$：对每个坐标，要么均衡策略在该坐标上有严格正概率（支撑内集合 $I, J$），要么其对应的收益松弛量 $s_x = A^\top y^\star - \nu \mathbf{1}$ 或 $s_y = \nu \mathbf{1} - A x^\star$ 严格大于零（支撑外集合 $I^c, J^c$），两者必居其一且不同时为零。

基于这一固定见证鞍点与谱范数上界 $\|A\|_2 \le L$，作者定义了标量分离常数 $\delta \in (0, 1]$，即支撑内最小均衡概率与归一化支撑外最小收益松弛量中的最小值：

$$
\delta := \min\left\{ \underline{x}, \underline{y}, \frac{\sigma_x}{L}\ (\text{if } I^c \neq \emptyset), \frac{\sigma_y}{L}\ (\text{if } J^c \neq \emptyset) \right\}
$$

这一常数刻画了均衡支撑与非支撑坐标的分离清晰度，无需任何全支撑或邻域假设即可为所有有限矩阵博弈提供统一的步长上界 $\eta \le \frac{\delta}{2\sqrt{2}L}$。

**2. 交替修正能量平衡与边界碰撞残差：精确刻画投影撞界代价**

为了不回避欧氏投影，作者先用 KKT 条件把投影步改写为带单纯形求和乘子与非负边界乘子 $(\mu_t, \rho_t)$ 的等式形式，并把单纯形边界碰撞效应精确提炼为非负残差项 $r_t = \eta(\mu_t^\top x_t + \rho_t^\top y_t)$。由于互补松弛条件要求 $\mu_t \odot x_{t+1} = 0$，该残差严格为正的充要条件是至少有一个原本概率为正的坐标在当前步被压到零且伴随正的投影乘子——也就是说，$r_t$ 精准度量了迭代轨迹真正撞击单纯形边界的代价。

随后，作者在经典的到鞍点平方距离上补入一个与步长成比例的双线性交叉项以吸收交替更新带来的不对称性，构造能量函数 $V_t = \|x_t - x^\star\|_2^2 + \|y_t - y^\star\|_2^2 - \eta (y_t - y^\star)^\top A (x_t - x^\star)$，并定义非负耗散项 $D_t = \eta(s_x^\top(x_t + x_{t+1}) + s_y^\top(y_t + y_{t+1})) + 2\eta(\mu_t^\top x^\star + \rho_t^\top y^\star)$，分别惩罚「支撑外仍残留的概率质量」与「支撑内坐标错误撞界的投影乘子」。由此得到整篇证明的核心恒等式：

$$
V_{t+1} - V_t + D_t = r_t
$$

当且仅当迭代正确识别均衡支撑时耗散项归零；而这一精确平衡关系使问题转化为证明累计碰撞残差 $\sum_{t=0}^{T-1} r_t$ 在任意步数 $T$ 下都有与 $T$ 无关的常数上界。

**3. 支撑内外分解与耗散控制残差：证明跨任意步数累计残差可和**

直接逐项压制 $r_t$ 并不成立，因为支撑外坐标的投影乘子会与局部收益差发生耦合。作者将每个玩家的残差拆成支撑内与支撑外两块：对支撑外部分，通过消去单纯形求和乘子并引入「支撑外收益相对支撑内平均收益的对比向量」$d_t$，把残差改写为一个半正定二次负项、一个随时间差分的存储项 $B_{x,t} - B_{x,t+1}$ 以及与支撑外总概率成正比的误差项，而严格互补性又保证支撑外总概率被松弛加权耗散 $s_x^\top x_t / \sigma_x$ 控住；对支撑内部分，则利用单步移动量受 $\eta L$ 限制以及支撑内最小均衡概率 $\underline{x}$ 将其直接上界为 $\mu_t^\top x^\star$ 的倍数。

值得注意的是，两块分解中共同出现的交叉项恰好精确抵消。将两名玩家的上界合并并代入步长条件 $\eta \le \frac{\delta}{2\sqrt{2}L}$ 后，即可压低系数得到单步控制不等式：

$$
r_t \le B_t - B_{t+1} + \frac{1}{2} D_t
$$

其中组合存储项 $B_t = B_{x,t} + B_{y,t}$ 满足一致界 $|B_t| \le 2\sqrt{2}\eta L$。将其与能量平衡恒等式联立求和，累计耗散项 $D_T$ 可用 $R_T + V_0 - V_T$ 消去，解出累计残差受常数上界 $R_T \le 4 + (2 + 8\sqrt{2})\eta L$ 约束。即使轨迹反复离开并重返单纯形边界，该界依然全程有效；最后将其代入交替更新的两步势函数下降不等式 $\eta(g_t + g_{t+1}) \le \Phi_t - \Phi_{t+1} + r_t$，即可对所有 $T \ge 1$ 和所有初始点推导出全局界 $\operatorname{Gap}(\bar{x}_T, \bar{y}_T) \le \frac{15}{2\eta T}$。

**4. 基于算子插值的 PEP-LMI 二次 Lyapunov 证书搜索与末次迭代反例构造**

上述解析证明并非凭空构造，而是由作者设计的一套面向一般紧凸集双线性博弈的自动化 PEP 框架启发而来。该框架结合线性算子插值条件（Bousselmi 等人，2024）与有界半径紧凸集法锥插值条件，将寻找长度为 $h$ 的历史窗口二次 Lyapunov 矩阵 $(Q_x, Q_y)$ 的问题建模为包含三个条件（C1 单步下降、C2 势函数非负、C3 辅助项控制对偶间隙）的线性矩阵不等式（LMI）可行性问题。定理 2 表明，只要该 LMI 对某组 $(h, \eta)$ 存在精确可行解，即可直接导出一般紧凸集上的 $O(1/T)$ 遍历收敛率。

同一套 PEP 建模思路还被用于直接最大化有限步数 $T$ 的末次迭代对偶间隙 $P_T(\eta)$：通过将投影写作法锥元素跨度形式并做 Gram 矩阵提升，在消去环境维度 $m, n$ 的同时保持最坏情况最优值精确不变。数值求解发现最坏末次间隙始终锁定在理论上界 $2$，从而直接指引作者构造出紧凸集单位球（$A = I_2$）与 $2 \times 2$ 矩阵博弈（$A = \begin{pmatrix}1 & -1\\ -1 & 1\end{pmatrix}$）两个简洁反例，严格证明无论如何调节固定步长，AltGDA 的末次迭代间隙都远离零，从而说明策略平均对于达到 $O(1/T)$ 收敛是本质必需的。

### 损失函数 / 训练策略
本文属于纯优化理论与计算机辅助证明工作，不涉及神经网络训练；数值实验与形式化核验的工程配置包括：在配备 Apple M5 Max 与 128 GB 内存的 macOS 机器上，使用 Julia JuMP 与 MOSEK（11.2 / 11.0.29）求解 PEP-LMI 与有限步数 SDP，并用 Lean 4.32.0 + mathlib 4.32.0 及独立工具 Comparator 完成全局遍历收敛定理的完整机器验证。

## 实验关键数据

### 主实验
本文的核心产出包含理论收敛界、条件 LMI 定理与末次迭代最坏情况反例，下表汇总主要理论与反例结果对比：

| 问题设定与方法 | 收敛指标 | 关键假设条件 | 结论与速率界 |
|---|---|---|---|
| SimGDA（有限矩阵博弈） | 遍历对偶间隙 | 任意初始化 | $O(1/\sqrt{T})$ |
| 交替镜像下降（Wibisono 等人 / Katona 等人） | 遍历对偶间隙 | Legendre 正则子（不碰边界） | $O(T^{-2/3})$ / $O(T^{-4/5})$ |
| 投影 AltGDA（Nan 等人，ICLR 2026） | 遍历对偶间隙 | 需内部均衡或局部初始化 | $O(1/T)$（受限全局/局部） |
| **本文 Theorem 1（投影 AltGDA，矩阵博弈）** | **遍历对偶间隙** | **无结构与局部假设；$0 < \eta \le \frac{\delta}{2\sqrt{2}L}$** | **$\operatorname{Gap}(\bar{x}_T, \bar{y}_T) \le \frac{15}{2\eta T}$，$\forall T \ge 1$** |
| **本文 Example 1（紧凸单位球，$A=I_2$）** | **末次迭代间隙** | **$\|A\|_2 \le 1$，半径 $R_x=R_y=1$** | **$P_T(\eta) = 2$，$\inf_{\eta > 0} P_T(\eta) = 2$** |
| **本文 Example 2（$2\times 2$ 矩阵博弈）** | **末次迭代间隙 vs 遍历间隙** | **$x_0=(3/4,1/4), y_0=(1/2,1/2)$** | **末次 $\ge \min\{1/2, \sqrt{1-\eta^2}\} > 0$（$\eta<1$）；遍历 $\le \frac{5}{4\eta T}$（$\eta \le 1/2$）** |

### 消融实验
下表汇总 PEP 数值搜索实验的核心配置、历史窗口消融（$h \in \{0,1,2,3,4,5\}$）与有限步数末次迭代验证结果：

| 实验模块 | 关键参数 / 历史窗口 | 验收标准 / 求解器设置 | 数值结果与发现 |
|---|---|---|---|
| Lyapunov LMI 搜索（$h = 0, 1$） | 单步或两步窗口 | 等式残差 $\le 10^{-6}$、PSD 最小特征值 $\ge -10^{-7}$、对偶乘子 $\ge -10^{-8}$ | **无近似可行解**，说明单步或两步二次 Lyapunov 难以直接认证 |
| Lyapunov LMI 搜索（$h \in \{2,3,4,5\}$） | 多步历史窗口 | MOSEK 默认容差 + 综合诊断分数 $s$ | **从 $h \ge 2$ 起在连续步长区间（约 $10^{-3}$ 至 $0.5$ 量级）找到近似可行解**，精度随窗口与步长变化 |
| 有限步数末次迭代 PEP（Fig. 2） | $T \in [5, 30]$，25 个对数步长 $\eta \in [1/64, 2]$ | MOSEK 11.0.29，原对偶容差 $10^{-4}$，全部 `OPTIMAL` 零拒收 | 所有测试步数与步长下最坏末次对偶间隙均精确锁定在 $2$，与 Example 1 吻合 |
| Lean 4 形式化核验 | Theorem 1 及 Appendix A 全部引理 | Lean 4.32.0 + mathlib 4.32.0 + Comparator 双重核验 | 确认无禁用公理、每步显式通过内核检查，彻底消除证明疏漏 |

### 关键发现
- **历史窗口长度 $h \ge 2$ 是数值 Lyapunov 搜索的临界点**：在紧凸集二次 Lyapunov LMI 实验中，$h=0$ 与 $h=1$ 均无法找到满足容差的可行解，而从 $h=2$ 开始在宽步长范围内稳定出现可行解，这揭示了分析投影 AltGDA 时引入跨步存储项或历史耦合的必要性。
- **同一条轨迹上的末次震荡与遍历收敛强烈对比**：在 $2\times 2$ 矩阵博弈反例中，当 $0 < \eta \le 1/2$ 时，轨迹从未触碰单纯形边界且守恒量 $E_t = 1/16$ 保持不变，导致末次迭代对偶间隙永远不低于 $1/2$，但同一条轨迹的均匀平均却以 $\frac{5}{4\eta T}$ 的速率快速收敛。
- **Gram 提升与算子插值在 $T=30$ 时依然保持精确紧致**：有限步数 PEP 的 Gram 矩阵规模为 $2T+11$（$T=30$ 时仅 $71 \times 71$），在全部 25 个步长网格点上均被 MOSEK 精确求得最优解且零拒收，直接把数值发现转化为解析构造。

## 亮点与洞察
- **用 Goldman-Tucker 严格互补性优雅攻克投影边界碰撞**：与其假设轨迹不碰边界，不如借助线性规划的严格互补见证把所有坐标一分为二，让「支撑外残余质量」与「支撑内误撞乘子」同时进入耗散项 $D_t$，使得反复进出边界的碰撞总代价被全局常数封顶。
- **「PEP 数值发现 $\to$ 解析证明 $\to$ Lean 4 机器验证」的完整研究闭环**：作者先用自动化 LMI 搜索探测 Lyapunov 证书结构，再把数值洞察提炼成干净的初等代数证明，最后用 Lean 4 与 Comparator 完成无公理漏洞的形式化核验，展示了计算机辅助数学研究的高可信范式。
- **方法论可迁移至更广泛的约束一阶极小极大分析**：基于算子插值与法锥插值的窗口型 Lyapunov LMI（Appendix B）并不局限于单纯形，而是直接定义在任意有界紧凸集上，可直接迁移用于分析交替近端法、带惯性项的交替 GDA 或多块原对偶分裂算法。

## 局限与展望
- **步长上界依赖未知的博弈固有常数 $\delta$**：Theorem 1 要求 $\eta \le \frac{\delta}{2\sqrt{2}L}$，而 Goldman-Tucker 分离常数 $\delta$ 依赖于博弈的均衡概率与松弛量，在运行算法前通常不可知，且在病态或近似退化博弈中 $\delta$ 可能极小，从而导致常数 $15/(2\eta T)$ 较大。
- **一般紧凸集上的无条件全局解析证明尚未闭合**：虽然 Section 5 的 PEP-LMI 在一般紧凸集上对 $h \ge 2$ 找到了满足 $10^{-6}$ 容差的数值可行解，但受限于 SDP 求解器的浮点精度，Theorem 2 仍是「若 LMI 精确可行则 $O(1/T)$」的条件定理；将 Theorem 1 从概率单纯形推广到一般多面体或紧凸集仍是开放问题。
- **未来方向**：可进一步研究自适应或递减步长下的无参数全局 $O(1/T)$ 保证、收紧步长对 $\delta$ 的依赖，以及将 $h \ge 2$ 的数值 LMI 证书符号化（exact rational certificate）以直接给出一般紧凸集上的解析证明。

## 相关工作与启发
- **vs Nan et al. (ICLR 2026)**：前作证明了投影 AltGDA 在存在内部纳什均衡时的全局 $O(1/T)$ 速率以及无内部均衡时的局部速率，并通过有限步数 PEP 猜想全局成立；本文彻底移除内部均衡与局部初始化限制，首次在任意有限矩阵博弈上给出全局且对所有 $T \ge 1$ 成立的解析证明，并补齐了 Lean 4 核验与末次迭代反例。
- **vs Wibisono et al. (NeurIPS 2022) / Katona et al. (JMLR 2026)**：两项工作分别通过高阶分析与辛几何分析证明了交替镜像下降在约束双线性博弈上的 $O(T^{-2/3})$ 与 $O(T^{-4/5})$ 速率，但依赖 Legendre 正则子保证轨迹远离边界；本文针对更贴近实践且会撞击边界的欧氏投影 AltGDA，直接拿到更紧的 $O(1/T)$ 遍历速率。
- **vs Extragradient / OGDA（Korpelevich 1976 / Wei et al. 2020）**：乐观与额外梯度法通过增加预测或外推步骤同时获得 $O(1/T)$ 遍历收敛乃至线性末次迭代收敛；本文厘清了纯交替更新的能力边界——仅靠交替本身就足以在遍历意义下追平乐观法的 $O(1/T)$ 速率，但在末次迭代上本质上仍会震荡，因此策略平均不可省略。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次攻克一般有限矩阵博弈中投影 AltGDA 的全局 $O(1/T)$ 遍历收敛难题，证明构思精巧且极具突破性。
- 实验充分度: ⭐⭐⭐⭐☆ PEP-LMI 诊断、有限步数最坏情况验证与 Lean 4 双重形式化核验非常扎实，但未包含大规模随机矩阵博弈上的实证步长敏感性测试。
- 写作质量: ⭐⭐⭐⭐⭐ 主文提纲挈领、附录自洽严谨，符号局部重置均交代清晰，读起来逻辑链条极为顺畅。
- 价值: ⭐⭐⭐⭐⭐ 彻底回答了博弈学习中「纯交替能否达到 $O(1/T)$」这一基础理论悬案，所提 PEP-LMI 框架与 Lean 4 工作流也具有很高的长期复用价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence](global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v.md)
- [\[ICLR 2027\] Constant Regret in Finite Games via Higher-Order Optimism](constant_regret_in_finite_games_via_higher-order_optimism.md)
- [\[ICLR 2026\] Convergence of Regret Matching in Potential Games and Constrained Optimization](../../ICLR2026/optimization/convergence_of_regret_matching_in_potential_games_and_constrained_optimization.md)
- [\[AAAI 2027\] Myopic Best-Response Dynamics in Ride-Hailing Mean-Field Games: Convergence, Multiplicity, and Uniqueness](../../AAAI2027/optimization/myopic_best-response_dynamics_in_ride-hailing_mean-field_games_convergence_multi.md)
- [\[NeurIPS 2025\] From Average-Iterate to Last-Iterate Convergence in Games: A Reduction and Its Applications](../../NeurIPS2025/optimization/from_average-iterate_to_last-iterate_convergence_in_games_a_reduction_and_its_ap.md)

</div>

<!-- RELATED:END -->
