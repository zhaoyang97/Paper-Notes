---
title: >-
  [论文解读] Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent
description: >-
  [ICLR 2027][优化/理论][约束优化] 本文提出 Broximal Gradient Descent（BroxGD），将投影梯度下降中的二次邻近惩罚替换为硬球约束，使每步迭代转化为在约束集与局部球交集上的线性最小化，从而在无投影框架下匹配 ProjGD 的收敛率且摆脱 Frank–Wolfe 对集合直径与紧性的依赖。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "约束优化"
  - "无投影优化"
  - "Broximal 算子"
  - "局部线性最小化"
  - "收敛性分析"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Broximal Gradient Descent: A Projection-Free Sister of Projected Gradient Descent

**会议**: ICLR 2027  
**arXiv**: [2605.08850](https://arxiv.org/abs/2605.08850)  
**OpenReview**: [https://openreview.net/forum?id=qcR1vctbGZ](https://openreview.net/forum?id=qcR1vctbGZ)  
**领域**: 优化/理论  
**关键词**: 约束优化, 无投影优化, Broximal 算子, 局部线性最小化, 收敛性分析  
**网页版**: [https://papernotes.org/ICLR2027/optimization/broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen/](https://papernotes.org/ICLR2027/optimization/broximal_gradient_descent_a_projection-free_sister_of_projected_gradient_descen/)  

## 一句话总结
本文提出 Broximal Gradient Descent（BroxGD），将投影梯度下降中的二次邻近惩罚替换为硬球约束，使每步迭代转化为在约束集与局部球交集上的线性最小化，从而在无投影框架下匹配 ProjGD 的收敛率且摆脱 Frank–Wolfe 对集合直径与紧性的依赖。

## 研究背景与动机
约束优化 $\min_{x \in \mathcal{X}} f(x)$ 是机器学习与数值优化的核心基础问题，广泛用于编码稀疏性、低秩结构、公平性或物理可行性。在标准的一阶算法谱系中，两类主流方法各存短板：投影梯度下降（ProjGD）借助欧氏投影算子可以无视约束集 $\mathcal{X}$ 的直径且直接适用于无界集合，收敛率与无约束梯度下降持平，但对相关矩阵集、复杂多面体等约束执行投影往往代价极高甚至不可行；另一方面，Frank–Wolfe（FW）方法通过全局线性最小化算子（LMO）完全绕开了投影，却强依赖约束集的紧性与全局直径 $\mathcal{D}_{\mathcal{X}}$，在光滑凸问题上收敛率受限于 $\mathcal{O}(L\mathcal{D}_{\mathcal{X}}^2 / K)$，且单纯增加强凸性无法消除最坏情况下的锯齿震荡以获得线性收敛，在非光滑凸问题上直接套用次梯度甚至可能不收敛。

这一领域长期存在的核心矛盾在于：投影类方法享受优良且与全局几何无关的收敛理论，却受制于全局投影的高昂计算开销；而经典的无投影 LMO 方法虽回避了投影，却因每次线性最小化跨越整个约束集而引入直径依赖与收敛速度退化。近期深度学习优化器（如 Muon、Scion、Gluon）重新激发了社区对 LMO 优化的兴趣，也使得从理论上打通“无投影”与“ProjGD 级收敛保证”变得更加迫切。

作者从 Gruntkowska 等人（2025）提出的球邻近（Ball-Proximal / Broximal）方法切入：既然经典前向-后向分裂（即 ProjGD）是将目标函数线性化后加上指示函数 $\iota_{\mathcal{X}}$ 与二次移动惩罚 $\frac{1}{2\gamma_k}\|z - x_k\|^2$，那么完全可以用硬球信任域约束 $\|z - x_k\| \le t_k$ 替代软二次惩罚。**核心 idea：提出 Broximal Gradient Descent（BroxGD），将每步更新定义为约束集与当前迭代点局部球交集 $\mathcal{X} \cap \mathbb{B}(x_k, t_k)$ 上的线性最小化，并围绕半径选取建立覆盖凸、非光滑、强凸与非凸情形的系统收敛理论。**

## 方法详解

### 整体框架
BroxGD 将原约束问题改写为复合形式 $\min_{x \in \mathbb{R}^d} f(x) + \iota_{\mathcal{X}}(x)$。在第 $k$ 步迭代中，算法首先在当前可行点 $x_k \in \mathcal{X}$ 处计算梯度 $g_k = \nabla f(x_k)$（非光滑情形取次梯度），构造线性化模型 $m_k(z) = \langle g_k, z - x_k \rangle + \iota_{\mathcal{X}}(z)$；随后按所选策略确定局部球半径 $t_k \ge 0$；最后调用局部线性最小化算子，在可行集与以 $x_k$ 为中心、$t_k$ 为半径的欧氏闭球交集上求解线性子问题，直接得到下一步可行点 $x_{k+1}$。与 ProjGD 相比，它将二次正则替换为硬球约束；与 FW 相比，它将全局 LMO 局部化到信任域球内，且在无约束情形（$\mathcal{X} = \mathbb{R}^d$）自然退化为步长 $\gamma_k = t_k / \|\nabla f(x_k)\|$ 的归一化梯度下降。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前可行迭代点 x_k"] --> B["计算梯度或次梯度 g_k"]
    B --> C["半径选择机制<br/>固定预算 / 几何衰减 / Polyak / 回溯"]
    C --> D["Broximal 前向-后向更新<br/>局部交集线性最小化"]
    D -->|回溯未满足下降条件| C
    D -->|接受步长| E["下一可行迭代点 x_{k+1}"]
```

### 关键设计

**1. Broximal 前向-后向更新：用硬球信任域替代二次投影惩罚**

传统 ProjGD 的前向-后向分裂在最小化线性化模型时加入软二次惩罚 $\frac{1}{2\gamma_k}\|z - x_k\|^2$，导致必须求解全局二次投影子问题。BroxGD 将该后向步替换为作用在线性化复合模型 $m_k(z)$ 上的 broximal 算子，即把移动惩罚改为硬球约束 $\|z - x_k\| \le t_k$，从而得到无投影的局部线性最小化更新：

$$
x_{k+1} \in \mathop{\arg\min}_{z \in \mathcal{X} \cap \mathbb{B}(x_k, t_k)} \langle \nabla f(x_k), z \rangle
$$

作者在附录 A 中特别指出，这不是先做梯度步再对 $\iota_{\mathcal{X}}$ 取 broximal 算子，而是把球心固定在当前点 $x_k$、对线性化复合模型整体求解。从单调包含视角看，原本隐式步中的欧氏惩罚项 $\frac{1}{\gamma_k}(x_{k+1}-x_k)$ 被替换为了局部球的法锥 $N_{\mathbb{B}(x_k, t_k)}(x_{k+1})$。这一替换使子问题在任意非空闭凸集（包括无界锥如半正定锥）上始终有解，彻底摆脱了 FW 所需的集合紧性与直径假设。

**2. 局部化一步几何与容许半径准则：无需投影的距离单调收缩**

为什么一个纯线性子问题能保证迭代点严格逼近最优解 $x_\star$？作者在 Theorem 3.1 中建立了不依赖函数凸性的核心一步几何引理：只要半径 $t_k > 0$ 满足 Type I 容许条件 $t_k \le \langle \nabla f(x_k), x_k - x_\star \rangle / \|\nabla f(x_k)\|$ 或 Type II 容许条件（将梯度替换为梯度差 $\nabla f(x_k) - \nabla f(x_\star)$），就能同时保证最优解 $x_\star$ 不落在球内、更新点 $x_{k+1}$ 必然落在球面 $\|x_{k+1}-x_k\| = t_k$ 上，且到最优解的平方距离严格收缩：

$$
\|x_{k+1} - x_\star\|^2 \le \|x_k - x_\star\|^2 - t_k^2
$$

其几何直觉非常清晰：容许半径意味着即便在球内沿负梯度走到最远，也无法越过过 $x_\star$ 且与梯度正交的超平面；结合法锥一阶最优性条件即可导出 $\langle x_{k+1} - x_k, x_{k+1} - x_\star \rangle \le 0$，进而在不执行投影的情况下完成平方距离的严格下降。作者在附录 B.7 中进一步用反例（Proposition B.1）证明，Garber–Hazan 提出的松弛局部线性算子（$\rho > 1$ 的 LLOO）在任意阻尼步长下都无法普遍维持这一平方距离下降性质，凸显了精确局部球几何的独特作用。

**3. 分层半径选择体系：从无参固定调度到自适应半径回溯**

为了兼顾理论极限与实际可执行性，论文构建了四类半径规则并形成完整的收敛谱系。第一类是实用固定调度（Theorem 3.2、3.3）：仅需已知初始距离上界 $R \ge R_0$ 和预算 $K$，在光滑凸情形直接取常数半径 $t_k = R / \sqrt{K}$（甚至无需知道光滑常数 $L$）即可保证最优迭代点误差 $\mathcal{O}(LR^2/K)$；在有界梯度情形取 $t_k = GR / (\sqrt{K}\|\nabla f(x_k)\|)$ 得 $\mathcal{O}(GR/\sqrt{K})$；在 $L$-光滑且 $\mu$-强凸情形，利用认证上界 $C_0 \ge \Delta_0$ 采用预设几何衰减半径 $t_k = \sqrt{\frac{\mu C_0}{2L^2}}(1 - \frac{\mu}{4L})^{k/2}$，即可在无回溯下实现全局线性收敛。

第二类是完全无需预设预算 $K$、无需初始距离上界 $R_0$ 甚至无需强凸参数 $\mu$ 的实用半径回溯算法（Algorithm 2，Theorem 3.6）。在每步迭代中，算法固定当前梯度 $a_k = \nabla f(x_k)$，从初始试探半径 $t = \|a_k\| / L$ 开始按因子 $\xi \in (0, 1)$ 不断缩小，直到局部算子返回的位移 $s = y - x_k$ 满足线性下降主导光滑余项的接受条件：

$$
-\langle a_k, s \rangle \ge L\|s\|^2
$$

该检验无需计算试探点的函数值或新梯度，仅靠一次局部求解即可判定。作者通过独立于一步几何的端点次梯度分析证明，回溯版 BroxGD 在光滑凸情形下保证末次迭代 $\mathcal{O}(1/(K+1))$ 收敛，在 $\mu$-强凸情形下自动获得线性收敛率 $(1 + \xi^2 \mu / L)^{-K} \Delta_0$。此外，论文还给出了依赖解信息的基准半径以刻画框架极限：包括适用于非光滑凸问题的 Polyak 半径 $t_k = (f(x_k) - f_\star)/\|g_k\|$（Theorem 3.4、3.5），以及在光滑强凸情形下取 $t_k = \frac{2\sqrt{\mu L}}{L+\mu}\|x_k - x_\star\|$ 以精确匹配最优调参 ProjGD 收缩因子 $((L-\mu)/(L+\mu))^{2K}$ 的理论基准（Theorem 3.7）。附录 D 与 F 还进一步将理论拓展至全局 $(L_0, L_1)$-广义光滑性、非凸梯度映射平稳性、投影 PŁ 条件与随机优化情形。

### 损失函数 / 训练策略
作为通用一阶约束优化理论框架，BroxGD 直接面向 $\min_{x \in \mathcal{X}} f(x)$，无需额外代理损失。对于具有仿射等式与凸不等式交集的约束（如相关矩阵集 $\mathcal{E}_n = \{X = X^\top \succeq 0 : \operatorname{diag}(X) = \mathbf{1}\}$），当仿射球解析解 $X^+ = X - t H / \|H\|_F$（$H$ 为去掉对角线的梯度）通过 Cholesky 分解验证正定时，即为精确 BroxGD 解（Proposition C.1），从而免除高昂的迭代投影。

## 实验关键数据

### 主实验
正文第 4 节及附录 G.3 在相关矩阵集合 $\mathcal{E}_n$ 上测试加权二次损失（维度 $n \in \{128, 256, 512\}$，每尺寸 10 个随机种子、3 次计时重复），比较固定半径 BroxGD（$R = \sqrt{n(n-1)}$，$K_{\mathrm{rad}} = 2000n/128$）与采用 Higham/Dykstra 投影的 ProjGD、Barzilai–Borwein 步长变体 ProjGD-BB，以及无投影对照 Feasibility GD（步长减半直至 Cholesky 可行）。下表为达到 $10^{-2}$ 相对目标误差的中位耗时（ms）：

| 矩阵阶数 $n$ | BroxGD (ms) | BroxGD small (ms) | ProjGD ($\tau=10^{-10}$) | ProjGD-BB ($\tau=10^{-10}$) | ProjGD loose ($\tau=10^{-4}$) | ProjGD-BB loose ($\tau=10^{-4}$) | Feasibility GD (ms) |
|--------------|-------------|-------------------|--------------------------|-----------------------------|-------------------------------|----------------------------------|---------------------|
| 128 | 1.30 | 2.82 | 7.75 | 7.77 | 2.48 | 2.48 | 0.62 |
| 256 | 5.82 | 12.96 | 35.97 | 35.55 | 11.57 | 11.27 | 3.57* (9/10) |
| 512 | 26.93 | 61.22 | 191.50 | 189.72 | 60.65 | 59.30 | 18.08 |

在全部 30 个实例上，BroxGD 均快于所有投影基线：相对高精度投影基线的成对中位加速比在三个维度分别为 $6.0\times$、$6.2\times$ 和 $7.0\times$；即便面对宽松容差（$\tau=10^{-4}$）投影基线，仍保持 $1.9\times$、$2.0\times$ 和 $2.2\times$ 的加速。初始点单次投影耗时约为单次局部求解的 $50\times$（高精度）与 $14\times$（宽松容差）。而在 $n=128$ 上以 SDP 求解全局 LMO 的 FW，仅第一步更新就需 $34.5\text{–}41.1$ 秒且相对误差仍高达 $0.298\text{–}0.374$。

### 消融实验
附录 G.2 在五类合成应用（排序/传输、PSD 协方差、占用测度、低秩矩阵、结构化标签）上开展留出确认实验（每配置 5 种子，目标相对误差 $10^{-4}$），对比回溯版 BroxGD-BT 与各类基线的成对中位加速比（基线时间 / BroxGD-BT 时间，大于 1 表示 BroxGD-BT 更快）：

| 应用族 / 规模 | vs ProjGD | vs ProjGD-BB | vs FW | vs Away-step FW | 说明 |
|---------------|-----------|--------------|-------|-----------------|------|
| Ranking/transport 12 | 0.16 (5/5) | 0.42 (5/5) | 5.61 (5/5) | 9.55 (5/5) | 内部最优解，快于 FW 但慢于投影 |
| Ranking/transport 24 fair | 0.16 (5/5) | 0.66 (5/5) | 289.98 (1/5) | 263.26 (5/5) | 含公平性等式约束，远快于全局 LP FW |
| Occupancy measures 64 | 0.16 (5/5) | 3.30 (5/5) | — (0/5) | 17.50 (5/5) | 快于 Away-FW 与 ProjGD-BB |
| Low-rank matrices 64 | 0.66 (5/5) | 0.50 (5/5) | 282.90 (5/5) | 921.61 (5/5) | 核范数球内部解，较 Away-FW 加速近千倍 |
| Structured labels 8 (boundary) | <0.01 (5/5) | <0.01 (5/5) | — (0/5) | <0.01 (5/5) | 边界激活时局部求解需大量内部投影，明显变慢 |

同时，附录 G.2 的回溯策略消融（Table 6）表明：将收缩因子从 $0.5$ 放宽到 $0.9$ 在内部解问题（排序、占用测度）上可带来 $1.75\text{–}1.79\times$ 加速，但在边界激活问题（PSD、标签）上因试探次数激增反而变慢 $3.7\text{–}3.8\times$；二分细化虽减少外层步数，但增加局部求解次数导致总耗时未占优。

### 关键发现
- 迭代收敛率与实际运行时间高度分离：在显式单纯形等投影本身廉价的问题上（Table 2），ProjGD 仅需 $1.12$ ms 达到 $10^{-6}$ 误差，而 BroxGD-BT 虽只用 58 个接受步却消耗 357 次局部求解与 9,682 次内部投影，耗时 $216.79$ ms。
- 局部化的实际速度优势集中在“全局投影昂贵、但局部仿射步结合廉价可行性检查即可满足约束”的低至中精度区间（如相关矩阵 $10^{-2}$ 误差）；当精度要求提高至 $10^{-4}$ 或迭代撞击复杂约束边界时，固定半径 BroxGD 会在全部 30 个相关矩阵实例上停滞或触发边界事件，而投影基线可稳定达到 $10^{-6}$。
- 强凸几何衰减半径对衰减率 $r$ 非常敏感（Table 9）：过小会过早停滞，过大则引起震荡，而在合适区间（$r \in [0.85, 0.90]$）可逼近理想自适应距离规则的收敛表现。

## 亮点与洞察
- 将 ProjGD 与 BroxGD 纳入同一前向-后向分裂视角，清晰揭示了“软二次惩罚（prox）vs 硬球约束（brox）”的对偶关系。这一视角不仅统一了无约束 GD 与局部无投影方法，也为理解带谱约束与信任域的现代深度学习优化器（如 Muon、Scion、Gluon）提供了直观的理论切入点。
- 半径回溯算法（Algorithm 2）仅凭当前梯度、光滑常数 $L$ 和局部算子返回的位移就能判定接受条件 $-\langle a_k, s \rangle \ge L\|s\|^2$，完全不需要额外函数值或梯度评估，且无需知晓强凸参数 $\mu$ 即可自动获得与条件数同阶的线性收敛。
- 实验部分的诚实度极高：作者不仅展示了在相关矩阵上最高 $7.0\times$ 的加速与相比 FW 数百倍的优势，还主动设计了显式单纯形、边界激活和 Feasibility GD 等负面/强对照实验，准确划定了 BroxGD 的适用边界。

## 局限与展望
- 局部交集线性最小化算子 $\mathcal{X} \cap \mathbb{B}(x_k, t_k)$ 的求解代价在边界激活时可能高于单次全局投影或全局 LMO；如何针对特定结构约束（如稀疏多面体、谱约束）设计高效的专用局部求解器是走向实际应用的关键瓶颈。
- 半径回溯的理论虽然保证了单步试探有限终止，但尚未给出总试探次数的全局一致上界；同时非凸平稳性与投影 PŁ 条件的理论结果目前仍依赖包含投影的半径规则，未能做到完全无投影。
- 现有实验全部基于合成二次或 Huber 目标，尚未在真实大规模机器学习或神经网络训练任务（如结合 Muon/Scion 的阻尼局部 LMO 更新）上验证壁钟时间与泛化表现。

## 相关工作与启发
- **vs Projected Gradient Descent (ProjGD)**: ProjGD 在线性化模型上施加软二次惩罚，需计算全局欧氏投影；BroxGD 改为硬球信任域约束，无需投影即可在所有经典凸/强凸设定下匹配 ProjGD 的迭代复杂度且同样不依赖集合直径，但在投影廉价或边界频繁激活时单步开销更高。
- **vs Frank–Wolfe (FW) 及 Away-step FW**: 经典 FW 依赖全局 LMO，受限于紧集假设与集合直径 $\mathcal{D}_{\mathcal{X}}$，强凸下一般无法直接获得线性收敛且非光滑次梯度可能失效；BroxGD 将 LMO 限制在局部球内，消除直径依赖并支持无界集与非光滑凸目标，代价是局部交集子问题可能比全局 LMO 更难求解。
- **vs Ferris & Zavriev (1996) / Garber & Hazan (2016) LLOO**: Ferris–Zavriev 早期在序列线性规划中研究了同类局部子问题并采用函数值 Armijo 搜索；Garber–Hazan 提出了带松弛因子 $\rho \ge 1$ 的局部线性算子（LLOO）及多面体实现。本文从 Broximal 算子独立导出算法，建立了覆盖固定预算、几何衰减、无函数值回溯与广义光滑性的系统非渐近速率，并用反例证明松弛 LLOO 无法享有精确 BroxGD 的一步平方距离单调下降几何。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 broximal 算子引入前向-后向分裂，在 ProjGD 与 Frank–Wolfe 之间建立起优雅且理论完备的“无投影姊妹方法”。
- 实验充分度: ⭐⭐⭐⭐☆ 虽定位为理论论文，但附录提供了近两千次合成实验与详尽正反对照，客观剖析了内部解与边界解的耗时差异，仅缺真实大规模任务验证。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、结构严谨、理论汇总表与几何直觉一目了然，对前人工作的致谢与自身局限的披露非常坦诚。
- 价值: ⭐⭐⭐⭐⭐ 为无投影优化提供了摆脱集合直径与紧性束缚的新理论框架，并对 LMO 类深度学习优化器的进一步演化具有明确启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] On Gradient Descent with Stochastic Rounding on Fixed-Point Grids for Quadratic Objectives](on_gradient_descent_with_stochastic_rounding_on_fixed-point_grids_for_quadratic_.md)
- [\[ICLR 2027\] Global Convergence of Gradient Descent for Score Matching in Gaussian Mixtures via Reverse Fisher Divergence](global_convergence_of_gradient_descent_for_score_matching_in_gaussian_mixtures_v.md)
- [\[CVPR 2025\] Stop Walking in Circles! Bailing Out Early in Projected Gradient Descent](../../CVPR2025/optimization/stop_walking_in_circles_bailing_out_early_in_projected_gradient_descent.md)
- [\[ICLR 2026\] Corner Gradient Descent](../../ICLR2026/optimization/corner_gradient_descent.md)
- [\[ICLR 2026\] On the Convergence Direction of Gradient Descent](../../ICLR2026/optimization/on_the_convergence_direction_of_gradient_descent.md)

</div>

<!-- RELATED:END -->
