---
title: >-
  [论文解读] DCEmbed: Scalable Optimization over Neural Surrogates
description: >-
  [ICLR 2027][优化/理论][神经代理模型] DCEmbed 为嵌入优化问题的 ReLU 神经代理推导出每个隐藏神经元仅需 1 个连续变量和 2 条线性不等式的精确凸差上图表示，并结合惩罚凸凹过程在不引入任何激活二元变量的前提下联合优化宿主模型与神经代理，在水处理资源分配上将归一化原始积分降低逾 4 倍，在两阶段随机规划中比 Gurobi ML 快约 5 倍达到代理全局最优。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "神经代理模型"
  - "凸差规划"
  - "凸凹过程"
  - "混合整数优化"
  - "代理嵌入式优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/dcembed_scalable_optimization_over_neural_surrogates/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/dcembed_scalable_optimization_over_neural_surrogates/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DCEmbed: Scalable Optimization over Neural Surrogates

**会议**: ICLR 2027  
**arXiv**: [2609.33879](https://arxiv.org/abs/2609.33879)  
**OpenReview**: [https://openreview.net/forum?id=UYTo08D2eN](https://openreview.net/forum?id=UYTo08D2eN)  
**领域**: 优化/理论  
**关键词**: 神经代理模型, 凸差规划, 凸凹过程, 混合整数优化, 代理嵌入式优化  
**网页版**: [https://papernotes.org/ICLR2027/optimization/dcembed_scalable_optimization_over_neural_surrogates/](https://papernotes.org/ICLR2027/optimization/dcembed_scalable_optimization_over_neural_surrogates/)  

## 一句话总结
DCEmbed 为嵌入优化问题的 ReLU 神经代理推导出每个隐藏神经元仅需 1 个连续变量和 2 条线性不等式的精确凸差上图表示，并结合惩罚凸凹过程在不引入任何激活二元变量的前提下联合优化宿主模型与神经代理，在水处理资源分配上将归一化原始积分降低逾 4 倍，在两阶段随机规划中比 Gurobi ML 快约 5 倍达到代理全局最优。

## 研究背景与动机
在电力系统机组组合、两阶段随机规划的追索成本近似以及数据驱动约束学习等大规模优化任务中，研究者越来越多地使用已训练的神经网络作为代理模型，以替代计算昂贵或难以解析表达的目标函数与约束项。当代理网络的输入本身依赖决策变量时，神经代理必须与原本显式建模的宿主剩余模型联合求解。当前主流的精确求解范式采用 big-M 混合整数编码（如 OMLT、Gurobi ML、PySCIPOpt-ML），虽然能完整保留宿主模型的目标、约束与原始离散变量，但必须为网络中每一个 ReLU 神经元引入激活二元变量；一旦网络变宽变深或在多场景、多样本问题中被反复嵌入，二元变量规模就会急剧膨胀至数万乃至数十万，使混合整数求解陷入组合爆炸。另一方面，以投影梯度下降（PGD）为代表的连续一阶方法虽避免了激活二元变量，却无法直接处理宿主问题中的离散决策，且在复杂剩余约束上投影开销大、病态条件下收敛缓慢。

这一困境背后的核心矛盾在于：我们既希望借助成熟凸优化或混合整数求解器来精确利用宿主剩余模型的结构并保留其原始离散决策，又希望摆脱 ReLU 激活二元变量带来的组合搜索负担。已有的 ReLU 网络凸差（DC）分解虽能把网络拆成两个凸函数之差，但两路凸分量在网络层间彼此递归耦合；若直接为两路分量分别构建编码，子问题规模仍然偏大，且常规凸凹过程（CCP）对神经约束的保守限制往往会排除大量高质量可行解，导致迭代停滞。

本文的切入角度是挖掘 ReLU 网络 DC 分解内部的共享结构，将两个凸分量统一表示在同一组隐藏激活上，再用极简的线性不等式构建其精确上图，从而把神经代理无缝嵌入标准求解器中。**核心 idea：证明 ReLU 神经代理的两个凸差分量可由同一组连续辅助变量与每神经元仅两条线性不等式精确刻画并跨目标和约束共享，进而通过惩罚凸凹过程（Penalty CCP）在零新增激活二元变量的条件下，与宿主剩余模型及原始离散变量联合迭代求解。**

## 方法详解

### 整体框架
DCEmbed 面向一般的代理嵌入式优化问题：宿主模型包含连续变量、原始二元变量以及显式表达的剩余目标与约束，而一个已训练好的固定参数 $L$ 层 ReLU 网络通过不同的仿射测量分别嵌入到目标函数、不等式约束和等式约束中。方法首先利用网络权重的正负分解与反向传播系数，将每个神经仿射项写成两个凸函数之差，并把两者统一归结到同一组隐藏层变量上；随后为这组变量建立无需任何二元变量的精确线性上图编码，最后在惩罚凸凹过程框架下迭代求解一系列凸或混合整数凸子问题，每轮仅在当前迭代点对神经项的凹部做一阶线性化，而将宿主剩余表达式与原始离散变量原样交给 Gurobi 等成熟求解器联合优化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["宿主优化模型 +<br/>已训练 ReLU 代理网络"] --> B["共享隐藏变量的凸差分量表示<br/>反向权重聚合 G_r 与 H_r"]
    B --> C["紧凑精确的上图线性松弛编码<br/>每神经元 1 连续变量 + 2 线性不等式"]
    C --> D["基于惩罚凸凹过程的联合迭代求解<br/>线性化凹部 + 保留原离散变量与松弛惩罚"]
    D -->|"违约 > ε_feas 增大 τ_k<br/>更新线性化点 x^k"| D
    D -->|"连续两步可行且目标收敛"| E["高质量可行解 w*"]
```

### 关键设计

**1. 共享隐藏变量的凸差分量表示：消除两路凸分量之间的冗余递归**

在 Awasthi 等人提出的 ReLU 网络 DC 分解中，每一层隐藏激活都可以写成两个逐分量凸函数 $G^\ell$ 与 $H^\ell$ 之差，但两者在层间相互交叉依赖，直接展开会迫使求解器同时维护两条独立的网络前向通路。本文通过参数化 $\eta^\ell = H^\ell$ 与 $G^\ell = z^\ell + \eta^\ell$ 发现，偏移量 $\eta^\ell$ 仅按负权重与权重绝对值逐层线性递推，因此对任意神经仿射测量 $f_r(x) = \nu_r^\top z^L(x) + \beta_r$，都可以从最后一层反向累积出非负系数向量 $\rho_r^\ell$ 与 $c_{r,\ell}$，从而将 $f_r = G_r - H_r$ 的两个凸分量完全写成原始隐藏激活 $z^\ell(x)$ 的非负线性组合：

$$G_r(x) = \beta_r + (\nu_r^+)^\top z^L(x) + \sum_{\ell=1}^{L-1} c_{r,\ell}^\top z^\ell(x), \quad H_r(x) = (\nu_r^-)^\top z^L(x) + \sum_{\ell=1}^{L-1} c_{r,\ell}^\top z^\ell(x)$$

其中反向系数由 $\rho_r^L = |\nu_r|$、$\rho_r^{\ell-1} = |W^\ell|^\top \rho_r^\ell$ 及 $c_{r,\ell-1} = (W^{\ell,-})^\top \rho_r^\ell$ 预先离线算好。这一等价改写把原本耦合的双路径递归压缩成了对同一组隐藏激活的线性读出，为后续单套变量共享奠定了数学基础。

**2. 紧凑精确的上图线性松弛编码：零激活二元变量且跨目标与约束完全共享**

仅有激活表达式还不足以直接送入凸求解器，因为 $z^\ell(x) = \operatorname{ReLU}(W^\ell z^{\ell-1}(x) + b^\ell)$ 本身是非凸等式。作者在定理 4.2 中证明，只需为每个隐藏神经元引入一个连续辅助变量 $u^\ell$，并施加两条逐分量线性不等式构成可行集

$$\mathcal{U}(x) = \left\{ u = (u^1, \ldots, u^L) \;\middle|\; u^\ell \ge W^\ell u^{\ell-1} + b^\ell,\; u^\ell \ge 0,\; \ell = 1, \ldots, L \right\}$$

（令 $u^0 = x$），再将 $G_r(x)$ 与 $H_r(x)$ 中的 $z^\ell(x)$ 替换为 $u^\ell$ 得到仿射函数 $\overline{G}_r(u)$ 和 $\overline{H}_r(u)$，就能精确恢复原凸分量的上图，即 $G_r(x) = \min_{u \in \mathcal{U}(x)} \overline{G}_r(u)$ 与 $H_r(x) = \min_{u \in \mathcal{U}(x)} \overline{H}_r(u)$。关键在于，由于所有系数非负且真实前向激活 $u^\ell = z^\ell(x)$ 同时在 $\mathcal{U}(x)$ 上取到所有 $\overline{G}_r$ 与 $\overline{H}_r$ 的下界，当同一个神经网络的多个输出同时进入目标函数、多个不等式和等式约束时，只需在子问题中保留一份共享的 $u$ 与 $\mathcal{U}(x)$ 即可，不会引入任何额外松弛误差。与直接为两路凸分量分别建模的 two-path 表示相比，该编码将连续变量数从 $2N_{\mathrm{hidden}} - n_1$ 减半至 $N_{\mathrm{hidden}}$，层间约束数从 $3N_{\mathrm{hidden}} - n_1$ 降至 $2N_{\mathrm{hidden}}$，且完全不需要 big-M 激活二元变量或预处理界紧缩（OBBT）。

**3. 基于惩罚凸凹过程的联合迭代求解：保留宿主结构并突破保守约束限制**

将上述精确上图编码嵌入标准 CCP 时，每轮迭代在当前点 $x^k$ 处仅对神经项中被减去的那个凸分量构造仿射下界 $\widehat{H}_r^k(x)$ 或 $\widehat{G}_r^k(x)$，而保留另一凸分量的精确上图 $\overline{G}_r(u)$ 或 $\overline{H}_r(u)$；对于神经等式约束，则拆成方向相反的两条凸化不等式。由于纯 CCP 得到的凸限制集过于保守，容易把真实可行的高质量解挡在门外，DCEmbed 采用惩罚 CCP，为每条神经不等式和神经等式分别引入非负松弛变量 $s_i \ge 0$ 与 $t_j \ge 0$（同一等式拆出的两条不等式共用一个 $t_j$），并在子问题目标中施加罚项 $\tau_k (\sum_i s_i + \sum_j t_j)$。

由于编码仅新增了连续变量和线性不等式，当宿主剩余模型本身是凸的或混合整数凸的时，每一轮子问题依然严格保持凸性或混合整数凸性，宿主原有的连续约束、指示约束与原始二元变量 $\delta$ 均原封不动地由求解器联合优化。算法在每次求解后用真实网络前向计算实际违约度 $V(w)$；若仍超出容忍度 $\epsilon_{\mathrm{feas}}$，则按比例放大惩罚系数，驱动迭代逐步回归真实可行域并持续改进目标值。

### 损失函数 / 训练策略
DCEmbed 优化的是已固定参数的神经代理，核心迭代目标为第 $k$ 轮惩罚 CCP 子问题：在 $u \in \mathcal{U}(x)$、$s, t \ge 0$、$y \in \mathcal{Y}$ 与 $\delta \in \{0, 1\}^{n_\delta}$ 约束下，最小化宿主剩余目标 $\phi_0(y, \delta)$、凸化后的神经目标 $\overline{G}_{\mathrm{obj}}(u) - \widehat{H}_{\mathrm{obj}}^k(x)$ 与松弛罚项 $\tau_k(\sum_i s_i + \sum_j t_j)$ 之和。每次迭代得到候选解 $w^{k+1}$ 后，用真实网络评估目标值 $F(w)$ 和最大约束违约度 $V(w)$；当 $V(w) \le \epsilon_{\mathrm{feas}}$ 时判定为神经可行。若当前解不可行，则更新惩罚系数 $\tau_{k+1} = \min\{\mu \tau_k, \tau_{\max}\}$；否则保持 $\tau_k$ 不变。当连续两步可行解满足相对目标变化 $|F(w^{k+1}) - F(w^k)| \le \epsilon_{\mathrm{obj}} \max\{1, |F(w^k)|\}$ 时终止。实验中统一采用 $\mu = 10$、$\tau_{\max} = 10^6 \tau_0$、$\epsilon_{\mathrm{obj}} = 10^{-6}$、$\epsilon_{\mathrm{feas}} = 10^{-5}$，初始罚系数在 QP 基准上取 $\tau_0 = 100$，在水处理基准上取 $\tau_0 = 10$。

## 实验关键数据

### 主实验
所有实验均在单线程 Gurobi 下以 180 秒为统一预算评估（精确基线启用 `MIPFocus=1` 优先搜索可行解，且 OBBT 预处理耗时不计入 180 秒预算）。核心指标为归一化原始积分（NPI，越低越好，$100\%$ 表示相对初始可行解无改进）以及时间预算内找到的最佳可行目标值。

| 基准任务与规模 | 指标 | 本文 (DCEmbed) | Gurobi ML | big-M + OBBT | PGD |
|---|---|---|---|---|---|
| 合成凸 QP ($w=64, d=3$, 30 个神经不等式) | 平均 NPI (↓) | **0.72%** | 100% | 100% | 7.97% |
| 合成凸 QP ($w=64, d=3$) | 最佳目标 (↓) | -0.06526 | 0.00000 | 0.00000 | -0.06036 |
| 合成凸 QP ($w=256, d=3$) | 最佳目标 (↓) | **-0.06487** | 0.00000 | 0.00000 | -0.06059 |
| 水处理资源分配 ($N=800$, 混合整数 + 神经等式) | 平均 NPI (↓) | **22.6%** | 100% | 97.4% | 不适用 |
| 水处理资源分配 ($N=800$) | 可饮用样本数 (↑) | **31.33** | 0.00 | 4.33 | 不适用 |
| 两阶段随机规划 Neur2SP ($S=4{,}913$ 场景) | 平均 NPI (↓) | **0.423%** | ~2.03% (高 4.8×) | ~3.72% (高 8.8×) | 不适用 |
| 两阶段随机规划 Neur2SP ($S=4{,}913$ 场景) | 最佳目标 (↑) | **169.4088** (最优) | **169.4088** (最优) | 161.2606 (-4.81%) | 不适用 |
| 两阶段随机规划 Neur2SP ($S=4{,}913$ 场景) | 达全局最优中位时间 (↓) | **18.82 s** | 95.54 s | 超时未达 | 不适用 |

### 消融实验
下表对比了本文的共享隐藏变量上图编码（DCEmbed）与直接为两路凸分量分别建模的 two-path 编码，以及精确编码所需激活二元变量规模：

| 配置 / 对比维度 | 模型规模或测试场景 | 关键结果 | 说明 |
|---|---|---|---|
| 理论编码规模对比 | $L$ 层网络（总隐藏单元 $N_{\mathrm{hidden}}$） | $N_{\mathrm{hidden}}$ 变量 / $2N_{\mathrm{hidden}}$ 约束 | 相对 two-path ($2N_{\mathrm{hidden}}-n_1$ 变量, $3N_{\mathrm{hidden}}-n_1$ 约束) 显著瘦身 |
| QP 宽度消融 ($w \in \{128, 256\}, d=3$) | 共享编码 vs two-path | NPI 降低 **2.5–3.2×** | $w=256$ 时最终目标从 `-0.03864` 提升至 `-0.06487` |
| QP 深度消融 ($d \in \{4, 5, 6\}, w=64$) | 共享编码 vs two-path | NPI 降低 **3.5–4.5×** | 网络越深，共享变量带来的子问题加速越明显 |
| 水处理资源分配 ($N=25\text{--}800$) | 共享编码 vs two-path | 平均 NPI 降低 **~2×** | 除最小规模外全部优于 two-path；且免去 OBBT 残留的 89,160 个激活二元变量 |
| Neur2SP ($S=4{,}913$, 单隐藏层 $L=1$) | 共享编码 vs two-path | 二者数学等价 | 相比 OBBT 仍保留的 170,714 个激活二元变量，DCEmbed 仅含 16 个原始二元变量 |

### 关键发现
- **共享编码是深宽网络扩展性的核心来源**：在多层网络中，将两路凸分量压缩到同一套连续隐藏变量上能把子问题规模近似减半，在深层 QP（$d=4\text{--}6$）上带来高达 3.5–4.5 倍的 NPI 改善；在单隐藏层网络（如 Neur2SP 的 NN-P）中该压缩退化为与 two-path 等价，此时主要收益来自去除全部激活二元变量。
- **精确混合整数编码在大规模反复嵌入下几乎失效**：即便不计入 OBBT 本身巨大的预处理开销（例如水处理 $N=800$ 时 153,600 次辅助求解最多耗时 256 分钟，超过评估预算的 85 倍），big-M + OBBT 在较宽较深的 QP 上仍完全无法改进初始解（NPI 为 100%），在 Neur2SP 最大场景数下 180 秒后仍有 4.81% 的次优间隙。
- **与 PGD 的权衡呈现明显的网络规模与收敛阶段差异**：在连续 QP 基准上，PGD 往往前期下降快但很快停滞，最终目标值弱于 DCEmbed（如 $w=256$ 时为 `-0.06059` vs `-0.06487`）；不过在最大宽度（$w=256$）与最大深度（$d=6$）下，由于 DCEmbed 单轮子问题变重，PGD 在 NPI 指标上反而取得最优或略优表现。

## 亮点与洞察
- **用反向权重把递归双路 DC 分解折叠成单路共享线性读出**：传统 ReLU 网络的 DC 分解看起来必须同时维护两条耦合的凸通路，而本文通过 $\eta^\ell = H^\ell$ 的简单代换证明两路凸分量仅相差最后一层读出权重，共享同一套隐藏激活与线性不等式集合 $\mathcal{U}(x)$。这一发现把「能否精确编码」和「能否高效共享」一次性解决，且不依赖任何额外松弛。
- **「保留宿主精确性、只局部凸化神经代理」的求解哲学**：与把整个问题都扔给一阶梯度法或神经网络验证器不同，DCEmbed 只对非凸的神经代理做迭代凸差近似，完整保留宿主问题的凸结构、指示约束与原始离散变量。这种设计思路非常适合迁移到能源调度、供应链规划、化学工程等「成熟运筹模型 + 少量复杂学习模块」的混合优化场景。
- **对等式约束的对称松弛处理**：神经等式约束在 CCP 中极易因双向凸化而无解，本文将其拆为两条共享同一松弛变量 $t_j$ 的凸不等式并配合自适应罚参数更新，既保持子问题始终可行，又能在迭代中稳步压低真实网络违约度。

## 局限与展望
- **计算瓶颈转移至连续迭代的子问题求解**：虽然消除了激活二元变量，但随着网络规模或重复嵌入次数继续增大，每轮惩罚 CCP 子问题中的连续变量和线性约束仍会线性增长（$N_{\mathrm{hidden}}$ 与 $2N_{\mathrm{hidden}}$），如在 $w=256$ 的连续 QP 中单轮求解耗时已使 NPI 落后于 PGD。
- **局部启发式缺乏全局最优与收敛保证**：DCEmbed 本质上是基于惩罚 CCP 的局部启发式方法，文中并未建立严格的收敛性或最优性保证，其最终解的质量在一定程度上依赖初始可行点与惩罚参数 $\tau_0, \mu$ 的选择。
- **网络架构覆盖范围有限**：当前推导与实验仅针对标准前馈 ReLU 网络，尚未扩展到残差连接、批量归一化、平滑非线性激活（如 GELU/SiLU）或图神经网络等更复杂的代理结构；此外，如何针对迭代过程自适应定制更紧的 DC 分解以平衡单步进展与子问题开销，也是作者指出的重要后续方向。

## 相关工作与启发
- **vs big-M / OBBT 精确编码（Gurobi ML、OMLT、PySCIPOpt-ML）**: 精确编码通过为每个 ReLU 引入二元变量和界紧缩追求全局最优证书，但在网络较大或反复嵌入时组合爆炸且预处理昂贵；DCEmbed 放弃全局最优证明，换取零激活二元变量与数量级级别的原始求解加速，更适合时间受限的大规模工程决策。
- **vs Awasthi et al. (2024) 与 Liu & Dvorkin (2025) 的 DC 优化方法**: Awasthi 等人提出了 ReLU 网络的层间 DC 分解但仅用于简单凸域上的标量神经目标最小化，未给出可嵌入一般宿主约束的紧凑上图编码；Liu & Dvorkin 基于单神经元互补条件构造 DC 惩罚项，而本文直接针对网络级 DC 分解推导出共享变量精确上图，能够统一处理神经目标、不等式与等式并兼容混合整数宿主模型。
- **vs 投影梯度下降（PGD）**: PGD 无需调用大型子问题求解器，在纯连续且网络极宽时迭代极快，但难以处理离散决策且易受投影开销与数值病态制约；DCEmbed 原生支持混合整数宿主并能找到更优的最终目标，两者在连续大模型场景下存在互补空间。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 在已有 ReLU 网络 DC 分解基础上发现共享隐藏变量结构并推导出紧凑精确上图编码，数学简洁且直接切中嵌入式代理优化的扩展瓶颈。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖连续凸 QP、混合整数水处理资源分配与大规模两阶段随机规划三类典型场景，并包含与 two-path、PGD、Gurobi ML 及 OBBT 的详尽对比，但网络架构均限于基础前馈 ReLU MLP。
- 写作质量: ⭐⭐⭐⭐⭐ 问题定义、定理推导与实验呈现逻辑清晰，公式克制且直击核心，消融与附录细节完整。
- 价值: ⭐⭐⭐⭐☆ 对运筹优化与科学计算中大规模神经代理嵌入式求解具有很强的实用价值，代码思路清晰易于接入现有 Gurobi 等商业求解器。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Learning-Augmented Scalable Linear Assignment Problem Optimization via Neural Dual Warm-Starts](../../ICML2026/optimization/learning-augmented_scalable_linear_assignment_problem_optimization_via_neural_du.md)
- [\[ACL 2025\] ScaleBiO: Scalable Bilevel Optimization for LLM Data Reweighting](../../ACL2025/optimization/scalebio_bilevel_data_reweighting.md)
- [\[ICLR 2026\] Scalable Second-Order Riemannian Optimization for K-means Clustering](../../ICLR2026/optimization/scalable_second-order_riemannian_optimization_for_k-means_clustering.md)
- [\[AAAI 2026\] ECPv2: Fast, Efficient, and Scalable Global Optimization of Lipschitz Functions](../../AAAI2026/optimization/ecpv2_fast_efficient_and_scalable_global_optimization_of_lipschitz_functions.md)
- [\[ICML 2026\] RMNP: Row-Momentum Normalized Preconditioning for Scalable Matrix-Based Optimization](../../ICML2026/optimization/rmnp_row-momentum_normalized_preconditioning_for_scalable_matrix-based_optimizat.md)

</div>

<!-- RELATED:END -->
