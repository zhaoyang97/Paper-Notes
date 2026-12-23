---
title: >-
  [论文解读] Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity
description: >-
  [ICLR 2027][学习理论][神经网络逼近理论] 本文证明对任意维数 $d \ge 2$，用前馈神经网络在 $[0,1]^d$ 上一致逼近连续函数至任意精度所需的隐藏神经元精确下界为 $d+1$，并给出两个闭式 $(d,1)$ 构造（其中生成树差分编码版本同时达到信息论最优比特复杂度 $\Theta(\varepsilon^{-d/\alpha})$）以及基于初等取整-指数激活的 $d+3$（带跳跃连接 $d+2$）神经元闭式构造。
tags:
  - "ICLR 2027"
  - "学习理论"
  - "神经网络逼近理论"
  - "固定规模通用逼近器"
  - "最优神经元数"
  - "比特复杂度"
  - "超表达激活函数"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/learning_theory/arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/learning_theory/arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Arbitrary-Accuracy Neural Approximation with Optimal Neuron Count and Optimal Bit Complexity

**会议**: ICLR 2027  
**arXiv**: [2609.35628](https://arxiv.org/abs/2609.35628)  
**OpenReview**: [https://openreview.net/forum?id=KCMR4XvFWM](https://openreview.net/forum?id=KCMR4XvFWM)  
**领域**: 学习理论  
**关键词**: 神经网络逼近理论, 固定规模通用逼近器, 最优神经元数, 比特复杂度, 超表达激活函数  
**网页版**: [https://papernotes.org/ICLR2027/learning_theory/arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi/](https://papernotes.org/ICLR2027/learning_theory/arbitrary-accuracy_neural_approximation_with_optimal_neuron_count_and_optimal_bi/)  

## 一句话总结
本文证明对任意维数 $d \ge 2$，用前馈神经网络在 $[0,1]^d$ 上一致逼近连续函数至任意精度所需的隐藏神经元精确下界为 $d+1$，并给出两个闭式 $(d,1)$ 构造（其中生成树差分编码版本同时达到信息论最优比特复杂度 $\Theta(\varepsilon^{-d/\alpha})$）以及基于初等取整-指数激活的 $d+3$（带跳跃连接 $d+2$）神经元闭式构造。

## 研究背景与动机
经典通用逼近定理（如 Cybenko、Hornik 等）以及针对 ReLU 网络的定量逼近理论都要求网络规模随着目标误差 $\varepsilon \to 0$ 不断增长。Maiorov 与 Pinkus 在 1999 年开辟了另一条路线：借助精心设计的激活函数，固定神经元数的两隐藏层网络即可在 $[0,1]^d$ 上一致逼近任意连续函数，仅让权重与偏置随目标函数 $f$ 和精度 $\varepsilon$ 变化。后续工作（Ismailov、Guliyev & Ismailov、Yarotsky、Zhang 等）逐步把激活函数推进到更显式甚至初等的形式，但单激活无跳跃连接构造一直停留在 $O(d^2)$ 个隐藏神经元（早期文献宣称的 $9d+3$ 或 $3d+2$ 实际是多个共享不同第一层的子网络之和，而非标准前馈计数），而即使允许双激活函数与跳跃连接，Yarotsky 给出的最好上界也是 $d+2$，精确最小神经元数始终悬而未决。

更深层的矛盾在于「规模极小」背后的真实代价与可计算性。Zhang 等人指出固定规模通用逼近器存在「记忆诅咒」（curse of memory），但未给出定量刻画；同时，此前采用初等激活函数的构造（如 Yarotsky 与 Zhang 等）都依赖环面上无理绕线的稠密性存在定理，参数没有闭式表达式，即便小规模问题也难以在数值上实际算出来。另一方面，如果不限制激活函数光滑性，仅仅数神经元或参数个数无法衡量模型承载的信息量——这类网络具有无限 VC 维，必须从有理参数的二进制编码长度（即比特复杂度）出发，才能和 Kolmogorov–Tikhomirov $\varepsilon$-熵下界对表。

本文同时攻克这两个问题：先用统一的网格量化把任意连续函数 $f$ 的逼近化归为「定位网格单元 + 查表恢复量化值」，再从神经元的必要下界、闭式解码激活以及差分压缩三个角度收束。**核心 idea：用宽度为 $d$ 的第一隐藏层对输入坐标取整并线性拼出单元格地址，再用第二隐藏层将目标函数压缩进单个整数偏置并按地址解码（配合生成树相邻差分编码把比特复杂度压到 $\Theta(\varepsilon^{-d/\alpha})$），同时用秩论证与分布方向导数证明 $d+1$ 个隐藏神经元不可再减。**

## 方法详解

### 整体框架
所有构造都建立在统一的网格量化骨架上。给定 $[0,1]^d$ 上的连续函数 $f$（满足 $\|f\|_{L^\infty} \le R$）和目标精度 $\varepsilon > 0$，选取二进量化步长 $\delta \in (\varepsilon/4, \varepsilon/2]$、网格细度 $M$（满足连续模 $\omega_f(1/M) \le \varepsilon/2$）以及 $2$ 的幂次 $B$，将 $[0,1]^d$ 划分为 $K = (M+1)^d$ 个半开网格单元 $Q_\ell$。每个输入 $x$ 先经第一隐藏层的 $d$ 个神经元做分量取整 $m_j(x_j) = \lfloor M x_j \rfloor$，再按 $(M+1)$ 进制加权求和得到唯一单元格地址 $r(x) \in \{0,\dots,K-1\}$。随后，不同构造通过各自的解码层从单个闭式大整数参数中恢复对应单元的量化索引 $q_{r(x)}$，最后由仿射输出层还原为 $-R + \delta q_{r(x)}$，保证一致误差严格小于 $\varepsilon$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    X["输入 x ∈ [0,1]^d"] --> H1["网格量化与地址编码<br/>第一层 d 神经元取整拼出 r(x)"]
    H1 -->|"最优 d+1 神经元 · 数位提取"| D1["数位提取激活 ϱ<br/>单神经元从 Nf 提取 q_r(x)"]
    H1 -->|"最优 d+1 神经元 · 比特最优"| D2["生成树差分编码与激活 ϱ̃<br/>单神经元沿树路径累加 5 进制差分"]
    H1 -->|"初等激活 d+3 / d+2(skip)"| D3["初等取整-指数激活 σ<br/>2^(-r log2 B) 位移 + 两次取整解码"]
    D1 --> Out["仿射输出层<br/>还原 f̂_r(x) = -R + δ q_r(x)"]
    D2 --> Out
    D3 --> Out
```

### 关键设计

**1. 网格量化与地址编码：用 $d$ 个神经元把连续坐标无损映射到离散单元索引**

为了避免此前固定规模网络依赖复杂环面绕线或 $O(d^2)$ 级子网拼接，论文把多维输入的位置信息直接编码进单一整数地址。具体地，第一隐藏层的 $d$ 个神经元分别对各维输入做缩放平移后过激活函数的负半轴（或非负半轴）取整分支，得到整数坐标 $m_j(x_j) = \lfloor M x_j \rfloor \in \{0,\dots,M\}$。进入下一层时，权重向量固定为 $(1, M+1, \dots, (M+1)^{d-1})$，其内积恰好把 $d$ 维整数坐标双射为 $(M+1)$ 进制地址 $r(x) = \sum_{j=1}^d (M+1)^{j-1} m_j(x_j) \in \{0,\dots,K-1\}$。由于单元内任意点与代表格点 $x^{(\ell)}$ 的 $\ell_\infty$ 距离不超过 $1/M$，只要代表点的量化值 $\hat{f}_\ell = -R + \delta q_\ell$ 满足误差小于 $\delta \le \varepsilon/2$，分段常数输出 $\hat{f}_{r(x)}$ 就能在整个 $[0,1]^d$ 上达到 $L^\infty$ 误差小于 $\varepsilon$。

**2. 数位提取激活 $\varrho$：用单个第二层神经元实现 $d+1$ 神经元闭式通用逼近**

在得到地址 $r(x)$ 后，如果能用单个激活函数直接从某个整数偏置中读出第 $r(x)$ 个量化值，隐藏神经元总数就能压到极限 $d+1$。论文构造了一个与问题参数完全无关的分段常数局部可积激活函数 $\varrho$：其负半轴为 $\lfloor t \rfloor$，用于支撑第一层取整；非负半轴按块 $[S_n, S_{n+1})$ 依次枚举所有正整数 $n$、所有 $n$ 位 $(n+1)$ 进制数 $j$ 及数位位置 $r \in \{0,\dots,n-1\}$，在单位区间 $I_{n,j,r} = [S_n + nj + r, S_n + nj + r + 1)$ 上恒等于 $j$ 的第 $r$ 位数字 $b_r(j)$。于是只需把 $q_0,\dots,q_{K-1}$ 打包成单个整数 $J_f = \sum_{\ell=0}^{K-1} q_\ell (n+1)^{n-1-\ell}$（其中 $n = \max\{K, B-1\}$），令第二层偏置包含 $N_f = S_n + n J_f$，单神经元即可在一步前向计算中精确输出 $\varrho(N_f + r(x)) = q_{r(x)}$。整网为 $(d,1)$ 结构，仅 $3d+3$ 个非零参数，全部为整数或二进有理数，无需任何存在性黑盒。

**3. 生成树差分编码与激活 $\tilde{\varrho}$：消除对数冗余，同时达到最优比特复杂度 $\Theta(\varepsilon^{-d/\alpha})$**

直接存储绝对量化值 $q_\ell \in \{0,\dots,B-1\}$ 会导致每个单元消耗 $\log_2(n+1)$ 或 $\log_2 B$ 比特，使得 $\Phi^{\varrho}_{f,\varepsilon}$ 在 $\alpha$-Hölder 类 $H^\alpha_{\lambda,R}([0,1]^d)$ 上的总比特复杂度为 $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$，比 Kolmogorov–Tikhomirov $\varepsilon$-熵下界 $\Omega(\varepsilon^{-d/\alpha})$ 多出一个对数因子。论文借鉴相邻差分编码思路，在网格地址 $\{0,\dots,K-1\}$ 上定义一棵以 $0$ 为根的固定生成树：对任意 $\ell \neq 0$，其父节点 $p(\ell)$ 将 $\ell$ 的最低非零 $(M+1)$ 进制位减 $1$。因为父子格点仅在一维坐标上相差 $1/M$，由连续模条件 $\omega_f(1/M) \le \varepsilon/2 < 2\delta$ 可知相邻量化索引差严格落在 $\Delta_\ell = q_\ell - q_{p(\ell)} \in \{-2,-1,0,1,2\}$ 内，只需单个 $5$ 进制数字即可编码。

$$\tilde{J}_f := \sum_{\ell=1}^{K-1} (\Delta_\ell + 2)\, 5^{\ell-1}, \qquad \sum_{k \in A(\ell)} \Delta_k = q_\ell - q_0$$

相应地，论文将非负半轴按网格规模 $(M,d)$ 分块定义激活函数 $\tilde{\varrho}$：在对应区间上提取 $\tilde{J}_f$ 沿 $\ell$ 到根节点路径 $A(\ell)$ 的全部 $5$ 进制数字、各减 $2$ 后求和，单神经元直接输出 $q_{r(x)} - q_0$，再由输出层偏置 $-R + \delta q_0$ 补回基准值。该 $(d,1)$ 网络把单个大整数 $\tilde{N}_f$ 的长度压缩到 $K \log_2 5 + O(\log(1/\varepsilon)) = \Theta(\varepsilon^{-d/\alpha})$ 比特，在神经元数与比特复杂度两个维度同时达到理论最优。

**4. 初等取整-指数激活 $\sigma$：用 $d+3$（或带跳连 $d+2$）神经元摆脱查表式激活**

由于 $\varrho$ 和 $\tilde{\varrho}$ 本质上是把所有数位表硬编码进实轴的分段查找表，论文进一步提出仅由初等函数组合而成的单一激活函数：

$$\sigma(t) = \begin{cases} 2^t - 1, & t < 0, \\ \lfloor t \rfloor, & t \ge 0. \end{cases}$$

将所有量化值打包为 $B$ 进制整数 $A_f = \sum_{\ell=0}^{K-1} q_\ell B^\ell$（$B$ 为 $2$ 的幂）后，第 $r(x)$ 位可通过 $q_{r(x)} = \lfloor A_f / B^{r(x)} \rfloor - B \lfloor A_f / B^{r(x)+1} \rfloor$ 精确恢复。网络分为三隐藏层 $(d,1,2)$：第一层取整得到 $u(x)$；第二层单神经元利用负半轴指数分支计算 $v(x) = \frac{1}{2} B^{-r(x)} - 1$；第三层两个神经元利用非负半轴取整分支分别算出 $T_0(x) = \lfloor A_f B^{-r(x)} \rfloor$ 与 $T_1(x) = \lfloor A_f B^{-r(x)-1} \rfloor$，输出层线性相减即得 $\hat{f}_{r(x)}$。若允许输出层通过一条跳跃连接直接读取第二层 $v(x)$，则可省去 $T_0(x)$ 神经元（宽度缩为 $(d,1,1)$，共 $d+2$ 神经元），因为 $A_f B^{-r(x)}$ 与其取整值之差 $\eta_{r(x)} \in [0,1)$ 乘以 $\delta$ 后恰好抵消部分量化截断误差，使总误差仍严格不超过 $\varepsilon$。与 Yarotsky 的 $d+2$ 构造不同，这里只需单一初等激活且全部参数闭式有理，评估仅需二进制移位。

**5. 神经元数下界与连续性边界：证明 $\nu_d = d+1$ 不可突破且 $L^\infty$ 必须不连续**

为证明 $d+1$ 是精确最小值（Theorem 3.4），论文结合两个与具体激活无关的障碍命题：首先，对任意激活函数和任意允许跳跃连接的网络，若第一隐藏层宽度 $n_1 < d$，则权重矩阵 $W_1$ 必有非零核向量，网络在核方向上恒定，无法逼近中心对称函数 $f_0(x) = \zeta \|x - x_0\|_\infty^\alpha$（Proposition 3.2）；其次，若网络只有单隐藏层（$L=1$）且激活函数 $\phi \in L^1_{\text{loc}}(\mathbb{R})$，对每个神经元权重向量取一个正交方向求分布方向导数，复合成高阶微分算子 $L_v$ 后必将整个网络湮灭为 $0$，却无法湮灭实解析测试函数 $h(x) = \exp(\|x\|_2^2)$，从而导出一致正误差下界（Proposition 3.3）。二者联立即排除所有 $|n| \le d$ 的结构，确立 $\nu_d = d+1$（$d \ge 2$）。此外，附录 E 还澄清了不连续性的本质：对 $d=2$，任何 $3$ 神经元连续激活无跳连网络都无法一致逼近 $f_c(x) = \|x-x_0\|_2 + \frac{1}{10}(y_1^3+2y_2^3)$（Proposition E.1）；但若把误差放宽为 $L^p$（$0 < p < \infty$），将 $\varrho$ 在负半轴的跳跃点替换为几何衰减宽度的线性斜坡即可得到连续激活 $\varrho_c$，在 $(d,1)$ 架构下同样达到任意精度并保持相同比特复杂度（Theorem E.3）。附录 F 还把下界与构造推广到 $d_{\text{out}}$ 维向量输出，证明无跳连最优神经元数为 $\nu_{d,d_{\text{out}}} = d + d_{\text{out}}$。

### 一个完整示例
以二维单位正方形 $d=2$、网格细度 $M=3$ 为例（论文 Figure 1 与 Table 5）：第一层 $2$ 个神经元将输入 $(x_1, x_2)$ 映射为整数坐标 $m_1, m_2 \in \{0,1,2,3\}$，第二层按 $4$ 进制加权得到 $K = (3+1)^2 = 16$ 个单元格地址 $\ell \in \{0,\dots,15\}$。若某点落在 $Q_{14}$（$4$ 进制表示为 $(32)_4$，对应 $m_1=2, m_2=3$），在生成树差分构造 $\Phi^{\tilde{\varrho}}_{f,\varepsilon}$ 中，每次把最低非零 $4$ 进制位减 $1$，从 $(32)_4$ 走向根节点 $(0)_4$ 的路径为 $(32)_4 \to (31)_4 \to (30)_4 \to (20)_4 \to (10)_4 \to (0)_4$，非零地址集合 $A(14) = \{14, 13, 12, 8, 4\}$。第二层单神经元只需从单个整数 $\tilde{N}_f$ 中取出这 $5$ 个位置对应的 $5$ 进制数字，各减 $2$ 后相加即得 $q_{14} - q_0$，加上输出层偏置 $-R + \delta q_0$ 便精确还原 $\hat{f}_{14}$。

## 实验关键数据

### 主实验
论文在理论上给出与既有固定规模通用逼近器的全面对比（Table 1），并在 Section 6 与 Appendix F–H 中使用 Python `Fraction` 与 `gmpy2` 任意精度整数（`mpz`）进行了精确算术数值验证，涵盖 $4$ 个二维函数 $f_1,\dots,f_4$（包括非光滑的 $1/2$-Hölder 函数 $f_2$ 与带 3 级 Koch 雪花边界距离的 $f_4$）、$2$ 个三维函数 $f_5, f_6$（各在 3,004 或 3,008 个精确测试点上测最大误差），以及 2D 向量场 $f_7$。

| 文献 / 构造 | 隐藏神经元数 | 深度 | 激活函数 | 参数量 | 参数形式 | $H^\alpha_{\lambda,R}$ 比特复杂度 |
|---|---|---|---|---|---|---|
| Maiorov & Pinkus (1999) | $O(d^2)$ | 2 | 解析 S 型 | $O(d^2)$ | 存在性 | — |
| Yarotsky (2021) | $d+2$ (skip) | 3 | 双初等：取整 + 解析 | $2d+5$ | 存在性 | — |
| Zhang et al. (2022) | $\le 396d(2d+1)$ | 11 | $C^0$ EUAF (初等) | $O(d^2)$ | 存在性 | — |
| Li et al. (2026) ($L^p$) | $3d+13$ | 6 | Lipschitz DTA (初等) | $\le 8d+27$ | 闭式 | — |
| **本文 $\Phi^{\varrho}_{f,\varepsilon}$ (Thm 3.1)** | **$d+1$ (最优)** | 2 | 显式分段常数 $\varrho$ | $3d+3$ | **闭式有理** | $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ |
| **本文 $\Phi^{\tilde{\varrho}}_{f,\varepsilon}$ (Thm 3.1)** | **$d+1$ (最优)** | 2 | 显式分段常数 $\tilde{\varrho}$ | $3d+3$ | **闭式有理** | **$\Theta(\varepsilon^{-d/\alpha})$ (最优)** |
| **本文 $\Phi^{\sigma}_{f,\varepsilon}$ (Thm 4.1)** | $d+3$ | 3 | 单初等取整-指数 $\sigma$ | $2d+8$ | **闭式有理** | $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ |
| **本文 $\Phi^{\sigma,\text{skip}}_{f,\varepsilon}$ (Thm 4.1)** | $d+2$ (skip) | 3 | 单初等取整-指数 $\sigma$ | $2d+6$ | **闭式有理** | $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ |
| **本文 $\Phi^{\varrho_c}_{f,\varepsilon,p}$ ($L^p$, Thm E.3)** | $d+1$ | 2 | 显式连续 $\varrho_c$ | $3d+3$ | **闭式有理** | $\Theta(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ |

下表摘录 Table 6 与 Table 2 中各测试函数在最细精度下的精确算术验证数据（涵盖网格数 $K$、三种核心整数的比特长度以及实测最大误差，所有误差均严格小于目标 $\varepsilon$）：

| 函数 (维度 $d$, $\alpha$) | 精度 $\varepsilon$ | 网格数 $K$ | $\operatorname{bit}(A_f)$ | $\operatorname{bit}(N_f)$ | $\operatorname{bit}(\tilde{N}_f)$ | 实测 $E_\varrho / E_{\tilde{\varrho}} / E_\sigma$ | 实测 $E_{\sigma,\text{skip}}$ |
|---|---|---|---|---|---|---|---|
| $f_1$ ($d=2, \alpha=1$) | $2^{-7}$ ($0.00781$) | 649,636 | 6,496,358 | 12,544,008 | **1,508,426** | 0.0056 | 0.0045 |
| $f_2$ ($d=2, \alpha=1/2$) | $2^{-3}$ ($0.125$) | 616,225 | 4,313,574 | 11,851,923 | **1,430,848** | 0.0911 | 0.0734 |
| $f_3$ ($d=2, \alpha=1$) | $2^{-5}$ ($0.03125$) | 1,481,089 | 11,848,711 | 30,359,706 | **3,439,002** | 0.0301 | 0.0276 |
| $f_4$ ($d=2, \alpha=1$, Koch) | $2^{-5}$ ($0.03125$) | 1,375,929 | 11,007,430 | 28,057,917 | **3,194,828** | 0.0268 | 0.0209 |
| $f_5$ ($d=3, \alpha=1$) | $2^{-4}$ ($0.0625$) | 2,000,376 | 14,002,630 | 41,871,557 | **4,644,749** | 0.0476 | 0.0412 |
| $f_6$ ($d=3, \alpha=1$) | $2^{-4}$ ($0.0625$) | 704,969 | 4,934,781 | 13,695,580 | **1,636,906** | 0.0517 | 0.0453 |
| $f_7$ ($d=2, d_{\text{out}}=2$) | $2^{-6}$ ($0.01563$) | 324,900 | 6,497,998 | 11,897,622 | **1,508,824** | 0.0081 | 0.0066 |

### 消融实验
作为纯理论与精确算术验证论文，本文没有传统深度学习模块的消融实验，但在 Appendix G（Table 3 与 Table 4）中系统对比了四种构造的理论比特运算量与单线程实测构造/推理耗时（AMD Ryzen Threadripper PRO 5975WX，单核 Python + `gmpy2`，评估取 32 个随机二进点中位数）：

| 构造 | 理论构造复杂度 | 理论单点评估复杂度 | $f_1$ ($\varepsilon=2^{-7}$) 构造 / 评估 | $f_5$ ($\varepsilon=2^{-4}$) 构造 / 评估 | 核心瓶颈说明 |
|---|---|---|---|---|---|
| $\Phi^{\varrho}_{f,\varepsilon}$ | $O(\varepsilon^{-2d/\alpha}\log^2(1/\varepsilon))$ | $O(\varepsilon^{-d/\alpha}\log^2(1/\varepsilon))$ | 14,442 s / 56 ms | 198,147 s / 242 ms | >88% 构造耗时用于无闭式和 $S_n$ |
| $\Phi^{\tilde{\varrho}}_{f,\varepsilon}$ | $O(\varepsilon^{-d/\alpha}\log^2(1/\varepsilon))$ | $O(\varepsilon^{-d/\alpha}\log^2(1/\varepsilon))$ | 34 ms / 23 ms | 155 ms / 98 ms | $5$ 进制转换与沿树路径求数字 |
| $\Phi^{\sigma}_{f,\varepsilon}$ | $O(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ | $O(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ | 19 ms / **0.10 ms** | 45 ms / **0.19 ms** | 二进基 $B$ 支持纯位移评估 |
| $\Phi^{\sigma,\text{skip}}_{f,\varepsilon}$ | $O(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ | $O(\varepsilon^{-d/\alpha}\log(1/\varepsilon))$ | 19 ms / **0.15 ms** | 45 ms / **0.36 ms** | 共享 $A_f$ 构造，位移评估且误差更小 |

### 关键发现
- **比特复杂度渐近常数高度吻合理论**：在全部 28 组标量实验和 6 组向量实验中，随着 $\varepsilon$ 减小，归一化比率 $\operatorname{bit}(A_f)/(K\log_2 B)$、$\operatorname{bit}(N_f)/(n\log_2(n+1))$ 与 $\operatorname{bit}(\tilde{N}_f)/(K\log_2 5)$ 全部迅速收敛到 $1.0000$，印证了 Theorem 5.1 的紧致性。
- **生成树差分压缩带来数量级存储收益**：在最细精度 $f_5$（$K=2{,}000{,}376$）上，最优比特构造 $\Phi^{\tilde{\varrho}}_{f,\varepsilon}$ 仅需约 464 万比特，比数位提取版本 $\Phi^{\varrho}_{f,\varepsilon}$（4,187 万比特）压缩了约 9 倍，比初等激活版本（1,400 万比特）压缩了约 3 倍。
- **跳跃连接同时减少神经元数与实测误差**：由于 $q_\ell = \lfloor (f(x^{(\ell)})+R)/\delta \rfloor$ 总是向下截断（截断偏差非负），跳跃连接保留的非负小数部分 $\delta \eta_{r(x)} \in [0,\delta)$ 恰好在均值意义上对截断误差起补偿作用，使得 $E_{\sigma,\text{skip}}$ 在所有测试函数和精度上均稳定小于 $E_\varrho / E_{\tilde{\varrho}} / E_\sigma$。
- **初等激活在计算效率上压倒查表激活**：因为 $B$ 是 $2$ 的幂，$\Phi^{\sigma}_{f,\varepsilon}$ 的前向评估退化为对 $A_f$ 做二进制右移，即使在 $1.4\times 10^7$ 比特规模下也仅需 $0.19\text{ ms}$，而 $\Phi^{\varrho}_{f,\varepsilon}$ 因需反复求大整数除法且 $S_n$ 无闭式表达，构造时间高达数十小时。

## 亮点与洞察
- **彻底终结固定规模通用逼近器的最小神经元数问题**：不仅给出了无跳跃连接的 $(d,1)$ 显式闭式构造，而且用「首层秩障碍 + 单层分布方向导数湮灭」给出了适用于任意局部可积激活函数的精确下界 $\nu_d = d+1$，并将早期文献中“多个第一层只数一次”的非标准计数澄清干净。
- **把「记忆诅咒」定量化并打通信息论最优界**：通过定义有理网络参数的比特复杂度并与 Kolmogorov–Tikhomirov $\varepsilon$-熵对接，证明 $\Omega(\varepsilon^{-d/\alpha})$ 比特是任何固定规模通用逼近器都无法绕过的信息论铁律；同时借助生成树 $5$ 进制相邻差分编码，构造出首个在神经元数与比特复杂度上「双最优」的网络。
- **首个全闭式有理参数的单初等激活构造**：用一个极简的 piecewise 取整-指数激活 $\sigma$ 实现 $d+3$（跳连 $d+2$）神经元通用逼近，摆脱了以往超表达网络依赖无理环面绕线导致无法实际算参数的困境，使千万比特级网络的精确算术验证成为可能。
- **对连续性与 $L^p / L^\infty$ 差异的精细刻画**：明确指出 $d+1$ 神经元在 $L^\infty$ 下必须依赖不连续激活（至少 $d=2$ 时连续激活不行），但在 $L^p$ 下只需用几何衰减斜坡平滑负半轴即可用连续激活恢复 $(d,1)$ 最优架构。

## 局限与展望
- **纯表达能力理论，远离实际梯度训练**：作者明确指出，极小神经元数不意味着低存储或易训练。即便是最优比特构造，单个偏置整数在中等精度下也需要数百万比特，远超标准浮点算术（FP32/FP64）与梯度下降优化的处理范围，且 $\varrho, \tilde{\varrho}$ 属于不可微查表激活，无法用于实际任务训练。
- **对高阶光滑函数 $s > 1$ 不再比特最优**：如 Remark 5.3 所述，由于所有构造均采用单元内分段常数逼近而非局部 Taylor 多项式展开，对光滑度 $s > 1$ 的函数仍需至少 $\Omega(\varepsilon^{-d})$ 比特，未能匹配 $\Theta(\varepsilon^{-d/s})$ 的 $\varepsilon$-熵最优率。
- **尚未解决的开放问题**：作者在 Section 7 提出三个自然问题——能否用初等不连续激活达到 $d+1$ 神经元（或无跳连达到 $d+2$）；在要求激活函数连续且 $L^\infty$ 逼近时，精确最小神经元数是多少；以及能否为 $s > 1$ 光滑函数类构造出比特复杂度达 $\Theta(\varepsilon^{-d/s})$ 的固定规模网络。

## 相关工作与启发
- **vs Maiorov & Pinkus (1999) / Ismailov (2014) / Guliyev & Ismailov (2018)**：经典工作开启了固定规模通用逼近研究，使用解析或 $C^\infty$ S 型激活，但在标准前馈网络定义下需要 $O(d^2)$ 个隐藏神经元且参数仅存在性成立；本文把神经元数精确压至下界 $d+1$，并给出闭式有理参数。
- **vs Yarotsky (2021) & Zhang et al. (2022)**：二者推动了初等超表达激活函数（如 $\sin/\arcsin$、取整+解析、EUAF），其中 Yarotsky 带跳连和双激活达到 $d+2$ 神经元，但均依赖无理绕线存在性而无法闭式计算权重；本文用单一初等激活 $\sigma$ 实现带跳连 $d+2$、无跳连 $d+3$ 且全参数闭式可算，同时把 Zhang 等提出的“记忆诅咒”严格量化为比特复杂度下界。
- **vs Li et al. (2026)**：近期同期工作在 $L^p$ 范数下用 Lipschitz 连续激活 DTA 给出了 $3d+13$ 神经元的闭式构造，并从参数幅值 $\log T \ge c \varepsilon^{-d/\alpha}$ 刻画存储代价；本文证明参数幅值论证仅适用于连续激活，而比特复杂度下界适用于任意（含不连续）激活，且在更强的 $L^\infty$ 范数下将神经元数进一步压至最优 $d+1$。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 彻底解决固定规模前馈网络通用逼近的精确最小神经元数问题（$\nu_d = d+1$），并首次给出神经元数与比特复杂度双最优的闭式构造。
- 实验充分度: ⭐⭐⭐⭐☆ 作为纯逼近理论论文，在 2D/3D 标量与向量测试函数上完成了高达 $4.1\times 10^7$ 比特的精确算术数值验证与耗时剖析，严谨扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 记号清晰、定理组织严密，对早期文献的非标准神经元计数、连续性障碍及比特复杂度边界交代得非常透明。
- 价值: ⭐⭐⭐⭐⭐ 补齐了神经网络表达能力理论中“极小宽度/神经元数”与“信息论编码代价”之间的核心拼图，为超表达激活函数研究提供了清晰基准。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Optimal VC Dimension of Contrastive Learning With Margin](optimal_vc_dimension_of_contrastive_learning_with_margin.md)
- [\[ICLR 2026\] The Effect of Attention Head Count on Transformer Approximation](../../ICLR2026/learning_theory/the_effect_of_attention_head_count_on_transformer_approximation.md)
- [\[ICLR 2027\] Bandits with Multiple Optimal Arms: Minimax Regret and Non-Adaptivity](bandits_with_multiple_optimal_arms_minimax_regret_and_non-adaptivity.md)
- [\[ICLR 2027\] Bellman-Centric Learning: Near-Optimal Regret for Linear Bandits with Memory](bellman-centric_learning_near-optimal_regret_for_linear_bandits_with_memory.md)
- [\[ICLR 2027\] Uniform Discrete Diffusion Models Are Minimax Optimal for Estimating Distributions with Small Effective Support Size](uniform_discrete_diffusion_models_are_minimax_optimal_for_estimating_distributio.md)

</div>

<!-- RELATED:END -->
