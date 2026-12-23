---
title: >-
  [论文解读] Muon is Not That Special: Random or Inverted Spectra Work Just as Well
description: >-
  [ICLR 2027][优化/理论][谱优化器] 本文通过提出 Schatten 拟范数优化器 Freon 与混沌随机谱优化器 Kaon，证伪了 Muon 依赖精确非欧几何与线性最小化预言机（LMO）的传统解释，揭示真正主导谱优化器性能的是局部批梯度对齐度、方向下降潜能与步长稳定性之间的权衡。 近年来…
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "谱优化器"
  - "Muon"
  - "非欧几里得优化"
  - "线性最小化预言机"
  - "Schatten 拟范数"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Muon is Not That Special: Random or Inverted Spectra Work Just as Well

**会议**: ICLR 2027  
**arXiv**: [2605.11181](https://arxiv.org/abs/2605.11181)  
**OpenReview**: [https://openreview.net/forum?id=708MZ9pBGw](https://openreview.net/forum?id=708MZ9pBGw)  
**领域**: 优化/理论  
**关键词**: 谱优化器, Muon, 非欧几里得优化, 线性最小化预言机, Schatten 拟范数  
**网页版**: [https://papernotes.org/ICLR2027/optimization/muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well/](https://papernotes.org/ICLR2027/optimization/muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well/)  

## 一句话总结
本文通过提出 Schatten 拟范数优化器 Freon 与混沌随机谱优化器 Kaon，证伪了 Muon 依赖精确非欧几何与线性最小化预言机（LMO）的传统解释，揭示真正主导谱优化器性能的是局部批梯度对齐度、方向下降潜能与步长稳定性之间的权衡。

## 研究背景与动机
近年来，以 Shampoo 和 Muon 为代表的矩阵谱优化器在大规模语言模型预训练中表现突出，重新点燃了学界对非欧几里得最速下降方法的研究热潮。主流理论普遍从线性最小化预言机（Linear Minimization Oracle, LMO）和严格几何预处理的视角来解释 Muon 的成功，认为其通过将梯度矩阵的奇异值谱完全白化（全部映射为 $1$），精确贴合了谱范数约束下的目标几何结构，从而在重尾分布或病态曲率下获得更优的下降方向。

然而，近期的基准评测开始暴露出这套几何叙事的裂痕：在充分调参后谱优化器的优势会明显收窄，且对批大小高度敏感；同时，各向同性曲率分析表明最优更新只需保持奇异值序关系，而无需像 Muon 那样强制完全白化。由此产生了一个根本疑问：Muon 在深度学习中的优势究竟源于对某种特定几何结构的精确逼近，还是 LMO 理论掩盖了更底层的优化驱动因素？

本文系统性地逐步放松谱优化器的几何约束，从截断大奇异值（TruncatedSGD）、跨越范数边界进入拟范数反转谱区（Freon），一直推进到彻底抛弃几何结构、用混沌随机噪声替换奇异值（Kaon），并在统一框架下解剖局部二阶泰勒展开。**核心 idea：精确的目标谱几何并非 Muon 成功的关键——即便采用违反 LMO 理论的拟范数反转谱或完全随机的混沌谱也能取得与 Muon 持平的性能，真正决定优化效果的是批梯度对齐度 $\gamma_k$、局部方向下降潜能 $\Phi_k$ 以及由谱归一化带来的近常数最优步长稳定性。**

## 方法详解

### 整体框架
本文以「预处理谱下降（Preconditioned Spectral Descent）」统一描述基于梯度奇异值分解 $G_k = U_k \operatorname{diag}(\sigma_k) V_k^\top$ 的矩阵更新族 $D_k = U_k \operatorname{diag}(p_k(\sigma_k)) V_k^\top$，并沿三条递进路线展开方法构造与理论剖析。首先通过 TruncatedSGD 检验抑制头部奇异值的作用，并从理论上界定 LMO 框架的边界；其次构造覆盖 Schatten 范数与拟范数区间的 Freon 优化器，以及基于耦合 QDWH-Cholesky 的有理迭代算法以稳定计算 $(GG^\top)^{-c}G$；接着构造用三阶混沌逻辑映射随机打乱奇异值的 Kaon 优化器，直接证伪「精确目标几何必要论」；最后抛开全局 LMO 界，利用局部泰勒展开将单步损失下降精确分解为批梯度对齐度 $\gamma_k$ 与方向下降潜能 $\Phi_k$，在随机特征回归（RF）模型和 GPT-2 训练中揭示谱优化器真正的作用机制。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["随机批梯度矩阵 G_k"] --> B["预处理谱下降与 TruncatedSGD<br/>统一谱映射并剥离头部奇异值"]
    B -->|探索广义谱幂次| C["Freon 拟范数更新与耦合 QDWH<br/>均值范数锚定与有理迭代"]
    B -->|彻底抛弃目标几何| D["Kaon 混沌随机谱重塑<br/>三阶混沌映射生成随机谱"]
    C --> E["局部下降分解与步长分析<br/>权衡对齐度 γ_k 与下降潜能 Φ_k"]
    D --> E
    E --> F["稳定步长下的参数更新"]
```

### 关键设计

**1. 预处理谱下降与 TruncatedSGD：界定 LMO 理论的根本局限**

针对主流理论将所有有效谱优化器归因于单位不变范数 LMO 的局限，本文定义了更一般的预处理谱下降形式 $X_{k+1} = X_k - \alpha_k \langle G_k, D_k \rangle D_k$，其中 $D_k = U_k \operatorname{diag}(p_k(\sigma_k)) V_k^\top$。定理 2.1 证明：任何单位不变范数下的正则化最速下降都属于预处理谱下降，但反之成立的必要条件是映射 $p_k$ 必须保持奇异值 $\sigma_k$ 的单调非递减序。这意味着 LMO 框架天生无法削弱或反转批梯度中「有害」的大奇异值方向。为验证这一机制，作者先设计教学型基线 TruncatedSGD，直接将梯度最大的前 $p\%$ 奇异值置零并按 2-范数重新缩放；同时定理 2.3 证明，只要 $p_k$ 满足充分下降与有界条件，无需来自任何 LMO 也能保证 $\mathcal{O}(1/K)$ 级别的梯度范数收敛。

**2. Freon 拟范数更新与耦合 QDWH：跨越范数边界并稳定求解分数矩阵幂**

为了在 SGD（$c=0$）与 Muon（$c=1/2$）之间平滑插值并进一步外推到反转谱区，本文从 Schatten $p$-范数最速下降出发，推导出以对偶指数 $q$（满足 $1/p + 1/q = 1$，记 $c = 1 - q/2$）参数化的 Freon 更新方向：

$$D = (G_n G_n^\top)^{-c} G_n, \qquad G_n = \frac{G}{\|G\|_q}$$

当 $c > 1/2$（对应 $p \in (0,1), q < 0$）时，Schatten 泛函退化为违反三角不等式的拟范数，此时更新会将小奇异值放大、大奇异值压低（反转谱），严格超出任何单位不变范数 LMO 的表达范围。为使不同 $p$ 下学习率可直接迁移，作者引入均值 Schatten 范数 $\| \cdot \|_{p,\mathrm{mean}} = r^{-1/p}\|\cdot\|_p$ 将更新球统一锚定在谱范数球内；这一归一化还使 $p \to 0$（即 $c=1$ 的伪逆极限）具有良好定义，定理 2.6 证明该极限更新在神经网络逐层缩放与正交对称变换下保持严格等变，从而使整个优化轨迹对称不变。

在数值实现上，当 $c = a/b \neq 1/2$ 时，沿用 Polar Express 风格的多项式迭代会因显式构造病态矩阵和浮点误差累积而迅速发散。本文基于 Zolotarev 最佳有理逼近与 Remez 算法，将 QDWH（QR-based Dynamically Weighted Halley）推广至任意有理幂 $a/b$（称为 Hölder Express），定理 2.7 证明其误差具有双指数收敛率 $\|\mathcal{G} - O_T(G)\|_2 \le C |1 - l^b|^{(n+d+1)^T}$。实际工程中采用分块 QR 与 Cholesky 因子耦合迭代（Algorithm 4），先对增广梯度矩阵做薄 QR 初始化因子 $L$ 使 $LL^\top = GG^\top + \epsilon I$，每步通过分块矩阵 QR 隐式求逆 $(I + \gamma_t LL^\top)^{-1}$，彻底避免显式矩阵求逆与条件数平方导致的数值爆炸。

**3. Kaon 混沌随机谱重塑：用反例证伪精确谱几何的必要性**

在发现 Freon 在几乎所有 $c > 0$ 下表现相近后，作者提出一个更具挑衅性的假设：精确的目标奇异值分布本身可能毫无意义，真正起作用的只是打破原始梯度谱的极端偏斜。为此，本文构造了「荒谬优化器」Kaon：不再逼近任何范数的 LMO，而是将梯度的奇异值替换为近似均匀的随机噪声。为避免昂贵的 SVD，Kaon 将混沌伪随机数生成中的三阶广义逻辑斯蒂映射 $x_{t+1} = \lambda x_t (1 - x_t^2)^2$ 提升为矩阵迭代：

$$A_t = X_{t-1} X_{t-1}^\top, \qquad B_t = (I - A_t)^2, \qquad X_t = 4.1 \cdot B_t X_{t-1}$$

取 $\lambda = 4.1$ 使迭代深度进入混沌吸引子区间 $(0, 1.175)$，最终输出 $X_T / 1.175$。Kaon 与 Muon 的 Newton-Schulz 迭代具有完全相同的步数 $T$ 和主导计算开销 $T(4r^2 s + 2r^3)$ FLOPs，但完全不具备任何连贯几何目标。令人意外的是，定理 2.5 证明只要随机谱各分量独立同分布于正实轴，随机谱下降仍几乎必然保持 $\mathcal{O}(1/K)$ 收敛率，且在 NanoGPT 与 GPT-2 实验中紧密追平 Muon。

**4. 局部下降分解与步长分析：用 $\gamma_k$ 和 $\Phi_k$ 解释真实优化机制**

抛弃全局 LMO 理论后，本文对任意平滑目标函数上的更新 $\Delta_k = \langle \widetilde{G}_k, D_k \rangle D_k$ 做精确二阶泰勒展开，直接分离出决定单步损失变化 $f(X_{k+1}) - f(X_k) = -\Phi_k (\gamma_k - \tfrac{1}{2}\alpha_k \lambda_k)(\alpha_k \lambda_k)$ 的两个核心局部量：

$$\gamma_k := \frac{\langle G_k, D_k \rangle}{\langle \widetilde{G}_k, D_k \rangle}, \qquad \Phi_k := \frac{\langle \widetilde{G}_k, D_k \rangle^2}{\langle D_k, \nabla^2 f(Z_k)[D_k] \rangle}$$

其中 $\gamma_k$ 为批梯度对齐度（衡量更新方向上全量梯度与随机批梯度的一致性），$\Phi_k$ 为局部方向下降潜能（衡量该方向在局部曲率 $\lambda_k = \langle D_k, \nabla^2 f(Z_k)[D_k]\rangle$ 下能支撑的有效下降幅度）。在最优步长 $\alpha_k^* = \gamma_k / \lambda_k$ 处，单步最优下降为 $-\frac{1}{2}\Phi_k \gamma_k^2$。作者在随机特征回归（RF）模型的比例渐近极限（$n/b \to \delta$）下利用随机矩阵理论证明：当使用精确线搜索时，标准 GD 的单步下降反而优于或等于 Muon（Proposition 3.2、Theorem 3.3），但最优 GD 的步长剧烈震荡、在实践中无法实现；而 Muon 由于更新方向是极因子，曲率项 $\|DA\|_F^2$ 在训练全程几乎保持恒定，使得固定学习率即可持续贴近最优步长。而在真实 GPT-2 景观中，改变下降方向（如增大 $c$ 至 $2/3$ 或 $3/4$）虽然会主动牺牲一部分对齐度 $\gamma_k$，却能大幅放大方向下降潜能 $\Phi_k$ 并瞄准信噪比最高的中间奇异值段，从而主导整体损失下降。

### 损失函数 / 训练策略
本文不改动标准语言建模交叉熵损失或随机特征均方误差目标，核心策略聚焦于谱映射的数值稳定化与超参数缩放。对于 Freon 的有理迭代，作者针对有效分母次数 $b$ 拟合了无需额外调参的闭式超参律：缓冲因子 $\delta(b) = (1.84 \times 10^{-8})^{1/b}$（保证分母系数 $\max_t \gamma_t \le 10^5$）与下界 $l(b) = (10^{-11})^{2/b}$（保证 5 步内收敛）。在 NanoGPT 实验中，每个优化器在 8 张 NVIDIA H100 80GB GPU 上通过 16 组 $(\eta_{\mathrm{matrix}}, \eta_{\mathrm{base}})$ 网格搜索选优，随后按 $\rho \in \{0.03, 0.1, 0.3, 1, 3, 10, 30, 100\}$ 联合缩放学习率并在 3 个随机种子（42、43、44）上评估鲁棒性；Muon、Kaon 和 Freon 均采用 5 步矩阵迭代。在 WikiText-2（118M tokens）上的 GPT-2（124M 参数，12 层 12 头，维度 768）实验中，统一使用上下文长度 512、批大小 8、梯度裁剪 1.0、5% 预热加恒定后线性衰减调度；SGD/TruncatedSGD 动量为 0.9，Muon/Kaon/Freon 动量为 0.95。

## 实验关键数据

### 主实验
论文的主验证覆盖大规模 NanoGPT 预训练（8×H100，3 种子，图 2–3）和 WikiText-2 GPT-2 124M 全家族学习率扫描（图 4）。由于原文主验证损失以误差带曲线呈现而未列出精确小数表，下表汇总了 Table A.1 报告的最优超参数配置及图 2–4 的核心对比结论：

| 优化器 | 谱映射类型 | 矩阵迭代步数 | NanoGPT 最优 $(\eta_{\mathrm{matrix}}, \eta_{\mathrm{base}})$ | NanoGPT / GPT-2 验证损失表现（图 2–4） |
|--------|------------|--------------|-----------------------------------------------------------|------------------------------------------|
| SGD | $p(\sigma) = \sigma / \|\sigma\|_2$ | — | —（WikiText-2 扫描） | 基线最弱，受头部大奇异值不稳定性制约 |
| TruncatedSGD | 置零前 $p\%$ 大奇异值 | SVD | —（WikiText-2 扫描，0.1%–10%） | 显著优于 SGD，但仍明显落后于 Muon |
| Muon | 极因子白化（$c=1/2$） | 5 步 NS | $(2\times 10^{-2},\; 2\times 10^{-2})$ | 强基线，对学习率缩放具有较宽稳定区间 |
| Kaon | 混沌随机谱（$\lambda=4.1$） | 5 步混沌 | $(2\times 10^{-2},\; 8\times 10^{-3})$ | 与 Muon 几乎完全重合，验证曲线与敏感度均持平 |
| Freon ($c=2/3$) | Schatten 拟范数反转谱 | 5 步 QDWH | $(2\times 10^{-2},\; 2\times 10^{-2})$ | 位于严格拟范数区，在 NanoGPT 与 GPT-2 上均匹配或略优于 Muon |
| Freon ($c=3/4$) | Schatten 拟范数反转谱 | 5 步 QDWH | $(2\times 10^{-2},\; 8\times 10^{-3})$ | 同样位于严格拟范数区，紧密匹配 Muon 表现 |

### 消融实验
作者围绕「为何谱形状不重要而步长与 $\Phi_k/\gamma_k$ 权衡重要」设计了跨机制消融与诊断实验（图 4、5、6、H.1、I.1–I.11）：

| 实验维度 | 配置 / 变量 | 关键设置与定量参数 | 核心现象与结论 |
|----------|-------------|--------------------|----------------|
| 头部奇异值截断 | TruncatedSGD 截断比例 | 扫描 $0, 0.1, 0.5, 1, 2, 5, 10\%$ | 抑制大奇异值对稳定训练必要，但无法弥合与 Muon 的差距 |
| Freon 指数扫描 | $c = a/b$ 连续外推 | 扫描 $\{0, 1/4, 1/3, 1/2, 2/3, 3/4, 1\}$ | 几乎所有 $c>0$ 表现接近；GPT-2 最优 $c$ 集中落在拟范数区 $[1/2, 1]$ |
| 随机特征（ReLU） | 激活矩阵 $A \in \mathbb{R}^{100\times 400}$ | $\mathrm{st}(A)\approx 3.06, \|A\|_{\mathrm{op}}\approx 80.87$, 1000 步 | 精确线搜索下 Optimal GD 优于 SpecGD，但步长剧烈震荡；SpecGD 最优步长恒定 |
| 随机特征（SwiGLU） | 激活矩阵 $A \in \mathbb{R}^{100\times 400}$ | $\mathrm{st}(A)\approx 29.96, \|A\|_{\mathrm{op}}\approx 22.15$, 400 步 | 更高稳定秩使最优 $c$ 偏向 GD；幂律缩放法则 $c^\star = \beta/(2\alpha)$ 优于贪心选 $c$ |
| 单批 vs 全验证集景观 | GPT-2 48 个权重矩阵 | 12 层 × 4 矩阵，评估 GGN 与真实前向 $\Delta f$ | 单批局部最优恒偏向 $c=1$，但全验证集最优 $c$ 随批次剧烈波动，无法用单一几何概括 |

### 关键发现
- **抑制大奇异值只是必要而非充分条件**：TruncatedSGD 切除前 $1\%$–$10\%$ 奇异值后即可显著改善 SGD，说明大奇异值引发的不稳定确实是痛点，但它仍远不及 Muon、Kaon 与 Freon，证明单纯把大奇异值当噪声裁剪的解释不够充分。
- **最优谱指数落在 LMO 之外且高度动态**：在 GPT-2 全验证集前向网格搜索中（图 6、I.7），各层的近最优 $c$ 普遍落在 $c \in [1/2, 1]$ 的拟范数反转区，但不同训练步、不同批次间剧烈漂移，直接否定了「存在某个全局最优范数几何」的假设。
- **高信噪比藏在奇异值谱中段**：追踪 GPT-2 48 个权重矩阵的 $\Phi_k$ 和 $\gamma_k$ 发现，全量梯度与批梯度在中间奇异值段一致性最高，而非最大（$c=0$）或最小（$c=1$）端；Freon（如 $c \approx 3/4$）通过主动牺牲部分 $\gamma_k$ 换取 $\Phi_k$ 的成倍放大，这正是其超越 SGD 的根源。
- **贪心逐帧自适应 $c$ 反而损害长期收敛**：在 RF 实验中，每步贪心搜索最大化单步下降的 Optimal C [Greedy] 前期下降最快，但长期动态反而不如基于幂律衰减 $\sigma_i \propto i^{-\alpha}, k_i \propto i^{-\beta}$ 推导的固定缩放法则 $c^\star = \beta/(2\alpha)$。

## 亮点与洞察
- **用「荒谬反例」Kaon 做科学证伪**：与其在各种近似几何上微调，作者直接构造出把奇异值变成混沌随机数的 Kaon，并且保持与 Muon 相同的矩阵乘法 FLOPs 和 $\mathcal{O}(1/K)$ 理论收敛性。这种控制变量式的极端反例极具说服力，干净利落地剥离了「谱白化几何」的神秘光环。
- **耦合 QDWH-Cholesky（Hölder Express）数值突破**：把 Zolotarev 最佳有理逼近与分块 QR 推广到任意有理矩阵幂 $(GG^\top)^{-a/b}G$，解决了多项式迭代在 $a/b \neq 1/2$ 时因条件数平方发散的经典难题，具备双指数收敛率，可独立迁移到任意需要高效分数矩阵幂预处理的二阶或谱方法中。
- **以「步长稳定性」重构 Muon 的核心优势**：通过随机特征模型的精确线搜索对比，论文指出最优 GD 的单步潜力其实不输甚至胜过 Muon，只是其最优步长剧烈震荡无法落地；Muon 的真正魔力在于将最优步长拉平为近常数，这一视角可直接启发其他优化器设计——与其追求复杂的全局几何，不如优化局部曲率方差以稳定步长。

## 局限与展望
- **实验模态与理论假设受限**：作者坦承，实证部分仅覆盖随机特征模型与单一语言模型架构（GPT-2 / NanoGPT），尚不清楚 $\gamma_k$ 与 $\Phi_k$ 的动态权衡在视觉 Transformer、扩散模型或强化学习等模态下是否呈现相同规律；同时 RF 渐近理论严格依赖零均值激活假设，尚未涵盖 ReLU 等非零均值激活。
- **诊断强于预测，且动态选 $c$ 尚未成功**：当前的 $(\gamma_k, \Phi_k)$ 框架主要提供事后诊断视角，由于真实训练中最优指数 $c$ 在不同批次间波动剧烈，作者尝试的逐步自适应调度均未成功，且缺乏先验预测器来在线选优。
- **Freon 的工程收益与开销权衡**：耦合 QDWH-Cholesky 虽在数值上稳定，但涉及分块 QR 分解，单步墙钟时间明显高于纯矩阵乘法的 Newton-Schulz；鉴于 Muon、Kaon 与 Freon 最终性能高度接近，未来更值得探索低开销的步长自适应机制或面向高信噪比中段奇异值的轻量级谱整形。

## 相关工作与启发
- **vs Muon (Jordan et al., 2024) 与 Polar Express (Amsel et al., 2026)**：前人通过 Newton-Schulz 或最优多项式逼近极因子以精确实现谱范数 LMO；本文一方面将 Polar Express 推广为任意有理幂的 Hölder Express（Freon），另一方面用 Kaon 与拟范数实证表明精确逼近极因子本身并非性能决定因素。
- **vs 谱下降理论分析 (Davis & Drusvyatskiy, 2026; Su, 2025; Gonon et al., 2026)**：Davis & Drusvyatskiy 在确定性固定步长 LMO 设定下分析了谱下降优势；本文将其局部展开推广到随机梯度、可变步长和非 LMO 更新，揭示一旦引入精确线搜索，GD 与 Muon 的优劣会逆转，真正拉开差距的是固定步长下的稳定性。
- **vs 奇异值裁剪方法 (Jiang et al., 2026)**：同期工作认为批噪声集中在大奇异值端并提出近似固定阈值裁剪；本文的 TruncatedSGD 消融与 $\gamma_k/\Phi_k$ 追踪表明，仅抑制大奇异值并不足够，梯度方向本身与有效下降方向的错位以及中段奇异值的高信噪比才是更深层原因。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 用 Kaon 混沌随机谱与 Freon 拟范数反转谱从反面击穿主流 LMO 几何叙事，视角犀利且具颠覆性。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖随机特征理论验证、WikiText-2 全家族扫描、NanoGPT 8×H100 敏感度与逐层 GGN/真实景观诊断，但模型模态仅限 GPT-2 且正文缺少精确数值汇总表。
- 写作质量: ⭐⭐⭐⭐⭐ 问题意识极强，理论推导、数值算法与诊断实验层层递进，主线清晰紧凑。
- 价值: ⭐⭐⭐⭐⭐ 为整个非欧几里得与谱优化器研究方向提供了重要的纠偏坐标，将注意力从「设计更精致的范数几何」拉回到「步长稳定性与局部下降潜能」。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] To Use or not to Use Muon: How Simplicity Bias in Optimizers Matters](to_use_or_not_to_use_muon_how_simplicity_bias_in_optimizers_matters.md)
- [\[NeurIPS 2026\] Muon Does Not Converge on Convex Lipschitz Functions](../../NeurIPS2026/optimization/muon_does_not_converge_on_convex_lipschitz_functions.md)
- [\[ICLR 2027\] Spectra: Exact Component Transport for Test-Time Prior Adaptation in Simulation-Based Inference](spectra_exact_component_transport_for_test-time_prior_adaptation_in_simulation-b.md)
- [\[ICLR 2027\] From Switching to Dynamic Regret: A Simple Reduction via Unbiased Random Sequences](from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence.md)
- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)

</div>

<!-- RELATED:END -->
