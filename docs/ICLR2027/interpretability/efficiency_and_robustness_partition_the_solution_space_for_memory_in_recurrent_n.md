---
title: >-
  [论文解读] Efficiency and robustness partition the solution space for memory in recurrent networks
description: >-
  [ICLR 2027][可解释性][循环神经网络] 本文系统刻画了权重效率、活动效率与过程噪声鲁棒性如何共同划分循环神经网络（RNN）记忆解空间：权重效率偏向低秩持续吸引子动力学，活动效率驱动高秩非正规瞬态放大并诱发高方差模式与高因果影响模式的分离，而活动效率与噪声鲁棒性受类似不确定性关系的精确下界 $E_x E_q \ge \tau^2$ 制约，二者在适度权衡下可复现前运动皮层（ALM）的失配编码现象。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "循环神经网络"
  - "记忆机制"
  - "活动效率"
  - "噪声鲁棒性"
  - "非正规放大"
  - "失配编码"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/efficiency_and_robustness_partition_the_solution_space_for_memory_in_recurrent_n/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/efficiency_and_robustness_partition_the_solution_space_for_memory_in_recurrent_n/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Efficiency and robustness partition the solution space for memory in recurrent networks

**会议**: ICLR 2027  
**arXiv**: [2610.04697](https://arxiv.org/abs/2610.04697)  
**OpenReview**: [https://openreview.net/forum?id=M9cjZO1K9C](https://openreview.net/forum?id=M9cjZO1K9C)  
**领域**: 可解释性  
**关键词**: 循环神经网络, 记忆机制, 活动效率, 噪声鲁棒性, 非正规放大, 失配编码  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/efficiency_and_robustness_partition_the_solution_space_for_memory_in_recurrent_n/](https://papernotes.org/ICLR2027/interpretability/efficiency_and_robustness_partition_the_solution_space_for_memory_in_recurrent_n/)  

## 一句话总结
本文系统刻画了权重效率、活动效率与过程噪声鲁棒性如何共同划分循环神经网络（RNN）记忆解空间：权重效率偏向低秩持续吸引子动力学，活动效率驱动高秩非正规瞬态放大并诱发高方差模式与高因果影响模式的分离，而活动效率与噪声鲁棒性受类似不确定性关系的精确下界 $E_x E_q \ge \tau^2$ 制约，二者在适度权衡下可复现前运动皮层（ALM）的失配编码现象。

## 研究背景与动机
在计算神经科学中，任务训练的循环神经网络（RNN）常被用来探索实现特定认知功能的神经回路解空间。然而，一个核心问题悬而未决：当大量截然不同的回路都能完成同一任务时，生物大脑为何偏偏选择了其中某一种？标准梯度下降训练（以及常见的权重衰减正则化）隐式或显式地偏爱小权重范数解，通常会学出近似低秩的循环权重与低维持久动力学（例如线性吸引子或离散不动点）。这种低维视角虽然能拟合不少神经记录中的高方差主成分，却在面对近期前运动皮层（ALM）实验发现时捉襟见肘——在记忆引导运动任务中，真正对行为决策产生巨大因果扰动影响的，往往不是解释大部分活动方差的任务编码方向，而是低方差的残差方向（所谓「失配编码」，misaligned coding）。

规范性高效编码理论认为，生物回路必须在代谢能耗与噪声鲁棒性约束下运行。在静态前馈网络中，最小化表示活动范数、最小化权重范数与对抗加性噪声的鲁棒性通常是嵌套或协同的（如带噪训练等价于 Tikhonov 正则化）。但在循环网络中，同一权重矩阵在时间步上反复作用，时间维度上的非正规放大效应可能让「省权重」「省活动」与「抗噪声」彻底分道扬镳。此前缺乏一个可解析、可量化的框架，去厘清这三条生物学约束各自把 RNN 解空间推向何方。

本文选择了一个极简但保留记忆本质的延迟刺激回忆任务作为理论切入点，在解析可解的线性 RNN 中精确刻画三者之间的帕累托前沿与理论下界，再逐步推广至连续时间窗的非线性 RNN 和小鼠 ALM 神经数据模型。**核心 idea：将权重效率、活动效率与过程噪声鲁棒性作为三条正交的规范性坐标轴来剖析 RNN 记忆解空间，证明活动效率迫使网络放弃低秩吸引子而采用高秩非正规瞬态放大（自然产生方差与因果影响的失配），同时由伴随变量导出的守恒律决定了活动效率与噪声鲁棒性的根本对立，唯有将中等活动效率与噪声鲁棒性结合才能同时复现 ALM 的选择轨迹与残差因果翻转。**

## 方法详解

### 整体框架
本文构建了一套「解析极简模型 → 噪声不确定性权衡 → 非线性与生物数据验证」的三层研究框架。先在固定延迟 $\tau$ 的标量脉冲回忆任务上，把同时约束总活动能耗与权重范数的优化问题解析消元为仅关于循环权重矩阵 $\bm{W}$ 的无约束目标；接着通过 Arnoldi 基分析与微扰灵敏度刻画解的秩、动力学与因果失配，再引入过程噪声对应的伴随活动代价建立精确权衡界；最后将同一套三轴框架推广至连续读出窗的 $\tanh$ 非线性 RNN，以及以小鼠 ALM 条件平均选择投影为弱监督目标的生物物理启发网络。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["延迟刺激回忆任务<br/>脉冲输入与读出增益约束"] --> B["解析消元双代价目标<br/>权重效率与活动效率帕累托前沿"]
    B -->|大 lambda| C["低秩持续吸引子<br/>与梯度下降偏置对齐"]
    B -->|小 lambda| D["高秩非正规瞬态放大<br/>Arnoldi基揭示失配编码"]
    D --> E["伴随活动与噪声不确定性界<br/>活动效率与鲁棒性根本对立"]
    E --> F["非线性连续窗与ALM验证<br/>中等效率加噪声复现残差翻转"]
```

### 关键设计

**1. 解析消元双代价目标：把线性 RNN 记忆解空间压缩到权重与活动的单一权衡轴**

要弄清不同效率偏置到底选出什么样的回路，作者设计了极简标量刺激回忆任务：线性 RNN $\dot{\bm{x}} = -\bm{x} + \bm{W}\bm{x} + \bm{b}u(t)$ 在 $t=0$ 接收脉冲 $u(t)=z\delta(t)$，要求在延迟 $\tau$ 后满足单位读出增益 $g(\tau)=\bm{c}^\top e^{(-\bm{I}+\bm{W})\tau}\bm{b}=1$，且对其他时刻的输出不加约束。为消除缩放对称性（$\bm{c}\to\alpha\bm{c}, \bm{b}\to\alpha^{-1}\bm{b}$ 会让活动能耗趋近零），固定读出向量单位范数 $\|\bm{c}\|=1$。在此约束下，网络同时最小化无限时域总活动能耗与权重 Frobenius/L2 范数，由标量 $\lambda$ 控制权重相对于活动的重要性。由于该问题对输入权重 $\bm{b}$ 是二次凸的，作者通过拉格朗日乘子解析积分掉最优输入权重 $\bm{b}^\star \propto (\bm{R}+\lambda\bm{I})^{-1}\bm{q}(\tau)$，得到仅依赖于循环权重 $\bm{W}$ 的简约目标：

$$\mathcal{L}(\bm{W}) = \lambda\|\bm{W}\|_F^2 + \frac{1}{\bm{q}(\tau)^\top (\bm{R}+\lambda\bm{I})^{-1}\bm{q}(\tau)}$$

其中有效动力学矩阵 $\bm{A}=-\bm{I}+\bm{W}$，可观性格拉姆矩阵 $\bm{R}=\int_0^\infty e^{\bm{A}^\top t}e^{\bm{A}t}dt$，伴随状态 $\bm{q}(\tau)=e^{\bm{A}^\top \tau}\bm{c}$。利用该式可直接解析两端极限：当 $\lambda\to\infty$（纯权重效率）时，全局最优解是与读出方向完全对齐的对称秩 1 矩阵 $\bm{W}=\alpha\bm{c}\bm{c}^\top$（当 $\tau\ge 1$ 时 $\alpha\to 1^-$，形成边缘稳定的线吸引子），与小初始化梯度下降的隐式偏置完全吻合；当 $\lambda\to 0$（纯活动效率）时，作者证明活动能耗存在严格下界 $\mathcal{L}_{\lambda\to 0}(\bm{W}) \ge \tau/N$，且可通过前馈放大链 $\bm{A}=-a\bm{I}+k\bm{\Gamma}$（取 $a=N/\tau$ 与大放大比 $\rho=k/a$）渐近达到 $\pi\tau/N$（此外非正规振荡构造同样可达 $\mathcal{O}(\tau/N)$），从而证明降低活动能耗必然推高循环权重的有效秩。在有限小 $\lambda$ 下，用长度为 $m$ 的链式 ansatz 平衡活动代价 $\sim \tau/m$ 与权重代价 $\sim \lambda m^3/\tau^2$，可推得最优链长满足幂律 $m^\star \sim \lambda^{-1/4}\tau^{3/4}$。

**2. 高秩非正规瞬态放大与失配编码诊断：用 Arnoldi 基与微扰灵敏度揭开低维活动表象**

单纯看神经活动的主成分参与率（participation ratio），极度追求活动效率的线性网络在 $\lambda$ 跨越数个数量级时活动有效维度依然保持在 $\mathcal{O}(1)$，看起来和低秩网络别无二致。为了穿透这层表象，作者围绕读出方向 $\bm{c}$ 生成 Krylov 空间 $[\bm{c}, \bm{W}^\top\bm{c}, \dots, (\bm{W}^\top)^{m-1}\bm{c}]$ 并做 Arnoldi 正交化，将循环权重与动态轨迹投影到这组有序正交基上。

在 Arnoldi 基下，低 $\lambda$ 网络显露出清晰的带反馈非正规放大链结构：刺激信息在延迟早期藏于幅值极小的上游模式中，随时间沿着正交模式接力并指数级放大，直到读出时刻 $\tau$ 才汇入读出模式爆发。因此读出方向独自吞掉了绝大部分解释方差，导致活动表面低维；但计算延迟期对各模式施加微扰 $\delta\bm{x}(t)=\epsilon\bm{v}_i$ 引起的输出灵敏度 $\partial_\epsilon y(\tau)|_{\epsilon=0}=\bm{v}_i^\top\bm{q}(\tau-t)$ 就会发现，早期真正具有最高因果影响力的恰恰是几乎不占方差的上游残差模式。这就为「高方差编码方向与高因果影响方向分离」提供了纯粹源于活动效率的机制解释。

**3. 伴随活动与噪声不确定性界：从时间反演守恒律证明活动效率与鲁棒性根本对立**

非正规瞬态放大在省电的同时，也会把延迟期注入的神经元内部过程噪声一路放大到读出端。作者在动力学中加入各向同性白噪声 $\bm{\eta}(t)$（协方差 $\sigma_\eta^2\bm{I}\delta(t-t')$），导出读出方差为 $\sigma_\eta^2\int_0^\tau \|\bm{q}(t)\|^2 dt$，并定义不依赖时域长度的「伴随活动」$E_q = \int_0^\infty \|\bm{q}(t)\|^2 dt$ 作为噪声敏感度指标。关键在于时间反演伴随变量 $\tilde{\bm{q}}(t)=\bm{q}(\tau-t)$ 与单位输入活动 $\tilde{\bm{x}}(t)=e^{\bm{A}t}\bm{b}$ 在整个延迟期 $[0,\tau]$ 上满足精确守恒律 $\tilde{\bm{q}}(t)^\top\tilde{\bm{x}}(t)=1$。对该守恒律在 $[0,\tau]$ 上应用 Cauchy-Schwarz 不等式，直接得到类似量子不确定性关系的普适权衡下界：

$$E_x E_q \ge \tau^2$$

这意味着任何压缩总活动能耗 $E_x$ 的记忆回路，都不可避免地要以伴随范数 $E_q$（即噪声敏感度）的膨胀为代价；在前馈放大链上，$E_q$ 甚至随链长 $N$ 呈指数发散。将伴随代价以权重 $\gamma$ 并入目标函数 $\min E_x + \lambda E_W + \gamma E_q$ 后，最优解紧贴下界 $E_x E_q \approx \tau^2$，在延迟期维持近似恒定的活动标度 $\|\bm{x}(t)\| \approx \gamma^{1/4}$。这样一来，与读出正交的隐藏模式不再被压至无穷小，活动的有效维度随之随 $\lambda$ 减小而真正增长并与权重秩同步。

**4. 非线性连续读出窗与 ALM 生物皮层验证：将三轴机制落地到真实神经动力学**

为检验上述结论是否依赖线性假设或单点读出，作者先后构建了两个非线性实验。其一是 $\tanh$ 激活的连续时间窗回忆网络（$N=80$，离散刺激 $z\in\{-1,+1\}$，输出在窗口 $[\tau,\tau+\xi]$ 内约束）：尽管非线性网络本可以用多个稳定不动点存记忆，但一旦 $\lambda$ 低于临界值，稳定不动点依然消失，网络转而依赖高秩权重编排的瞬态轨迹，且有效秩仍呈幂律增长、伴随范数与活动能耗仍近似成反比。其二是面向小鼠前运动皮层（ALM）延迟选择任务的生物约束网络（$N=128$，正值饱和发放率 $\phi_i(x)=\frac{r_i^{\max}}{2}(\tanh(x)+1)$，低维左右提示与 Go 提示先经固定随机水库滤波）。作者不监督单个神经元，只用 ALM 记录的一维条件平均选择投影作为弱监督目标（且仅监督到 Go 提示刚出现，留出响应期做留出预测），系统扫描 $\lambda$ 与过程噪声 $\sigma$，并用早期延迟微扰测试样本/选择/响应编码子空间及其正交残差主成分导致的选择翻转率（flip rate）。

### 损失函数 / 训练策略
- **线性 RNN 数值优化**：为保证求解 Lyapunov 方程 $\bm{A}^\top\bm{R}+\bm{R}\bm{A}=-\bm{I}$ 时的数值稳定，采用耗散哈密顿参数化 $\bm{A}=(\bm{J}-\bm{R}_0)\bm{Q}$（$\bm{J}$ 反对称，$\bm{R}_0,\bm{Q}\succ 0$）从构造上强制 Hurwitz 稳定；使用 JAX + L-BFGS-B 优化（$N=30$ 或 $50$）。
- **非线性 $\tanh$ RNN**：将硬约束转化为软惩罚 $\mathcal{L}=\alpha\mathcal{L}_{\text{task}}+\frac{1}{1+\lambda}E_\phi+\frac{\lambda}{1+\lambda}(\|\bm{W}\|_F^2+\|\bm{b}\|^2)$，取 $\alpha=10^3$、固定 $\bm{c}=\frac{1}{\sqrt{N}}\bm{1}$、$dt=0.05$，Adam（$lr=10^{-3}$）训练 $5\times 10^5$ 步。
- **ALM 模型**：同样采用归一化软惩罚目标（$\alpha=10^4$，不惩罚偏置 $\bm{b}^0$，固定 $\|\bm{c}\|=1$ 但方向可学），扫描 $\lambda\in\{0.1,0.3,1,3,10,30,100\}$ 与 $\sigma\in\{0,10^{-3},10^{-2}\}$（每组 20 个随机种子），Adam（$lr=2\times 10^{-3}$，余弦退火至 $0.05\times lr$）训练 8000 个 epoch。

## 实验关键数据

### 主实验
本文以解析理论与系统相图扫描为主，下表汇总了线性 RNN、非线性连续窗 RNN 与 ALM 生物模型在权重效率、活动效率与噪声鲁棒性三轴上的核心定量与结构规律：

| 实验体系 | 调控 regime（$\lambda$ 与噪声） | 循环权重有效秩与结构 | 动力学机制 | 噪声敏感度 / 因果失配表现 |
|---|---|---|---|---|
| 线性脉冲回忆（$N=30/50$） | $\lambda\to\infty$（高权重效率） | 秩 1 对称阵 $\bm{W}=\alpha\bm{c}\bm{c}^\top$（$\alpha\to 1^-$） | 边缘稳定线吸引子，持续活动 | 伴随范数有界，输入/读出/权重完全对齐 |
| 线性脉冲回忆（$N=30/50$） | $\lambda\to 0, \gamma=0$（极高活动效率） | 高秩非正规带反馈链，链长 $m^\star\sim\lambda^{-1/4}\tau^{3/4}$ | 仅在读出时刻 $\tau$ 瞬态爆发，下界 $E_x\ge \tau/N$ | 极度敏感（$E_x E_q\ge\tau^2$），活动参与率 $\mathcal{O}(1)$ 但低方差模式主导因果 |
| 线性脉冲回忆（$N=50$） | $\lambda\ll 1, \gamma=0.01$（加伴随惩罚） | 高秩非正规权重保持 | 延迟期维持恒定活动标度 $\|\bm{x}(t)\|\approx\gamma^{1/4}$ | 噪声放大被有效压制，活动有效维度随 $\lambda$ 减小而增长 |
| 非线性 $\tanh$ 连续窗（$N=80$） | 大 $\lambda$ vs 小 $\lambda$ | 有效秩随 $\lambda$ 减小近似呈幂律增长 | 大 $\lambda$ 为双稳定不动点；低于临界 $\lambda$ 转为编排瞬态轨迹 | 注入噪声 MSE 与伴随积分范数均随活动能耗降低而单调上升 |
| 小鼠 ALM 弱监督模型（$N=128$） | 中等 $\lambda$（如 $\lambda=1$）+ $\sigma=10^{-2}$ | 高秩且高非正规度（Henrici 偏离度升高） | 既拟合准备期斜坡，又在留出响应期自然衰减 | 捕获试次保持稳定选择，残差主成分微扰引发显著选择翻转 |

### 消融实验
在 ALM 任务中，作者通过二维网格扫描权重-活动比 $\lambda\in[0.1, 100]$ 与过程噪声 $\sigma\in\{0, 10^{-3}, 10^{-2}\}$ 检验了各规范性约束的独立作用：

| 配置（$\lambda$ 与 $\sigma$） | 留出响应期预测 | 延迟/取消 Go 提示的捕获试次 | 残差维度微扰翻转率 | 说明 |
|---|---|---|---|---|
| 极大 $\lambda$（如 $30\sim 100$，纯权重效率） | 差（输出饱和不衰减） | 易保持但轨迹失真 | 极低（几乎仅编码轴有效） | 落入低秩固定点解，无法复现失配编码 |
| 极小 $\lambda$（如 $0.1$，纯活动效率） | 差（响应期衰减过快） | 延迟延长后难以维持 | 高 | 过度压低活动导致鲁棒性与留出泛化崩塌 |
| 无过程噪声（$\sigma=0$） | 中等 | 无法在延长延迟内维持稳定选择 | 随 $\lambda$ 变化 | 证明噪声训练是复现捕获试次稳定性的必要条件 |
| 中等 $\lambda$（如 $\lambda=1$）+ $\sigma=10^{-2}$ | 最佳 | 整个延长延迟期保持稳定选择 | 残差主成分显著高于大 $\lambda$ | 唯一同时匹配时间轨迹与 ALM 残差因果翻转的区域 |

### 关键发现
- **活动效率是催生高秩非正规回路的直接驱动力**：即便在只需记住一个标量的极简任务上，只要活动代价权重上升（$\lambda$ 减小），无论是线性网络还是本可利用稳定不动点的非线性 $\tanh$ 网络，都会放弃低秩吸引子而转向高秩瞬态放大解，且有效秩随 $\lambda$ 减小呈幂律增长。
- **方差维度与功能维度可发生剧烈背离**：在无噪声惩罚的活动高效解中，尽管循环权重高秩，活动参与率仍停留在 $\mathcal{O}(1)$；直到通过 Arnoldi 基做微扰灵敏度分析才看到，高方差读出模式并非早期因果驱动源，真正决定读出的恰是幅值极小的上游残差模式。
- **循环网络打破了前馈网络的「效率-鲁棒协同」直觉**：在静态前馈网络里省权重、省活动与抗噪声彼此一致，但循环网络中的时间反演守恒律导出 $E_x E_q \ge \tau^2$，使活动效率与抗过程噪声成为硬性此消彼长的权衡。
- **ALM 的生物解位于帕累托内部而非极端边界**：仅靠一维选择投影弱监督加上「中等活动效率 + 过程噪声鲁棒性」，网络就能自发涌现出与真实小鼠 ALM 高度一致的留出响应衰减、捕获试次持续性以及低方差残差方向的高翻转率。

## 亮点与洞察
- **解析消元 + 耗散哈密顿优化的干净理论范式**：作者先将输入权重解析积掉得到只含 $\bm{W}$ 的闭式目标，再用耗散哈密顿参数化绕开 Lyapunov 求解的稳定性陷阱，让整个非线性非凸的 RNN 帕累托前沿既能做严格渐近证明（下界 $\tau/N$ 与 $\lambda\to\infty$ 的 Schur 归纳证明），又能高精度数值扫描。
- **用伴随守恒律导出「活动-噪声不确定性关系」**：借助 $\tilde{\bm{q}}(t)^\top\tilde{\bm{x}}(t)=1$ 与 Cauchy-Schwarz 一行推出 $E_x E_q \ge \tau^2$，直接点破了「为什么前馈网络中抗噪声等于省活动，而在循环网络里二者截然相反」的本质差异，是全篇最具「啊哈」感的理论洞察。
- **对神经数据降维分析的警示与方法论迁移**：论文提醒实验与计算神经科学研究者，活动 PCA 维度低（$\mathcal{O}(1)$）绝不代表底层回路低秩，仅靠解释方差筛选「任务相关子空间」可能漏掉因果权重最大的上游残差维度；文中将 Arnoldi 基与伴随微扰结合的诊断思路可直接迁移至其他工作记忆或序列生成 RNN 的机制可解释性分析。

## 局限与展望
- **任务复杂度仅限单变量回忆**：本文聚焦单一标量或二元左右选择的延迟回忆，尚未考察多刺激相关性、序列记忆或工作记忆容量受限时，跨时间表征干扰会如何改写权重、活动与噪声三者间的权衡。
- **代谢代价定义相对理想化**：文中用活动平方积分衡量活动能耗，而真实生物神经元受稳态调控（homeostasis）影响，能量代价可能更接近「偏离基线发放率」的偏差，而非绝对零基线范数。
- **缺乏生物可行的局部学习规则**：权重效率天然对应局部的权重衰减（weight decay），但如何不依赖全局反向传播（BPTT）或 L-BFGS-B、仅靠生物局部可塑性规则构造出活动高效所需的高秩非正规放大链，仍是未解的开放问题。
- **ALM 实验以定性/结构复现为主**：文中通过一维投影弱监督复现了残差翻转与留出预测的定性趋势，未给出与单神经元记录全集在多种神经对齐指标上的系统定量对比表，后续可结合更丰富的皮层多脑区记录做细粒度检验。

## 相关工作与启发
- **vs Braun et al. (2025) / Bishop (1995)（前馈网络的效率与鲁棒性）**：前馈线性网络中最小化表示范数嵌套在最小化权重范数之内，且加噪训练等价于权重/表示正则化；本文证明一旦进入循环动力学，时间步上的非正规放大彻底打破这种协同，使权重效率、活动效率与噪声鲁棒性三足鼎立。
- **vs Ganguli et al. (2008) / Goldman (2009)（非正规记忆链）**：经典工作提出了前馈链与非正规放大可实现无反馈记忆及高信噪比记忆容量；本文在统一的规范性优化目标下将其重新定位为活动效率极限（$\lambda\to 0$）的近似最优构造，并补齐了固定信号尺度下其伴随噪声代价随链长指数发散的另一面。
- **vs Pereira-Obilinovic et al. (2026) / Daie et al. (2023)（ALM 残差因果放大）**：前者通过对小鼠 ALM 单神经元记录密集拟合发现了低方差残差维度通过非正规放大驱动决策的现象；本文则从第一性原理给出规范性解释——无需单神经元监督，中等活动效率与过程噪声鲁棒性即可自然催生该现象。
- **vs Qian & Pehlevan (2025) / Bordelon et al. (2026)（RNN 解空间与简单性偏置）**：已有研究刻画了梯度下降对低秩解的简单性偏置或用多样性正则挖掘替代解；本文用三条具生物学意义的规范性坐标轴系统「划分」了整个解空间，明确指出标准任务训练仅覆盖了权重效率这一隅。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在统一解析框架下系统刻画 RNN 记忆解空间的权重、活动与噪声三轴权衡，并给出 $E_x E_q \ge \tau^2$ 不确定性界与 ALM 失配编码的规范性解释。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖线性解析与数值帕累托前沿、非线性连续窗 RNN 及小鼠 ALM 弱监督模型，不过主文图表以定性与相图展示为主，跨模型汇总定量表格较少。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、由浅入深，正文直觉清晰而附录证明（Schur 归纳、Laguerre 渐近、非正规振荡构造）极其扎实。
- 价值: ⭐⭐⭐⭐⭐ 深刻纠正了计算神经科学中「低活动方差即低秩回路」和「抗噪与高效协同」两大惯性认知，对理解生物循环回路与 RNN 机制可解释性均有长远启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks](multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks.md)
- [\[ICLR 2026\] Discovering Alternative Solutions Beyond the Simplicity Bias in Recurrent Neural Networks](../../ICLR2026/interpretability/discovering_alternative_solutions_beyond_the_simplicity_bias_in_recurrent_neural.md)
- [\[ICLR 2026\] Block Recurrent Dynamics in Vision Transformers](../../ICLR2026/interpretability/block_recurrent_dynamics_in_vision_transformers.md)
- [\[ICML 2025\] Towards Flexible Perception with Visual Memory](../../ICML2025/interpretability/towards_flexible_perception_with_visual_memory.md)
- [\[ICLR 2026\] Paradigm Shift of GNN Explainer from Label Space to Prototypical Representation Space](../../ICLR2026/interpretability/paradigm_shift_of_gnn_explainer_from_label_space_to_prototypical_representation_.md)

</div>

<!-- RELATED:END -->
