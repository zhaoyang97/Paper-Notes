---
title: >-
  [论文解读] Lower Bounds for Randomized Linear-Oracle Optimization over Strongly Convex Sets
description: >-
  [ICLR 2027][优化/理论][Frank-Wolfe] 本文在强凸集合上的一阶线性最小化预言机（LMO）优化模型中，为无约束随机化方法建立了 $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ 的分布下界、至少 $3/4$ 概率的高概率下界以及停时尾界，并补充揭示了精确线搜索 Frank-Wolfe 慢轨迹的局部指数级初值敏感性与渐近慢包络的零测度性质。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "Frank-Wolfe"
  - "线性最小化预言机"
  - "强凸集合"
  - "随机化下界"
  - "信息论复杂度"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Lower Bounds for Randomized Linear-Oracle Optimization over Strongly Convex Sets

**会议**: ICLR 2027  
**arXiv**: [2610.13590](https://arxiv.org/abs/2610.13590)  
**OpenReview**: [https://openreview.net/forum?id=X03jTvF5rH](https://openreview.net/forum?id=X03jTvF5rH)  
**领域**: 优化/理论  
**关键词**: Frank-Wolfe, 线性最小化预言机, 强凸集合, 随机化下界, 信息论复杂度  
**网页版**: [https://papernotes.org/ICLR2027/optimization/lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets/](https://papernotes.org/ICLR2027/optimization/lower_bounds_for_randomized_linear-oracle_optimization_over_strongly_convex_sets/)  

## 一句话总结
本文在强凸集合上的一阶线性最小化预言机（LMO）优化模型中，为无约束随机化方法建立了 $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ 的分布下界、至少 $3/4$ 概率的高概率下界以及停时尾界，并补充揭示了精确线搜索 Frank-Wolfe 慢轨迹的局部指数级初值敏感性与渐近慢包络的零测度性质。

## 研究背景与动机
在紧凸集 $S$ 上最小化 $L$-光滑凸函数 $f$ 时，Frank-Wolfe（条件梯度）算法用线性最小化预言机（LMO）替代高昂的投影操作，在一般设定下达到最优的 $O(1/T)$ 收敛率。当目标函数和可行域同时具备强凸结构时，Garber & Hazan (2015) 证明 Frank-Wolfe 可将收敛率加速至 $O(1/T^2)$。近期两项工作尝试证明这一 $1/T^2$ 速率的下界：Halbey et al. (2026a) 针对精确线搜索和短步长 Frank-Wolfe 构造了 $\Omega(1/t^2)$ 的慢轨迹，但仅适用于特定更新规则且依赖与轮数相关的初始点；Grimmer & Liu (2026) 则对 LMO-span 子类给出固定难例，并借助对抗式抵抗预言机（resisting oracle）把 $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ 下界推广到任意确定性 LMO 方法。

然而，真正无限制的随机化一阶 LMO 方法至今仍缺乏匹配下界。核心矛盾在于量词顺序：抵抗预言机是在观察完算法查询轨迹后再补全隐藏实例，若将其逐种子应用于随机算法，不同随机种子会对应不同的难例，无法构造出独立于随机种子的单一难例（或先验分布）。另一方面，LMO-span 限制虽然能直接覆盖随机化方法，却排除了带随机坐标扰动、预处理梯度或直接试探可行域几何再在原子凸包外构造可行解的通用算法。如果改用固定先验分布来应用姚氏原理（Yao's principle），算法不再受抵抗预言机压制，一次自适应查询就可能同时暴露多个坐标权重并对未暴露坐标施加非平凡不等式约束，使得传统的“每轮最多揭示一个坐标”或自由后缀平均论证完全失效。

本文直接沿用 Grimmer & Liu (2026) 的坐标置换可行域族与共同二次目标，但将其上的均匀置换先验固定在算法运行之前，转而从精确刻画自适应查询后的条件后验分布入手。**核心 idea：证明任意自适应 LMO 查询轨迹下的后验仍是嵌套下界约束（Ferrers 棋盘）上的均匀分布，并用该棋盘上的兼容交换图出度 $\Delta_t$ 统一刻画优化器条件方差与单次查询的期望信息增益上界 $\mathbb{E}[\Delta_t-\Delta_{t+1}\mid\mathcal{H}_t]\le 6m_t$，从而无需抵抗预言机或 span 限制即可导出随机化方法的 $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ 期望与高概率下界。**

## 方法详解

### 整体框架
本文的证明框架以「固定均匀置换先验 → 精确后验表征 → 势函数 $\Delta_t$ 双边估计 → 姚氏原理与概率下界」为主线，在不限制查询方向、中间评估点或计算能力的前提下（仅要求最终输出对任意实例与种子均可行），完成从信息论进度约束到优化误差下界的闭环。此外，附录还针对 Halbey et al. (2026a) 的二维单位圆盘慢轨迹建立了精确极坐标动力系统，分析局部线性/非线性扰动放大与渐近慢包络的测度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["固定均匀置换先验<br/>Grimmer-Liu 强凸集族 S_pi"] --> B["精确 LMO 后验与 Ferrers 棋盘<br/>活跃等式 + 非活跃嵌套下界"]
    B --> C["组合势函数与条件方差下界<br/>Delta_t 控最优解方差与 primal gap"]
    B --> D["兼容交换图单步进度上界<br/>跨类边计数得 E[Delta_t - Delta_{t+1}] <= 6m_t"]
    C --> E["联立求和 + 维度取 d=64(T+1)<br/>期望 / 3/4 高概率 / 停时尾界"]
    D --> E
```

### 关键设计

**1. 精确 LMO 后验与 Ferrers 棋盘：刻画自适应数值查询泄露的全部信息**

在固定先验下，一次无限制的数值 LMO 查询可能同时激活多个坐标，并在零分量处隐含不等式约束，若不能无损刻画后验就无法分析后续自适应查询。作者利用该强凸集族 $S_\pi = \{x\in\mathbb{R}^d : \frac{1}{2}\|x\|_2^2 + \sum_i w_{\pi(i)}|x_i| \le C^2\}$（其中 $w_k = C\sqrt{2k}$）的精确阈值公式，证明对任意非零查询 $p$ 与返回 $z=\mathtt{LMO}_{S_\pi}(p)$，观测对 $(p,z)$ 唯一决定阈值参数 $\tau = 1/(2C^2\lambda^2)$、所有非零坐标的精确权重秩 $\pi(i)$，以及所有零坐标的下界 $\pi(i)\ge \lceil\tau p_i^2\rceil$；反之，这些等式与下界也完全重构出 $z$。

由于所有实例共享已知的二次目标 $f(x)=\frac{1}{2}\|x-M\mathbf{1}\|_2^2$，函数值与梯度不泄露任何隐藏置换信息。通过归纳法可知，给定随机种子与任意前 $t$ 轮查询记录 $\mathrm{Tr}_t$，隐藏置换 $\Pi$ 在剩余 $m$ 个未暴露坐标上诱导的约简置换 $\Sigma$ 仍服从均匀分布，其支撑集是按递增下界 $\ell_1 \le \cdots \le \ell_m$ 排序后的 Ferrers 棋盘兼容置换族 $\mathcal{F}(\ell)=\{\sigma\in\mathfrak{S}_m:\sigma(i)\ge\ell_i\}$。从第 $m$ 行倒序填至第 $1$ 行时，第 $i$ 行恰好恒有 $c_i = i-\ell_i+1$ 个可用列，因此兼容置换总数精确为 $|\mathcal{F}(\ell)|=\prod_{i=1}^m c_i$，且倒序均匀采样即可生成精确条件后验。

**2. 组合势函数与条件方差下界：将剩余不确定性转化为最优化目标误差**

由于存在逐行依赖的嵌套下界 $\ell_i$，Grimmer & Liu (2026) 中对无约束后缀直接求平均的方差下界不再适用。本文定义了与棋盘自由度直接对应的组合统计量：

$$\Delta(\ell) \doteq \sum_{i=1}^m (c_i - 1) = \frac{m(m+1)}{2} - \sum_{i=1}^m \ell_i$$

在初始无查询时 $\Delta_0 = \binom{d}{2}$，而当置换被唯一确定时 $\Delta = 0$。利用倒序采样构造，给定第 $i+1,\dots,m$ 行的指派后，第 $i$ 行的列号 $\Sigma(i)$ 均匀分布在 $c_i$ 个互异整数上，其条件方差不小于连续整数 $1,\dots,c_i$ 的方差 $(c_i^2-1)/12$。结合全方差公式、Cauchy-Schwarz 不等式以及平方根权重间距 $|\sqrt{r_a}-\sqrt{r_b}| \ge |a-b|/(2\sqrt{d})$，作者得到剩余坐标最优解的条件方差下界。再由强凸目标的一阶最优性与所有置换共享同一最优值 $f^\star$ 的对称性，最终将任意可行输出 $\widehat{x}_T$ 的目标误差下界锚定在 $\Delta_T^2$ 上：

$$f(\widehat{x}_T) - f^\star \ge \frac{\rho^2 C^2}{48 d^2} \Delta_T^2$$

注意在给定终端记录（含种子）后，$\widehat{x}_T$ 与 $f^\star$ 均为常数，因此这一估计不仅是条件期望下界，更是每条兼容实例上的实际误差下界，这为后续直接推导高概率下界提供了关键支撑。

**3. 兼容交换图单步进度上界：用单射计数把期望信息增益压至线性 $6m$**

整个证明最核心的技术难点在于控制单次任意自适应查询对 $\Delta$ 的期望削减量 $\mathbb{E}[\Delta - \Delta^+ \mid \mathcal{H}_t]$：即使单次查询能一次揭示多个坐标或收紧大量下界，期望削减也必须被限制在 $O(m)$ 以内，才能与二次初值 $\Delta_0=\Theta(d^2)$ 拉开差距。作者在 $\mathcal{F}(\ell)$ 上构造有向「兼容交换图」：对每个兼容置换 $\sigma$、每一行 $i$ 及每个更小合法列 $a\in\{\ell_i,\dots,\sigma(i)-1\}$，交换列 $a$ 与 $s=\sigma(i)$ 对应两行的权重秩得到合法新置换 $\sigma'$。每个顶点恰有 $\Delta$ 条出边，且留在同一 LMO 回答等价类内的出边数恰为 $\Delta^+$，因此 $\mathbb{E}[\Delta-\Delta^+]$ 精确等于跨类有向边总数除以 $|\mathcal{F}(\ell)|$。

作者将跨类交换边分为两类，均通过构造到 $\mathcal{F}(\ell)\times[m]$ 的单射来证明上界。第一类是较大秩在任一端点处被激活（非零 LMO 分量）的边：若有两个不同行 $(i,k)$ 交换后映射到同一 $(\sigma', s)$，阈值方程 $\sum (\tau p_j^2 - r_{\sigma(j)})_+ = 1$ 会同时推出两个矛盾的比值不等式，相乘得到 $1 < \frac{(r_{a_k}+1)(r_{a_i}+1)}{r_s^2} < 1$，从而证明映射单射，贡献至多 $2m$。第二类是较大秩在两端点均不活跃、但零分量新排除了较小秩 $r_a$（即 $r_a < \tau_\sigma p_i^2 \le r_{\sigma(i)}$）的边：作者按是否满足 $r_a+1 < \tau_\sigma p_i^2$ 拆分，不满足严格不等式的对每行至多 $1$ 个（贡献 $\le m$），满足严格不等式的对经交换后使第 $i$ 行成为 $(r_{\sigma'(j)}+1)/p_j^2$ 的唯一最小值，从而再次唯一恢复原三元组 $(\sigma,i,a)$（贡献 $\le m$）。两类合并即得核心一步估计：

$$\mathbb{E}[\Delta_t - \Delta_{t+1} \mid \mathcal{H}_t] \le 6 m_t \le 6 d$$

对 $T$ 轮求和并取 $d=64(T+1)$，即可保证 $\mathbb{E}[\Delta_T]\ge d^2/8$；进一步结合 Markov 不等式于总下降量 $D_T=\Delta_0-\Delta_T$，不仅得到期望下界，还立即得到概率至少 $3/4$ 的同阶误差下界以及随机停时尾界。

**4. 精确线搜索慢轨迹的局部扰动放大与零测度分析（附录补充）**

为了厘清本文分布下界与 Halbey et al. (2026a) 构造性慢轨迹的区别，作者在附录 A.4–A.5 中把二维单位圆盘上 $\min_{\|x\|_2\le 1}\|x-p\|_2^2$ 的精确线搜索 Frank-Wolfe 改写为残差半径 $r$ 与夹角余弦 $\theta$ 的精确二维映射 $F(r,\theta)$。沿 Halbey et al. 的慢包络 $s_t = 1-\frac{4}{3}r_t + c_t r_t^2$（$1\le c_t\le 5/2$），雅可比矩阵收敛到特征值为 $1$ 与 $-2$ 的极限矩阵，表明横向扰动每步近似翻倍并反号。通过变雅可比乘积的锥不变性论证，作者证明 $T$ 步敏感度满足 $a\,2^T(T+1)^{-C} \le \|\mathcal{J}_T\|_2 \le A\,2^T(T+1)^C$，在线性化模型下每慢迭代一步需约 1 bit 额外初始精度；而在区域 $W$ 上面积扩张因子大于 $6/5$，由此推出存在不可数多条无穷慢包络轨迹，但其初值集合在二维平面上的勒贝格测度为零。

### 一个完整示例
以附录 C 中 $d=5$、真实置换 $(2,4,1,3,5)$ 为例说明后验棋盘与交换图如何运转。前两轮查询平方分量分别为 $(5/2,9/2,0,0,0)$ 和 $(3,0,0,2,0)$，观测阈值均为 $\tau=1$：第一轮同时暴露 $\Pi(1)=2,\Pi(2)=4$，第二轮未激活新坐标但给出下界 $\Pi(4)\ge 2$。此时剩余原始秩为 $(1,3,5)$，按排序后物理行序 $\iota=(3,5,4)$ 得到下界 $\ell=(1,1,2)$，兼容约简置换共有 $4$ 个：$(1,2,3),(1,3,2),(2,1,3),(3,1,2)$，每个顶点有 $\Delta=(1+2+3)-(1+1+2)=2$ 条出边（共 $8$ 条有向边）。

接着查询单位向量 $p=e_3$（约简第 1 行），其结果按 $k=\Pi(3)\in\{1,3,5\}$ 产生三个互异数值回答，将 $4$ 个顶点划分为 $3$ 个等价类：$\{(1,2,3),(1,3,2)\}$（$\Delta^+=1$）、$\{(2,1,3)\}$（$\Delta^+=0$）与 $\{(3,1,2)\}$（$\Delta^+=0$）。在条件均匀分布下，三类概率分别为 $1/2,1/4,1/4$，因此 $\mathbb{E}[\Delta-\Delta^+]=2-(1/2\cdot 1 + 0 + 0)=3/2$；从交换图视角看，恰有 $6$ 条有向边跨越等价类，除以 $4$ 个顶点同样得到 $6/4=3/2$，直观验证了等式 $\mathbb{E}[\Delta-\Delta^+]=\text{跨类边数}/|\mathcal{F}(\ell)|$。

## 实验关键数据

### 主实验
本文为纯理论优化论文，核心成果是不同算法类上的理论复杂度下界与几何参数尺度对比（整理自正文 Table 1、Theorem 2.7/2.9、Corollary 2.8/2.10 及 Appendix B）：

| 工作 | 覆盖的方法类 | 随机化支持 | 实例构造方式 | 误差下界速率（$T$ 次调用） | 概率/停时保证 |
|------|--------------|------------|--------------|----------------------------|---------------|
| Halbey et al. (2026a) | 精确线搜索 / 短步长 FW | 不涵盖无限制方法 | 依赖步数 $T$ 的指定初值 | $\Omega(1/T^2)$ | 仅确定性有限步轨迹 |
| Grimmer & Liu (2026) (span) | LMO-span 子类 | 隐含支持（固定种子） | 单一固定有序实例 | $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ | 固定实例确定性成立 |
| Grimmer & Liu (2026) (resisting) | 无限制一阶 LMO | 仅确定性方法 | 按查询记录对抗补全置换 | $\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$ | 仅确定性最坏情况 |
| **本文** | **无限制一阶 LMO（终输出全局可行）** | **全面支持** | **先于种子固定的均匀置换先验** | **$\Omega(L\operatorname{diam}(S)^2/(T+1)^2)$** | **$\ge 3/4$ 概率下界 + 停时尾界** |

### 消融实验
本文通过几何尺度耦合分析与零查询基准（Appendix B）以及慢轨迹敏感度剖析（Appendix A.4–A.5），对下界紧性与已有构造进行了定量对照：

| 分析维度 | 具体表达式 / 数值结果 | 理论含义 |
|----------|------------------------|----------|
| 期望误差下界常数（Theorem 2.7） | $c = \frac{3+2\sqrt{2}}{6144\cdot 64^2}$，$d=64(T+1)$ | 保持与 Grimmer-Liu 相同的直径归一化阶 |
| 常数概率与停时尾界（Theorem 2.9 / Cor. 2.10） | $\mathbb{P}[\text{gap} \ge c_0 L D^2/(T+1)^2] \ge 3/4$，$\mathbb{P}[N>T]\ge 3/4-\eta$ | 高概率排除更快的随机停止或平均加速 |
| 曲率-直径耦合与 Garber-Hazan 对比 | $\alpha D = \Theta(1/d)$，下界为 $\Theta(L/(\alpha^2(T+1)^4))$；GH 上界主导项为 $O(L/(\alpha^2(T+1)^2))$ | 在此实例族上 GH 一般上界并不紧 |
| 零查询基准 $x=0$ 与下界之比 | $(L/\alpha^2)g_0 / (cLD^2/(T+1)^2) \to 3456$（$T\to\infty$） | $T$ 次查询至多带来常数倍最坏期望误差改进 |
| 慢轨迹局部敏感度与测度（Prop. A.3 / Thm. A.4） | $\log_2\sigma_T = T + O(\log T)$；$\mathcal{L}^2(\mathcal{E})=0$（但不可数） | 每步需约 1 bit 精度（与 $10^{-300}/1000$ 步一致）；渐近慢包络面积为零 |

### 关键发现
- **均匀先验与最坏随机化风险严格等价（Proposition 2.5）**：利用坐标置换群对 $d!$ 个实例的传递作用及目标函数 $f(x)=\frac{1}{2}\|x-M\mathbf{1}\|_2^2$ 的置换不变性，作者证明 $V_{\mathrm{dist}}(\mathrm{Unif}) = V_{\mathrm{rand}}$，即均匀先验本身就是该族的最难先验。
- **非 span 方法在特定公开实例上存在显著分离（Remark A.2）**：在固定公开实例 $S_{\pi_0}$ 上，非 span 算法只需 1 次查询 $p^\star = \nabla f(x_\star^{(\pi_0)})$ 即可零误差求解，且 $d$ 次坐标轴查询即可重构完整置换并输出原子凸包外的精确解，说明去掉 span 限制并非形式推广，而是实质扩大了算法能力。
- **零查询点 $0$ 揭示了曲率-直径耦合的边界**：在该实例族中直接输出 $0$ 无需任何预言机调用就能达到与下界同阶（差约 $3456$ 倍常数）的误差，因此本文定理实质证明了在 $T$ 步内任何随机算法都无法在最坏期望意义下把初始误差改进超过常数倍。
- **局部指数不稳定并不自动推翻有限步下界**：虽然二维圆盘慢轨迹的横向扰动按 $2^T$ 放大且无穷慢包络集合面积为零，但逆向映射每步存在两个角度分支（$2^T$ 条分支乘以每支 $2^{-T}$ 宽度约为 $O(1)$），因此有限精度 $\varepsilon$ 下难初始点的总面积 $q_\varepsilon(\kappa)$ 是否趋于 $0$ 仍是公开问题。

## 亮点与洞察
- **用纯组合势函数 $\Delta$ 替代熵/互信息**：传统信息论下界通常需要将连续实值预言机输出离散化再估计互信息或 Fano 不等式，而本文直接识别出精确条件后验的 Ferrers 棋盘结构，以出度 $\Delta(\ell)$ 同时充当“信息进度势函数”和“方差下界代理”，证明极为干净且不引入任何对数损失。
- **双单射计数处理自适应多坐标泄露**：无限制查询一次可能同时暴露多个活跃秩并给出大量非活跃下界；作者没有强行限制每步暴露量，而是通过交换图把期望进度写成跨类边比例，并利用阈值方程的全局单调性构造两个极简的组合单射，一举把单步期望削减压在 $6m$ 以内。
- **常数误差类直接升级高概率与停时界**：由于所有置换共享同一最优值 $f^\star$，在固定终端记录与种子下实际损失 $f(\widehat{x}_T)-f^\star$ 是常数而非随机变量，这使得条件方差下界直接变成逐记录的实际损失下界，仅靠一次 Markov 不等式便顺理成章地获得 $3/4$ 高概率下界与停时尾界。
- **可迁移的思路**：将“自适应阈值型预言机的后验等价类”建模为带嵌套偏序约束的组合结构，并用图上跨类边比例界定期望势函数下降，这一技巧有望迁移到其他带排序/阈值反馈的自适应查询复杂度问题（如排序型组合博弈或带稀疏投影的约束优化）。

## 局限与展望
- **曲率与直径无法独立缩放**：作者明确指出，沿用 Grimmer & Liu (2026) 的可行域族会导致 $\alpha\operatorname{diam}(S)=\Theta(1/d)$，在固定 $L,\alpha$ 时下界量级为 $L/(\alpha^2(T+1)^4)$，而 Garber & Hazan (2015) 的一般上界主导项为 $L/(\alpha^2(T+1)^2)$；独立固定曲率 $\alpha$ 与直径 $D$ 时的最优复杂度仍未解决。
- **要求最终输出对所有实例与种子严格可行**：定理要求算法在每个实例和每个随机种子上都返回可行点（而非仅高概率可行或近似可行）；放宽到允许微小不可行性或仅期望可行时，相同下界是否仍成立尚待研究。
- **维度随步数线性增长**：构造取 $d=64(T+1)$，属于高维（大 $d$）下界；在固定低维强凸集上，无限制随机化 LMO 方法是否存在比 $O(1/T^2)$ 更快的收敛率（或 Halbey et al. 中难初值测度 $q_\varepsilon(\kappa)$ 在 $\varepsilon\downarrow 0$ 时的极限行为）仍是开放问题。
- **常数因子偏保守**：定理常数 $c=(3+2\sqrt{2})/(6144\cdot 64^2)$ 较小，导致与零查询基准相差约 $3456$ 倍；进一步优化 $d/T$ 比例和交换图单射系数可收紧常数，但更根本的推进在于构造解耦 $\alpha$ 与 $D$ 的新型强凸集族。

## 相关工作与启发
- **vs Grimmer & Liu (2026)**：他们构造了强凸集族 $S_\pi$，用固定实例证明了 LMO-span 方法下界，并用抵抗预言机证明了无限制确定性 LMO 方法下界；本文复用其集合族与二次目标，但放弃抵抗预言机、改用固定均匀置换先验与 Ferrers 棋盘交换图分析，首次将无限制下界推进到随机化方法并补充了高概率与停时界。
- **vs Halbey et al. (2026a, 2026b)**：他们通过逆向构造证明了精确线搜索与短步长 Frank-Wolfe 在二维强凸集上存在 $\Omega(1/t^2)$ 慢轨迹；本文不仅把下界从特定 FW 更新推广到任意随机化 LMO 方法，还在附录中揭示了其二维慢轨迹存在 $2^T$ 级局部初值敏感性及渐近慢包络零测度现象，清晰界定了两类下界的互补关系。
- **vs Garber & Hazan (2015)**：他们证明了强凸函数在强凸集上 Frank-Wolfe 可达 $O(1/T^2)$ 上界，分子包含直径项 $LD^2$ 与曲率项 $L^2/(\alpha^2\mu)$；本文与 Grimmer & Liu (2026) 均匹配直径项的 $T^{-2}$ 阶，但也诚实指出在当前耦合几何族上曲率项并不紧，提示未来需构造新几何族来检验曲率依赖的最优性。
- **vs Braun & Pokutta (2015) 等信息论下界框架**：经典信息论方法通过互信息与 Fano 不等式限制每轮查询的信息增益；本文延续“控制单步期望进度”的哲学，但用精确条件后验和组合统计量 $\Delta$ 替代熵度量，避免了连续数值输出离散化的繁琐与松弛。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在无 span 限制下为随机化一阶 LMO 方法建立强凸集 $\Omega(1/T^2)$ 分布下界，Ferrers 棋盘后验与交换图双单射证明极具巧思。
- 实验充分度: ⭐⭐⭐⭐☆ 纯理论论文无数值实验，但附录提供了完整的零查询基准对照、非 span 分离构造、具体小规模算例及二维慢轨迹敏感度的完整严谨证明。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰自洽，对曲率-直径耦合、与 Garber-Hazan 上界的差距以及慢轨迹敏感度结论的适用边界都交代得极为克制和诚实。
- 价值: ⭐⭐⭐⭐⭐ 补齐了强凸集无投影优化下界理论的关键缺口，其精确后验组合势函数分析对自适应预言机复杂度研究具有很高的方法论启发价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Strongly Convex Sets in Riemannian Manifolds](../../ICLR2026/optimization/strongly_convex_sets_in_riemannian_manifolds.md)
- [\[ICML 2026\] Lower Complexity Bounds for Nonconvex-Strongly-Convex Bilevel Optimization with First-Order Oracles](../../ICML2026/optimization/lower_complexity_bounds_for_nonconvex-strongly-convex_bilevel_optimization_with_.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)
- [\[ICLR 2027\] Whitening Improves Robustness to Spurious Correlations in Linear Probes](whitening_improves_robustness_to_spurious_correlations_in_linear_probes.md)
- [\[ICLR 2027\] AHEAD: Adaptive Neural Acceleration for Large-Scale Linear Programming](ahead_adaptive_neural_acceleration_for_large-scale_linear_programming.md)

</div>

<!-- RELATED:END -->
