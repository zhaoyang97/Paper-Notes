---
title: >-
  [论文解读] Preventing Model Collapse Under Overparametrization: Optimal Mixing Ratios for Interpolation Learning and Ridge Regression
description: >-
  [ICLR 2026][学习理论][合成数据] 本文在过参数化线性回归（$p/n\to\gamma>1$）下，给出"每轮把新鲜真实标签和上一轮模型生成的合成标签按比例 $w$ 混合再训练"这一迭代方案的**精确泛化误差公式**，并证明最小 $\ell_2$ 范数插值器的最优真实数据占比收敛到黄金比例倒数 $\varphi^{-1}\approx0.618$、岭回归下最优比例恒 $\ge1/2$，从理论上刻画了何时能防住模型崩溃、何时崩溃不可避免。
tags:
  - "ICLR 2026"
  - "学习理论"
  - "模型崩溃"
  - "高维统计"
  - "合成数据"
  - "过参数化"
  - "岭回归"
  - "最优混合比例"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/learning_theory/preventing_model_collapse_under_overparametrization_optimal_mixing_ratios_for_in/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/learning_theory/preventing_model_collapse_under_overparametrization_optimal_mixing_ratios_for_in/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Preventing Model Collapse Under Overparametrization: Optimal Mixing Ratios for Interpolation Learning and Ridge Regression

**会议**: ICLR 2026  
**OpenReview**: [https://openreview.net/forum?id=9RdhTvYbX0](https://openreview.net/forum?id=9RdhTvYbX0)  
**代码**: 待确认  
**领域**: 学习理论 / 模型崩溃 / 高维统计  
**关键词**: 模型崩溃、合成数据、过参数化、岭回归、最优混合比例  
**网页版**: [https://papernotes.org/ICLR2026/learning_theory/preventing_model_collapse_under_overparametrization_optimal_mixing_ratios_for_in/](https://papernotes.org/ICLR2026/learning_theory/preventing_model_collapse_under_overparametrization_optimal_mixing_ratios_for_in/)  

## 一句话总结
本文在过参数化线性回归（$p/n\to\gamma>1$）下，给出"每轮把新鲜真实标签和上一轮模型生成的合成标签按比例 $w$ 混合再训练"这一迭代方案的**精确泛化误差公式**，并证明最小 $\ell_2$ 范数插值器的最优真实数据占比收敛到黄金比例倒数 $\varphi^{-1}\approx0.618$、岭回归下最优比例恒 $\ge1/2$，从理论上刻画了何时能防住模型崩溃、何时崩溃不可避免。

## 研究背景与动机

**领域现状**：现代 AI 模型越来越多地在自己生成的合成数据上训练，这会引发"模型崩溃"（model collapse）——随着在 AI 生成数据上反复重训练，预测性能逐代退化。一个被反复验证、也被广泛采纳的缓解办法是"混合"：每轮训练时把一部分原始真实数据和合成数据掺在一起，使测试误差即便迭代很多轮也保持有界。

**现有痛点**：已有对模型崩溃的严格分析（Shumailov、Dohmatob、Bertrand、Dey & Donoho、Gerstgrasser 等）几乎全部局限在**低维**设定或**高斯特征**假设下。例如低维高斯估计中证明了反复用合成数据会让协方差矩阵几乎必然塌缩到零、样本均值发散；线性回归的结论也仅在高斯特征下成立。这与现代机器学习真正运行的"过参数化"区间（参数远多于样本、靠隐式正则化才泛化得好）严重脱节。

**核心矛盾**：过参数化恰恰是深度网络泛化之谜的关键区间，而该区间下"混合真实数据能否、以及如何防止崩溃"完全没有理论刻画。掺多少真实数据才最优？这个比例是常数还是随设定变化？没人能给出严格答案。

**本文目标**：在过参数化线性回归里回答两个根本问题——（1）把新鲜真实数据和合成输出混合，能否缓解过参数化问题中的模型崩溃？（2）能让长期预测误差最小的**最优混合比例**是多少？

**切入角度**：作者把问题放进**比例渐近**框架（$n,p\to\infty$ 且 $p/n\to\gamma>1$），这套随机矩阵理论工具近年成功解释了双下降等过参数化现象。在此框架下，最小范数插值器和岭回归的风险都能被 Stieltjes 变换精确刻画，从而把"混合比例"这个旋钮的影响写成闭式函数来分析。

**核心 idea**：用随机矩阵理论给出迭代混合训练的**极限风险闭式公式**，把风险拆成只受混合比例 $w$ 影响的方差项与不受其影响的偏差项，于是"最优 $w$"变成一个可解析求极小的优化问题——答案出人意料地是黄金比例。

## 方法详解

本文是纯理论工作，没有可画 pipeline 的算法模块，核心是"一个迭代数据增强协议 + 一组精确风险公式 + 对最优混合比例的刻画"。下面先讲整体框架与协议，再分别展开几个关键的理论结果。

### 整体框架

设真实模型为线性的 $y=X\beta+\varepsilon$，$X\in\mathbb{R}^{n\times p}$，$\beta\in\mathbb{R}^p$。流程从用原始数据 $(y,X)$ 拟合出的初始估计 $\hat\beta_0$ 出发，之后每一轮 $t\ge1$ 做三件事：（1）抽取**新鲜**真实响应 $y_t=X\beta+\varepsilon_t$；（2）用上一轮模型生成**合成**响应 $\tilde y_t=X\hat\beta_{t-1}+\tilde\varepsilon_t$；（3）以混合比例 $w\in(0,1)$（$w$ 是真实数据权重）把二者线性组合 $wy_t+(1-w)\tilde y_t$，再拟合出新估计 $\hat\beta_t$。岭回归版本为

$$\hat\beta_{t,\lambda}=(X^\top X+n\lambda I)^{-1}X^\top\big(wy_t+(1-w)\tilde y_t\big),$$

插值器版本把 $(X^\top X+n\lambda I)^{-1}$ 换成伪逆 $(X^\top X)^\dagger$。注意每轮设计矩阵 $X$ 固定、真实标签每轮重抽，这正是 He et al. 的"新鲜数据增强"框架，本文把它搬进了过参数化区间。

分析的落点是**离群外样本风险** $R(\hat\beta;\beta)=\mathbb{E}[\|\hat\beta-\beta\|_\Sigma^2\mid X]$，它有标准的偏差-方差分解 $R=B(\hat\beta)+V(\hat\beta)$。全文围绕一个问题展开：当迭代轮数 $t\to\infty$、维度 $n,p\to\infty$ 时，这个风险的极限是多少，又在哪个 $w$ 处最小。

刻画风险需要两条谱信息：特征协方差 $\Sigma$ 的极限谱分布 $H$，以及信号 $\beta$ 在 $\Sigma$ 特征基上投影能量的分布 $G$（定义见式 (3.1)）。再借助由 $m(z)^{-1}+z=\gamma\int \frac{x}{1+m(z)x}dH$ 唯一确定的（companion）Stieltjes 变换 $m(z)$，就能把所有风险公式写成 $m$ 关于 $H,G$ 的积分。

### 关键设计

**1. 黄金比例最优混合：插值器的精确风险只通过方差感知 $w$**

针对"过参数化下最优 $w$ 完全未知"这一空白，作者先攻最干净的最小 $\ell_2$ 范数插值器。定理 3.1 给出双重极限风险

$$\lim_{n\to\infty}\lim_{t\to\infty}R(\hat\beta_t;\beta)=\sigma^2 c(w)V+b_\star B,\qquad c(w)=\frac{w^2+(1-w)^2}{w(2-w)},$$

其中 $V=\frac{m'(0)}{m(0)^2}-1$、$B=\frac{m'(0)}{m(0)^2}\int\frac{x}{(1+m(0)x)^2}dG$，$b_\star=\lim\|\beta\|^2$。关键洞察是：**偏差项 $b_\star B$ 既不依赖 $t$ 也不依赖 $w$**，混合比例只通过函数 $c(w)$ 影响方差。于是最优 $w$ 就是 $c(w)$ 的极小点，而 $c(w)$ 在 $w_\star=\varphi^{-1}=\frac{2}{1+\sqrt5}\approx0.618$（黄金比例倒数）处取最小，且这一结论对满足假设的**任意** $\Sigma$ 都成立。各向同性 $\Sigma=I$ 时风险进一步简化为 $\sigma^2 c(w)\frac{1}{\gamma-1}+b_\star(1-\frac1\gamma)$。

这一结果之所以重要，是因为它把"黄金比例最优权重"这一原先只在低维 OLS 才被观察到的现象，提升到了高维过参数化、且覆盖相当一般的协变量分布。它同时直接刻画了崩溃边界：若 $w=0$（纯合成数据），则 $t\to\infty$ 时 $R\to\infty$，即纯合成训练必然崩溃；而只要 $w>1/3$，方差就随 $t$ 单调下降，由于 $\varphi^{-1}>1/3$，最优混合下风险单调递减，从而**可证地防住崩溃**。

**2. 动态混合：逐轮自适应权重收敛到同一黄金比例**

一个自然的疑问是：如果允许每一代单独挑一个权重 $w_t$ 去最小化当轮风险，是否能比固定 $\varphi^{-1}$ 更好？作者证明最优自适应权重满足递推

$$w_t^\star=\frac{1+w_{t-1}^\star}{2+w_{t-1}^\star},\qquad w_0^\star=1,$$

它随 $t$ 单调递减并收敛到定理 3.1 的 $w_\star=\varphi^{-1}$。也就是说，自适应策略会逐代把越来越多的权重压到合成数据上，但**长期渐近风险与始终固定 $\varphi^{-1}$ 完全相同**——动态与固定方案的差距只在 $t=1$ 时可见，且远小于 $w=1$（纯真实）和 $w=\varphi^{-1}$ 之间的差距。这个设计的价值在于：它告诉实践者不必费心调度逐轮权重，一个常数黄金比例就已逼近最优。

**3. 岭回归的对数凸风险与"恒 $\ge1/2$"的最优比例**

把分析从插值器推广到带正则的岭回归后，偏差和方差都会同时依赖 $\lambda,t,w$，黄金比例不再精确成立，但作者给出了同样干净的结构性结论。各向同性下定理 3.2 给出 $R=\sigma^2 c(w)V_\lambda+b_\star B_\lambda$，其中

$$V_\lambda=\frac{w(2-w)}{2(1-w)}\frac{\gamma}{\lambda}\Big(\frac{\alpha}{1+\alpha m_1}-\frac{\alpha}{1+\alpha m_2}\Big),\quad m_1=m(-\tfrac{\lambda}{w}),\ m_2=m(-\tfrac{\lambda}{2-w}),$$

并证明极限风险是 $w$ 的**对数凸**函数，因而有唯一极小点。定理 3.3 进一步刻画该极小点 $w_\star(\lambda)$：它随 SNR 递增、关于 $\lambda$ 连续，且 (i) $w_\star(\lambda)\in[0.5,1]$，(ii) $\lambda\downarrow0$ 时 $w_\star\to\varphi^{-1}$（回到插值器结论），(iii) $\lambda\uparrow\infty$ 时 $w_\star\to1$。核心信息是：**最优混合比例永远至少一半**，必须给真实数据比合成数据更重的权重；低 SNR 时 $w_\star$ 可逼近 0.5，但绝不会更低。

**4. 一般协方差与两类结构化模型：谱几何决定最优权重**

定理 3.4 给出最一般的各向异性结论：对任意谱测度 $H,G$，岭风险仍取 $\sigma^2 c(w)V_\lambda+b_\star B_\lambda$ 形式（$V_\lambda,B_\lambda$ 写成 $m_1,m_2$ 关于 $H,G$ 的积分，式 3.9–3.10），并且**对任意 $w\in(0,1)$、$\lambda>0$，$t$ 增大时风险都不发散**——这从最一般层面证明了混合的必要性。由于一般形式难以解析，作者落到两类常用模型上：（a）**随机效应模型**，每个坐标 $\beta_i\overset{iid}{\sim}(0,b_\star/p)$，此时 $G=H$，风险可解析（命题 3.1），最优 $w_\star\in[0.5,1]$、随 SNR 递增、$\lambda\to0$ 时回到 $\varphi^{-1}$；（b）**尖峰协方差模型** $\Sigma=I+svv^\top$，信号 $\beta=\theta v+\sqrt{1-\theta^2}v_\perp$，此时 $G\ne H$（除非 $\theta=0$），偏差项随尖峰强度 $s$ 与对齐度 $\theta$ 变化（命题 3.3），但最优 $w_\star$ 仍满足定理 3.3 的结论。两个模型共同说明：**协方差的谱几何（谱分布、信号与特征基的对齐）决定了最优权重的具体取值**，而"$w_\star\ge1/2$"则是跨设定的普适规律。

**5. 超出新鲜增强框架：何时崩溃不可避免**

为了贴近更现实的数据条件，作者在 Section 5 研究了三个变体设定，揭示"混合并非万能"。其一，**无新鲜真实数据**：每轮只能复用原始 $(X,y)$ 去配合成标签，定理 5.1 给出极限风险 $\sigma^2\frac{1}{w(2-w)}V+b_\star B$，由于 $V,B$ 不再依赖权重，风险关于 $w$ 单调递减，最优 $w_\star=1$——意味着按此机制掺合成数据无法带来任何改进，最优做法就是纯真实。其二，**时变协变量 + 每轮有新鲜标签**：估计 $\hat\beta_t^{(v)}=(X_t^\top X_t)^\dagger X_t^\top(wy_t+(1-w)\tilde y_t)$，此时偏差和方差都依赖 $w$（不同于定理 3.1），仍存在唯一最优权重。其三，**时变协变量 + 只有一部分协变量拿到新鲜标签**：因并非所有协变量都同时见到真实与合成标签，改用"汇合（pooling）"而非混合，定理 E.2 证明**存在一段 $\gamma$ 取值，在其中模型崩溃无法被阻止**。这组结果把边界画清楚了：混合能防崩溃的前提是持续注入新鲜真实标签，否则崩溃可能不可避免。

### 一个完整示例

以最干净的各向同性插值器为例走一遍直觉：取 $\gamma=2$（参数是样本两倍）、SNR 有限。若纯训合成（$w=0$），方差被 $c(0)=\infty$ 放大，风险随轮数发散，模型崩溃；若纯训真实（$w=1$），$c(1)=1$，但此时白白丢掉了合成数据本可贡献的方差缩减；当 $w$ 调到黄金比例 $0.618$ 时，$c(w)$ 取最小，偏差项 $b_\star(1-1/\gamma)$ 不变、方差被压到最低，长期风险最小。把这条曲线画成"风险 vs $w$"，最低点恰好落在 $\varphi^{-1}$，且无论各向同性还是 AR(1) 等相关协方差，最低点位置都不变——这就是定理 3.1 的几何画面。

## 实验关键数据

本文实验是对理论公式的**数值验证**（仿真），重点是理论曲线（实线）与经验估计（× 标记）是否吻合，而非与其他方法竞速。$X=Z\Sigma^{1/2}$，$Z_{ij}\sim\mathcal N(0,1)$，经验风险对 100 次重复取平均。

### 主实验

| 设定 | 验证对象 | 关键结论 |
|------|----------|----------|
| 插值器，$\Sigma=I$ 及 AR(1)（$\Sigma_{ij}=2^{-\lvert i-j\rvert}$），$\gamma\in\{1.5,2,3\}$ | 风险 vs 权重 $w$ | 最小点恒在 $w_\star=\varphi^{-1}$，与定理 3.1 一致 |
| 插值器，风险 vs 迭代轮数 $t$ | 收敛性 | 经验与理论风险在数轮内即稳定 |
| 岭回归，$w_\star$ vs $\lambda$（$\Sigma=I$ 高噪 $\sigma^2=64$；尖峰 $\Sigma$） | 最优权重轨迹 | 低 SNR 时 $w_\star$ 可接近 0.5；大 $\lambda$ 时 $w_\star\to1$ |

### 消融 / 分析实验

| 配置 | 现象 | 说明 |
|------|------|------|
| $w=1$（纯真实） vs $w=\varphi^{-1}$ vs 动态 $w_t$ | 动态与 $\varphi^{-1}$ 曲线 $t\ge2$ 后几乎重合 | 固定黄金比例已逼近最优，动态调度收益极小 |
| 无新鲜真实数据（式 5.1），$n=500$、SNR=1、50 轮 | 风险在 $w_\star=1$ 处最优 | 复用旧真实数据掺合成无法改进，验证定理 5.1 |
| 等相关 $\Sigma$（违反假设 2.1） | 经验仍贴合命题 3.1 理论 | 结论对假设外的协方差有稳健性 |

### 关键发现
- **黄金比例稳健**：插值器的最优权重 $\varphi^{-1}$ 与协方差结构、$\gamma$ 取值无关，仿真在各向同性和强相关协方差下都精确落在该点。
- **"动态调度无用"很反直觉**：尽管逐轮最优权重 $w_t^\star$ 递减、不断加码合成数据，但长期风险与固定 $\varphi^{-1}$ 几乎无差，差异只在首轮可见。
- **混合的边界**：一旦没有持续注入的新鲜真实标签（设定一），最优策略退化为纯真实（$w=1$）；时变协变量只有部分拿到新鲜标签时（设定三），存在 $\gamma$ 区间使崩溃无法阻止——说明"掺真实数据"并非在任何数据条件下都奏效。

## 亮点与洞察
- **把直觉变成定理**：业界经验法则是"多用真实数据"，本文用精确风险公式把它量化成"$w_\star\ge1/2$、插值时恰为黄金比例 $0.618$"，给出了可操作的具体数字而非泛泛建议。
- **偏差/方差解耦的巧思**：插值器情形里偏差项与 $w$ 无关，整道优化坍缩成对 $c(w)=\frac{w^2+(1-w)^2}{w(2-w)}$ 单变量求极小，这是黄金比例能干净涌现的根本原因，也是分析最优雅的一步。
- **谱几何视角可迁移**：用 $H$（协方差谱）与 $G$（信号-特征基对齐）两条测度统一刻画随机效应、尖峰协方差、各向同性等设定，这套随机矩阵理论模板可直接套到其他过参数化风险分析上。

## 局限与展望
- **作者承认的局限**：分析依赖随机矩阵理论，目前只覆盖 $\ell_2$ 几何下的插值器；其他 $\ell_p$ 几何对应的隐式正则化极限需要超出随机矩阵理论的新工具。
- **模型设定较理想**：全程是线性模型 + 比例渐近 $p/n\to\gamma$ + 固定（或简单时变）设计矩阵，与真实生成模型迭代训练的复杂度（非线性、分布漂移、生成器本身退化）仍有距离。
- **改进思路**：作者指出可借助"把线性论证延拓到非线性高维问题"的技术（如 Sur & Candès、Hu & Lu）把定性结论推广到广义线性模型、单指数模型等结构化非线性设定；尖峰模型也可从单尖峰扩到有限多尖峰。

## 相关工作与启发
- **vs Shumailov / Dohmatob（低维崩溃分析）**：他们证明纯合成训练在低维高斯设定下协方差塌缩、风险发散，本文把崩溃刻画推进到过参数化区间，并额外给出"混合能防崩溃"的最优比例，而不仅是"会崩溃"。
- **vs Bertrand / Gerstgrasser / Dey & Donoho（混合框架）**：他们提出并验证了混合真实与合成数据能让误差有界，但局限在低维；本文在高维过参数化下给出精确风险与最优 $w$，把"混合有效"从经验上升为可证、可量化。
- **vs He et al.（黄金比例 OLS）**：黄金比例最优权重此前只在低维多个模型（含 OLS）被观察到，本文证明它在高维过参数化插值器、对一般协变量分布同样成立，是该现象的实质性推广。
- **vs Dohmatob et al. 2025（高斯随机效应崩溃）**：他们让真实与合成数据来自不同分布再汇合，且不使用由拟合模型生成的合成数据；本文合成数据严格来自上一轮拟合模型，框架本质不同，且不要求信号高斯、并给出最优混合比例保证。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次在过参数化区间给出迭代混合训练的精确风险与最优比例，黄金比例的高维推广很漂亮
- 实验充分度: ⭐⭐⭐⭐ 仿真严密地验证了各条理论公式，但作为理论文无真实大模型实验
- 写作质量: ⭐⭐⭐⭐⭐ 设定、定理、边界条件层层递进，偏差/方差解耦的叙述清晰
- 价值: ⭐⭐⭐⭐ 为"合成数据时代如何配比真实数据"提供了可操作的理论锚点

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Physics-informed learning under mixing: How physical knowledge speeds up learning](physics-informed_learning_under_mixing_how_physical_knowledge_speeds_up_learning.md)
- [\[ICLR 2026\] Learning under Quantization for High-Dimensional Linear Regression](learning_under_quantization_for_high-dimensional_linear_regression.md)
- [\[ICLR 2026\] Escaping Model Collapse via Synthetic Data Verification: Near-term Improvements and Long-term Convergence](escaping_model_collapse_via_synthetic_data_verification_near-term_improvements_a.md)
- [\[ICLR 2026\] Know When to Abstain: Optimal Selective Classification with Likelihood Ratios](know_when_to_abstain_optimal_selective_classification_with_likelihood_ratios.md)
- [\[ICML 2026\] When Sample Selection Bias Precipitates Model Collapse](../../ICML2026/learning_theory/when_sample_selection_bias_precipitates_model_collapse.md)

</div>

<!-- RELATED:END -->
