---
title: >-
  [论文解读] Recognizing Signomial Convexity is Hard
description: >-
  [ICLR 2027][优化/理论][符号项式优化] 本文证明了识别符号项式（signomial）的原变量凸性、对数坐标凸性和对数-对数凸性这三种凸性，无论在紧致盒域上还是全局定义域上，均构成强 NP 难问题（共六项强 NP 难定理）。 符号项式（signomial）是允许任意实数指数的广义单项式有限线性组合…
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "符号项式优化"
  - "凸性识别"
  - "对数-对数凸性"
  - "强 NP 难"
  - "间隙保持归约"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/recognizing_signomial_convexity_is_hard/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/recognizing_signomial_convexity_is_hard/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Recognizing Signomial Convexity is Hard

**会议**: ICLR 2027  
**arXiv**: [2610.01812](https://arxiv.org/abs/2610.01812)  
**OpenReview**: [https://openreview.net/forum?id=WoWPD7sfty](https://openreview.net/forum?id=WoWPD7sfty)  
**领域**: 优化/理论  
**关键词**: 符号项式优化, 凸性识别, 对数-对数凸性, 强 NP 难, 间隙保持归约  
**网页版**: [https://papernotes.org/ICLR2027/optimization/recognizing_signomial_convexity_is_hard/](https://papernotes.org/ICLR2027/optimization/recognizing_signomial_convexity_is_hard/)  

## 一句话总结
本文证明了识别符号项式（signomial）的原变量凸性、对数坐标凸性和对数-对数凸性这三种凸性，无论在紧致盒域上还是全局定义域上，均构成强 NP 难问题（共六项强 NP 难定理）。

## 研究背景与动机
符号项式（signomial）是允许任意实数指数的广义单项式有限线性组合，定义在正象限 $\mathbb{R}_{++}^n$ 上。由于它能用极少项数精确表达幂律、倒数、根式与乘性交互，且指数参数直接具有弹性（elasticity）含义，符号项式既是科学方程发现（例如 AI Feynman 基准中 100 个物理方程有 45 个可写成符号项式）的自然模型类，也广泛应用于无线通信、航空设计、化工与机器学习中的符号项式优化。然而，一般符号项式优化是 NP 难的（仅二次型在正象限的余正性判定就已是 coNP 完全），因此寻找可高效求解的凸子类成为核心问题。对符号项式而言，凸性有三种通向可解性的形态：在原变量 $x \in \mathbb{R}_{++}^n$ 下凸、经指数重参数化 $x = e^y$ 后 $g(y)=f(e^y)$ 凸（对数坐标凸性，log-coordinate convexity），以及在 $f>0$ 时进一步取对数后 $\log f(e^y)$ 凸（对数-对数凸性，log-log convexity，即规范几何规划 DGP 的核心结构）。

现有规范几何规划（DGP）依赖预先标定曲率的原子库与保曲率复合规则来“自底向上”构造可验证的凸问题，而 SAGE 证书与相对熵松弛则侧重于认证非负性或构造全局松弛层次。然而，在符号回归、稀疏符号项式分类与方程学习等数据驱动场景中，符号项式的系数和指数是从观测数据直接拟合得到的，并不遵循 DGP 语法规则，因此无法先验保证其具备上述任一种凸性。另一方面，尽管前人已证明识别四次多项式全局凸性（Ahmadi et al., 2013）与三次多项式盒域凸性（Ahmadi and Hall, 2020）是强 NP 难的，但这些多项式结论并不能直接迁移到指数变换后的两类符号项式凸性：指数映射会扭曲 Hessian 曲率，而对数-对数凸性中的外层对数还会引入与梯度外积相关的非线性项并要求全局严格正性；同时，紧致盒域上的难解性也不能自动推出全局难解性，因为盒域内凸的函数在盒域外可能出现负曲率。

为了回答“能否在多项式时间内判断给定符号项式是否具有上述三种凸性”这一根本问题，本文从带逆多项式曲率间隙的多项式间隙凸性问题（CBGC 与 GQGC）出发，系统建立了多项式到符号项式的曲率间隙保持归约框架。**核心 idea：利用一阶逼近恒等映射的规范指数形变 $\phi_h(t)=(e^{ht}-1)/h$ 将多项式 Hessian 曲率间隙无损搬运至紧致盒域上的符号项式指数形式，再通过常数平移缩放控制对数曲率矩阵的梯度外积项，并叠加耦合双指数全局化辅助项 $\Psi_L(y)$，在保留内部负曲率见证的同时让盒域外正曲率以更高指数速率全面压制不利项，从而一次性确立全部六类符号项式凸性识别问题的强 NP 难性。**

## 方法详解

### 整体框架
本文的证明体系围绕“间隙凸性归约”展开：输入是已知强 NP 难的多项式间隙凸性实例 $p$（紧致场景取 $[-1,1]^n$ 上的三次多项式 CBGC，全局场景取 $\mathbb{R}^n$ 上的四次多项式 GQGC），其正实例具有至少 $\gamma_+$ 的强凸下界、负实例具有至少 $-\gamma_-$ 的负曲率见证，且系数与间隙满足多项式编码界。原变量凸性通过简单仿射/线性变量代换直接完成归约；而两类对数变换凸性则依次经过三个阶段：先用规范指数形变在 $[-1,1]^n$ 上构造 Hessian 误差受控的符号项式指数形式 $q_h$；在对数-对数凸性下再施加平移缩放 $g_0=1+\varepsilon q_h$ 以保证严格正性并压制梯度外积项；最后在全局场景中叠加耦合双指数辅助项 $\delta_L \Psi_L(y)$，将盒域内的曲率分离无损延拓至全空间 $\mathbb{R}^n$。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["多项式间隙凸性实例 p<br/>(CBGC 盒域 / GQGC 全局)"] --> B["双边间隙强化与原变量归约<br/>仿射映射或 u-v 线性映射"]
    A --> C["规范指数形变逼近<br/>phi_h(t) = (e^(ht)-1)/h 得 q_h"]
    C -->|紧致对数坐标凸性| D["定理 3.1：盒域强 NP 难"]
    C --> E["对数曲率矩阵平移缩放<br/>g_0 = 1 + eps * q_h"]
    E -->|紧致对数-对数凸性| F["定理 3.2：盒域强 NP 难"]
    C --> G["耦合双指数全局化辅助项<br/>叠加 delta_L * Psi_L(y)"]
    E --> G
    G --> H["定理 4.2 & 4.3：全局强 NP 难<br/>(对数坐标与对数-对数)"]
```

### 关键设计

**1. 双边间隙强化与原变量归约：补齐 GQGC 双边逆多项式裕度并直接覆盖原变量凸性**

原变量符号项式凸性看似简单，但全局归约需要源问题同时具备正负双边逆多项式曲率裕度以及落在内盒 $[-1/2,1/2]^n$ 的负曲率见证，而 Ahmadi et al. (2013) 原先给出的四次多项式全局凸性只具有单边间隙（$\gamma_+=0$）。为此，本文在附录 A.1 中从独立集问题出发，结合 Motzkin–Straus 恒等式构造双二次形式 $b(x;y)$ 及四次齐次多项式 $P_b(w)$：当独立数达到阈值时，利用四次齐次性将单位球面上的负曲率见证缩放一半至内盒 $[-1/2,1/2]^n$；随后统一加上二次正则项 $\frac{1}{8K}\|w\|_2^2$，使正实例在全空间满足 $\nabla^2 p(w) \succeq \frac{1}{4K} I_n$，而负实例在内盒见证点仍满足 $\lambda_{\min}(\nabla^2 p(\widehat{w})) \le -\frac{1}{4K}$，从而得到 $\gamma_+=\gamma_-=1/(4K)$ 的双边强 NP 难 GQGC 实例。

在此基础上，原变量凸性（定理 2.1）无需任何逼近即可直接归约：紧致情形用仿射双射 $T(x)=2x-3\mathbf{1}$ 将正盒 $[1,2]^n$ 映射到 $[-1,1]^n$，使 $\nabla^2 f(x)=4\nabla^2 p(T(x))$ 精确保持凸性；全局情形则在 $\mathbb{R}_{++}^{2n}$ 上定义 $f(u,v)=p(u-v)$，利用满射 $(u,v)\mapsto u-v$ 证明 $f$ 在正象限凸当且仅当 $p$ 在 $\mathbb{R}^n$ 上全局凸。由于多项式本身是正象限上的特殊符号项式，且两类映射保持固定次数与多项式编码长度，直接确立了原变量两类问题的强 NP 难性。

**2. 规范指数形变逼近：用一阶指数映射在盒域上以 $O(h)$ 精度复制多项式 Hessian**

对于对数坐标凸性，需要将任意低次多项式 $p(y)$ 变成符号项式的指数形式 $q(y)=f(e^y)$，同时不能破坏其正负曲率间隙。若直接做变量替换，指数映射的非线性会改变 Hessian 特征值。本文的办法是构造逐坐标形变 $\Phi_h(y)=(\phi_h(y_1),\dots,\phi_h(y_n))^\top$ 并令 $q_h(y)=p(\Phi_h(y))$，其中规范指数形变取为

$$\phi_h(t)=\frac{e^{ht}-1}{h}.$$

按链式法则展开 $\nabla^2 q_h(y)-\nabla^2 p(y)$，误差可分解为三项：由局部缩放 $\phi_h'(t)=e^{ht}$ 偏离 $1$ 引起的 Jacobian 误差、由求值点 $\Phi_h(y)$ 偏离 $y$ 引起的自变量误差，以及由非线性 $\phi_h''(t)=he^{ht}$ 乘以一阶偏导引起的二阶导误差。当 $0<h\le 1/2$ 且 $|t|\le 1$ 时，这三类偏差在 $[-1,1]$ 上均为 $O(h)$（分别不超过 $2h, h, 2h$），且 $\Phi_h([-1,1]^n)\subseteq[-2,2]^n$。结合多项式 $p$ 在 $[-2,2]^n$ 上的梯度上界 $G_p$、Hessian 谱范数上界 $H_p$ 与 Hessian Lipschitz 常数 $L_p$，引理 2.2 给出了一致扰动界：

$$\sup_{y\in[-1,1]^n}\left\|\nabla^2 q_h(y)-\nabla^2 p(y)\right\|_2 \le (L_p+6H_p+2G_p)h.$$

由 Weyl 不等式，只需取逆多项式大小的有理步长 $h=\min\{1/2, \gamma/\overline{C}_{\mathrm{err}}(p)\}$ 使误差不超过 $\frac{1}{2}\min\{\gamma_+,\gamma_-\}$，即可保证正实例仍强凸、负实例仍非凸。由于多项式次数 $d$ 固定（3 或 4），将 $\phi_h(y_i)$ 代入二项式展开仅产生 $O(n^d)$ 个有理指数项，编码长度严格受多项式控制，从而直接证得紧致对数坐标凸性的强 NP 难性（定理 3.1）。

**3. 对数曲率矩阵平移缩放：保证严格正性并使二阶曲率压制梯度外积负项**

对数-对数凸性要求 $g(y)=f(e^y)>0$ 且 $\nabla^2 \log g(y)\succeq 0$，等价于定义在正文式 (6) 的对数曲率矩阵半正定：

$$M_g(y)=g(y)\nabla^2 g(y)-\nabla g(y)\nabla g(y)^\top \succeq 0.$$

与普通 Hessian 不同，这里额外减去了一个半正定的秩一梯度外积项 $-\nabla g\nabla g^\top$，在正实例中可能把原本微弱的正曲率拉成负数；同时问题承诺要求正负实例在定义域上都严格大于零。本文在指数逼近 $q_h$ 之上构造 $g_h(y)=1+\varepsilon q_h(y)$：利用 $q_h$ 在盒域上的函数值界 $B_0$ 与梯度范数界 $B_1$，取逆多项式有理数 $\varepsilon \le \min\{1/(2B_0), \gamma_+/(4B_1^2)\}$。此时一方面 $g_h(y)\ge 1/2$ 自动满足严格正性承诺；另一方面 $M_{g_h}=\varepsilon g_h \nabla^2 q_h - \varepsilon^2 \nabla q_h \nabla q_h^\top$ 中，线性项按 $\varepsilon$ 缩放而破坏性的梯度外积项按 $\varepsilon^2$ 衰减。因此在正实例下 $\lambda_{\min}(M_{g_h}(y))\ge \varepsilon(\gamma_+/2-\varepsilon B_1^2)\ge \varepsilon\gamma_+/4>0$；在负实例下，因为 $-\varepsilon^2\nabla q_h\nabla q_h^\top \preceq 0$ 只会进一步压低最小特征值，原有的负曲率见证自动保留且更强，从而证明紧致对数-对数凸性的强 NP 难性（定理 3.2）。

**4. 耦合双指数全局化辅助项：全方向指数级主导盒域外曲率且不破坏内部负见证**

将盒域归约推广到全空间 $\mathbb{R}^n$ 的核心障碍在于：正实例仅保证了 $q$（或 $g_0$）在 $[-1,1]^n$ 内（对数）凸，一旦 $\|y\|_\infty>1$，高阶指数项可能产生任意大的负曲率。若简单添加对角型辅助函数 $\sum_i(e^{Ly_i}+e^{-Ly_i})$，当某一坐标 $|y_i|$ 很大时，快速增长的曲率只集中在 $e_i$ 方向，无法压制其他坐标方向上的负曲率。本文巧妙地将快速增长因子与单位指数因子跨坐标两两耦合，构造全局化辅助函数：

$$\Psi_L(y)=\sum_{i,j=1}^n (e^{Ly_i}+e^{-Ly_i})(e^{y_j}+e^{-y_j}) = \sum_{i,j=1}^n \sum_{s,t\in\{-1,1\}} e^{sLy_i+ty_j},\quad L>1.$$

引理 4.1 证明了 $\Psi_L$ 既是全局凸的也是全局对数凸的（因 $\log \Psi_L$ 是仿射函数的 log-sum-exp），且记 $R=\|y\|_\infty$ 时，不论哪个坐标取到最大值，通过配对 $t=\pm 1$ 两项都能把 $e^{LR}$ 的增长传递到所有 $e_j$ 方向，给出全方向谱下界 $\lambda_{\min}(\nabla^2 \Psi_L(y)) \ge 2e^{(L-1)R}$ 与 $\lambda_{\min}(M_{\Psi_L}(y)) \ge 4e^{2LR}$；同时其值、梯度、Hessian 与 $M_{\Psi_L}$ 的上界仅含多项式因子乘以 $e^{(L+1)R}$ 或 $e^{2(L+1)R}$。

在最终构造 $Q_L = q + \delta_L \Psi_L$（对数坐标）与 $G_L = g_0 + \delta_L \Psi_L$（对数-对数）时，先针对内盒 $[-1/2,1/2]^n$ 选取足够小的逆多项式权重 $\delta_L$，使辅助项在见证点处的扰动（以及对数-对数展开式 $M_{G_L}=M_{g_0}+\delta_L\mathcal{C}(g_0,\Psi_L)+\delta_L^2 M_{\Psi_L}$ 中的交叉项与二次项）至多抵消原有负曲率裕度的一半，从而保住负实例见证。接着在盒域外 $R\ge 1$ 区域，由于 $q$ 的指数 $\ell_1$ 范数满足 $D\le 2$，只需取 $L > D+1$ 且满足以 $(8/5)^L$ 或 $(64/25)^L$ 为左侧的指数不等式，就能在 $R=1$ 处让正主导项压过所有不利项（包括对数-对数情形的交叉项 $\mathcal{C}(g_0,\Psi_L)$、源项 $M_{g_0}$ 以及全局正性条件 $G_L(y)>0$），并且该比值随 $R$ 单调递增至无穷。关键在于所需整数仅满足 $L=O(\log n)$，使得 $\delta_L$ 的有理分子分母与新增的 $4n^2$ 个符号项式项均保持多项式编码规模，一举完成全局对数坐标凸性（定理 4.2）与全局对数-对数凸性（定理 4.3）的强 NP 难证明。

## 实验关键数据

### 主实验
本文为纯理论计算复杂性研究，无数值基准实验；下表汇总论文建立的六项核心强 NP 难定理及其归约路径。

| 目标识别问题 | 定义域类型 | 源问题 | 核心归约构造 | 结论与编码界 |
|---|---|---|---|---|
| 原变量凸性 (`Signomial-Convexity`) | 紧致盒域 $[1,2]^n \subset \mathbb{R}_{++}^n$ | CBGC（三次多项式） | 仿射双射 $T(x)=2x-3\mathbf{1}$ | 强 NP 难（定理 2.1），多项式编码 |
| 原变量凸性 (`Signomial-Convexity`) | 全局 $\mathbb{R}_{++}^{2n}$ | GQGC（四次多项式） | 线性满射 $f(u,v)=p(u-v)$ | 强 NP 难（定理 2.1），多项式编码 |
| 对数坐标凸性 (`Log-Coordinate-Convexity`) | 紧致盒域 $[-1,1]^n$ | CBGC（三次多项式） | 规范指数形变 $q_h=p\circ\Phi_h$ | 强 NP 难（定理 3.1），$h=1/\mathrm{poly}(n)$ |
| 对数-对数凸性 (`Log-Log-Convexity`) | 紧致盒域 $[-1,1]^n$（$f>0$） | CBGC（三次多项式） | 平移缩放 $g_h=1+\varepsilon q_h$ | 强 NP 难（定理 3.2），$\varepsilon=1/\mathrm{poly}(n)$ |
| 对数坐标凸性 (`Log-Coordinate-Convexity`) | 全局 $\mathbb{R}^n$ | GQGC（双边强化） | 叠加辅助项 $Q_L=q+\delta_L\Psi_L$ | 强 NP 难（定理 4.2），$L=O(\log n)$ |
| 对数-对数凸性 (`Log-Log-Convexity`) | 全局 $\mathbb{R}^n$（$f>0$） | GQGC（双边强化） | 叠加辅助项 $G_L=g_0+\delta_L\Psi_L$ | 强 NP 难（定理 4.3），$L=O(\log n)$ |

### 消融实验
以下理论机制对照表汇总各关键构造组件在维持强 NP 难与归约正确性中的定量角色。

| 构造组件 | 关键定量界 | 若缺失或替换的失效模式 |
|---|---|---|
| 双边间隙强化 GQGC（附录 A.1） | $\gamma_+=\gamma_-=\frac{1}{4K}$，见证 $\widehat{w}\in[-1/2,1/2]^n$ | 原始单边间隙 $\gamma_+=0$ 无法承受任何 $O(h)$ 逼近误差 |
| 规范指数形变 $\phi_h(t)=(e^{ht}-1)/h$ | $\|\nabla^2 q_h-\nabla^2 p\|_2 \le (L_p+6H_p+2G_p)h$ | 普通指数替换会扭曲 Hessian，无法保持曲率符号 |
| 平移缩放 $g_0=1+\varepsilon q_h$ | $g_0\ge 1/2$，正实例 $\lambda_{\min}(M_{g_0})\ge \varepsilon\gamma_+/4$ | 不缩放则 $g$ 可能非正，且 $-\nabla g\nabla g^\top$ 会破坏正实例凸性 |
| 耦合双指数 $\Psi_L(y)$（$4n^2$ 项） | $\lambda_{\min}(\nabla^2\Psi_L)\ge 2e^{(L-1)R}$，$\lambda_{\min}(M_{\Psi_L})\ge 4e^{2LR}$ | 简单对角和 $\sum_i(e^{Ly_i}+e^{-Ly_i})$ 在非主导坐标方向缺乏曲率 |
| 对数级增长指数 $L=O(\log n)$ | $(8/5)^L$ 与 $(64/25)^L$ 压制 $\mathrm{poly}(n,L)$ 项 | 若 $L$ 为多项式级则 $\delta_L$ 分母呈指数膨胀，失去强 NP 难性 |

### 关键发现
- 全部六项结果均为**强 NP 难**：即便所有有理系数与指数的分子分母都受输入规模的多项式限制，且正负曲率间隙为逆多项式量级，识别问题依然无法在多项式时间内求解（除非 $\mathrm{P}=\mathrm{NP}$）。
- 紧致盒域上的难解性与全局难解性并非平凡等价：正实例在盒域内凸并不保证盒域外凸，因此全局归约必须依赖专门设计的全方向指数主导辅助项 $\Psi_L$，且在内盒 $[-1/2,1/2]^n$ 与外域 $\|y\|_\infty\ge 1$ 之间形成严格的空间分离。
- 对数-对数凸性的全局归约比对数坐标凸性更苛刻：因为对数曲率矩阵 $M_g$ 对加法是非线性的，会产生交叉项 $\delta_L\mathcal{C}(g_0,\Psi_L)$，同时还需在正负两种情形下同步保证全局严格正性 $G_L(y)>0$，但通过选取 $L=O(\log n)$ 可以同时满足三条指数主导不等式。

## 亮点与洞察
- **以一阶泰勒结构打通多项式与符号项式**：用 $\phi_h(t)=(e^{ht}-1)/h$ 逼近恒等映射极其简洁，不仅把 $E_0,E_1,E_2$ 三类导数误差统一压成 $O(h)$，而且展开后天然是有理指数符号项式，避免了高阶逼近带来的编码爆炸。
- **耦合双指数 $\Psi_L$ 的“方向转移”技巧**：把 $e^{Ly_i}+e^{-Ly_i}$ 与 $e^{y_j}+e^{-y_j}$ 相乘并对所有 $(i,j)$ 求和，仅付出 $4n^2$ 项的微小代价，就让任意单坐标的逃逸增长转化为全空间所有方向的 Hessian 与对数曲率矩阵一致下界；这一技巧可迁移到其他指数族函数或非多项式函数的全局凸性/非负性归约。
- **空间分离（$1/2$ vs $1$）换取 $L=O(\log n)$ 的强 NP 难性**：将负见证压缩到 $[-1/2,1/2]^n$、外域接管推迟到 $\|y\|_\infty\ge 1$，使内盒上界增长底数 $e^{1/2}<5/3$ 严格小于外域下界增长底数 $e>8/3$，从而用 $(8/5)^L$ 的指数优势以对数级 $L$ 吞噬所有多项式常数，完美守住多项式编码界。
- **对数据驱动符号项式学习的现实警示**：当通过符号回归或方程学习拟合出符号项式后，不能指望通用算法自动检验它是否能转化为凸规划或几何规划；实践中要么在学习阶段施加 DGP 兼容的结构约束，要么依赖充分条件证书（如 SAGE / 相对熵松弛）。

## 局限与展望
- **仅给出最坏情况复杂度下界**：论文确立了一般符号项式的强 NP 难性，但并未给出在结构化子类（如稀疏支撑集、固定项数或低树宽交互图）上的可解性边界或固定参数可解（FPT）算法。
- **归约实例的指数与项数特征**：全局归约构造出的符号项式包含固定次数展开的 $O(n^4)$ 项及 $4n^2$ 个耦合项，且需要 $L=O(\log n)$ 的有理指数，未探讨当符号项式仅含极少负系数项（例如接近正项式 posynomial）时凸性识别是否仍难。
- **未来改进方向**：正如作者在结论中所指出的，下一步值得研究针对三类凸性的可靠且可高效验证的充分证书（sound certificates），以及基于相对熵或半定规划的系统可改进松弛层次，用于在实践中进行近似凸性认证。

## 相关工作与启发
- **vs Ahmadi et al. (2013) & Ahmadi and Hall (2020)**：前者证明四次多项式全局凸性及三次多项式盒域凸性为强 NP 难；本文将其结果升级为双边逆多项式间隙问题，并进一步克服了指数重参数化与外层对数带来的非线性曲率变化，首次完整覆盖符号项式的三类六种凸性识别问题。
- **vs Disciplined Geometric Programming (Agrawal et al., 2019; Boyd et al., 2007)**：DGP 通过原子库和复合语法规则“按构造保证”对数-对数凸性，但只能覆盖语法合规的子类；本文从反面证明，若脱离这种构造性语法，仅从任意给定（或数据拟合）的符号项式去事后识别对数-对数凸性在计算上是强 NP 难的。
- **vs SAGE 与相对熵松弛 (Chandrasekaran & Shah, 2016; Murray et al., 2021)**：现有符号项式优化理论主要关注非负性证书与全局优化松弛层次，而非凸性识别复杂度；本文补齐了凸性识别侧的复杂度拼图，同时也为基于 SAGE 思想构造凸性充分证书提供了直接动机。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统确立符号项式三种凸性在紧致与全局场景下的全部六项强 NP 难结果，填补了优化理论中的基础复杂度空白。
- 实验充分度: ⭐⭐⭐⭐☆ 纯理论证明论文，所有定理、引理与显式常数界（含附录完整定量证明）推导严密自洽，无实验验证需求。
- 写作质量: ⭐⭐⭐⭐⭐ 结构极为清晰，从间隙凸性框架、局部指数逼近到全局耦合辅助项层层递进，直观解释与严格界限结合得非常流畅。
- 价值: ⭐⭐⭐⭐⭐ 对符号项式优化、规范几何规划及科学方程学习给出了清晰的理论边界，明确指出应转向结构化子类或充分认证层次。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Bilevel Optimization with Lower-Level Uniform Convexity: Theory and Algorithm](../../ICLR2026/optimization/bilevel_optimization_with_lower-level_uniform_convexity_theory_and_algorithm.md)
- [\[ICLR 2026\] Πnet: Optimizing Hard-Constrained Neural Networks with Orthogonal Projection Layers](../../ICLR2026/optimization/pinet_optimizing_hard-constrained_neural_networks_with_orthogonal_projection_lay.md)
- [\[ICLR 2027\] Muon with Finite Newton–Schulz: The Smoothing Benefit in Nonsmooth Nonconvex Optimization](muon_with_finite_newtonschulz_the_smoothing_benefit_in_nonsmooth_nonconvex_optim.md)
- [\[ICLR 2027\] e-means: Outperforming k-means (in one-tenth the epochs)](e-means_outperforming_k-means_in_one-tenth_the_epochs.md)
- [\[ICLR 2027\] Stochastic Non-Smooth Convex Optimization with Unbounded Gradients](stochastic_non-smooth_convex_optimization_with_unbounded_gradients.md)

</div>

<!-- RELATED:END -->
