---
title: >-
  [论文解读] From Switching to Dynamic Regret: A Simple Reduction via Unbiased Random Sequences
description: >-
  [ICLR 2027][优化/理论][动态遗憾] 本文通过构造“逐轮无偏、方差受控且切换次数少”的辅助随机比较器序列，结合扩大可行域上的光滑代理损失，将非平稳在线凸优化中的动态遗憾最小化黑盒规约到切换遗憾最小化，以极简框架在一般凸、强凸和指数凹三类损失上均取得（对数因子意义下）极小极大最优的动态遗憾界，并将强凸与指数凹损失的维度依赖分别改进至与维度无关和 $d^{2/3}$。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "动态遗憾"
  - "切换遗憾"
  - "在线凸优化"
  - "无偏随机序列"
  - "黑盒规约"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Switching to Dynamic Regret: A Simple Reduction via Unbiased Random Sequences

**会议**: ICLR 2027  
**arXiv**: [2609.20968](https://arxiv.org/abs/2609.20968)  
**OpenReview**: [https://openreview.net/forum?id=WDdONsxZOk](https://openreview.net/forum?id=WDdONsxZOk)  
**领域**: 优化/理论  
**关键词**: 动态遗憾, 切换遗憾, 在线凸优化, 无偏随机序列, 黑盒规约  
**网页版**: [https://papernotes.org/ICLR2027/optimization/from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence/](https://papernotes.org/ICLR2027/optimization/from_switching_to_dynamic_regret_a_simple_reduction_via_unbiased_random_sequence/)  

## 一句话总结
本文通过构造“逐轮无偏、方差受控且切换次数少”的辅助随机比较器序列，结合扩大可行域上的光滑代理损失，将非平稳在线凸优化中的动态遗憾最小化黑盒规约到切换遗憾最小化，以极简框架在一般凸、强凸和指数凹三类损失上均取得（对数因子意义下）极小极大最优的动态遗憾界，并将强凸与指数凹损失的维度依赖分别改进至与维度无关和 $d^{2/3}$。

## 研究背景与动机
在非平稳在线凸优化（OCO）中，动态遗憾（dynamic regret）衡量在线学习器相对于任意时变比较器序列 $\mathbf{u}_{1:T}$ 的累积损失差距，通常用路径长度 $P_T = \sum_{t=2}^{T}\|\mathbf{u}_t - \mathbf{u}_{t-1}\|_2$ 刻画环境或目标的变化程度。对于一般凸损失，Zhang 等人（2018a）通过 Hedge 聚合多个 OGD 实例，已经给出了最优的 $\mathcal{O}(\sqrt{T(1+P_T)})$ 界；但一旦引入强凸或指数凹等曲率结构，现有达到最优 $T^{1/3}P_T^{2/3}$ 速率的方法往往付出沉重的分析或计算代价。例如，Baby 和 Wang（2021, 2022）依赖对离线最优比较器序列 KKT 条件的精细分段分析，即便如此，其在强凸和指数凹损失下仍分别遗留 $d^{2/3}$ 和 $d^{10/3}$ 的维度依赖；而 Zhang 等人（2025）虽然基于可混合性（mixability）将指数凹损失的维度依赖降到线性 $d$，但算法每轮需要对受约束高斯混合分布做 KL 投影，计算开销极大且难以工程实现。

另一方面，切换遗憾（switching regret）是动态遗憾的一个特例——比较器仅允许在分段常值序列上切换有限次，且近年来已出现计算高效的最优算法（如一般凸下的 RESET 与强凸/指数凹下的 IRESET）。既然如此，一个自然的问题是：能否直接用分段常值序列逼近任意 $\mathbf{u}_{1:T}$，把动态遗憾规约到切换遗憾？作者首先剖析了这条路线上最直观的“确定性分段逼近”方案：当比较器漂移超过容差 $\varepsilon$ 时才切换，虽然可以把切换次数压到 $P_T/\varepsilon$，但逼近误差只能靠 Lipschitz 连续性给出线性界 $\mathcal{O}(GT\varepsilon)$。两者折中后，强凸损失下只能得到次优的 $\widetilde{\mathcal{O}}(\sqrt{TP_T})$，无法触及最优的 $T^{1/3}P_T^{2/3}$ 速率。

突破口在于消除逼近误差中的一阶线性项。只要构造出一条在扩大可行域上“每轮期望恰好等于真实比较器”的随机分段常值序列，再把原损失替换为具有二阶光滑上界的代理损失，逼近误差的一阶梯度项就会在期望意义下自动抵消，只留下与方差 $\varepsilon^2$ 成正比的二阶项 $\mathcal{O}(HT\varepsilon^2)$。**核心 idea：利用仅存在于理论分析中的无偏随机辅助序列与扩大可行域上的光滑代理损失，将动态遗憾分解为“期望切换遗憾 + 方差可控的二阶逼近误差”，从而直接把任意现有切换遗憾算法作为黑盒，在三类凸损失上统一实现计算高效且维度更优的极小极大最优动态遗憾界。**

## 方法详解

### 整体框架
整个框架分为“在线运行侧”与“理论规约侧”两部分，两者高度解耦。在在线运行侧（Algorithm 1），学习器并不需要生成辅助随机序列，也不需要提前知道路径长度 $P_T$ 或容差参数 $\varepsilon$：它只需根据损失类型选定一个扩大后的欧氏球域 $\mathcal{Y} \supseteq \mathcal{X}$ 和对应的黑盒切换遗憾算法 $\mathcal{L}$；每轮从 $\mathcal{L}$ 读取扩大域上的预测 $\mathbf{y}_t \in \mathcal{Y}$，投影回原可行域 $\mathcal{X}$ 得到实际决策 $\mathbf{x}_t = \Pi_{\mathcal{X}}(\mathbf{y}_t)$ 并观测梯度 $\nabla f_t(\mathbf{x}_t)$，随后基于梯度修正构造光滑代理损失 $\ell_t$ 喂回给 $\mathcal{L}$ 更新。在理论规约侧（Theorem 2），针对任意真实比较器序列 $\mathbf{u}_{1:T}$，分析中引入一条取值于 $\mathcal{Y}$ 的无偏随机序列 $\mathbf{V}_{1:T}$，把代理损失的动态遗憾拆成对 $\mathbf{V}_{1:T}$ 的期望切换遗憾与 $\mathcal{O}(HT\varepsilon^2)$ 逼近误差，优化仅出现在分析中的 $\varepsilon$ 即可直接继承黑盒算法的切换遗憾界。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["黑盒切换遗憾算法 L<br/>在扩大域 Y 输出预测 y_t"] --> B["光滑代理损失与梯度修正<br/>投影得 x_t 并构造 H-光滑代理损失 l_t"]
    B -->|"每轮反馈 l_t 更新 L"| A
    B -->|"理论分析：l_t 遗憾上界原损失遗憾"| C["无偏随机辅助序列构造<br/>为任意 u_1:T 构造无偏、低方差 V_1:T"]
    C --> D["黑盒切换遗憾规约与实例化<br/>平衡期望切换遗憾与二阶逼近误差"]
```

### 关键设计

**1. 光滑代理损失与梯度修正：把域外预测的遗憾拉回原域并保证二阶光滑上界**

由于辅助随机序列在更新时可能超出原可行域 $\mathcal{X} \subseteq B(\mathbf{0}, R)$（落在 $\mathcal{Y} = B(\mathbf{0}, 2R)$ 内），直接把切换遗憾算法跑在 $\mathcal{X}$ 上无法覆盖 $\mathbf{V}_{1:T}$；反之，若只在 $\mathcal{Y}$ 上跑算法，又需要保证投影决策 $\mathbf{x}_t = \Pi_{\mathcal{X}}(\mathbf{y}_t)$ 在原损失 $f_t$ 下的动态遗憾能被 $\mathbf{y}_t$ 在代理损失 $\ell_t$ 下的动态遗憾控制。本文采用 Cutkosky（2020）的梯度修正技术，沿 $\mathbf{x}_t$ 指向 $\mathbf{y}_t$ 的单位方向 $\mathbf{n}_t$ 剔除朝向域外造成不利影响的负内积分量，得到修正梯度 $\mathbf{h}_t = \nabla f_t(\mathbf{x}_t) - \mathbf{1}\{c_t < 0\}c_t \mathbf{n}_t$（其中 $c_t = \langle \nabla f_t(\mathbf{x}_t), \mathbf{n}_t \rangle$），再针对三类损失分别构造代理损失：
- 对 $\lambda$-强凸损失，取 $\ell_t^{sc}(\mathbf{y}) = \langle \mathbf{h}_t, \mathbf{y}-\mathbf{y}_t \rangle + \frac{\lambda}{2}\|\mathbf{y}-\mathbf{x}_t\|_2^2$，在扩大域 $\mathcal{Y} = B(\mathbf{0}, 4G/\lambda)$ 上保持 $\lambda$-强凸与 $\lambda$-光滑（$H=\lambda$），且梯度范数不超过 $9G$；
- 对 $\alpha$-指数凹损失，取 $\ell_t^{\mathrm{exp}}(\mathbf{y}) = \langle \mathbf{h}_t, \mathbf{y}-\mathbf{y}_t \rangle + \frac{\beta}{2}\langle \mathbf{h}_t, \mathbf{y}-\mathbf{y}_t \rangle^2$，其中 $\beta = \min\{1/(32GR), \alpha/2\}$，在 $\mathcal{Y} = B(\mathbf{0}, 1/(16\beta G))$ 上保持 $\beta/4$-指数凹与 $\beta G^2$-光滑（$H=\beta G^2$），梯度范数不超过 $\frac{9}{8}G \le \sqrt{2}G$；
- 对一般凸损失，取线性代理损失 $\ell_t^{cov}(\mathbf{y}) = \langle \mathbf{h}_t, \mathbf{y}-\mathbf{y}_t \rangle$，在 $\mathcal{Y} = B(\mathbf{0}, 2R)$ 上满足 $H=0$（即二阶光滑项完全消失），归一化到 $[0,1]$ 后即可送入切换遗憾算法。

上述三种代理损失均同时满足原遗憾上界不等式 $f_t(\mathbf{x}_t) - f_t(\mathbf{u}) \le \ell_t(\mathbf{y}_t) - \ell_t(\mathbf{u})$（对所有 $\mathbf{u} \in \mathcal{X}$）以及 $H$-光滑性，既保留了原损失可供黑盒算法利用的曲率，又为后续消去一阶逼近误差铺平了道路。

**2. 无偏随机辅助序列构造：用随机过冲补偿低更新概率，将逼近误差从一阶压到二阶**

确定性分段逼近之所以次优，根源在于它为了减少切换而容忍了至多 $\varepsilon$ 的确定性偏移，导致逼近误差在 $\varepsilon$ 上呈线性增长 $\mathcal{O}(GT\varepsilon)$。为消除线性项，作者在 Lemma 1 中为任意比较器序列 $\mathbf{u}_{1:T}$ 与任意容差 $0 < \varepsilon \le R$ 构造了一条马尔可夫式的随机序列 $\mathbf{V}_{1:T}$：初始化 $\mathbf{V}_1 = \mathbf{u}_1$；在第 $t \ge 2$ 轮，记单步位移 $\bm{\delta}_t = \mathbf{u}_t - \mathbf{u}_{t-1}$、步长 $\Delta_t = \|\bm{\delta}_t\|_2$，设更新概率 $p_t = \min\{1, \Delta_t / \varepsilon\}$，独立于历史随机性按如下规则更新：

$$\mathbf{V}_t = \begin{cases} \mathbf{u}_{t-1} + \bm{\delta}_t / p_t, & \text{以概率 } p_t, \\ \mathbf{V}_{t-1}, & \text{以概率 } 1 - p_t. \end{cases}$$

当比较器只移动了很小的距离（$0 < \Delta_t < \varepsilon$）时，$\mathbf{V}_t$ 以大概率 $1 - \Delta_t/\varepsilon$ 保持不动（不产生切换），而一旦以小概率 $p_t$ 触发更新，就沿 $\bm{\delta}_t$ 方向放大 $1/p_t$ 倍、直接跳到距 $\mathbf{u}_{t-1}$ 为 $\varepsilon$ 处（因此可能落在扩大球 $\mathcal{Y} = B(\mathbf{0}, 2R)$ 中）。这种“低频更新 + 逆概率过冲”的设计带来三条极干净的性质：每轮严格无偏 $\mathbb{E}[\mathbf{V}_t] = \mathbf{u}_t$；由递推 $W_t = (1-p_t)W_{t-1} + \frac{1-p_t}{p_t}\Delta_t^2 \le (1-p_t^2)\varepsilon^2 \le \varepsilon^2$ 可归纳证明每轮方差一致受控于 $\mathbb{E}[\|\mathbf{V}_t - \mathbf{u}_t\|_2^2] \le \varepsilon^2$；期望切换次数满足 $\mathbb{E}[J(\mathbf{V}_{1:T})] \le \sum_{t=2}^T p_t \le P_T/\varepsilon$。结合代理损失的 $H$-光滑展开，一阶项 $\langle \nabla \ell_t(\mathbf{u}_t), \mathbb{E}[\mathbf{V}_t - \mathbf{u}_t] \rangle$ 恰好为零，总逼近误差立刻从 $\mathcal{O}(GT\varepsilon)$ 锐减为 $\frac{HT\varepsilon^2}{2}$。

**3. 黑盒切换遗憾规约与实例化：统一分析模板直接继承前沿切换遗憾界**

将上述两块拼装起来，Theorem 2 给出对任意切换遗憾学习器都成立的统一规约不等式：若学习器对任意含 $J$ 次切换的比较器序列保证切换遗憾上界 $\Phi(T, J)$，则代理损失上的动态遗憾满足

$$\sum_{t=1}^{T}\bigl[\ell_t(\mathbf{y}_t) - \ell_t(\mathbf{u}_t)\bigr] \le \mathbb{E}\bigl[\Phi(T, J(\mathbf{V}_{1:T}))\bigr] + \frac{HT\varepsilon^2}{2}.$$

这里期望仅对分析用的辅助随机性取均值，算法输出与损失序列均保持固定。因为 $\varepsilon$ 只在证明最后选取最优值 $\varepsilon_*$（若 $\varepsilon_*$ 超出域半径上限，直接用原域直径给出平凡上界并证明其仍受同阶表达式控制），所以算法本身完全无需知晓 $P_T$。将现有切换遗憾算法作为黑盒直接代入，即可立刻收获三类损失的最优动态遗憾界：强凸损失配 IRESET-OGD（Yang et al., 2026）得 $\widetilde{\mathcal{O}}(T^{1/3}P_T^{2/3})$，彻底消除维度依赖；指数凹损失配 IRESET-ONS（Yang et al., 2026）得 $\widetilde{\mathcal{O}}(d^{2/3}T^{1/3}P_T^{2/3})$，且维度依赖完全由黑盒算法本身决定、规约本身不额外引入任何 $d$ 因子；一般凸损失配 RESET（Pasteris et al., 2024）且因 $H=0$ 直接令 $\varepsilon=R$，由 Jensen 不等式即得 $\mathcal{O}(\sqrt{T(1+P_T)})$。

## 实验关键数据

### 主实验
本文为纯理论与算法框架论文，未包含数值仿真实验；核心实证以跨方法理论遗憾界与计算高效性对比（原文 Table 1）呈现。下表汇总了本文规约框架与既有代表性动态遗憾方法在三类凸损失下的遗憾界对比：

| 方法 | 一般凸 (cvx) | 强凸 (str-cvx) | 指数凹 (exp-concave) | 计算高效 |
|------|-------------|----------------|----------------------|----------|
| Zhang et al. (2018a) | $\mathcal{O}(\sqrt{T(1+P_T)})$ | – | – | 是 |
| Baby and Wang (2021) | – | $\widetilde{\mathcal{O}}(d^{7/3}T^{1/3}P_T^{2/3})$ | $\widetilde{\mathcal{O}}(d^{23/6}T^{1/3}P_T^{2/3})$ | 是 |
| Baby and Wang (2022) | – | $\widetilde{\mathcal{O}}(d^{2/3}T^{1/3}P_T^{2/3})$ | $\widetilde{\mathcal{O}}(d^{10/3}T^{1/3}P_T^{2/3})$ | 是 |
| Zhang et al. (2025) | – | – | $\widetilde{\mathcal{O}}(dT^{1/3}P_T^{2/3})$ | 否（需高斯混合 KL 投影） |
| **本文（Algorithm 1）** | **$\mathcal{O}(\sqrt{T(1+P_T)})$** | **$\widetilde{\mathcal{O}}(T^{1/3}P_T^{2/3})$** | **$\widetilde{\mathcal{O}}(d^{2/3}T^{1/3}P_T^{2/3})$** | **是** |

### 消融实验
原文在 Section 3.2、Footnote 1 与 Section 4.1–4.3 中对规约的关键组件选择（确定性序列 vs 无偏随机序列、强自适应遗憾学习器 vs 切换遗憾学习器）以及三类损失的完整实例化配置进行了系统理论对比：

| 规约配置 / 实例化方案 | 扩大域 $\mathcal{Y}$ 与光滑常数 $H$ | 黑盒学习器 $\mathcal{L}$ | 最终动态遗憾界 | 说明 |
|----------------------|------------------------------------|--------------------------|----------------|------|
| 确定性分段序列（强凸基线） | 原域 $\mathcal{X}$（无光滑代理） | IRESET-OGD | $\widetilde{\mathcal{O}}(\sqrt{TP_T})$ | 逼近误差 $\mathcal{O}(GT\varepsilon)$ 为一阶线性，导致次优 |
| 确定性分段序列（一般凸 / 指数凹） | 原域 $\mathcal{X}$ | RESET / IRESET-ONS | $\mathcal{O}(T^{2/3}P_T^{1/3})$ / $\widetilde{\mathcal{O}}(\sqrt{dTP_T})$ | 同样因一阶逼近误差而全面次优 |
| 强自适应遗憾学习器（一般凸替代） | $B(\mathbf{0}, 2R)$，$H=0$ | $\mathcal{O}(\sqrt{|\mathcal{I}|}\log T)$ 强自适应算法 | $\mathcal{O}(\sqrt{T(1+P_T)}\log T)$ | 比切换遗憾学习器多出一个 $\log T$ 因子 |
| 本文：一般凸实例化（Theorem 5） | $B(\mathbf{0}, 2R)$，$H=0$ | RESET | $\mathcal{O}(G\sqrt{T(R^2+RP_T)})$ | 逼近误差为零，取 $\varepsilon=R$ 即达最优 |
| 本文：强凸实例化（Theorem 3） | $B(\mathbf{0}, 4G/\lambda)$，$H=\lambda$ | IRESET-OGD | $\mathcal{O}\!\left(\frac{G^2}{\lambda}(1+\log T) + \left(\frac{G^4TP_T^2}{\lambda}\right)^{1/3}(1+\log T)^{4/3}\right)$ | 彻底消除维度 $d$ 依赖 |
| 本文：指数凹实例化（Theorem 4） | $B(\mathbf{0}, 1/(16\beta G))$，$H=\beta G^2$ | IRESET-ONS | $\mathcal{O}\!\left(\frac{d}{\beta}(1+\log T) + \left(\frac{d^2G^2TP_T^2}{\beta}\right)^{1/3}(1+\log T)^{4/3}\right)$ | 维度依赖由 $d$ 降至 $d^{2/3}$ 且避免 KL 投影 |

### 关键发现
- **无偏性是跃升速率的决定性因素**：从确定性分段逼近换成无偏随机序列后，期望切换次数仍保持 $\mathcal{O}(P_T/\varepsilon)$ 不变，但逼近误差从 $\mathcal{O}(GT\varepsilon)$ 降阶为 $\mathcal{O}(HT\varepsilon^2)$，这才使强凸与指数凹损失的遗憾速率从 $T^{1/2}P_T^{1/2}$ 跃升至极小极大最优的 $T^{1/3}P_T^{2/3}$。
- **切换遗憾学习器优于直接套用强自适应学习器**：虽然强自适应遗憾界也能推出切换遗憾界，但在一般凸损失下会多引入一个 $\log T$ 因子（见 Footnote 1），而直接使用 RESET 可实现无额外对数因子的紧界。
- **维度依赖完全解耦于规约本身**：在强凸和指数凹情形下，规约过程本身不产生任何额外的维度因子 $d$；指数凹的 $d^{2/3}$ 仅源于黑盒算法 IRESET-ONS 的切换遗憾对 $d$ 的线性依赖经 $2/3$ 次幂折中后的结果，未来任何更优的切换遗憾算法均可无痛插拔并自动改进动态遗憾界。

## 亮点与洞察
- **“只用于分析的随机化”将算法与证明彻底解耦**：Lemma 1 构造的无偏随机序列 $\mathbf{V}_{1:T}$ 与最优容差 $\varepsilon_*$ 仅出现在遗憾上界的推导中，实际算法每轮只需运行单一黑盒切换遗憾学习器并做一次向 $\mathcal{X}$ 的欧氏投影。这既免除了对未知 $P_T$ 的参数搜索，又避免了维护多尺度专家或复杂分布投影。
- **逆概率过冲 + 扩大可行域的精巧配合**：为了让小步长移动时的低频更新保持无偏，$\mathbf{V}_t$ 必然会以距离 $\varepsilon$ 发生过冲从而越出原域 $\mathcal{X}$；作者没有强行把 $\mathbf{V}_t$ 截断回 $\mathcal{X}$（那样会破坏无偏性），而是直接将黑盒学习器放在两倍半径的球 $\mathcal{Y}=B(\mathbf{0}, 2R)$ 上，并用 Cutkosky 的梯度修正把域外代理遗憾安全拉回原域。这种“分析放宽域 + 运行投影修正”的组合非常优雅。
- **高度模块化的黑盒思想可迁移性强**：任何依赖分段常值或低切换结构、同时存在曲率或二阶光滑性的非平稳在线学习问题（例如非平稳 Bandit、在线控制或带切换代价的在线决策），都可以尝试借用 Lemma 1 的无偏随机平滑序列，把连续变化目标规约到离散切换问题。

## 局限与展望
- **完全缺乏实验验证**：论文是纯理论工作，没有在合成或真实非平稳在线优化任务上对比 Algorithm 1 与既有动态遗憾算法（如 Ader、Baby & Wang 2022 等）的实际遗憾曲线、常数因子与运行耗时。
- **强凸与指数凹界中仍含多对数因子**：由于 IRESET 的切换遗憾界带有 $\log^2 T$ 因子，经规约折中后 Theorem 3 和 Theorem 4 中带有 $(1+\log T)^{4/3}$ 因子，仅在对数因子意义下匹配下界；此外，指数凹情形的 $\beta = \min\{1/(32GR), \alpha/2\}$ 和强凸情形放大 4 倍的球域半径带来了较大的常数因子（如梯度上界放大到 $9G$）。
- **依赖已知全局参数与欧氏投影**：算法初始化需要已知 $R$、$G$ 及曲率参数（$\lambda$ 或 $\alpha$），且在一般凸/强凸/指数凹三种情形下需按损失类型预先选定对应的代理损失与黑盒学习器；未来可探索能否结合“通用在线学习（universal OCO）”思想，做到单一算法在未知曲率类型时同时自适应三类损失，或进一步推广至无投影（projection-free）与强盗反馈（bandit feedback）场景。

## 相关工作与启发
- **vs Baby and Wang (2021, 2022)**：二者通过精细分析离线最优比较器序列的 KKT 条件，在强凸和指数凹损失下分别将动态遗憾推进到 $\widetilde{\mathcal{O}}(d^{2/3}T^{1/3}P_T^{2/3})$ 和 $\widetilde{\mathcal{O}}(d^{10/3}T^{1/3}P_T^{2/3})$；本文完全绕开了复杂的 KKT 离线分析，仅凭 1 页不到的无偏随机序列构造与黑盒规约，就将两类损失的维度依赖分别压到与 $d$ 无关和 $d^{2/3}$。
- **vs Zhang et al. (2025)**：该工作基于可混合性分析将指数凹损失的动态遗憾维度依赖降到了 $\widetilde{\mathcal{O}}(dT^{1/3}P_T^{2/3})$，但需要向受约束高斯混合分布做计算不可行的 KL 投影；本文不仅把维度依赖进一步从 $d$ 改进到 $d^{2/3}$，而且只需运行现成的 IRESET-ONS 加一次普通欧氏投影，兼顾了更紧的界与计算高效性。
- **vs Pasteris et al. (2024) & Yang et al. (2026)**：这两项工作分别在一般凸（RESET）以及强凸/指数凹（IRESET）损失下建立了紧的切换遗憾界；本文并未改动它们的内部更新规则，而是通过无偏随机序列与光滑代理损失搭起了一座桥梁，把切换遗憾领域的进展直接转化为动态遗憾的最优结果。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 用“仅存在于分析中的无偏随机过冲序列 + 扩大域光滑代理损失”打通切换遗憾到动态遗憾的最优黑盒规约，思路极其精炼且出人意料。
- 实验充分度: ⭐⭐⭐ 纯理论论文，定理与附录证明完整严谨，但缺少数值仿真实验展示实际常数与运行效率。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑层层递进，先剖析确定性规约的失败再自然引出无偏随机化，证明干净易读。
- 价值: ⭐⭐⭐⭐⭐ 同时在一般凸、强凸、指数凹三类损失上统一达到最优动态遗憾并刷新维度依赖，且为未来切换遗憾算法提供了即插即用的动态遗憾转化接口。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Constant Regret in Finite Games via Higher-Order Optimism](constant_regret_in_finite_games_via_higher-order_optimism.md)
- [\[ICLR 2027\] Muon is Not That Special: Random or Inverted Spectra Work Just as Well](muon_is_not_that_special_random_or_inverted_spectra_work_just_as_well.md)
- [\[ICML 2025\] Revisiting Unbiased Implicit Variational Inference](../../ICML2025/optimization/revisiting_unbiased_implicit_variational_inference.md)
- [\[NeurIPS 2025\] The Rich and the Simple: On the Implicit Bias of Adam and SGD](../../NeurIPS2025/optimization/the_rich_and_the_simple_on_the_implicit_bias_of_adam_and_sgd.md)
- [\[ICLR 2026\] Local Entropy Search over Descent Sequences for Bayesian Optimization](../../ICLR2026/optimization/local_entropy_search_over_descent_sequences_for_bayesian_optimization.md)

</div>

<!-- RELATED:END -->
