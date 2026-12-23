---
title: >-
  [论文解读] Extending SSMs with the Exponentially Weighted Signature
description: >-
  [ICLR 2027][时间序列][状态空间模型] 本文提出指数加权签名（EWS），将连续时间状态空间模型（SSM）与路径签名统一为同一线性受控微分方程框架，在保持群元结构、通用逼近性与并行扫描的同时，通过可学习任意矩阵生成元、因果时钟和高阶截断深度显著扩展了 SSM 的表达能力，并在长时序分类、回归预测和形式语言状态追踪上取得领先表现。
tags:
  - "ICLR 2027"
  - "时间序列"
  - "状态空间模型"
  - "路径签名"
  - "指数加权签名"
  - "受控微分方程"
  - "长序列建模"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/time_series/extending_ssms_with_the_exponentially_weighted_signature/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/time_series/extending_ssms_with_the_exponentially_weighted_signature/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Extending SSMs with the Exponentially Weighted Signature

**会议**: ICLR 2027  
**arXiv**: [2603.19198](https://arxiv.org/abs/2603.19198)  
**OpenReview**: [https://openreview.net/forum?id=8vm8TVPHjv](https://openreview.net/forum?id=8vm8TVPHjv)  
**代码**: [https://github.com/alexandre-bloch/exponentially-weighted-signature](https://github.com/alexandre-bloch/exponentially-weighted-signature)  
**领域**: 时间序列  
**关键词**: 状态空间模型, 路径签名, 指数加权签名, 受控微分方程, 长序列建模  
**网页版**: [https://papernotes.org/ICLR2027/time_series/extending_ssms_with_the_exponentially_weighted_signature/](https://papernotes.org/ICLR2027/time_series/extending_ssms_with_the_exponentially_weighted_signature/)  

## 一句话总结
本文提出指数加权签名（EWS），将连续时间状态空间模型（SSM）与路径签名统一为同一线性受控微分方程框架，在保持群元结构、通用逼近性与并行扫描的同时，通过可学习任意矩阵生成元、因果时钟和高阶截断深度显著扩展了 SSM 的表达能力，并在长时序分类、回归预测和形式语言状态追踪上取得领先表现。

## 研究背景与动机
状态空间模型（SSM）因状态更新呈线性、训练可并行且推理内存恒定，已成为长序列建模的核心架构。从连续时间视角看，无论是 S4、S5、LinOSS、D-LinOSS 等线性时不变（LTI）SSM，还是 Mamba 系列选择性 SSM，本质上都属于受输入驱动的线性受控微分方程（Linear CDE）。而任何线性 CDE 的背后都对应着驱动路径的签名（Signature）——即按阶数分级的迭代积分。路径签名的线性泛函在紧致路径空间上具有通用逼近性，是强大的连续时间特征映射。

然而，这两条技术路线各自卡在对称的短板上。传统路径签名没有可学习参数，对整段历史一视同仁，缺乏长序列训练至关重要的衰减记忆（fading memory）机制；此前尝试引入遗忘的指数衰减记忆签名（EFM）则仅限于固定正实对角衰减率与时间时钟，无法表达振荡滤波或高阶多项式记忆。反观现有 SSM，虽然具备可学习的遗忘动态，但本质上只停留在迭代积分的一阶（depth 1）：单层内对输入路径是线性的，必须堆叠多层与非线性激活才能捕获通道或跨时刻的高阶交互；同时，LTI SSM 缺乏重参数化不变性，而主流选择性 SSM（如 Mamba）受限于对角转移矩阵与标量门控，在需要负特征值或无衰减旋转的形式语言状态追踪任务上力不从心。

本文的切入角度是打通线性 CDE 的代数理论与 SSM 的实用设计，在迭代积分的每一个增量上直接施加由可学习矩阵生成元和广义因果时钟驱动的矩阵指数加权，从而把经典签名、EFM 以及各类 LTI/选择性 SSM 纳入同一个连续时间层中。**核心 idea：提出指数加权签名（EWS），通过可学习提升矩阵、任意矩阵生成元（支持旋转块与 Jordan 块）、因果时钟及高阶截断深度扩展一阶 SSM，并在满足修正 Chen 恒等式的前提下保留群元性质、通用逼近性与并行结合扫描能力。**

## 方法详解

### 整体框架
EWS 层接收由离散观测构造的连续有界变差路径（如分段线性插值或其积分路径），先由可学习的因果时钟计算随输入演化的流逝时钟时间，再通过可学习提升矩阵把输入维度映射到隐空间，并利用矩阵生成元的指数流对各阶迭代积分中的路径增量进行全局终端锚定加权。计算上，序列按观测区间切分后由修正 Chen 恒等式执行并行结合扫描，输出截断至深度 $N$ 的分级张量状态；单层 EWS 可直接接线性读出用于分类，也可配以按深度独立的分级归一化与残差前馈网络堆叠为深层 EWS Block。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["观测序列<br/>构造有界变差路径 X"] --> B["因果时钟机制<br/>计算非递减/可停止时钟增量"]
    A --> C["谱结构与 Jordan 块生成元<br/>可学习提升 B 与矩阵生成元 A"]
    B --> D["指数加权签名与线性 CDE 构造<br/>各区间局部 N 阶加权迭代积分"]
    C --> D
    D --> E["修正 Chen 恒等式并行扫描<br/>(r1,S1)★(r2,S2) 结合律归约"]
    E --> F["分级归一化与线性读出 / 残差块<br/>输出序列或分类结果"]
```

### 关键设计

**1. 指数加权签名与线性 CDE 构造：将衰减记忆引入迭代积分**

为解决经典签名无衰减记忆、而 Volterra 签名因采用局部相邻顶点加权而破坏群元结构的问题，本文定义 EWS 时将每个积分顶点的增量统一锚定到终端时钟时刻 $t$。给定生成元 $A \in \mathbb{R}^{m\times m}$、提升矩阵 $B \in \mathbb{R}^{m\times d}$ 和因果时钟 $\theta$，路径 $X$ 在区间 $[s,t]$ 上的第 $n$ 阶 EWS 定义为：

$$S_{\mathbb{A}}(X;\theta)_{s,t}^{(n)} = \int_{s < t_1 < \cdots < t_n < t} \big(e^{-(\theta_t - \theta_{t_1})A} B dX_{t_1}\big) \otimes \cdots \otimes \big(e^{-(\theta_t - \theta_{t_n})A} B dX_{t_n}\big)$$

当 $A=0$ 且 $B=I$ 时它退化为经典路径签名；当 $A$ 为正实对角阵、$B=I$ 且采用时间时钟时则退化为 EFM。在张量代数上引入流算子 $D_A^r(v_1 \otimes \cdots \otimes v_n) = (e^{-rA}v_1) \otimes \cdots \otimes (e^{-rA}v_n)$ 及其诱导导子 $\Lambda_A$ 后，EWS 恰好是线性受控微分方程 $dS_{s,t} = -\Lambda_A S_{s,t} d\theta_t + S_{s,t} \otimes B dX_t$ 的唯一解，从而天然属于结构化线性 CDE（SLiCE）。更重要的是，固定终端时刻 $t$ 使得区间 $[s,t]$ 上的 EWS 等价于一条重加权路径的经典签名，因此完整保留了群元（group-like）结构与洗牌积（shuffle product）性质：一阶坐标的任意 $N$ 次多项式都能线性表示为截断深度 $N$ 内的 EWS 坐标，单层即可实现非线性交互，并在分离路径时具备通用逼近性。相比自由参数 SLiCE 所需的 $\mathcal{O}(dK)$ 参数量（$K=\sum_{n\le N}m^n$），EWS 生成全部 $K$ 维状态仅需 $\mathcal{O}(m^2+dm)$ 甚至 $\mathcal{O}(m+dm)$ 参数，且在正定生成元下各阶范数有与序列长度无关的阶乘上界 $C^n/n!$。

**2. 谱结构与 Jordan 块生成元：超越对角衰减的振荡与多项式记忆核**

一阶 EWS 的积分核为 $e^{-(\theta_t-\theta_u)A}$，生成元 $A$ 的谱结构直接决定了模型能提取的滤波基。若 $A$ 为实对角阵，一阶仅是一组按单调指数衰减的有限窗 Laplace 滤波器（即 EFM 的能力边界），难以高效拟合高频振荡信号。本文系统刻画了四类可学习生成元家族：对角阵、$2\times 2$ 旋转块（共轭复特征值 $a \pm i\omega$）、稠密/反对称矩阵，以及实/复 Jordan 块。

当使用 $2\times 2$ 旋转块时，指数核产生阻尼振荡基 $e^{-ar}\cos(\omega r)$ 与 $e^{-ar}\sin(\omega r)$，使一阶 EWS 成为带可学习指数窗的短时傅里叶变换（STFT）滤波器组，二阶则自然组合这些频带分量的能量与跨通道交互。更具理论突破的是 Jordan 块（Proposition 2）：大小为 $K+1$、特征值为 $\lambda \ge 0$ 的 Jordan 块在一阶就能精确生成多项式-指数记忆核（即 Gamma 记忆核）：

$$g_\ell(X)_t = \int_0^t \frac{(t-u)^\ell}{\ell!} e^{-\lambda(t-u)} dX_u^i, \qquad \ell \le K$$

论文证明，对于任何 $\ell \ge 1$，无论维度多大、只要生成元在复数域可对角化（涵盖所有主流对角或振荡 SSM），其一阶线性读出都绝对无法精确表达该核；即使对经典签名（当 $\lambda=0$）也至少需要 $\ell+1$ 阶，而 $\lambda>0$ 时任何有限阶签名与 EFM 都无法精确表示。

**3. 因果时钟机制：将固定步长推广为输入依赖与重参数化不变时钟**

传统 LTI SSM 依赖固定物理时间步长，缺乏时间重参数化不变性，且无法像选择性 SSM 那样根据输入信息量动态调节遗忘速率。EWS 将步长推广为因果泛函 $\theta_t = \sum_{t_i \le t} f(\Delta X_i)$，并设计了五种时钟家族：时间时钟（$\Delta t$）、变差时钟（$\|\Delta X\|$）、混合时钟（$\alpha\Delta t + (1-\alpha)\|\Delta X\|$）、门控时钟（$\mathrm{ReLU}(w\cdot \Delta X - b)$）以及截断时钟（$\frac{1}{c}\sum_{k=1}^K \min(1, \mathrm{ReLU}(w\cdot \Delta X - b_k))$）。

这种设计带来两项关键能力。第一，当 $f$ 满足正齐次性（如变差时钟或无偏置门控时钟）时，EWS 同时具备路径重参数化不变性与衰减记忆——前者是 LTI SSM 所缺失的，后者是经典签名所缺失的。第二，门控与截断时钟属于「可停止时钟」（stopping clock）：当输入增量为无信息噪声时 $f(\Delta X)=0$，时钟暂停且状态零衰减，使模型在长段无关输入期间无损保持历史记忆；配合无阻尼旋转块，模型可仅在特定符号出现时触发精准相位旋转，这正是解决奇偶校验等状态追踪任务的关键。

**4. 修正 Chen 恒等式并行扫描与 SSM 闭式等价转换：兼顾高效计算与向后兼容**

由于 EWS 的积分核随终端时刻 $t$ 变化，经典路径签名的 Chen 恒等式不再直接成立。本文证明 EWS 满足修正 Chen 恒等式（Theorem 1(ii)）：对任意 $u \in [s,t]$，有

$$S_{\mathbb{A}}(X;\theta)_{s,t} = D_A^{\theta_t - \theta_u}\big(S_{\mathbb{A}}(X;\theta)_{s,u}\big) \otimes S_{\mathbb{A}}(X;\theta)_{u,t}$$

由此在二元组 $(r, S)$ 上定义的二元运算 $(r_1, S_1) \star (r_2, S_2) = (r_1 + r_2,\, D_A^{r_2}(S_1) \otimes S_2)$ 严格满足结合律，使任意截断深度的 EWS 均可使用并行前缀扫描（parallel associative scan）在序列长度上对数深度并行计算。

在一阶截断下，将输入在采样点间保持常数（对应路径 $X_t = \int_0^t x_s ds$ 分段线性），修正 Chen 恒等式直接给出精确递推 $S_j = e^{-\Delta\theta_j A} S_{j-1} + G_{\Delta\theta_j}(A) B x_j$（其中 $G_r(A)=\int_0^r e^{-sA}ds$），完全无需额外离散化近似。反向匹配系数 $A = -\Delta^{-1}\log(\bar{A})$ 与 $B = G_\Delta(A)^{-1}\bar{B}$ 后，S4D、S5、S4、LRU、LinOSS-IM、LinOSS-IMEX 以及几乎全部 D-LinOSS 的已训练参数均可闭式转换为一阶 EWS（数值误差 $10^{-15}\sim 10^{-10}$）；对于选择性 SSM，取累积步长 $\theta_t = \sum_{s\le t}\Delta_s$ 为时钟，Mamba-1 的每个通道和 Mamba-2 的每个头同样精确等价于一个一阶 EWS。

### 损失函数 / 训练策略
- **局部区间计算**：深度 $N=1$ 时局部积分 $\varphi_1(-\Delta\theta A)B\Delta X$ 精确计算至浮点精度；旋转块与 Jordan 块在深度 $N=2$ 时采用闭式解析公式，其余高阶一般生成元通过截断数值近似求解（中位相对误差 $10^{-5}\sim 10^{-4}$）。
- **分级归一化与残差块**：因各阶张量范数按 $C^n/n!$ 呈数量级差异，堆叠 EWS Block 时引入按深度独立缩放的分级归一化 $\Gamma(S)^{(n)} = g_n S^{(n)} / \max\{\rho_n, \varepsilon_n\}$，经线性降维 $C$ 接残差连接与门控 GELU 前馈网络。
- **任务配置与优化**：UEA 分类与合成任务仅用单层 EWS + 线性读出（Adam，交叉熵/MSE）；PPG-DaLiA 使用 4 层深度 1 的 EWS Block（复 Jordan 块 + 截断时钟，L2 损失）；Weather 使用单层深度 1 的 EWS Block（实 Jordan 块 + 时间时钟，L1 损失）；形式语言状态追踪使用 2 层深度 1 的 EWS Block（第一层门控/截断时钟 + 旋转/反对称生成元，第二层变差时钟，AdamW + 余弦退火 + 标签平滑），在长度 3–40 上训练并测试 40–256 长度外推。

## 实验关键数据

### 主实验

**表 1：UEA 六个长时序分类数据集测试准确率（%，5 种子均值±标准差）**

| 模型 | EigenWorms | Ethanol | Heartbeat | Motor | SCP1 | SCP2 | 平均准确率 | 平均排名 | 平均参数量 |
|------|-----------|---------|-----------|-------|------|------|-----------|---------|-----------|
| Log-NCDE | 85.6±5.1 | 34.4±6.4 | 75.2±4.6 | 53.7±5.3 | 83.1±2.8 | 53.7±4.1 | 64.3 | 7.50 | 74.5k |
| S5 | 81.1±3.7 | 24.1±4.3 | 77.7±5.5 | 47.7±5.5 | **89.9±4.6** | 50.5±2.6 | 61.8 | 7.83 | 84.3k |
| Mamba | 70.9±15.8 | 27.9±4.5 | 76.2±3.8 | 47.7±4.5 | 80.7±1.4 | 48.2±3.9 | 58.6 | 10.33 | 477.2k |
| BD-SLiCE | 86±4 | 29±7 | 77±6 | 53±3 | 85±2 | 54±8 | 64.0 | 6.50 | 4.0k |
| LinOSS-IM | **95.0±4.4** | 29.9±0.6 | 75.8±3.7 | 60.0±7.5 | 87.8±2.6 | 58.2±6.9 | 67.8 | 3.67 | 272.4k |
| D-LinOSS | 93.9±3.2 | 29.9±0.6 | 75.8±4.9 | **61.1±2.0** | 88.9±3.0 | **58.6±2.3** | 68.0 | 3.17 | 270.4k |
| PD-SSM | 90.0±5.7 | 34.7±4.0 | **80.0±2.6** | 60.0±3.7 | 80.9±2.0 | 56.1±8.6 | 67.0 | 4.50 | 134.9k |
| FLASH PD-SSM | 93.8±1.4 | 43.7±2.9 | 77.2±6.6 | 57.9±6.0 | 86.1±2.8 | 56.1±3.1 | 69.1 | 3.83 | – |
| **EWS（单层）** | 93.3±1.4 | **71.9±4.8** | **80.0±4.5** | **61.1±5.0** | 87.1±2.5 | 56.5±5.8 | **75.0** | **2.33** | **3.8k** |

**表 2：长时序回归（PPG-DaLiA，长度 49,920）与预测（Weather，720 步）**

| 任务 / 指标 | 模型 | 误差 | 参数量 | 说明 |
|------------|------|------|--------|------|
| PPG-DaLiA (MSE $\times 10^{-2}$) | Mamba | 10.65±2.20 | 797k | 深度堆叠选择性 SSM |
| PPG-DaLiA (MSE $\times 10^{-2}$) | Log-NCDE | 9.56±0.59 | 76k | 神经受控微分方程 |
| PPG-DaLiA (MSE $\times 10^{-2}$) | LinOSS-IM | 6.4±0.23 | 29k | 振荡 SSM |
| PPG-DaLiA (MSE $\times 10^{-2}$) | D-LinOSS | 6.16±0.73 | 151k | 阻尼振荡 SSM |
| PPG-DaLiA (MSE $\times 10^{-2}$) | **EWS ($N=1$)** | **5.90±0.73** | **11k** | 4 层复 Jordan 块 + 截断时钟，参数少 13× |
| Weather (MAE) | Informer | 0.731 | 19.5M | 长序列 Transformer |
| Weather (MAE) | S4 | 0.578 | ≈100k | 经典 LTI SSM |
| Weather (MAE) | D-LinOSS | 0.538±0.052 | 301k | 5 种子均值 |
| Weather (MAE) | LinOSS-IMEX | 0.508 | 1.3M | 5 层堆叠 |
| Weather (MAE) | **EWS ($N=1$)** | **0.473±0.002** | **19k** | 单层实 Jordan 块 + 时间时钟 |

### 消融实验

**表 3：形式语言状态追踪主对比及 EWS 时钟/生成元消融（长度 40–256 外推准确率 %）**

| 配置 / 模型 | Cycle nav. | Even pairs | Mod. arith. | Parity | 平均 | 说明 |
|------------|-----------|-----------|------------|--------|------|------|
| S4D | 23.7±1.1 | 68.7±4.7 | 21.7±0.4 | 51.2±1.0 | 41.3 | 固定步长 LTI SSM |
| Mamba | 48.4±2.2 | **100.0±0.0** | 33.1±6.6 | 54.2±2.1 | 58.9 | 正实对角选择性 SSM |
| Mamba-3 | 69.0±11.7 | **100.0±0.0** | 46.8±5.5 | 76.5±7.8 | 73.0 | 旋转伴随衰减 |
| Gated DeltaProduct$[-1,1]$ | 46.3±6.6 | **100.0±0.0** | 78.4±10.9 | 98.0±1.4 | 80.7 | 非对角 Householder 转移 |
| D-DE-SLiCE | 73.3±29.4 | 84.8±8.5 | **98.4±0.7** | 83.8±11.3 | 85.1 | 结构化线性 CDE |
| PD-SSM | 99.5±0.7 | 99.7±0.3 | 96.2±3.4 | 99.9±0.1 | 98.8 | 稀疏置换对角 SSM |
| **EWS（完整）** | **99.99±0.01** | **100.0±0.0** | 96.7±0.8 | **99.99±0.01** | **99.2** | 门控/截断时钟 + 旋转/反对称生成元 |
| EWS w/ 时间时钟 | 28.9±1.6 | 58.1±1.3 | 20.7±0.4 | 53.1±0.8 | 40.2 | 退化至 LTI 水平（掉 59.0%） |
| EWS w/ 实对角生成元 | 52.1±3.2 | 99.6±0.3 | 39.7±3.2 | 54.9±1.0 | 61.6 | 丧失负/复特征值（掉 37.6%） |
| EWS w/ 两者皆换（可学习 EFM） | 50.2±9.5 | 90.9±2.0 | 发散 | 54.7±0.6 | – | 同时丢失时钟选择性与旋转谱 |

**表 4：UEA 数据集截断深度消融（相同选定配置，测试准确率 %）**

| 数据集 | $N=1$ | $N=2$ | $N=3$ | 验证集选定深度及相对 $N=1$ 变化 |
|--------|-------|-------|-------|-------------------------------|
| EigenWorms | 85.6±4.8 | **93.3±1.4** | 92.2±4.1 | 选 $N=2$（+7.7%） |
| EthanolConcentration | 66.3±8.9 | **71.9±4.8** | 71.4±3.7 | 选 $N=2$（+5.6%） |
| Heartbeat | 76.1±5.9 | 77.4±2.7 | **80.0±4.5** | 选 $N=3$（+3.9%） |
| MotorImagery | 50.5±6.8 | 52.6±7.4 | **61.1±5.0** | 选 $N=3$（+10.6%） |
| SelfRegulationSCP1 | 86.1±3.8 | **87.1±2.5** | 81.7±2.1 | 选 $N=2$（+1.0%） |
| SelfRegulationSCP2 | **58.6±5.3** | 47.4±6.2 | 56.5±5.8 | 选 $N=3$（-2.1%） |

### 关键发现
- **高阶深度在单层内释放非线性表达力**：在合成频谱任务上，一阶 EWS 已能精确拟合因果短时傅里叶系数 $F_1$（MSE $3.5\times 10^{-5}$，而 EFM/Signature 均在 $0.44$ 以上），但面对高频段能量 $F_2$（一阶坐标的二次型）与脉冲检测 $F_3$，一阶无论多宽均卡在多数类准确率 69.5%，二阶则直接跃升至 MSE $7.3\times 10^{-4}$ 与准确率 94.7%。在真实 TUAB 脑电异常检测（附录 F.2）中，8 头并行二阶 EWS（仅 20k 参数）达到 79.90% 平衡准确率与 0.8824 AUROC，远超同配置一阶模型（62.47% / 0.6665），且追平了 3.2M 参数的预训练 BIOT。
- **时钟与复谱缺一不可**：形式语言消融表明，将学习到的门控/截断时钟换为时间时钟后，平均准确率从 99.2% 暴跌至 40.2%，因为旋转角度无法再依赖具体符号出现与否；换为实对角生成元后，除 Even pairs 外三项任务均崩溃（平均 61.6%），印证了无衰减旋转（负/复特征值）对长程状态追踪的必要性。
- **参数极省但高阶显存代价明显**：单层 EWS 在 UEA 上平均仅用 3.8k 参数即可击败多层堆叠 SSM（270k 参数），在 EthanolConcentration 上更是大幅领先（71.9% vs 43.7%，且对照实验排除了导数路径预处理的单一归因）；但当深度 $N=3$ 且宽度较大时（如 MotorImagery 宽度 16），峰值显存飙升至 34.5GB，成为主要工程瓶颈。

## 亮点与洞察
- **全局终端锚定保全群元结构**：与 Volterra 签名采用相邻积分变量间隔加权不同，EWS 将所有增量统一按到终端时钟时刻的距离加权，使其在任意固定区间上等价于重加权路径的经典签名。这一看似细微的锚定选择是整套代数大厦（洗牌积、群元性、修正 Chen 恒等式并行扫描）得以成立的根源。
- **Jordan 块提供单层 Gamma 记忆核**：现有 SSM 文献几乎清一色采用对角或可对角化 $2\times 2$ 振荡块，本文从谱理论证明了 Jordan 块在一阶即可生成多项式-指数衰减核，且实证显示验证集在 Weather、PPG-DaLiA 和 EigenWorms 上都主动选中了 Jordan 生成元，为 SSM 参数化打开了新设计空间。
- **已有 SSM 权重的无损连续时间迁移**：通过闭式对数变换与累积步长时钟，已训练好的 S4/S5/LinOSS/Mamba-1/Mamba-2 可直接以 $10^{-15}\sim 10^{-10}$ 精度转换为深度 1 的 EWS，意味着研究者可将现有预训练 SSM 无缝升级到连续时间框架，或在其之上探索高阶特征扩展。

## 局限与展望
- **高阶状态维度与显存开销**：深度 $n$ 的张量状态包含 $m^n$ 个坐标，虽然生成元参数量不随深度增长，但激活显存随 $m^n$ 膨胀（MotorImagery 峰值达 34.5GB，且 8 头 TUAB 在 $N=3$ 时爆显存）。未来既需要硬件感知的融合并行扫描内核，也可利用 EWS 的群元冗余改用对数签名（log-signature）坐标压缩状态（二阶可从 $m^2$ 降至 $m(m-1)/2$）。
- **密集采样效率与单层可解李代数限制**：与常规 SSM 一样，EWS 需在每个采样点更新状态，在极高采样率序列上代价偏高，可借鉴 Log-NCDE 的 log-ODE 思想跨多步聚合更新。此外，单层 EWS 的向量场生成可解李代数，无法单独表示非可解有限状态自动机（需多层堆叠逼近）。
- **标量时钟与超参搜索依赖**：当前单层内所有旋转块与 Jordan 块共享同一个标量时钟（而 Mamba-3 为各旋转块分配独立数据依赖角度），将其推广为向量时钟有望让单层 EWS 完整涵盖整个 Mamba 层；同时当前实验依赖 Optuna 针对不同数据集选择生成元家族、时钟和路径预处理方式，尚未形成统一开箱即用的默认架构配置，也尚未在大规模语言建模上验证扩展性。

## 相关工作与启发
- **vs EFM 签名（Abi Jaber & Sotnikov, 2025）与 Volterra 签名（Hager et al., 2026）**：EFM 仅使用固定正实对角衰减率与时间时钟，无法表达振荡或多项式核；Volterra 签名允许一般核但因局部加权丧失群元性质与并行结合扫描。EWS 同时具备任意矩阵生成元、可学习因果时钟与群元结构，严格推广了 EFM。
- **vs 结构化线性 CDE（SLiCE, Walker et al., 2025）**：SLiCE 通过块对角或对角+低秩矩阵参数化线性 CDE 向量场，参数量随状态维度 $K$ 线性增长；EWS 作为一种高度结构化的 SLiCE，仅由 $(A,B)$ 隐式生成 $K$ 维张量空间上的动力学，具有天然的洗牌积闭环与频谱归纳偏置，在长时序分类和状态追踪上显著优于 BD-SLiCE 与 D-DE-SLiCE。
- **vs Mamba / Mamba-2 / LinOSS / D-LinOSS**：这些主流 SSM 均可闭式嵌入为一阶 EWS 的特例。相比之下，EWS 允许无衰减旋转（克服 Mamba-3 旋转与衰减耦合的缺陷）、可学习 Jordan 块以及单层高阶非线性积分，但在大规模文本预训练上的硬件内核成熟度仍不及 Mamba 系列。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙统一路径签名与主流 SSM，全局终端锚定、Jordan 块谱分析与因果时钟的结合兼具数学深度与架构创新。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖合成频谱、长时序分类、回归预测、脑电异常检测与形式语言状态追踪，并配有严密的闭式转换数值验证与消融；唯一不足是各数据集配置依赖较多搜索且未测试大规模 NLP 场景。
- 写作质量: ⭐⭐⭐⭐⭐ 数学定义清晰、定理与实验呼应紧密，正文直觉与附录严格证明分层得当。
- 价值: ⭐⭐⭐⭐⭐ 为连续时间序列建模和 SSM 演进提供了坚实的理论框架与可直接复用的开源 JAX 实现，高阶特征与 Jordan 记忆核对时序和科学计算领域启发很大。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] WaLRUS: Wavelets for Long-range Representation Using SSMs](../../NeurIPS2025/time_series/walrus_wavelets_for_long-range_representation_using_ssms.md)
- [\[ICML 2025\] WAVE: Weighted Autoregressive Varying Gate for Time Series Forecasting](../../ICML2025/time_series/wave_weighted_autoregressive_varying_gate_for_time_series_forecasting.md)
- [\[NeurIPS 2025\] Scalable Signature Kernel Computations for Long Time Series via Local Neumann Series Expansions](../../NeurIPS2025/time_series/scalable_signature_kernel_computations_for_long_time_series_via_local_neumann_se.md)
- [\[ICLR 2027\] MUSE: Dependency-Aware Adaptation of a Frozen Vision Backbone for Multivariate Time Series Forecasting](muse_dependency-aware_adaptation_of_a_frozen_vision_backbone_for_multivariate_ti.md)
- [\[ICLR 2027\] TSFMAudit: Data Contamination Auditing in Forecasting Time Series Foundation Models](tsfmaudit_data_contamination_auditing_in_forecasting_time_series_foundation_mode.md)

</div>

<!-- RELATED:END -->
