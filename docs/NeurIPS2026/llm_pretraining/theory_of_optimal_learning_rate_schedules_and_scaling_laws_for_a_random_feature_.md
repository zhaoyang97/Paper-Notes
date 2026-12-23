---
title: >-
  [论文解读] Theory of Optimal Learning Rate Schedules and Scaling Laws for a Random Feature Model
description: >-
  [NeurIPS 2026][预训练][学习率调度] 本文利用最优控制理论解析求解了幂律谱随机特征模型在 SGD 训练下的全局最优学习率策略，揭示了“简单相”（多项式衰减）与“困难相”（类似 WSD 的快速退火）两种本质不同的调度相态及其泛化误差标度律，并成功解释了 ResNet 与 Transformer 在训练步长迁移上的经验差异。
tags:
  - "NeurIPS 2026"
  - "预训练"
  - "学习率调度"
  - "缩放定律"
  - "随机特征模型"
  - "最优控制理论"
  - "偏差-方差权衡"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_pretraining/theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_pretraining/theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Theory of Optimal Learning Rate Schedules and Scaling Laws for a Random Feature Model

**会议**: NeurIPS 2026  
**arXiv**: [2602.04774](https://arxiv.org/abs/2602.04774)  
**领域**: 预训练  
**关键词**: 学习率调度, 缩放定律, 随机特征模型, 最优控制理论, 偏差-方差权衡  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_pretraining/theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_/](https://papernotes.org/NeurIPS2026/llm_pretraining/theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_/)  

## 一句话总结
本文利用最优控制理论解析求解了幂律谱随机特征模型在 SGD 训练下的全局最优学习率策略，揭示了“简单相”（多项式衰减）与“困难相”（类似 WSD 的快速退火）两种本质不同的调度相态及其泛化误差标度律，并成功解释了 ResNet 与 Transformer 在训练步长迁移上的经验差异。

## 研究背景与动机
在大模型预训练与深度神经网络优化中，学习率（Learning Rate, LR）调度策略的选择（如余弦退火、线性衰减、Warmup-Stable-Decay / WSD）往往依赖昂贵的人工经验与试错。近年来以 $\mu\text{P}$ 为代表的理论方案虽能实现超参数在不同模型宽度间的零样本迁移，但当训练时间跨度（Token 预算或步长 $T$）发生改变时，最优学习率往往无法直接平移，甚至表现出截然不同的缩放行为。工业界与学界长期缺乏一个能够端到端推导全局最优学习率轨迹、并预测其泛化误差标度律的解析理论框架。

这一瓶颈的核心矛盾在于：模型在有限计算与数据预算下的泛化误差由初始信号拟合的“偏差”（Bias）与梯度随机波动引起的“方差”（Variance）共同主导，而学习率在压制偏差与抑制噪声方差之间存在天然的时序冲突——过早降低学习率会导致高阶特征欠拟合（偏差停滞），过晚退火又会因稳态方差过大而破坏最终收敛。现有研究多局限于预设函数形式的参数化调优，无法从第一性原理证明是否存在通用的最优调度形式，更无法解释为何 WSD 在部分大模型训练中远优于渐进退火。

本文的切入角度是：将具备幂律特征谱（$k^{-b}$）与目标权重衰减（$k^{-a}$）的可解随机特征模型映射为连续时间泛函变分问题，通过 Noether 定理与最优控制理论直接变分导出使终端测试误差极小化的无约束/有约束全局最优时序轨迹。**核心 idea：利用最优控制理论精确证明了最优学习率调度存在由特征容量与任务难度比值划分的“简单相”与“困难相”——简单相对应全局平衡偏差与方差的多项式衰减；困难相则因稳定性边界激活，迫使优化器在前段维持最大可能学习率以快速压缩偏差，仅在最后极小时间比例窗口内进行急速方差退火（形成类 WSD 结构），从而在标度律指数上严格超越任意常数与纯幂律调度。**

## 方法详解

### 整体框架
本文针对在线 SGD 训练下的线性学生模型，在零均值高斯特征假设与谱分解基底中，推导了每个本征模态期望参数误差 $c_{t,k}$ 的精确线性递推方程。在训练步长 $T \gg 1$ 且有效噪声 $\sigma^2 > 0$ 的渐进区间，系统终端泛化误差被解耦为累积积分学习率 $\chi(0)$ 控制的偏差项，以及沿全训练轨迹对瞬时梯度噪声累积形成的方差积分项。借助最优控制与变分法，求解关于积分学习率 $\chi(t) = \int_t^T \eta(s) ds$ 的极值泛函，进而解析导出离散/连续时间下的全局最优学习率、批大小与动量轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["幂律数据与任务谱<br/>特征谱 λ_k ~ k^(-b)，目标谱 (w_k*)^2 λ_k ~ k^(-a)"] --> B["模态误差递推系统<br/>解耦偏差项 fa(2χ0) 与方差项 ∫ ℒ(χ', χ) dt"]
    B --> C["最优控制泛函变分<br/>利用 Noether 定理守恒量求解极值方程"]
    C -->|a > b: 渐进无约束| D["简单相最优调度<br/>多项式衰减 η*(t) ~ T^(b/a-1)(1-t/T)^(2b-1)"]
    C -->|a < b: 激活稳定性约束| E["困难相最优调度<br/>平台期维持 η_max + 尾部急速退火 (WSD 机制)"]
    D --> F["泛化误差标度律突破<br/>严格优于常数 LR 与纯幂律 LR 基线"]
    E --> F
    F --> G["多超参联合拓展<br/>批量递增 Batch Ramp (缩短物理时间) 与最优动量调度"]
```

### 关键设计

**1. 谱解耦误差递推与连续时间变分泛函**

针对离散梯度随机扰动在多维本征空间中的耦合问题，论文在特征协方差对角基底中分析参数差向量更新。利用高斯特征的高阶矩性质，推导了模态误差 $c_{t,k} = \mathbb{E}[(w_{t,k}-w^*_k)^2]$ 的严格封闭递推关系：
$$c_{t+1,k} = \left(1-2\eta_t\lambda_k + \eta_t^2\frac{m_t+1}{m_t}\lambda_k^2\right)c_{t,k} + \frac{\eta_t^2}{m_t}\lambda_k (L_t - \sigma^2) + \frac{\sigma^2\eta_t^2}{m_t}\lambda_k$$
在长周期 $T \gg 1$ 与小特征值主导的渐进极限下，次导项被略去，离散求和转为引入逆向剩余积分学习率 $\chi(t) = \int_t^T \eta(s)ds$（满足 $\chi(T)=0$）。终点超额泛化误差被精炼表示为简洁的作用量泛函：
$$L_T - \sigma^2 \approx \chi(0)^{-\frac{a-1}{b}} + \frac{\sigma^2}{m}\int_0^T dt\ \dot{\chi}(t)^2 \chi(t)^{-2+\frac{1}{b}}$$
其中第一项对应偏差（仅依赖于全流程累积学习率 $\chi(0)$），第二项对应方差累积。

**2. 守恒律与双相态解析解（简单相与困难相）**

由于变分拉格朗日量 $\mathcal{L}(\dot{\chi}, \chi) = \dot{\chi}^2 A(\chi)$ 显式不含时间 $t$，根据经典力学中的 Noether 守恒定理，存在时间平移守恒量 $\dot{\chi}\partial_{\dot{\chi}}\mathcal{L} - \mathcal{L} = \dot{\chi}^2 A(\chi) = c$。由此得到特征轨线微分方程 $\dot{\chi}(t) = -\sqrt{c/A(\chi(t))}$。结合边界条件与谱条件，系统展现出以指数 $a$ 与 $b$ 相对大小为分界的两相相变：
- **简单相 ($a > b$)**：目标函数谱衰减快于特征谱，学习任务相对容易。最大学习率约束不被激活，最优调度呈现纯多项式衰减形：$\eta_T^*(t) \sim T^{b/a-1}(1 - t/T)^{2b-1}$。此时偏差与方差在整个优化过程中协同平滑衰减，终点误差达到 Minimax 最优界 $T^{-(a-1)/a}$。
- **困难相 ($a < b$)**：目标函数包含大量高频细节，偏差衰减极其缓慢。无约束变分下的初始学习率会随 $T$ 发生发散（$T^{b/a-1} \to \infty$），从而撞上最大数值稳定性边界 $\eta_{\max} = \Theta(1/\lambda_1)$。变分极值迫使调度在前半段全速维持恒定 $\eta_{\max}$，直至临界切换点 $t_s$ 后才急速降至零：
$$\eta_T^*(t) = \begin{cases} \eta_{\max}, & t < t_s \\ \eta_{\max}\left(\frac{1-t/T}{1-t_s/T}\right)^{2b-1}, & t > t_s \end{cases}$$
其中退火时间窗口占比表现出次线性收缩：$1 - t_s/T \sim T^{-\frac{b-a}{2b-1}}$。这在理论上严格复现并证明了工业界 Warmup-Stable-Decay (WSD) 调度的内在最优性机理。

**3. 批量递增 (Batch Ramp) 与动量联合最优控制**

将最优控制框架扩展至多超参数协同调节。在固定总样本吞吐量 $B_{\text{tot}} = \int_0^T m(t)dt$ 的约束下，泛函对批大小 $m(t)$ 变分显示最优解族存在标度简并。若进一步引入“最小化物理墙钟步长 $T$”作为对偶准则，则简并度被打破，学习率被固定于 $\eta_{\max}$，而批大小呈现渐进扩张的动态激增（Batch Ramp）：
$$m_T^*(t) = \frac{B_{\text{tot}}}{2bT}\left(1 - \frac{t}{T}\right)^{\frac{1}{2b}-1}$$
在简单相下，该策略将物理步长 $T$ 的标度指数从 $\frac{a-1}{a}$ 显著加速到 $\frac{a-1}{b}$，在样本效率不变的前提下大幅压缩训练壁钟耗时。此外，对于引入动量更新向量 $v_t$ 的带动量 SGD，通过构建三元相关动力学系统（参数方差 $C_{k,t}$、速度方差 $V_{k,t}$ 与互协方差 $R_{k,t}$），数值与变分分析证明在困难相下，联合优化时变动量系数 $\beta(t)$ 与学习率能够突破纯 SGD 的困难相标度极限 $T^{-(a-1)/b}$。

### 损失函数 / 训练策略
优化目标函数为终端均方误差（MSE）的数学期望。离散最优控制问题在单打靶法（Single-Shooting）表述下，将各步长控制量 $\{\eta_t, m_t\}$ 设为决策变量，状态通过递推自动前向传导，利用 CasADi 符号框架与 IPOPT 内点求解器（搭配 L-BFGS 拟牛顿法及 MUMPS 稀疏线性求解器）进行端到端全轨迹数值求解，数值最优点与连续时间渐近理论解析曲线高度吻合。

## 实验关键数据

### 主实验
论文在不同谱参数 $(a,b)$ 配置下对比了常数学习率、纯幂律调度（$\eta_t \sim T^{-\xi}t^{-\delta}$）与变分推导的最优调度在泛化误差标度律上的理论与数值拟合结果。

| 调度策略类型 | 简单相理论指数 $\zeta_T$ ($a>b$) | 简单相实测例 ($a=3.5, b=2$) | 困难相理论指数 $\zeta_T$ ($b>a$) | 困难相实测例 ($a=3.5, b=5$) | 渐近最优性说明 |
|---|---|---|---|---|---|
| 最优常数学习率 (Constant LR) | $\frac{a-1}{a+b-1}$ | 0.556 | $\frac{a-1}{a+b-1}$ | 0.333 | 无法平衡后验方差 |
| 最优纯幂律调度 (Power-law LR) | $\frac{a-1}{a+b-1}$ | 0.556 | $\frac{a-1}{a+b-1}$ | 0.333 | 渐近等价于常数退火基线 |
| 本文最优调度 (Opt. LR Schedule) | $\frac{a-1}{a}$ | **0.714** | $\frac{a-1}{b}$ | **0.500** | 达到简单相 Minimax 最优界 |
| 联合批大小优化 (Opt. LR + Batch Ramp) | $\frac{a-1}{b}$ (墙钟步长) | **1.250** (步长加速) | $\frac{a-1}{b}$ | **0.500** | 保持样本利用率下压缩步数 |

### 消融实验
针对退火窗口长度比例、通用形状函数 $g(z)$ 的衰减阶数 $\delta$ 以及批大小调节策略的影响进行了对比分析。

| 配置与调度变体 | 终点超额误差标度率 $\zeta_T$ | 关键机制与行为表现 | 说明 |
|---|---|---|---|
| 最优衰减阶数 ($\delta = 2b-1$) | $\min\left(\frac{a-1}{a}, \frac{a-1}{b}\right)$ | 边界方差被压制为高阶小量，严格契合理论最优解 | 完整理论最优配置 |
| 欠退火阶数 ($\delta < b-1$) | $\frac{\delta+\xi}{\delta+1}$ | 尾部方差由于退火不足发生积分发散，压制整体收敛 | 标度指数发生显著退化 |
| 恒定批大小基准 ($m_t = 5, B_{\text{tot}}=10^5$) | 样本标度 $\zeta_B = 0.714$ | 需消耗 $T = 20,000$ 步完整物理梯度计算 | 基线壁钟耗时 |
| 批量激增调度 (Batch Ramp, $\eta = \eta_{\max}$) | 样本标度 $\zeta_B = 0.714$ | 仅需 $T \approx 600$ 步即可达到同等最终误差 | **壁钟物理步数减少 33×** |
| 联合时变动量优化 ($\text{SGD}+\text{Momentum}$) | $\zeta_T > \frac{a-1}{b}$ (困难相) | 动量系数 $\beta(t)$ 呈初期下降、尾部回升的 U 型调整 | 显著打破困难相 SGD 理论天花板 |

### 关键发现
- **纯幂律调度的理论极限**：理论证明即使对任意幂律调度 $\eta(t) \sim T^{-\nu}t^{-\delta}$ 的时序衰减参数做全局联合寻优，其渐近误差标度指数依然被锁死在常数学习率同等的 $\frac{a-1}{a+b-1}$，绝无法达到最优控制调度的渐近收敛阶。
- **真实深度网络中的相态印证**：
    - **困难相行为（ResNet-18 / CIFAR-5M）**：在图像分类网络中，当施加多项式/WSD 退火时，不同训练预算 $T$ 下的最优基准学习率几乎恒定不变（符合困难相 $\eta_{\max}$ 平台特征），且性能大幅跃升。
    - **简单相行为（GPT-2 / C4 预训练）**：在自回归因果语言建模中，即便利加退火策略，最优初始学习率依然必须随总步长 $T$ 的增大而持续衰减（符合简单相 $T^{b/a-1}$ 漂移特征），清晰证实了不同任务架构内在谱特征的决定性影响。

## 亮点与洞察
- **将 LR 调度形式化为第一性原理最优控制**：跳出了经验性预设余弦或线性曲线的窠臼，首次通过变分原理与守恒量给出了最优调度形态的封闭解析表达。
- **破解 WSD 调度的物理机制**：过去业界通常依赖经验性的“河谷地貌”假设解释 WSD 优势，本文从统计物理与偏差-方差时序权衡的视角，数学严密地证明了当任务属于困难相（$b>a$）时，WSD 是压制泛化误差的唯一数学最优形式。
- **指导分布式训练与超参跨步长迁移**：指出了“超参数跨步长迁移”成立的前提取决于相态：简单相下学习率必须沿幂律动态调整，而困难相下可放心固定基础学习率仅调整尾部退火区间。同时，Batch Ramp 提供了用批大小代替学习率退火以压缩壁钟开销的严格理论指导。

## 局限与展望
- **模型假设局限于线性与惰性核机制**：当前理论严格建立在高斯特征随机特征模型与核范式下，无法直接刻画深度特征学习（Feature Learning / Rich Regime）过程中数据表征随优化的动态演化。
- **优化器仅限 SGD 与带动量 SGD**：尚未涵盖当代大模型最主流的自适应二阶预条件优化器（如 AdamW、Muon、SOAP），对状态矩估计的交互尚未解析建模。
- **真实网络谱参数测量具有挑战性**：虽然能够定性分类 ResNet 与 Transformer 的相态差异，但如何从实际高维训练初期轻量化测算等效指数 $(a,b)$ 以精确计算退火斜率，仍是待解决的工程问题。

## 相关工作与启发
- **vs Li et al. (2025) (Functional Scaling Laws for LR Schedules)**: 前人基于相似的幂律特征模型分析了学习率衰减，但仅限于对几类预设启发式函数（余弦、线性）进行参数调优；本文通过最优控制泛函变分，无预设地直接导出了全局最优解。
- **vs Pillaud-Vivien et al. (2018) (Hard Learning Problems via Multiple Passes)**: 前人指出困难相下 SGD 无法达到信息论最优下界，需靠多轮数据重放与模型平均弥补；本文则在标准单遍在线 SGD 范式下，揭示了时变学习率调度与动量控制对困难相标度律的根本性改善机制。
- **vs Smith et al. (2017) (Don't Decay the Learning Rate, Increase the Batch Size)**: 前人从经验和经验性噪声尺度提出增大 Batch Size，本文则通过拉格朗日乘子法求解联合优化，给出了物理时间最小化下 Batch Ramp 的严格幂律解析式。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次运用变分最优控制理论完整解析推导了 SGD 学习率与超参数全局最优时序调度，揭示了两相相变。
- 实验充分度: ⭐⭐⭐⭐☆ 理论证明极其完备严谨，离散数值模拟精准拟合理论预测，并在 ResNet/CIFAR-5M 及 GPT-2/C4 真实大模型训练上完成了相态现象交叉验证。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密，数学推导清晰且富有物理直觉，概念剖析透彻。
- 价值: ⭐⭐⭐⭐⭐ 为大模型训练超参数调度、Token 预算扩增迁移及 Batch Size 扩展提供了坚实的理论基石。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Optimal Scaling Laws in Learning Hierarchical Multi-Index Models](optimal_scaling_laws_in_learning_hierarchical_multi-index_models.md)
- [\[NeurIPS 2026\] A Theory of Training Profit-Optimal LLMs](https://papernotes.org/NeurIPS2026/llm_pretraining/a_theory_of_training_profit-optimal_llms/)
- [\[NeurIPS 2026\] Holistic Scaling Laws for Optimal Mixture-of-Experts Architecture Optimization](https://papernotes.org/NeurIPS2026/llm_pretraining/holistic_scaling_laws_for_optimal_mixture_of_experts_architecture_optimization/)
- [\[NeurIPS 2026\] On the Nonlinearity of Learning Rate Scaling for LLM Training](https://papernotes.org/NeurIPS2026/llm_pretraining/on_the_nonlinearity_of_learning_rate_scaling_for_llm_training/)
- [\[NeurIPS 2026\] Neural Neural Scaling Laws](https://papernotes.org/NeurIPS2026/llm_pretraining/neural_neural_scaling_laws/)

</div>

<!-- RELATED:END -->
