---
title: >-
  [论文解读] Factorization Regret mediates compositional generalization in latent space
description: >-
  [ICLR 2027][强化学习][组合泛化] 本文提出可控的平稳 POMDP 环境「认知网格世界」和信息论指标「分解遗憾（Factorization Regret）」，证明潜变量交互决定了循环网络推理成败与幻觉模式，并提出表征-分类链（RCC）从稀疏二元奖励中学习可组合交互嵌入，最终在想象潜空间中实现 99.3% 最优奖励的零样本控制。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "组合泛化"
  - "分解遗憾"
  - "部分可观测马尔可夫决策过程"
  - "表征学习"
  - "零样本控制"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/factorization_regret_mediates_compositional_generalization_in_latent_space/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/factorization_regret_mediates_compositional_generalization_in_latent_space/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Factorization Regret mediates compositional generalization in latent space

**会议**: ICLR 2027  
**arXiv**: [2603.27134](https://arxiv.org/abs/2603.27134)  
**OpenReview**: [https://openreview.net/forum?id=FrPuUCsKog](https://openreview.net/forum?id=FrPuUCsKog)  
**代码**: [https://github.com/johnschwarcz/CognitiveGridworld](https://github.com/johnschwarcz/CognitiveGridworld)  
**领域**: 强化学习  
**关键词**: 组合泛化, 分解遗憾, 部分可观测马尔可夫决策过程, 表征学习, 零样本控制  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/factorization_regret_mediates_compositional_generalization_in_latent_space/](https://papernotes.org/ICLR2027/reinforcement_learning/factorization_regret_mediates_compositional_generalization_in_latent_space/)  

## 一句话总结
本文提出可控的平稳 POMDP 环境「认知网格世界」和信息论指标「分解遗憾（Factorization Regret）」，证明潜变量交互决定了循环网络推理成败与幻觉模式，并提出表征-分类链（RCC）从稀疏二元奖励中学习可组合交互嵌入，最终在想象潜空间中实现 99.3% 最优奖励的零样本控制。

## 研究背景与动机
即使智能体已经识别出任务相关的全部潜变量，泛化到这些变量的全新组合仍然存在根本障碍。现实世界中，环境变量往往以上下文交互的方式共同决定观测——例如同样强度的清晨光照，在不同季节下对应着截然不同的时间含义。现有的组合泛化研究大多聚焦于观测空间中互不干扰的独立特征重组（如见过红三角与绿圆后画出绿三角），而在强化学习与元学习基准（如 Alchemy、CompoSuite）中，任务结构往往显式暴露或需要通过环境操控来发现，导致研究者难以将「学习潜变量交互」本身的难度与时空感知、探索策略等混杂因素隔离开来。

这种混杂带来了一个核心矛盾：从理论上讲，潜变量间的联合后验推理随着变量数 $C$ 呈 $O(R^C)$ 指数爆炸，智能体在现实中必须依赖压缩的边际信念状态（marginal belief state）来维持可计算性；但一旦强行将似然按变量分解（即朴素贝叶斯近似），交互信息（Interaction Information）就会在序贯更新中不断丢失，进而引发系统性的推理偏差。然而，学界缺乏一个既能消除时空结构干扰、又能在解析上精确量化「忽略潜变量交互到底损失了多少目标相关信息」的最小化实验范式，也尚不清楚神经网络能否仅凭自然稀疏奖励同时学会潜变量交互表征与动态推理。

本文从信息论与强化学习的交叉视角切入，将有意义的智能形式化为「在具有组合潜结构的环境中，通过奖励信号元学习如何执行推理」。**核心 idea：构建参数化交互的平稳 POMDP（认知网格世界），用最优联合贝叶斯与朴素贝叶斯目标边际信念间的 KL 散度定义「分解遗憾（Factorization Regret）」来精确刻画交互难度；并设计梯度解耦的「表征-分类链（RCC）」，让循环分类器基于稀疏奖励推理状态、自监督生成器反传梯度学习组合嵌入，从而在无需真实环境交互的想象潜空间中完成零样本控制。**

## 方法详解

### 整体框架
本文围绕「潜变量交互如何主导组合泛化」搭建了从理论度量、动态推理、表征学习到零样本控制的完整闭环。首先在认知网格世界中，上下文内 $C$ 个潜变量的成对交互参数 $Z$ 将离散取值组合映射为二元观测的联合似然张量，并通过分解遗憾量化忽略交互的代价；随后，循环分类器以边际信念增量的形式执行序贯推理，在未知交互参数时与自监督生成器组成表征-分类链（RCC）相互自举学习组合嵌入 $\hat{\mathcal{E}}$；最后，离线无记忆 A2C 控制器直接利用学到的生成器在想象潜空间中评估偏好景观，实现零样本最优控制。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["潜变量上下文 + 观测序列"] --> B["认知网格世界与分解遗憾<br/>成对交互生成似然张量并量化交互成本"]
    B --> C["边际信念更新的循环分类器<br/>LSTM 累积边际增量捕获历史依赖"]
    C -->|"采样潜状态估计（无梯度）"| D["表征-分类链（RCC）<br/>SSL 生成器重构观测并更新组合嵌入"]
    D -->|"输出估计交互 Ẑ"| C
    D -->|"预训练生成器提供想象似然"| E["想象空间离线零样本控制<br/>A2C 优化偏好景观上的联合策略"]
    E --> F["新组合泛化推理与零样本动作"]
```

### 关键设计

**1. 认知网格世界与分解遗憾：隔离并量化潜变量交互对目标推理的贡献**

为了剥离时空观测复杂性、纯粹研究潜空间组合结构，本文设计了平稳 POMDP「认知网格世界」。每个回合从潜变量池 $\mathcal{S}$ 中抽取 $C$ 个上下文变量，各自独立均匀取 $R$ 个离散状态之一构成真实状态 $\mathbf{r} \in \{1,\dots,R\}^C$，并随机指定一个目标变量 $g$，智能体需在观测 $T$ 步 $d_o$ 维独立二元观测 $\mathbf{o}_{1:T}$ 后选出最优动作 $a^\star = r_g$。每个观测维度 $i$ 的似然张量 $\ell_{\mathbf{z}^i}(\mathbf{r}) = P_{\mathbf{z}^i}(o^i=1 \mid \mathbf{r})$ 由全部 $C(C-1)$ 个成对交互标量 $z_{cc'}^i$ 参数化：每个 $z_{cc'}^i$ 对正弦基向量做平滑循环相位偏移得到向量 $\mathbf{v}_{cc'}^i$，再通过外积与广播算子 $\mathcal{B}_{cc'}$ 叠加成 $C$ 阶张量并经 Sigmoid 归一化：

$$\ell_{\mathbf{z}^i} = \sigma\!\left(\sum_{c < c'} \mathcal{B}_{cc'}\!\left(\mathbf{v}_{cc'}^i (\mathbf{v}_{c'c}^i)^\top\right)\right), \quad C \ge 2$$

这种低秩平滑构造保证了局部相似的潜状态产生相似观测，且不同上下文的信息量保持一致。在此基础上，作者以独立更新各变量边际信念的朴素贝叶斯观察者（Naive Bayes）为基线，将时间步 $t$ 的**分解遗憾（Factorization Regret, FR）**定义为最优联合贝叶斯与朴素贝叶斯在目标变量上的边际信念 KL 散度：

$$\text{Factorization Regret}_t = \mathcal{D}_{\mathrm{KL}}\!\left(B_{tg}^{\mathrm{Joint}} \,\|\, B_{tg}^{\mathrm{Naive}}\right)$$

理论上，单步单观测时两者边际信念一致，但交互信息已潜伏于联合后验中，成为后续时间步边际信念分叉的种子；随着观测累积，只要存在朴素贝叶斯会收敛到错误动作的「陷阱」潜状态组合，期望 FR 便随时间线性增长。因此 FR 构成了衡量环境交互难度与智能体是否真正超越刺激驱动策略的严格理论标尺。

**2. 边际信念更新的循环分类器：以多项式复杂度迫使循环动力学编码交互修正**

精确联合贝叶斯更新的复杂度为 $O(d_o R^C)$，随变量数指数爆炸。为保持推理的可扩展性，分类器（Classifier）采用 LSTM 接收当前观测与交互参数 $[\mathbf{o}_t, Z]$，在每步仅输出 $C \times R$ 维的边际信念增量 $\Delta B_t$，沿时间累加后经 Softmax 得到边际信念 $B_{tgr}^{\text{Net}}$。由于目标变量的精确边缘化需要先把对数似然在时间上累加、再对非目标变量 $\mathbf{r}_{\setminus g}$ 求和（即对数和指数结构），边际信念的更新本身不具备马尔可夫性。

这种设计巧妙地将「跨步积分」与「交互推理」解耦：网络必须依靠可塑的循环隐状态对边际信念施加历史依赖的动态修正，才能等效于追踪联合后验。如果循环权重冻结（即回声状态网络 ESN），读出层在给定 $Z$ 时几乎退化为观测计数的仿射函数（解释了超 97% 的对数信念方差），从而被锁死在朴素贝叶斯水平，并在高 FR 轨迹上产生置信度与准确率严重脱钩的「幻觉」——即证据越多反而越坚定地错选错误动作。附录进一步证明，即使给 ESN 开放 $R^C$ 维联合信念输出，只要监督信号仍是仅针对目标变量的边际反馈，反向传播就会引入自加权门控 $B_t^{\text{Net}}(\mathbf{r}_{\setminus g} \mid r_g)$ 导致梯度窒息；唯有全联合监督或具备可塑循环动力学的边际压缩架构才能突破该优化瓶颈。

**3. 表征-分类链（RCC）：无共享梯度的双模块自举学习组合嵌入**

当交互参数 $Z$ 未知时，作者为潜变量池 $\mathcal{S}$ 中的每个变量 $s$ 赋予一组固定的键-查询向量（组合嵌入 $\mathcal{E}$），成对交互由内积 $z_{cc'}^i = (\mathbf{k}_c^i)^\top \mathbf{q}_{c'}^i$ 给出。训练集将 10% 的变量划为测试变量，训练回合最多包含一个测试变量且永不作为目标，测试回合则完全由测试变量组成——这意味着测试变量从未收到过直接的目标信念梯度，必须通过与训练变量的隐式交互来间接学习。

这带来了经典的「鸡生蛋」困境：学好嵌入需要准确的状态推理，而准确推理又依赖学好的嵌入。受 V-JEPA 2-AC 启发，表征-分类链（RCC）将推理与表征学习彻底拆分为两个**不共享梯度**的协同模块：分类器利用当前估计的交互 $\hat{Z}$ 从观测中推断状态，仅在回合末采样单个动作 $a \sim B_{Tgr}$ 获取稀疏二元奖励 $\delta(a - r_g) \in \{0,1\}$ 来更新自身权重；与此同时，生成器接收从分类器末步信念采样（已截断梯度）的潜状态估计 $\hat{\mathbf{r}}$ 及其置信度 $\hat{\mathbf{r}}_{\text{conf}}$，预测观测概率 $\hat{P}_{\hat{Z}}(\mathbf{o} \mid \hat{\mathbf{r}})$，并与回合内经验观测频率 $\tilde{P}(\mathbf{o})$ 最小化自监督 Jeffreys 散度，将梯度经 $\hat{Z}$ 反传至过参数化的可学习嵌入 $\hat{\mathcal{E}}$。为稳定训练，嵌入先在高维空间（$d_{\hat{\mathcal{E}}}=1000$）经线性投影 $f_K, f_Q$ 降维至 $d_{\mathcal{E}}=30$ 并施加单位范数正则化，同时对生成器损失中获得奖励的样本进行加权。

**4. 想象空间离线零样本控制：利用预训练生成器构建偏好景观**

学成组合嵌入与生成器后，智能体可以反过来将整个潜空间 $\mathbf{r}$ 视为动作空间，在面对全新变量组合时实现零样本控制。给定目标偏好观测 $\mathbf{\Omega}$（例如希望闻到刚出炉的披萨香味），每个潜状态位置对应一个内在奖励，衡量该状态生成偏好观测的几何平均似然：

$$\mathcal{R}(\mathbf{r}, \mathbf{\Omega}, \ell) = \exp\!\left(\frac{1}{d_o}\sum_i \bigl(\ln(\ell_{\mathbf{z}^i}(\mathbf{r}))\Omega^i + \ln(1 - \ell_{\mathbf{z}^i}(\mathbf{r}))(1 - \Omega^i)\bigr)\right)$$

由于真实似然 $\ell$ 未知，智能体直接用预训练 RCC 生成器的预测 $\hat{P}_{\hat{Z}}(\mathbf{o} \mid \mathbf{r})$ 替代 $\ell$，在完全不与真实环境交互的情况下，训练一个无记忆的 Advantage Actor-Critic（A2C）控制器优化联合策略 $\pi(\mathbf{r} \mid \hat{Z})$ 与价值函数 $\nu(\hat{Z})$。这一机制反转了传统离线基于模型优化（offline MBO）的范式：不是从固定评分数据集中拟合目标函数，而是由生成模型主动想象并评估任意潜状态对应的观测，从而在全新组合空间中一步导航至最优控制动作。

### 损失函数 / 训练策略
实验 1 中，已知 $Z$ 的分类器采用对称 KL 散度的幂次形式逼近最优联合贝叶斯目标信念：

$$\mathcal{L}_{\text{FR}} = \left(\frac{1}{2}\mathcal{D}_{\mathrm{KL}}(B_{tg}^{\mathrm{Joint}} \,\|\, B_{tg}^{\mathrm{Net}}) + \frac{1}{2}\mathcal{D}_{\mathrm{KL}}(B_{tg}^{\mathrm{Net}} \,\|\, B_{tg}^{\mathrm{Joint}})\right)^{\alpha}, \quad \alpha = 0.5$$

实验 2 的 RCC 采用交替/并行无共享梯度更新：分类器最小化带熵正则（$\beta_1$）的稀疏二元奖励交叉熵损失 $\mathcal{L}_{\text{Classifier}}$；生成器最小化奖励加权的自监督 Jeffreys 散度 $\mathcal{L}_{\text{Generator}}^\star = \frac{1/R}{d_o}\mathcal{L}_{\text{Generator}} + \frac{1 - 1/R}{\langle \delta(a - r_g)\rangle}\mathcal{L}_{\text{Generator}}^\delta + \mathcal{L}_{\text{reg}}$，并对信念与概率使用可微软裁剪（$\epsilon_{\text{clip}} = 10^{-3}$）防止梯度消失。实验 3 的 A2C 控制器采用标准优势回归、策略梯度与熵奖励（$\beta_{\text{cntrl}} = 0.05$）联合优化，全部模型使用 Adam 优化器，网络隐藏维数 $N=1000$，默认环境参数为 $T=30, d_{\mathcal{E}}=30, |\mathcal{S}|=500, R=10, d_o=5, \lambda=2$。

## 实验关键数据

### 主实验
三组核心实验分别验证了分解遗憾对循环动力学推理的预测力、RCC 从稀疏奖励中学习组合泛化的能力，以及基于想象经验的零样本控制效果：

| 实验与场景 | 评测指标 | 本文方法 | 对比基线 / 理论参照 | 核心结果与结论 |
|---|---|---|---|---|
| 实验 1：已知 $Z$ 推理（$C=1$, $\text{FR}=0$） | 末步目标准确率（$n=5$ 种子） | 全训练 LSTM RNN 达 Joint Bayes 最优 | ESN 达 Joint Bayes 最优 | 无潜变量交互时两者差距完全消失 |
| 实验 1：已知 $Z$ 推理（$C=2, 3$, $\text{FR}>0$） | 末步目标准确率与校准度 | 全训练 RNN 达 Joint Bayes 最优（第 880 回合超越 Naive Bayes）且置信度校准 | ESN 精准停滞在 Naive Bayes 水平并出现过自信幻觉 | 相对准确率比值与 Joint/Naive Bayes 理论比值完全吻合 |
| 实验 2：未知 $Z$ 组合泛化（$C=2$, 10% 测试变量） | 全测试变量组合回合准确率 | RCC（RL 分类器 + SSL 生成器）在 $|\mathcal{S}| \ge 250$ 稳定泛化且误差对 FR 不敏感 | 仅由分类器反传梯度学嵌入（3/17 种子停滞于随机水平 0.1） | 自监督生成器梯度是间接学会测试变量嵌入的关键 |
| 实验 3：全新组合零样本控制（$C=2$, $R^C=100$） | 500 回合后真实最优奖励占比（$n=20$） | 离线 A2C + RCC 生成器：**99.3%** | 离线 A2C + Joint Bayes 真值：**99.5%**；在线交互 A2C：无优势 | 仅靠想象空间离线训练即逼近真值理论上限，无需真实干预 |

### 消融实验
针对信念更新形式、监督粒度、嵌入梯度路径与变量池规模的系统消融结果如下：

| 消融维度与配置 | 关键现象 / 指标表现 | 说明 |
|---|---|---|
| 实验 1：边际更新 + 边际监督（$C=2$） | RNN 达最优；ESN 停滞在 Naive Bayes（仿射计数解释 $>97\%$ 对数信念方差） | 传统 ESN 扫描谱半径/泄漏率/正则在 $N=1000$ 均低于 Naive Bayes，$N=8000$ 才勉强追平 |
| 实验 1：联合更新（$\mathbb{R}^{R^C}$）+ 边际监督 | ESN 仍停滞在 Naive Bayes；RNN 超越 Naive Bayes 但随宽度 $N$ 饱和 | 边际监督在联合输出上产生自加权门控，真值门控常跌破 $1/R^C$ 导致梯度窒息 |
| 实验 1：联合更新 + 全联合监督（$\mathcal{D}_{\mathrm{KL}}$） | ESN 与 RNN 误差均随宽度 $N$ 稳定下降并逼近最优 | 全联合监督在累计输出上严格凸且无门控，证明 ESN 受限于可学性而非表达力 |
| 实验 2：嵌入梯度路径（17 种子，打乱观测顺序） | 生成器路径：0/17 种子停留在随机水平；分类器路径：3/17 种子停留在 0.1 | 解耦的自监督生成器梯度显著提升表征学习稳定性与收敛速度 |
| 实验 2：生成器条件动作来源与 $|\mathcal{S}|$ 规模 | 仅真值 $r_g$ / Naive Bayes 动作随 FR 退化；Joint Bayes 从 $|\mathcal{S}|=125$ 泛化；RCC 从 $|\mathcal{S}|=250$ 泛化 | 经验相变律 $|\mathcal{S}_{\text{Training}}| > d_{\mathcal{E}}\frac{\sinh x}{x}$（预测 $|\mathcal{S}|\ge 87$）在 92% 运行中精准命中 |

### 关键发现
- **高 FR 样本决定泛化跃迁**：仅用低 FR 时间步训练的网络无法泛化到高 FR 区域；反过来，仅用高 FR 步骤（如 $\text{FR}>1$ 或 $>3$）训练虽然初期收敛较慢，却能迅速泛化到全部 FR 区间（Appendix Fig. 18）。网络在训练中总是先展开低 FR 区域的信念网格，跨越 Naive Bayes 阈值后才真正展开高 FR 区域。
- **置信度与准确率脱钩的理论根源**：当智能体无法捕获分解遗憾时，对多步观测的错误条件独立假设会把本应互为上下文的证据误当成同向强化信号，导致 $P(\text{Hit})$ 分布出现低于随机猜测的孤立尖峰，且随 $C$ 与 FR 增大愈发过度自信。
- **低秩矩阵补全决定组合泛化的相变阈值**：测试变量之间的交互矩阵块在训练中从未被直接观测，本质上是秩不超过 $d_{\mathcal{E}}$ 的低秩矩阵补全问题。只有当训练变量池规模超过非线性信噪比修正的临界阈值 $|\mathcal{S}_{\text{Training}}| > d_{\mathcal{E}}\sinh(x)/x$（其中 $x = 2\,\mathrm{Var}(2\pi z)$）时，组合泛化才会自发涌现。

## 亮点与洞察
- **用分解遗憾搭建「环境统计量 ↔ 神经网络失败模式」的精确桥梁**：作者没有停留在泛泛的组合泛化基准评测，而是通过可解析的 KL 散度指标 FR，直接把信息论中的交互信息、语义信息与 ESN 性能瓶颈、幻觉过自信现象精确对应起来，为衡量智能体是否超越刺激-反应策略提供了定量门槛。
- **揭示联合信念空间下部分反馈的「自加权门控」优化病态**：作者在消融中敏锐发现，即使给 ESN 提供足以无记忆精确推理的 $R^C$ 维联合输出，仅靠目标边际反馈依然无法学出最优解，并将其统一到 EM 算法、MoE 责任权重与 Softmax 策略梯度的同类优化停滞机制下，解释了为何「与反馈压缩度匹配的边际信念 + 可塑循环动力学」反而是更易优化的方案。
- **可迁移的 RCC 无梯度耦合与神经科学假说**：将策略推理（稀疏 RL）与表征学习（自监督生成）做无共享梯度解耦，避免稀疏奖励噪声破坏潜嵌入的思路，可直接迁移至部分可观测世界模型与离线强化学习表征学习中；同时作者将海马体（HPC，压缩时空序列为组合嵌入）与眶额皮层（OFC，募集表征管理 FR 与评估想象结果）的分工纳入同一信息论框架，极具跨学科启发。

## 局限与展望
- **任务相关潜变量集合假设已知**：当前实验假设每个回合中活跃的潜变量身份 $c \in \mathcal{C}$ 已知，省去了从原始感知流中发现和解耦潜变量的步骤；未来需结合无监督潜变量发现方法（如 VASE）补齐这一前提。
- **环境时空结构抽象且规模受限**：认知网格世界刻意抽离了观测的时空动态，且 RCC 与零样本控制仅在 $C=2$ 的小上下文（$R^C=100$）下完成验证；当 $C$ 增大时，A2C 的联合动作空间仍呈指数增长，且交互参数仅基于单频正弦构造，尚未扩展至多频傅里叶基或稀疏嵌入。
- **序列模型架构覆盖单一**：实验仅对比了 LSTM 与 ESN，尚未考察 Transformer 等基于注意力机制的序列模型在实现历史依赖边际更新时的内部机制差异，也未系统评估当生成器存在较大拟合误差时，离线想象控制的性能退化边界。

## 相关工作与启发
- **vs V-JEPA 2-AC / 世界模型（Dreamer）**: 大规模世界模型直接从高维像素学习时空潜动力学，但难以剥离组合推理本身的信息论瓶颈；本文借鉴 V-JEPA 2-AC 将表征与分类/控制解耦的思想，在解析可控的最小 POMDP 中给出了从稀疏奖励学会组合交互的存在性证明。
- **vs 经典解耦表征（$\beta$-VAE 等）与组合基准（Alchemy / CompoSuite）**: 经典视觉解耦聚焦观测空间中独立因子的无干扰重组，而 Alchemy 等基准混合了显式结构与环境干预探索；本文严格聚焦「潜空间内相互干涉的隐式交互」，证明非零 FR 是需要组合表征的必要条件，但跨环境泛化还必须满足变量池多样性的临界相变条件。
- **vs 神经科学相关性信息度量（$\Delta I$ 与语义信息）**: 期望分解遗憾在数学上对应神经编码中衡量神经元相关性重要性的 $\Delta I$，并与 Kolchinsky & Wolpert 的语义信息形成直接呼应——交互信息只有在影响目标动作信念（即产生非零 FR）时才真正转化为对生存有意义的语义信息。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 提出分解遗憾与认知网格世界，将信息论、循环动力学优化病态、组合泛化相变与零样本控制有机统一。
- 实验充分度: ⭐⭐⭐⭐☆ 理论推导与三组递进实验环环相扣，消融覆盖全面且揭示多个反直觉现象，但 RCC 与控制实验局限在 $C=2$ 小规模。
- 写作质量: ⭐⭐⭐⭐⭐ 问题切入极深，逻辑严密，正文精炼且附录的数学证明与机制分析极为扎实。
- 价值: ⭐⭐⭐⭐☆ 为研究潜空间组合泛化与世界模型推理提供了极佳的理论工具与最小化基准，对 RL 表征学习与计算神经科学均有长期启发。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Compositional Transduction with Latent Analogies for Offline Goal-Conditioned Reinforcement Learning](../../ICML2026/reinforcement_learning/compositional_transduction_with_latent_analogies_for_offline_goal-conditioned_re.md)
- [\[ICLR 2027\] Latent World Models Should Plan with Distances Along the Latent Manifold](latent_world_models_should_plan_with_distances_along_the_latent_manifold.md)
- [\[ICLR 2027\] Regret Analysis of Retry-Based Bandits](regret_analysis_of_retry-based_bandits.md)
- [\[ICML 2026\] COLLIE: Guiding Skill Discovery in Semantically Coherent Latent Space](../../ICML2026/reinforcement_learning/collie_guiding_skill_discovery_in_semantically_coherent_latent_space.md)
- [\[NeurIPS 2025\] Dynamics-Aligned Latent Imagination in Contextual World Models for Zero-Shot Generalization](../../NeurIPS2025/reinforcement_learning/dynamics-aligned_latent_imagination_in_contextual_world_models_for_zero-shot_gen.md)

</div>

<!-- RELATED:END -->
