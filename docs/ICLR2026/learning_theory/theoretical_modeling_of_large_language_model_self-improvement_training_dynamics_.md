---
title: >-
  [论文解读] Theoretical Modeling of Large Language Model Self-Improvement Training Dynamics Through Solver-Verifier Gap
description: >-
  [ICLR 2026][学习理论][自提升] 这篇论文把 LLM「自提升」训练过程建模成一组受物理势能启发的耦合微分方程，用「求解器能力」与「验证器能力」之间的差距来驱动两者随训练轮次的指数式收敛，从而可以拟合真实训练曲线、量化自提升的能力上限，并进一步分析「跨提升」中外部数据该如何分配。 领域现状：自提升（self-imp…
tags:
  - "ICLR 2026"
  - "学习理论"
  - "LLM 自提升"
  - "训练动力学"
  - "自提升"
  - "求解器-验证器差距"
  - "不确定性"
  - "跨提升"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/learning_theory/theoretical_modeling_of_large_language_model_self-improvement_training_dynamics_/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/learning_theory/theoretical_modeling_of_large_language_model_self-improvement_training_dynamics_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Theoretical Modeling of Large Language Model Self-Improvement Training Dynamics Through Solver-Verifier Gap

**会议**: ICLR 2026  
**OpenReview**: [https://openreview.net/forum?id=Hh7x3c0cZl](https://openreview.net/forum?id=Hh7x3c0cZl)  
**代码**: 待确认  
**领域**: 学习理论 / LLM 自提升 / 训练动力学  
**关键词**: 自提升, 求解器-验证器差距, 训练动力学, 不确定性, 跨提升  
**网页版**: [https://papernotes.org/ICLR2026/learning_theory/theoretical_modeling_of_large_language_model_self-improvement_training_dynamics_/](https://papernotes.org/ICLR2026/learning_theory/theoretical_modeling_of_large_language_model_self-improvement_training_dynamics_/)  

## 一句话总结
这篇论文把 LLM「自提升」训练过程建模成一组受物理势能启发的耦合微分方程，用「求解器能力」与「验证器能力」之间的差距来驱动两者随训练轮次的指数式收敛，从而可以拟合真实训练曲线、量化自提升的能力上限，并进一步分析「跨提升」中外部数据该如何分配。

## 研究背景与动机
**领域现状**：自提升（self-improvement）是 LLM 在不依赖外部数据的前提下提升性能的重要手段——用预训练模型自己生成数据、再用这些数据微调自己。STaR、Self-Rewarding、Constitutional AI 等一系列工作经验上证明了它在推理、对齐、规划等任务上确实有效。

**现有痛点**：但人们基本只知道「它能涨点」，却说不清「它为什么涨、涨到哪儿停」。自提升过程中模型能力到底沿着什么轨迹演化、有没有一个可预测的极限、什么因素决定这个极限，这些训练动力学层面的问题几乎是空白。缺乏理论模型，就只能盲目地多训几轮试一试，既不知道何时该停，也不知道能不能再往上突破。

**核心矛盾**：自提升能涨点这件事本身就有点反直觉——模型用自己生成的数据训自己，信息看似没有净增加，性能凭什么提升？前人（Song et al. 2025、Huang et al. 2025）给出的关键线索是「生成-验证差距」：模型**评判**一个答案好坏的能力，往往强于它**直接生成**好答案的能力。自提升正是把这部分「验证更强」的信息蒸馏回生成端。但前人停留在静态地刻画这个差距与预训练算力的关系，没有把它写进一个能描述整条训练轨迹的动态模型。

**本文目标**：建立一个能刻画自提升**全程动力学**的理论框架，要能（i）解释求解器/验证器能力如何随训练轮次演化，（ii）量化自提升的能力上限并能用少量早期数据拟合预测，（iii）推广到使用少量外部数据的「跨提升」并回答外部数据该怎么分配。

**切入角度**：作者把求解器能力 $U_s(t)$ 与验证器能力 $U_v(t)$ 看作两个随时间变化的「能量」，借用物理中「势能驱动系统向平衡演化」的类比——能力差距越大，驱动力越强，两者就越快地相互靠拢并各自收敛。

**核心 idea**：用一组以「能力差距」为驱动力的耦合微分方程，把自提升训练动力学写成可解析、可拟合、可外推的指数收敛律。

## 方法详解

### 整体框架
论文要解决的是「给定一个自提升训练过程，能否用一个简洁的数学模型预测它的能力曲线和最终极限」。整体思路分三层：先用**不确定性**给「求解器能力」和「验证器能力」下可计算的定义；再假设两者的变化由「能力差距势能」驱动，写出一组耦合微分方程；最后求解这组方程得到指数收敛律，并把这套机制扩展到引入外部数据的跨提升场景。

整个自提升的一步循环是：模型对每个 prompt 生成响应（求解器输出）→ 再用 Best-of-N 让模型自己挑出最优响应（验证器输出）→ 用验证器选出的高质量响应去微调模型。论文不改这个训练流程，而是把它**抽象成动力学**：训练把求解器往验证器的水平拉，差距越大拉得越快，差距收缩到某个非零极限时训练饱和。后面的「关键设计」按「能力定义 → 动力学方程 → 收敛极限 → 跨提升扩展」的顺序展开，与上面这条主线一一对应。

这是一篇以机制分析和闭式推导为主的理论论文，核心是公式而非多模块流水线，因此不另配框架图，下面用公式把每一步讲清。

### 关键设计

**1. 用不确定性定义求解器能力与 Best-of-N 验证器能力**

要做动力学建模，第一步得把抽象的「能力」变成可计算、可微分的量。论文沿用 Huang et al. (2025) 的做法，用模型对响应的**负对数似然（不确定性）** 来度量能力：对响应 $\hat{y}$ 和模型 $f$，定义 $U_f(\hat{y}) = -\log \pi_f(\hat{y}\,|\,x)$，不确定性越低代表能力越高。在此基础上区分两类能力：求解器对每个 prompt 直接采样一个响应 $\hat{y}_i \sim \pi_f(\cdot|x_i)$，其平均不确定性即求解器不确定性 $U_s(t)$；验证器则先采样 $N$ 个候选、让模型给每个候选打分 $s(\hat{y}_{i,j})\in[0,1]$，再用一个混合的 Best-of-N 准则挑出最优响应

$$\hat{y}^{\text{BoN}}_i = \arg\min_{\{\hat{y}_{i,j}:\, s(\hat{y}_{i,j})\ge \sigma\}} \frac{1}{L(\hat{y}_{i,j})} U_f(\hat{y}_{i,j}|x_i),$$

即先用阈值 $\sigma$ 滤掉低分候选，再在剩下的里挑不确定性最低的，并用 $1/L(\hat{y})$ 惩罚过短响应。其平均不确定性即验证器不确定性 $U_v(t)$。这个 BoN 设计的巧妙在于：它把「模型的判别力」灌进了选出的响应里——验证器输出综合了打分能力和生成池，因此 $U_v$ 通常优于 $U_s$，这正是自提升能涨点的信息来源。论文相比 Huang et al. 的差别是额外用阈值剔除低分候选，目的是把更多验证信息塞进 BoN 响应。

**2. 用势能驱动的耦合微分方程刻画训练动力学**

有了 $U_s(t)$、$U_v(t)$ 后，核心问题是它们怎么随训练轮次 $t$ 演化。直接从神经网络一阶原理推导不可行，作者改用复杂系统里常见的**唯象建模**，借用物理势能的类比。先定义能力差距 $G(t) \triangleq U_s(t) - U_v(t)$，并假设两类能力的变化都由一个差距势能 $E(t)=f(G(t))$ 驱动（$f$ 单调递增、$f(0)=0$）：

$$\frac{dU_s(t)}{dt} = -\alpha E(t), \qquad \frac{dU_v(t)}{dt} = -\beta E(t),$$

其中 $\alpha>\beta\ge 0$，表示求解器的下降（即能力提升）比验证器更快——这对应「训练把弱的求解器往强的验证器拉」的直觉。两式相减即得差距的演化 $dG/dt = -(\alpha-\beta)E(t)$。由于非线性 $f(G)$ 一般没有闭式解，作者对势能做一阶泰勒展开线性化 $E(t)\approx kG(t)-b$（论文用 Phi-4-mini 实测 $G$ 与 $dG/dt$ 的散点呈强线性，$R^2$ 高达 0.966，支撑了这个近似）。这套「能力差距即驱动力」的建模是全文的支点：它把一个看不透的训练过程压缩成两个能力变量加几个常数的低维动力系统。

**3. 解出指数收敛律并量化能力上限**

线性化后微分方程可解。Proposition 3.1 给出闭式动力学：差距、求解器、验证器都按同一速率指数收敛到各自极限，

$$G(t)\approx \delta e^{-k(\alpha-\beta)t} + G_\infty,\quad U_s(t)\approx \alpha' e^{-k(\alpha-\beta)t} + U_{s,\infty},\quad U_v(t)\approx \beta' e^{-k(\alpha-\beta)t} + U_{v,\infty},$$

其中 $\delta = U_{s,0}-U_{v,0}-b/k$，$\alpha'=\alpha\delta/(\alpha-\beta)$，$\beta'=\beta\delta/(\alpha-\beta)$，收敛极限 $G_\infty=b/k$。这套解给出三条有用结论：（i）求解器的终极不确定性对初始差距 $G_0$ 的偏导是负常数 $\partial U_{s,\infty}/\partial G_0 = -\beta/(\alpha-\beta)$（Corollary 3.1）——**初始差距越大，最终求解器能力越强**，从理论上印证了「差距是自提升驱动力」的核心直觉；（ii）达到收敛容差 $\epsilon$ 所需训练轮数满足 $t>\ln(\delta/\epsilon)/[k(\alpha-\beta)]$（Corollary 3.2），这给了实践中「先训几轮拟合参数、再外推总轮数 $T$」的可操作指南；（iii）能力差距收敛到非零的 $G_\infty=b/k$，意味着光靠自提升存在天花板。这一步把抽象方程转成了可量化、可预测训练成本的工具，是理论框架真正落地的关键。

**4. 跨提升扩展：外部数据只动验证器，且分配时机无关紧要**

既然自提升受限于验证能力的天花板，自然的破局办法是引入外部数据增强验证器——论文称为**跨提升（cross-improvement）**。关键洞察是：外部数据只通过**验证步骤**影响框架。设总共有 $M$ 条来自更强模型的外部数据，第 $t$ 轮分配比例 $\eta_t$（$\sum_t \eta_t=1$），被选中的 prompt 用外部数据当作 BoN 响应。外部数据对验证器能力的提升建模为 $U_v^c(t)=(1+\gamma\eta_t)^{-1}U_v(t-1)$，$\gamma>0$ 表示外部验证器确实更强。把这套代入原动力学求解，Proposition 5.1 给出终极不确定性向量的近似解，并得到一个反直觉但实用的结论：**求解器的最终能力只依赖于 $\sum_t \eta_t$（外部数据的总量），而与每一轮具体怎么分配无关**。换句话说，只要 $\gamma>0$，跨提升一定优于自提升（总量 $\sum\eta_t=1$ vs $0$），但你把外部数据全用在开头、均匀铺开、还是全留到最后，最终结果几乎一样。这跟「外部数据稀缺时用在哪个阶段都行」的经验观察吻合，也给资源受限下的数据调度松了绑。

### 损失函数 / 训练策略
训练目标就是验证器不确定性：单步损失 $\mathcal{L}_t(f)\triangleq U_v(t)=-\frac{1}{n}\sum_i \log\pi_f(\hat{y}^{\text{BoN}}_i(t)|x_i)$。最小化它等于提升模型生成 BoN（高质量）响应的似然，从而把验证器的判别力蒸馏进求解器。实现上用 LoRA 做监督微调以提效；验证方法有 TrueFalse（TF）与 Quality Evaluation（QE）两种。

## 实验关键数据

### 主实验：指数律拟合验证
作者在 Phi 系列（Phi-4-mini / Phi-3.5-mini / Phi-3-mini）与 Llama（Llama-3.2-3B / Llama-3.1-8B）上、在 Math 与 GSM8k（及 ProntoQA、MBPP）上跑 10 轮自提升，用指数模型拟合不确定性曲线。

| 设置（Phi-4-mini，train split） | 求解器 $R^2$ | 验证器 $R^2$ | 差距 $R^2$ |
|--------|------|------|------|
| Math (QE) | 0.998 | 0.981 | 0.981 |
| GSM8k (QE) | 0.996 | 0.966 | 0.948 |
| Math (TF) | 0.998 | 0.979 | 0.984 |
| GSM8k (TF) | 0.998 | 0.980 | 0.989 |

四种设置下 $R^2$ 均 $>0.9$，求解器/验证器不确定性及其差距都被指数函数很好地刻画，直接验证了 Proposition 3.1 的指数收敛律。同时实验观测到：自提升过程中求解器与验证器准确率同步上升、不确定性同步下降，且验证器始终优于求解器、差距 $G(t)$ 逐渐收缩。

### 训练阶段对动力学的影响（EvoLM, Llama-2 1B）
| 阶段 | 求解器初始幅度 $\alpha'$ | 衰减率 | 求解器极限 $U_{s,\infty}$ |
|------|------|------|------|
| Base-SFT | 146.3 | 0.244 | 45.6 (R²=0.999) |
| Mid-train | 83.1 | 0.182 | 20.3 (R²=1.000) |
| Post-train | 16.0 | 0.074 | 13.9 (R²=0.999) |

控制架构、只改训练阶段后发现：Base 模型可塑性最高（初始差距最大、衰减最快），中训降低了初始势能并抬高初始能力，后训模型则呈现「动态饱和」——能力差距已被压到很小、几乎没有可提升空间，印证了渐近收敛理论。

### 跨提升的数据分配策略（外部数据来自 DeepSeek-V3）
| 策略 | Phi-4-mini Math(%) | Phi-4-mini GSM8k(%) | Llama-3.2-3B Math(%) |
|------|------|------|------|
| Initial | 30.31 | 73.42 | 36.02 |
| Baseline（纯自提升） | 45.08 | 88.53 | 49.16 |
| Early（全在首轮） | 46.33 | 88.54 | 53.48 |
| Uniform（均匀分配） | 46.56 | 88.44 | 52.74 |
| Late（全在第 8 轮） | 45.83 | 88.90 | 51.31 |

三种分配策略之间差距极小（Phi-4-mini Math 上 Max-Min 仅 0.73，GSM8k 仅 0.46），验证了 Proposition 5.1「最终结果只取决于外部数据总量、与分配时机无关」的结论。同时三策略平均都不低于纯自提升 baseline（Llama Math 上 +3.35），说明外部数据确实增强了验证能力。

### 关键发现
- 自提升的本质驱动力是「求解器-验证器差距」：实验中验证器在各模型-任务对上一致优于求解器，且初始差距越大、求解器最终能力越强，与 Corollary 3.1 一致。
- 自提升有非零能力天花板（$G_\infty=b/k$），后训模型已接近饱和，继续自提升收益有限——想突破需引入外部数据。
- 跨提升的有效性取决于外部模型的验证能力是否显著超过原模型：Llama-3.2-3B 在 GSM8k 上反而略降（-0.77 vs baseline），因为外部验证优势不够。

## 亮点与洞察
- **把训练过程当物理系统建模**：用势能/能力差距类比写出耦合微分方程，是把「说不清的自提升」压成低维可解析系统的关键一招，思路可迁移到其他「自我博弈/自我蒸馏」类训练的动力学分析。
- **少量早期数据即可外推总训练成本**：Corollary 3.2 把「该训多少轮」变成可计算的公式，先训几轮拟合 $\alpha,\beta,k$ 就能预测收敛点，省去盲目多训。
- **「分配时机无关、只看总量」的结论很实用**：在 API 调用预算紧张时，跨提升的外部数据可以随便往哪个阶段塞，工程上极大放松了调度约束。
- **统一了自提升与跨提升**：外部数据只通过验证器项进入同一套方程，两种范式被纳入同一理论框架，差别只是验证能力被外部数据抬升与否。

## 局限与展望
- **唯象建模，缺微观机理**：方程是物理类比+泰勒线性化拼出来的，没从神经网络一阶原理推导，作者也承认「为什么训练动力学恰好服从这套物理模型」仍是开放问题。
- **关键参数 $\alpha,\beta$ 是拟合量而非可预测量**：它们与模型架构、数据的关系尚不清楚，目前只能事后拟合、难以事前预测一个新模型的自提升上限。
- **跨提升假设时间不变性**：$\gamma$ 被设为时不变常数，现实中外部验证器的相对优势可能随训练阶段变化，作者列为未来工作。
- **能力度量绑定不确定性**：用负对数似然代表能力，对无 ground-truth 任务是合理近似，但与「真实任务准确率」之间的偏差在某些场景可能放大结论误差。

## 相关工作与启发
- **vs Song et al. (2025)**：他们提出「生成-验证差距」并研究其与预训练算力的静态关系；本文继承这一概念（并致谢其奠基性贡献），但重点从静态刻画转向**整条训练轨迹的动力学建模**，并能拟合外推。
- **vs Huang et al. (2025)**：他们用「sharpening 机制」解释验证步骤如何强化高质量序列，本文的训练策略沿用其设定，但 BoN 额外加了分数阈值剔除以注入更多验证信息，且核心在于推导动力学方程而非机制定性。
- **vs 自蒸馏理论工作（Mobahi 2020 等）**：以往理论多给线性模型/神经网络的收敛率，本文专门面向 LLM 自提升的训练动力学，填补了这一空白。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次把 LLM 自提升训练动力学写成可解析、可拟合、可外推的物理启发微分方程框架。
- 实验充分度: ⭐⭐⭐⭐ 多模型多数据集拟合 $R^2>0.9$、含训练阶段与跨提升消融，但模型规模偏小（≤8B）、任务以数学为主。
- 写作质量: ⭐⭐⭐⭐ 推导清晰、直觉与公式对应紧密；部分符号与近似细节需对照附录。
- 价值: ⭐⭐⭐⭐⭐ 给出可预测自提升上限、可指导训练轮数与外部数据分配的实用工具，理论与实践都有抓手。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Reshaping Reasoning in LLMs: A Theoretical Analysis of RL Training Dynamics through Pattern Selection](reshaping_reasoning_in_llms_a_theoretical_analysis_of_rl_training_dynamics_throu.md)
- [\[ICLR 2026\] Unveiling the Basin-like Loss Landscape in Large Language Models](unveiling_the_basin-like_loss_landscape_in_large_language_models.md)
- [\[ICLR 2026\] Theoretical Analysis of Contrastive Learning under Imbalanced Data: From Training Dynamics to a Pruning Solution](theoretical_analysis_of_contrastive_learning_under_imbalanced_data_from_training.md)
- [\[ICLR 2026\] Optimizing Data Augmentation through Bayesian Model Selection](optimizing_data_augmentation_through_bayesian_model_selection.md)
- [\[ICLR 2026\] A Theoretical Analysis of Mamba's Training Dynamics: Filtering Relevant Features for Generalization in State Space Models](a_theoretical_analysis_of_mambas_training_dynamics_filtering_relevant_features_f.md)

</div>

<!-- RELATED:END -->
