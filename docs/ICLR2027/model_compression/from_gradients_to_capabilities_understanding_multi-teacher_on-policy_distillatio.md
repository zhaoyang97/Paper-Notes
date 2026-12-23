---
title: >-
  [论文解读] From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation
description: >-
  [ICLR 2027][模型压缩][多教师在线蒸馏] 本文系统剖析了多教师在线策略蒸馏（MOPD）中从教师监督信号到学生参数更新与任务能力的完整传导链条，揭示了损失平均规则的隐式响应加权效应、Adam 一阶动量对教师差异的掩盖、BF16 舍入造成的伪稀疏表象，以及更高精度的词表梯度近似并不必然转化为更优任务能力的反直觉现象。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "多教师在线蒸馏"
  - "损失归一化"
  - "优化器动量"
  - "词表截断"
  - "参数更新分析"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation

**会议**: ICLR 2027  
**arXiv**: [2610.02179](https://arxiv.org/abs/2610.02179)  
**OpenReview**: [https://openreview.net/forum?id=kqCLUujaMh](https://openreview.net/forum?id=kqCLUujaMh)  
**论文**: [arXiv](https://arxiv.org/abs/2610.02179) / [OpenReview PDF](https://openreview.net/pdf?id=kqCLUujaMh)  
**领域**: 模型压缩  
**关键词**: 多教师在线蒸馏, 损失归一化, 优化器动量, 词表截断, 参数更新分析  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio/](https://papernotes.org/ICLR2027/model_compression/from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio/)  

## 一句话总结
本文系统剖析了多教师在线策略蒸馏（MOPD）中从教师监督信号到学生参数更新与任务能力的完整传导链条，揭示了损失平均规则的隐式响应加权效应、Adam 一阶动量对教师差异的掩盖、BF16 舍入造成的伪稀疏表象，以及更高精度的词表梯度近似并不必然转化为更优任务能力的反直觉现象。

## 研究背景与动机
强化学习（RL）能够在数学、代码、指令遵循与科学推理等单一领域训练出极强的专家模型，但如何把多个领域专家的能力无损融合进同一个学生模型仍是后训练的核心难题。多教师在线策略蒸馏（Multi-Teacher On-Policy Distillation, MOPD）通过在学生自生成的响应上引入各领域教师的下一词元（next-token）概率分布，已成为当前主流的能力整合范式。然而实践表明，拥有强大的领域教师并不保证学生能同时习得所有优势，现有方案（如 Open-MOPD、Nemotron 3 Ultra 等）在损失归一化方式和词表截断策略上莫衷一是：有的按全局词元平均，有的均衡各领域权重，有的只用单个采样词元的策略梯度（PG）代理损失，有的则引入 top-$k$ 词表 KL 散度，但各方报告的收益甚至相互矛盾。

造成这些分歧的根源在于，现有工作大多直接观察端到端评测分数，而忽略了「教师损失 → 梯度聚合 → 优化器更新 → 数值精度写回 → 最终能力」这条中间传导机制。具体来说，平衡领域权重是否就消除了响应长度偏差？不同教师的梯度在经过共享优化器状态后还保留多少差异？文献中观察到的「稀疏参数更新」究竟是蒸馏本身的特性，还是低精度格式带来的错觉？在固定前缀上更逼近全词表 KL 梯度的损失，是否一定能带来更高的下游准确率？

本文基于 Qwen3-1.7B（配四个同初始化 GRPO 领域教师）和补充诊断模型 SmolLM3-3B，通过在完全相同的学生参数、响应批次和优化器状态下做受控对照，将监督选择、梯度方向、优化器步进与最终任务学习曲线直接挂钩。**核心 idea：将 MOPD 拆解为「损失聚合加权—优化器动量与精度过滤—词表监督广度」三层机制进行同态受控诊断，证明响应权重、词表截断与优化器历史三者深度耦合，必须联合设计而非孤立调优。**

## 方法详解

### 整体框架
本文并非提出单一新模块，而是构建了一套面向 MOPD 训练全链条的受控诊断与建模框架。在每个训练步，学生模型 $p_\theta$ 为来自数学、代码、指令遵循与科学四个领域的提示词分别采样在线响应，再由对应领域的冻结教师 $q_d$ 对每个前缀 $h_t=(x,y_{<t})$ 打分。随后，框架沿三条轴线解耦分析信号如何演变为参数变化与任务分数：首先通过三种损失平均规则与协方差恒等式量化「领域间」与「领域内」的隐式响应加权；其次在固定参数与缓存优化器状态下分离当前梯度与 Adam 一阶动量，并同步追踪 FP32 主权重与 BF16 模型权重的真实位移；最后对比单采样 PG、师生交集 Top-$k$ KL 与全词表 KL 的概率覆盖率、梯度余弦相似度及 500 步端到端能力曲线。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["四领域提示词与学生在线响应<br/>冻结领域教师逐前缀打分"] --> B["词表截断与交集 KL 损失<br/>PG / Top-k 交集 KL / 全词表 KL"]
    B --> C["损失平均规则与隐式加权<br/>GT / DT / DR 与协方差分解"]
    C --> D["优化器动量剥离与精度审计<br/>Adam vs SGD · FP32 vs BF16"]
    D --> E["参数更新方向与四领域能力评测<br/>MATH-500 / LCB / IFBench / GPQA"]
```

### 关键设计

**1. 词表截断与交集 KL 损失：用师生共享候选集兼顾工程可行性与梯度保真度**

标准全词表逆向 KL（Full KL）在词表庞大时显存与通信开销极高，而单采样策略梯度代理损失 $\ell_{\mathrm{PG}}(y_t) = -\operatorname{sg}[\log q_d(y_t)-\log p_\theta(y_t)]\log p_\theta(y_t)$ 虽然在固定前缀下对全词表 KL 梯度无偏，但单次采样方差极大。此外，直接做学生 Top-$k$ 蒸馏需要按位置向教师查询动态词元 ID，而 SGLang 等推理引擎的 `token_ids_logprob` 接口不支持逐位置动态 ID 列表，若改为查询整条响应的并集会导致返回张量膨胀至 $L \times |U|$。

为此，作者采用师生 Top-$k$ 交集 KL 损失（Top-$k$ intersection KL）：先分别获取学生与教师各自的 Top-$k$ 候选集 $S_k$ 和 $T_k$，在本地按位置取交集 $I_k = S_k \cap T_k$，并对交集内的全词表概率重新归一化得到 $\bar{p}_\theta^{I_k}$ 与 $\bar{q}_d^{I_k}$，再计算逆向 KL：

$$\ell_{\mathrm{top}\text{-}k} = \sum_{v \in I_k} \bar{p}_\theta^{I_k}(v) \log \frac{\bar{p}_\theta^{I_k}(v)}{\bar{q}_d^{I_k}(v)}$$

由于归一化概率仅依赖 $I_k$ 内的 logits，交集外词元的梯度严格为零，空交集则损失记零。在 Qwen3-1.7B 上，$I_{64}$ 平均保留了超过 99.9% 的学生总概率质量，梯度方向与全词表 KL 的余弦相似度超过 0.999；但在分布更分散的 SmolLM3-3B 上，即便平均覆盖率达 98.56%，仍有 3.65% 的前缀覆盖低于 90%，导致相对梯度误差最高达 24.54%，揭示了仅看均值覆盖率的盲区。

**2. 损失平均规则与隐式加权：通过协方差恒等式解耦领域均衡与长度偏置**

在多领域混合批次中，不同领域的响应长度差异悬殊（例如数学的词元数约为指令遵循的 3 倍）。作者统一了三种响应权重公式：全局词元平均（GT）按响应长度占全批次总词元数的比例赋权，导致长响应领域占据主导（数学占约 44% 权重）；领域词元平均（DT，对应 Open-MOPD 的词元占比校正）将各领域总权重固定为 $\lambda_d$，但领域内部仍按响应长度加权；领域响应平均（DR）则同时在领域间和领域内等权平均。

为了精确定量 DT 与 DR 在同一领域内的方向差异，作者给出了领域内梯度的协方差恒等式（其中 $g_i$ 为第 $i$ 条响应的平均梯度，$T_i$ 为其有效长度，$\bar{g}_d, \bar{T}_d$ 为领域内无权均值）：

$$\frac{\sum_{i \in \mathcal{B}_d} T_i g_i}{\sum_{i \in \mathcal{B}_d} T_i} = \bar{g}_d + \frac{\operatorname{Cov}_d(T, g)}{\bar{T}_d}$$

这一分解清晰地说明：仅仅均衡各领域的总权重（DT）并不能消除长度偏置，只要长响应与短响应的系统性梯度存在相关性，协方差项就会将领域梯度拉向长响应及靠后的位置；只有采用 DR 才能消除该偏移。固定参数和批次的测量表明，DT 与 DR 的原始梯度余弦均值仅为 0.68。进一步将最大生成长度从 4K 提升至 8K 时，原始梯度的相对变化幅度严格遵循 GT >> DT >> DR，印证了长度上限变动对词元平均类目标的冲击最大。

**3. 优化器动量剥离与精度审计：区分当前监督信号、共享历史动量与 BF16 舍入伪影**

令人意外的是，虽然 DT 与 DR 的原始梯度余弦只有 0.68，但送入同一个保存的 Adam 状态后，单步参数更新的余弦相似度飙升至 0.96；不同领域教师各自计算的学生更新之间，平均余弦相似度也超过 0.83。为了剥离历史动量与当前梯度的贡献，作者引入了零梯度基线差分，用保存的 Adam 状态 $H$ 分别对当前教师梯度 $g_d$ 和零梯度求步进并相减：

$$\delta U_d = U(g_d; H) - U(0; H)$$

扣除仅由历史动量驱动的漂移 $U(0; H)$ 后，各教师在各自领域输入上的纯更新增量余弦均值骤降至 0.01 以下（即使在共享前缀上也仅约 0.24–0.35）；重置一阶动量 $m=0$ 或改用范数匹配的 SGD 后对齐度同样归零。这说明不同教师看似高度一致的更新，实际上是被共享的 Adam 一阶动量强行对齐的结果。由于在线蒸馏中学生的生成分布不断演化，滞后的历史动量反而可能拖慢对新前缀的适应——事实上，在 PG 损失下，无动量 SGD 在全部三种平均规则上的四任务均分均超过 Adam。

与此同时，对训练前后参数的双精度审计打破了「蒸馏更新天然稀疏」的直觉：在 FP32 主权重中，约 97% 的参数都偏离了初始化，且需要约三分之一的参数才能承载 90% 的平方位移能量；但一旦舍入写回 BF16，仅 7–11% 的权重显示变化，4% 的参数就占了 90% 能量。单步实验更表明，无论用 PG、Top-64 还是全词表 KL，甚至输入零梯度，单步改变的 BF16 权重比例都几乎相同（零梯度时约 0.14%），说明 BF16 变化比例主要反映优化器历史与舍入阈值，而非词表监督广度。

### 损失函数 / 训练策略
实验以 Qwen3-1.7B 为学生，先用 GRPO 从同一初始化独立训练数学、代码、指令遵循（各 500 步）与科学（1,000 步）四个冻结教师（关闭 thinking 模板）。MOPD 阶段每步从四领域各采 16 条提示词（共 64 条，每条 1 个在线响应，温度 1、top-$p$=1、默认上限 4,096 词元），训练 500 步并在 5 个随机种子（42–46）上报告均值与标准差。AdamW 学习率 $2.5 \times 10^{-7}$、$(\beta_1,\beta_2)=(0.9,0.98)$、零权重衰减、全局范数 1 裁剪；无动量 SGD 学习率 $2.5 \times 10^{-2}$。评测覆盖 MATH-500、LiveCodeBench v6、IFBench strict（单次贪婪解码）及 GPQA Diamond（32 次采样平均），允许最长 32,768 词元输出。

## 实验关键数据

### 主实验
下表汇总了 Qwen3-1.7B 在 500 步 MOPD 训练后、5 个随机种子上的四领域准确率及等权均分（%，括号外为均值 ± 标准差）：

| 配置（优化器 / 损失 / 平均规则） | Math (MATH-500) | Code (LCB v6) | IF (IFBench) | Science (GPQA) | Mean |
|---|---|---|---|---|---|
| Initial student | 68.80 | 16.40 | 18.33 | 32.20 | 33.93 |
| Adam / PG / Domain responses (DR) | 73.36 ± 0.79 | 18.26 ± 0.71 | 28.07 ± 1.19 | 35.94 ± 1.42 | 38.91 ± 0.69 |
| Adam / PG / Domain tokens (DT) | 73.28 ± 0.69 | 19.24 ± 0.83 | 27.07 ± 1.01 | 34.93 ± 1.35 | 38.63 ± 0.65 |
| Adam / PG / Global tokens (GT) | 76.32 ± 0.73 | 17.91 ± 0.66 | 27.13 ± 1.24 | 33.81 ± 1.54 | 38.79 ± 0.70 |
| Adam / Top-16 KL / Domain responses (DR) | 75.48 ± 0.89 | 17.73 ± 0.62 | 26.80 ± 1.12 | 35.98 ± 1.31 | 39.00 ± 0.67 |
| Adam / Top-64 KL / Domain responses (DR) | 75.96 ± 0.80 | 18.29 ± 0.75 | 27.33 ± 1.00 | 34.68 ± 1.48 | 39.07 ± 0.68 |
| Adam / Top-64 KL / Domain tokens (DT) | 73.80 ± 0.97 | 18.86 ± 0.69 | 28.33 ± 1.35 | 35.19 ± 1.27 | 39.05 ± 0.72 |
| Adam / Top-64 KL / Global tokens (GT) | 74.20 ± 0.80 | 19.77 ± 0.88 | 28.67 ± 1.20 | 33.38 ± 1.61 | 39.01 ± 0.59 |
| SGD / PG / Domain responses (DR) | 76.48 ± 0.73 | 19.53 ± 0.79 | 28.20 ± 1.12 | 35.56 ± 1.36 | **39.94 ± 0.52** |
| SGD / PG / Domain tokens (DT) | 75.20 ± 0.87 | 20.28 ± 0.92 | 28.47 ± 1.12 | 33.88 ± 1.45 | 39.46 ± 0.55 |
| SGD / PG / Global tokens (GT) | 74.96 ± 1.05 | 19.24 ± 0.73 | 27.53 ± 1.35 | 35.32 ± 1.52 | 39.26 ± 0.60 |

### 消融实验
下表汇总了同态受控诊断中的关键机制指标（梯度/更新对齐度、精度差异、响应长度上限与词表覆盖）：

| 诊断维度 | 对比对象 / 条件 | 关键测量结果 | 说明 |
|---|---|---|---|
| 损失平均与优化器对齐 | DT vs DR（6 批次同态） | 原始梯度余弦 0.68 → Adam 更新余弦 0.96 | 共享 Adam 状态极大抹平了平均规则带来的梯度方向差异 |
| 教师间更新对齐 | 4 教师两两对比（保存 Adam 状态） | 原始更新余弦 >0.83 → 减去零梯度步进后 <0.01 | 领域专属输入上教师纯增量几乎正交，对齐主要来自一阶动量 |
| 数值精度与稀疏性 | FP32 主权重 vs BF16 写回（500 步） | 变化参数占比 97% vs 7–11%；90% 能量占比 ~33% vs ~4% | BF16 舍入隐藏了大量微小 FP32 改动，制造了更新稀疏的表象 |
| 词表梯度保真度（Qwen） | PG（1/16/64 采样）vs Top-64 vs Full KL | 梯度余弦 0.54 / 0.87 / 0.97 vs >0.999 | Top-64 覆盖 >99.9% 概率质量，但任务增益仍高度依赖平均规则 |
| 词表梯度保真度（SmolLM3） | Top-64 交集（初始 / 训练 500 步后） | 均值覆盖 97.42% / 98.56%；<90% 占比 8.42% / 3.65% | 高均值覆盖下相对梯度误差仍达 2.16–24.54% |
| 响应上限倍增（4K → 8K） | 训练 100 步四任务均分差值（8K − 4K） | GT +1.05 / DT +0.32 / DR −0.83 个百分点 | 词元平均规则对生成长度上限变化最敏感 |

### 关键发现
- **损失与平均规则存在强交互，任务增益方向甚至反转**：在 PG 损失下，GT（给数学约 44% 权重）比 DR 在数学上高 3.0 分、科学低 2.1 分；但在 Top-64 交集 KL 下，GT 反而在数学上比 DR 低 1.8 分，却让代码提高 1.5 分。同样，Top-64 相对 PG 在 DR 下令数学高 2.6 分，在 GT 下反而低 2.1 分。
- **无动量 SGD 全面超越 Adam**：在 PG 损失下，SGD 在 DR/DT/GT 三种平均规则下的均分分别比 Adam 高出 1.03、0.83 和 0.47 个百分点，且方差更小，印证了滞后动量在分布持续漂移的在线蒸馏中的负面拖累。
- **四任务均分对平均规则不敏感，但单领域权衡显著**：500 步后 Adam+PG 与 Adam+Top-64 下三种平均规则的均分极差分别只有 0.28 和 0.06 分，看似无差别，但各子领域的增减幅度可达 2–3 分；单步验证集 KL 同样显示，DT/GT 降低四领域均值 KL 时，可能同时把指令遵循拉离其教师。

## 亮点与洞察
- **协方差恒等式精准定位隐式偏差**：将领域内词元加权梯度拆解为无权均值与长度-梯度协方差项，只需一行解析式就说清了为什么 Open-MOPD 式的领域均衡仍残留长度偏置，且可直接推广到任意显式响应/位置权重设计（如 UC-MOPD）。
- **同态受控与零梯度基线差分**：在完全相同的模型权重、响应批次和优化器状态下对比不同监督信号，并减去 $U(0;H)$ 分离历史动量与当前梯度，这种诊断范式排除了多步轨迹发散的干扰，非常适合迁移到多任务学习、RLHF 与在线 RL 的优化器分析中。
- **揭穿 BF16 伪稀疏与单步指标陷阱**：作者不仅对比了 FP32 主权重与 BF16 权重的能量集中度，还用「零梯度也能改变 0.14% BF16 权重」这一对照直接证伪了以 BF16 变动比例衡量监督密度的常见做法，给所有基于权重差分的后训练机制研究敲响了警钟。

## 局限与展望
- **模型规模与架构覆盖有限**：主实验集中在 Qwen3-1.7B，补充诊断为 SmolLM3-3B，且仅训练 500 步；在更大参数量（如 30B+ 或 MoE 架构）以及更长训练周期下，Adam 动量与梯度噪声的相对主导权可能发生变化。
- **未给出 Top-64 与 SGD 组合及小 $\beta_1$ 扫描的完整结果**：论文发现无动量 SGD 在 PG 下显著优于 Adam，但未在主表中汇报 SGD+Top-64 或调小 Adam $\beta_1$（如 0.5/0.8）的完整对比，也未充分解释为何梯度裁剪与二阶矩归一化会让期望梯度一致的损失在不同平均规则下产生相反的任务偏移。
- **缺乏直接的改进算法**：本文定位为机制诊断而非新方法提出，后续可沿着「自适应低动量优化器 + 长度解耦的方差控制加权」方向设计面向 MOPD 的专用训练配方。

## 相关工作与启发
- **vs Open-MOPD (Gao et al., 2026)**：Open-MOPD 发现长响应领域压制短响应领域并提出领域词元占比校正；本文证明该校正等价于 DT，虽消除了领域间失衡，却通过协方差项保留了领域内长度偏置，且未考虑优化器动量与损失函数的耦合。
- **vs Sparse Logit Sampling / Tail-Aware OPD (Anshumann et al., 2025; Huang & Wei, 2026)**：先前工作主要从概率截断偏差和尾部质量恢复的角度分析 Top-$k$ 蒸馏；本文进一步指出，即便 Top-64 在 Qwen 上几乎无损复原全词表梯度（余弦 >0.999），其最终任务收益仍可能因平均规则不同而反超或落后于高方差但无偏的 PG 损失。
- **vs Dense Supervision, Sparse Updates (Yu et al., 2026) & RL with SGD (Mukherjee et al., 2026)**：前期参数几何分析强调蒸馏与 RL 更新集中在极少数参数子集，本文通过 FP32/BF16 双轨审计指出，大部分「稀疏性」实为 BF16 舍入所致，同时将「无动量 SGD 在在线分布漂移下的优势」从 RL 成功延展到了多教师在线蒸馏。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 同态受控诊断与零梯度差分视角非常犀利，多个反直觉结论打破了 MOPD 领域的既有直觉。
- 实验充分度: ⭐⭐⭐⭐☆ 5 种子主实验叠加详尽的梯度、动量、精度与双模型家族诊断，唯模型规模偏小且缺少小 $\beta_1$ 与 SGD+Top-64 完整消融。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰紧凑，每一项机制主张都有解析推导与受控实验一一对应，可读性极强。
- 价值: ⭐⭐⭐⭐⭐ 对所有做大模型多教师蒸馏、后训练能力融合与权重稀疏性分析的研究者和工程师都有直接的避坑与调优价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation](up-mopd_update_projection_in_multi-teacher_on-policy_distillation.md)
- [\[ICLR 2027\] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](recal_calibrating_structured_pruning_for_on-policy_distillation_recovery.md)
- [\[ICLR 2027\] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?](do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod.md)
- [\[ECCV 2024\] UNIC: Universal Classification Models via Multi-teacher Distillation](../../ECCV2024/model_compression/unic_universal_classification_models_via_multi-teacher_distillation.md)
- [\[ICLR 2027\] Understanding the Weight Averaging Mechanism in LLM Training for Post-Training Quantization](understanding_the_weight_averaging_mechanism_in_llm_training_for_post-training_q.md)

</div>

<!-- RELATED:END -->
