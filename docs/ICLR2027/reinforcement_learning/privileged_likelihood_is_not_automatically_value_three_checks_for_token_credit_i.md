---
title: >-
  [论文解读] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation
description: >-
  [ICLR 2027][强化学习][在线策略自蒸馏] 本文提出一套面向在线策略自蒸馏（OPSD）的三步诊断框架，从结果对齐、交叉拟合去自依赖以及损失到梯度传导三个维度证明并实证了「特权似然分数并不自动等价于词元动作价值」：在 AIME 2025 上该分数区分对错轨迹仅接近随机水平（AUC=0.505）且五种稠密训练配置均大幅落后于仅结果奖励的 GRPO（24.2%–33.9% vs 64.2%），而在 SciKnowEval Biology 上高区分度（AUC=0.813–0.924）则伴随 SDPO 的显著增益（+26.8–28.0 pp）。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "在线策略自蒸馏"
  - "词元级信用分配"
  - "特权似然分数"
  - "数学推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation

**会议**: ICLR 2027  
**arXiv**: [2608.09263](https://arxiv.org/abs/2608.09263)  
**OpenReview**: [https://openreview.net/forum?id=vhGIb7G58i](https://openreview.net/forum?id=vhGIb7G58i)  
**领域**: 强化学习  
**关键词**: 在线策略自蒸馏, 词元级信用分配, 特权似然分数, 强化学习, 数学推理  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i/](https://papernotes.org/ICLR2027/reinforcement_learning/privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i/)  

## 一句话总结
本文提出一套面向在线策略自蒸馏（OPSD）的三步诊断框架，从结果对齐、交叉拟合去自依赖以及损失到梯度传导三个维度证明并实证了「特权似然分数并不自动等价于词元动作价值」：在 AIME 2025 上该分数区分对错轨迹仅接近随机水平（AUC=0.505）且五种稠密训练配置均大幅落后于仅结果奖励的 GRPO（24.2%–33.9% vs 64.2%），而在 SciKnowEval Biology 上高区分度（AUC=0.813–0.924）则伴随 SDPO 的显著增益（+26.8–28.0 pp）。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR，如 GRPO）已成为训练大语言模型推理能力的主流范式，但验证器仅在序列末尾给出一个标量结果奖励，再将该轨迹级优势广播到所有生成词元上，导致关键代数推导与无关格式词元获得完全相同的监督信号。为引入更细粒度的词元级信用分配，在线策略自蒸馏（OPSD，如 SDPO、RLSD、RLCSD）利用仅在训练阶段可见的特权信息（参考解答、环境反馈或外部裁判评语）构造冻结或同源教师分布，并以教师与策略之间或正负上下文之间的对数似然差（特权似然分数）作为词元级稠密信号。

然而，现有方法隐式地将这种特权似然分数当作词元动作价值 $Q^\pi(s_t, v)$ 的代理，却忽略了两者回答的是截然不同的问题：特权似然分数衡量的是「输入上下文增加特权信息后模型对某词元的偏好变化」，而动作价值衡量的是「在当前状态选择该词元并沿策略继续生成后的期望最终收益」。这种概念错位在实践中已引发多类失效现象，包括教师过度拟合参考轨迹的表面措辞、对特权解答本身的对错不敏感、或在高不确定性步骤抑制有益探索；与此同时，另一些引入验证器锚定或特定特权构造的工作却报告了正向收益，使社区难以判断 OPSD 何时有效、何时有害。

本文的切入角度是把特权似然分数从「默认可用的词元信用」降级为「使用前必须逐项验真的假设」。**核心 idea：围绕结果对齐（Q1）、反馈自依赖（Q2）与损失到参数梯度的传导机制（Q3）建立三步理论与实证检验框架，在将特权似然分数接入 RL 优化之前，先独立诊断分数本身、反馈构造方式以及损失变换是否真正指向任务成功。**

## 方法详解

### 整体框架
本文并非提出新的蒸馏损失，而是针对在线策略自蒸馏中「特权似然分数 $\to$ 词元优势 $\to$ 参数更新」的完整链路构建了一套三步诊断框架。给定问题 $x$ 与策略 $\pi_{\mathrm{old}}$ 采样的轨迹 $y$，教师分布 $q_{\mathrm{score}}$ 基于特权上下文 $c$（单侧）或正负上下文对 $(c^+, c^-)$（双侧）计算词元级对数似然差 $d$ 或 $d_\pm$；在将该信号真正用于更新策略参数 $\theta$ 之前，框架依次执行三项相互独立的检验，分别排查信号有效性、构造偏差与优化动力学风险。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["采样轨迹与特权上下文<br/>生成单侧/双侧似然分数"] --> B["结果对齐检验（Q1）<br/>检验分数是否近似动作价值<br/>并筛查轨迹级 AUC"]
    B --> C["交叉拟合自依赖检验（Q2）<br/>用同题异轨迹反馈重算分数<br/>剥离目标轨迹自依赖"]
    C --> D["损失到梯度动态检验（Q3）<br/>追踪中心化、截断与 KL 项<br/>对词元与参数梯度的改造"]
    D -->|三项检验均通过| E["作为有效词元信用<br/>接入 RL 策略更新"]
    D -->|任一环节失效| F["警惕负向偏置<br/>回退或重构特权信号"]
```

### 关键设计

**1. 结果对齐检验（Q1）：验证特权似然分数是否真正追踪任务成败**

针对「形式上像信用分数就默认等价于动作价值」的误区，作者首先在理论上刻画了局部等价的严格条件（Proposition 1）：在内点策略下，分数 $d(s, \cdot)$ 对所有零和概率扰动给出与真实动作价值 $Q^\pi(s, \cdot)$ 成正比的一阶变化，当且仅当存在与词元无关的状态偏置 $\omega_0(s)$ 和正缩放系数 $\omega_1(s) > 0$，满足

$$d(s, v) = \omega_0(s) + \omega_1(s)\, Q^\pi(s, v).$$

在二值结果奖励下，事后信用分配（hindsight credit assignment）表明只有当 $q_1(v \mid s)$ 与 $q_0(v \mid s)$ 是同一联合分布下真实的成功/失败条件分布时，对数似然比才等于对数几率差 $\operatorname{logit} P(U=1 \mid s, v) - \operatorname{logit} P(U=1 \mid s)$，从而保证单调排序（即使如此也未必满足精确仿射等价）。现实中由大模型自由生成的「有帮助」与「有误导」文本不仅未必来自相干的联合条件分布，还常在数值掩码、格式指令和长度上存在系统差异。因此，论文提出以轨迹平均分数的 AUC（含汇总 AUC、长度校正 AUC 与同题内 AUC）作为必要前置筛查：若聚合后的分数连整条正确轨迹与错误轨迹都分不开，则词元级信用必然失效。

**2. 交叉拟合自依赖检验（Q2）：通过同题异轨迹反馈剥离自指偏差**

针对「由外部裁判先读完轨迹再写评语」所引入的自指循环，作者区分了与轨迹无关的特权信息（如预先给定的参考解答或标准答案）和依赖轨迹生成的反馈（如针对当前回答撰写的纠错评语）。当上下文 $c(y)$ 依赖被评轨迹 $y$ 时，似然分数会混入「轨迹文本与针对它自身所写描述的字面契合度」，即使答案错误也可能因词面呼应而得高分。

为此，论文设计了按问题分组的交叉拟合（cross-fitting）协议：在每个问题内部，通过与内容无关的随机排列将「轨迹-反馈」对划分为互斥折（fold），用来自另一折的供体轨迹（donor rollout）所生成的反馈 $c$ 去给目标轨迹 $y^{\mathrm{tar}}$ 打分。Proposition 2 证明该操作保证目标侧条件独立性 $c \perp y^{\mathrm{tar}} \mid x, f$，从而干净地剥离目标对自身评分上下文的直接依赖。但作者同时强调，交叉拟合改变的是评分规则本身而非「无偏还原同轨迹分数」，独立性只能说明优化目标不含自指环路，仍需回到 Q1 检验该新分数是否与真实任务收益对齐。

**3. 损失到梯度动态检验（Q3）：追踪中心化、损失形态与加权对参数更新的扭曲**

即使原始分数携带一定信息，进入训练后还要经历「原始分数 $d_\pm \to$ 策略中心化优势 $A^C \to$ 门控/截断后的最终优势 $A_{i,t} \to$ 词元 logit 梯度 $\nabla_{\mathbf{z}}\mathcal{L} \to$ 共享参数梯度 $\nabla_{\theta}\mathcal{L}$」的多重变换。首先，使用当前策略 $\pi_{\mathrm{old}}$ 加权均值做基线中心化时，由于双侧分数的策略期望可正可负，一个原本为正的原始分数在中心化后可能翻转为负优势，改变训练推动方向。

其次，在置信度极高的预测边界（设次优词元总概率 $\varepsilon = 1 - \pi_\theta(v \mid s) \to 0$），Proposition 3 证明有界加性损失的 logit 梯度幅值为 $O(\varepsilon)$，而面向固定全支撑目标的反向 KL 梯度幅值为 $\Theta(\varepsilon \log(1/\varepsilon))$；两者在模型确信时都会衰减，使大部分梯度质量被推向高熵、最不确定的词元位置。最后，针对「保留每个词元优势符号和均值归一权重即可保住正确更新方向」的常见直觉，Proposition 4 给出反例并证明：由于不同位置词元的得分函数向量 $h_{i,t} = \nabla_\theta \log \pi_\theta(v_{i,t} \mid s_{i,t})$ 在参数空间指向不同方向，即便使用正且均值为 1 的词元权重 $w_{i,t}$ 对结果优势 $A_i^U$ 重加权，期望参数梯度 $g_A - g_U$ 仍会发生显著偏转，无法仅靠标量总和或符号不变来保证更新有效。

### 损失函数 / 训练策略
在 AIME 主实验中，所有 6 组配置共享相同的初始模型（`gpt-oss-20b`，effort low）、训练数据（DeepScaleR）、优化器、采样批次与等价答案验证器。基线为仅结果奖励的 GRPO，采用留一法组内优势 $A_i^U = U_i - \frac{1}{K-1}\sum_{j \neq i} U_j$。五种稠密配置均在 $A_i^U \neq 0$ 时才开启双侧分数 $d_\pm(s_{i,t}, v) = \log q_{\mathrm{score}}(v \mid s_{i,t}, c_i^+) - \log q_{\mathrm{score}}(v \mid s_{i,t}, c_i^-)$ 的词元项，并在最后将合并优势裁剪至 $[-1, 1]$（关闭优势归一化）后送入 PPO 重要性比率裁剪损失：

- **三种加性变体**：使用平滑有界函数 $B(z) = 0.5\tanh(z/0.5)$ 将中心化优势压缩至 $[-0.5, 0.5]$，并禁止词元项翻转 $A_i^U$ 的符号；分别组合低熵衰减门控 $g_{H,i,t} = \min(1, H_{i,t}/0.2)$ 与中心化前的源截断 $d_\pm^{\mathrm{clip}} = \operatorname{clip}(d_\pm, -2, 2)$。
- **两种 KL 正则变体**：引入相对固定参考策略 $\pi_{\mathrm{ref}}$ 的对数比 $\ell(s, v) = \log\frac{\pi_{\mathrm{old}}(v \mid s)}{\pi_{\mathrm{ref}}(v \mid s)}$。Full KL 变体直接采用 $A_{i,t}^{C,\mathrm{full}} = \operatorname{ctr}_{s_{i,t}}[d_\pm^{\mathrm{clip}} - \ell](v_{i,t})$；Projected KL 变体通过最小二乘投影斜率 $\widehat{\gamma}_{s_{i,t}}$ 仅保留沿分数方向的参考策略修正，记为 $A_{i,t}^{C,\mathrm{proj}} = 0.25(1 - \widehat{\gamma}_{s_{i,t}})A_{i,t}^{C,\mathrm{clip}}$。
- **正向对照实验**：在 SciKnowEval Biology 上用 `Qwen3-8B`（开启与关闭 thinking 模式）训练单侧 SDPO，教师唯一特权信息为标准答案文本 `"The correct answer is [gold answer]."`，在 50 道留出题上评估 Avg@8。

## 实验关键数据

### 主实验
在 AIME 2025 的统一最新共享检查点（update 49）上，五种词元级稠密配置全面大幅落后于仅结果奖励的 GRPO（配对符号翻转精确检验的所有 $p$ 值均低于 Bonferroni 阈值 0.005）；相反，在 SciKnowEval Biology 上，具备高轨迹区分度的单侧 SDPO 取得了显著正向提升。

| 任务与模型 | 配置 | 核心优势 / 训练信号 | 准确率（AIME Avg@4 / Bio Avg@8） | 相对变化（pp） |
|---|---|---|---|---|
| AIME 2025 (`gpt-oss-20b`) | Outcome-only GRPO | $A_i^U$ | 64.2% | – |
| AIME 2025 (`gpt-oss-20b`) | Entropy-gated additive | $A_i^U + g_{H,i,t} B(A_{i,t}^C)$ | 33.9% | -30.4 [-42.9, -17.9] |
| AIME 2025 (`gpt-oss-20b`) | Entropy-gated + source-clipped | $A_i^U + g_{H,i,t} B(A_{i,t}^{C,\mathrm{clip}})$ | 30.0% | -34.2 [-45.8, -23.3] |
| AIME 2025 (`gpt-oss-20b`) | Source-clipped additive | $A_i^U + B(A_{i,t}^{C,\mathrm{clip}})$ | 27.5% | -36.7 [-49.2, -24.2] |
| AIME 2025 (`gpt-oss-20b`) | Projected KL correction | $A_i^U + A_{i,t}^{C,\mathrm{proj}}$ | 25.0% | -39.2 [-50.8, -27.5] |
| AIME 2025 (`gpt-oss-20b`) | Full KL-regularized | $A_i^U + A_{i,t}^{C,\mathrm{full}}$ | 24.2% | -40.0 [-52.5, -27.5] |
| SciKnowEval Biology (`Qwen3-8B`) | SDPO (Thinking disabled) | 单侧标准答案特权上下文 | 31.50% $\to$ 58.25% | +26.75 |
| SciKnowEval Biology (`Qwen3-8B`) | SDPO (Thinking enabled) | 单侧标准答案特权上下文 | 26.25% $\to$ 54.25% | +28.00 |

### 消融实验
下表汇总了 Q1（结果对齐）与 Q2（交叉拟合去自依赖）在 AIME 2025 及 SciKnowEval Biology 上的轨迹级 AUC 诊断结果（括号内为 95% 问题聚类自助法置信区间）。

| 任务与分数构造 | 汇总 AUC（Raw / Pooled） | 长度校正 / 中心化 AUC | 同题内 AUC（Within-prompt） | 诊断结论 |
|---|---|---|---|---|
| AIME: 实际训练用双侧分数 | 0.505 [0.483, 0.524] | 0.474 [0.452, 0.494] | 0.499 [0.469, 0.533] | 接近随机，长度校正后甚至略偏错误轨迹 |
| AIME: 同轨迹自写反馈分数 | 0.588 [0.500, 0.673] | 0.551 [0.463, 0.625] | 0.609 [0.542, 0.670] | 存在目标轨迹到反馈的自指依赖 |
| AIME: 跨折掩码反馈（交叉拟合） | 0.512 [0.440, 0.579] | 0.485 [0.423, 0.548] | 0.516 [0.450, 0.574] | 去除自依赖后回落至随机水平 |
| AIME: 跨折正确事实反馈（交叉拟合） | 0.416 [0.347, 0.484] | 0.446 [0.382, 0.513] | 0.587 [0.525, 0.646] | 汇总与同题方向反转，缺乏稳定对齐 |
| Bio: SDPO (Thinking disabled) | 0.924 | 0.751（Centered） | 0.833 | 强结果区分度，对应训练大幅涨点 |
| Bio: SDPO (Thinking enabled) | 0.813 | 0.626（Centered） | 0.709 | 中心化后仍显著高于随机，训练有效 |

### 关键发现
- **单侧教师残差普遍为负且高区分度与训练成败强相关**：在 DeepScaleR 的 18 个推理检查点上，单侧残差均值对正确轨迹为 $-0.0334$、对错误轨迹为 $-0.0502$（超 99% 的正确轨迹总对数比为负），相对差仅 $+0.017$；尽管外部裁判在相同输入下判断更优解答的准确率达 94.4%（51/54），冻结基座模型的词元似然却未能提取该信息。相反，SciKnowEval Biology 上 0.813–0.924 的高 AUC 精准预测了 SDPO 的 +26.75 至 +28.00 pp 增益。
- **高熵位置吸收绝大部分词元优势质量**：在无门控加性配置分析中，熵最高的 10% 词元（top decile）占据了全部绝对词元优势总质量的 57%–71%，而这恰恰是似然分数对推理质量最不可靠的区域。
- **准确率暴跌并非因为未输出规范答案**：在 update 49，五种稠密配置的 `\boxed{}` 答案完整率高达 94.2%–98.3%（截断率仅 0%–4.2%），远高于 outcome-only GRPO 的 76.7% 完整率（截断率 23.3%），说明稠密信号反而促使模型学到了「更快给出格式工整但推理错误的答案」。
- **加性漂移与 KL 抑制均未挽救性能**：加性变体会推高词元熵和相对参考策略的 KL 散度；两种 KL 正则变体虽然把熵与 KL 控制回了 outcome-only 区间，但准确率仍停留在 24.2%–25.0%，印证了 Proposition 10 的结论——KL 正则只保证收敛到有限目标，不保证该目标正确。

## 亮点与洞察
- **直击 OPSD 根本概念错位的三步审计范式**：作者没有停留在调参或修补损失，而是把「似然变化 $\neq$ 动作价值」拆解为结果对齐、自依赖与梯度传导三个可独立证伪的诊断环节，直接解释了近期文献中 OPSD 既频频奏效又屡屡崩盘的矛盾现象。
- **低成本的前置「守门员」指标**：用轨迹级 AUC（含长度校正与同题内切片）配合交叉拟合检验，可以在启动昂贵的大规模 RL 训练前快速筛出无效甚至有害的特权评分器，且在数学与生物两个任务上呈现出清晰的反差验证。
- **打破「保符号与保均值即安全」的直觉误区**：Proposition 4 用极简的两坐标反例揭示了词元加权在参数空间中的梯度偏转效应，对所有基于验证器锚定（reward-anchored）做词元重加权的 RLVR 变体都具有直接的警示和迁移价值。

## 局限与展望
- **正反对照存在模型、任务与特权形态的混杂**：AIME 2025 实验使用 `gpt-oss-20b` + 外部裁判自由文本反馈（双侧），而 SciKnowEval Biology 使用 `Qwen3-8B` + 标准答案文本（单侧），两者在模型族、领域难度与上下文形态上同时变化，尚缺少在同一模型与同一数学任务上通过重构特权分数将 AUC 从 0.5 拉高并成功反转训练效果的闭环实验。
- **统计检验基于单随机种子且模板存在非数学差异**：AIME 主实验的六组配对比较每组仅跑了一个训练种子（置信区间来自问题级 bootstrap）；此外正负反馈模板本身在数值掩码与格式指令上略有不对称，可能放大了非推理因素对似然对比的干扰。
- **改进方向**：可在同一任务内系统比较不同特权上下文构造（如精简关键步骤提示、纯答案对比、去模板偏置的相干条件估计），并将 Q1 轨迹 AUC 与交叉拟合检验做成在线监控门控，仅在评分器通过验证的阶段或样本子集上启用词元级蒸馏。

## 相关工作与启发
- **vs OPSD / SDPO (Zhao et al., 2026a; Hübotter et al., 2026)**：这两类工作直接以特权教师分布做 KL 自蒸馏，本文通过 SciKnowEval Biology 确认了 SDPO 在高 AUC 场景下的有效性，同时以 Q1–Q3 划定了其失效边界。
- **vs RLCSD / RLSD (Pan et al., 2026; Yang et al., 2026)**：两者将双侧或单侧特权分数作为验证器锚定的加性/加权项，本文的五种训练配置直接覆盖了此类设计，并从理论（Proposition 4）与实验上证明即便锁定验证器符号与均值，低区分度分数仍会导致 30–40 pp 的性能崩溃。
- **vs 同期失败机理分析 (Harne et al., 2026; Ichihara et al., 2026; Kaur et al., 2026)**：同期工作分别观察到教师偏重停用词、跨题解答替代有效、以及高不确定性步探索受抑等现象；本文进一步提供了统一的理论刻画（仿射等价、交叉拟合独立性、边界梯度阶数与参数梯度偏转）及系统化的训练配置对照。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 OPSD 的隐含假设拆解为三项可独立验证的理论与实证检验，切入点犀利且切中要害。
- 实验充分度: ⭐⭐⭐⭐☆ AIME 2025 上覆盖了 5 种稠密配置、多种 AUC 切片、交叉拟合及完备统计检验，但正反对照未在同一模型/任务上做可控变量闭环。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、命题与附录证明清晰克制，正反案例对照极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 为所有尝试在 RLVR 中引入词元级自蒸馏或过程信用分配的研究者提供了立即可用的诊断清单与避坑指南。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] On-Policy Self-Distillation with Sampled Demonstrations Reduces Output Diversity](on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity.md)
- [\[ICLR 2027\] Tail-Likelihood Reinforcement Learning](tail-likelihood_reinforcement_learning.md)
- [\[ICML 2026\] Making Expert Reasoning Learnable with Self-Distillation](../../ICML2026/reinforcement_learning/making_expert_reasoning_learnable_with_self-distillation.md)
- [\[ICLR 2027\] Spatial But Not Temporal Reward Sparsity Drives Slow Policy Learning](spatial_but_not_temporal_reward_sparsity_drives_slow_policy_learning.md)
- [\[ICLR 2027\] Three Steps at a Time: Learning Representations from Action Sequences in Contrastive RL](three_steps_at_a_time_learning_representations_from_action_sequences_in_contrast.md)

</div>

<!-- RELATED:END -->
