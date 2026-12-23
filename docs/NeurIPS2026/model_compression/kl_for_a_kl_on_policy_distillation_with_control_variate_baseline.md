---
title: >-
  [论文解读] KL for a KL: On-Policy Distillation with Control Variate Baseline
description: >-
  [NeurIPS 2026][模型压缩][在线蒸馏] 针对在线知识蒸馏（OPD）中单样本蒙特卡洛估计梯度方差过大导致的训练不稳定，本文将 OPD 形式化为强化学习策略梯度问题，推导出 OPD 价值函数的闭式解即为每步负向逆向 KL 散度，提出无需额外 Critic 网络且保持无偏的控制变量基线方法 vOPD，并引入 top-$k$ 截断近似以极低计算开销达成全词表 KL 的稳定效果与卓越性能。
tags:
  - "NeurIPS 2026"
  - "模型压缩"
  - "在线蒸馏"
  - "控制变量基线"
  - "策略梯度"
  - "方差缩减"
  - "大语言模型推理"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# KL for a KL: On-Policy Distillation with Control Variate Baseline

**会议**: NeurIPS 2026  
**arXiv**: [2605.07865](https://arxiv.org/abs/2605.07865)  
**代码**: [https://github.com/holi-lab/vOPD](https://github.com/holi-lab/vOPD)  
**领域**: 模型压缩  
**关键词**: 在线蒸馏, 控制变量基线, 策略梯度, 方差缩减, 大语言模型推理  
**网页版**: [https://papernotes.org/NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline/](https://papernotes.org/NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline/)  

## 一句话总结
针对在线知识蒸馏（OPD）中单样本蒙特卡洛估计梯度方差过大导致的训练不稳定，本文将 OPD 形式化为强化学习策略梯度问题，推导出 OPD 价值函数的闭式解即为每步负向逆向 KL 散度，提出无需额外 Critic 网络且保持无偏的控制变量基线方法 vOPD，并引入 top-$k$ 截断近似以极低计算开销达成全词表 KL 的稳定效果与卓越性能。

## 研究背景与动机
大语言模型在数学与代码等长思维链（Chain-of-Thought）推理任务上的突破，高度依赖以强化学习为主的后训练优化。虽然可验证奖励强化学习（RLVR）避免了奖励模型带来的幻觉与奖励黑客问题，但其仅在生成成百上千个中间 token 之后才给予最终答案一个标量奖励。这种高度稀疏的监督信号使得长思维链上的信用分配极其低效，需要巨量采样并导致训练推进十分缓慢。当存在强大的教师模型时，在线知识蒸馏（On-Policy Distillation, OPD）成为极具吸引力的替代方案。OPD 通过在学生模型自采样生成的轨迹上最小化学生与教师之间的逆向 KL 散度，提供逐 token 的密集奖励信号，显著降低了达到相当推理精度所需的计算量，并在 Qwen3、GLM-5 等工业级后训练中被广泛采用。

然而，OPD 的优化配方在实践中仍极不稳定。主流 OPD 通常采用单样本蒙特卡洛估计器，其梯度方差极大，极易在师生分布分歧严重的 token 上产生重尾负奖励，导致训练发散或震荡。现有的稳定化手段存在严重的性能与效率权衡：一种是全词表逆向 KL 计算（$\text{OPD}_{\text{full-V}}$），该方法需要在整个庞大词表（如 Qwen3 达 150k）上做反向传播，引入了高昂的显存与时间开销；另一种则是轻量级的 top-$k$ 截断 KL（$\text{OPD}_{\text{top-}k}$），它将优化目标硬性限制在学生高频候选集上，破坏了梯度的无偏性，在实践中仅能带来边缘增益。

本文从策略梯度的经典强化学习视角切入，寻求一种既能有效控制方差、又不引入梯度偏差且不增加反向传播负担的原则性方案。策略梯度算法中控制方差的标准工具是减去控制变量基线（如状态价值函数 $V(s)$）。**核心 idea：证明 OPD 的理论价值函数在形式上恰好闭式等于逐 token 师生负逆向 KL 散度，直接利用前向传播已计算的输出作为无偏基线构造优势函数（vOPD），并借助与动作无关的 top-$k$ 截断基线逼近，实现无需 Critic、梯度无偏、极低开销的稳定在线蒸馏。**

## 方法详解

### 整体框架
vOPD 将在线知识蒸馏重新形式化为标准策略梯度强化学习任务。在每一步自回归生成中，上下文为 $c_t=(x, y_{<t})$，学生模型采样输出单个动作 token $y_t \sim \pi_\theta(\cdot \mid c_t)$。常规 OPD 将即时奖励定义为 $r_t = \log \pi_T(y_t \mid c_t) - \log \pi_\theta(y_t \mid c_t)$，反向传播仅流经采样的单个 token。vOPD 则从价值函数的定义出发，推导出状态价值 $V^{\pi_\theta}(c_t)$ 的闭式解为 $-\mathbb{D}_{\mathrm{KL}}(\pi_\theta(\cdot \mid c_t) \parallel \pi_T(\cdot \mid c_t))$，进而构建优势函数 $a_t = r_t - b_t(c_t) = r_t + \mathbb{D}_{\mathrm{KL}}$。由于基线项完全独立于被采样的具体 token $y_t$，根据 Score Function 恒等式，减去该基线严格保证了梯度的无偏性，同时天然对高分歧 token 起到自适应衰减的正则化效果。此外，基线项支持 top-$k$ 概率重归一化近似，进一步消除了全词表计算开销。

整个前向与反向流程如下所示：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入 Prompt x 与上下文序列 c_t"] --> B["学生策略采样与教师前向计算<br/>生成学生采样 token y_t 并获取双方概率分布"]
    B --> C["闭式价值基线推导与计算<br/>基于师生分布计算上下文 c_t 处的负逆向 KL 散度"]
    C --> D["Top-k 支撑集无偏基线逼近<br/>重归一化 Top-k 候选概率快速估计基线 b_t"]
    D --> E["优势函数计算与自适应方差缩减<br/>a_t = r_t - b_t 实现负向重尾奖励正则化"]
    E --> F["单采样 Token 反向传播<br/>仅对 sampled token 求解得分函数梯度更新参数"]
```

### 关键设计

**1. 闭式价值基线推导与计算：利用无参数 Critic 实现理论最优方差控制**

在策略梯度理论中，减去与动作无关的基线 $b_t(c_t)$ 不会改变梯度期望值，因为 $\mathbb{E}_{y_t \sim \pi_\theta}[b_t(c_t) \nabla_\theta \log \pi_\theta(y_t \mid c_t)] = b_t(c_t) \nabla_\theta \sum_v \pi_\theta(v \mid c_t) = 0$。使梯度方差最小的标量基线理论上高度逼近状态价值函数 $V^{\pi_\theta}(c_t) = \mathbb{E}_{y_t \sim \pi_\theta}[r_t(c_t, y_t)]$。在常规强化学习中，价值函数通常必须训练一个额外的 Critic 神经网络来近似拟合，带来庞大的显存开销与估计偏差。本文的关键洞察在于，OPD 的即时奖励为标量对数概率差，其在学生分布下的数学期望具有显式解析解：
$$V^{\pi_\theta}(c_t) = \sum_{v \in \mathcal{V}} \pi_\theta(v \mid c_t) \left( \log \pi_T(v \mid c_t) - \log \pi_\theta(v \mid c_t) \right) = -\mathbb{D}_{\mathrm{KL}}(\pi_\theta(\cdot \mid c_t) \parallel \pi_T(\cdot \mid c_t))$$
该公式表明，OPD 的状态价值精确等于学生策略与教师策略在当前上下文下的负逆向 KL 散度。这意味着无需引入任何额外的 Critic 模型、不需要额外的采样 rollout，直接利用前向传播中已有的学生分布 $\pi_\theta$ 和教师分布 $\pi_T$，即可无代价得到完全闭式的真实价值基线。

**2. Top-k 支撑集无偏基线逼近：计算位置置换保障梯度无偏**

尽管全词表价值基线 $v\text{OPD}_{\text{full-V}}$ 的反向传播仅流经采样的单个 token，但其前向计算 KL 散度时仍需对整个词表进行求和（$O(|\mathcal{V}|)$）。为进一步极致削减开销，本文提出了基于学生模型 top-$k$ 支撑集 $S_t$ 的重归一化近似基线 $\hat{b}_t(c_t) = -\mathbb{D}_{\mathrm{KL}}(\bar{\pi}_\theta(\cdot \mid c_t) \parallel \bar{\pi}_T(\cdot \mid c_t))$，其中 $\bar{\pi}(v \mid c_t) = \frac{\pi(v \mid c_t)\mathbf{1}[v \in S_t]}{\sum_{u \in S_t}\pi(u \mid c_t)}$。

该设计揭示了与已有工作 $\text{OPD}_{\text{top-}k}$ 截然不同的本质差异：$\text{OPD}_{\text{top-}k}$ 将截断的 KL 直接置于损失函数目标之中，由于丢弃了 $S_t$ 之外的概率质量，其梯度从根本上偏离了真实蒸馏目标（$\nabla_\theta \mathcal{J}_{\text{OPD}_{\text{top-}k}} \neq \nabla_\theta \mathcal{J}_{\text{OPD}}$），导致在反向传播遍历 $k$ 个 token 的前提下收益仍然极其微弱；而 $v\text{OPD}_{\text{top-}k}$ 仅仅将截断 KL 作为**被剥离梯度的控制变量基线**（detached baseline）。由于 $\hat{b}_t(c_t)$ 仅依赖于条件分布与候选集 $S_t$，与实际采样的动作 $y_t$ 严格条件独立，因此无论 $k$ 取何值，其梯度期望恒严格等于真实 OPD 梯度，在维持严格无偏性的同时以 $O(k)$ 的微小开销实现了卓越的方差缩减。

**3. 自适应高分歧奖励阻尼：重尾梯度方差的理论消除机制**

OPD 训练不稳定的主要根源是师生分布分歧极大的“高错配 token”（high-mismatch tokens）——学生赋予较高概率但教师概率极低的 token。在这些位置，即时奖励 $r_t$ 会呈现数值极大的负数，诱发长尾、高方差的异常梯度并主导参数更新。而在 vOPD 中，优势函数转化为：
$$a_t(c_t, y_t) = r_t(c_t, y_t) + \mathbb{D}_{\mathrm{KL}}(\pi_\theta(\cdot \mid c_t) \parallel \pi_T(\cdot \mid c_t))$$
由于当师生在上下文 $c_t$ 发生剧烈分歧时，逆向 KL 散度项 $\mathbb{D}_{\mathrm{KL}}$ 同样会激增为一个巨大的正值，使得 $a_t$ 中的大负数被正向基线精准抵消并压缩至接近于 0。论文推导出 vOPD 带来的逐步方差缩减量近似满足：
$$\mathrm{tr}(\mathrm{Var}[g_{\text{OPD}}]) - \mathrm{tr}(\mathrm{Var}[g_{v\text{OPD}}]) \approx \mathbb{D}_{\mathrm{KL}}(\pi_\theta(\cdot \mid c_t) \parallel \pi_T(\cdot \mid c_t))^2 \cdot \mathbb{E}_{\pi_\theta}\left[\|\nabla_\theta \log \pi_\theta(y_t \mid c_t)\|^2\right]$$
该理论方差差值证明，vOPD 在师生分歧最大、KL 最剧烈的位置产生最强烈的方差抑制效果；而在师生高度一致的置信区域，KL 趋近于 0，几乎保留原始优势信号。这种自适应阻尼机制充当了内在正则化器，从数学本质上平抑了梯度的剧烈扰动。

### 损失函数 / 训练策略
vOPD 最终优化的经验策略梯度公式为：
$$\nabla_\theta \mathcal{J}_{v\text{OPD}}(θ) = \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot \mid x)} \left[ \sum_{t=1}^{|y|} \left( \log \frac{\pi_T(y_t \mid c_t)}{\pi_\theta(y_t \mid c_t)} - \hat{b}_t(c_t) \right) \nabla_\theta \log \pi_\theta(y_t \mid c_t) \right]$$
其中基线 $\hat{b}_t(c_t)$ 在计算图上执行 `detach()`，不参与反向传播。反向梯度仅作用于采样生成的单个 token $y_t$。训练超参数统一采用 LoRA 微调（rank 64, $\alpha$ 128），优化器为 AdamW，学习率在 Qwen3 体系中为 $1\times 10^{-5}$，Olmo-3 体系中为 $2\times 10^{-5}$。数学推理在 DAPO-Math-17K 的 14k 英文子集上训练 1 个 epoch，采样温度设定为 1.0，响应最大长度为 2048；评估阶段采用温度 0.6、top-$p$ 0.9 并借助 vLLM 加速推理。

## 实验关键数据

### 主实验
论文在四种主流模型蒸馏配置（Qwen3-1.7B $\rightarrow$ Qwen3-1.7B-Base、Qwen3-4B $\rightarrow$ Qwen3-4B-Base、Olmo-3-7B-Think $\rightarrow$ Olmo-3-7B-Base、以及跨尺寸 Qwen3-1.7B $\rightarrow$ Qwen3-0.6B-Base）及六大推理评测集上进行了全面对比。数学推理基准涵盖 MATH500、Minerva Math、AMC23 与 AIME24/25；科学推理基准涵盖 SciKnowEval 与 GPQA-Diamond。

数学推理任务主结果（各基线平均指标及部分典型评测）：

| 模型体系与配置 | 方法 | MATH500 (Avg@8) | Minerva (Avg@8) | AMC23 (Avg@32) | AIME24/25 (Avg@32) | 四项基准综合平均 (Avg.) |
|---|---|---|---|---|---|---|
| **Qwen3-1.7B**<br>→ 1.7B-Base | Student (Base)<br>OPD<br>$\text{OPD}_{\text{top-}k}$ ($k=20$)<br>$\text{OPD}_{\text{full-V}}$<br>**$v\text{OPD}_{\text{top-}k}$ ($k=20$)**<br>**$v\text{OPD}_{\text{full-V}}$** | 42.3<br>58.7<br>58.0<br>64.6<br>**64.9**<br>64.0 | 13.8<br>22.2<br>23.4<br>25.0<br>25.2<br>**26.2** | 23.2<br>33.4<br>35.5<br>**36.5**<br>36.1<br>36.1 | 3.0<br>4.8<br>4.0<br>5.8<br>5.6<br>**6.2** | 20.6<br>29.8<br>30.2<br>33.0<br>**33.0**<br>**33.1** |
| **Qwen3-4B**<br>→ 4B-Base | Student (Base)<br>OPD<br>$\text{OPD}_{\text{top-}k}$<br>$\text{OPD}_{\text{full-V}}$<br>**$v\text{OPD}_{\text{top-}k}$**<br>**$v\text{OPD}_{\text{full-V}}$** | 51.1<br>75.2<br>75.0<br>78.6<br>**79.3**<br>78.9 | 15.9<br>35.3<br>35.3<br>36.3<br>**37.6**<br>37.2 | 38.7<br>50.5<br>50.7<br>51.0<br>51.2<br>**52.0** | 7.8<br>10.4<br>10.1<br>**14.3**<br>13.2<br>13.5 | 28.4<br>42.9<br>42.8<br>45.1<br>45.3<br>**45.4** |
| **Olmo-3-7B**<br>→ 7B-Base | Student (Base)<br>OPD<br>$\text{OPD}_{\text{top-}k}$<br>$\text{OPD}_{\text{full-V}}$<br>**$v\text{OPD}_{\text{top-}k}$**<br>**$v\text{OPD}_{\text{full-V}}$** | 43.1<br>61.2<br>58.8<br>62.8<br>64.0<br>**64.4** | 11.6<br>18.4<br>21.5<br>21.7<br>**23.9**<br>22.5 | 20.6<br>32.5<br>32.3<br>34.0<br>35.9<br>**36.8** | 5.4<br>7.4<br>5.5<br>**8.6**<br>8.4<br>7.9 | 20.2<br>29.9<br>29.5<br>31.8<br>**33.1**<br>32.9 |

### 消融实验
消融实验围绕 top-$k$ 截断大小 $k \in \{5, 20, 50, 100\}$ 对估计误差与下游推理精度的影响展开，并在科学推理领域验证泛化性。

Top-$k$ 敏感度消融（Qwen3-1.7B $\rightarrow$ Qwen3-1.7B-Base）与科学推理对比：

| 实验配置 / 变体 | 评测任务 / 指标 | 数值表现 | 说明 |
|---|---|---|---|
| **Vanilla OPD** ($k=0$, 无基线) | 数学综合平均 Avg. | 29.8% | 基准对照，梯度高方差导致训练次优 |
| **$v\text{OPD}_{\text{top-}5}$** | 数学综合平均 Avg. | 33.4% | 极粗糙基线仍大幅降低方差并带来最佳表现 |
| **$v\text{OPD}_{\text{top-}20}$** | 数学综合平均 Avg. | 33.0% | 兼顾逼近均方误差（MSE 接近于 0）与极高效率 |
| **$v\text{OPD}_{\text{top-}50}$** | 数学综合平均 Avg. | 32.6% | 性能平稳，证明算法对超参数 $k$ 极其鲁棒 |
| **$v\text{OPD}_{\text{top-}100}$** | 数学综合平均 Avg. | 32.9% | 逼近程度接近全词表 |
| **$v\text{OPD}_{\text{full-V}}$** (全词表基线) | 数学综合平均 Avg. | 33.1% | 理论闭式全词表基线 |
| **科学推理 SciKnowEval** | Student / OPD / $\text{OPD}_{\text{full-V}}$ / **$v\text{OPD}_{\text{top-}k}$** | 26.1 / 29.3 / 35.1 / **33.2** | 显著超越 vanilla OPD (+3.9%) |
| **科学推理 GPQA-Diamond** | Student / OPD / $\text{OPD}_{\text{full-V}}$ / **$v\text{OPD}_{\text{top-}k}$** | 20.4 / 24.7 / 28.7 / **28.6** | 相比 OPD 提升 +3.9%，完全持平全词表高昂开销版 |

### 关键发现
- **对 $k$ 高度不敏感的稳健性**：消融表明即使采用最粗粒度的 $k=5$ 近似，基线也能吸收大部分方差，在 MATH500 上达到 65.1%，整体均值达 33.4%，表明只要提供了负向 KL 的粗略量级即可有效抑制不当梯度，无需精确拟合。
- **训练梯度范数显著下降 1-2 个数量级**：监测训练过程中的梯度范数发现，vOPD 的梯度模长比 vanilla OPD 降低了 1 至 2 个数量级，且训练曲线平滑稳定，验证了 vanilla OPD 中庞大的梯度主要由无意义的方差噪声构成。
- **计算时间削减多达 57.7%**：在 4B 模型与 H200 GPU 上的实际测算中，$v\text{OPD}_{\text{top-}k}$ 在维持单 token 反向传播的同时避免了繁重的全词表梯度回传，比 $\text{OPD}_{\text{full-V}}$ 节省了高达 57.7% 的单步 Wall-Clock 耗时，且完全不存在 $\text{OPD}_{\text{top-}k}$ 随模型规模变大而训练开销陡增的问题。

## 亮点与洞察
- **将价值函数解构为无需学习的闭式负 KL 散度**：在强化学习蒸馏体系中巧妙推导出状态价值 $V(s) = -\mathbb{D}_{\mathrm{KL}}(\pi_\theta \parallel \pi_T)$，彻底省去了现代 RLHF 中最为脆弱且显存开销巨大的 Critic 神经网络训练。
- **揭示了截断操作“作损失”与“作基线”的本质区别**：明确厘清了 top-$k$ 截断若作为目标函数（如 $\text{OPD}_{\text{top-}k}$）会直接破坏梯度的无偏性，而作为从奖励中扣除的 Detached 基线时由于不含采样动作依赖项，梯度依然保持严格无偏。
- **高错配长尾奖励的自适应抵消效应**：通过优势函数 $a_t = r_t + \mathbb{D}_{\mathrm{KL}}$ 的结构，天然使师生高分歧位置的大负数奖励被高 KL 正向基线精准吸收，以优雅的数学形式代替了生硬的启发式梯度裁剪。

## 局限与展望
- **实验模型规模受限于 7B**：当前评测主要覆盖 0.6B、1.7B、4B 与 7B 参数规模，在 70B 及以上超大规模 MoE 模型或超长上下文推理场景下的泛化效果仍有待验证。
- **强教师模型强依赖性**：作为单向蒸馏技术，vOPD 必须依赖性能显著高于学生的强大教师模型提供 token 级分布；如何将其拓展到模型自蒸馏（Self-Distillation）或弱监督蒸馏仍是开放问题。
- **Token 级 KL 与序列级目标的权衡**：当前 vOPD 专注于 Token-level 的即时奖励建模，未直接针对 Sequence-level 的整体序列 KL 或过程-结果混合奖励进行建模。

## 相关工作与启发
- **vs GKD / MiniLLM / Token-level OPD**: 早期的在线蒸馏通过自采样生成解决曝光偏差，但受限于单样本高方差导致优化发散；后续工程常妥协于昂贵的全词表反向计算或有偏的 top-$k$ 损失。本文在保持单样本低计算开销的同时，从 RL 理论上引入闭式基线彻底消除了方差瓶颈。
- **vs PPO / GRPO / RLOO**: PPO 依赖外挂 Critic 模型估计优势，训练开销翻倍且易失真；GRPO 和 RLOO 通过群体多次采样序列构造相对基线。本文证明在蒸馏场景下无需多次采样也无需 Critic，单次前向的分布解析即可给出比群体采样更直接的闭式价值函数。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 证明了 OPD 价值函数即为负逆向 KL 的闭式解，形式优美且洞察深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖多种主流模型体系、不同尺寸配对、数理与科学两大核心推理基准。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰严谨，方差分析与实验消融层层递进。
- 价值: ⭐⭐⭐⭐⭐ 为大模型工业级后训练中的在线蒸馏提供了一个无偏、低开销且即插即用的稳定优化方案。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] $\boldsymbol{f}$-OPD: Stabilizing Long-Horizon On-Policy Distillation with Freshness-Aware Control](boldsymbolf-opd_stabilizing_long-horizon_on-policy_distillation_with_freshness-a.md)
- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)
- [\[NeurIPS 2026\] Co-Evolving Policy Distillation](co_evolving_policy_distillation.md)
- [\[NeurIPS 2026\] AsyncOPD: How Stale Can On-Policy Distillation Be?](asyncopd_how_stale_can_on-policy_distillation_be.md)
- [\[NeurIPS 2026\] Rethinking On-Policy Self-Distillation for Thinking Models](rethinking_on-policy_self-distillation_for_thinking_models.md)

</div>

<!-- RELATED:END -->
