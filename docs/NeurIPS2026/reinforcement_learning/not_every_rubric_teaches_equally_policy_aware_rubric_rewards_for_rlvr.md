---
title: >-
  [论文解读] Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR
description: >-
  [NeurIPS 2026][强化学习][RLVR] 本文针对可验证奖励强化学习（RLVR）中静态评分量规（Rubric）混淆最终评价重要度与当前训练信号可用性的痛点，提出了策略感知量规奖励框架 POW3R，利用采样 rollout 的方差区分度自适应重分配类别内部权重，显著提升了策略平均奖励、严格全满足率与训练收敛速度。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "RLVR"
  - "GRPO"
  - "细粒度评分量规"
  - "策略感知奖励"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR

**会议**: NeurIPS 2026  
**arXiv**: [2605.20164](https://arxiv.org/abs/2605.20164)  
**领域**: 强化学习  
**关键词**: 强化学习、RLVR、GRPO、细粒度评分量规、策略感知奖励  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr/](https://papernotes.org/NeurIPS2026/reinforcement_learning/not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr/)  

## 一句话总结

本文针对可验证奖励强化学习（RLVR）中静态评分量规（Rubric）混淆最终评价重要度与当前训练信号可用性的痛点，提出了策略感知量规奖励框架 POW3R，利用采样 rollout 的方差区分度自适应重分配类别内部权重，显著提升了策略平均奖励、严格全满足率与训练收敛速度。

## 研究背景与动机

可验证奖励强化学习（RLVR）配合组相对策略优化（GRPO）已成为大模型推理后训练的核心方案。然而，长文本医学问答、多模态图表理解、长程代码生成等复杂开放域任务本质上是多维度的，需要回答同时满足事实性、完整性、视觉定位依据以及指令遵循等多个质性要求。为了突破单一标量结果验证的局限，近期研究广泛引入细粒度评分量规（Rubric），通过 LLM 裁判对各个分解准则分别打分，再汇总成标量奖励输入 GRPO。

然而，现有方法普遍采用预先设定的静态加权和（Static Weighted Sum）聚合准则得分。这种做法隐含了一个根本性漏洞：错误地假设人类标注的准则权重同时代表了「最终回答的期望重要性」与「当前训练过程中的信号有效性」。在 GRPO 的组内相对对比机制下，一个所有 rollout 均能通过（饱和，saturated）或者均无法通过（失效/未达，dead）的准则，在组内所有样本上产生完全相同的常数得分，在组内标准化计算 Advantage 时会被直接相减抵消，无法提供任何有效的梯度反传；只有通过率处于中间、能区分不同 rollout 优劣的对比性准则，才能真正指导当前策略学习。诊断显示，静态加权将约 45%–51% 的训练权重分配给了当前无学习信号的准则，甚至最高权重准则中也有近半处于零方差状态。

面对这一矛盾，本文并没有盲目抛弃人类评测先验或修改评价目标，而是提出了核心洞察：将终验评估指标与训练期引导信号解耦。**核心 idea：保持量规客观评价目标与类别总权重不变，利用当前策略在各准则上的 rollout 判别方差自适应调节类别内准则权重，把有限的优化压力引导至当前最具区分度的准则上（POW3R 框架）。**

## 方法详解

### 整体框架

POW3R 的核心定位是一个位于 LLM 裁判逐项打分与 GRPO 优势估计（Advantage Estimation）之间的即插即用动态奖励聚合器。对于给定的输入 prompt $q$、待评测回复 $o$ 以及预先设定的分门别类细粒度量规 $\mathcal{R}(q)$，LLM 裁判首先对每个准则独立输出二值判别 $s_j(o, q) \in \{0, 1\}$。POW3R 完全保留原始准则的人工权重 $w_j$ 和类别划分 $\kappa_j$，在每个训练 epoch 内根据策略生成的 $G$ 个 rollouts 上的判别方差，计算每个准则的策略感知动态缩放因子 $\alpha_j^{(t)}$，从而得到动态赋权奖励 $R_{\text{dyn}}^{(t)}(o; q)$ 并送入 GRPO 进行组内标准化更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入 Prompt 与当前策略采样<br/>生成 G 个 Rollouts"] --> B["逐项 LLM 裁判打分<br/>输出独立二值裁决向量"]
    B --> C["Rollout 对比度统计与平滑截断<br/>计算准则判别方差与类别归一化相对强度"]
    C --> D["类别内动态重加权与重归一化<br/>保持人类权重先验与跨类别预算平衡"]
    D --> E["动态标量奖励合成与 GRPO 优化<br/>标准归一化优势计算与策略梯度反传"]
```

### 关键设计

**1. 类别平衡归一化基线：解耦类别规模偏差，锁定人类先验**

静态标量加权 $R_{\text{scalar}}(o; q) = \sum_{j=1}^{N(q)} w_j s_j(o, q)$ 极易受不同类别所含准则数量的干扰（例如感知类准则较多时会无形中主导整个奖励）。POW3R 首先构建了类别归一化基线：将每个类别 $k \in \{1, \dots, K_q\}$ 内所有有效准则的人类静态权重求和记为 $W_k(q) = \sum_{j \in \mathcal{C}_k(q)} w_j$。每个类别的内部得分通过该类别的人类权重总和归一化为 $[0, 1]$ 区间，各个类别之间平权平均：

$$
R_{\text{cat}}(o; q) = \frac{1}{K_q} \sum_{k: \mathcal{C}_k(q) \neq \emptyset} \frac{1}{W_k(q)} \sum_{j \in \mathcal{C}_k(q)} w_j s_j(o, q)
$$

该公式确保了人类对核心能力大类的配比偏好得到严格保全，无论某个类别下包含 2 个准则还是 10 个准则，其对总奖励的宏观贡献始终守恒，作为后续动态调整的坚实先验锚点。

**2. Rollout 对比度平滑统计与动态因子更新：让可学习的准则获得更大权重**

针对 GRPO 中只有非全零、非全一的准则才能提供梯度对比信号这一本质，POW3R 在每个 prompt 的 $G$ 个采样子代中追踪各准则的经验通过率 $p_j^{(t)}$ 与样本方差 $v_j^{(t)} = \frac{1}{n_j} \sum_{i \in \mathcal{V}_j} (s_j(o_i, q) - p_j^{(t)})^2$（仅统计有效判别集合 $\mathcal{V}_j$，当有效裁决数低于 $\lceil 0.75G \rceil$ 时保留上一轮因子）。为防止完全未达（$p_j=0$）或完全饱和（$p_j=1$）的准则被绝对归零导致后续探索丧失梯度支撑，POW3R 引入了四步稳健化流水线：
- **数值稳定平滑**：取带平滑常数的标准差 $g_j^{(t)} = \sqrt{v_j^{(t)} + \epsilon}$，并在类别内部按静态权重计算加权均值 $\bar{g}_k^{(t)}$；
- **组内相对对比度**：计算准则相对于其所属类别平均水平的相对区分度比值 $\rho_j^{(t)} = g_j^{(t)} / \bar{g}_{\kappa_j}^{(t)}$；
- **先验插值与双向截断**：通过混合系数 $\lambda=0.5$ 在恒等因子 1（保持原人类权重）与相对对比度之间插值，并严格截断在安全范围 $[\alpha_{\min}, \alpha_{\max}] = [0.67, 1.5]$ 内，得到即时候选因子 $\hat{\alpha}_j^{(t)} = \operatorname{clip}\left((1-\lambda) + \lambda \rho_j^{(t)}, \alpha_{\min}, \alpha_{\max}\right)$；
- **滑动指数平滑（EMA）**：跨 epoch 采用动量系数 $\beta_{\text{ema}}=0.2$ 更新 $\alpha_j^{(t+1)} = \operatorname{clip}\left((1-\beta_{\text{ema}})\alpha_j^{(t)} + \beta_{\text{ema}}\hat{\alpha}_j^{(t)}, \alpha_{\min}, \alpha_{\max}\right)$，消除 LLM 裁判单批次判别的瞬时噪声。

**3. 类别内重加权合成：守恒类别预算，定向注入优化压力**

在获得当前动态调节因子后，第 $j$ 个准则在当前 epoch 的有效动态权重更新为 $\tilde{w}_j^{(t)} = w_j \alpha_j^{(t)}$。类别内部的动态权重和变为 $\tilde{W}_k^{(t)}(q) = \sum_{j \in \mathcal{C}_k(q)} \tilde{w}_j^{(t)}$。最终输送给 GRPO 的标量奖励定义为：

$$
R_{\text{dyn}}^{(t)}(o; q) = \frac{1}{K_q} \sum_{k: \mathcal{C}_k(q) \neq \emptyset} \frac{1}{\tilde{W}_k^{(t)}(q)} \sum_{j \in \mathcal{C}_k(q)} \tilde{w}_j^{(t)} s_j(o, q)
$$

此设计的绝妙之处在于：在微观上，一个类别内当前最具区分度的准则获得了超过基准的优化压力，而饱和或沉睡的准则权重被压低；在宏观上，每个类别的权重预算依然被严格重归一化为 1，完全杜绝了优化器向「容易刷分的单一类别」过度偏斜的风险。

### 损失函数 / 训练策略

策略采用标准 GRPO 目标函数进行端到端优化，无需训练额外的价值模型：

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{q, \{o_i\} \sim \pi_{\theta_{\text{old}}}} \left[ \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min(r_{i,t} \hat{A}_{i,t}, \operatorname{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon) \hat{A}_{i,t}) - \beta \mathbb{D}_{\text{KL}}[\pi_\theta \parallel \pi_{\text{ref}}] \right) \right]
$$

其中 token 级概率比率 $r_{i,t} = \pi_\theta(o_{i,t}|q, o_{i,<t}) / \pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})$，优势函数 $\hat{A}_{i,t} = (R(o_i; q) - \operatorname{mean}(\mathbf{R})) / \operatorname{std}(\mathbf{R})$ 采用组内均值和标准差归一化。若一组 rollout 全员平手（$\operatorname{std}(\mathbf{R})=0$），则优势置零。KL 散度采用无偏且方差更低的 Schulman k3 估计量 $\mathbb{D}_{\text{KL}} = u_{i,t} - \log u_{i,t} - 1$（其中 $u_{i,t} = \pi_{\text{ref}}/\pi_\theta$）。

在实现细节上，训练阶段采用高效且具备推理能力的 GPT-5.4-nano（配备中等思考量及逐项解释）担任在线评判裁判，每 1k 次调用仅耗费 $0.12，与高质量基准裁判（GPT-5.4 high reasoning）达成 91.4% 的判定一致性；验证与测试阶段则采用 GPT-5.4-mini 独立重打分，彻底杜绝训练裁判与评测裁判过拟合耦合。对于 HealthBench 中存在的负分惩罚准则（如医疗违规建议），POW3R 在训练时通过语义反转转换为正向防范得分 $s'_j = 1 - s_j$ 与绝对值权重 $|w_j|$，保持了类别归一化数学形式的严格良定义。

## 实验关键数据

### 主实验

评估在包含 10K 任务的多模态数据集 MM（涵盖视觉感知、视觉推理、内容完整度、指令遵循、真实性、表达风格 6 大类别共 84,403 条准则）以及医疗文本评测集 HealthBench English（HB 500 hard test）上展开，测试了 Qwen3-VL (4B/8B)、Gemma 3 (4B/12B) 以及 Qwen3 纯文本模型等多达 6 个基座策略。

| 基座模型 | 奖励配置 | MM Rubric (↑) | MM Strict Comp. (%) | HB Overall (↑) | HB Strict (%) | MM-IFE (↑) | MMVetV2 (↑) | MathVista (↑) |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-VL-4B** | Base | 42.6 | 14.7 | - | - | 11.5 | 49.9 | 71.0 |
| | Binary | 42.8 | 14.6 | - | - | 11.8 | 49.8 | 71.2 |
| | Static scalar | 47.1 | 17.9 | - | - | 12.5 | 51.0 | 72.2 |
| | Cat-balanced | 47.9 | 18.7 | - | - | 13.0 | 51.8 | 72.8 |
| | **POW3R dynamic** | **48.8** | **20.2** | - | - | **13.5** | **52.2** | **73.2** |
| **Qwen3-VL-8B** | Base | 46.8 | 18.4 | - | - | 12.5 | 49.7 | 73.6 |
| | Binary | 47.0 | 18.3 | - | - | 12.3 | 49.5 | 73.8 |
| | Static scalar | 49.5 | 20.7 | - | - | 13.5 | 51.0 | 74.1 |
| | Cat-balanced | 50.4 | 21.6 | - | - | 14.2 | 51.8 | 74.8 |
| | **POW3R dynamic** | **51.6** | **22.6** | - | - | **14.8** | **52.6** | **74.6** |
| **Gemma3-4B (VLM)**| Base | 34.1 | 7.7 | - | - | 6.0 | 38.9 | 47.5 |
| | Static scalar | 35.8 | 8.5 | - | - | 6.3 | 39.5 | 48.0 |
| | **POW3R dynamic** | **37.8** | **10.3** | - | - | **7.2** | **40.8** | **49.6** |
| **Qwen3-4B (HB)** | Base | - | - | 28.0 | 4.2 | - | - | - |
| | Static scalar | - | - | 29.6 (+1.6) | 3.8 | - | - | - |
| | Cat-balanced | - | - | 30.5 (+2.5) | 4.6 | - | - | - |
| | **POW3R dynamic** | - | - | **32.7 (+4.7)** | **5.4** | - | - | - |
| **Qwen3-8B (HB)** | Base | - | - | 27.8 | 4.4 | - | - | - |
| | Static scalar | - | - | 29.9 (+2.1) | 4.5 | - | - | - |
| | **POW3R dynamic** | - | - | **31.5 (+3.7)** | **4.6** | - | - | - |

在跨模型与跨任务的 30 项指标对比中，POW3R 赢下了多达 24 项。在平均量规得分（Rubric Reward）与无容错的严格满足率（Strict Completion）两个维度上，POW3R 形成了显著的帕累托主导（Pareto Dominance）。

### 训练效率与消融分析

下表记录了 Qwen3-VL-4B 在 MM 开发集上达到不同目标验证奖励阈值时所需的第一步数（总预算 664 步，每 83 步验证一次）：

| 目标奖励阈值 (%) | 静态标量加权 (Static) | 类别平衡加权 (Cat-balanced) | POW3R 动态重加权 | 相对加速比 |
|---|---|---|---|---|
| **45.0** | 249 步 | 166 步 | **83 步** | **3.0×** |
| **46.0** | 249 步 | 332 步 | **83 步** | **4.0×** |
| **47.0** | 415 步 | 415 步 | **166 步** | **2.5×** |
| **48.0** | 581 步 | 581 步 | **166 步** | **3.5×** |
| **49.0** | 未达成 (–) | 未达成 (–) | **249 步** | 极显著提升 |
| **50.0** | 未达成 (–) | 未达成 (–) | **249 步** | 唯一达成 |

### 关键发现

- **训练步数收敛加速 2.5×–4×**：POW3R 在跨越 45.0% 至 48.0% 的各级基准奖励线时，所需训练步数缩短了 2.5 至 4 倍，且在 249 步即达到 50.0% 的极高水准，而所有静态基线在跑满 664 步后均无法触及 49.0% 阈值。
- **避免优势塌缩（Zero-Advantage Collapse）**：组内 rollout 得分的标准化前标准差（Spread）提升了 25%–37%，大幅消除了组内所有候选输出得分相同、导致梯度为零的无效步，显著提升了样本利用率。
- **学习压力自适应聚焦**：在视觉感知、视觉推理、真实性与内容完整度等高方差区分性领域，POW3R 获得的增益最为显著；而在基础模型已经近乎完全饱和的「表达风格（Writing Style）」领域，准则因子标准差最小（$\approx 0.06$），自然退化为静态基准，杜绝了无谓算力浪费。
- **外部多模态通用推理无损**：在未经过直接量规训练的通用视觉基准（HallusionBench, POPE, MMVetV2, MathVista 等）上，POW3R 同样稳定微幅超越基线，表明其学到的是扎实的指令与视觉推理能力，而非过拟合量规漏洞。

## 亮点与洞察

- **深刻揭示了终极重要性与训练可学习性的解耦**：论文敏锐指出了传统 RLHF/RLVR 静态加权中被长期忽视的假设漏洞——最重要的人类准则并不等同于当前最能提供有效梯度的准则，静态赋权有半数算力空转在饱和或无法触及的准则上。
- **优雅的宏观先验守恒与微观动态再分配**：POW3R 创造性地通过「类别内相对区分度归一化 + 类别总权重守恒」的双层架构，既释放了策略感知调优的动态灵活性，又严格保全了人类标注的类别重要度先验，构思极其精巧。
- **高鲁棒性的生产级工程设计**：采用平滑方差估计、下限保底截断与跨 epoch EMA 动量平滑，彻底避免了因 LLM 裁判随机噪声导致的奖励崩塌，为长程开放域大模型后训练提供了极高实用价值的参考模范。

## 局限与展望

- **LLM 裁判依赖与偏见传递**：POW3R 的动态因子完全依赖裁判给出的准则判别方差，若训练裁判存在系统性盲区或特定误判偏好，该偏见会被动态权重机制进一步放大。
- **静态量规数据集的稀缺性**：学术界公开的带有显式多类别、整数权重与细粒度质性判别的 RL 数据集极度匮乏，目前验证主要局限在自建多模态数据与 HealthBench 上，尚未在代码工程与超长文献生成等复杂场景展开充分评测。
- **未来探索方向**：未来可进一步将自适应量规生成技术（如与策略协同进化的 Evolving Rubrics）与动态赋权机制结合，并在更强力的多模态模型协同推理中展开长周期训练。

## 相关工作与启发

- **vs Rubrics as Rewards (Gunjal et al., 2025)**: 该工作开创了将评分量规引入 RL 替代确定性验证器的先河，但直接采用静态线性加权。POW3R 证明了静态加权存在高达 50% 的梯度信号浪费，通过引入策略感知动态方差调节大幅超越了其效果。
- **vs RuCL (Chen et al., 2026)**: RuCL 同样关注了量规准则难度的差异，但采用全局预先分层的感知到推理静态课程学习（Curriculum Learning）；POW3R 则是动态、以 prompt 和当前策略实时 rollout 方差为驱动，保留了具体任务的特异性，无需人工设计复杂的全局能力进阶阶段。
- **vs GDPO (Liu et al., 2026)**: GDPO 关注多奖励 GRPO 中直接归一化导致的信号抹平问题；POW3R 从量规准则微观聚合层面切入，两者的理念在解决复杂多目标对齐的信号失真上高度互补。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次系统性论证并量化了评分量规中人类重要性与训练可学性的分离，提出的动态聚合机制简洁深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 6 个基座模型、多模态与纯文本双模态设定、严谨的裁判校准与详尽的训练动力学消融。
- 写作质量: ⭐⭐⭐⭐⭐ 论证环环相扣，问题定义明确，图表表达极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 为推动大模型后训练突破可穷尽验证题目的限制提供了极具实操性与泛化潜力的通用奖励优化范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Focal Reward: Balanced Reinforcement Learning under Rubric-Based Rewards](focal_reward_balanced_reinforcement_learning_under_rubric_based_rewards.md)
- [\[NeurIPS 2026\] Stabilizing Knowledge, Promoting Reasoning: Dual-Token Constraints for RLVR](stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr.md)
- [\[NeurIPS 2026\] Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards](noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards.md)
- [\[NeurIPS 2026\] Advancing Entropy-Level Credit Assignment in RLVR via Proximal Entropy Policy Optimization](https://papernotes.org/NeurIPS2026/reinforcement_learning/advancing_entropy-level_credit_assignment_in_rlvr_via_proximal_entropy_policy_op/)
- [\[NeurIPS 2026\] Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)

</div>

<!-- RELATED:END -->
