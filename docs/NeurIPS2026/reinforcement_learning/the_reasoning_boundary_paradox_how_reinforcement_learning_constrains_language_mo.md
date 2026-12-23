---
title: >-
  [论文解读] The Reasoning Boundary Paradox: How Reinforcement Learning Constrains Language Models
description: >-
  [NeurIPS 2026][强化学习][强化学习 (RLVR)] 本文揭示了可验证奖励强化学习（RLVR）在提升大语言模型单次推理准确率（Pass@1）的同时，会因同策略采样与参数共享引发负干扰及赢家通吃效应，导致采样覆盖率（Pass@k）退化并收缩推理边界，进而提出了聚焦低先验成功率样本与前向KL正则的数据筛选算法 SELF。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "强化学习 (RLVR)"
  - "推理边界收缩 (Reasoning Boundary Shrinkage)"
  - "负干扰 (Negative Interference)"
  - "赢家通吃 (Winner-Take-All)"
  - "数据选择 (SELF)"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Reasoning Boundary Paradox: How Reinforcement Learning Constrains Language Models

**会议**: NeurIPS 2026  
**arXiv**: [2510.02230](https://arxiv.org/abs/2510.02230)  
**代码**: [https://github.com/mail-research/SELF-llm-interference](https://github.com/mail-research/SELF-llm-interference)  
**领域**: 强化学习  
**关键词**: 强化学习 (RLVR), 推理边界收缩 (Reasoning Boundary Shrinkage), 负干扰 (Negative Interference), 赢家通吃 (Winner-Take-All), 数据选择 (SELF)  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo/](https://papernotes.org/NeurIPS2026/reinforcement_learning/the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo/)  

## 一句话总结
本文揭示了可验证奖励强化学习（RLVR）在提升大语言模型单次推理准确率（Pass@1）的同时，会因同策略采样与参数共享引发负干扰及赢家通吃效应，导致采样覆盖率（Pass@k）退化并收缩推理边界，进而提出了聚焦低先验成功率样本与前向KL正则的数据筛选算法 SELF。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR，如 PPO、GRPO）已成为激发大语言模型复杂逻辑与数学推理能力的核心范式，诸如 DeepSeek-R1 等工作展示了模型自发涌现反思与试错链条的能力。然而，近期学术界对 RLVR 是否真正拓宽了模型的推理边界产生了深刻质疑：大量实证发现，基座模型在强化学习前已蕴含了大部分推理模式，RLVR 往往只是放大了预训练已有行为，甚至在衡量多样化求解覆盖度的指标 Pass@k（即允许采样 $k$ 次时的成功概率）上出现明显滑坡，使得大采样预算下的解题范围相比基座模型反而被压缩。

这一 coverage 衰退与推理边界收缩的核心矛盾在于任务空间与优化动力学的错配。在标准单智能体强化学习中，策略是在单一连续的马尔可夫决策过程（MDP）中探索环境；而在语言模型推理任务中，每个输入问题 $x$ 都诱导了一个具有完全独立解空间的独特 MDP。当同一套神经网络权重同时拟合数万个相异问题的策略时，参数共享不可避免地导致不同问题间的梯度耦合。当模型利用同策略采样优化那些容易生成正确解答的问题时，这些梯度更新会隐式破坏模型在其他困难问题上的隐空间表征与解题置信度。此外，现有的 PPO 截断机制（Clipping）与逆向 KL 正则仅在训练 Batch 内生效且偏好主导模式，完全无法抑制 Batch 外样本的表征漂移。

为了攻克推理边界退化问题，本文系统分析了 RLVR 的学习动力学，剖析了负干扰与同策略采样引发的“赢家通吃”机制。**核心 idea：揭示 RLVR 梯度在共享参数下对低似然正解的概率压制机制，并提出 SELF 算法，显式剔除基座模型贪婪解码即可解决的简单题、仅在低似然困难样本上执行强化学习，同时引入前向 KL 散度约束基座行为多样性，全面逆转 Pass@k 的收缩困境。**

## 方法详解

### 整体框架
本文首先通过一阶泰勒展开建立了参数单步更新对非训练样本置信度影响的影响函数（Per-step Influence）与核矩阵表征，形式化定义了负干扰（Negative Interference）与影响强度（Influence Strength）。在此基础上，分析指出了同策略（On-policy）采样与 REINFORCE 梯度特性使得本就高概率解决的样本主导了优化方向，导致低概率潜在正解被边缘化并引发推理模式坍缩（如代码推理全面倒向自然语言推理）。最终，针对这一动力学机理设计了数据筛选与正则优化算法 SELF。

整个问题诱导的动力学退化与 SELF 的干预机制可通过如下紧凑流程呈现：

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入训练题库 D 与基座策略 π_b"] --> B["动力学诊断：单步影响核矩阵与同策略采样"]
    B --> C["赢家通吃困境：高先验样本垄断梯度<br/>负干扰抑制低似然解模式"]
    C --> D["传统正则失效：Clipping仅限Batch内<br/>Reverse KL加剧单峰坍缩"]
    D --> E["SELF数据筛选：贪婪试探过滤高置信简单题<br/>1{r(x, y*) ∉ C(x)} 保留低似然困难样本"]
    E --> F["前向KL正则优化：Forward KL 保留基座探索广度<br/>提升多样性与大预算覆盖率 Pass@k"]
```

### 关键设计

**1. 单步影响核矩阵与负干扰形式化：量化样本间梯度交叉污染**  
为了阐明一个问题 $x$ 上的策略更新为何会破坏另一个问题 $x'$ 的解答能力，作者利用一阶泰勒展开将更新步 $\theta^t \to \theta^{t+1}$ 引发的对数似然变化分解为：
$$\Delta \log \pi_\theta^t(y'|x') = \eta \mathcal{K}^t(x, x', y, y') A(x, y) + \mathcal{O}(\eta^2)$$
其中核矩阵元素 $\mathcal{K}^t(x, x', y, y') = \nabla_\theta \log \pi_{\theta^t}(y|x)^\top \nabla_\theta \log \pi_{\theta^t}(y'|x')$ 反映了样本对间的梯度内积与几何相似度，而 $A(x, y)$ 为优势函数。若核矩阵 $\mathcal{K}$ 为对角阵，各问题互不干扰；但在大模型共享参数下，非对角元素显著存在且内积模长 $\|\Delta(\pi_{\theta^t}, \mu)\|$ 随训练剧增，表明不同问题的梯度发生高度线性相关与纠缠。作者由此定义了负干扰指标 $\Delta^+(\pi_{\theta^t}, \mu) = \mathbb{E}_{x', y^+ \sim \mu}[\Delta \log \pi_\theta^t(y^+|x')]$。实验显示该指标随训练持续为负且不断下挫，直接导致模型对历史可解样本的正解对数似然被系统性压低，构成了 Pass@k 衰退的根本内因。

**2. 同策略采样的赢家通吃效应与策略坍缩机制：揭示低似然正解的消除过程**  
在 REINFORCE 风格的同策略梯度中，参数梯度正比于动作出现概率：$\nabla_\theta \mathcal{L} = A(y)\pi_\theta(y)\nabla_\theta \log \pi_\theta(y)$。这一形式导致了四个连锁负效应：第一，初始概率极低的正确答案极难被采样，且梯度自带 $\pi_\theta(y)$ 缩放因子，造成其梯度更新幅度被严重压制，甚至在所有采样均错误时优势函数 $A=0$ 完全失去更新信号；第二，当存在多种正确推理路径时，先验概率更高的分支会被指数级强化并迅速抽干其他正确路径的概率质量；第三，错误响应产生的负梯度在多峰分布下更倾向于反向推高原本最高频的贪婪模态，进一步挤压处于概率低谷的潜在正确解。这种不平衡导致了“赢家通吃”：基座模型本就擅长的题目不断垄断正奖励，并通过负干扰持续抹杀困难题目的解题可能。在 Qwen2.5-Math 模型的实证中，这直接体现为代码辅助推理（Code Reasoning）频率随训练从 40% 骤降至接近 0%，模型退化至单一的自然语言推理，进而在强依赖代码求解的测试基准（如 Minerva）上发生严重溃败。

**3. 传统正则机制失效诊断：Batch 外截断穿透与逆向 KL 的单峰偏置**  
针对为何 PPO 截断与 KL 惩罚无法刹住收缩的问题，研究发现：PPO 的概率比率截断 $\text{clip}(\rho, 1-\epsilon, 1+\epsilon)$ 仅显式作用于当前更新批次，而在独立探测数据集 $\mathcal{D}_\text{prob}$ 上，超出置信区间的越界比例随训练步数单调递增，截断机制对 Batch 外的泛化漂移毫无约束力。另一方面，标准 RLHF/RLVR 采用的逆向 KL 散度 $\text{KL}(\pi_\theta \| \pi_b)$ 本质上具有“寻求单峰”（Mode-seeking）特性，当策略在基座模型的某些有效推理模式上分配极低概率时，逆向 KL 几乎不予惩罚，反而加速了策略向少数高频模式的坍缩。

**4. SELF 数据筛选与前向 KL 正则：阻断优势垄断并筑牢行为多样性**  
基于上述机制发现，作者提出了 SELF（Selective Examples with Low-likelihood and Forward-KL）优化目标。首先，利用贪婪解码响应 $y^*$ 作为先验可解性的代理指标，若贪婪解码已经正确即 $r(x, y^*) \in \mathcal{C}(x)$，则说明该问题属于高似然简单题，直接从强化学习梯度中屏蔽，迫使模型将宝贵的探索和更新预算聚焦在贪婪失败的低似然困难问题上。其次，将惩罚项替换为前向 KL 散度 $\text{KL}(\pi_b \| \pi_\theta)$（等价于基座生成数据的 SFT 交叉熵），其具备“零避免”（Zero-avoiding）特性，强力约束策略不可彻底丢失基座模型原有的推理模式。

### 一个完整示例
考虑一个由两个问题组成的简化推理场景：问题 $x_A$ 为简单代数题，基座模型贪婪解码即正确（先验成功率 90%）；问题 $x_B$ 为复杂组合几何题，基座模型需探索多次才偶然命中正确答案（先验成功率 5%）。
- 在常规 GRPO 训练中，同策略采样使得 $x_A$ 的 8 次采样中有 7-8 次命中正确答案，产生大量正优势梯度并大幅更新共享参数；由于梯度非正交性，该更新导致 $x_B$ 正解的梯度内积为负（负干扰）。同时，$x_B$ 的 8 次采样很大概率全部失败，优势 $A(x_B, y)=0$，参数完全无法从 $x_B$ 获得学习信号。最终，$x_A$ 的单次准确率升至 99%，但 $x_B$ 的正确解概率被进一步压平至 0.1%，Pass@256 出现断崖式下跌。
- 在 SELF 框架下，系统首先对 $x_A$ 与 $x_B$ 执行贪婪解码。$x_A$ 贪婪命中，指示项 $\mathbf{1}\{r(x_A, y_A^*) \in \mathcal{C}(x_A)\} = 0$，其梯度被彻底旁路，不再垄断优化过程；$x_B$ 贪婪失败，得以进入 RLVR 探索池。同时，前向 KL 项对基座策略 $\pi_b$ 采样的解答计算交叉熵，一旦 $x_B$ 的潜在正确模式被其他样本更新稀释，前向 KL 立即产生回拉梯度惩罚，成功守护了模型的长尾推理能力。

### 损失函数 / 训练策略
SELF 的整体优化目标形式化定义为：
$$\mathcal{J}(\pi_\theta) = \mathbb{E}_{x \sim \mathcal{D}, (y^*, y) \sim \pi_\theta(\cdot|x)} \left[ \mathbf{1}\{r(x, y^*) \notin \mathcal{C}(x)\} r(x, y) - \beta \text{KL}(\pi_b \| \pi_\theta) \right]$$
其中 $y^*$ 是策略在输入提示词 $x$ 下的贪婪解码输出，$\mathcal{C}(x)$ 为可验证正确输出的集合，$\beta$ 为前向 KL 权重系数（实验中设为 $10^{-4}$）。优化基于 VERL 框架构建，在 4 张 GPU 上采用常数学习率 $10^{-6}$，Rollout Batch Size 为 64，每个 Prompt 采集 8 条生成轨迹进行归一化优势计算。奖励函数采用阶梯式可验证反馈：最终答案格式正确且数值正确给予 $+1$ 奖励；格式正确但计算错误给予 $-0.5$；格式错误或未给出答案则给予 $-1$。

## 实验关键数据

### 主实验
论文在四项经典数学推理基准（AIME 2024、AIME 2025、Math500、Minerva）上对比了基座模型、标准 GRPO 与本文 SELF 算法的表现。评估涵盖单次尝试准确率（Pass@1）与大采样预算覆盖率（Pass@256 或 Pass@1024）。

| 模型 | 方法 | AIME 2024 Pass@1 | AIME 2024 Pass@1024 | AIME 2025 Pass@1 | AIME 2025 Pass@1024 | Math500 Pass@1 | Math500 Pass@256 | Minerva Pass@1 | Minerva Pass@256 |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen2.5-Math-1.5B** | Base model | 9.73% | 75.86% | 4.45% | 67.80% | 58.83% | 95.58% | 16.82% | 70.67% |
| | GRPO | 15.16% | 67.77% | 8.50% | 64.05% | 72.67% | 95.00% | 23.96% | 65.07% |
| | **SELF (Ours)** | 14.33% | **80.94%** | 8.05% | **69.45%** | 71.00% | **96.00%** | 23.14% | **68.75%** |
| **Qwen2.5-Math-7B** | Base model | 16.94% | 81.83% | 6.97% | 67.57% | 59.71% | 96.00% | 11.60% | 66.91% |
| | GRPO | 27.95% | 84.77% | 14.13% | 58.60% | 80.36% | 92.80% | 29.40% | 60.66% |
| | **SELF (Ours)** | 25.81% | **89.62%** | 14.62% | **72.00%** | 79.82% | **97.80%** | 30.42% | **71.70%** |
| **Llama-3.2-3B-Inst** | Base model | 3.53% | 53.70% | 0.32% | 48.22% | 26.61% | 91.40% | 8.25% | 49.26% |
| | GRPO | 11.76% | 49.25% | 0.38% | 25.28% | 54.06% | 88.20% | 15.81% | 50.73% |
| | **SELF (Ours)** | 13.30% | **51.69%** | 0.65% | **51.83%** | 52.12% | **91.00%** | 17.00% | **57.35%** |

### 消融与动力学指标对比
为验证 SELF 各机制对缓解负干扰和模式坍缩的有效性，作者对比了 GRPO 与 SELF 在动力学诊断指标上的演化特征（基于 Qwen2.5-Math-1.5B，DeepScaleR 训练 500 步）：

| 训练配置 / 算法 | 平均训练奖励 | Token级策略熵 (Diversity) | 负干扰指标 $\Delta^+(\pi_\theta, \pi_b)$ | 影响强度 $\|\Delta(\pi_\theta, \mu)\|$ | 越界比例 (Prob. Ratio Violation) | Minerva代码推理保留率 |
|---|---|---|---|---|---|---|
| **GRPO** | 较高 (收敛快) | 持续单调下跌 (< 0.25) | 严重负偏 (持续下挫至 -0.35) | 持续攀升 (强耦合纠缠) | 探测集越界率持续上升至 >35% | < 5% (近乎完全消失) |
| **SELF** | 适中 (专注难题) | **稳定在高位 (> 0.45)** | **显著改善 (维持在 ~0 附近)** | **维持在低模长 (解耦独立)** | **越界率显著降低 (< 12%)** | **保持在 30%+ 混合比例** |

### 关键发现
- **模型规模越大，负干扰与边界收缩越严重**：在 Qwen2.5-Math-7B 上，GRPO 的 Pass@1 显著提升（AIME 2024 达 27.95%），但其在 AIME 2025 上的 Pass@1024 却从基座的 67.57% 暴跌至 58.60%（掉点达 8.97%），收缩幅度甚至超过 1.5B 模型。这证实了大模型高维参数空间中表征纠缠加剧了负干扰。
- **Pass@1 与 Pass@k 的权衡破解**：GRPO 虽然在 Pass@1 上略有优势，但以牺牲长尾解题能力为代价；SELF 在保持与 GRPO 相当的 Pass@1 的同时，全面超越基座模型和 GRPO 的大预算 Pass@k（例如 Qwen-7B 在 AIME 2024 Pass@1024 达到 89.62%，相比 GRPO 净胜 4.85%）。
- **计算代价几乎无额外开销**：尽管 SELF 增加了贪婪解码判别环节，但过滤掉简单样本后，大幅缩减了高开销反向传播与前向激活的计算量，整体迭代训练时间与标准 GRPO 基本持平。

## 亮点与洞察
- 首次从优化动力学与参数共享视角形式化了大模型强化学习中的负干扰与核矩阵演化，精准解释了强化学习后模型“变聪明但题路变窄”的反常现象。
- 深刻揭示了同策略梯度尺度与优势归零对低似然正解的系统性压制，指出了所谓“赢家通吃”实际上是同策略强化学习内在机制的必然结果。
- 提出的 SELF 算法极其轻量优雅，无需设计复杂的奖励工程或昂贵的外部重采样器，仅通过简单的贪婪前置过滤与前向 KL 正则便有效守护了探索边界。

## 局限与展望
- **作者承认的局限**：贪婪采样虽能高效筛选出高似然样本，但仍只是问题难度与先验概率的粗粒度代理，无法完全捕捉中等难度或复杂多解样本的精细分布；此外研究集中于数学符号推理，未在代码仓库级生成或开放式 Agent 任务上全面验证。
- **潜在改进方向**：可进一步探索动态调整的温度感知筛选机制，结合过程奖励模型（PRM）定位关键推导分歧步的局部干扰，从而在 step-level 实现更细粒度的负干扰抑制。

## 相关工作与启发
- **vs ProRL (Liu et al., 2025a)**：ProRL 试图通过无限延长 RL 训练步数来拓宽边界，而本文指出单纯延长训练若不解决负干扰与同策略偏置，反而会进一步加剧模式坍缩与越界风险。
- **vs W-REINFORCE (Zhu et al., 2025)**：W-REINFORCE 尝试对负梯度加权以鼓励探索，但附录实验表明加权负梯度容易诱发极高方差并在长程训练中导致灾难性遗忘；SELF 从数据侧直接截断干扰源，训练过程稳健得多。
- **vs Echo Chamber (Zhao et al., 2025)**：Echo Chamber 提出了预训练先验的放大假说，本文从单步影响函数与马尔可夫决策过程解耦的理论层面进一步给出了数学机制解释。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从动力学核矩阵与同策略赢家通吃视角解释 RLVR 边界收缩悖论，分析视角深刻独到。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 3 种主力模型、4 个顶尖竞赛级数学基准、详尽的动力学跟踪与消融验证。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严谨自洽，实证现象与理论直觉环环相扣。
- 价值: ⭐⭐⭐⭐⭐ 为大模型后训练阶段数据配比、样本难度自适应选择以及缓解推理多样性崩塌提供了极具落地价值的方法指引。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] The Shape of Reasoning: Topological Analysis of Reasoning Traces in Large Language Models](../../ICML2026/reinforcement_learning/the_shape_of_reasoning_topological_analysis_of_reasoning_traces_in_large_languag.md)
- [\[AAAI 2026\] Vision-Language Reasoning for Geolocalization: A Reinforcement Learning Approach](../../AAAI2026/reinforcement_learning/vision-language_reasoning_for_geolocalization_a_reinforcement_learning_approach.md)
- [\[ICLR 2026\] How to Lose Inherent Counterfactuality in Reinforcement Learning](../../ICLR2026/reinforcement_learning/how_to_lose_inherent_counterfactuality_in_reinforcement_learning.md)
- [\[ICLR 2026\] On Predictability of Reinforcement Learning Dynamics for Large Language Models](../../ICLR2026/reinforcement_learning/on_predictability_of_reinforcement_learning_dynamics_for_large_language_models.md)
- [\[ICML 2026\] d2: Improving Reasoning in Diffusion Language Models via Trajectory Likelihood Estimation](../../ICML2026/reinforcement_learning/d2_improving_reasoning_in_diffusion_language_models_via_trajectory_likelihood_es.md)

</div>

<!-- RELATED:END -->
