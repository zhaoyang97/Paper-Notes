---
title: >-
  [Paper Note] Unveiling Implicit Advantage Symmetry: Why GRPO Struggles with Exploration and Difficulty Adaptation
description: >-
  [NeurIPS2026][llm_alignment][GRPO] 揭示GRPO中组相对优势估计(GRAE)的组级与样本级隐式优势对称性，提出非对称优势估计A-GRAE动态平衡探索与难度自适应
tags:
  - NeurIPS2026
  - llm_alignment
  - GRPO
  - RLVR
  - A-GRAE
date: 2026-10-30
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_alignment/unveiling_implicit_advantage_symmetry_why_grpo_struggles_with_exploration_and_di/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_alignment/unveiling_implicit_advantage_symmetry_why_grpo_struggles_with_exploration_and_di/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Unveiling Implicit Advantage Symmetry: Why GRPO Struggles with Exploration and Difficulty Adaptation

**会议**: NeurIPS 2026  
**arXiv**: [2602.05548](https://arxiv.org/abs/2602.05548)  
**OpenReview**: [https://openreview.net/forum?id=L7H48b3yB6](https://openreview.net/forum?id=L7H48b3yB6)  
**代码**: [https://github.com/HKU-HealthAI/A-GRAE](https://github.com/HKU-HealthAI/A-GRAE)  
**领域**: 对齐/RLHF  
**关键词**: GRPO, 隐式优势对称性, 强化学习, 探索瓶颈, 难度自适应  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_alignment/unveiling_implicit_advantage_symmetry_why_grpo_struggles_with_exploration_and_di/](https://papernotes.org/NeurIPS2026/llm_alignment/unveiling_implicit_advantage_symmetry_why_grpo_struggles_with_exploration_and_di/)  

## 一句话总结
揭示了 GRPO 中组相对优势估计（GRAE）在组级与样本级存在的隐式优势对称性，指出其阻碍未采样正确路径探索及导致难度分配僵化的问题，并提出动态解耦对称性的非对称优势估计（A-GRAE），在数学与多模态推理任务上全面提升精度与 Pass@k。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR）已成为激发基础大语言模型长思维链（CoT）推理能力的核心范式。其中，Group Relative Policy Optimization（GRPO）凭借移除 Critic 模型、转而在采样组内进行相对优势归一化（GRAE）的轻量化特性，被广泛应用于 DeepSeek-R1 与 OpenAI-o1 等顶尖推理模型的后训练流程中。然而，近期研究揭示了 GRPO 存在两大关键瓶颈：其一是推理能力边界收缩（capability boundary shrinkage），即在大采样预算 $k$ 下，GRPO 的 Pass@k 表现甚至会跌落至 Base 模型以下，模型仅仅是在既有策略空间内进行采样概率的尖锐化调整，而未能发现未见的新解空间；其二是对样本难度缺乏自适应性，传统 GRAE 对所有样本一视同仁，未能考虑训练过程中模型能力与题目复杂度的动态变化。

现有文献尝试通过负向强化、熵优化或设计固定课程学习分别缓解上述两项挑战，但由于采样效率与解多样性之间的固有张力，极少有方案能同时提升贪婪解码精度与大采样量下的 Pass@k。本文深入分析指出，这两个表面独立的缺陷实则共同源自 GRAE 内部被长期忽视的「隐式优势对称性」：在组级别，正确轨迹与错误轨迹的优势权重绝对值总和完全相等，使未采样动作在行为空间对数几率（logits）更新中得不到正向驱动；在样本级别，绝对优势值之和严格对称于中等难度样本（采样成功率 $p=0.5$），导致训练过度偏好中等题目，无法顺应模型在训练演进中对「先易后难」的动态需求。

**核心 idea**：将 GRPO 的探索瓶颈与难度僵化统一归因于 GRAE 的两级隐式优势对称性，提出非对称优势估计（A-GRAE），通过自适应衰减正向优势突破解空间边界，并依据训练步批次奖励动态平滑转移易难样本权重，实现探索性与稳定性的平衡。

## 方法详解

### 整体框架
A-GRAE 针对 GRAE 的组级与样本级对称性进行了系统性重构。在训练迭代的每一步中，策略模型生成候选回复并获得规则验证奖励，系统首先计算当前批次的平均奖励作为模型能力水平的状态指示器；随后在样本级别，基于单题采样成功率将优势动态插值于「困难聚焦」与「简单聚焦」两项之间，实现由易到难的动态课程推进；在组级别，利用模型能力参数对正向优势进行渐进衰减抑制，打破组内零和博弈以激活未采样路径的探索潜力，最终输出非对称优势并送入策略梯度目标进行稳健更新。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入查询与轨迹采样<br/>策略模型采样 G 条候选回复"] --> B["规则奖励计算与状态感知<br/>计算轨迹奖励并获得批次平均奖励 indicator"]
    B --> C["样本级动态难度自适应<br/>依据批次熟练度由易到难平滑调整样本权重"]
    C --> D["组级渐进抑制非对称探索<br/>对正向优势施加衰减因子以打破组内零和均衡"]
    D --> E["非对称优势输出与策略更新<br/>将修正优势传入 GRPO/DAPO/Dr.GRPO 目标函数"]
```

### 关键设计

**1. 组级隐式优势对称性打破与渐进衰减机制：解决探索受限并防范训练崩溃**
在标准 GRAE 中，对于二值奖励环境，组内优势归一化严格满足零和条件 $\sum_{i=1}^G A_i = 0$。通过将策略梯度更新投影到行为空间（Behavior Space）的 logit 动力学分析，任意未采样轨迹 $u \notin G$ 的 logit 更新量为 $\Delta h_u = \eta [-C \pi_u]$，其中 $C = \sum_{b_i \in G} A_i$ 为优势和。在标准 GRPO 中由于 $C=0$，未采样轨迹的 logit 完全不受优势驱动更新，模型无法主动探索分布支撑集之外的高奖励新解；若人为调低正确轨迹的权重使得 $C < 0$，则未采样轨迹更新量 $\Delta h_u = \eta (-C \pi_u) > 0$，其先验概率被系统性放大，有力拓宽了探索空间。然而，作者通过受控实验发现，无节制的负向优势主导会导致过高置信度的错误轨迹置换正确轨迹，极易诱发严重的训练震荡乃至完全崩溃。为此，A-GRAE 提出了依据批次熟练度动态渐进调节的衰减抑制机制：
$$
A_i^* = \begin{cases} A_i \cdot \min\left(1, \frac{\omega_s}{\alpha}\right), & \text{if } A_i > 0 \\ A_i, & \text{if } A_i \le 0 \end{cases}
$$
其中 $\omega_s = \frac{1}{B}\sum_{i=1}^B r_i$ 为当前批次平均奖励，$\alpha > 0$ 为缩放超参数。在训练初期模型能力较弱（$\omega_s$ 较小）时，正向优势受到较强抑制，强化未采样路径的主动探索；随着训练深入、模型逐步熟练（$\omega_s$ 升高至 $\alpha$），衰减系数平滑趋近于 1，恢复稳定收敛，完美兼顾了探索发散与训练稳定性。

**2. 样本级非对称动态转移调度：解决固定难度偏差与非平稳学习需求**
在标准 GRAE 下，对包含 $G$ 个采样回复的单一 query，其组内绝对优势总和可推导为 $\sum_{i \in G} |A_i| = 2|G|\sqrt{p(1-p)}$，其中 $p$ 为经验采样成功率。该函数关于 $p=0.5$ 呈完美二次对称，导致算法对中等难度样本更新幅度最大，而给简单样本（如 $p=0.75$）与困难样本（如 $p=0.25$）赋予完全相同的权重。这一静态权重彻底无视了强化学习过程中的非平稳性需求。受控实验表明，简单样本在前期的格式对齐和基础逻辑成型中贡献显著，而困难样本在模型性能饱和后才是打破天花板的关键。A-GRAE 设计了基于熟练度指示器 $\omega_s$ 的双流动态插值重加权机制：
$$
A_i = \frac{\omega_s}{2} \cdot \frac{r_i - \text{mean}(\{r\})}{\text{std}(\{r\}) \cdot \sqrt{p}} + \frac{1 - \omega_s}{2} \cdot \frac{r_i - \text{mean}(\{r\})}{\text{std}(\{r\}) \cdot \sqrt{1-p}}
$$
在训练初期 $\omega_s$ 较低时，第二项简单样本聚焦权重占优，驱动模型迅速掌握基础解题格式与核心推理范式；随着训练进程推进、模型解题成功率稳步走高，第一项困难样本聚焦权重自然上升，梯度更新逐步倾斜至高难度长链难题，形成连续且无需预先标注题目难度的自适应课程学习效应。

### 损失函数 / 训练策略
计算得到重构后的非对称优势 $A_i^*$ 后，可即插即用替换标准 GRPO 及其主流衍生变体（如 DAPO、Dr.GRPO）中的优势项进行梯度更新。整体训练采用可验证二值奖励，在 MATH 数据集上采用 8 张 NVIDIA H200 GPU 进行并行训练，学习率设为 $1\times 10^{-6}$，每批生成 $G=8$ 条回复，最大 token 长度为 2048。全方法仅引入唯一的超参数 $\alpha$（在数学文本任务中固定为 1.0，多模态任务中固定为 0.5），对超参数扰动具备极高的经验鲁棒性。

## 实验关键数据

### 主实验
在数学推理三大核心评测集（MATH、AIME 2025、AMC23）上，基于 Qwen2.5-Math-7B 骨干模型对比不同强化学习方法与基线，评估指标采用无偏 Pass@k 估计：

| 数据集 | 算法 / 方法 | Pass@1 (%) | Pass@8 (%) | Pass@64 (%) | Pass@256 (%) | 平均 Pass@k (%) |
|---|---|---|---|---|---|---|
| **MATH** | Base Model (Qwen2.5-Math-7B) | 63.4 | 88.6 | 94.1 | 96.3 | 86.7 |
| MATH | GRPO | 76.5 | 88.8 | 93.5 | 95.0 | 88.8 |
| MATH | SEC (课程基线) | 77.6 | 88.9 | 92.6 | 94.7 | 88.7 |
| MATH | W-REINFORCE (探索基线) | 76.6 | 90.2 | 95.3 | 96.7 | 90.1 |
| MATH | **GRPO + A-GRAE (本文)** | **78.3** | **91.0** | **95.0** | **96.5** | **90.8** |
| MATH | DAPO | 75.0 | 88.4 | 92.8 | 94.3 | 87.8 |
| MATH | **DAPO + A-GRAE (本文)** | **76.9** | **89.2** | **93.6** | **95.3** | **89.1** |
| MATH | Dr.GRPO | 77.2 | 89.6 | 93.6 | 95.0 | 89.3 |
| MATH | **Dr.GRPO + A-GRAE (本文)** | **78.6** | **90.6** | **95.4** | **96.9** | **91.3** |
| **AIME 2025** | Base Model | 6.1 | 19.3 | 33.4 | 46.7 | 24.7 |
| AIME 2025 | GRPO | 10.3 | 23.1 | 36.1 | 46.7 | 27.7 |
| AIME 2025 | **GRPO + A-GRAE (本文)** | **11.3** | **24.7** | **39.2** | **56.7** | **30.9** |
| AIME 2025 | DAPO | 12.0 | 25.2 | 38.5 | 53.3 | 30.5 |
| AIME 2025 | **DAPO + A-GRAE (本文)** | **13.3** | **26.3** | **41.1** | **60.0** | **32.9** |
| AIME 2025 | Dr.GRPO | 11.0 | 24.3 | 37.1 | 46.7 | 28.5 |
| AIME 2025 | **Dr.GRPO + A-GRAE (本文)** | **11.8** | **25.0** | **37.9** | **56.7** | **31.1** |
| **AMC23** | Base Model | 40.6 | 78.6 | 93.4 | 100.0 | 78.7 |
| AMC23 | GRPO | 60.2 | 76.4 | 88.3 | 92.5 | 79.2 |
| AMC23 | **GRPO + A-GRAE (本文)** | **62.6** | **83.7** | **95.1** | **97.5** | **84.8** |
| AMC23 | **DAPO + A-GRAE (本文)** | **63.3** | **86.7** | **95.0** | **100.0** | **86.5** |
| AMC23 | **Dr.GRPO + A-GRAE (本文)** | **62.8** | **84.0** | **95.2** | **100.0** | **85.5** |

多模态大模型推理（Qwen2.5-VL-3B-Instruct，主测 Pass@1）：

| 任务领域 | 评测集 | Base Model | GRPO | GRPO + A-GRAE | DAPO | DAPO + A-GRAE | Dr.GRPO | Dr.GRPO + A-GRAE |
|---|---|---|---|---|---|---|---|---|
| **通用数学** | Geo3K (ID) | 27.8 | 43.5 | **45.7** | 44.7 | **45.9** | 44.9 | **46.8** |
| 通用数学 | MathVision (OOD) | 20.8 | 23.4 | **24.0** | 23.8 | **24.3** | 24.2 | **25.6** |
| 通用数学 | Mathverse (OOD) | 31.6 | 35.2 | **36.8** | 35.9 | **37.5** | 36.5 | **38.4** |
| **医学图像** | MRI300 | 35.6 | 87.2 | **88.2** | 84.3 | **87.0** | 87.8 | **89.0** |
| 医学图像 | CT300 | 42.5 | 71.7 | **73.1** | 71.6 | **72.3** | 72.4 | **73.6** |
| 医学图像 | Xray300 | 42.0 | 63.2 | **71.3** | 63.1 | **71.6** | 69.5 | **72.0** |

### 消融实验
在 Qwen2.5-Math-7B 骨干下，解耦评估组级非对称与样本级非对称模块对性能的影响：

| 模块配置 | MATH Pass@1 (%) | MATH Pass@256 (%) | AIME25 Pass@1 (%) | AIME25 Pass@256 (%) | AMC23 Pass@1 (%) | AMC23 Pass@256 (%) |
|---|---|---|---|---|---|---|
| Standard GRPO (基准控制组) | 76.5 | 95.0 | 10.3 | 46.7 | 59.2 | 92.5 |
| GRPO + A-GRAE (仅样本级动态难度) | 77.8 | 96.0 | 10.9 | 52.3 | 62.3 | 95.0 |
| GRPO + A-GRAE (仅组级渐进抑制) | 77.6 | 97.0 | 11.0 | 60.0 | 61.4 | 100.0 |
| **GRPO + A-GRAE (完整方案)** | **78.3** | **96.5** | **11.3** | **56.7** | **62.6** | **97.5** |

### 关键发现
- **能力收缩得到彻底逆转**：原生 GRPO 在 AMC23 与 MATH 高采样量（$k=256$）下性能显著低于 Base 模型（如 AMC23 上 GRPO 仅 92.5%，而 Base 为 100.0%），而接入 A-GRAE 后，Pass@256 在 AMC23 重新打满 100.0%，在 AIME 2025 上大幅超越 GRPO 达 10.0%（从 46.7% 提升至 56.7%）。
- **组件功能互补明确**：样本级难度自适应主要拉升单次解答成功率（Pass@1 显著提升），而组级非对称探索机制显著强化生成多样性与极限解题边界（对 Pass@k 的远端增益更强），两者结合达成了精度与探索能力的双赢。
- **防止熵崩塌与伪多样性**：在 verl 框架中单纯加大全局熵正则系数虽能提高整体熵，但会导致模型输出低质量死循环和无序乱码；A-GRAE 通过在轨迹层面打破优势对称性，维持了健康平缓的策略熵动态（测试集上呈现先升后降的典型健康探索模式），保证了有效多样性。

## 亮点与洞察
- **优美严谨的数学视角统一**：首次从行为空间 logit 动力学推导出未采样行为的零更新缺陷，并将组级探索与样本级难度分布置于统一的优势对称性框架下，指出了困扰 RLVR 领域的多样性收缩理论根源。
- **极简实用的无 Critic 即插即用设计**：无需训练任何额外价值网络或繁琐打分器，仅利用训练步平均奖励 $\omega_s$ 作为状态锚点，并引入单个超参数 $\alpha$，即可无缝赋能 GRPO、DAPO、Dr.GRPO 等多种算法。
- **广泛的跨模态通用性**：不仅在文本纯数学任务（MATH、AIME）中效果拔群，还能够零阻碍迁移至几何视觉（Geo3K）与医学多模态影像（HuatuoGPT-Vision），展现了基础强化学习策略优化的通用价值。

## 局限与展望
- **受限于骨干模型的先验认知上限**：A-GRAE 虽能大幅缓解能力收缩，但其推理能力的激发仍依赖于预训练模型的原始权重储备，无法凭空创造模型底层完全缺失的基础知识。
- **依赖二值离散验证信号**：目前算法主要基于 RLVR 的正确/错误（0/1）二值奖励推导，在偏好标注、分步细粒度过程奖励（PRM）或连续浮点奖励场景下的理论对称性尚待进一步验证与拓展。
- **超长训练周期的收敛稳定性权衡**：尽管渐进衰减机制显著提升了训练稳定性，但在极度复杂且动作空间极度庞大的任务中，探索激发与收敛速度的最优平衡点可能仍需微调调度节奏。

## 相关工作与启发
- **vs W-REINFORCE / P@kT**：两者均致力于优化 Pass@k 多样性，但往往以牺牲甚至拉低贪婪解码（Pass@1）为代价；A-GRAE 揭示了其背后的组级非对称本质，并通过动态平滑机制实现了 Pass@1 与 Pass@k 的协同提升。
- **vs GRPO-LEAD / SEC**：现有难度加权方法多采用固定的难题聚焦或预定义排序课程，难以适应模型训练过程中的非平稳能力转移；A-GRAE 实现了自适应的「早易后难」自动平滑过渡。
- **vs Dr.GRPO / DAPO**：Dr.GRPO 与 DAPO 专注于长 CoT 的长度归一化与 token 级损失平衡，未触及优势对称性；A-GRAE 与其完全正交互补，结合后均取得了显著的额外增益。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从两级优势对称性视角剖析并破解 GRPO 的探索瓶颈与难度僵化，理论推导扎实深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 7 个大模型与多模态基准、多种 GRPO 衍生变体，并配备了严密的统计显著性检验与消融。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严谨流畅，数学证明与实验现象严密闭环，论述清晰直观。
- 价值: ⭐⭐⭐⭐⭐ 理论指导意义强且方案实现极其轻量，极具大规模工业界 RLVR 后训练落地潜力。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] Taming Extreme Tokens: Covariance-Aware GRPO with Gaussian-Kernel Advantage Reweighting](../../ACL2026/llm_alignment/taming_extreme_tokens_covariance-aware_grpo_with_gaussian-kernel_advantage_rewei.md)
- [\[NeurIPS 2025\] DeepVideo-R1: Video Reinforcement Fine-Tuning via Difficulty-aware Regressive GRPO](../../NeurIPS2025/llm_alignment/deepvideor1_video_reinforcement_finetuning_via_difficultyawa.md)
- [\[ICML 2026\] UDM-GRPO: 统一离散扩散模型的稳定高效 GRPO](../../ICML2026/llm_alignment/udm-grpo_stable_and_efficient_group_relative_policy_optimization_for_uniform_dis.md)
- [\[NeurIPS 2026\] TIC-GRPO: Provable and Efficient Optimization for Reinforcement Learning from Human Feedback](tic-grpo_provable_and_efficient_optimization_for_reinforcement_learning_from_hum.md)
- [\[AAAI 2026\] LaF-GRPO: In-Situ Navigation Instruction Generation for the Visually Impaired via GRPO with LLM-as-Follower Reward](../../AAAI2026/llm_alignment/laf-grpo_in-situ_navigation_instruction_generation_for_the_visually_impaired_via.md)

</div>

<!-- RELATED:END -->
