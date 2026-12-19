---
title: >-
  ICLR2027 LLMReasoning论文汇总 · 20篇论文解读
description: >-
  20篇ICLR2027的 LLM Reasoning 方向论文解读，涵盖推理、LLM、扩散模型等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "LLM Reasoning"
  - "论文解读"
  - "论文笔记"
  - "推理"
  - "LLM"
  - "扩散模型"
item_list:
  - u: "aligning_faithfulness_for_theory-scale_autoformalization/"
    t: "Aligning Faithfulness for Theory-Scale Autoformalization"
  - u: "binary_discrete_diffusion_candidate-set_diffusion_for_logic_and_planning_tasks/"
    t: "Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks"
  - u: "compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling/"
    t: "Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling"
  - u: "diversifying_rlvr_rollouts_via_first-token_exploration/"
    t: "Diversifying RLVR Rollouts via First-Token Exploration"
  - u: "explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin/"
    t: "Explore Broadly, Reason Sharply: Push Small Models Toward the Frontier via Sampling"
  - u: "future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg/"
    t: "Future-KL Regularized GRPO: Process-Level Credit Assignment from $f$-Divergence Regularization"
  - u: "h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving/"
    t: "h1: A Taste of the Bitter Lesson in Automated Theorem Proving"
  - u: "ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_/"
    t: "LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning"
  - u: "leanpolish_verified_supervision_for_lean_proof_compression/"
    t: "LeanPolish: Verified Supervision for Lean Proof Compression"
  - u: "learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_/"
    t: "Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training"
  - u: "multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult/"
    t: "Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale"
  - u: "next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten/"
    t: "Next Thoughts Are Distributions: Generative Autoregressive Reasoning in the Latent Space"
  - u: "nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent/"
    t: "Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability"
  - u: "steering_recurrent_reasoners_at_inference_time_with_readout_feedback/"
    t: "Steering Recurrent Reasoners at Inference Time with Readout Feedback"
  - u: "teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning/"
    t: "Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning"
  - u: "test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory/"
    t: "Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory"
  - u: "the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l/"
    t: "The Missing Primitive: Diagnosing and Repairing Mathematical Reasoning in Large Language Models"
  - u: "train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg/"
    t: "Train for Many, Update with One: Improving Multi-Sample Reasoning via Fenchel-Bregman Posterior Learning"
  - u: "waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat/"
    t: "Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation"
  - u: "when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i/"
    t: "When Updating Stops Being Learning: Rethinking LLM Self-Evolution via learnable information gain"
item_total: 20
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 💡 LLM Reasoning

**🔬 ICLR2027** · **20** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (4)](../../AAAI2027/llm_reasoning/index.md) · [🧠 NeurIPS2026 (126)](../../NeurIPS2026/llm_reasoning/index.md) · [💬 EMNLP2026 (633)](../../EMNLP2026/llm_reasoning/index.md) · [📷 CVPR2026 (16)](../../CVPR2026/llm_reasoning/index.md) · [🔬 ICLR2026 (241)](../../ICLR2026/llm_reasoning/index.md) · [💬 ACL2026 (82)](../../ACL2026/llm_reasoning/index.md)

🔥 **高频主题：** 推理 ×6 · LLM ×4 · 扩散模型 ×2

**[Aligning Faithfulness for Theory-Scale Autoformalization](aligning_faithfulness_for_theory-scale_autoformalization.md)**

:   本文将理论级自动形式化的忠实度评测重构为上下文感知的「先对齐、后标注」（align-then-label）任务，构建了涵盖 460 条全上下文样本（4,982 条短语级标注链接）的 FaithAlign 与 146 条缺省上下文样本的 FaithAlign-Gap 基准，评测 8 个前沿大模型后发现最强模型 GPT-6 Astra 的缺陷 F1 仅为 47.8%、多缺陷样本完整检出率仅 4.5%、不可判定样本识别率仅 28.2%。

**[Binary Discrete Diffusion: Candidate-Set Diffusion for Logic and Planning Tasks](binary_discrete_diffusion_candidate-set_diffusion_for_logic_and_planning_tasks.md)**

:   本文提出二值离散扩散（Binary Discrete Diffusion），将每个位置的噪声状态表示为词表上的候选词元集合（二值成员向量），在 $O(V)$ 计算复杂度下支持推理过程中的假设消除与恢复，在 Sudoku-Extreme、Boxoban 和图四着色等逻辑规划任务上持续超越掩码与均匀扩散基线，且在无条件语言建模上保持竞争力。

**[Compare to Correct: Pairwise-Guided Logit Adjustment for LLM Test-Time Scaling](compare_to_correct_pairwise-guided_logit_adjustment_for_llm_test-time_scaling.md)**

:   受社会选择理论中 Condorcet 原则启发，本文提出即插即用的成对引导 Logit 调整框架（PGLA），通过对不同候选答案支持路径的置信度进行跨组两两比较，并以 KL 正则化将其闭式融入任意投票分布，在 10 个推理与代码基准及 7 个 1.7B–32B 模型上平均提升约 2% 准确率，同时支持降低 50%–75% 采样开销的在线早停。

**[Diversifying RLVR Rollouts via First-Token Exploration](diversifying_rlvr_rollouts_via_first-token_exploration.md)**

:   针对可验证奖励强化学习（RLVR）中采样组多样性不足的瓶颈，本文发现回复首词元存在「概率极度集中但下游正确率几乎持平」的错配，据此提出零额外推理开销的首词元探索方法 REFT，在 0.5B–14B 多个模型及数学推理与代码生成任务上同步提升 Pass@1、Pass@8 与 Pass@64。

**[Explore Broadly, Reason Sharply: Push Small Models Toward the Frontier via Sampling](explore_broadly_reason_sharply_push_small_models_toward_the_frontier_via_samplin.md)**

:   本文提出 Parallel Power Tempering（PPT），通过在不同幂次锐化层级上并行运行多个交互副本、消除既有幂次采样器的截断偏差并借助零前向开销的邻近副本交换实现跨温度传输，使冻结的小参数模型在不做强化学习微调、不依赖外部奖励的情况下，在数学、科学与代码推理任务上超越 GRPO，并在 Qwen3.5-9B 上逼近甚至匹敌前沿大模型。

**[Future-KL Regularized GRPO: Process-Level Credit Assignment from $f$-Divergence Regularization](future-kl_regularized_grpo_process-level_credit_assignment_from_f-divergence_reg.md)**

:   本文从在策略（on-policy）自回归轨迹目标出发，推导出带有非线性的 GRPO 组归一化效用与逐 token $f$-散度正则化的精确策略梯度，提出在组内优势计算之后解耦叠加未来 KL 累积惩罚（FRPO），在 Qwen3-30B-A3B-Base 的数学推理基准上将 MATH500 和 AIME25 的 pass@16 分别提升至 96.07% 与 45.23%（较最优基线最高提升近 18 个百分点）。

**[h1: A Taste of the Bitter Lesson in Automated Theorem Proving](h1_a_taste_of_the_bitter_lesson_in_automated_theorem_proving.md)**

:   本文提出不预设证明分解与搜索流程的极简 Lean 4 智能体脚手架 `h1`，仅凭高效工具接口、强制验证与反思压缩即可通过扩展测试时计算在 PutnamBench、FATE-X、FC100-solved 等基准上达到 SOTA 并攻克 8 道开放猜想，在同模型同等预算下追平乃至帕累托超越复杂专用工作流。

**[LaDi-RL: Latent Diffusion Reasoning Prevents Diversity Collapse in Reinforcement Learning](ladi-rl_latent_diffusion_reasoning_prevents_diversity_collapse_in_reinforcement_.md)**

:   本文提出 LaDi-RL，将大语言模型强化学习的探索空间从离散词元迁移至连续隐空间扩散轨迹，并结合排斥力多样性引导与分层隐变量-文本采样，在代码生成和数学推理上分别比词元级 GRPO 提升 9.4% 与 5.7% 的 pass@1，同时在大 $k$ 的 pass@k 上全面突破基座模型上限。

**[LeanPolish: Verified Supervision for Lean Proof Compression](leanpolish_verified_supervision_for_lean_proof_compression.md)**

:   本文提出面向 Lean 4 证明压缩的符号流水线 LeanPolish 并开源 33,402 条内核验证局部编辑与约 6 万个全菜单候选池，通过严谨的去捷径对照实验揭示了搜索生成监督中的顺序泄漏与删除捷径，并厘清了微调模型相对强符号不动点与冻结基线的真实收益边界。

**[Learning to Reason from Reference Samples Alone: Reinforced Adversarial Learning for Modern LLM Post-Training](learning_to_reason_from_reference_samples_alone_reinforced_adversarial_learning_.md)**

:   本文提出强化对抗学习（RAL），通过协同训练一个可独立扩展的大语言模型判别器，仅利用参考最终答案（无需验证器、评分标准或推理过程示范）即可为推理模型提供连续 RL 奖励，在算术、代码与化学任务上追平或超越显式可验证奖励（RLVR），并在 NIH 基金摘要生成上显著击败前沿模型基线。

**[Multi-Token Prediction and Alternative Tokenization Improve Learning Latent Multi-Hop Graph Search at Scale](multi-token_prediction_and_alternative_tokenization_improve_learning_latent_mult.md)**

:   本文系统剖析了语言模型在未见图上学习潜在多跳最短路搜索时遭遇约 50 节点扩展瓶颈的两大独立根因——下一 Token 预测（NTP）的监督退化与序列化词元化缺陷，并联合提出基于 Plackett-Luce 排序损失的多 Token 预测（PL-RITF）、节点列表后缀（+N）与结构化标注（STAN），在无需扩大模型规模或引入显式草稿本的前提下，将可稳定学习的图规模扩展至 125 节点（2.5 倍）且训练步数缩减至约 1/3。

**[Next Thoughts Are Distributions: Generative Autoregressive Reasoning in the Latent Space](next_thoughts_are_distributions_generative_autoregressive_reasoning_in_the_laten.md)**

:   本文提出自回归思维流（Autoregressive Thought Flow, ATF），用因果 Transformer 产出条件状态并由轻量级 Rectified Flow 扩散头将下一步连续思维建模为多模态分布，在保留自回归变长推理与测试时探索能力的同时，在 OlympiadBench 上将 Pass@100 较最强基线提升 34.6 个百分点，并实现相对文本 CoT 最高 6.40× 的端到端推理加速。

**[Nice Fold or Hero Call: Learning Budget-Efficient Thinking under Policy-Dependent Solvability](nice_fold_or_hero_call_learning_budget-efficient_thinking_under_policy-dependent.md)**

:   提出预算高效思考框架 Bet，将大推理模型的测试时计算分配建模为不确定性下的计算投资问题，通过行为冷启动与基于在线组采样可解性的投资成本感知 GRPO，诱导模型学会简单题简答（short solve）、难题深思（hero call）与无解题早弃（nice fold），在 7 个基准与 3 个基座模型上平均削减 54% 思考 token 并提升最高 3.2% 准确率。

**[Steering Recurrent Reasoners at Inference Time with Readout Feedback](steering_recurrent_reasoners_at_inference_time_with_readout_feedback.md)**

:   本文提出不重训模型的闭环推理时干预方法 Readout Feedback（RoFB），将循环推理模型每步的中间读出概率转化为潜空间 token 间的排斥耦合力，在 AKOrN、ItrSA++、TRM 与 Sudoku、Maze 的 6 组模型-任务配对中于 4 组取得超越更长步数与多轨迹投票基线的显著提升。

**[Teach Yourself Where to Look: On-Policy Attention Self-Distillation for Reasoning](teach_yourself_where_to_look_on-policy_attention_self-distillation_for_reasoning.md)**

:   本文提出在线注意力自蒸馏（OPASD），通过将特权教师的注意力投影并重归一化到学生可见位置，为在线自蒸馏补充“该看哪里”的上下文监督，在 Qwen3 三个尺寸的竞赛数学基准上较纯 token 蒸馏 OPSD 提升 4.98–8.40 个百分点，同时将训练 rollout token 数减少 73.9%、训练加速 1.53 倍。

**[Test-Time Adaptation of Reasoning Strategies with Bayesian Nonparametric Memory](test-time_adaptation_of_reasoning_strategies_with_bayesian_nonparametric_memory.md)**

:   本文提出 Bayesian Cheatsheet，利用分层狄利克雷过程高斯混合模型（HDP-GMM）在嵌入空间组织和检索跨领域推理策略，并通过加性充分统计量与周期性折叠吉布斯重拟合实现轻量级无训练测试时适应，在 AIME'25、Omni-MATH 和 PhysReason 上稳定超越现有记忆与动态速查表方法。

**[The Missing Primitive: Diagnosing and Repairing Mathematical Reasoning in Large Language Models](the_missing_primitive_diagnosing_and_repairing_mathematical_reasoning_in_large_l.md)**

:   本文提出「数学原语」与四维诊断基准 Prim，发现独立发现核心数学结构（Discovery）是当前大语言模型数学推理的首要瓶颈，并据此设计了原语特权在策略自蒸馏方法 Absorb，在多个 Qwen3.5 规模和难题基准上平均提升 2.42 至 4.48 个百分点。

**[Train for Many, Update with One: Improving Multi-Sample Reasoning via Fenchel-Bregman Posterior Learning](train_for_many_update_with_one_improving_multi-sample_reasoning_via_fenchel-breg.md)**

:   本文提出有限 $K$ 后验学习以直接优化多样本推理的候选覆盖率（Pass@$K$），并通过精确的 Fenchel 对偶重构与闭式 Bregman 权重追踪（实例化为 FBI），仅用单次后验采样即可完成参数分布更新，在递归推理与自回归数学推理任务上全面提升覆盖率，且单步训练耗时仅为直接 $K$ 次蒙特卡洛估计（Direct-10）的 12.3%。

**[Waypoint-OPD: Transferring RL-Induced Policy Shifts via Gated On-Policy Distillation](waypoint-opd_transferring_rl-induced_policy_shifts_via_gated_on-policy_distillat.md)**

:   本文提出 Waypoint-OPD，利用同一教师强化学习训练过程中的中间检查点（Waypoint）衡量前后两段策略偏移在学生生成前缀上的方向一致性，以此门控端点策略偏移信号，仅增加一次冻结教师前向打分即在 Qwen3-8B/14B/30B-A3B 的数学与代码推理六个评测场景中全面超越现有在线策略蒸馏基线。

**[When Updating Stops Being Learning: Rethinking LLM Self-Evolution via learnable information gain](when_updating_stops_being_learning_rethinking_llm_self-evolution_via_learnable_i.md)**

:   本文提出系统级诊断指标「可学习信息增益」（$C_t$）及基于此的轻量调控框架 ATRI，通过小代理模型度量相邻轮次的新增信息，在轮内对新颖样本重加权、在轮间于信息耗尽前早停，并在 Qwen3-8B-Base 上将七项数学推理平均分提升至 58.94（超越 R-Diverse 2.45 分）。
