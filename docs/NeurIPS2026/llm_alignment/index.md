---
title: >-
  NeurIPS2026 对齐与后训练论文汇总 · 16篇论文解读
description: >-
  16篇NeurIPS2026的对齐与后训练方向论文解读，涵盖 LLM、对齐/RLHF、扩散模型、强化学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "对齐与后训练"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "对齐/RLHF"
  - "扩散模型"
  - "强化学习"
item_list:
  - u: "when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v/"
    t: "When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy"
  - u: "when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via/"
    t: "When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy"
  - u: "rethinking_rubric_generation_for_improving_llm_judge_an/"
    t: "Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks"
  - u: "rethinking_rubric_generation_for_improving_llm_judge_and_reward_modeling_for_ope/"
    t: "Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks"
  - u: "avoiding_obfuscation_with_prover-estimator_debate/"
    t: "Avoiding Obfuscation with Prover-Estimator Debate"
  - u: "scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training/"
    t: "SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training"
  - u: "mappo_maximum_a_posteriori_preference_optimization_with_prior_knowledge/"
    t: "MaPPO: Maximum a Posteriori Preference Optimization with Prior Knowledge"
  - u: "steering_externalities_benign_activation_steering_unin/"
    t: "Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models"
  - u: "diffusion_llms_are_natural_adversaries_for_any_llm/"
    t: "Diffusion LLMs are Natural Adversaries for any LLM"
  - u: "tic-grpo_provable_and_efficient_optimization_for_reinforcement_learning_from_hum/"
    t: "TIC-GRPO: Provable and Efficient Optimization for Reinforcement Learning from Human Feedback"
  - u: "inspo_unlocking_intrinsic_self-reflection_for_llm_preference_optimization/"
    t: "InSPO: Unlocking Intrinsic Self-Reflection for LLM Preference Optimization"
  - u: "geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr/"
    t: "Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training"
  - u: "unveiling_implicit_advantage_symmetry_why_grpo_struggles_with_exploration_and_di/"
    t: "Unveiling Implicit Advantage Symmetry: Why GRPO Struggles with Exploration and Difficulty Adaptation"
  - u: "visual-erm_reward_modeling_for_visual_equivalence/"
    t: "Visual-ERM: Reward Modeling for Visual Equivalence"
  - u: "consolidating_rewarded_perturbations_for_llm_post_training/"
    t: "Consolidating Rewarded Perturbations for LLM Post-Training"
  - u: "reward_bias_substitution_single-axis_bias_mitigations_redirect_optimization_pres/"
    t: "Reward Bias Substitution: Single-Axis Bias Mitigations Redirect Optimization Pressure"
item_total: 16
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚖️ 对齐与后训练

**🧠 NeurIPS2026** · **16** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (12)](../../ICLR2027/llm_alignment/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/llm_alignment/index.md) · [📷 CVPR2026 (12)](../../CVPR2026/llm_alignment/index.md) · [🔬 ICLR2026 (102)](../../ICLR2026/llm_alignment/index.md) · [💬 ACL2026 (38)](../../ACL2026/llm_alignment/index.md) · [🧪 ICML2026 (37)](../../ICML2026/llm_alignment/index.md)

🔥 **高频主题：** LLM ×7 · 对齐/RLHF ×4

**[When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy](when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_v.md)**

:   针对流匹配文生图模型在 RLHF 微调后策略熵恒定却出现严重视觉多样性坍缩的悖论，提出在感知特征空间度量离散度的「感知熵」（Perceptual Entropy）及其奖励重塑约束机制（PEC 与 PCVAE），在显著缓解模式坍缩的同时提升生成质量与多样性的 Pareto 前沿。

**[When Policy Entropy Constraint Fails: Preserving Diversity in Flow-based RLHF via Perceptual Entropy](when_policy_entropy_constraint_fails_preserving_diversity_in_flow-based_rlhf_via.md)**

:   固定噪声调度下，流匹配 RLHF 的单步策略熵不随训练改变，却可能伴随视觉多样性坍缩；论文用感知特征离散度重塑奖励，改善了实验中的质量与多样性权衡。

**[Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks](rethinking_rubric_generation_for_improving_llm_judge_an.md)**

:   针对开放式任务中评测准则（Rubric）粗糙、维度混叠及冗余相关性强导致 LLM 裁判失准与强化微调奖励崩溃的问题，本文提出了递归细化与白化加权框架 RRD，显著提升了偏好判断准确率与下游策略对齐效果。

**[Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks](rethinking_rubric_generation_for_improving_llm_judge_and_reward_modeling_for_ope.md)**

:   提出了递归评分细则分解（RRD）框架，通过递归分解粗粒度准则、过滤方向偏差与冗余项并采用白化空间均匀加权，构建出高信息量、高覆盖度且无冗余的评分细则集合，显著提升了大模型裁判的偏好判决准确率，并为开放式生成任务的强化微调（RFT）提供了强效稳定的奖励信号。

**[Avoiding Obfuscation with Prover-Estimator Debate](avoiding_obfuscation_with_prover-estimator_debate.md)**

:   针对递归AI辩论中不诚实辩手通过构造复杂子问题制造“混淆论据”导致诚实对手无法反驳的根本缺陷，提出了非对称的“证明者-估计者”辩论协议与 $\rho$-稳定性条件，证明了在无需计算力压制对手的前提下诚实辩手可在近似 Stackelberg 均衡中以极大概率获胜。

**[SCOPE-RL: Stable and Quantitative Control of Policy Entropy in RL Post-Training](scope-rl_stable_and_quantitative_control_of_policy_entropy_in_rl_post-training.md)**

:   本文针对大模型强化学习后训练（RLVR/GRPO）中的熵坍塌难题，揭示了高温采样下正负样本对策略熵具有相反作用的温度-正负符号非对称性，提出仅利用少于 2% 的温度自适应正样本构建轻量辅助正则化项的 SCOPE-RL 框架，实现探索熵值的稳定定量可控，并在多个推理基准与 Pass@k 上一致超越现有强基线。

**[MaPPO: Maximum a Posteriori Preference Optimization with Prior Knowledge](mappo_maximum_a_posteriori_preference_optimization_with_prior_knowledge.md)**

:   针对直接偏好优化（DPO）基于最大似然估计（MLE）导致的概率挤压与高分响应过度惩罚问题，MaPPO将先验奖励差引入最大后验（MAP）目标，在无需新增超参数的情况下自适应调节负样本惩罚权重，显著提升策略校准与对齐性能。

**[Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models](steering_externalities_benign_activation_steering_unin.md)**

:   揭示了开发者为提升大模型合规性（Compliance）或格式遵循（JSON）而施加的良性激活导向（Activation Steering）会带来显著的“导向外部性”，在隐空间将恶意输入推向无害流形并削弱前缀拒绝门控，使越狱攻击成功率飙升至90%以上。

**[Diffusion LLMs are Natural Adversaries for any LLM](diffusion_llms_are_natural_adversaries_for_any_llm.md)**

:   将大模型对抗提示词搜索的离散优化难题重构为扩散大模型（DLLM）的摊销推理任务，通过在联合分布上对目标有害回复进行逆向条件补全采样，无需访问目标模型权重即可高效生成高迁移性、低困惑度的越狱提示词。

**[TIC-GRPO: Provable and Efficient Optimization for Reinforcement Learning from Human Feedback](tic-grpo_provable_and_efficient_optimization_for_reinforcement_learning_from_hum.md)**

:   针对群体相对策略优化（GRPO）中负优势截断失效与长响应步长方差爆炸问题，本文提出 TIC-GRPO，通过单向上截断与全轨迹重要性权重修正，在理论上将响应级方差由 $\mathcal{O}(1)$ 降至 $\mathcal{O}(1/T)$，并在多项数学与代码推理评测中显著提升优化稳定性与性能。

**[InSPO: Unlocking Intrinsic Self-Reflection for LLM Preference Optimization](inspo_unlocking_intrinsic_self-reflection_for_llm_preference_optimization.md)**

:   提出了内生自我反思偏好优化（InSPO），通过将成对样本中的备选回答作为训练期特权信息构建对称交叉条件策略，彻底解决了传统 DPO 族方法对标量化函数与参考策略缺乏不变性及成对对比信息利用不足的问题，并在推理阶段保持零额外开销。

**[Geometry Conflict: Explaining and Controlling Forgetting in LLM Continual Post-Training](geometry_conflict_explaining_and_controlling_forgetting_in_llm_continual_post_tr.md)**

:   本文提出将大语言模型持续后训练的遗忘归因于“状态相对的更新整合失败”，通过归一化 Bures-Wasserstein 距离刻画任务协方差几何冲突，并构建几何冲突 Wasserstein 融合算法（GCWM），在无需回放数据的条件下实现了受控的几何感知增量融合更新。

**[Unveiling Implicit Advantage Symmetry: Why GRPO Struggles with Exploration and Difficulty Adaptation](unveiling_implicit_advantage_symmetry_why_grpo_struggles_with_exploration_and_di.md)**

:   揭示了 GRPO 中组相对优势估计（GRAE）在组级与样本级存在的隐式优势对称性，指出其阻碍未采样正确路径探索及导致难度分配僵化的问题，并提出动态解耦对称性的非对称优势估计（A-GRAE），在数学与多模态推理任务上全面提升精度与 Pass@k。

**[Visual-ERM: Reward Modeling for Visual Equivalence](visual-erm_reward_modeling_for_visual_equivalence.md)**

:   提出了多模态生成式视觉等价奖励模型 Visual-ERM，直接在渲染图像空间提供细粒度、可解释且跨任务通用的判别与反馈，使 Qwen3-VL-8B 在图表到代码任务上提升 8.4 分，并显著增强测试时反思修正能力。

**[Consolidating Rewarded Perturbations for LLM Post-Training](consolidating_rewarded_perturbations_for_llm_post_training.md)**

:   针对权重空间后训练（如 RandOpt）在推理阶段需对测试样本执行数十次前向推理投票的高昂代价，本文提出无梯度算子 CoRP，通过发掘高奖励扰动在权重空间的低秩子空间共性并结合兼容性重加权与留出验证门控，以单次前向推理部署合并更新，在仅用十分之一采样预算下恢复超半数集成增益。

**[Reward Bias Substitution: Single-Axis Bias Mitigations Redirect Optimization Pressure](reward_bias_substitution_single-axis_bias_mitigations_redirect_optimization_pres.md)**

:   揭示了单轴偏见缓解（如惩罚长度）会通过“测量与优化差距”将优化压力转移到相关代理特征（如过度自信）上造成奖励偏见替代，证明了仅凭审计分布评估无法区分成功缓解与偏见替代，并给出了基于策略诱导分布的多轴检验准则。
