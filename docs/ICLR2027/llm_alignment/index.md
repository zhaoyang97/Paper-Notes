---
title: >-
  ICLR2027 对齐/RLHF论文汇总 · 12篇论文解读
description: >-
  12篇ICLR2027的对齐 / RLHF 方向论文解读，涵盖对齐/RLHF、LLM、强化学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "对齐 / RLHF"
  - "论文解读"
  - "论文笔记"
  - "对齐/RLHF"
  - "LLM"
  - "强化学习"
item_list:
  - u: "calibrating_llm_explanations_to_human_decisions_with_reinforcement_learning/"
    t: "Calibrating LLM Explanations to Human Decisions with Reinforcement Learning"
  - u: "can_you_trust_your_preference_models_stackelberg_games_for_alignment/"
    t: "Can You Trust Your Preference Models? Stackelberg Games for Alignment"
  - u: "coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning/"
    t: "CoCA: Criterion-Aware Credit Assignment for Rubric-Based Reinforcement Learning"
  - u: "dynamic_minimax_regret_optimization_for_robust_llm_post-training/"
    t: "Dynamic Minimax Regret Optimization for Robust LLM Post-Training"
  - u: "efficient_best-of-n_policy_evaluation_for_inference-time_alignment/"
    t: "Efficient Best-of-N Policy Evaluation for Inference-Time Alignment"
  - u: "harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end/"
    t: "HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL"
  - u: "interactive_task_alignment_as_a_pomdp/"
    t: "Interactive Task Alignment as a POMDP"
  - u: "metropolis-hastings_dominates_importance_resampling_for_policy_composition/"
    t: "Metropolis-Hastings Dominates Importance Resampling for Policy Composition"
  - u: "one_token_away_from_collapse_the_fragility_of_instruction-tuned_helpfulness/"
    t: "One Token Away from Collapse: The Fragility of Instruction-Tuned Helpfulness"
  - u: "post-training_at_the_edge_of_detectability_a_game-theoretic_approach_to_fine-tun/"
    t: "Post-Training at the Edge of Detectability: A Game-Theoretic Approach to Fine-Tuning"
  - u: "post-training_leaves_behavioral_shadows_on_unrelated_decisions/"
    t: "Post-Training Leaves Behavioral Shadows on Unrelated Decisions"
  - u: "weak-to-strong_on-policy_distillation/"
    t: "Weak-to-Strong On-Policy Distillation"
item_total: 12
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚖️ 对齐 / RLHF

**🔬 ICLR2027** · **12** 篇论文解读

📌 **同领域跨会议浏览：** [🧠 NeurIPS2026 (62)](../../NeurIPS2026/llm_alignment/index.md) · [💬 EMNLP2026 (23)](../../EMNLP2026/llm_alignment/index.md) · [🎞️ ECCV2026 (6)](../../ECCV2026/llm_alignment/index.md) · [📷 CVPR2026 (12)](../../CVPR2026/llm_alignment/index.md) · [🔬 ICLR2026 (102)](../../ICLR2026/llm_alignment/index.md) · [💬 ACL2026 (38)](../../ACL2026/llm_alignment/index.md)

🔥 **高频主题：** 对齐/RLHF ×3 · LLM ×2 · 强化学习 ×2

**[Calibrating LLM Explanations to Human Decisions with Reinforcement Learning](calibrating_llm_explanations_to_human_decisions_with_reinforcement_learning.md)**

:   本文提出决策理论强化学习框架 HD-RL，先在真实人类决策数据上训练人类决策模拟器作为代理奖励模型，再通过 GRPO 直接优化大语言模型的解释生成策略以最大化人类下游决策准确率，在 AI 文本检测和政治演讲党派识别任务上分别将人类准确率提升至 63.8% 和 61.7%，较 RLHF、RLVR 等基线高出 8 至 13 个百分点。

**[Can You Trust Your Preference Models? Stackelberg Games for Alignment](can_you_trust_your_preference_models_stackelberg_games_for_alignment.md)**

:   本文将“主动挖掘偏好模型误判样本”建模为两个大模型之间的上下文零和 Stackelberg 博弈，提出具有线性末迭代收敛保证的 SMIDA 及其神经网络版本 Deep-SMIDA，在 UltraFeedback 留出集上将高分歧对抗三元组的产出率提升至参考策略的 2–11 倍。

**[CoCA: Criterion-Aware Credit Assignment for Rubric-Based Reinforcement Learning](coca_criterion-aware_credit_assignment_for_rubric-based_reinforcement_learning.md)**

:   针对开放域任务中基于评分细则（rubric）的强化学习将多维评判压缩为单一标量并均匀分配给所有 token 的问题，本文提出 CoCA 框架，先通过组内相对结果分解出带符号的细则级信用预算，再利用细则条件化的 next-token 分布偏移（JSD）将其定向分配到相关 token，在医学与科学 7 个基准上比标准方法平均提升 4.2%。

**[Dynamic Minimax Regret Optimization for Robust LLM Post-Training](dynamic_minimax_regret_optimization_for_robust_llm_post-training.md)**

:   本文针对多数据源 LLM 后训练中最差数据源随训练动态切换的问题，提出仅依赖当前 mini-batch 反馈的无回放算法 DUCB-OGD，在理论上证明了无折扣场景下的最优动态极小极大遗憾 $\tilde{O}(K^{1/4}T^{3/4})$，并在 SFT、DPO 与 GRPO 任务上以近乎零额外开销显著提升最差组准确率。

**[Efficient Best-of-N Policy Evaluation for Inference-Time Alignment](efficient_best-of-n_policy_evaluation_for_inference-time_alignment.md)**

:   本文提出仅依赖黑盒采样的 Best-of-N（BoN）双重稳健离线策略评估框架 BoN-DR 与带无害保证的采样预算选择规则，在不访问模型响应似然的情况下，实现了无偏、渐近高效的策略价值估计，并显著降低了奖励过度优化下的有害预算选择率。

**[HarnessRL: Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL](harnessrl_co-evolving_policies_with_a_just-in-time_training_harness_for_open-end.md)**

:   HarnessRL 将任务采样、采样引导和评分标准统一为一个与策略协同演化的训练时 harness，借助训练记忆做失效归因，并由即时批评家在冻结策略上实测更新效果后再接收，在自建五领域套件 Rubric-Mix-10k 上超越最强基线 2.8-3.1 分且将达到最佳 OOD 检查点的步数近乎减半。

**[Interactive Task Alignment as a POMDP](interactive_task_alignment_as_a_pomdp.md)**

:   本文将「在模糊需求下通过多轮对话确认用户真实任务」形式化为潜在任务空间上的 POMDP 评测与训练框架，揭示出当前主流 LLM 在购物、编程和专业工作场景下仅能恢复 22%–32% 的模糊意图（远低于人类的 48%），且 SFT/RL 后训练虽能大幅提升任务恢复率与置信度校准，仍显著落后于人类的交互沟通能力。

**[Metropolis-Hastings Dominates Importance Resampling for Policy Composition](metropolis-hastings_dominates_importance_resampling_for_policy_composition.md)**

:   针对大语言模型多目标对齐中解码时策略组合的局部采样偏差问题，本文证明在任意有限候选预算 $M$ 与任意凸 $f$-散度下，从局部提议初始化的独立 Metropolis-Hastings（MH）采样均严格或弱优于普通重要性重采样（SIR），并在可枚举问题及 Gemma-4-E2B-it 的 GSM8K、HH-RLHF 与 MATH 任务上验证了其分布逼近与共识目标优势。

**[One Token Away from Collapse: The Fragility of Instruction-Tuned Helpfulness](one_token_away_from_collapse_the_fragility_of_instruction-tuned_helpfulness.md)**

:   本文揭示了指令微调大语言模型在面对极其琐碎的词法或部署约束时会出现严重的「约束诱发回答坍塌」（完整度暴跌 14%–48%），并证明这并非能力缺失而是指令微调将任务能力与狭窄表层模板深度耦合所致的规划失败，同时指出当前主流独立 LLM-as-a-Judge 评测对此存在 6.7 倍的盲区。

**[Post-Training at the Edge of Detectability: A Game-Theoretic Approach to Fine-Tuning](post-training_at_the_edge_of_detectability_a_game-theoretic_approach_to_fine-tun.md)**

:   本文将大语言模型的 KL 正则化强化学习微调建模为智能体与审计者之间的序贯检测博弈，证明其纳什均衡内生地确定了最优正则化系数 $\beta^\star$，并提出仅需 $O(\log(1/\epsilon))$ 次 RL 调用的随机二分算法，在持续学习与模型 API 审计任务中均展现出优异的权衡与检测效率。

**[Post-Training Leaves Behavioral Shadows on Unrelated Decisions](post-training_leaves_behavioral_shadows_on_unrelated_decisions.md)**

:   本文发现大语言模型的后训练更新会在与目标任务完全无关的普通选词决策上留下“行为阴影”，并提出主动无任务蒸馏（ATD），仅通过公开基座筛选出的近边界提示词与教师模型的单个贪婪词输出，即可在无需目标任务数据、logits 或参数的情况下将代码、科学问答与常识推理等能力迁移给同源学生模型（HumanEval+ 较精确对照提升 5.34 pp）。

**[Weak-to-Strong On-Policy Distillation](weak-to-strong_on-policy_distillation.md)**

:   本文提出弱到强在策略蒸馏框架 W2S-OPD，通过在 logit 空间提取一对弱模型的能力差方向并叠加到强学生自身的基座模型上合成代理教师，使强学生仅凭更弱、更廉价的模型监督即可超越直接蒸馏甚至超越领域教师本身。
