---
title: >-
  NeurIPS2026 强化学习论文汇总 · 35篇论文解读
description: >-
  35篇NeurIPS2026的强化学习方向论文解读，涵盖强化学习、推理、Agent、布局/合成等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "强化学习"
  - "论文解读"
  - "论文笔记"
  - "推理"
  - "Agent"
  - "布局/合成"
item_list:
  - u: "self-distilled_rlvr/"
    t: "Self-Distilled RLVR"
  - u: "g_zero_self_play_for_open_ended_generation_from_zero_data/"
    t: "G-Zero: Self-Play for Open-Ended Generation from Zero Data"
  - u: "skillrl_evolving_agents_via_recursive_skill-augmented_reinforcement_learning/"
    t: "SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning"
  - u: "jointly_reinforcing_diversity_and_quality_in_language_model_generations/"
    t: "Jointly Reinforcing Diversity and Quality in Language Model Generations"
  - u: "stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr/"
    t: "Stabilizing Knowledge, Promoting Reasoning: Dual-Token Constraints for RLVR"
  - u: "stable-worldmodel_a_platform_for_reproducible_world_modeling_research_and_evalua/"
    t: "Stable-WorldModel: A Platform for Reproducible World Modeling Research and Evaluation"
  - u: "predictive_but_not_plannable_rc-aux_for_latent_world_models/"
    t: "Predictive but Not Plannable: RC-aux for Latent World Models"
  - u: "heterogeneous_agent_collaborative_reinforcement_learning/"
    t: "Heterogeneous Agent Collaborative Reinforcement Learning"
  - u: "the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo/"
    t: "The Reasoning Boundary Paradox: How Reinforcement Learning Constrains Language Models"
  - u: "tool_verification_for_test-time_reinforcement_learning/"
    t: "Tool Verification for Test-Time Reinforcement Learning"
  - u: "not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr/"
    t: "Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR"
  - u: "test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning/"
    t: "Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning"
  - u: "reinforcement_learning_from_rich_feedback_with_distributional_dagger/"
    t: "Reinforcement Learning from Rich Feedback with Distributional DAgger"
  - u: "preference_conditioned_multi-objective_reinforcement_learning_decomposed_diversi/"
    t: "Preference Conditioned Multi-Objective Reinforcement Learning: Decomposed, Diversity-Driven Policy Optimization"
  - u: "stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok/"
    t: "STAPO: Stabilizing Reinforcement Learning for LLMs by Silencing Rare Spurious Tokens"
  - u: "drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker/"
    t: "DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation"
  - u: "how_does_rl_post-training_induce_skill_composition_a_case_study_on_countdown/"
    t: "How Does RL Post-training Induce Skill Composition? A Case Study on Countdown"
  - u: "noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards/"
    t: "Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards"
  - u: "self-improving_world_modelling_with_latent_actions/"
    t: "Self-Improving World Modelling with Latent Actions"
  - u: "trust_region_q_adjoint_matching/"
    t: "Trust Region Q Adjoint Matching"
  - u: "conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms/"
    t: "Conformal Selective Acting: Anytime-Valid Risk Control for RLVR-Trained LLMs"
  - u: "focal_reward_balanced_reinforcement_learning_under_rubric_based_rewards/"
    t: "Focal Reward: Balanced Reinforcement Learning under Rubric-Based Rewards"
  - u: "instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar/"
    t: "Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards"
  - u: "echo_2_a_large_scale_distributed_rollout_framework_for_cost_efficient_reinforcem/"
    t: "ECHO-2: A Large-Scale Distributed Rollout Framework for Cost-Efficient Reinforcement Learning"
  - u: "evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms/"
    t: "Evolutionary System Prompt Learning for Reinforcement Learning in LLMs"
  - u: "learning_large-scale_competitive_team_behaviors_with_mean-field_interactions/"
    t: "Learning Large-Scale Competitive Team Behaviors with Mean-Field Interactions"
  - u: "learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s/"
    t: "Learning to Explore with Parameter-Space Noise: A Deep Dive into Parameter-Space Noise for Reinforcement Learning with Verifiable Rewards"
  - u: "absolute_state-wise_constrained_policy_optimization_high-probability_state-wise_/"
    t: "Absolute State-wise Constrained Policy Optimization: High-Probability State-wise Constraints Satisfaction"
  - u: "aligning_flow_map_policies_with_optimal_q-guidance/"
    t: "Aligning Flow Map Policies with Optimal $Q$-Guidance"
  - u: "flow_matching_for_offline_reinforcement_learning_with_discrete_actions/"
    t: "Flow Matching for Offline Reinforcement Learning with Discrete Actions"
item_total: 35
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎮 强化学习

**🧠 NeurIPS2026** · **35** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (47)](../../ICLR2027/reinforcement_learning/index.md) · [🤖 AAAI2027 (10)](../../AAAI2027/reinforcement_learning/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/reinforcement_learning/index.md) · [🎞️ ECCV2026 (1)](../../ECCV2026/reinforcement_learning/index.md) · [📷 CVPR2026 (25)](../../CVPR2026/reinforcement_learning/index.md) · [🔬 ICLR2026 (400)](../../ICLR2026/reinforcement_learning/index.md)

🔥 **高频主题：** 强化学习 ×18 · 推理 ×2

**[Self-Distilled RLVR](self-distilled_rlvr.md)**

:   RLSD 保留 GRPO 的组相对优势符号，用参考答案条件下的自蒸馏信号调整各 token 的优势幅度，在五项多模态推理评测中比 GRPO 平均高 2.32 个百分点。

**[G-Zero: Self-Play for Open-Ended Generation from Zero Data](g_zero_self_play_for_open_ended_generation_from_zero_data.md)**

:   G-Zero 用提示对原答案似然的影响来训练提议者，再用有提示和无提示的回答构造偏好对，让生成者练习独立作答；在两个已有预训练模型上，两轮后的七项评测均值均有提升。

**[SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning](skillrl_evolving_agents_via_recursive_skill-augmented_reinforcement_learning.md)**

:   SkillRL 提出了一种技能增强强化学习框架，将智能体交互轨迹差异化提炼为分层技能库，并在 GRPO 强化学习过程中根据验证集失败模式实现技能与策略的递归共进化，在 ALFWorld 和 WebShop 等复杂任务上大幅超越现有记忆与强化学习基线。

**[Jointly Reinforcing Diversity and Quality in Language Model Generations](jointly_reinforcing_diversity_and_quality_in_language_model_generations.md)**

:   针对大语言模型在 RL 后训练阶段容易出现输出分布锐化与多样性崩塌的问题，本文提出 Darling 框架，利用语义划分分类器衡量轨迹级语义多样性并与质量奖励相乘，在非验证性生成与可验证数学推理任务中同时实现了质量与多样性的显著提升。

**[Stabilizing Knowledge, Promoting Reasoning: Dual-Token Constraints for RLVR](stabilizing_knowledge_promoting_reasoning_dual-token_constraints_for_rlvr.md)**

:   针对传统强化学习可验证奖励（RLVR）对所有 token 施加均一约束以及现有过滤策略破坏自回归序列依赖的问题，本文提出了熵感知双锚点框架 Archer，在保留端到端联合优化的同时，通过响应级分位数自适应调控近端裁剪区间与全局参考策略 KL 惩罚，实现了推理探索强化与基础事实知识稳定的统一。

**[Stable-WorldModel: A Platform for Reproducible World Modeling Research and Evaluation](stable-worldmodel_a_platform_for_reproducible_world_modeling_research_and_evalua.md)**

:   针对世界模型研究中代码碎片化、多模态视频数据 I/O 瓶颈以及缺乏标准化泛化评测基准的核心痛点，本文构建了集成了基于 Lance 的高吞吐数据层、可插拔规划求解器与系统级可控扰动评测体系的开源可复现平台 stable-worldmodel。

**[Predictive but Not Plannable: RC-aux for Latent World Models](predictive_but_not_plannable_rc-aux_for_latent_world_models.md)**

:   针对无重建隐空间世界模型在短时预测精确但长程规划易走“几何近但动作预算不可达”虚假捷径的问题，提出轻量辅助目标 RC-aux，通过多步开环预测校准时间误差复合，并结合时间困难负样本学习预算条件可达性判定器，在保持骨干参数量仅增加 3.74% 的前提下显著提升基于像素的目标条件规划成功率。

**[Heterogeneous Agent Collaborative Reinforcement Learning](heterogeneous_agent_collaborative_reinforcement_learning.md)**

:   本文提出异构智能体协同强化学习问题（HACRL）及 HACPO 算法，通过智能体能力感知优势基准、能力差异调制系数、指数重要性采样与逐步截断四大机制，在保证单模型独立推理的前提下实现异构模型训练期跨模型 rollout 高效复用与双向互补学习。

**[The Reasoning Boundary Paradox: How Reinforcement Learning Constrains Language Models](the_reasoning_boundary_paradox_how_reinforcement_learning_constrains_language_mo.md)**

:   本文揭示了可验证奖励强化学习（RLVR）在提升大语言模型单次推理准确率（Pass@1）的同时，会因同策略采样与参数共享引发负干扰及赢家通吃效应，导致采样覆盖率（Pass@k）退化并收缩推理边界，进而提出了聚焦低先验成功率样本与前向KL正则的数据筛选算法 SELF。

**[Tool Verification for Test-Time Reinforcement Learning](tool_verification_for_test-time_reinforcement_learning.md)**

:   针对测试时强化学习（TTRL）中多数投票容易因系统性错误而陷入假流行模式崩溃的问题，T3RL 引入外挂验证器与沙箱代码执行器对采样轨迹进行确定性验证，并采用验证加权多数投票生成可靠伪标签，以极低训练开销大幅提升大推理模型在复杂数学与逻辑推理上的泛化能力。

**[Not Every Rubric Teaches Equally: Policy-Aware Rubric Rewards for RLVR](not_every_rubric_teaches_equally_policy_aware_rubric_rewards_for_rlvr.md)**

:   本文针对可验证奖励强化学习（RLVR）中静态评分量规（Rubric）混淆最终评价重要度与当前训练信号可用性的痛点，提出了策略感知量规奖励框架 POW3R，利用采样 rollout 的方差区分度自适应重分配类别内部权重，显著提升了策略平均奖励、严格全满足率与训练收敛速度。

**[Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning](test-time_gradient_guidance_of_flow_policies_in_reinforcement_learning.md)**

:   提出了 Q-Guided Flow (QGF) 算法，通过单步欧拉积分解耦去噪动作并截断雅可比矩阵，以低方差 Critic 梯度在测试时引导流匹配策略生成高价值动作，彻底规避训练期 Actor-Critic 联合优化与时间反向传播的不稳定性。

**[Reinforcement Learning from Rich Feedback with Distributional DAgger](reinforcement_learning_from_rich_feedback_with_distributional_dagger.md)**

:   针对传统 RLVR 标量奖励信用分配缺失以及已有自蒸馏目标（逆向 KL、JS 散度）缺乏单调提升保证的缺陷，本文提出分布级 DAgger 变体 DistIL，利用前向交叉熵与全局序列级未来信用分配，实现了理论单调策略提升、次线性遗憾界与显著的 Pass@N 收益。

**[Preference Conditioned Multi-Objective Reinforcement Learning: Decomposed, Diversity-Driven Policy Optimization](preference_conditioned_multi-objective_reinforcement_learning_decomposed_diversi.md)**

:   D3PO 针对偏好条件化多目标强化学习中早期标量化导致的破坏性优势抵消与表征模式坍塌两大顽疾，提出先对各目标优势独立进行 PPO 截断再应用偏好权重的晚期加权机制，并引入与偏好距离成比例的尺度化多样性正则项，以单一网络在多项高维连续控制任务上大幅刷新超体积与期望效用指标。

**[STAPO: Stabilizing Reinforcement Learning for LLMs by Silencing Rare Spurious Tokens](stapo_stabilizing_reinforcement_learning_for_llms_by_silencing_rare_spurious_tok.md)**

:   针对大语言模型强化学习推理训练后期的熵失控与性能崩塌，STAPO 揭示了约 0.01% 的罕见非因果“伪标记”（spurious tokens）凭借全序列奖励放大梯度的根本原因，提出静默伪标记（S2T）机制自适应屏蔽低概率低熵标记更新，在 Qwen 1.7B 到 14B 模型上实现优异的熵稳定性并显著提升数学推理准确率。

**[DRTriton: Large-Scale Synthetic Data Driven Reinforcement Learning for Triton Kernel Generation](drtriton_large_scale_synthetic_data_driven_reinforcement_learning_for_triton_ker.md)**

:   DRTriton 通过 CSP-DAG 算法大规模合成满足张量形状约束的 PyTorch 计算图，结合解耦正确性与加速比奖励的课程强化学习（DRPO）与测试期算子融合搜索，使 7B 语言模型在 KernelBench Level 2 任务上取得 92% 的算子加速率。

**[How Does RL Post-training Induce Skill Composition? A Case Study on Countdown](how_does_rl_post-training_induce_skill_composition_a_case_study_on_countdown.md)**

:   本文通过将倒计时任务建模为规范二叉表达式树，解耦了强化学习中的长度泛化与组合泛化，揭示出组合结构（浅层平衡树显著易于深层右偏树）是决定学习难度的核心瓶颈，并证实该前瞻瓶颈同样支配着形式化定理证明中的证明结构偏好。

**[Noisy Data is Destructive to Reinforcement Learning with Verifiable Rewards](noisy_data_is_destructive_to_reinforcement_learning_with_verifiable_rewards.md)**

:   针对近期学术界认为可验证奖励强化学习（RLVR）对标注噪声具有强鲁棒性的结论，本文通过严谨的多阶段数据重验证流水线指出前序研究所用“100% 噪声数据”存在严重的真实正确标签污染（污染率达 16.4%）；在剔除污染构建真正无污染的噪声数据集后，系统实证表明噪声数据对 RLVR 具有破坏性影响，现有算法改进无法弥补真实噪声带来的性能崩塌，且真实世界标注错误会导致 5–12% 的严重性能损失。

**[Self-Improving World Modelling with Latent Actions](self-improving_world_modelling_with_latent_actions.md)**

:   提出自进化世界模型框架 SWIRL，将动作视为潜变量，通过前向世界模型与逆动力学模型在 GRPO 下交替充当策略与奖励进行对偶强化学习，仅凭无动作标注的状态转移序列即可实现世界动力学预测能力的自主提升。

**[Trust Region Q Adjoint Matching](trust_region_q_adjoint_matching.md)**

:   针对流匹配策略在离线强化学习微调中由 Critic 误差放大引发的崩溃问题，本文提出了信赖域 Q 伴随匹配（TRQAM），通过在随机最优控制采样过程中内化自适应参数 $\lambda$ 并执行对偶投影下降，实现了对路径空间 KL 散度的精确控制与高稳定性策略改进。

**[Conformal Selective Acting: Anytime-Valid Risk Control for RLVR-Trained LLMs](conformal_selective_acting_anytime-valid_risk_control_for_rlvr-trained_llms.md)**

:   针对基于可验证奖励强化学习（RLVR）微调的专业大模型在本地监管场景下的在线部署，提出构建于 Bonferroni 候选阈值网格上的 Ville 型检验超鞅 e-process 包装器 CSA，在自适应且分布非平稳的流上实现无须可交换性的任意时刻路径级选择性风险控制与最优认证速率。

**[Focal Reward: Balanced Reinforcement Learning under Rubric-Based Rewards](focal_reward_balanced_reinforcement_learning_under_rubric_based_rewards.md)**

:   针对开放域生成中基于细则的强化学习（Rubric-based RL）因静态标量化权值导致的奖励极化与维度不平衡瓶颈，本文提出 Focal Reward，利用逆奖励投影机制动态估计前沿样本各维度的饱和度，将优化重点自适应转移至高提升潜力的未饱和准则，在三大模型规模与六大评测基准上均超越现有静态聚合基线。

**[Instructing LLMs to Negotiate using Reinforcement Learning with Verifiable Rewards](instructing_llms_to_negotiate_using_reinforcement_learning_with_verifiable_rewar.md)**

:   本文提出面向双边谈判博弈的可验证奖励强化学习（RLVR）框架，通过客观经济剩余与严格预算约束驱动 GRPO 训练，使 30B 买家模型展现出从低价锚定到多轮说服的四阶段战略演化，大幅超越 10 倍以上参数的顶尖推理模型。

**[ECHO-2: A Large-Scale Distributed Rollout Framework for Cost-Efficient Reinforcement Learning](echo_2_a_large_scale_distributed_rollout_framework_for_cost_efficient_reinforcem.md)**

:   ECHO-2 通过解耦中心化策略训练与广域网异构分布式推理计算池，结合有界滞后执行模型、重叠容量闭式配置规则以及分块对等中继广播流水线，在保障大模型 RL 训练质量与稳定性的同时大幅降低计算成本。

**[Evolutionary System Prompt Learning for Reinforcement Learning in LLMs](evolutionary_system_prompt_learning_for_reinforcement_learning_in_llms.md)**

:   提出了进化系统提示词学习（E-SPL），将大语言模型权重强化学习与基于自省的系统提示词群体进化在单训练循环内解耦协同，显著提升推理泛化与样本效率。

**[Learning Large-Scale Competitive Team Behaviors with Mean-Field Interactions](learning_large-scale_competitive_team_behaviors_with_mean-field_interactions.md)**

:   针对成百上千智能体的大规模团队对抗维度爆炸难题，本文建立了零和平均场团队博弈理论，提出基于极小信息 Critic 与共享 Actor 的 MF-MAPPO 算法，并在部分可观测下设计了兼具理论收敛保证与鲁棒性的动态投影共识估计机制。

**[Learning to Explore with Parameter-Space Noise: A Deep Dive into Parameter-Space Noise for Reinforcement Learning with Verifiable Rewards](learning_to_explore_with_parameter_space_noise_a_deep_dive_into_parameter_s.md)**

:   针对基于可验证奖励的强化学习（RLVR）在长程推理中存在的探索天花板与策略坍缩问题，本文提出在采样阶段对策略参数（特别是 Transformer 的 MLP 层）施加参数空间噪声（PSN），结合截断重要性采样（TIS）矫正分布漂移，并构建基于语义多样性与自确定度的轻量实时自适应噪声调度器，在不破坏全局思维链逻辑一致性的前提下显著拓宽了推理模型的探索能力边界。

**[Absolute State-wise Constrained Policy Optimization: High-Probability State-wise Constraints Satisfaction](absolute_state-wise_constrained_policy_optimization_high-probability_state-wise_.md)**

:   针对传统安全强化学习仅约束期望成本无法排除长尾违规风险的难题，本文提出绝对状态级约束策略优化（ASCPO），首次在无已知系统动力学假设的模型无关设定下，通过推导轨迹最大状态成本期望与方差的紧致代数上界，实现了高概率保证的状态级安全约束满足。

**[Aligning Flow Map Policies with Optimal $Q$-Guidance](aligning_flow_map_policies_with_optimal_q-guidance.md)**

:   本文提出流映射策略（Flow Map Policies）与基于一阶泰勒展开推导的闭式最优 $Q$ 引导目标 FMQ，结合基于信噪比重加噪与集束搜索的推断期算法 QGBS，在无需昂贵 ODE 积分与复杂蒸馏的前提下实现了高效单步动作生成与卓越的在线自适应性能。

**[Flow Matching for Offline Reinforcement Learning with Discrete Actions](flow_matching_for_offline_reinforcement_learning_with_discrete_actions.md)**

:   本文提出了面向离散动作空间的生成式离线强化学习框架 QDFM，利用连续时间马尔可夫链构建跳至终点率场并结合 Q 加权流匹配目标，无需辅助分类器即可在理论上严格恢复 KL 正则化最优策略。

**[Flow Matching Policy Optimization with Mirror Descent and Entropy Constraints](flow_matching_policy_optimization_with_mirror_descent_and_entropy_constraints.md)**

:   针对连续控制中扩散策略训练梯度不稳定与策略熵难解的瓶颈，提出结合镜像下降与无偏动作空间熵约束的流匹配策略优化框架（FMER），在稀疏奖励 FrankaKitchen 与连续控制 MuJoCo 上实现高效的免仿真策略训练。

**[Information Templates: A New Paradigm for Intelligent Active Feature Acquisition](information_templates_a_new_paradigm_for_intelligent_active_feature_acquisition.md)**

:   本文针对主动特征获取（AFA）面临的组合爆炸与训练困难痛点，提出基于信息模板的非贪心框架 TAFA，通过遗传变异贪心搜索与 Gumbel-Softmax 连续松弛联合构建紧凑特征模板库，并将其蒸馏为显式规则的步进决策树，在大幅降低推理延迟的同时取得优于 RL 与贪心基线的信息获取效用。

**[LiSA: Lifelong Safety Adaptation via Conservative Policy Induction](lisa_lifelong_safety_adaptation_via_conservative_policy_induction.md)**

:   针对AI智能体在真实部署环境中面临的上下文隐私与安全规范长尾风险，LiSA提出一种基于结构化记忆的保守策略归纳框架，通过泛化策略抽象、冲突感知局部细化及Beta后验置信度门控，无需重新微调基座模型即可从稀疏且带噪的用户反馈中持续进化安全护栏。

**[Verifying Neural Networks with Reinforcement Learning](verifying_neural_networks_with_reinforcement_learning.md)**

:   Rsb 用图结构观测与 actor-critic 学习重加权 Fsb 的神经元分支分数，在不替代验证逻辑的前提下，将 600 个困难测试实例中的求解数量从 148 提高到 165，但奖励定义、特征掩码和部分统计存在原文不一致，需与性能收益分开理解。

**[Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor’s Internal States](your_language_model_is_its_own_critic_reinforcement_learning_with_value_estimati.md)**

:   针对多领域强化学习中 GRPO 依赖同 prompt 组采样损害批次多样性、以及 PPO 引入独立 Critic 模型计算开销翻倍的问题，本文提出 POISE 算法，直接从 Actor 前向传播的内部隐状态与 token 熵训练轻量线性探针预测基线值，并通过独立的跨轨迹（cross-rollout）构建消除策略梯度偏差，在仅需单 prompt 采样 2 条轨迹的极低预算下实现了更低的梯度方差与更优的跨领域推理表现。
