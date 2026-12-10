---
title: >-
  AAAI2027 强化学习论文汇总 · 10篇论文解读
description: >-
  10篇AAAI2027的强化学习方向论文解读，涵盖强化学习、联邦学习、扩散模型、图像恢复、多模态、导航等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "强化学习"
  - "论文解读"
  - "论文笔记"
  - "联邦学习"
  - "扩散模型"
  - "图像恢复"
  - "多模态"
  - "导航"
item_list:
  - u: "a_minimax_theory_for_strictly_feasible_reinforcement_learning_in_factored_cmdps/"
    t: "A Minimax Theory for Strictly Feasible Reinforcement Learning in Factored CMDPs"
  - u: "a_structural_theory_of_actor-critic_decoupling_in_federated_offline_reinforcemen/"
    t: "A Structural Theory of Actor-Critic Decoupling in Federated Offline Reinforcement Learning"
  - u: "chord_rollout-free_off-policy_replay_of_the_denoising_chain_for_sample-efficient/"
    t: "CHORD: Rollout-Free Off-Policy Replay of the Denoising Chain for Sample-Efficient Diffusion-Policy Reinforcement Learning"
  - u: "closing_the_replay-policy_loop_adaptive_replay_curriculum_and_future-guided_poli/"
    t: "Closing the Replay-Policy Loop: Adaptive Replay Curriculum and Future-Guided Policy Optimization for Online Goal-Conditioned Reinforcement Learning"
  - u: "effective_participation_under_local_privacy_in_federated_offline_reinforcement_l/"
    t: "Effective Participation under Local Privacy in Federated Offline Reinforcement Learning"
  - u: "grassmannmp_grassmann_manifold_learning_for_multi-follower_stackelberg_games/"
    t: "GrassmannMP: Grassmann Manifold Learning for Multi-follower Stackelberg Games"
  - u: "heterogeneous_co-evolution_learning_for_tool-efficient_search_agents_with_zero_l/"
    t: "Heterogeneous Co-Evolution Learning for Tool-Efficient Search Agents with Zero Labels"
  - u: "learning_what_to_activate_combinatorial_capability_allocation_for_long-horizon_m/"
    t: "Learning What to Activate: Combinatorial Capability Allocation for Long-Horizon Multimodal Agents"
  - u: "similarity_is_not_recurrence_self-normalized_occupancy_routing_for_continual_off/"
    t: "Similarity Is Not Recurrence: Self-Normalized Occupancy Routing for Continual Offline Navigation"
  - u: "zero-shot_control_from_latent_world_models_via_compiled_transition_memory/"
    t: "Zero-Shot Control from Latent World Models via Compiled Transition Memory"
item_total: 10
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎮 强化学习

**🤖 AAAI2027** · **10** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (1)](../../ECCV2026/reinforcement_learning/index.md) · [📷 CVPR2026 (25)](../../CVPR2026/reinforcement_learning/index.md) · [🔬 ICLR2026 (400)](../../ICLR2026/reinforcement_learning/index.md) · [💬 ACL2026 (46)](../../ACL2026/reinforcement_learning/index.md) · [🧪 ICML2026 (110)](../../ICML2026/reinforcement_learning/index.md) · [🤖 AAAI2026 (58)](../../AAAI2026/reinforcement_learning/index.md)

🔥 **高频主题：** 强化学习 ×5 · 联邦学习 ×2

**[A Minimax Theory for Strictly Feasible Reinforcement Learning in Factored CMDPs](a_minimax_theory_for_strictly_feasible_reinforcement_learning_in_factored_cmdps.md)**

:   SCTL 沿基策略的闭环依赖寻找成本相关的转移行，只把这些行采到对 Slater 裕量敏感的精度，再求解收紧后的经验规划问题；上下界共同刻画了这种样本分配的最坏情形收益。

**[A Structural Theory of Actor-Critic Decoupling in Federated Offline Reinforcement Learning](a_structural_theory_of_actor-critic_decoupling_in_federated_offline_reinforcemen.md)**

:   这篇论文用单轮更新误差刻画联邦离线强化学习中 actor 和 critic 对同一客户端的不同需求，证明最优共享权重也可能付出无界的相对风险代价，并用重复通信记录和普通本地 SGD 的轨迹统计验证两条分模块赋权路线。

**[CHORD: Rollout-Free Off-Policy Replay of the Denoising Chain for Sample-Efficient Diffusion-Policy Reinforcement Learning](chord_rollout-free_off-policy_replay_of_the_denoising_chain_for_sample-efficient.md)**

:   CHORD 把近期完整去噪链用于离策略微调，以当前价值基线和 KL 早停控制陈旧数据的影响，在不增加环境交互的条件下将低采样预算 TRANSPORT 的平均成功率从 0.047 提升至 0.523。

**[Closing the Replay-Policy Loop: Adaptive Replay Curriculum and Future-Guided Policy Optimization for Online Goal-Conditioned Reinforcement Learning](closing_the_replay-policy_loop_adaptive_replay_curriculum_and_future-guided_poli.md)**

:   ARCPO 用近期训练成功率调整回放课程，并让对比式未来目标监督与奖励驱动的时序差分（TD）估值共享表征，在 PointMaze-Medium 上将最终成功率从最强基线的 0.54 提高到 0.96。

**[Effective Participation under Local Privacy in Federated Offline Reinforcement Learning](effective_participation_under_local_privacy_in_federated_offline_reinforcement_l.md)**

:   本文把联邦离线强化学习中的有效参与度定义为最优策略所需的特征覆盖相对于累积本地噪声的强度，并在平衡双特征族上给出匹配的隐私误差上下界，说明客户端越多不一定越有用。

**[GrassmannMP: Grassmann Manifold Learning for Multi-follower Stackelberg Games](grassmannmp_grassmann_manifold_learning_for_multi-follower_stackelberg_games.md)**

:   GrassmannMP 把同轮多名跟随者的响应编码成一个子空间投影，用线性老虎机在线选择领导者动作，在精确查询与奖励可实现性等条件下给出高概率遗憾上界，并在两项模拟中取得最低的遗憾 AUC。

**[Heterogeneous Co-Evolution Learning for Tool-Efficient Search Agents with Zero Labels](heterogeneous_co-evolution_learning_for_tool-efficient_search_agents_with_zero_l.md)**

:   ZEST-Search 用无标注问题在线生成有文本证据的训练题，让出题器和求解器分别学习出什么题、何时搜索；在七项问答基准上，各配置的宏平均精确匹配率均高于其对应初始检查点，多数配置的平均查询数也更低。

**[Learning What to Activate: Combinatorial Capability Allocation for Long-Horizon Multimodal Agents](learning_what_to_activate_combinatorial_capability_allocation_for_long-horizon_m.md)**

:   CoCA 从稀疏的条件偏好中学习分阶段激活能力的策略，在学生实际访问的状态和部分子集上蒸馏，并用整条轨迹的回报改进策略；论文报告它在四项基准上同时提高任务得分、降低归一化推理成本。

**[Similarity Is Not Recurrence: Self-Normalized Occupancy Routing for Continual Offline Navigation](similarity_is_not_recurrence_self-normalized_occupancy_routing_for_continual_off.md)**

:   OccRoute 用演示轨迹的空间占用及其批内波动决定复用还是新建策略副本，在三条全批次模拟导航流上精确恢复全部 9 次迷宫分区，但去掉重现批次的轨迹重叠后，结果取决于覆盖和阈值。

**[Zero-Shot Control from Latent World Models via Compiled Transition Memory](zero-shot_control_from_latent_world_models_via_compiled_transition_memory.md)**

:   JEPA-CTS 将无奖励轨迹编译成共享的经验 MDP，换奖励时只在图上重求策略；在四个像素控制模拟域与四种冻结骨干的同轨迹评测中，16 组对照均优于匹配的交叉熵方法（CEM）规划器。
