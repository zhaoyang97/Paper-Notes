---
title: >-
  NeurIPS2026 LLMReasoning论文汇总 · 34篇论文解读
description: >-
  34篇NeurIPS2026的 LLM Reasoning 方向论文解读，涵盖推理、LLM、强化学习、对齐/RLHF、对抗鲁棒、医学影像等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "NeurIPS2026"
  - "LLM Reasoning"
  - "论文解读"
  - "论文笔记"
  - "推理"
  - "LLM"
  - "强化学习"
  - "对齐/RLHF"
  - "对抗鲁棒"
  - "医学影像"
item_list:
  - u: "nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea/"
    t: "Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models"
  - u: "a_mechanistic_analysis_of_looped_reasoning_language_models/"
    t: "A Mechanistic Analysis of Looped Reasoning Language Models"
  - u: "world_action_verifier_self_improving_world_models_via_forward_inverse_asymmetry/"
    t: "World Action Verifier: Self-Improving World Models via Forward-Inverse Asymmetry"
  - u: "formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math/"
    t: "Formal Conjectures: An Open and Evolving Benchmark for Verified Discovery in Mathematics"
  - u: "anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information/"
    t: "Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information"
  - u: "are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar/"
    t: "Are Your Reasoning Models Reasoning or Guessing? A Mechanistic Analysis of Hierarchical Reasoning Models"
  - u: "depth_recurrent_attention_mixtures_giving_latent_reasoning_the_attention_it_dese/"
    t: "Depth-Recurrent Attention Mixtures: Giving Latent Reasoning the Attention it Deserves"
  - u: "ares_adaptive_reasoning_effort_selection_for_efficient_llm_agents/"
    t: "Ares: Adaptive Reasoning Effort Selection for Efficient LLM Agents"
  - u: "tales_text_adventure_learning_environment_suite/"
    t: "TALES: Text Adventure Learning Environment Suite"
  - u: "thinksafe_self_generated_safety_alignment_for_reasoning_models/"
    t: "ThinkSafe: Self-Generated Safety Alignment for Reasoning Models"
  - u: "do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason/"
    t: "Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks"
  - u: "ttcs_test-time_curriculum_synthesis_for_self-evolving/"
    t: "TTCS: Test-Time Curriculum Synthesis for Self-Evolving"
  - u: "ttcs_test_time_curriculum_synthesis_for_self_evolving/"
    t: "TTCS: Test-Time Curriculum Synthesis for Self-Evolving"
  - u: "llms_improving_llms_agentic_discovery_for_test_time_scaling/"
    t: "LLMs Improving LLMs: Agentic Discovery for Test-Time Scaling"
  - u: "listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l/"
    t: "Listwise Policy Optimization: Group-based RLVR as Target-Projection on the LLM Response Simplex"
  - u: "probing_the_trajectories_of_reasoning_traces_in_large_language_models/"
    t: "Probing the Trajectories of Reasoning Traces in Large Language Models"
  - u: "discoloop_looping_discrete_embeddings_and_continuous_hidden_states_for_multi_hop/"
    t: "DiscoLoop: Looping Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning"
  - u: "sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning/"
    t: "SFT-then-RL Outperforms Mixed-Policy Methods for LLM Reasoning"
  - u: "learning_robust_reasoning_through_guided_adversarial_self_play/"
    t: "Learning Robust Reasoning through Guided Adversarial Self-Play"
  - u: "rest_rl_reinforcing_llm_reasoning_through_unified_self_training_and_value_guided/"
    t: "ReST-RL: Reinforcing LLM Reasoning through Unified Self-Training and Value-Guided Search"
  - u: "the_era_of_agentic_organization_learning_to_organize_with_language_models/"
    t: "The Era of Agentic Organization: Learning to Organize with Language Models"
  - u: "credit_assignment_with_resets_in_language_model_reasoning/"
    t: "Credit Assignment with Resets in Language Model Reasoning"
  - u: "stabilizing_extrapolation_in_looped_transformers_via_learned_stochastic/"
    t: "Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping"
  - u: "boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo/"
    t: "Boosting Inference with Guided Reasoning: Stochastic Exploration for Recursive Models"
  - u: "outcome-based_rl_provably_leads_transformers_to_reason_but_only_with_the_right_d/"
    t: "Outcome-Based RL Provably Leads Transformers to Reason, but Only With the Right Data"
  - u: "when_reasoning_meets_its_laws/"
    t: "When Reasoning Meets Its Laws"
  - u: "power_distribution_bridges_sampling_self-reward_rl_and_self-distillation/"
    t: "Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation"
  - u: "test_time_compute_games/"
    t: "Test-Time Compute Games"
  - u: "cite_anytime_valid_statistical_inference_in_llm_self_consistency/"
    t: "CITE: Anytime-Valid Statistical Inference in LLM Self-Consistency"
  - u: "ecg_reasoning_benchmark_a_benchmark_for_evaluating_clinical_reasoning_capabiliti/"
    t: "ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation"
item_total: 34
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 💡 LLM Reasoning

**🧠 NeurIPS2026** · **34** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (20)](../../ICLR2027/llm_reasoning/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/llm_reasoning/index.md) · [💬 EMNLP2026 (85)](../../EMNLP2026/llm_reasoning/index.md) · [📷 CVPR2026 (16)](../../CVPR2026/llm_reasoning/index.md) · [🔬 ICLR2026 (241)](../../ICLR2026/llm_reasoning/index.md) · [💬 ACL2026 (88)](../../ACL2026/llm_reasoning/index.md)

🔥 **高频主题：** 推理 ×21 · LLM ×6

**[Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models](nemotron_cascade_scaling_cascaded_reinforcement_learning_for_general_purpose_rea.md)**

:   Nemotron-Cascade 按领域串联偏好对齐、指令遵循、数学、竞赛编程和软件工程强化学习，训练出可切换思考模式的 8B 模型和专属思考的 14B 模型；后者在 LiveCodeBench v5、v6 和 Pro 上超过了监督微调阶段的教师模型 DeepSeek-R1-0528。

**[A Mechanistic Analysis of Looped Reasoning Language Models](a_mechanistic_analysis_of_looped_reasoning_language_models.md)**

:   通过对循环推理语言模型隐状态与注意力模式的机械可解释性分析，本文揭示出循环块内的各层在循环展开中收敛于互不相同的循环不动点，形成稳定的隐空间循环轨迹，并在深度上周期性复现传统前馈 Transformer 的推理阶段（Stages of Inference）。

**[World Action Verifier: Self-Improving World Models via Forward-Inverse Asymmetry](world_action_verifier_self_improving_world_models_via_forward_inverse_asymmetry.md)**

:   针对世界模型在稀缺带动作数据下泛化差与动作执行幻觉问题，本文提出基于前向-逆向不对称性的世界动作验证器（WAV），通过海量无动作视频子目标生成与稀疏逆向动力学闭环，实现无需昂贵人工交互的高效自我改进。

**[Formal Conjectures: An Open and Evolving Benchmark for Verified Discovery in Mathematics](formal_conjectures_an_open_and_evolving_benchmark_for_verified_discovery_in_math.md)**

:   本文提出基于 Lean 4 与 Mathlib 的开源演进式形式化数学基准 Formal Conjectures，包含 2615 个数学命题（1029 个未决科研猜想与 836 个已解题目），通过解耦答案发现与证明验证的 `answer(sorry)` 机制和形式化错误审校流水线，为评估大模型与定理证明器的真实数学发现能力提供了零污染检验基准。

**[Anti-Self-Distillation for Reasoning RL via Pointwise Mutual Information](anti_self_distillation_for_reasoning_rl_via_pointwise_mutual_information.md)**

:   本文揭示了带有特权上下文的在线自蒸馏本质上是条件点互信息（PMI），由于其会不合理奖励捷径词并惩罚探索性思考词，作者提出了逆转梯度方向的反向自蒸馏（AntiSD），借助有界 JS 散度梯度上升和熵触发门控，在无需额外模型的前提下实现 2-10 倍训练加速并显著提升复杂推理性能。

**[Are Your Reasoning Models Reasoning or Guessing? A Mechanistic Analysis of Hierarchical Reasoning Models](are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar.md)**

:   本文通过对分层推理模型（HRM）的隐空间轨迹进行机械可解释性分析，揭示了其本质上是在“猜测”不动点而非渐进推理的动力学机制，进而提出数据增强、输入扰动和模型自举策略，将极难数独准确率从 55.0% 提升至 96.9%。

**[Depth-Recurrent Attention Mixtures: Giving Latent Reasoning the Attention it Deserves](depth_recurrent_attention_mixtures_giving_latent_reasoning_the_attention_it_dese.md)**

:   针对深度循环架构中层规模受限与隐状态表征瓶颈两大缺陷，本文提出模块化深度循环注意力混合体（Dreamer），通过将序列、深度与稀疏专家统一建模为三维注意力混合机制，在严格资源对齐下实现了 2–8 倍的数据效率提升。

**[Ares: Adaptive Reasoning Effort Selection for Efficient LLM Agents](ares_adaptive_reasoning_effort_selection_for_efficient_llm_agents.md)**

:   Ares 针对大语言模型智能体长程多步交互中的高额思考开销问题，设计了一种轻量级路由机制，在每一步动作决策前自适应预测最低且充分的推理努力等级（low/mid/high），在保持甚至提升任务成功率的同时削减多达 52.7% 的推理 token 消耗。

**[TALES: Text Adventure Learning Environment Suite](tales_text_adventure_learning_environment_suite.md)**

:   提出了统一 5 个主流文本冒险环境、涵盖 122 款游戏的评测基准 TALES，并在最小脚手架设定下全面评估了 34 个主流 LLM 的空间、演绎、归纳与具身接地复合推理能力。

**[ThinkSafe: Self-Generated Safety Alignment for Reasoning Models](thinksafe_self_generated_safety_alignment_for_reasoning_models.md)**

:   ThinkSafe 揭示了外部教师蒸馏导致的不可约 KL 分布偏移是损伤大推理模型（LRMs）原生推理能力的根源，提出通过前置轻量拒绝引导指令激发模型内部潜在的安全知识并完成自生成采样，在严格保持自身最优安全 KL 投影的同时大幅提升采纳率，以远低于在线强化学习的离线计算成本实现了安全鲁棒性与推理能力的帕累托双赢。

**[Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks](do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason.md)**

:   通过对基于蒸馏的连续隐式思维链模型（CODI）在多跳多项式迭代任务上的机械可解释性剖析，发现模型在短视野下形成真实的中间桥接状态并结合直连输入做晚期融合，而在长视野下退化为仅表征末期中间状态的晚期瓶颈策略，并在不可压缩的素数模代数结构下完全崩溃。

**[TTCS: Test-Time Curriculum Synthesis for Self-Evolving](ttcs_test-time_curriculum_synthesis_for_self-evolving.md)**

:   针对测试时强化学习面临的伪标签不可靠与缺乏可学习样本两大痛点，TTCS 提出题目合成器与推理求解器协同进化的测试时训练框架，通过动态构建能力对齐的渐进变体课程，实现了无标注环境下的稳健自主进化。

**[TTCS: Test-Time Curriculum Synthesis for Self-Evolving](ttcs_test_time_curriculum_synthesis_for_self_evolving.md)**

:   TTCS 提出了一种基于测试时课程合成的自演进框架，通过让同源初始化的合成器与求解器在双重 GRPO 循环中协同演进，利用能力边界驱动的奖励动态合成可解变体，将测试时无标签伪标签噪声转化为稳定的自监督课程。

**[LLMs Improving LLMs: Agentic Discovery for Test-Time Scaling](llms_improving_llms_agentic_discovery_for_test_time_scaling.md)**

:   提出 AutoTTS 环境驱动发现框架，将测试时扩展策略设计转化为离线重放环境中的代码控制器合成问题，利用参数单标量化与细粒度执行轨迹反馈，以极低成本自动发现优于强人工设计策略的推理计算分配算法。

**[Listwise Policy Optimization: Group-based RLVR as Target-Projection on the LLM Response Simplex](listwise_policy_optimization_group_based_rlvr_as_target_projection_on_the_l.md)**

:   揭示主流基于组采样的 RLVR 算法本质上是在响应单纯形上隐式构建奖励加权目标分布并通过一阶逆向 KL 近似进行投影，提出列表策略优化（LPO）显式解耦目标构建与单调改进的发散度精确投影，在逻辑、数学、代码和多模态推理上显著提升训练稳定性和多样性。

**[Probing the Trajectories of Reasoning Traces in Large Language Models](probing_the_trajectories_of_reasoning_traces_in_large_language_models.md)**

:   提出一种按分位数截断并回注推理前缀的轨迹探针协议，证实长思维链的精度增益主要源于题目特异性的语义内容而非推理长度或风格外壳，并揭示了模型深层推理中的决策固着与置信度校准失效。

**[DiscoLoop: Looping Discrete Embeddings and Continuous Hidden States for Multi-hop Reasoning](discoloop_looping_discrete_embeddings_and_continuous_hidden_states_for_multi_hop.md)**

:   针对循环Transformer在隐式多跳推理中因中间连续隐状态与离散嵌入表征失配导致的泛化瓶颈，DiscoLoop在循环残差流中联合传递连续隐状态与经软解码重编码的离散嵌入通道，实现了低训练步数下接近100%的分布外多跳泛化并在预训练大模型上取得持续增益。

**[SFT-then-RL Outperforms Mixed-Policy Methods for LLM Reasoning](sft_then_rl_outperforms_mixed_policy_methods_for_llm_reasoning.md)**

:   揭示了近年多篇 LLM 推理混合策略优化论文因底层分布式训练框架（DeepSpeed 优化器 CPU 卸载与 OpenRLHF 损失聚合）的隐式 Bug 导致 SFT 基线大幅虚低，证明经正确修复后的经典两阶段 SFT-then-RL 在数学推理任务上全面碾压所有现有混合策略方法，且仅需 50 步 RL 即可实现更高性能与更少算力消耗。

**[Learning Robust Reasoning through Guided Adversarial Self-Play](learning_robust_reasoning_through_guided_adversarial_self_play.md)**

:   提出 GASP（引导式对抗自博弈）框架，通过单模型扮演污染者与推理智能体进行对抗博弈，结合基于自身分布内修复片段的轻量模仿引导，仅凭最终结果可验证奖励即可让模型学会诊断错误并自适应修复，显著提升推理鲁棒性并抑制表征漂移。

**[ReST-RL: Reinforcing LLM Reasoning through Unified Self-Training and Value-Guided Search](rest_rl_reinforcing_llm_reasoning_through_unified_self_training_and_value_guided.md)**

:   ReST-RL 提出了一个统一的策略-价值强化自训练框架，通过 ReST-GRPO 利用高奖励前缀局部重启重塑策略轨迹分布以克服组相对优势稀疏信号问题，并串联基于自收集 MCTS 目标训练的行级价值模型 VM-MCTS 实现高效测试期搜索与验证。

**[The Era of Agentic Organization: Learning to Organize with Language Models](the_era_of_agentic_organization_learning_to_organize_with_language_models.md)**

:   本文提出智能体组织新范式与异步思考机制（AsyncThink），通过将组织者与执行者的 Fork-Join 动作融入纯文本自回归解码，并结合格式预热微调与奖励并发度的 GRPO 强化学习，实现了比并行思考降低 28% 推理延迟且精度更高的协同推理能力。

**[Credit Assignment with Resets in Language Model Reasoning](credit_assignment_with_resets_in_language_model_reasoning.md)**

:   本文提出基于重置的强化学习后训练机制（RRPO 与 SRPO），通过模型自定位失败轨迹的首个错误推理步并重置采样反事实后缀，从理论和实证上解决了可验证奖励下全轨迹均匀分配信用的根本缺陷。

**[Stabilizing Extrapolation in Looped Transformers via Learned Stochastic Stopping](stabilizing_extrapolation_in_looped_transformers_via_learned_stochastic.md)**

:   本文发现循环 Transformer 在简单算法任务中长度外推的极高方差源于训练序列长度与循环次数的伪相关，提出在训练阶段引入随机循环深度与基于强化学习的自适应停止（RL-Halting），将停止时机视为训练期归纳偏置，显著抑制了分布外预测震荡并提升了准确率与稳定性的权衡边界。

**[Boosting Inference with Guided Reasoning: Stochastic Exploration for Recursive Models](boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo.md)**

:   针对微型递归模型在测试期仅依赖单条确定性隐式推理轨迹容易陷入局部解的问题，本文将递归推理形式化为隐式轨迹上的近似贝叶斯推断，引入随机扰动生成粒子云并复用预训练 Q-head 实施在线重加权（SMC 框架），在无需重新训练的情况下大幅提升 Sudoku-Extreme 等任务的求解率，并提出了三项无需标签即可预先诊断引导有效性与不确定性的理论准则。

**[Outcome-Based RL Provably Leads Transformers to Reason, but Only With the Right Data](outcome-based_rl_provably_leads_transformers_to_reason_but_only_with_the_right_d.md)**

:   通过理论证明与跨模型实验揭示：基于稀疏最终答案奖励的强化学习仅在训练分布包含足够简单样本时，才能驱动 Transformer 学会逐步迭代的思维链推理并实现外推泛化，否则策略梯度学习将在指数时间内停滞。

**[When Reasoning Meets Its Laws](when_reasoning_meets_its_laws.md)**

:   提出了大模型推理定律（LoRe）理论框架，形式化了推理计算量随问题复杂度线性增长与准确率指数衰减的核心规律，并通过单调性与可组合性双重性质构建了评测基准 LoRe-Bench，提出基于组合计算量约束的 SFT-Compo 微调方法显著提升了大模型的通用推理能力。

**[Power Distribution Bridges Sampling, Self-Reward RL, and Self-Distillation](power_distribution_bridges_sampling_self-reward_rl_and_self-distillation.md)**

:   揭示幂分布是幂采样目标、自奖励 KL 正则化强化学习闭式最优解及离线自蒸馏教师分布的三者统一桥梁，提出将高代价推理采样摊销为离线监督微调的幂自蒸馏方法。

**[Test-Time Compute Games](test_time_compute_games.md)**

:   本文将大模型即服务（LLM-as-a-service）市场中服务商对测试时计算（TTC）的策略性配置形式化为正规型博弈，证明了基于 token 计费的现有市场必定收敛到牺牲社会福利的纯策略纳什均衡（无序代价 PoA 高达 1.19），并设计了一种基于质量与报价的多属性次高价逆向拍卖机制，从理论与经验上严格恢复社会福利最优。

**[CITE: Anytime-Valid Statistical Inference in LLM Self-Consistency](cite_anytime_valid_statistical_inference_in_llm_self_consistency.md)**

:   针对大语言模型自适应自我一致性采样中类别空间未知且动态增长的挑战，本文提出基于 e-过程交并检验的随时有效众数认证算法 CITE，在任意数据驱动停止时刻严格控制假认证错误率，并证明其停时界与类别总数无关且达极小化极大最优阶。

**[ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities in ECG Interpretation](ecg_reasoning_benchmark_a_benchmark_for_evaluating_clinical_reasoning_capabiliti.md)**

:   针对现有多模态大模型（MLLM）在心电图诊断中依赖文本表层关联与幻觉模式匹配的问题，本文提出了包含 6,400 余个多轮样本、覆盖 17 种核心心电诊断的基准评测框架 ECG-Reasoning-Benchmark，通过自动化流水线构建可追溯真实信号证据的 ground-truth，揭示出当前主流模型在全链条临床演绎中近乎归零（<6%）的严重推理缺陷。

**[Reasoning with Sampling: Cutting at Decision Points](reasoning_with_sampling_cutting_at_decision_points.md)**

:   针对基础语言模型无须后训练即可通过幂分布采样激发推理能力但现有 MCMC 采样混合极慢的难题，本文提出了决策点熵跃变 Metropolis–Hastings 采样算法（Entropy-Cut MH），利用下一个 token 的正向熵跃变自适应定位关键决策分叉并重采后缀，从理论上将马尔可夫链混合时间由依赖全文 token 长度的 $\mathcal{O}(T)$ 降至仅依赖语义决策深度的 $\mathcal{O}(k)$，在数学、代码与科学推理基准上全面超越现有采样基线与等预算 Best-of-N。

**[Reasoning-Trace Collapse: Evaluating the Loss of Explicit Reasoning During Fine-Tuning](reasoning-trace_collapse_evaluating_the_loss_of_explicit_reasoning_during_fine-t.md)**

:   针对显式推理模型在无推理轨迹的标准指令微调中退化为仅输出最终答案的结构性失效现象，本文形式化了“推理轨迹坍缩”（Reasoning-Trace Collapse），提出了将结构有效性与答案正确性解耦的评估框架 ThinkPack，并证明轻量级损失掩码策略可在无需教师蒸馏的情况下有效保留推理行为。

**[Reasoning-Trace Collapse: Evaluating the Loss of Explicit Reasoning During Fine-Tuning](reasoning_trace_collapse_evaluating_the_loss_of_explicit_reasoning_during_fine_t.md)**

:   本文把“答得对”与“仍会输出完整显式推理”分开评测，发现无推理轨迹的常规微调可让模型在 Chemistry 上准确率提高而有效推理率降至零附近，并用推理区域损失掩码缓解这一结构性退化，但效果依赖模型与任务。

**[A Theory of Online Learning with Autoregressive Chain-of-Thought Reasoning](a_theory_of_online_learning_with_autoregressive_chain_of_thought_reasoning.md)**

:   本文建立了自回归思维链推理的在线学习理论，证明端到端监督下错误界在生成长度 $M$ 上存在从常数到对数 $\Theta(L(F)\log M)$ 的严格增长阶层分类，而思维链监督能彻底消除对 $M$ 的依赖。
