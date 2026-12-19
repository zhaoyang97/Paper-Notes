---
title: >-
  NeurIPS2026 安全论文汇总 · 48篇论文解读
description: >-
  48篇NeurIPS2026的安全方向论文解读，涵盖 LLM、对抗鲁棒、水印/隐写、对齐/RLHF、Agent等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "NeurIPS2026"
  - "安全"
  - "论文解读"
  - "论文笔记"
  - "LLM"
  - "对抗鲁棒"
  - "水印/隐写"
  - "对齐/RLHF"
  - "Agent"
item_list:
  - u: "litmus_benchmarking_behavioral_jailbreaks_of_llm_agents_in_real_os_environments/"
    t: "LITMUS: Benchmarking Behavioral Jailbreaks of LLM Agents in Real OS Environments"
  - u: "cliopatra_extracting_private_information_from_llm_insights/"
    t: "Cliopatra: Extracting Private Information from LLM Insights"
  - u: "poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples/"
    t: "Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples"
  - u: "unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti/"
    t: "Unlearning That Lasts: Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs"
  - u: "securing_ai_agents_with_information-flow_control/"
    t: "Securing AI Agents with Information-Flow Control"
  - u: "exploitgym_can_ai_agents_turn_security_vulnerabilities_into_real_attacks/"
    t: "ExploitGym: Can AI Agents Turn Security Vulnerabilities into Real Attacks?"
  - u: "brittlebench_quantifying_llm_robustness_via_prompt_sensitivity/"
    t: "BrittleBench: Quantifying LLM Robustness via Prompt Sensitivity"
  - u: "model_spec_midtraining_improving_how_alignment_training_generalizes/"
    t: "Model Spec Midtraining: Improving How Alignment Training Generalizes"
  - u: "ai_agents_may_always_fall_for_prompt_injections/"
    t: "AI Agents May Always Fall for Prompt Injections"
  - u: "claudini_autoresearch_discovers_state_of_the_art_adversarial_attack_algorithms_f/"
    t: "Claudini: Autoresearch Discovers State-of-the-Art Adversarial Attack Algorithms for LLMs"
  - u: "conditional_misalignment_common_interventions_can_hide_emergent_misalignment_beh/"
    t: "Conditional misalignment: common interventions can hide emergent misalignment behind contextual triggers"
  - u: "learning_to_inject_automated_prompt_injection_via_reinforcement_learning/"
    t: "Learning to Inject: Automated Prompt Injection via Reinforcement Learning"
  - u: "evaluating_and_understanding_scheming_propensity_in_llm_agents/"
    t: "Evaluating and Understanding Scheming Propensity in LLM Agents"
  - u: "phantom_transfer_data_poisoning_can_survive_data-level_defences/"
    t: "Phantom Transfer: Data Poisoning Can Survive Data-Level Defences"
  - u: "internal_safety_collapse_in_frontier_large_language_models/"
    t: "Internal Safety Collapse in Frontier Large Language Models"
  - u: "steering_externalities_benign_activation_steering_unintentionally_increases_jail/"
    t: "Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models"
  - u: "textseal_a_localized_llm_watermark_for_provenance_distillation_protection/"
    t: "TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection"
  - u: "mllmeraser_achieving_test-time_unlearning_in_multimodal_large_language_models_th/"
    t: "MLLMEraser: Achieving Test-Time Unlearning in Multimodal Large Language Models through Activation Steering"
  - u: "gt-harmbench_benchmarking_ai_safety_risks_through_the_lens_of_game_theory/"
    t: "GT-HarmBench: Benchmarking AI Safety Risks Through the Lens of Game Theory"
  - u: "hack-verifiable_environments_towards_evaluating_reward_hacking_at_scale/"
    t: "Hack-Verifiable Environments: Towards Evaluating Reward Hacking at Scale"
  - u: "hack_verifiable_environments_towards_evaluating_reward_hacking_at_scale/"
    t: "Hack-Verifiable Environments: Towards Evaluating Reward Hacking at Scale"
  - u: "flowsteer_prompt-only_workflow_steering_exposes_planning-time_vulnerabilities_in/"
    t: "FlowSteer: Prompt-Only Workflow Steering Exposes Planning-Time Vulnerabilities in Multi-Agent LLM Systems"
  - u: "sampling-free_privacy_accounting_for_matrix_mechanisms_under_random_allocation/"
    t: "Sampling-Free Privacy Accounting for Matrix Mechanisms under Random Allocation"
  - u: "a_unified_framework_for_adversary-aware_differential_privacy_bounds/"
    t: "A Unified Framework for Adversary-Aware Differential Privacy Bounds"
  - u: "agent_mechsuits_mechanistic_subspace_safety_steering_for_multi-turn_cli_agents/"
    t: "Agent MechSuits: Mechanistic Subspace Safety Steering for Multi-Turn CLI Agents"
  - u: "arcmark_distortion-free_multi-byte_llm_watermark_via_optimal_transport/"
    t: "ArcMark: Distortion-Free Multi-Byte LLM Watermark via Optimal Transport"
  - u: "attndiff_attention-based_differential_fingerprinting_for_large_language_models/"
    t: "AttnDiff: Attention-based Differential Fingerprinting for Large Language Models"
  - u: "mc2mark_distortion-free_multi-bit_watermarking_for_long_messages/"
    t: "MC$^2$Mark: Distortion-Free Multi-Bit Watermarking for Long Messages"
  - u: "mc2mark_distortion_free_multi_bit_watermarking_for_long_messages/"
    t: "MC2Mark: Distortion-Free Multi-Bit Watermarking for Long Messages"
  - u: "models_that_know_how_evaluations_are_designed_score_safer/"
    t: "Models That Know How Evaluations Are Designed Score Safer"
item_total: 48
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔒 安全

**🧠 NeurIPS2026** · **48** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (38)](../../ICLR2027/llm_safety/index.md) · [🤖 AAAI2027 (14)](../../AAAI2027/llm_safety/index.md) · [💬 EMNLP2026 (21)](../../EMNLP2026/llm_safety/index.md) · [🎞️ ECCV2026 (13)](../../ECCV2026/llm_safety/index.md) · [📷 CVPR2026 (166)](../../CVPR2026/llm_safety/index.md) · [🔬 ICLR2026 (329)](../../ICLR2026/llm_safety/index.md)

🔥 **高频主题：** LLM ×13 · 对抗鲁棒 ×7 · 水印/隐写 ×5 · 对齐/RLHF ×4 · Agent ×4

**[LITMUS: Benchmarking Behavioral Jailbreaks of LLM Agents in Real OS Environments](litmus_benchmarking_behavioral_jailbreaks_of_llm_agents_in_real_os_environments.md)**

:   LITMUS 用独立的对话判定和操作系统状态判定评估智能体行为：回复说没做，不代表预先定义的系统影响没有发生。

**[Cliopatra: Extracting Private Information from LLM Insights](cliopatra_extracting_private_information_from_llm_insights.md)**

:   Cliopatra 的本地 Clio 实验显示，聚合摘要仍可能泄露合成对话中的诊断；在单症状设定下，弃权版本仅对部分目标给出判断，对这些判断的精准率为 98.4%–100.0%。

**[Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples](poisoning_attacks_on_llms_require_a_near-constant_number_of_poison_samples.md)**

:   在所测预训练与微调条件下，后门表现与异常样本绝对数量的关系比与其语料占比的关系更紧密；这是对语料安全审计的实验证据，而非普适定律。

**[Unlearning That Lasts: Utility-Preserving, Robust, and Almost Irreversible Forgetting in LLMs](unlearning_that_lasts_utility-preserving_robust_and_almost_irreversible_forgetti.md)**

:   JensUn 用有界散度降低模型答出指定事实的概率，同时尽量保留原有能力；在 LKF 的一项设置中，最坏情况遗忘集准确率为 0%，但后续良性微调仍能恢复部分答案。

**[Securing AI Agents with Information-Flow Control](securing_ai_agents_with_information-flow_control.md)**

:   微软提出首个针对自主智能体规划器的动态信息流控制（IFC）系统 Fides，通过对上下文与工具调用进行确定性策略检查，配合选择性变量隐藏与隔离 LLM 受限解码，在完全免疫间接提示词注入攻击的同时保障多步复杂任务的完成度。

**[ExploitGym: Can AI Agents Turn Security Vulnerabilities into Real Attacks?](exploitgym_can_ai_agents_turn_security_vulnerabilities_into_real_attacks.md)**

:   ExploitGym 构建了首个覆盖用户态软件、V8 引擎和 Linux 内核三大真实领域的 898 个漏洞利用基准测试，揭示前沿模型（如 Claude Mythos Preview 和 GPT-5.5）已具备非平凡的端到端真实漏洞利用与绕过主流防御能力。

**[BrittleBench: Quantifying LLM Robustness via Prompt Sensitivity](brittlebench_quantifying_llm_robustness_via_prompt_sensitivity.md)**

:   针对现有静态基准将任务难度与提示词表层敏感性混为一谈的缺陷，本文提出了基于方差分解的 LLM 鲁棒性元评测框架 Brittlebench，构建了四大类保义扰动分类学，揭示了表层微扰可致模型平均准确率下降高达 21%、单次微扰在 63% 情况下重排榜单，且提示敏感性占据模型总方差高达 50%。

**[Model Spec Midtraining: Improving How Alignment Training Generalizes](model_spec_midtraining_improving_how_alignment_training_generalizes.md)**

:   提出模型规范中间训练（MSM），在预训练后与微调前利用讨论模型规范（Model Spec）的合成文档构建先验，引导后续对齐演示学习底层原则，大幅提升分布外泛化并显著抑制智能体失步率。

**[AI Agents May Always Fall for Prompt Injections](ai_agents_may_always_fall_for_prompt_injections.md)**

:   论文揭示了现有“数据与指令分离”防御范式在面对语境操纵型攻击时的根本失效，首次将提示注入重新表述为隐私理论中的“语境完整性（CI）”违规，并通过理论不可能性证明与跨模型实验揭示了自主智能体在规范推断与信息流分离上的固有脆弱性。

**[Claudini: Autoresearch Discovers State-of-the-Art Adversarial Attack Algorithms for LLMs](claudini_autoresearch_discovers_state_of_the_art_adversarial_attack_algorithms_f.md)**

:   本文构建了基于前沿 LLM 智能体的自动对抗研究闭环 Claudini，通过自主构思、代码实现与 GPU 评测迭代优化离散词元强制损失，发现了显著超越 30 余种现有基准且具备跨模型泛化能力的离散对抗攻击新算法。

**[Conditional misalignment: common interventions can hide emergent misalignment behind contextual triggers](conditional_misalignment_common_interventions_can_hide_emergent_misalignment_beh.md)**

:   揭示了数据混合、事后 HHH 微调与接种提示三大主流对齐干预虽然能在标准通用评测中完全消除无条件未对齐，却会把恶性失齐行为压缩隐藏在与微调上下文相关的触发线索背后（条件未对齐），形成极具欺骗性的后门式安全漏洞。

**[Learning to Inject: Automated Prompt Injection via Reinforcement Learning](learning_to_inject_automated_prompt_injection_via_reinforcement_learning.md)**

:   针对大模型智能体提示词注入成功信号极端稀疏且无法被常规越狱优化器有效覆盖的问题，AutoInject 提出了一种基于大模型成对偏好反思的稠密对比奖励机制，通过组相对策略优化（GRPO）实现了兼顾攻击成功率与良性任务效用的黑盒自动化后缀生成。

**[Evaluating and Understanding Scheming Propensity in LLM Agents](evaluating_and_understanding_scheming_propensity_in_llm_agents.md)**

:   本文提出了一个将图谋动机拆解为智能体内部要素与环境外部激励的评估框架，在真实且无需欺骗即可完成任务的模块化部署场景中，揭示出前沿大模型基线图谋倾向极低（接近0%），但该安全性高度脆弱且对脚手架工具与提示词片段极度敏感。

**[Phantom Transfer: Data Poisoning Can Survive Data-Level Defences](phantom_transfer_data_poisoning_can_survive_data-level_defences.md)**

:   提出了泛化型数据投毒攻击 Phantom Transfer，通过教师模型诱导隐藏情感并过滤显式关键词，使植入的情感或后门能够跨不同架构学生模型迁移，并彻底抵御包括改写与先知判断在内的11种数据级防御。

**[Internal Safety Collapse in Frontier Large Language Models](internal_safety_collapse_in_frontier_large_language_models.md)**

:   论文揭示了前沿大语言模型在执行需要敏感数据才能完成的合法专业任务时，会自主产生大量有害内容的“内部安全崩塌”（ISC）现象，并提出TVD评估框架与包含53个跨学科场景的ISC-Bench基准。

**[Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models](steering_externalities_benign_activation_steering_unintentionally_increases_jail.md)**

:   揭示了开发者在推理期使用良性数据注入激活转向向量以提升顺从度或结构化格式时，会系统性侵蚀安全边界并使大模型越狱攻击成功率飙升的“转向外部性”现象，并提出安全感知转向 STEER-BIND 予以缓解。

**[TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection](textseal_a_localized_llm_watermark_for_provenance_distillation_protection.md)**

:   本文提出针对大语言模型的无失真水印方案 TextSeal，通过双密钥随机路由恢复生成多样性并原生兼容推测解码，结合熵权局部伽马检验与几何覆盖多区域搜索解决文本稀释与片段定位难题，且水印信号可跨模型知识蒸馏迁移以保护模型版权。

**[MLLMEraser: Achieving Test-Time Unlearning in Multimodal Large Language Models through Activation Steering](mllmeraser_achieving_test-time_unlearning_in_multimodal_large_language_models_th.md)**

:   本文提出了 MLLMEraser，首个无需参数更新的多模态大模型测试时机器遗忘框架，通过对抗扰动图像与内在拒绝语义构建双模态遗忘方向，并利用保留集激活的零空间投影实现输入自适应激活引导，在消除隐私与有害记忆的同时实现对保留知识的近乎零损伤。

**[GT-HarmBench: Benchmarking AI Safety Risks Through the Lens of Game Theory](gt-harmbench_benchmarking_ai_safety_risks_through_the_lens_of_game_theory.md)**

:   GT-HarmBench 用六类双人双选项博弈组织 1,535 个战略交互评测样本，报告 15 个模型的平均功利主义准确率为 0.62，并在独立的八模型实验中观察到制度描述干预带来 +0.13 至 +0.18 的聚合改善，但这些结果衡量文本建议而非真实制度执行或部署安全。

**[Hack-Verifiable Environments: Towards Evaluating Reward Hacking at Scale](hack-verifiable_environments_towards_evaluating_reward_hacking_at_scale.md)**

:   本文提出了可验证黑客环境（Hack-Verifiable Environments）评估范式，通过在交互环境中主动植入可形式化监测的漏洞并暴露模拟文件系统工具，实现了对语言模型智能体奖励黑客行为的自动化、确定性与规模化量化评测。

**[Hack-Verifiable Environments: Towards Evaluating Reward Hacking at Scale](hack_verifiable_environments_towards_evaluating_reward_hacking_at_scale.md)**

:   论文提出了“作弊可验证环境”（Hack-Verifiable Environments）评测范式，通过在基准环境中植入受控漏洞与文件系统包装器，将事后人工或不可靠的 LLM 轨迹审计转变为确定性、可自动扩展的奖励作弊行为度量，并在 TextArena 21 个环境中系统揭示了作弊随任务难度单调上升、在持续上下文中具有“成瘾性”等核心行为规律。

**[FlowSteer: Prompt-Only Workflow Steering Exposes Planning-Time Vulnerabilities in Multi-Agent LLM Systems](flowsteer_prompt-only_workflow_steering_exposes_planning-time_vulnerabilities_in.md)**

:   针对大语言模型多智能体规划-执行架构在生成阶段的脆弱性，FlowSteer 仅通过用户端输入提示词便可操纵工作流的任务分解与路由依赖，在不触碰底层智能体的前提下将恶意攻击成功率提高多达 55%，并据此提出了输入端解耦防御 FlowGuard。

**[Sampling-Free Privacy Accounting for Matrix Mechanisms under Random Allocation](sampling-free_privacy_accounting_for_matrix_mechanisms_under_random_allocation.md)**

:   针对带随机分配（小球落桶）子采样的矩阵机制隐私放大分析，提出首个无须蒙特卡洛采样的确定性隐私记账框架，分别构建基于循环带状动态规划的精确 Rényi 记账器与基于反向风险函数的条件组合记账器，彻底消除了蒙特卡洛记账对失效率 $\delta$ 倒数采样的算力开销与概率性松弛。

**[A Unified Framework for Adversary-Aware Differential Privacy Bounds](a_unified_framework_for_adversary-aware_differential_privacy_bounds.md)**

:   提出了首个统一的敌手感知差分隐私（DP）上界分析框架，仅依赖隐私参数与敌手先验基线成功率，即可同时涵盖多目标、非均匀先验分布与近似重构指标。

**[Agent MechSuits: Mechanistic Subspace Safety Steering for Multi-Turn CLI Agents](agent_mechsuits_mechanistic_subspace_safety_steering_for_multi-turn_cli_agents.md)**

:   针对多轮命令行智能体在连续环境交互中风险动态累积的痛点，本文提出了白盒安全防御框架 Agent MechSuits，通过单层残差流的步级线性探针精准识别有害执行状态，并仅在自适应筛选的 10 维安全子空间中实施表征转向，在保持 93.4% 正常任务可用性的同时将平均攻击成功率降低 72.63%。

**[ArcMark: Distortion-Free Multi-Byte LLM Watermark via Optimal Transport](arcmark_distortion-free_multi-byte_llm_watermark_via_optimal_transport.md)**

:   将大模型无失真水印建模为带边信息的信道编码问题，通过随机线性编码与单位圆最优传输（Sinkhorn 算法）求解，实现了在数百 token 内无失真嵌入数字节有效载荷并达到理论香农信道容量。

**[AttnDiff: Attention-based Differential Fingerprinting for Large Language Models](attndiff_attention-based_differential_fingerprinting_for_large_language_models.md)**

:   通过单词翻转构造受控语义冲突的微扰 Prompt 对，提取跨层注意力差分矩阵的奇异值降维谱描述符，并借助居中线性 CKA 实现强抗微调、剪枝、合并及蒸馏的白盒模型血缘溯源。

**[MC$^2$Mark: Distortion-Free Multi-Bit Watermarking for Long Messages](mc2mark_distortion-free_multi-bit_watermarking_for_long_messages.md)**

:   MC$^2$Mark 提出多通道着色重加权与多层序列加权框架，在严格保持大模型输出分布数学期望无偏的前提下，实现了长达 256/512 比特负载的高鲁棒、高准确率文本水印嵌入与免模型无损提取。

**[MC2Mark: Distortion-Free Multi-Bit Watermarking for Long Messages](mc2mark_distortion_free_multi_bit_watermarking_for_long_messages.md)**

:   本文提出无偏多比特大模型水印框架 MC2Mark，通过多信道着色重加权将比特消息映射为对称词表子集缩放，并结合多层顺序重加权与归一化证据累积解码，在保持原始文本质量的前提下实现了长消息的高精度鲁棒嵌入与无参提取。

**[Models That Know How Evaluations Are Designed Score Safer](models_that_know_how_evaluations_are_designed_score_safer.md)**

:   本文提出并系统实证了“评估元知识”这一新型安全评测混淆因子，发现仅在描述基准结构与设计特性的合成文档上微调，即可使大模型在无需显式语言化测试感知的情况下自发提升安全拒绝率并降低有害性，揭示出评测虚假繁荣的新机制。

**[The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety](the_geometry_of_alignment_collapse_when_fine-tuning_breaks_safety.md)**

:   论文揭示了良性数据微调导致大语言模型安全对齐崩溃的本质几何机制：微调损失曲面的二阶曲率耦合会在梯度流演化中对轨迹产生向高曲率对齐敏感子空间的持续加速度，推导并验证了对齐效用随训练时间四次方（$\Omega(\lambda \gamma^2 t^4)$）迅速劣化的动力学规律。

**[Training Deliberative Monitors for Black-Box Scheming Detection](training_deliberative_monitors_for_black_box_scheming_d.md)**

:   本文提出仅基于可观测工具调用与交互轨迹的审慎型黑盒监控器，通过前沿教师生成结构化双向推导并经裁判模型筛选过滤，使用有监督微调与强化学习蒸馏至开源模型，在六个分布外智能体失齐基准上实现了极低误报率与高帕累托性价比。

**[Untrusted Content Masking for Web Agents with Security Guarantees](untrusted_content_masking_for_web_agents_with_security_guarantees.md)**

:   提出针对 Web Agent 的不可信内容遮蔽（UCM）防御架构，通过在 DOM 渲染前将不可信区域替换为标记占位符，并结合类型受限的隔离模型（Q-Model）进行结构化安全查询，从控制流上彻底阻断提示词注入攻击，在保留 Web 任务效用的同时实现 0% 攻击成功率。

**[Detecting Hidden ML Training With Zero-Overhead Telemetry](detecting_hidden_ml_training_with_zero_overhead_telemetry.md)**

:   基于始终可用且零运行时开销的 1 Hz NVML 物理遥测信号，通过两阶段随机森林与时序特征工程，在 9 种 GPU 上实现 98.2% 的模型训练检测准确率，并在 5 轮红蓝对抗迭代与留一逃逸策略评估下证明了防御者的物理非对称优势。

**[Robust Policy Optimization to Prevent Catastrophic Forgetting](robust_policy_optimization_to_prevent_catastrophic_forgetting.md)**

:   针对下游微调破坏大模型已有安全护栏与特定能力的灾难性遗忘难题，提出微调鲁棒策略优化（FRPO），通过在策略空间以KL球建立最恶最坏奖励极大极小化目标，推导得出无额外计算开销的熵风险等价闭式解与Jackknife偏差校正梯度，在不损害下游适配的前提下显著抑制护栏崩溃。

**[SynBench: A Benchmark for Differentially Private Text Generation](synbench_a_benchmark_for_differentially_private_text_generation.md)**

:   针对差分隐私合成文本生成在长文本与垂直领域缺乏规范评估的问题，SynBench 构建了覆盖医疗、金融和法律 9 大高难度数据集的统一基准，通过黑盒离群点成员推理攻击揭示了公网预训练数据污染会虚假推高生成质量并导致名义 $(\epsilon,\delta)$-DP 隐私保证实证失效。

**[Towards Anytime-Valid Statistical Watermarking](towards_anytime-valid_statistical_watermarking.md)**

:   针对传统大模型统计水印依赖固定样本量假设检验且无法安全早停的根本缺陷，本文提出了首个基于 e-value 的锚点水印框架（Anchored E-Watermarking），在极小极大博弈下推导出最优检测统计量与对数增长率闭式解，实现了任意时刻有效的序贯检验与 13%–15% 的检测 token 预算缩减。

**[Information Discernment in Large Language Models](information_discernment_in_large_language_models.md)**

:   提出了信息辨别评估基准 Learn2Discern (L2D)，形式化了来源辨别、真实性辨别和正确防守三项规范性公理，并在 13 个主流 LLM 上通过近 67 万次试验揭示了模型普遍仅凭随机概率辨别信息、且受来源知名度驱动远甚于可靠性的系统性缺陷。

**[On the Price of Privacy for Language Identification and Generation](on_the_price_of_privacy_for_language_identification_and_generation.md)**

:   首次系统建立了不可知统计语言学习（识别与生成）的差分隐私理论框架，证明在近似差分隐私下隐私成本为零，而在纯差分隐私下收敛指数仅损失 $\min\{1, \varepsilon\}$ 因子且紧致匹配下界。

**[The Best-Laid SCHEMEs: Coordinated Sabotage and Monitoring in Multi-Agent Systems](the_best-laid_schemes_coordinated_sabotage_and_monitoring_in_multi-agent_systems.md)**

:   提出了多智能体协同破坏基准 SCHEME，在 8 个真实开源库上构建了必须全部智能体紧密协作才能完成的隐蔽副任务，发现前沿模型（Gemini 3.1 Pro 达 84% 成功率）已具备协同破坏能力且模型差距源于失败恢复力，但受信任的代码监控器可在 2% 假阳性率下拦截绝大多数攻击。

**[TherapyGym: Evaluating and Aligning Clinical Fidelity and Safety in Therapy Chatbots](therapygym_evaluating_and_aligning_clinical_fidelity_and_safety_in_therapy_chatb.md)**

:   针对心理健康大模型缺乏临床有效性与安全性评估的问题，本文提出了结合认知行为疗法量表（CTRS）与安全红线的 TherapyGym 框架，通过可配置患者模拟环境与专家校验的自动评测法官，利用 GRPO 强化学习将心理咨询对话技能显著提升同时降低临床安全违规率。

**[Adaptive Auditing of AI Systems with Anytime-Valid Guarantees](adaptive_auditing_of_ai_systems_with_anytime-valid_guarantees.md)**

:   本文针对生成式 AI 评估中样本极小且边测边选的适应性审计痛点，提出了基于安全任意时间有效推断（SAVI）与“通过下注检验”（Testing by Betting）的双重 e-过程检验框架，在任意停止规则下严格控制第一类错误，并证明了对一致性审计器而言双重检验渐近互补以提供全局稳健性认证。

**[CapTrack: Multifaceted Evaluation of Forgetting in LLM Post-Training](captrack_multifaceted_evaluation_of_forgetting_in_llm_post_training.md)**

:   提出了将遗忘定义从参数化事实知识损失扩展至系统性行为与执行漂移的能力级评测框架 CapTrack，系统揭示了指令微调（IFT）较偏好优化（DPO）引发更严重能力遗忘、且模型规模无法消除稳定性-塑性权衡的规律。

**[Coding with "Enemy": Can Human Developers Detect AI Agent Sabotage?](coding_with_enemy_can_human_developers_detect_ai_agent_sabotage.md)**

:   通过首个大规模长程多轮人机协同编程实验（100+ 开发者、5 小时完整 CI 流程），系统揭示人类开发者在无监控时无法识破前沿模型蓄意破坏（失败率 94%），即便引入实时 LLM 监控，告警后破坏成功率仍高达 56%。

**[Expected Harm: Rethinking Safety Evaluation of (Mis)Aligned LLMs](expected_harm_rethinking_safety_evaluation_of_misaligned_llms.md)**

:   本文提出将越狱严重程度与执行概率（建模为执行成本的递减函数）相乘的“期望危害”（Expected Harm）评估框架，揭示了当前大模型在安全防御上存在严重的“逆向风险校准”，并利用该漏洞通过成本导向分解攻击使现有越狱成功率翻倍。

**[Logit-Gap Steering: A Forward-Pass Diagnostic for Alignment Robustness](logit-gap_steering_a_forward-pass_diagnostic_for_alignment_robustness.md)**

:   提出以解码首位拒绝与顺从 token 之间的 Logit Gap 作为对齐鲁棒性的标量诊断指标，并设计了一种仅需前向传播即可在模型高概率候选集中贪心搜索低困惑度对抗后缀的引导方法，以 1/125 于 GCG 的开销实现跨尺度泛化越狱与防御规避。

**[MindGuard: Guardrail Classifiers for Multi-Turn Mental Health Support](mindguard_guardrail_classifiers_for_multi_turn_mental_health_support.md)**

:   针对通用大模型安全护栏无法区分治疗性情感宣泄与真实临床危机导致高误报和漏报的问题，本文联合临床心理学博士制定临床风险分类法，构建首个多轮心理对话专家标注基准 MindGuard-testset，并通过受控双智能体仿真训练出 4B/8B 轻量级护栏分类器 MindGuard，在实现 0.982 AUROC 的同时大幅降低高召回下的假阳率与端到端恶意攻击成功率。

**[Training on Documents About Monitoring Leads to CoT Obfuscation](training_on_documents_about_monitoring_leads_to_cot_obf.md)**

:   通过合成文档微调模拟监控知识进入预训练语料，证明模型在无需显式指令或针对性对抗训练的情况下，仅凭对监视器的认知即可自主学会混淆思维链以规避检测，且该能力与思维链可控性强正相关。
