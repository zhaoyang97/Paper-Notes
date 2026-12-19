---
title: >-
  NeurIPS2026 自动驾驶论文汇总 · 15篇论文解读
description: >-
  15篇NeurIPS2026的自动驾驶方向论文解读，涵盖自动驾驶、多模态、Agent等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "自动驾驶"
  - "论文解读"
  - "论文笔记"
  - "多模态"
  - "Agent"
item_list:
  - u: "last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio/"
    t: "LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving"
  - u: "drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio/"
    t: "DriveDreamer-Policy: A Geometry-Grounded World–Action Model for Unified Generation and Planning"
  - u: "drivefuture_future-aware_latent_world_models_for_autonomous_driving/"
    t: "DriveFuture: Future-Aware Latent World Models for Autonomous Driving"
  - u: "coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving/"
    t: "CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving"
  - u: "nureasoning_a_reasoning-centric_dataset_and_benchmark_for_long-tail_autonomous_d/"
    t: "nuReasoning: A Reasoning-Centric Dataset and Benchmark for Long-Tail Autonomous Driving"
  - u: "universe_unified_video_action_models_for_autonomous_driving_with_flexible_mask-m/"
    t: "UNIVERSE: Unified Video Action Models for Autonomous Driving with Flexible Mask-Modulated Modality Generation"
  - u: "learning_to_drive_in_new_cities_without_human_demonstrations/"
    t: "Learning to Drive in New Cities Without Human Demonstrations"
  - u: "generative_scenario_rollouts_for_end-to-end_autonomous_driving/"
    t: "Generative Scenario Rollouts for End-to-End Autonomous Driving"
  - u: "one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o/"
    t: "One Step is Enough: Multi-Agent Reinforcement Learning Based on One-Step Policy Optimization for Order Dispatch on Ride-Sharing Platforms"
  - u: "pointforward_feedforward_driving_reconstruction_through_point-aligned_representa/"
    t: "PointForward: Feedforward Driving Reconstruction through Point-Aligned Representations"
  - u: "the_road_ahead_in_autonomous_driving_the_kitscenes_multimodal_dataset/"
    t: "The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset"
  - u: "beyond_self-play_and_scale_a_behavior_benchmark_for_generalization_in_autonomous/"
    t: "Beyond Self-Play and Scale: A Behavior Benchmark for Generalization in Autonomous Driving"
  - u: "reflectdrive-2_reinforcement-learning-aligned_self-editing_for_discrete_diffusio/"
    t: "ReflectDrive-2: Reinforcement-Learning-Aligned Self-Editing for Discrete Diffusion Driving"
  - u: "craft_counterfactual-to-interactive_reinforcement_fine-tuning_for_driving_polici/"
    t: "CRAFT: Counterfactual-to-Interactive Reinforcement Fine-Tuning for Driving Policies"
  - u: "from_representational_complementarity_to_dual_systems_synergizing_vlm_and_vision/"
    t: "From Representational Complementarity to Dual Systems: Synergizing VLM and Vision-Only Backbones for End-to-End Driving"
item_total: 15
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🚗 自动驾驶

**🧠 NeurIPS2026** · **15** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (4)](../../ICLR2027/autonomous_driving/index.md) · [🤖 AAAI2027 (3)](../../AAAI2027/autonomous_driving/index.md) · [🎞️ ECCV2026 (33)](../../ECCV2026/autonomous_driving/index.md) · [📷 CVPR2026 (176)](../../CVPR2026/autonomous_driving/index.md) · [🔬 ICLR2026 (53)](../../ICLR2026/autonomous_driving/index.md) · [🧪 ICML2026 (8)](../../ICML2026/autonomous_driving/index.md)

🔥 **高频主题：** 自动驾驶 ×8 · 多模态 ×3 · Agent ×2

**[LaST-VLA: Thinking in Latent Spatio-Temporal Space for Vision-Language-Action in Autonomous Driving](last_vla_thinking_in_latent_spatio_temporal_space_for_vision_language_actio.md)**

:   本文提出 LaST-VLA 框架，将端到端自动驾驶推理从显式离散文本转向连续潜在时空空间，利用 3D 几何与世界模型表征实施监督对齐，结合两阶段渐进式微调与 GRPO 强化学习，在 NAVSIM 等规划基准上刷新 SOTA。

**[DriveDreamer-Policy: A Geometry-Grounded World–Action Model for Unified Generation and Planning](drivedreamer_policy_a_geometry_grounded_world_action_model_for_unified_generatio.md)**

:   DriveDreamer-Policy 将大语言模型与轻量级生成专家统一集成，通过引入显式单目深度生成构建 3D 几何脚手架，以因果式「深度→视频→动作」信息流实现了高质量环境想象与鲁棒端到端运动规划。

**[DriveFuture: Future-Aware Latent World Models for Autonomous Driving](drivefuture_future-aware_latent_world_models_for_autonomous_driving.md)**

:   DriveFuture 针对端到端自动驾驶中潜在世界模型仅作为未来预测目标而未直接参与决策的瓶颈，提出将真实/预测的未来潜在状态显式作为扩散规划器的双重条件，配合渐进式前瞻引导（PFG）打破推理期循环依赖，在 NAVSIM-v2 navhard 榜单取得 55.5 EPDMS 的 SOTA 表现。

**[CoWorld-VLA: Thinking in a Multi-Expert World Model for Autonomous Driving](coworld-vla_thinking_in_a_multi-expert_world_model_for_autonomous_driving.md)**

:   CoWorld-VLA 构建了由语义交互、几何结构、动态演变与自车轨迹四类专家组成的潜空间世界模型思维链，并通过双流扩散分层融合规划器将多专家世界表征显式转化为连续轨迹生成的条件信号。

**[nuReasoning: A Reasoning-Centric Dataset and Benchmark for Long-Tail Autonomous Driving](nureasoning_a_reasoning-centric_dataset_and_benchmark_for_long-tail_autonomous_d.md)**

:   针对端到端自动驾驶在长尾场景中泛化能力弱的问题，本文提出了首个覆盖2万个长尾真实驾驶片段、包含空间-决策-反事实三维密集推理标注的数据集 nuReasoning 与规划评测基准，并证明推理监督能显著提升 VLA 模型的下游规划安全性。

**[UNIVERSE: Unified Video Action Models for Autonomous Driving with Flexible Mask-Modulated Modality Generation](universe_unified_video_action_models_for_autonomous_driving_with_flexible_mask-m.md)**

:   UNIVERSE 提出了一个基于单一 Diffusion Transformer 的统一视动模型，通过在共享参数中联合训练未来视频潜变量与自车轨迹 Token，并利用模态解耦可见性掩码杜绝因果泄漏，在大幅提升闭环规划与跨域泛化能力的同时实现了 4.3 倍提速的纯轨迹独立推理。

**[Learning to Drive in New Cities Without Human Demonstrations](learning_to_drive_in_new_cities_without_human_demonstrations.md)**

:   提出无需目标城市人类示范的地图自对弈多智能体强化学习迁移框架 NOMAD，利用目标城市车道级高精地图与粗粒度元信息生成交通场景，结合源城市行为克隆先验与 KL 正则化，大幅提升目标城市任务成功率与轨迹真实感并逼近专家表现。

**[Generative Scenario Rollouts for End-to-End Autonomous Driving](generative_scenario_rollouts_for_end-to-end_autonomous_driving.md)**

:   提出即插即用的 VLA 自动驾驶框架 GeRo，通过在紧凑潜空间中进行语言引导的自回归场景外推，结合时序一致性损失与多目标 GRPO 强化学习反馈，显著提升端到端长时规划鲁棒性与语义对齐能力。

**[One Step is Enough: Multi-Agent Reinforcement Learning Based on One-Step Policy Optimization for Order Dispatch on Ride-Sharing Platforms](one_step_is_enough_multi-agent_reinforcement_learning_based_on_one-step_policy_o.md)**

:   针对自动驾驶网约车订单派发中价值网络估计偏差大的难题，本文证明了同质车队在快速混合下的价值同质性，提出无需 Critic 的单轨迹 GRPO（ST-GRPO）与仅需即时群体归一化奖励的单步策略优化（OSPO），在曼哈顿与皇后区实测中以极低显存实现 SOTA 服务率与接驾效率。

**[PointForward: Feedforward Driving Reconstruction through Point-Aligned Representations](pointforward_feedforward_driving_reconstruction_through_point-aligned_representa.md)**

:   针对前馈 3D 高斯泼溅驾驶重建中逐像素预测引发的多视角几何冲突与层叠重影、以及密集流场建模动态物体导致的撕裂碎片化问题，PointForward 提出在世界空间中初始化稀疏 3D 查询以构建全局点对齐表征，结合 3D 边界框场景图将动态实例规范化并实现实例级运动传播，并通过几何与时序融合实现跨视角高度一致的单次前向动态驾驶场景重建。

**[The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset](the_road_ahead_in_autonomous_driving_the_kitscenes_multimodal_dataset.md)**

:   KITScenes Multimodal 是一个面向欧洲复杂城市道路的高保真多模态自动驾驶数据集，配备 72.5 MP 全局快门环视相机阵列、探测距离超 400 米的密集激光雷达与 4D 成像毫米波雷达，首次在公开数据集中提供覆盖 62 平方公里、具备重投影精度与完整拓扑连接的生产级 Lanelet2 高精地图，并构建了涵盖在线拓扑建图、超长距深度、横向新视角合成与地图锚定端到端驾驶的严苛基准。

**[Beyond Self-Play and Scale: A Behavior Benchmark for Generalization in Autonomous Driving](beyond_self-play_and_scale_a_behavior_benchmark_for_generalization_in_autonomous.md)**

:   针对大规模强化学习自动驾驶策略缺乏标准化评测、基准场景交互度严重匮乏以及评估交通流单一等断层问题，本文提出了 BehaviorBench 评测套件，通过跨模拟器接口连接 nuPlan、基于 WOMD 构建 1k 高交互筛选切分、并引入覆盖多驾驶风格与行为克隆的异构交通智能体，揭示了纯自博弈 RL 策略在跨行为场景下的严重过拟合缺陷，并提出了融合规则安全性与强化学习博弈能力的 PDM+PPO 强基线。

**[ReflectDrive-2: Reinforcement-Learning-Aligned Self-Editing for Discrete Diffusion Driving](reflectdrive-2_reinforcement-learning-aligned_self-editing_for_discrete_diffusio.md)**

:   ReflectDrive-2 提出了一种基于掩码离散扩散与全轨迹强化学习的自动驾驶规划器，通过目标点假设、并行离散轨迹生成与同质空间原地自编辑（AutoEdit），在全流程端到端奖励对齐下将编辑增益从 +0.3 放大至 +1.9 PDMS，以纯视觉输入在 NAVSIM 上达到 91.0 PDMS。

**[CRAFT: Counterfactual-to-Interactive Reinforcement Fine-Tuning for Driving Policies](craft_counterfactual-to-interactive_reinforcement_fine-tuning_for_driving_polici.md)**

:   针对开环端到端自动驾驶策略在闭环部署中的分布偏移难题，CRAFT 提出代理-残差（Proxy-Residual）强化微调框架，利用群体归一化的密集反事实优势作为代理信号，并结合真实闭环交互中稀疏致命事件的对偶截断残差校正与不对称 KL 自蒸馏，在 Bench2Drive 闭环评测中全面超越主流 RL 微调方法。

**[From Representational Complementarity to Dual Systems: Synergizing VLM and Vision-Only Backbones for End-to-End Driving](from_representational_complementarity_to_dual_systems_synergizing_vlm_and_vision.md)**

:   论文系统揭示了端到端自动驾驶中 VLM 与纯视觉编码器在决策层形成共享子空间但保留长尾互补特有因子的机制，并据此设计了基于轨迹评分选择的 HybridDriveVLA 与快慢协同的 DualDriveVLA 双系统架构。
