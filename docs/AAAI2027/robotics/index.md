---
title: >-
  AAAI2027 机器人/具身智能论文汇总 · 14篇论文解读
description: >-
  14篇AAAI2027的机器人/具身智能方向论文解读，涵盖多模态、机器人、导航、对抗鲁棒等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "AAAI2027"
  - "机器人/具身智能"
  - "论文解读"
  - "论文笔记"
  - "多模态"
  - "机器人"
  - "导航"
  - "对抗鲁棒"
item_list:
  - u: "a_scalable_configuration-search_framework_for_multi-agent_path_finding_with_prec/"
    t: "A Scalable Configuration-Search Framework for Multi-Agent Path Finding with Precedence Constraints"
  - u: "am-tec_action-relevant_multimodal_token_routing_via_expert_choice_in_vision-lang/"
    t: "AM-TEC: Action-Relevant Multimodal Token Routing via Expert Choice in Vision-Language-Action Models"
  - u: "beyond_joint_generation_learning_visual--action_consistency_in_world_action_mode/"
    t: "Beyond Joint Generation: Learning Visual--Action Consistency in World Action Models for Cross-Embodiment Navigation"
  - u: "beyond_visual_saliency_physical_consistency-guided_token_compression_for_robust_/"
    t: "Beyond Visual Saliency: Physical Consistency-Guided Token Compression for Robust Vision-Language-Action Models"
  - u: "checkvla_execution-time_verification_with_action-conditioned_world_model_for_lon/"
    t: "CheckVLA: Execution-Time Verification with Action-Conditioned World Model for Long-Horizon Mobile Manipulation"
  - u: "decoupling_spatial_memory_in_navigation_world_models/"
    t: "Decoupling Spatial Memory in Navigation World Models"
  - u: "di-bm_distribution-guided_expert_specialization_for_multi-task_behavior_models/"
    t: "Di-BM: Distribution-Guided Expert Specialization for Multi-Task Behavior Models"
  - u: "from_hesitation_to_decision_guiding_robotic_actions_through_introspective_attent/"
    t: "From Hesitation to Decision: Guiding Robotic Actions through Introspective Attention Dynamics"
  - u: "knowing_when_to_yield_an_anatomy_of_runtime_failure_alarms_for_chunked_diffusion/"
    t: "Knowing When to Yield: An Anatomy of Runtime Failure Alarms for Chunked Diffusion Policies"
  - u: "organizeit_compiling_generated_images_into_tidy_tabletop_arrangements/"
    t: "OrganizeIt: Compiling Generated Images into Tidy Tabletop Arrangements"
  - u: "pass-critic_a_phase-semantic_critic_with_online-to-offline_memory_for_deployed_v/"
    t: "Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies"
  - u: "spare_learning_safety-aware_shared_control_of_quadrotors/"
    t: "SPARE: Learning Safety-Aware Shared Control of Quadrotors"
  - u: "vm-vla_viewpoint-robust_monocular_vision-language-action_model_via_multi-view_re/"
    t: "VM-VLA: Viewpoint-Robust Monocular Vision-Language-Action Model via Multi-View Representation Learning"
  - u: "what_should_an_embodied_policy_model_remember_learning_policy-sufficient_memory_/"
    t: "What Should an Embodied Policy Model Remember? Learning Policy-Sufficient Memory for Non-Markovian Robotic Control"
item_total: 14
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🤖 机器人/具身智能

**🤖 AAAI2027** · **14** 篇论文解读

📌 **同领域跨会议浏览：** [🎞️ ECCV2026 (15)](../../ECCV2026/robotics/index.md) · [📷 CVPR2026 (146)](../../CVPR2026/robotics/index.md) · [🔬 ICLR2026 (162)](../../ICLR2026/robotics/index.md) · [💬 ACL2026 (11)](../../ACL2026/robotics/index.md) · [🧪 ICML2026 (53)](../../ICML2026/robotics/index.md) · [🤖 AAAI2026 (30)](../../AAAI2026/robotics/index.md)

🔥 **高频主题：** 多模态 ×4 · 机器人 ×3 · 导航 ×2 · 对抗鲁棒 ×2

**[A Scalable Configuration-Search Framework for Multi-Agent Path Finding with Precedence Constraints](a_scalable_configuration-search_framework_for_multi-agent_path_finding_with_prec.md)**

:   本文把任务进度纳入多智能体联合状态，将受阻智能体的优先级传给负责前置目标的智能体，再用惰性搜索和图重连回收局部决策的失误，使 LaCAM\*-PC 在 30 秒内解出 5,020 个标准实例的 91.7%。

**[AM-TEC: Action-Relevant Multimodal Token Routing via Expert Choice in Vision-Language-Action Models](am-tec_action-relevant_multimodal_token_routing_via_expert_choice_in_vision-lang.md)**

:   AM-TEC 保留视觉-语言-动作模型的全序列处理通路，把额外的前馈计算投给与操作更相关的视觉和触觉 token，在长程仿真与真机操作中均优于匹配的稠密基线。

**[Beyond Joint Generation: Learning Visual--Action Consistency in World Action Models for Cross-Embodiment Navigation](beyond_joint_generation_learning_visual--action_consistency_in_world_action_mode.md)**

:   NaviX-WAM 先通过稀疏锚点学习补全成对的画面与动作，再用无锚点样本内的轨迹对齐奖励做后训练，让两种输出更常描述同一段运动，并在 OpenFly 未见场景上把成功率从基线的 26.2% 提高到 64.3%。

**[Beyond Visual Saliency: Physical Consistency-Guided Token Compression for Robust Vision-Language-Action Models](beyond_visual_saliency_physical_consistency-guided_token_compression_for_robust_.md)**

:   PCP 用上一条已执行动作的图像投影、时空变化和指令语义共同挑选视觉 token，在 LIBERO 上只保留 30% 的视觉 token 时，干净成功率为 97.2%，推理延迟从 121.42 ms 降到 80.41 ms。

**[CheckVLA: Execution-Time Verification with Action-Conditioned World Model for Long-Horizon Mobile Manipulation](checkvla_execution-time_verification_with_action-conditioned_world_model_for_lon.md)**

:   CheckVLA 在机械臂执行动作块时检查真实观测是否符合已下发动作的预测后果，只在有偏离证据时重写仍来得及替换的后缀，在 RoboCasa365 仿真中以相近的策略调用量将平均成功率从周期重规划的 27.6% 提高到 36.1%。

**[Decoupling Spatial Memory in Navigation World Models](decoupling_spatial_memory_in_navigation_world_models.md)**

:   DS-NWM 用对抗位姿探针抑制共享世界模型中容易解码的场景位置线索，在 Habitat 的未见室内场景中改善动作条件下的视图预测，并将图像目标导航成功率从 43% 提升至 55%。

**[Di-BM: Distribution-Guided Expert Specialization for Multi-Task Behavior Models](di-bm_distribution-guided_expert_specialization_for_multi-task_behavior_models.md)**

:   Di-BM 用扩散专家在示范上的去噪误差学习各自偏好的观测分布，再复用这些分布为专家分配训练样本和选择推理专家，在 RoboTwin 2.0 和真机多任务操作中分别取得 0.76 和 0.86 的最高报告平均成功率。

**[From Hesitation to Decision: Guiding Robotic Actions through Introspective Attention Dynamics](from_hesitation_to_decision_guiding_robotic_actions_through_introspective_attent.md)**

:   IAG 用冻结的视觉语言动作模型自身的注意力分布构造梯度，在生成时修正动作隐变量，使扩散版 π0.5 的 LIBERO 平均成功率从 96.9% 升到 98.4%，并在 SO101 的单项实机闭环任务中将成功率从 60.0% 提到 85.0%。

**[Knowing When to Yield: An Anatomy of Runtime Failure Alarms for Chunked Diffusion Policies](knowing_when_to_yield_an_anatomy_of_runtime_failure_alarms_for_chunked_diffusion.md)**

:   本文审计冻结的分块扩散策略：固定重规划时刻后，强 Push-T 的早期失效判别有限；告警能在日志中筛出成功率更高的保留轨迹，但所测告警触发重采样未带来统计上可检出的成功率提升。

**[OrganizeIt: Compiling Generated Images into Tidy Tabletop Arrangements](organizeit_compiling_generated_images_into_tidy_tabletop_arrangements.md)**

:   OrganizeIt 把生成的整洁预览编译为机器人可以执行的摆放方案，将物体间关系和几何测量合在一起；在 1,000 场景的模拟基准上，与任一单通道变体配对比较时，完整系统的整洁度胜率减负率均至少为 32.9 个百分点。

**[Pass-Critic: A Phase-Semantic Critic with Online-to-Offline Memory for Deployed Vision-Language-Action Policies](pass-critic_a_phase-semantic_critic_with_online-to-offline_memory_for_deployed_v.md)**

:   Pass-Critic 根据操作任务的当前阶段核验冻结视觉语言动作（VLA）策略提出的动作块，以校准门控选择替代动作，并用同任务双记忆复用执行经验；在 RoboTwin 2.0 上，无记忆版本比贪心解码高 15.0 个百分点，另一组匹配的顺序实验中记忆再带来 2.1 个百分点。

**[SPARE: Learning Safety-Aware Shared Control of Quadrotors](spare_learning_safety-aware_shared_control_of_quadrotors.md)**

:   SPARE 在模拟四旋翼遥操作中保留操作者的速度指令作为基准，用风险感知的残差策略提供局部避碰辅助；在 600 次配对测试中，完整系统的成功率为 88.0%。

**[VM-VLA: Viewpoint-Robust Monocular Vision-Language-Action Model via Multi-View Representation Learning](vm-vla_viewpoint-robust_monocular_vision-language-action_model_via_multi-view_re.md)**

:   VM-VLA 用合成视角、跨视角重建和粗粒度相机位姿监督训练单目桌面操作策略，在不增加测试相机或输入相机位姿的情况下，将 LIBERO 四套任务的新视角平均成功率提升至 77.3%，对照中最高为 18.4%。

**[What Should an Embodied Policy Model Remember? Learning Policy-Sufficient Memory for Non-Markovian Robotic Control](what_should_an_embodied_policy_model_remember_learning_policy-sufficient_memory_.md)**

:   策略充分记忆（Policy-Sufficient Memory，PSM）用动作预测训练一组在线更新的固定容量记忆槽，在 RMBench 仿真中把 Diffusion Policy 和 Mem-0 的平均成功率分别从 5.8% 提至 26.6%、从 39.2% 提至 48.2%，并把 Mem-0 的真机平均成功率从 19.2% 提至 27.5%。
