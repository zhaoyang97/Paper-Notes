---
title: >-
  ICLR2027 视频生成论文汇总 · 19篇论文解读
description: >-
  19篇ICLR2027的视频生成方向论文解读，涵盖视频生成、扩散模型、目标跟踪、对抗鲁棒、动态场景、时序预测等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "视频生成"
  - "论文解读"
  - "论文笔记"
  - "扩散模型"
  - "目标跟踪"
  - "对抗鲁棒"
  - "动态场景"
  - "时序预测"
item_list:
  - u: "can_video_world_models_track_unobserved_world_states/"
    t: "Can Video World Models Track Unobserved World States?"
  - u: "enhancing_autoregressive_video_generation_via_representation_adversarial_distill/"
    t: "Enhancing Autoregressive Video Generation via Representation Adversarial Distillation"
  - u: "geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c/"
    t: "Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation"
  - u: "l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory/"
    t: "L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory"
  - u: "labinstruct_benchmarking_situated_instructional_video_generation_for_lab_procedu/"
    t: "LabInstruct: Benchmarking Situated Instructional Video Generation for Lab Procedures"
  - u: "learning_the_4d_world_through_point_trajectory_forecasting/"
    t: "Learning the 4D World through Point Trajectory Forecasting"
  - u: "memento_reconstruct_to_remember_for_consistent_long_video_generation/"
    t: "Memento: Reconstruct to Remember for Consistent Long Video Generation"
  - u: "merope_metric_rotary_position_embedding_for_camera-controlled_video_generation/"
    t: "MeRoPE: Metric Rotary Position Embedding for Camera-Controlled Video Generation"
  - u: "moviedit_long-form_multi-shot_video_editing_made_easy/"
    t: "MoviEdit: Long-form Multi-Shot Video Editing Made Easy"
  - u: "orbia_do_generated_videos_form_a_consistent_3d_world/"
    t: "Orbia: Do Generated Videos Form a Consistent 3D World?"
  - u: "parallel_decoding_distillation_for_fast_image_and_video_generation/"
    t: "Parallel Decoding Distillation for Fast Image and Video Generation"
  - u: "pdmd_projected_distribution_matching_distillation_for_video_diffusion_models/"
    t: "PDMD: Projected Distribution Matching Distillation for Video Diffusion Models"
  - u: "phizero_a_world_model_built_around_physical_language/"
    t: "PhiZero: A World Model Built Around Physical Language"
  - u: "proxy2world_learning_to_generate_worlds_from_lightweight_proxies_without_seeing_/"
    t: "Proxy2World: Learning to Generate Worlds from Lightweight Proxies without Seeing Them"
  - u: "the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video/"
    t: "The Missing Temporal Link: Temporal Context Routing for Script-Driven Audio-Video Generation"
  - u: "video_diffusion_avatars_taming_video_diffusion_models_into_controllable_3d_avata/"
    t: "Video Diffusion Avatars: Taming Video Diffusion Models into Controllable 3D Avatars"
  - u: "vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re/"
    t: "VR-JEPA: Learning Contrastive-State Latent Guidance for Generation-based Video Reasoning"
  - u: "wbench_a_comprehensive_multi-turn_benchmark_for_interactive_world_model_evaluati/"
    t: "WBench: A Comprehensive Multi-turn Benchmark for Interactive World Model Evaluation"
  - u: "welike2party_in-context_motion_transfer_for_multi-human_image_animation/"
    t: "WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation"
item_total: 19
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎬 视频生成

**🔬 ICLR2027** · **19** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (5)](../../AAAI2027/video_generation/index.md) · [🧠 NeurIPS2026 (90)](../../NeurIPS2026/video_generation/index.md) · [💬 EMNLP2026 (1)](../../EMNLP2026/video_generation/index.md) · [🎞️ ECCV2026 (179)](../../ECCV2026/video_generation/index.md) · [📷 CVPR2026 (188)](../../CVPR2026/video_generation/index.md) · [🔬 ICLR2026 (99)](../../ICLR2026/video_generation/index.md)

🔥 **高频主题：** 视频生成 ×7 · 扩散模型 ×2

**[Can Video World Models Track Unobserved World States?](can_video_world_models_track_unobserved_world_states.md)**

:   本文通过将 $S_5$ 群置换问题渲染为动作条件视觉「猜球游戏（Shell Game）」，证明仅靠像素级扩散目标训练的主流视频主干无法外推追踪不可见世界状态，并系统揭示了「可原地覆写状态 + 足够表达力的更新规则」的两种可行机制：负特征值线性注意力（GDN-neg 在 30 步交换上达 95% 准确率）与非线性快权重测试时训练（LaCT8 在 20 步交换上达 98% 准确率）。

**[Enhancing Autoregressive Video Generation via Representation Adversarial Distillation](enhancing_autoregressive_video_generation_via_representation_adversarial_distill.md)**

:   本文提出表示空间对抗蒸馏框架 Radian，在 on-policy 分布匹配蒸馏（DMD）之外引入基于冻结视觉基础模型（DINOv2）多尺度解码帧特征的真实数据对抗监督，在不改变推理架构和采样步数的前提下，在 Wan2.1-1.3B 的 4 步分块、1 步逐帧及 60 秒长视频生成上均取得最优画质与时序稳定性（4 步 VBench Total 0.8444、VideoAlign Total 0.8033，60 秒 VBench-Long Total 0.8041）。

**[Geometry as Address: Routing Attention to Visual Memory for Long-Horizon Camera-Controlled Video Generation](geometry_as_address_routing_attention_to_visual_memory_for_long-horizon_camera-c.md)**

:   本文提出 GEAR 框架，将逐帧 3D 几何仅作为历史视觉潜变量的 token 级「寻址工具」而非持久化场景记忆，结合隐形八叉树可见性过滤与稀疏几何对应注意力（GCA），在冻结的 Wan2.1-14B 主干上以仅 1.9% 的额外参数实现了长达分钟级、相机轨迹误差（ATE）较最强基线降低 80.3% 且重访高度一致的视频生成。

**[L3G-World: Real-Time Infinite World Generation with Latent 3D Gaussian Memory](l3g-world_real-time_infinite_world_generation_with_latent_3d_gaussian_memory.md)**

:   本文提出潜空间 3D 高斯记忆（L3G）与自回归世界生成框架 L3G-World，通过自适应新增与残差精炼让记忆规模仅随场景范围增长，并在每个高斯中直接存储 VAE 潜特征以跳过 RGB 重编码，结合少步蒸馏在单张 H100 上实现了 9.02 FPS 实时、长程空间一致的世界视频生成。

**[LabInstruct: Benchmarking Situated Instructional Video Generation for Lab Procedures](labinstruct_benchmarking_situated_instructional_video_generation_for_lab_procedu.md)**

:   本文提出面向真实实验室操作的情境化教学视频生成基准 LabInstruct（含 5 学科 204 个双层级任务及 3,229 条专家核验检查项），并用三层解耦过程感知协议评测了 8 个主流图生视频模型，揭示出当前模型“视觉逼真但过程完成度低”的核心短板（全量人类评测最高综合分仅 44.3）。

**[Learning the 4D World through Point Trajectory Forecasting](learning_the_4d_world_through_point_trajectory_forecasting.md)**

:   本文提出多视角视频-点世界模型 VPM（Video-Point Model），在条件生成任意未来视角视频的同时联合预测场景中持久 3D 点的未来轨迹，并配套构建了 VPM-Data 数据集与 VP-WorldBench 评测基准；显式 3D 点运动监督在所有仿真与真实基准上同时提升了视频生成保真度、跨视角几何一致性以及动作扩展版的机器人操作成功率。

**[Memento: Reconstruct to Remember for Consistent Long Video Generation](memento_reconstruct_to_remember_for_consistent_long_video_generation.md)**

:   Memento 提出以「从记忆重建主体」作为显式辅助监督，并结合双路解耦记忆库与无代词主体感知数据管线，在基于 Wan2.2 14B 的自回归多镜头长视频生成中显著提升了跨镜头与跨场景的主体一致性，并可扩展至 5 分钟级叙事视频合成。

**[MeRoPE: Metric Rotary Position Embedding for Camera-Controlled Video Generation](merope_metric_rotary_position_embedding_for_camera-controlled_video_generation.md)**

:   本文提出了一种严格保范的相对相机位置编码 MeRoPE，通过按查询相机分组、将射线局部旋转、原始度量平移与球面极线视差锚点解耦为正交旋转块，在保留真实物理尺度的同时彻底消除大基线场景下的注意力对数与特征范数爆炸，在 nuScenes 和 PanShot 基准上均取得了最佳的旋转-平移联合一致性。

**[MoviEdit: Long-form Multi-Shot Video Editing Made Easy](moviedit_long-form_multi-shot_video_editing_made_easy.md)**

:   MoviEdit 提出了一套覆盖配对数据生成、级联双向-自回归扩散建模与评测基准的端到端长视频多镜头编辑框架，在文本引导（V2V）和任意帧参考引导（IV2V）编辑上大幅超越现有开源模型并达到闭源商业前沿水平，同时将 15 秒 540p 视频去噪延迟压缩至 11.8 秒。

**[Orbia: Do Generated Videos Form a Consistent 3D World?](orbia_do_generated_videos_form_a_consistent_3d_world.md)**

:   本文提出面向交互式视频世界模型与文/图生视频模型的 3D 一致性评测基准 Orbia，通过 720 个带配准参考与可控重访的室内外用例及三维度六层级指标，系统评测 27 个模型在短时与一分钟长程探索中的空间一致性与遗忘问题。

**[Parallel Decoding Distillation for Fast Image and Video Generation](parallel_decoding_distillation_for_fast_image_and_video_generation.md)**

:   本文提出并行解码蒸馏（PDD），通过让共享骨干接多组线性输出头在单次前向中同时预测连续多个时间区间的平均速度，并用纯回归式的在策略（on-policy）损失对齐教师的 Runge-Kutta 步进，从而无需 VSD/GAN 损失、JVP 或有限差分即可将大规模图像与视频流模型蒸馏为 4-8 步可变 NFE 生成器，在 Wan2.1、LTX-2.3 和 Qwen-Image 上达到 SOTA 质量并显著保留样本多样性与动态幅度。

**[PDMD: Projected Distribution Matching Distillation for Video Diffusion Models](pdmd_projected_distribution_matching_distillation_for_video_diffusion_models.md)**

:   本文提出 Projected Distribution Matching Distillation（PDMD），仅需对 DMD 学生更新做一行代码改动——将更新方向在学生-评论家端点残差上的平行分量投影剔除，在不引入任何额外网络、损失或前向开销的前提下显著抑制视频扩散蒸馏中的评论家误差与过饱和退化，在 Wan2.1（VBench 83.73）和 MiniMax-H3 音视频联合生成（VideoGen-Eval 83.17）4-NFE 蒸馏上全面超越基线。

**[PhiZero: A World Model Built Around Physical Language](phizero_a_world_model_built_around_physical_language.md)**

:   PhiZero 通过自监督学习将视频中的物理世界状态转移压缩为紧凑的离散「物理语言」序列，并采用「先推理、后渲染」范式（VLM 自回归预测物理语言 + 预训练扩散解码器渲染未来视频），在多项物理视频生成与物理理解基准上超越 Wan2.2-14B、Cosmos3-Super 等强基线，并支持动作条件模拟与零样本跨本体/虚实迁移。

**[Proxy2World: Learning to Generate Worlds from Lightweight Proxies without Seeing Them](proxy2world_learning_to_generate_worlds_from_lightweight_proxies_without_seeing_.md)**

:   Proxy2World 仅用带相机位姿的普通 RGBD 视频联合学习深度到 RGB 与联合 RGBD 两种流匹配生成能力，并在推理阶段通过「先代理深度锚定、后联合 RGBD 精修」的混合去噪策略，无需任何配对的代理-视频训练数据即可将粗糙轻量场景代理转化为结构对齐且视觉细腻的动态世界视频，在新建基准 ProxyBench 上取得人工偏好第一名与 77.96% 的精修胜率。

**[The Missing Temporal Link: Temporal Context Routing for Script-Driven Audio-Video Generation](the_missing_temporal_link_temporal_context_routing_for_script-driven_audio-video.md)**

:   本文提出无参数的时序上下文路由机制（Temporal Context Routing, TCR）与由粗到精的多镜头剧本数据构建管线，将结构化剧本中每个镜头与对白的起止时间显式映射到音视频共享时间轴上的交叉注意力 logits 中，在 200 条测试剧本上将镜头边界平均绝对误差（Shot Boundary MAE）较最强开源基线 LTX-2.3 降低 96%（从 1.11 s 降至 0.042 s），同时将对白时间准确率（Dialogue Acc@0.5s）从 28.3% 提升至 84.1%。

**[Video Diffusion Avatars: Taming Video Diffusion Models into Controllable 3D Avatars](video_diffusion_avatars_taming_video_diffusion_models_into_controllable_3d_avata.md)**

:   本文提出 Video Diffusion Avatars（VDA），不再构建显式 3DGS 资产或依赖 3DMM 表情参数，而是通过表情解耦、Plücker 射线着色的代理网格与公开多视角相机三元组微调，将预训练视频扩散模型 WAN-Animate-14B 直接驯化为可独立控制视角、上半身姿态与细腻表情的单图 3D 虚拟人，在 BecomingLit 上将人脸 LPIPS 降低 29%、感知视频质量 JOD 提升 66%。

**[VR-JEPA: Learning Contrastive-State Latent Guidance for Generation-based Video Reasoning](vr-jepa_learning_contrastive-state_latent_guidance_for_generation-based_video_re.md)**

:   本文提出 VR-JEPA，通过局部对比状态学习（LCL）与技能路由混合专家（SR-MoE）将 V-JEPA 潜空间预测器对齐到视觉推理逻辑，并用其自回归预测的潜轨迹引导 Wan2.2 视频生成模型，在 VBVR-Pro-Bench 上将任务成功率从 50.3% 提升至 56.0%（相对提升 11.33%）。

**[WBench: A Comprehensive Multi-turn Benchmark for Interactive World Model Evaluation](wbench_a_comprehensive_multi-turn_benchmark_for_interactive_world_model_evaluati.md)**

:   WBench 构建了包含 289 个多轮交互案例（1,058 轮交互）与 22 项自动指标的交互式视频世界模型评测基准，通过统一文本、6-DoF 相机位姿与离散动作接口对 20 个主流模型完成跨范式诊断，揭示了渲染质量、导航控制、长期一致性与物理规律尚未在单一模型中统一。

**[WeLike2Party! In-Context Motion Transfer for Multi-Human Image Animation](welike2party_in-context_motion_transfer_for_multi-human_image_animation.md)**

:   本文提出多人图像动画框架 WeLike2Party (WL2P)，无需推理时提取姿态或网格，直接将参考图像与驱动视频作为上下文输入视频扩散 Transformer，并借助参考非对称旋转位置编码 (RARC)、身份绑定监督 (IBS) 与 14.4K 跨身份合成视频对数据集 MotionTwin，在多人严重遮挡场景下显著提升主体视觉保真度与身份-运动绑定准确率。
