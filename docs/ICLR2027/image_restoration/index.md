---
title: >-
  ICLR2027 图像恢复论文汇总 · 11篇论文解读
description: >-
  11篇ICLR2027的图像恢复方向论文解读，涵盖超分辨率、扩散模型等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "图像恢复"
  - "论文解读"
  - "论文笔记"
  - "超分辨率"
  - "扩散模型"
item_list:
  - u: "bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag/"
    t: "BAM! Bayesian Anything Model: a foundation model for generative computational imaging"
  - u: "generative_refocusing_flexible_defocus_control_from_a_single_image/"
    t: "Generative Refocusing: Flexible Defocus Control from a Single Image"
  - u: "getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam/"
    t: "Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling"
  - u: "jld_perceptual_distance_through_a_jacobian_lens/"
    t: "JLD: Perceptual Distance through a Jacobian Lens"
  - u: "livin_on_a_prior_likelihood_score_approximation_for_inverse_problems/"
    t: "Livin' on a Prior: Likelihood Score Approximation for Inverse Problems"
  - u: "lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble/"
    t: "LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems"
  - u: "mambavf_state_space_model_for_efficient_video_fusion/"
    t: "MambaVF: State Space Model for Efficient Video Fusion"
  - u: "reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da/"
    t: "Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data"
  - u: "relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re/"
    t: "RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution"
  - u: "super-resolution_in_the_right_latent_space_a_frozen_vision-foundation_substrate/"
    t: "Super-Resolution in the Right Latent Space: A Frozen Vision-Foundation Substrate"
  - u: "super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators/"
    t: "Super-Resolving Unseen Hyperspectral Sensors at Any Scale via Spatial Operators"
item_total: 11
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🖼️ 图像恢复

**🔬 ICLR2027** · **11** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (5)](../../AAAI2027/image_restoration/index.md) · [🧠 NeurIPS2026 (34)](../../NeurIPS2026/image_restoration/index.md) · [🎞️ ECCV2026 (78)](../../ECCV2026/image_restoration/index.md) · [📷 CVPR2026 (140)](../../CVPR2026/image_restoration/index.md) · [🔬 ICLR2026 (62)](../../ICLR2026/image_restoration/index.md) · [🧪 ICML2026 (21)](../../ICML2026/image_restoration/index.md)

🔥 **高频主题：** 超分辨率 ×2

**[BAM! Bayesian Anything Model: a foundation model for generative computational imaging](bam_bayesian_anything_model_a_foundation_model_for_generative_computational_imag.md)**

:   本文提出仅 36M 参数的物理感知计算成像基础模型 BAM，将算子条件化的 RAM 骨干升级为条件流映射，在推理时直接输入物理前向算子即可用 3 步完成高质量贝叶斯后验采样，在多个线性与弱非线性逆问题上以极低计算成本超越专用模型与零样本扩散求解器。

**[Generative Refocusing: Flexible Defocus Control from a Single Image](generative_refocusing_flexible_defocus_control_from_a_single_image.md)**

:   本文提出两阶段扩散框架 Generative Refocusing（GenRefocus），将单图重对焦解耦为全清晰去模糊（DeblurNet）与可控散景合成（BokehNet），并通过补全真实散景数据集的缺失监督信号，在去模糊、散景合成和重对焦基准上全面领先，同时支持自定义光圈形状编辑。

**[Getting Your Guidance Weights Right in diffusion and flow-matching posterior sampling](getting_your_guidance_weights_right_in_diffusion_and_flow-matching_posterior_sam.md)**

:   本文提出了一种离线贪心引导权重校准策略 SIMCA，将免训练扩散模型与流匹配逆问题求解中每步的先验与观测引导权重优化归约为 $2\times 2$ 线性最小二乘问题，仅需单个小批量轨迹即可显著超越现有 SOTA 方法，并支持扩散采样步数从 1000 步降至 50 步而不明显掉点。

**[JLD: Perceptual Distance through a Jacobian Lens](jld_perceptual_distance_through_a_jacobian_lens.md)**

:   本文提出雅可比透镜距离（JLD），仅用 100 张无标注自然图像在 35 秒内从冻结视觉编码器（DINOv2-S）的输出雅可比中提取固定敏感度投影矩阵，将深层语义敏感性回传至浅层 patch 特征，在无需人工评分标注的情况下于四大标准图像感知基准上取得 0.926 平均 SRCC 的 SOTA 表现，且在分辨率翻倍时几乎无性能衰减。

**[Livin' on a Prior: Likelihood Score Approximation for Inverse Problems](livin_on_a_prior_likelihood_score_approximation_for_inverse_problems.md)**

:   本文提出 Likelihood Score Approximation (LSA)，在冻结预训练无条件生成先验的前提下，仅用少量真实配对样本或先验自生成样本学习一个独立轻量的似然分数近似网络，在语音与图像逆问题上以低至数十分之一的函数评估次数超越主流后验采样与低数据适配方法，并支持训练后免重训的先验热替换。

**[LyapuFlow: Controlling Generative Flows with Lyapunov Feedback for Inverse Problems](lyapuflow_controlling_generative_flows_with_lyapunov_feedback_for_inverse_proble.md)**

:   本文提出基于李雅普诺夫反馈控制的测试时生成流控制器 LyapuFlow，通过在每个采样步对预测终端样本评估约束能量并施加受信任域约束的闭式最小范数反馈，在偏微分方程物理约束生成和潜空间图像逆问题上同时提升了样本保真度与约束满足度。

**[MambaVF: State Space Model for Efficient Video Fusion](mambavf_state_space_model_for_efficient_video_fusion.md)**

:   本文提出首个基于状态空间模型（SSM）的无光流统一视频融合框架 MambaVF，通过互状态融合编码器与八向时空双向扫描替代光流估计与特征扭曲，在 VF-Bench 四大任务上达到或超越 UniVF 的融合质量，同时仅需 5.7% 参数量与 13.4% FLOPs，推理提速 2.1 倍。

**[Reconstruction-Aware Distribution Matching for Inverse Problems with Unpaired Data](reconstruction-aware_distribution_matching_for_inverse_problems_with_unpaired_da.md)**

:   本文在非配对数据的显式前向算子学习中引入基于可微即插即用重建器（DPIR）的干净侧分布匹配损失，弥补了纯退化侧匹配对强衰减频率不敏感的理论缺陷，在空间均匀模糊、实测色差 PSF 场标定、盲超分辨率和真实镜头标定上显著提升了算子估计与重建质量。

**[RelayVSR: Large-Small Model Collaboration for Efficient Real-World Video Super-Resolution](relayvsr_large-small_model_collaboration_for_efficient_real-world_video_super-re.md)**

:   RelayVSR 让大生成模型只负责稀疏关键帧的隐空间参考生成，再由轻量级双记忆视频 Transformer 逐帧复用参考与近期时序上下文完成全视频超分，并通过视频感知强化学习（VARO）弥合大小模型协同鸿沟，在单张 A100 上以 29.29 FPS 和 13.82 GB 峰值显存实现高质量 1080p 4× 流式超分。

**[Super-Resolution in the Right Latent Space: A Frozen Vision-Foundation Substrate](super-resolution_in_the_right_latent_space_a_frozen_vision-foundation_substrate.md)**

:   本文提出 RAESR，放弃传统的像素空间与 VAE 潜空间，直接以冻结 DINOv3-L 23 层融合特征作为潜空间基底，仅靠一个 415M 参数的 ViT 解码器与多层 DINOv3-B 相对论判别器实现单步真实世界超分，在 RealSR、DRealSR、LSDIR 和 DIV2K-Val 上取得当前最优的保真度-感知质量与效率-质量权衡，单张 $512\times 512$ 图像在单卡 H20 上仅需 37.2 ms。

**[Super-Resolving Unseen Hyperspectral Sensors at Any Scale via Spatial Operators](super-resolving_unseen_hyperspectral_sensors_at_any_scale_via_spatial_operators.md)**

:   本文提出 OmniHSR，放弃直接预测高分辨率光谱值，转而利用跨光谱映射与连续算子场重建预测波段共享的局部空间算子，仅在 31 波段 ARAD 数据集上训练 0.538M 参数即可在 6 个未见传感器与 $\times 2$ 至 $\times 48$ 任意尺度上实现零样本 SOTA，推理速度最高提升 36.5 倍。
