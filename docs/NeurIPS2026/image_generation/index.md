---
title: >-
  NeurIPS2026 图像生成论文汇总 · 59篇论文解读
description: >-
  59篇NeurIPS2026的图像生成方向论文解读，涵盖扩散模型、图像编辑、强化学习、对齐/RLHF、域适应、Agent等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想。
tags:
  - "NeurIPS2026"
  - "图像生成"
  - "论文解读"
  - "论文笔记"
  - "扩散模型"
  - "图像编辑"
  - "强化学习"
  - "对齐/RLHF"
  - "域适应"
  - "Agent"
item_list:
  - u: "generative_modeling_via_drifting/"
    t: "Generative Modeling via Drifting"
  - u: "representation_fréchet_loss_for_visual_generation/"
    t: "Representation Fréchet Loss for Visual Generation"
  - u: "strong_stochastic_flow_maps/"
    t: "Strong Stochastic Flow Maps"
  - u: "tessellations_of_semi-discrete_flow_matching/"
    t: "Tessellations of Semi-Discrete Flow Matching"
  - u: "paretoslider_diffusion_models_post-training_for_continuous_reward_control/"
    t: "ParetoSlider: Diffusion Models Post-Training for Continuous Reward Control"
  - u: "l2p_unlocking_latent_potential_for_pixel_generation/"
    t: "L2P: Unlocking Latent Potential for Pixel Generation"
  - u: "spherical_flows_for_sampling_categorical_data/"
    t: "Spherical Flows for Sampling Categorical Data"
  - u: "x2hdr_hdr_image_generation_in_a_perceptually_uniform_space/"
    t: "X2HDR: HDR Image Generation in a Perceptually Uniform Space"
  - u: "efficient_adjoint_matching_for_fine-tuning_diffusion_models/"
    t: "Efficient Adjoint Matching for Fine-tuning Diffusion Models"
  - u: "flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod/"
    t: "Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models"
  - u: "flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models/"
    t: "Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models"
  - u: "improved_baselines_with_representation_autoencoders/"
    t: "Improved Baselines with Representation Autoencoders"
  - u: "diffusion_guidance_is_a_controllable_policy_improvement_operator/"
    t: "Diffusion Guidance Is a Controllable Policy Improvement Operator"
  - u: "diffusion_models_without_classifier-free_guidance/"
    t: "Diffusion Models without Classifier-free Guidance"
  - u: "gen-searcher_reinforcing_agentic_search_for_image_generation/"
    t: "Gen-Searcher: Reinforcing Agentic Search for Image Generation"
  - u: "equilibrium_matching_generative_modeling_with_implicit_energy-based_models/"
    t: "Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models"
  - u: "pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers/"
    t: "PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers"
  - u: "d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus/"
    t: "D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models"
  - u: "genevolve_self-evolving_image_generation_agents_via_tool-orchestrated_visual_exp/"
    t: "GenEvolve: Self-Evolving Image Generation Agents via Tool-Orchestrated Visual Experience Distillation"
  - u: "optimal_convergence_analysis_of_ddpm_for_general_distributions/"
    t: "Optimal Convergence Analysis of DDPM for General Distributions"
  - u: "reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m/"
    t: "Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models"
  - u: "uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re/"
    t: "Uniform Diffusion Models revisited: Leave-One-Out Denoiser and Absorbing State Reformulation"
  - u: "pid_fast_and_high-resolution_latent_decoding_with_pixel_diffusion/"
    t: "PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion"
  - u: "what_matters_for_diffusion-friendly_latent_manifold_prior-aligned_autoencoders_f/"
    t: "What Matters for Diffusion-Friendly Latent Manifold? Prior-Aligned Autoencoders for Latent Diffusion"
  - u: "revisiting_diffusion_model_predictions_through_dimensionality/"
    t: "Revisiting Diffusion Model Predictions Through Dimensionality"
  - u: "how_diffusion_models_memorize/"
    t: "How Diffusion Models Memorize"
  - u: "mind_monge_inception_distance_for_generative_models_evaluation/"
    t: "MIND: Monge Inception Distance for Generative Models Evaluation"
  - u: "diffratio_training_one-step_diffusion_models_without_teacher_supervision/"
    t: "DiffRatio: Training One-Step Diffusion Models Without Teacher Supervision"
  - u: "megastyle_constructing_diverse_and_scalable_style_dataset_via_consistent_text-to/"
    t: "MegaStyle: Constructing Diverse and Scalable Style Dataset via Consistent Text-to-Image Style Mapping"
  - u: "temporal_alignment_guidance_on-manifold_sampling_in_diffusion_models/"
    t: "Temporal Alignment Guidance: On-manifold Sampling in Diffusion Models"
item_total: 59
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🎨 图像生成

**🧠 NeurIPS2026** · **59** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (34)](../../ICLR2027/image_generation/index.md) · [🤖 AAAI2027 (9)](../../AAAI2027/image_generation/index.md) · [🎞️ ECCV2026 (56)](../../ECCV2026/image_generation/index.md) · [📷 CVPR2026 (495)](../../CVPR2026/image_generation/index.md) · [🔬 ICLR2026 (355)](../../ICLR2026/image_generation/index.md) · [💬 ACL2026 (5)](../../ACL2026/image_generation/index.md)

🔥 **高频主题：** 扩散模型 ×25 · 图像编辑 ×3 · 强化学习 ×3 · 对齐/RLHF ×2 · 域适应 ×2

**[Generative Modeling via Drifting](generative_modeling_via_drifting.md)**

:   本文提出漂移模型（Drifting Models），跳出扩散/流动模型在推理端迭代求解的范式，将分布推进过程转移到训练期动态演化，借助反对称漂移场驱动生成样本趋向真实数据平衡态，实现了原生的高质量单步（1-NFE）图像生成。

**[Representation Fréchet Loss for Visual Generation](representation_fréchet_loss_for_visual_generation.md)**

:   通过解耦 Fréchet 距离统计估计所需的大样本群体与单步反向传播的梯度计算批次，提出无需对抗训练与教师蒸馏的特征空间 FD-loss，不仅大幅提升单步图像生成质量，还能直接将多步去噪模型重塑为高保真度单步生成器。

**[Strong Stochastic Flow Maps](strong_stochastic_flow_maps.md)**

:   强随机流映射（Strong Stochastic Flow Maps, SSFM）用可拼接的移位勒让德系数和半群自蒸馏，在给定布朗驱动的条件下用少量网络调用近似加性噪声随机微分方程（SDE）的解，并在两项图像实验中取得优于所报告弱随机基线的 FID。

**[Tessellations of Semi-Discrete Flow Matching](tessellations_of_semi-discrete_flow_matching.md)**

:   在标准高斯源、等权有限目标和独立耦合下，论文证明精确半离散流匹配的终端分配胞元开且单连通（若逆流中心在胞元内，则同胚于开球），并用二维四点反例揭示它与二次代价最优传输在凸性、边界、有界性和邻接上的差异，以及终端映射可能非单调。

**[ParetoSlider: Diffusion Models Post-Training for Continuous Reward Control](paretoslider_diffusion_models_post-training_for_continuous_reward_control.md)**

:   ParetoSlider 用连续偏好向量和逐奖励优势标准化对流匹配模型做多目标后训练，使单个模型无需重训就能在推理时沿学到的近似帕累托前沿调节奖励折中。

**[L2P: Unlocking Latent Potential for Pixel Generation](l2p_unlocking_latent_potential_for_pixel_generation.md)**

:   L2P 在 8 张 GPU 上用源模型合成的图像训练像素接口、保留扩散主干，在 1K 上取得 86.00 的 DPG-Bench 分数（源模型为 84.86），并用真实高分辨率数据训练原生 4K 版本。

**[Spherical Flows for Sampling Categorical Data](spherical_flows_for_sampling_categorical_data.md)**

:   针对离散序列生成中欧氏连续流存在的模长漂移与维度缩放问题，本文在单位球面 $\mathbb{S}^{d-1}$ 上构建以 von Mises-Fisher（vMF）分布为条件路径的流模型，利用径向对称性将连续性方程化简为一维标量 ODE 并推导解析分数，单模型统一了 ODE、SDE 与预测-校正采样。

**[X2HDR: HDR Image Generation in a Perceptually Uniform Space](x2hdr_hdr_image_generation_in_a_perceptually_uniform_space.md)**

:   X2HDR 用 PU21 编码 HDR/RAW 图像；在配对帧实验中，冻结的 LDR VAE 重建 PU21 编码 HDR 的保真度接近、但不等同于 LDR。该框架只微调去噪器的 LoRA，分别实现文本到 HDR 生成和单张 RAW 到 HDR 重建。

**[Efficient Adjoint Matching for Fine-tuning Diffusion Models](efficient_adjoint_matching_for_fine-tuning_diffusion_models.md)**

:   EAM 重设随机最优控制的参考漂移与终端代价，省去训练中的完整随机轨迹和反向伴随模拟。理想设定下它保留同一最优受控路径分布；在所测配置中，GPU 小时为标准 AM 基线的四分之一。

**[Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models](flow-dppo_divergence_proximal_policy_optimization_for_flow-based_generative_mod.md)**

:   Flow-DPPO 用无需额外模型前向的闭式高斯 KL 度量去噪策略偏移，以非对称掩码替代 PPO 比率截断，并在图像实验中改善了样本复用。

**[Flow-DPPO: Divergence Proximal Policy Optimization for Flow Matching Models](flow-dppo_divergence_proximal_policy_optimization_for_flow_matching_models.md)**

:   Flow-DPPO 用无需额外模型前向的闭式高斯 KL 度量去噪策略偏移，以非对称掩码替代 PPO 比率截断，并在图像实验中改善了样本复用。

**[Improved Baselines with Representation Autoencoders](improved_baselines_with_representation_autoencoders.md)**

:   RAEv2 针对表征自编码器（RAE）重建质量受限、不兼容 CFG 需额外模型导引以及与 REPA 关系不明等瓶颈，提出无参数多层求和特征聚合、揭示 RAE 与 REPA 的互补正则机制，并将 REPA 头重参数化为零开销的潜空间自导引，在 ImageNet-256 上仅用 80 轮训练便达到 1.06 gFID 与 2.17 $\text{FD}_r^6$，收敛速度提升逾 10 倍。

**[Diffusion Guidance Is a Controllable Policy Improvement Operator](diffusion_guidance_is_a_controllable_policy_improvement_operator.md)**

:   本文首次在理论上严格证明了扩散模型与流匹配中的无分类器引导（CFG）等价于强化学习中的策略改进算子，提出无需重训即可在测试期连续调控探索-最优权衡的 CFGRL 框架，并在无需拟合价值函数的纯目标条件模仿学习中实现了性能的免费大幅跃升。

**[Diffusion Models without Classifier-free Guidance](diffusion_models_without_classifier-free_guidance.md)**

:   提出模型引导（Model-guidance, MG），将原本在推理阶段通过两阶段外推实现的无分类器引导（CFG）转化为训练期隐式贝叶斯后验分数的端到端学习，彻底移除推理阶段的无条件前向计算，将推理吞吐提升一倍并在 ImageNet 256×256 上创下 1.34 FID 的 SOTA 记录。

**[Gen-Searcher: Reinforcing Agentic Search for Image Generation](gen-searcher_reinforcing_agentic_search_for_image_generation.md)**

:   提出 Gen-Searcher 作为首个面向图像生成的主动式多模态深度搜索智能体，构建了专用数据管线与 KnowGen 基准，通过文本与图像双奖励反馈驱动的 GRPO 强化学习，为下游生成模型提供高质接地的文本线索与视觉参考图，使 Qwen-Image 在 KnowGen 上实现 16.54 分的跨越式性能提升。

**[Equilibrium Matching: Generative Modeling with Implicit Energy-Based Models](equilibrium_matching_generative_modeling_with_implicit_energy-based_models.md)**

:   Equilibrium Matching (EqM) 摒弃了扩散与流匹配模型对时间/噪声条件的依赖及非平衡动力学，通过构造在真实数据流形处梯度消失的目标场来学习隐式能量景观的平衡态梯度，使推理生成转化为自适应步长的梯度下降优化，在 ImageNet 256×256 上取得 1.90 FID 并原生支持部分加噪去噪与无监督 OOD 检测。

**[PISA: Piecewise Sparse Attention Is Wiser for Efficient Diffusion Transformers](pisa_piecewise_sparse_attention_is_wiser_for_efficient_diffusion_transformers.md)**

:   针对传统块稀疏注意力在高稀疏度下直接截断非关键块导致生成质量骤降的问题，PISA 提出一种免训练的分段稀疏注意力机制，对关键块精确计算、对海量非关键块通过混合阶泰勒展开进行高效近似，并在统一的在线 Softmax 框架内无缝融合，在 Wan2.1、Hunyuan-Video 与 FLUX 上实现 1.2×–2.57× 的端到端无损加速。

**[D-OPSD: On-Policy Self-Distillation for Continuously Tuning Step-Distilled Diffusion Models](d-opsd_on-policy_self-distillation_for_continuously_tuning_step-distilled_diffus.md)**

:   本文发现采用大语言模型或视觉语言模型作为编码器的现代扩散模型天然继承了编码器的上下文学习能力，进而提出同策自蒸馏框架 D-OPSD，让同一模型分别在纯文本条件与图文多模态条件下扮演学生与教师，在学生自身的少步采样轨迹上进行速度场对齐，从而在无需外部奖励模型的前提下实现步数蒸馏扩散模型的高质量概念定制与持续微调。

**[GenEvolve: Self-Evolving Image Generation Agents via Tool-Orchestrated Visual Experience Distillation](genevolve_self-evolving_image_generation_agents_via_tool-orchestrated_visual_exp.md)**

:   GenEvolve 将开放式图像生成重构为工具编排的多轮视觉轨迹学习任务，通过对比同请求下最佳与最差轨迹抽取五槽结构化视觉经验并注入特权教师分支，利用在策略自蒸馏与 GRPO 实现图像生成智能体的自演化。

**[Optimal Convergence Analysis of DDPM for General Distributions](optimal_convergence_analysis_of_ddpm_for_general_distributions.md)**

:   本文针对一般数据分布建立了DDPM采样器的细粒度收敛性理论，在松弛的非均匀Lipschitz光滑性条件下证明了TV距离收敛速度为 $\widetilde{O}(\frac{\sqrt{d}\min\{L,\sqrt{d}\}}{T})$（当 $L \le \mathrm{poly}(\log(dT))$ 时达到最优的 $\widetilde{O}(\frac{\sqrt{d}}{T})$），首次在理论上证明DDPM享有与确定性DDIM相同的 $\sqrt{d}$ 维度依赖，并建立了紧匹配的理论下界。

**[Reward Score Matching: Unifying Reward-based Fine-tuning for Flow and Diffusion Models](reward_score_matching_unifying_reward-based_fine-tuning_for_flow_and_diffusion_m.md)**

:   提出奖励得分匹配（RSM）通用框架，将基于强化学习、最优控制和直接奖励反传等分散的流与扩散模型微调方法统一为针对价值引导目标的分数匹配，揭示了阶数与时间步权重的偏差-方差权衡，并据此设计出计算代价削减高达 5 倍的优化方案。

**[Uniform Diffusion Models revisited: Leave-One-Out Denoiser and Absorbing State Reformulation](uniform_diffusion_models_revisited_leave-one-out_denoiser_and_absorbing_state_re.md)**

:   揭示了均匀扩散模型（UDM）中 Plug-in Bridge 参数化与标准去噪交叉熵目标之间的理论不匹配，证明其 ELBO 最小化目标本质上是留一后验分布（Leave-One-Out Posterior），并通过显式转换公式与吸收态重构（AUDM/ReAUDM）彻底消除 UDM 与掩码扩散模型（MDM）在性能与采样上的长期差距。

**[PiD: Fast and High-Resolution Latent Decoding with Pixel Diffusion](pid_fast_and_high-resolution_latent_decoding_with_pixel_diffusion.md)**

:   PiD 将潜在空间到像素空间的解码过程重构为条件像素扩散模型，将潜在解码与超分辨率上采样统一为单一生成模块，并通过噪声感知门控和 DMD2 蒸馏实现 4 步极速 2K/4K 像素级高质量图像重建。

**[What Matters for Diffusion-Friendly Latent Manifold? Prior-Aligned Autoencoders for Latent Diffusion](what_matters_for_diffusion-friendly_latent_manifold_prior-aligned_autoencoders_f.md)**

:   论文从潜流形几何性质出发系统探究了扩散友好的潜空间特性，提出先验对齐自编码器（PAE），通过细节感知调制与三大针对性先验正则化显式塑造结构连贯、局部连续且语义有序的潜流形，在 ImageNet 256×256 上实现 13 倍收敛加速并刷新 1.03 gFID 的 SOTA 生成性能。

**[Revisiting Diffusion Model Predictions Through Dimensionality](revisiting_diffusion_model_predictions_through_dimensionality.md)**

:   本文通过极简线性扩散模型推导出预测目标误差在流形切空间与正交环境空间的严格解耦动力学，证明流匹配中最优预测目标解析解为 $k^* = D / (D + d)$，并提出仅需单一可学习标量的 $k$-Diff 框架，实现了从低维潜空间到高分辨率像素空间的自适应无缝过渡与生成增益。

**[How Diffusion Models Memorize](how_diffusion_models_memorize.md)**

:   揭示扩散模型记忆训练数据并非单纯源于传统过拟合，而是由 Classifier-Free Guidance 在去噪早期线性放大条件预测引发对训练样本的过度估计（Overestimation），进而导致潜空间轨迹早熟坍缩并抹除初始随机性。

**[MIND: Monge Inception Distance for Generative Models Evaluation](mind_monge_inception_distance_for_generative_models_evaluation.md)**

:   针对传统 FID 依赖高维协方差估计导致的样本效率低下与易受矩匹配攻击缺陷，本文提出基于切片瓦瑟斯坦距离的 Monge Inception Distance (MIND)，仅需 5k 样本即可达到 FID-50k 的判别精度，且计算速度提升两个数量级。

**[DiffRatio: Training One-Step Diffusion Models Without Teacher Supervision](diffratio_training_one-step_diffusion_models_without_teacher_supervision.md)**

:   DiffRatio 抛弃了传统分数蒸馏中依赖预训练教师网络打分的双网络模式，直接通过时间步条件化的轻量密度比估计器计算学生分布与真实数据分布的对数比梯度，消除了双重分数估计偏差，在 CIFAR-10 与 ImageNet 上实现了领先的无教师单步扩散生成与推断期并行重要性重采样扩展。

**[MegaStyle: Constructing Diverse and Scalable Style Dataset via Consistent Text-to-Image Style Mapping](megastyle_constructing_diverse_and_scalable_style_dataset_via_consistent_text-to.md)**

:   利用先进文生图模型中由风格描述映射到一致图像风格的能力，构建包含 170K 风格提示词与 140 万风格图像对的规模化数据集 MegaStyle-1.4M，并训练出专用风格表征编码器与基于 FLUX 的泛化风格迁移模型。

**[Temporal Alignment Guidance: On-manifold Sampling in Diffusion Models](temporal_alignment_guidance_on-manifold_sampling_in_diffusion_models.md)**

:   针对扩散模型在外部引导与加速采样时易偏离数据流形导致保真度崩塌的问题，本文提出时间对齐引导（TAG），利用轻量时间预测器估计时间关联得分，在反向扩散每一步将偏离样本主动拉回对应时刻的数据流形。

**[The Geometry of Noise: Why Diffusion Models Don't Need Noise Conditioning](the_geometry_of_noise_why_diffusion_models_dont_need_noise_conditioning.md)**

:   论文揭示了无噪声条件约束的自主生成模型隐式在边缘能量曲面上执行黎曼梯度流，证明了速度参数化凭借单位增益吸收后验不确定性而天然稳定，破解了无条件扩散动力学在数据流形处的奇异性悖论。

**[Why Do DiT Editors Drift? Plug-and-Play Low Frequency Alignment in VAE Latent Space](why_do_dit_editors_drift_plug-and-play_low_frequency_alignment_in_vae_latent_spa.md)**

:   针对基于扩散变换器（DiT）的多轮图像编辑中累积语义漂移与画质退化问题，本文从频域解构发现漂移主因在于 DiT 引入的低频偏差累积，进而提出无需训练且即插即用的 VAE 潜空间低频对齐方法（VAE-LFA），在保持编辑能力的同时显著提升多轮一致性。

**[Beckmann Transport Models: From Autonomous Flows to One-Step Maps](beckmann_transport_models_from_autonomous_flows_to_one-step_maps.md)**

:   针对传统流匹配依赖时间条件网络与多步数值积分的问题，本文证明了当目标分布支撑在余维数至少为 2 的低维流形上时，无时间依赖的自治流可通过散度守恒实现精确测度输运，并利用特征线守恒方程推导出无需核函数的 stop-gradient 一步映射学习算法。

**[BitDance: Scaling Autoregressive Generative Models with Binary Tokens](bitdance_scaling_autoregressive_generative_models_with_binary_tokens.md)**

:   BitDance 提出了一种基于高熵二值视觉 Token（词表规模最高达 $2^{256}$）的可扩展自回归图像生成框架，通过二值扩散头（Binary Diffusion Head）和下一 Patch 扩散（Next-Patch Diffusion）并行预测机制，在 ImageNet 256×256 上取得自回归模型最优的 1.24 FID，并在 1024×1024 文生图任务上实现超 30 倍推理加速。

**[DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation](disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation.md)**

:   针对图域适应中无条件对抗混淆导致的拓扑结构退化与极大极小优化不稳定性，本文提出 DisRFM，在常曲率黎曼流形上构建测地极坐标分解，通过径向一维 Wasserstein 标定与置信度过滤的角度对齐实现极坐标端点正则化，并结合类条件极坐标流匹配在相容流形测地线上实现稳定的保结构几何传输。

**[DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation](disrfm_polar_riemannian_flow_matching_for_structure-preserving_graph_domain_adap.md)**

:   本文提出极坐标黎曼流匹配框架 DisRFM，通过在常曲率流形的原点切空间做径向与角向极坐标解耦，分别使用一维 Wasserstein 距离校准拓扑尺度、使用置信度门控与径向加权原型对齐类别语义，并通过停梯度极坐标最优传输耦合与度量校正流匹配替代对抗训练，在节点密度、边密度与特征偏移等跨图域分类任务上全面超越现有基线。

**[ProEdit: Inversion-based Editing From Prompts Done Right](proedit_inversion-based_editing_from_prompts_done_right.md)**

:   针对基于反演的免训练视觉编辑中源图像先验过度注入导致属性修改失效的顽疾，ProEdit 在隐空间通过 Latents-Shift 消除反演噪声偏差，在注意力空间通过区域自适应 KV-mix 解耦编辑区与背景，在完全无需挑选层或注意力头的前提下实现了高保真且提示词对齐的图像与视频编辑。

**[Stochastic Interpolants via Conditional Dependent Coupling](stochastic_interpolants_via_conditional_dependent_coupling.md)**

:   本文提出基于条件相关耦合（Conditional Dependent Coupling, CDC）的多阶段流匹配框架 CDC-FM，以单一统一的 Diffusion Transformer 在像素空间实现从粗到细的高保真生成与端到端优化，显著降低传输代价与推理时间并在 ImageNet-256 上取得 1.81 FID。

**[SyncLight: Single-Edit Multi-View Relighting](synclight_single-edit_multi-view_relighting.md)**

:   SyncLight 提出一种免相机位姿的多视角室内场景生成式重光照框架，用户仅需在单张参考图像上点击光源并设定强度与色度，模型通过多视角扩散变换器与潜空间桥接匹配（Latent Bridge Matching），即可在单次前向推理中将光照编辑零样本扩展并严格一致地传播至任意视角。

**[The Unreasonable Effectiveness of Text Embedding Interpolation for Continuous Image Steering](the_unreasonable_effectiveness_of_text_embedding_interpolation_for_continuous_im.md)**

:   本文提出了一种完全免训练的连续图像与视频生成控制框架，通过大语言模型自动生成去偏对比文本对并提取文本编码器输出空间的均值差引导向量，结合自适应弹性区间搜索与规则引导的词元精准注入，以极低计算开销实现了与微调类滑块相当的平滑语义渐变。

**[Are we really tilting? The mechanics of reward guidance in flow and diffusion models](are_we_really_tilting_the_mechanics_of_reward_guidance_in_flow_and_diffusion_mod.md)**

:   本文在理论上揭示了扩散与流模型奖励引导中“奖励黑客（reward hacking）”与模态选择失效的根本原因在于有限粒子插件（plug-in）对 Doob $h$-函数的有偏近似，进而提出零额外开销的闭式奖励阻尼调度消除模态内坍缩，并阐明 Best-of-$n$ 采样在跨模态选择中的补偿作用。

**[Are we really tilting? The mechanics of reward guidance in flow and diffusion models](are_we_really_tilting_the_mechanics_of_reward_guidance_in_generative_models.md)**

:   针对流匹配与扩散模型在测试阶段做奖励引导（Reward Guidance）时频发的“奖励黑客攻击”（Reward Hacking）现象，本文首次从理论上证明其根本根源在于实践中广泛采用的有限粒子插件式（Plug-in）估计器偏差，由此提出计算开销为零的闭式奖励阻尼调度（Reward Damping Schedule）修正单模内方差崩塌与均值过冲，并阐明最佳N采样（Best-of-N）在跨模态选择中的互补机制。

**[Edit-R2: Context-Aware Reinforcement Learning for Multi-Turn Image Editing](edit-r2_context-aware_reinforcement_learning_for_multi-turn_image_editing.md)**

:   针对多轮交织图像编辑中长上下文意图稀释与误差状态污染难题，Edit-R2 提出情境思维链重构会话意图，并联合离散文本与连续潜空间流匹配进行轨迹级强化学习与前缀有效优势修正。

**[Edit-R2: Context-Aware Reinforcement Learning for Multi-Turn Image Editing](edit-r2_context-aware_reinforcement_learning_for_multi.md)**

:   针对多轮上下文图像编辑中长历史注意力稀释与早期误差累积扩散两大瓶颈，Edit-R2 提出通过上下文思维链（IC-CoT）显式重构当前轮活跃意图，并结合前缀有效优势修正机制与统一多模态强化学习目标，实现离散文本推理与连续流匹配图像生成的端到端联合对齐。

**[Emergence of Distortions in High-Dimensional Guided Diffusion Models](emergence_of_distortions_in_high-dimensional_guided_diffusion_models.md)**

:   本文运用统计物理学中的动态平均场理论（DMFT）与随机能量模型（REM），证明了高维高斯混合模型中分类器自由引导（CFG）的生成失真仅在类别数随维度呈指数增长或连续类别时必然涌现，并提出引入负引导时间窗的调度策略以同时增强类别分离度与生成多样性。

**[Improving Flexible Image Tokenizers for Autoregressive Image Generation](improving_flexible_image_tokenizers_for_autoregressive_image_generation.md)**

:   针对传统嵌套丢弃导致信息向头部过度聚集并在下游自回归模型中产生生成瓶颈的问题，本文提出 ReTok 框架，通过冗余 Token 填充与分层语义正则化激活尾部 Token 并实现自粗至细的高保真生成。

**[SEGA: Spectral-Energy Guided Attention for Resolution Extrapolation in Diffusion Transformers](sega_spectral-energy_guided_attention_for_resolution_extrapolation_in_diffusion_.md)**

:   针对 DiT 在推理期外推至超训练分辨率时注意力稀释与频带缩放失衡的问题，提出免训练的 SEGA 方法，通过潜变量频谱分析自适应调节各 RoPE 维度的注意力缩放尺度，在无需微调的前提下显著改善 4K/超高分辨率生成的全局结构与细节质感。

**[Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View](designing_reinforcement_learning_for_diffusion_models_a_unified_path-space_view.md)**

:   本文从连续时间路径空间重要性采样与价值梯度方差缩减出发，将扩散模型逆向轨迹策略梯度（如 Flow-GRPO）与前向加噪匹配（如 AWM、DiffusionNFT）统一到单一五参数设计空间中，并提出复用组内轨迹的多样本 KDE 价值梯度估计器与尺度有界权重准则，在 SD3.5-Medium 与 Qwen-Image 上实现了显著更快的 RL 收敛速度与更高奖励。

**[Preconditioned Flow Matching](preconditioned_flow_matching.md)**

:   针对流匹配中中间分布协方差病态导致低方差方向优化停滞的几何瓶颈，提出“先预条件后匹配”框架，利用可逆变换各向同性化目标分布，在不改变主网络与采样ODE的前提下显著加速收敛并提升生成质量。

**[Balancing Frequencies and Pixels in Flow Matching](balancing_frequencies_and_pixels_in_flow_matching.md)**

:   针对像素空间流匹配模型中标准回归目标被低频能量主导、导致细节与纹理收敛迟缓的问题，本文提出焦点对数频域损失（$f$-loss）并配合向像素空间 $v$-loss 平滑过渡的动态调度方案（$fv$-loss），无需改动网络架构即可带来最高 40% 的收敛加速，并在 ImageNet 生成中取得更优的 FID 与高保真细节。

**[Diffusion Models Observe Only Gradients: A Geometric Perspective on Score Matching Errors](diffusion_models_observe_only_gradients_a_geometric_perspective_on_score_matchin.md)**

:   本文通过加权 Helmholtz-Hodge 几何分解揭示了扩散模型分数匹配误差中仅有梯度分量会影响反向边缘分布演化（螺线管分量在结构上不可观测），进而推导出更紧致的 KL 散度上界，并基于对偶 Sobolev 恒等式构建了与图像生成质量（FID）高度相关的可计算诊断器。

**[Discrete Diffusion Models Exploit Asymmetry to Solve Lookahead Planning Tasks](discrete_diffusion_models_exploit_asymmetry_to_solve_long-range_tasks.md)**

:   揭示了前向多步前瞻规划任务在反向路径上具备单向无分叉的结构不对称性，离散扩散模型天然通过反向去噪将其退化为一阶邻居转移，从而以指数级更少的样本和极浅表示击败自回归架构。

**[Discrete Diffusion Models Exploit Asymmetry to Solve Lookahead Planning Tasks](discrete_diffusion_models_exploit_asymmetry_to_solve_lookahead_planning_tasks.md)**

:   揭示了前瞻规划任务中正向分支歧义与逆向确定性之间的结构不对称性，证明离散扩散模型通过自发采纳逆向解码机制将高阶前瞻转化为一阶邻居转移，以远低于自回归模型的样本量和浅层网络实现完美规划。

**[Fixed-Point Masked Generative Modeling](fixed-point_masked_generative_modeling.md)**

:   本文提出面向掩码生成模型的不动点去噪框架 CoFRe，利用参数共享的不动点层替代中间固定深度的 Transformer 堆叠以支持自适应深度，并结合跨步一致性损失与 token 级三状态重用规则，在显著降低参数量和显存的同时大幅提升低前向预算下的生成质量。

**[GVCC: Zero-Shot Video Compression via Codebook-Driven Stochastic Rectified Flow](gvcc_zero-shot_video_compression_via_codebook-driven_stochastic_rectified_flow.md)**

:   将预训练整流流视频生成模型转化为边际保持的随机微分方程，通过传输每步码本选取的噪声原子索引与符号直接驱动解码端生成轨迹，实现无需重训的端到端超低码率零样本视频压缩。

**[HandEdit: A Unified Benchmark for Egocentric Human-to-Robot Dexterous Hand Image Editing](handedit_a_unified_benchmark_for_egocentric_human-to-robot_dexterous_hand_image_.md)**

:   针对第一人称人手操作向灵巧手机器人视觉迁移中存在的具身表征鸿沟与物理交互破损问题，本文构建了首个支持 26 种 URDF 机器人配置、包含 2 亿编辑实例的大规模具身感知图像编辑基准 HandEdit，并提出了融合多维度具身保真度与几何接触一致性的评测体系。

**[PixelDiT2: Representation-Grounded Pixel Diffusion Transformers](pixeldit2_representation-grounded_pixel_diffusion_transformers.md)**

:   PixelDiT2 在每次像素去噪时重新编码当前噪声图像，以冻结 DINO 的逐块表示和时间步适配器提供空间条件，在不引入自编码器的前提下取得 ImageNet-256 的 FID 1.46（600 epochs）和 ImageNet-512 的 FID 1.48（680 epochs）。

**[Primal-Dual Guided Decoding for Constrained Discrete Diffusion](primal-dual_guided_decoding_for_constrained_discrete_diffusion.md)**

:   针对离散掩码扩散模型缺乏全局属性约束机制且现有方法计算开销大或依赖额外分类器的问题，本文提出基于镜像下降的原始对偶引导解码算法（SPDD），在去噪推断时自适应调整 token logits，以极低开销实现多目标约束满足并保持极佳分布保真度。

**[SteerVTE: Seamless Video Text Editing with Style and Glyph Control](steervte_seamless_video_text_editing_with_style_and_glyph_control.md)**

:   SteerVTE 冻结预训练视频扩散变换器并引入轻量化文本上下文适配器，协同原生分辨率视觉语言模型风格编码、行/字符双粒度字形引导与字形感知空间焦点损失，实现笔画级精准、风格一致且时间连贯的视频文本编辑。
