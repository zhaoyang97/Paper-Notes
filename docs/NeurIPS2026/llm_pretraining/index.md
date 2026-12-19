---
title: >-
  NeurIPS2026 预训练论文汇总 · 17篇论文解读
description: >-
  17篇NeurIPS2026的预训练方向论文解读，涵盖扩散模型、LLM等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "NeurIPS2026"
  - "预训练"
  - "论文解读"
  - "论文笔记"
  - "扩散模型"
  - "LLM"
item_list:
  - u: "how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode/"
    t: "How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models"
  - u: "a_bitter_lesson_for_data_filtering/"
    t: "A Bitter Lesson for Data Filtering"
  - u: "elf_embedded_language_flows/"
    t: "ELF: Embedded Language Flows"
  - u: "training_language_models_via_neural_cellular_automata/"
    t: "Training Language Models via Neural Cellular Automata"
  - u: "how_to_train_your_latent_diffusion_language_model_jointly_with_the_latent_space/"
    t: "How to Train Your Latent Diffusion Language Model Jointly with the Latent Space"
  - u: "looped_diffusion_language_models/"
    t: "Looped Diffusion Language Models"
  - u: "looprpt_reinforcement_pre-training_for_looped_language_models/"
    t: "LoopRPT: Reinforcement Pre-Training for Looped Language Models"
  - u: "optimal_scaling_laws_in_learning_hierarchical_multi-index_models/"
    t: "Optimal Scaling Laws in Learning Hierarchical Multi-Index Models"
  - u: "what_if_agents_could_imagine_reinforcing_open-vocabulary_hoi_comprehension_throu/"
    t: "What if Agents Could Imagine? Reinforcing Open-Vocabulary HOI Comprehension through Generation"
  - u: "a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami/"
    t: "A Scalable Measure of Loss Landscape Curvature for Analyzing the Training Dynamics of LLMs"
  - u: "xhc_expanded_hyper-connections/"
    t: "xHC: Expanded Hyper-Connections"
  - u: "accelerating_llm_pre-training_through_flat-direction_dynamics_enhancement/"
    t: "Accelerating LLM Pre-Training through Flat-Direction Dynamics Enhancement"
  - u: "spectral-sphere-constrained_hyper-connections/"
    t: "Spectral-Sphere-Constrained Hyper-Connections"
  - u: "the_state-prediction_separation_hypothesis/"
    t: "The State-Prediction Separation Hypothesis"
  - u: "theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_/"
    t: "Theory of Optimal Learning Rate Schedules and Scaling Laws for a Random Feature Model"
  - u: "model-aware_tokenizer_transfer/"
    t: "Model-Aware Tokenizer Transfer"
  - u: "nexus_same_pretraining_loss_better_downstream_generalization_via_common_minima/"
    t: "Nexus: Same Pretraining Loss, Better Downstream Generalization via Common Minima"
item_total: 17
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 📚 预训练

**🧠 NeurIPS2026** · **17** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (20)](../../ICLR2027/llm_pretraining/index.md) · [🎞️ ECCV2026 (2)](../../ECCV2026/llm_pretraining/index.md) · [📷 CVPR2026 (6)](../../CVPR2026/llm_pretraining/index.md) · [🔬 ICLR2026 (79)](../../ICLR2026/llm_pretraining/index.md) · [💬 ACL2026 (13)](../../ACL2026/llm_pretraining/index.md) · [🧪 ICML2026 (27)](../../ICML2026/llm_pretraining/index.md)

🔥 **高频主题：** 扩散模型 ×2

**[How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models](how_much_is_one_recurrence_worth_iso_depth_scaling_laws_for_looped_language_mode.md)**

:   本文在 20 层有效深度下比较四种循环次数，拟合出循环等效指数 $\varphi = 0.46$：共享块执行 $r$ 次的等效参数贡献按 $r^{0.46}$ 增长，并可通过重拟合观察训练或架构改动如何影响这一贡献。

**[A Bitter Lesson for Data Filtering](a_bitter_lesson_for_data_filtering.md)**

:   在对已抽取正文的 Common Crawl 样本进行的预训练实验中，保留整池在算力较低时并不占优，但在模型够大、训练够久时，验证损失可以低于五种受测过滤方案。

**[ELF: Embedded Language Flows](elf_embedded_language_flows.md)**

:   提出基于连续时间流匹配的连续扩散语言模型 ELF，在连续嵌入空间全程去噪并仅在最终时刻复用主干网络进行离散化解码，以高数据效率与极少步数显著超越离散与连续扩散语言模型基线。

**[Training Language Models via Neural Cellular Automata](training_language_models_via_neural_cellular_automata.md)**

:   提出以离散神经元胞自动机（NCA）动力学轨迹作为纯算法生成的非语言合成数据基底，对大语言模型开展预预训练（pre-pre-training），仅用 164M token 即可实现超越 1.6B 自然语言 token 的下游语言建模困惑度下降（最高达 6%）与 1.6 倍收敛加速，并揭示注意力层是通用计算原语的核心载体。

**[How to Train Your Latent Diffusion Language Model Jointly with the Latent Space](how_to_train_your_latent_diffusion_language_model_jointly_with_the_latent_space.md)**

:   针对现有连续文本扩散模型潜在空间固定或与去噪解耦的问题，本文提出 LDLM 框架，通过两阶段编解码与四重训练配方（隐藏状态 MSE 重构、扩散到编码器渐进预热、自适应时间步采样和解码器输入噪声注入），实现了潜在编码器与连续扩散模型的端到端联合训练，在生成质量优于主流离散与连续扩散模型的同时实现了 2 至 13 倍的采样加速。

**[Looped Diffusion Language Models](looped_diffusion_language_models.md)**

:   本文提出了 LoopMDM，首次将循环机制引入掩码扩散语言模型（MDM），通过仅对少量前中部 Transformer 层进行权重共享的循环计算，在相同训练 FLOPs 下大幅提升预训练效率与推理质量，并利用掩码位置作为并行计算工作区实现了无需增加参数的测试时计算缩放。

**[LoopRPT: Reinforcement Pre-Training for Looped Language Models](looprpt_reinforcement_pre-training_for_looped_language_models.md)**

:   针对循环语言模型中隐式多步推理与传统基于输出 Token 的稀疏强化学习信号结构性错配的问题，LoopRPT 提出了首个专用于循环架构的强化预训练框架，通过高熵 Token 筛选、基于动态 EMA 教师的步级密集奖励与高斯噪声隐空间采样，实现了潜空间表征质量提升与早退推理效率的帕累托最优。

**[Optimal Scaling Laws in Learning Hierarchical Multi-Index Models](optimal_scaling_laws_in_learning_hierarchical_multi-index_models.md)**

:   针对受限于表征学习的层次多指标目标，本文严格推导出子空间恢复与泛化超额风险的贝叶斯最优 Scaling Laws，证明简单的目标无关谱估计器及两层神经网络能够达到信息论最优率并解释特征序贯涌现与误差平台现象。

**[What if Agents Could Imagine? Reinforcing Open-Vocabulary HOI Comprehension through Generation](what_if_agents_could_imagine_reinforcing_open-vocabulary_hoi_comprehension_throu.md)**

:   提出 ImagineAgent 智能体框架，构建包含 6K 条高质量思维链的 hicodet-6K 数据集完成监督微调，结合多模态工具库（检索、裁剪与生成式补全/跨视角想象）与带复合奖励的 GRPO 强化学习，显著增强开放词表人物交互（OV-HOI）理解能力。

**[A Scalable Measure of Loss Landscape Curvature for Analyzing the Training Dynamics of LLMs](a_scalable_measure_of_loss_landscape_curvature_for_analyzing_the_training_dynami.md)**

:   本文提出仅需数次前向传播的临界锐度与相对临界锐度指标，首次在 7B 参数规模下实证大语言模型的渐进锐化与稳定性边缘现象，并为退火与微调中的数据混合比提供免网格搜索的曲率判定依据。

**[xHC: Expanded Hyper-Connections](xhc_expanded_hyper-connections.md)**

:   针对超连接架构在扩展流数量超过4时遭遇的收益递减与计算量激增瓶颈，xHC通过因果卷积时序特征增强丰富写回信息，并结合固定加路由的稀疏残差更新与全流稠密读取，首次实现了高效可扩展至16条残差流的超连接模型，在18B与28B MoE模型上以微小开销显著提升了下游推理与知识性能。

**[Accelerating LLM Pre-Training through Flat-Direction Dynamics Enhancement](accelerating_llm_pre-training_through_flat-direction_dynamics_enhancement.md)**

:   基于黎曼流形上带Hessian阻尼的惯性动力学系统（RISHD），本文提出通用加速策略LITE，通过无额外优化器状态的高效子空间滤波，在平坦方向选择性放大更新步长与Hessian阻尼，显著加速Muon与SOAP的大模型预训练。

**[Spectral-Sphere-Constrained Hyper-Connections](spectral-sphere-constrained_hyper-connections.md)**

:   s²HC 将多流残差矩阵从非负双随机约束放宽到保持均值的谱范数球面，用零和子空间上的动态旋转与有界缩放实现非退化混合，在三个从头预训练的语言模型上将八项评测平均准确率提高到 47.1、50.2 和 50.7。

**[The State-Prediction Separation Hypothesis](the_state-prediction_separation_hypothesis.md)**

:   论文提出状态-预测分离假设（State-Prediction Separation Hypothesis），通过在输入序列中交替插入专用的 `<predict>` 标记，将自回归 Transformer 的前向计算与表示解耦为负责持久历史存储的状态流与负责即时预测的预测流，在保持推理期 KV 缓存显存不变和仅牺牲 6% 吞吐的前提下，跨 53M 至 1.68B 参数规模一致取得 2-3 个百分点的下游任务零样本准确率提升与数倍的数据利用效率。

**[Theory of Optimal Learning Rate Schedules and Scaling Laws for a Random Feature Model](theory_of_optimal_learning_rate_schedules_and_scaling_laws_for_a_random_feature_.md)**

:   本文利用最优控制理论解析求解了幂律谱随机特征模型在 SGD 训练下的全局最优学习率策略，揭示了“简单相”（多项式衰减）与“困难相”（类似 WSD 的快速退火）两种本质不同的调度相态及其泛化误差标度律，并成功解释了 ResNet 与 Transformer 在训练步长迁移上的经验差异。

**[Model-Aware Tokenizer Transfer](model-aware_tokenizer_transfer.md)**

:   提出模型感知分词器迁移方法（MATT），通过注意力影响建模（AIM）将原模型的跨 token 注意力交互动态蒸馏至新分词器模型，在极低算力开销下高效恢复大语言模型在目标语言上的生成与判别能力。

**[Nexus: Same Pretraining Loss, Better Downstream Generalization via Common Minima](nexus_same_pretraining_loss_better_downstream_generalization_via_common_minima.md)**

:   针对传统优化器收敛于仅最小化加权总损失的“平均型极小值”而损害跨任务泛化的问题，本文提出即插即用的 Nexus 二阶梯度近似器，通过最大化不同数据源间的梯度余弦相似度将模型引导至各任务极小值紧密聚集的“公共极小值”，在预训练损失几乎一致的前提下大幅提升下游泛化性能。
