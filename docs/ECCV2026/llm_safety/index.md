---
title: >-
  ECCV2026 安全论文汇总 · 13篇论文解读
description: >-
  13篇ECCV2026的安全方向论文解读，涵盖对抗鲁棒、多模态、少样本学习等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ECCV2026"
  - "安全"
  - "论文解读"
  - "论文笔记"
  - "对抗鲁棒"
  - "多模态"
  - "少样本学习"
item_list:
  - u: "a_classifier-agnostic_zero-shot_adversarial_attack_detection_via_clip/"
    t: "A Classifier-Agnostic Zero-Shot Adversarial Attack Detection via CLIP"
  - u: "defensesplat_enhancing_the_robustness_of_3d_gaussian_splatting_via_frequency-awa/"
    t: "DefenseSplat: Enhancing the Robustness of 3D Gaussian Splatting via Frequency-Aware Filtering"
  - u: "exploiting_local_flatness_for_efficient_out_of_distribution_detection/"
    t: "Exploiting Local Flatness for Efficient Out-of-Distribution Detection"
  - u: "improving_adversarial_robustness_via_activation_amplification_and_attenuation/"
    t: "Improving Adversarial Robustness via Activation Amplification and Attenuation"
  - u: "ireu_identity-related_encoder-only_unlearning_for_customized_portrait_generation/"
    t: "IREU: Identity-Related Encoder-Only Unlearning for Customized Portrait Generation"
  - u: "learning_to_compose_revisiting_proxy_task_design_for_zero-shot_composed_image_re/"
    t: "Learning to Compose: Revisiting Proxy Task Design for Zero-Shot Composed Image Retrieval"
  - u: "moiré_video_authentication_a_physical_signature_against_ai_video_generation/"
    t: "Moiré Video Authentication: A Physical Signature Against AI Video Generation"
  - u: "neural_gate_mitigating_privacy_risks_in_lvlms_via_neuron-level_gradient_gating/"
    t: "Neural Gate: Mitigating Privacy Risks in LVLMs via Neuron-Level Gradient Gating"
  - u: "protofair_fair_self-supervised_contrastive_learning_via_pseudo-counterfactual_pa/"
    t: "ProtoFair: Fair Self-Supervised Contrastive Learning via Pseudo-Counterfactual Pairs"
  - u: "reshift_aha-moment-driven_reasoning-level_backdoor_attacks_on_vision-language_mo/"
    t: "ReShift: Aha-Moment-Driven Reasoning-Level Backdoor Attacks on Vision-Language Models"
  - u: "slowba_an_efficiency_backdoor_attack_towards_vlm-based_gui_agents/"
    t: "SlowBA: An efficiency backdoor attack towards VLM-based GUI agents"
  - u: "towards_benign_memory_forgetting_for_selective_multimodal_large_language_model_u/"
    t: "Towards Benign Memory Forgetting for Selective Multimodal Large Language Model Unlearning"
  - u: "gradiaguard_a_gradient-based_shield_against_vjpeg-adversarial_attacks/"
    t: "Beyond IID: How General Are Tabular Foundation Models, Really?"
item_total: 13
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 🔒 安全

**🎞️ ECCV2026** · **13** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (38)](../../ICLR2027/llm_safety/index.md) · [🤖 AAAI2027 (14)](../../AAAI2027/llm_safety/index.md) · [🧠 NeurIPS2026 (48)](../../NeurIPS2026/llm_safety/index.md) · [💬 EMNLP2026 (21)](../../EMNLP2026/llm_safety/index.md) · [📷 CVPR2026 (166)](../../CVPR2026/llm_safety/index.md) · [🔬 ICLR2026 (329)](../../ICLR2026/llm_safety/index.md)

🔥 **高频主题：** 对抗鲁棒 ×5 · 多模态 ×3 · 少样本学习 ×2

**[A Classifier-Agnostic Zero-Shot Adversarial Attack Detection via CLIP](a_classifier-agnostic_zero-shot_adversarial_attack_detection_via_clip.md)**

:   提出 A4D，一个完全黑盒、零样本的对抗攻击检测框架——利用 CLIP 对微小扰动的敏感性，通过将图像嵌入与一组精心设计的文本提示词比较余弦相似度，再经 PCA 聚合为单一检测分数，无需知道攻击类型或分类器结构即可检测对抗样本，在多个攻击/数据集/分类器上达到 SOTA。

**[DefenseSplat: Enhancing the Robustness of 3D Gaussian Splatting via Frequency-Aware Filtering](defensesplat_enhancing_the_robustness_of_3d_gaussian_splatting_via_frequency-awa.md)**

:   DefenseSplat 通过小波变换分解输入图像、滤除高频子带来抑制对抗扰动，并引入 ReLU 形式的尺度正则化损失限制拉长高斯体的生成，在没有干净真值监督的条件下显著提升 3DGS 对对抗攻击的鲁棒性。

**[Exploiting Local Flatness for Efficient Out-of-Distribution Detection](exploiting_local_flatness_for_efficient_out_of_distribution_detection.md)**

:   本文首次系统分析了 OOD 样本与 ID 样本在损失景观曲率上的差异，发现 OOD 输入的 Hessian 曲率更大且随分布偏移加剧而增大；基于此提出轻量级 OOD 检测器 Fold，用特征空间 Hessian 替代昂贵的参数空间曲率近似，配合部分特征归一化增强 ID-OOD 可分性，并用自监督 logit 遮蔽（AutoFold）自动标定归一化参数，在多个 benchmark 上平均 AUROC 提升 1.63%、FPR95 降低 2.30%，计算开销仅与单次前向传播相当。

**[Improving Adversarial Robustness via Activation Amplification and Attenuation](improving_adversarial_robustness_via_activation_amplification_and_attenuation.md)**

:   本文提出 A3（Activation Amplification and Attenuation），一个轻量的可学习激活缩放模块，通过同一组参数实现激活放大与衰减两种模式——训练时利用放大模式的降级预测作为负参考构造对比/排名损失，推理时仅用衰减模式即可在不引入显著计算开销的前提下提升对抗鲁棒性。

**[IREU: Identity-Related Encoder-Only Unlearning for Customized Portrait Generation](ireu_identity-related_encoder-only_unlearning_for_customized_portrait_generation.md)**

:   IREU 首次针对定制人像生成（CPG）提出身份遗忘问题，通过 Face-Swap 定位嵌入空间中的身份相关维度、仅在这些维度上做特征扰动，实现只更新图像编码器即可去除目标身份生成能力、同时保持其他身份生成保真度的遗忘管线，且遗忘后的编码器可零微调迁移到不同 CPG 生成器。

**[Learning to Compose: Revisiting Proxy Task Design for Zero-Shot Composed Image Retrieval](learning_to_compose_revisiting_proxy_task_design_for_zero-shot_composed_image_re.md)**

:   FoCo（Focus-then-Complete）将零样本组合图像检索（ZS-CIR）中的视觉-文本组合建模为可学习的"先聚焦后补全"两阶段过程，通过文本锚定的视觉聚合和上下文条件化的语义补全两个代理任务联合训练，配合跨实例对比损失防止捷径学习，在四个 ZS-CIR 基准上全面超越已有方法，且推理时不依赖 LLM。

**[Moiré Video Authentication: A Physical Signature Against AI Video Generation](moiré_video_authentication_a_physical_signature_against_ai_video_generation.md)**

:   本文提出利用莫尔干涉条纹作为物理签名来认证视频真伪：将紧凑的双层光栅结构放置在拍摄场景中，通过计算条纹相位变化与光栅图像平移位移之间的 Pearson 相关系数区分真实视频与 AI 生成视频——真实视频中两者由光学几何定律严格耦合（相关系数均值 0.87），而当前最强视频生成模型（Veo 3.1、Grok Imagine、LTX-2）在最优配置下也无法精确复现这种耦合（相关系数均值 0.57），Cohen's d 达 1.71，差异高度显著。

**[Neural Gate: Mitigating Privacy Risks in LVLMs via Neuron-Level Gradient Gating](neural_gate_mitigating_privacy_risks_in_lvlms_via_neuron-level_gradient_gating.md)**

:   本文提出 Neural Gate，一种神经元级梯度门控的 LVLM 隐私风险缓解方法。核心思路是先通过可学习向量在隐私主体特征上测量各神经元对隐私目标的贡献一致性，将神经元分为强激活、弱激活、非激活三类，再在模型编辑时仅对强激活隐私神经元的梯度做参数更新，其余神经元梯度被截断。在 MiniGPT 和 LLaVA 上，Neural Gate 在敏感查询拒绝率超过 94% 的同时几乎不损失通用任务性能，且在分布外隐私类别上展现出强泛化能力。

**[ProtoFair: Fair Self-Supervised Contrastive Learning via Pseudo-Counterfactual Pairs](protofair_fair_self-supervised_contrastive_learning_via_pseudo-counterfactual_pa.md)**

:   ProtoFair 提出一种即插即用的公平性正则项，在不修改现有自监督对比学习目标的前提下，通过动量更新的无监督聚类原型发现「同语义内容但不同敏感组」的伪反事实对，在嵌入空间中拉近这些跨组样本，迫使编码器学习对敏感属性不变的表征；在 CelebA、UTKFace 和 NIH Chest X-rays 上搭配 SimCLR / SupCon / BarlowTwins / BYOL 均能显著降低 Equalized Odds 同时保持竞争力准确率。

**[ReShift: Aha-Moment-Driven Reasoning-Level Backdoor Attacks on Vision-Language Models](reshift_aha-moment-driven_reasoning-level_backdoor_attacks_on_vision-language_mo.md)**

:   ReShift提出一种面向视觉语言模型的推理层后门攻击方法，利用强化学习激发的"啊哈时刻"（aha moment）认知行为，在推理轨迹中诱导可控转向，在保持推理逻辑连贯性的同时将预测结果重定向到预设目标答案，比传统输出层后门攻击更难被检测。

**[SlowBA: An efficiency backdoor attack towards VLM-based GUI agents](slowba_an_efficiency_backdoor_attack_towards_vlm-based_gui_agents.md)**

:   SlowBA 首次提出针对 VLM-based GUI agent 的效率后门攻击：通过两阶段奖励级后门注入（RBI），在 SFT 中教会 agent 生成超长回复、再在 RL 中用触发感知的奖励函数区分带触发器/干净输入，使 agent 在遇到弹窗类触发器时产生极高延迟响应，而任务准确率基本不变。

**[Towards Benign Memory Forgetting for Selective Multimodal Large Language Model Unlearning](towards_benign_memory_forgetting_for_selective_multimodal_large_language_model_u.md)**

:   提出"良性记忆遗忘"新范式与 S-MLLMUn Bench 评测基准，并设计 SMFA（Sculpted Memory Forgetting Adapter）框架，通过保留锚点引导的参数掩码精确抹除 MLLM 中的隐私敏感知识，同时不损伤模型的基础视觉理解能力。

**[Beyond IID: How General Are Tabular Foundation Models, Really?](gradiaguard_a_gradient-based_shield_against_vjpeg-adversarial_attacks.md)**

:   本文构建了首个统一、跨学科的表格数据基准 BeyondArena（含 142 个数据集、覆盖 IID/时序/分组任务），系统评测 11 个主流表格基础模型后发现：当前模型仅在中小规模 IID 数据上领先，而在非 IID、大规模、高维度场景中传统树模型和深度学习模型仍占主导。
