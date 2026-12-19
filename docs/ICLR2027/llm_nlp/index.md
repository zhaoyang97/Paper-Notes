---
title: >-
  ICLR2027 LLM其他论文汇总 · 9篇论文解读
description: >-
  9篇ICLR2027的 LLM 其他方向论文解读，涵盖扩散模型等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "ICLR2027"
  - "LLM 其他"
  - "论文解读"
  - "论文笔记"
  - "扩散模型"
item_list:
  - u: "clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode/"
    t: "Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models"
  - u: "fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin/"
    t: "Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting"
  - u: "gacha_decoding_eliciting_diverse_generations_through_instruction_following/"
    t: "Gacha Decoding: Eliciting Diverse Generations Through Instruction Following"
  - u: "learned_relay_representations_for_forward-thinking_discrete_diffusion_models/"
    t: "Learned Relay Representations for Forward-Thinking Discrete Diffusion Models"
  - u: "on_trajectory-aware_training_for_masked_diffusion_language_models/"
    t: "On Trajectory-Aware Training for Masked Diffusion Language Models"
  - u: "one-step_text_generation_by_seq-drifting/"
    t: "One-Step Text Generation by Seq-Drifting"
  - u: "online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion/"
    t: "Online Class Posteriors for Interpretable and Controllable Discrete Diffusion"
  - u: "self-conditioned_flow_map_language_models_via_fixed-point_flows/"
    t: "Self-Conditioned Flow Map Language Models via Fixed-Point Flows"
  - u: "stochastic_estimation_of_transduced_language_models/"
    t: "Stochastic Estimation of Transduced Language Models"
item_total: 9
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# 💬 LLM 其他

**🔬 ICLR2027** · **9** 篇论文解读

📌 **同领域跨会议浏览：** [🤖 AAAI2027 (3)](../../AAAI2027/llm_nlp/index.md) · [🧠 NeurIPS2026 (40)](../../NeurIPS2026/llm_nlp/index.md) · [💬 EMNLP2026 (17)](../../EMNLP2026/llm_nlp/index.md) · [🎞️ ECCV2026 (1)](../../ECCV2026/llm_nlp/index.md) · [📷 CVPR2026 (5)](../../CVPR2026/llm_nlp/index.md) · [🔬 ICLR2026 (89)](../../ICLR2026/llm_nlp/index.md)

🔥 **高频主题：** 扩散模型 ×5

**[Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)**

:   本文提出 Clock Diffusion 框架，通过位置相关的局部时钟噪声调度构建半自回归连续扩散语言模型（ClockDLMs），为连续扩散文本生成解锁了任意长度解码、KV 缓存复用与 Cache Grab 加速采样，在 OpenWebText 上取得 19.5 的变分困惑度（超越块级离散扩散 BD3LM），并在 GSM8K 上结合自推测解码以 35.5 NFEs 达到 67.6% pass@1，超过自回归基线。

**[Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting](fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin.md)**

:   本文提出面向离散掩码扩散语言模型（DLLM）监督微调的两阶段策略 **GoldiMask**，通过非单调次模集合最大化挑选最能支撑剩余目标的揭示上下文，再基于上下文增益与中等置信度优先级通过注水算法（water-filling）重加权剩余监督目标，在多模型推理与代码生成基准上取得最高平均准确率并显著减少并行解码步数。

**[Gacha Decoding: Eliciting Diverse Generations Through Instruction Following](gacha_decoding_eliciting_diverse_generations_through_instruction_following.md)**

:   本文提出推理时解码框架 Gacha Decoding，将大语言模型的生成多样性重构为指令遵循问题，通过在语义思路空间内自回归地“模型枚举候选 + 外部随机数均匀抽取”来规划回复，在同等质量下实现最高 2.4 倍于次优基线的 Vendi 多样性提升，并逆转了模型能力越强多样性越低的传统权衡。

**[Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)**

:   本文提出 Learned Relay Representations（Relay），通过在掩码扩散模型的相邻去噪步之间引入可微的加性中继通道并用截断 BPTT 端到端训练，消除步间计算“硬重置”问题，在数独推理与 Fast-dLLM v2 代码生成上全面推进准确率-延迟帕累托前沿（最高降低 32% NFE）。

**[On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)**

:   本文提出轨迹感知训练框架 PUMBA，将渐进式解掩码、跨步连续隐状态传递与窗口内截断 BPTT 统一在同一训练范式中，在 TinyGSM 上以多词元并行解码追平同规模自回归模型，并在 LLaDA-8B 全画布与块扩散指令微调中显著前推性能-计算量（NFE）帕累托前沿。

**[One-Step Text Generation by Seq-Drifting](one-step_text_generation_by_seq-drifting.md)**

:   本文提出 Seq-Drifting，将连续域漂移（Drifting）框架拓展至词元表示序列，借助单位球面几何、上下文依赖的候选词支持集与角向吸引/排斥力，直接学出从高斯噪声到整段文本的单步前向映射；在 LM1B 上单步即达 36.01 Gen-PPL，较最强 4 步蒸馏扩散语言模型提速 11.2 倍。

**[Online Class Posteriors for Interpretable and Controllable Discrete Diffusion](online_class_posteriors_for_interpretable_and_controllable_discrete_diffusion.md)**

:   本文提出在离散扩散采样过程中直接结合条件与无条件模型预测来在线追踪类别后验 $p_t(c\mid x_t)$，并据此推导出离散速率函数上的 `and`/`or`/`not` 逻辑组合算子，同时形式化揭示了连续与离散无分类器引导在混合层级上的本质差异，在合成数据、MNIST、文本与抗体序列生成上均取得更优的可控性与可解释性。

**[Self-Conditioned Flow Map Language Models via Fixed-Point Flows](self-conditioned_flow_map_language_models_via_fixed-point_flows.md)**

:   本文将流语言模型中的自条件机制形式化为不动点迭代，据此提出二维「不动点流」及对应的流映射蒸馏框架 $\text{FMLM}^\star$，在 OpenWebText 上刷新了保持数据级熵值的单步与少步文本生成 SOTA。

**[Stochastic Estimation of Transduced Language Models](stochastic_estimation_of_transduced_language_models.md)**

:   本文用带 Horvitz–Thompson 重加权的自适应预算无放回采样（SWOR）替换转换语言模型（TLM）束求和中的确定性阈值剪枝，在理论上证明了目标前缀概率估计的无偏性与几乎必然停机性，在 WikiText-2 文本与 DNA 到氨基酸转换任务上显著改善了计算-方差前沿并将长序列计算时间压缩数个数量级。
