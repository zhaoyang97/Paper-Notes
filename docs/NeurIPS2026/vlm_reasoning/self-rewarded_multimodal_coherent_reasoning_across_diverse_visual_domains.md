---
title: >-
  [论文解读] Self-Rewarded Multimodal Coherent Reasoning Across Diverse Visual Domains
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][VLM Reasoning][过程级自奖励] 针对多模态推理仅依靠最终答案监督导致中间思维链幻觉、逻辑漂移与视觉脱靶的问题，SR-MCR 提出无需外部人工偏好标签的自奖励多模态连贯推理框架，融合语义一致性、词汇保真度、无冗余性、视觉定位和单步连贯性五大过程信号，并通过置信度感知冷却机制的无 Critic GRPO 实现稳定强化学习对齐。
tags:
  - "NeurIPS 2026"
  - "VLM Reasoning"
  - "过程级自奖励"
  - "视觉定位"
  - "单步逻辑连贯性"
  - "GRPO"
  - "置信度冷却"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/vlm_reasoning/self-rewarded_multimodal_coherent_reasoning_across_diverse_visual_domains/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/vlm_reasoning/self-rewarded_multimodal_coherent_reasoning_across_diverse_visual_domains/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Self-Rewarded Multimodal Coherent Reasoning Across Diverse Visual Domains

**会议**: NeurIPS 2026  
**arXiv**: [2512.22545](https://arxiv.org/abs/2512.22545)  
**论文**: [https://arxiv.org/abs/2512.22545](https://arxiv.org/abs/2512.22545) [https://openreview.net/forum?id=tMbUp1FMia](https://openreview.net/forum?id=tMbUp1FMia)  
**领域**: VLM推理  
**关键词**: 过程级自奖励, 视觉定位, 单步逻辑连贯性, GRPO, 置信度感知冷却机制  
**网页版**: [https://papernotes.org/NeurIPS2026/vlm_reasoning/self-rewarded_multimodal_coherent_reasoning_across_diverse_visual_domains/](https://papernotes.org/NeurIPS2026/vlm_reasoning/self-rewarded_multimodal_coherent_reasoning_across_diverse_visual_domains/)  

## 一句话总结

SR-MCR 用五项过程代理信号和带置信度冷却的无 critic GRPO 对齐多模态推理，不用人工偏好标签，7B 模型在论文报告的六项通用基准上平均得分为 81.4，基座为 74.8。

## 研究背景与动机

视觉问答中，答案正确不意味着推理过程可靠：模型可能引用图中不存在的物体，或在相邻两步自相矛盾后碰巧选对。若奖励只看最终答案，这些错误就不会直接受到惩罚；若用词汇重合度之类的单一代理，改用符号或同义表达的正确推理又可能被低估。

**核心思路是让冻结工具分别检查模型生成的推理与答案、图像证据和相邻步骤，再把这些不完美但互补的信号组合成自奖励，用来更新生成策略。**

## 方法详解

### 整体框架

给定图像和问题，当前策略采样多份回答，每份包含推理过程和最终答案。训练时，五项过程评分经可靠性加权合成单个候选奖励，再由冷却式 SR-GRPO 更新 LoRA 适配器；冻结基座只作为训练目标中的参考策略，不是采样策略。推理时用更新后的策略作答；原文 §3.3 还描述了可用未冷却的综合奖励重排多个候选的做法。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["图像与问题"] --> B["当前策略采样<br/>推理与答案"]
    B --> C["五项过程评分<br/>冻结工具检查"]
    C --> D["可靠性加权<br/>合成候选奖励"]
    D --> E["冷却式 SR-GRPO<br/>参考基座，更新 LoRA"]
    E --> F["推理：更新后策略作答<br/>可选候选重排"]
```

### 关键设计

**1. 五项过程评分：把答案自洽和图像证据分开检查**

语义一致性用冻结的 Sentence-BERT 计算每句推理与生成答案的余弦相似度，再取平均；词汇保真度用 ROUGE-L 衡量推理全文和生成答案的表面重合。两项的参照都是模型自己的答案，不是标准答案，因此可以检查自洽，却不能证明答案为真。非冗余性则取 $1$ 减去重复二元组占全部二元组的比例，不用复述答案的次数充当推理质量。

视觉定位从推理中抽取实体提及（如用 spaCy），用冻结检测器（如 DETR）给原图提出候选框。对每个提及，取它与所有区域裁剪之间最高的 CLIP 余弦相似度，再对提及取平均；所以它衡量的是能否找到相近的视觉证据，不直接验证物体间的关系。步骤连贯性用冻结的自然语言推理模型（如 DeBERTa-v3-large）为每对相邻步骤估计蕴含概率 $e_i$ 和矛盾概率 $c_i$，取 $\min(e_i,1-c_i)$ 后在所有相邻对上求均值。这是局部文本一致性的代理，不是整条推理的证明。

**2. 可靠性加权：不让单一代理主导所有任务**

原始分数先按第 1 和第 99 百分位截断，再做最小–最大归一化。随后用 $\lambda_k=\operatorname{softmax}(\alpha\,\mathrm{Relia})_k$ 作权重，将五项分数加权求和为 $[0,1]$ 内的候选奖励 $R$；$\alpha>0$ 越大，权重越集中。小型有标注验证集允许用分数与正确性的 Pearson 相关性校准；没有标签时，原文提出逆方差、指数移动平均稳定性，也允许等权。信号稳定不等于它能辨别对错；可选验证标签与主训练循环不使用标准答案是两件事。

**3. 冷却式 SR-GRPO：按奖励和生成置信度调节候选分数**

主文 §3.3 式（8）先对可选重归一化的奖励 $\tilde R$ 取幂，再用当前策略的平均 token 负对数似然（NLL）做门控：

$$
R_{\mathrm{adj}}=\tilde R^\gamma\,\sigma\!\bigl(\kappa(\bar\ell_\theta-c)\bigr).
$$

对正的 $\gamma$ 和 $\kappa$，低奖励样本因幂次项而得分较低；在原奖励固定时，NLL 越小（模型越自信），门控值越小，而非压低高 NLL。补充材料 §11.2–11.3 却使用反号 $\sigma(\kappa(c-\ell_\theta))$。其指数衰减推导假设代理奖励掺有噪声、虚高奖励样本位于高 NLL 区域，且比较的策略梯度只被该门控乘法缩放。这个条件性结论不适用于式（8）的门控方向，也不能保证防止奖励劫持或模式坍塌。消融报告的是有无冷却的得分差，不能判定采用了哪种符号。

### 损失函数 / 训练策略

主文式（9）写成用 $R_{\mathrm{adj}}$ 加权的当前策略对冻结参考策略的对数概率比（取负后最小化），另加 $\beta_{\mathrm{KL}}\,\mathrm{KL}(\pi_\theta\|\pi_0)$ 限制策略漂移。式（9）未显式减组均值；补充材料式（11）则另外给出近似梯度，用 $R_{\mathrm{adj}}(y_i)-\bar R$ 表示相对优势，说明高于组均值但不是组内最佳的候选也可贡献正信号，低于均值则给负信号。两式不应写成同一个估计器；论文未训练单独的价值网络。

主实验在 Qwen2.5-VL 上训练 LoRA；§6 列出不带提示信息的 ScienceQA-IMG 与 Visual7W。表 9 报告每组 4 个候选、AdamW 学习率 $10^{-6}$、KL 权重 $10^{-2}$；式（8）列的是冷却参数示例（$\gamma=1.0$、$\kappa=5.0$、$c=0.1$）。§3.3 另提到无参考答案时可只保留视觉定位、非冗余性和步骤连贯性；这不同于表 3 只留视觉定位与步骤连贯性的双项消融。仅用适配后模型生成不调用评分工具；若做重排，则不能沿用零额外推理开销的说法。

## 实验关键数据

### 主实验

表 1 节选。§4.1 将六项通用基准指标记为 ACC，下面保留论文报告的百分制分值；括号为相对于同规模基座的平均分变化（百分点）。MME 的 ACC+ 是同图两道是非题都答对才计为正确，不能与单题 ACC 混用（图 3、§10）。§9 说明 MME 使用是非题提示，V\*Bench 使用多选提示。

| 模型 | MMMU (val) | MMBench (v1.1) | MME | ChartQA (test) | AI2D | HallBench | 平均 |
|---|---|---|---|---|---|---|---|
| Gemini-2.0-Pro | 72.6 | 83.0 | 86.1 | 91.2 | 84.8 | 49.8 | 77.9 |
| GPT-4o-latest | 70.7 | 84.3 | 84.2 | 91.5 | 86.3 | 57.0 | 79.0 |
| Qwen2.5-VL-3B | 48.1 | 82.4 | 77.5 | 87.0 | 80.7 | 48.3 | 70.7 |
| Qwen2.5-VL-7B | 50.3 | 86.7 | 82.2 | 89.5 | 84.0 | 56.0 | 74.8 |
| Keye-VL-8B-Thinking | 63.4 | 81.7 | 83.5 | 88.0 | 86.4 | 62.7 | 77.6 |
| SAIL-VL2-8B-Thinking | 66.1 | 90.4 | 86.0 | 93.6 | 87.4 | 61.5 | 80.8 |
| **SR-MCR-3B** | 52.8 | 86.9 | 80.8 | 90.9 | 84.3 | 51.9 | **74.6** (+3.9) |
| **SR-MCR-7B** | 67.6 | 91.2 | 87.3 | 94.5 | 88.2 | 59.4 | **81.4** (+6.6) |

SR-MCR-7B 的平均分在表 1 所列模型中最高，但 HallBench 低于 Keye-VL-8B-Thinking（59.4 对 62.7）。表 2 的 V\*Bench 单列如下；7B 相对同规模基座提高 2.10 个百分点（78.53 到 80.63），超过表中最强开源对照 WeThink-7B 的 79.58。

| 模型 | 属性 | 空间 | 总分 |
|---|---|---|---|
| GPT-4o | 62.03 | 72.00 | 66.00 |
| WeThink-7B | 82.61 | 75.00 | 79.58 |
| Qwen2.5-VL-3B | 78.26 | 60.53 | 71.20 |
| Qwen2.5-VL-7B | 80.87 | 75.00 | 78.53 |
| **SR-MCR-3B** | 81.16 | 61.60 | 73.12 |
| **SR-MCR-7B** | 83.48 | 76.32 | 80.63 |

### 消融实验

表 3 与图 4，均为通用基准平均分。破折号表示这里不列正文未给出的数值。

| 配置 | 3B | 7B |
|---|---|---|
| 完整 SR-MCR | 74.6 | 81.4 |
| 去语义一致性 | 73.9 | 80.5 |
| 去词汇保真度 | 74.1 | 80.9 |
| 去非冗余性 | 73.5 | 80.2 |
| 去视觉定位 | 72.0 | 78.5 |
| 去步骤连贯性 | 71.8 | 78.1 |
| 仅视觉定位与步骤连贯性 | 74.0 | 80.7 |
| 去置信度冷却 | 72.8 | 79.6 |
| SR-PPO（有 critic） | — | 79.1 |
| Qwen2.5-VL 基座 | 70.7 | 74.8 |

### 关键发现

- 在 7B 上，去步骤连贯性下降 3.3 个百分点，去视觉定位下降 2.9 个百分点，去冷却下降 1.8 个百分点；仅用前两项仍比完整模型低 0.7 个百分点。7B 的 SR-PPO 比完整方法低 2.3 个百分点。这些是所测配置下的对照，不区分组件交互，也不独立验证梯度方差机制。
- §4.6 随机抽取 100 个案例做盲 A/B，GPT-4o（2024-11-20）按连贯性、逻辑性和完整性判断两份推理。原文报告 SR-MCR-7B 与基座的偏好比例为 90.82% 与 9.18%；这是模型评委偏好，不是人类偏好或答案准确率。小数比例也不宜直接解读成 100 个案例的整数计数。
- §7.1 的离线 RFT 从冻结基座生成的 4 个候选中选自奖励最高的回答做 SFT，表 4 报告其平均分 78.7，在线 SR-MCR 为 81.4。表 4 的 MME 列对基座和 SR-MCR 分别写 89.5 和 94.5，恰与表 1 的 ChartQA 列一致、不同于表 1 的 MME（82.2 和 87.3）；该表的 Avg. 也不是所列四项的简单均值。这里保留报告口径，不把差距解释成只改变在线采样的因果效应。
- §7.2 表 5 在 8 张 H800、全局批量 128 下，7B SR-MCR 为 5.2 秒/步、峰值显存 56 GB；SR-PPO 为 8.4 秒/步、78 GB，SFT 为 2.5 秒/步、42 GB。该效率对比的批量不是表 9 报告的训练全局批量 4。§8.2 表 7 中自评替换的 77.8 是 V\*Bench 总分，不是六项平均分；同表 HallBench 的基座为 48.3，与表 1 的 7B 基座 56.0 不一致，不跨表计算提升。

## 亮点与洞察

- 外部冻结工具不需要为这次训练另学一个奖励模型，也不必和生成器共享同一个判断盲点。表 7 中，工具奖励的 HallBench 得分为 59.4，内部自评替换为 46.1；这支持该配置下的外部工具选择，不等于检测器提供了真值。
- 过程信号在整条候选回答上汇总；邻接步参与打分，但没有为每步提供独立真值。图 6 中长度奖励与总奖励同升，也不能单凭奖励曲线断定推理更忠实。

## 局限与展望

- 候选框漏检及 CLIP 匹配错误会传入奖励，局部连贯也可能维持一条起点错误的推理。§12 的失败例包括把红牙刷误判为蓝色，以及在视角含糊时判错左右。
- 实验主要覆盖静态图像。作者提出向视频推理扩展、建模不确定性，以及扩大到预训练；这些不是本文已验证的能力。

## 相关工作与启发

- RLHF 和 DPO 可通过人类偏好监督整份回答；本文的区别是从生成文本与图像直接构造奖励，不是声称传统方法只能监督终答。
- RLVR 常以规则或验证器核对客观结果；SR-MCR 用可打分但未必正确的过程代理覆盖难以逐步验证的开放视觉任务。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ [将互补的过程信号和带冷却的无 critic 优化结合]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖六项通用基准、V\*Bench、消融与效率对照]
- 写作质量: ⭐⭐⭐⭐⭐ [方法构件清楚，主文与补充材料的冷却符号需分别阅读]
- 价值: ⭐⭐⭐⭐⭐ [提供不依赖人工偏好标签的多模态后训练思路]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] VideoAnchor: Reinforcing Subspace-Structured Visual Cues for Coherent Visual-Spatial Reasoning](../../ICLR2026/vlm_reasoning/videoanchor_reinforcing_subspace-structured_visual_cues_for_coherent_visual-spat.md)
- [\[NeurIPS 2026\] Reinforcing Multimodal Reasoning Against Visual Degradation](https://papernotes.org/NeurIPS2026/vlm_reasoning/reinforcing_multimodal_reasoning_against_visual_degradation/)
- [\[NeurIPS 2026\] Look Before You Reason: Implicit Visual Thinking for Efficient Multimodal Reasoning](https://papernotes.org/NeurIPS2026/vlm_reasoning/look_before_you_reason_implicit_visual_thinking_for_efficient_multimodal_reasoni/)
- [\[ECCV 2026\] OmniMapBench: Benchmarking Visual-Centric Reasoning on Diverse Map Documents](https://papernotes.org/ECCV2026/vlm_reasoning/omnimapbench_benchmarking_visual-centric_reasoning_on_diverse_map_documents/)
- [\[ICLR 2026\] FlowGen: Synthesizing Diverse Flowcharts to Enhance and Benchmark MLLM Reasoning](../../ICLR2026/vlm_reasoning/flowgen_synthesizing_diverse_flowcharts_to_enhance_and_benchmark_mllm_reasoning.md)

</div>

<!-- RELATED:END -->
