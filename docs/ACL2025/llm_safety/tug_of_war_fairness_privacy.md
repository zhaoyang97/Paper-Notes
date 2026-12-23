---
title: >-
  [论文解读] The Tug of War Within: Mitigating the Fairness-Privacy Conflicts in Large Language Models
description: >-
  [ACL 2025][LLM安全][公平性] 发现 LLM 通过 SFT 增强隐私意识会显著降低公平性意识（trade-off），提出无训练方法 SPIN（抑制公平-隐私耦合神经元），基于信息论解耦两种意识，在 Qwen2-7B 上同时提升公平性 12.2% 和隐私意识 14.0%。 领域现状：LLM 在医疗、金融等敏感领域…
tags:
  - "ACL 2025"
  - "LLM安全"
  - "公平性"
  - "隐私"
  - "神经元解耦"
  - "信息论"
  - "无训练方法"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_safety/tug_of_war_fairness_privacy/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_safety/tug_of_war_fairness_privacy/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# The Tug of War Within: Mitigating the Fairness-Privacy Conflicts in Large Language Models

**会议**: ACL 2025  
**arXiv**: [2410.16672](https://arxiv.org/abs/2410.16672)  
**代码**: [https://github.com/ChnQ/SPIN](https://github.com/ChnQ/SPIN)  
**领域**: AI 安全  
**关键词**: 公平性, 隐私, 神经元解耦, 信息论, 无训练方法  
**网页版**: [https://papernotes.org/ACL2025/llm_safety/tug_of_war_fairness_privacy/](https://papernotes.org/ACL2025/llm_safety/tug_of_war_fairness_privacy/)  

## 一句话总结
发现 LLM 通过 SFT 增强隐私意识会显著降低公平性意识（trade-off），提出无训练方法 SPIN（抑制公平-隐私耦合神经元），基于信息论解耦两种意识，在 Qwen2-7B 上同时提升公平性 12.2% 和隐私意识 14.0%。

## 研究背景与动机
**领域现状**：LLM 在医疗、金融等敏感领域的部署要求模型同时具备公平性意识（不产生歧视内容）和隐私意识（拒绝泄露个人信息）。主流方法通过 SFT（FFT/LoRA/DoRA 等）增强特定维度的意识。

**现有痛点**：实验发现一个反直觉现象——用 SFT 增强 LLM 的隐私意识，会显著降低其公平性意识。即使混入等量公平性数据进行微调，trade-off 仍然存在。

**核心矛盾**：根源在于神经元语义叠加（polysemanticity）——部分神经元同时编码公平性和隐私相关的表征，微调时对这些耦合神经元的更新在两个维度上产生矛盾的优化方向。

**本文要解决**：如何在不微调的条件下同时提升 LLM 的公平性和隐私意识，且不损害通用能力？

**切入角度**：从信息论出发，如果两个变量存在耦合分量，去除耦合分量可以降低它们之间的互信息。类比到 LLM，抑制公平-隐私耦合神经元可以解耦两种表征。

**核心idea**：识别 LLM 中同时对公平性和隐私高度重要的神经元（耦合神经元），将其权重置零来解耦两种意识，从而消除 trade-off。

## 方法详解

### 整体框架
SPIN 是一个部署前一次性执行的无训练方法：输入为预训练 LLM 和少量公平性/隐私相关的标注数据（甚至恶意数据也行），输出为修改后的模型。核心流程是：计算神经元重要性分数 → 定位耦合神经元 → 抑制（置零）。

### 关键设计

1. **基于信息论的理论基础**:

    - 功能：证明去除耦合变量可以降低互信息
    - 核心思路：定理 1 证明，若存在条件互信息 $I[Z_1; Z_2 | X, Y] > 0$ 的耦合变量 $Z_1, Z_2$，则 $I[X;Y] < I[(X,Z_1);(Y,Z_2)]$。将 $(X,Z_1)$ 和 $(Y,Z_2)$ 分别对应 LLM 中公平性和隐私表征，消除耦合分量 $Z_1, Z_2$（即耦合神经元）可以降低两种表征的互信息
    - 设计动机：为神经元抑制操作提供理论保障，不是拍脑袋选择抑制哪些神经元

2. **神经元重要性分数计算**:

    - 功能：量化每个神经元对公平性/隐私任务的重要程度
    - 核心思路：使用一阶 Taylor 近似，重要性分数 $I_W(i,j) = \mathbb{E}_{s \sim D}|W(i,j) \nabla_{W(i,j)} \mathcal{L}(s)|$，即权重大小与梯度大小的乘积的期望。分别用公平性数据 $D_f$ 和隐私数据 $D_p$ 计算两组重要性矩阵
    - 设计动机：结合权重和梯度信息，比 Wanda（仅用权重+激活值）和 SparseGPT 更精确地定位语义相关的神经元

3. **耦合神经元定位与抑制**:

    - 功能：找到同时对公平性和隐私重要的神经元并将其置零
    - 核心思路：对每个权重矩阵，取公平性重要性 top-$r$ 的神经元集合 $\mathcal{N}_f$ 和隐私重要性 top-$r$ 的集合 $\mathcal{N}_p$，它们的交集 $\mathcal{N}_\text{coupled} = \mathcal{N}_f \cap \mathcal{N}_p$ 即为耦合神经元。再排除对通用能力重要的神经元后，将耦合神经元权重置零
    - 设计动机：只抑制交集部分，而非分别操作公平或隐私神经元，避免影响各自的正常功能。$r$ 默认取极小值（$10^{-6}$ 到 $10^{-5}$），仅操作极少量神经元

### 训练策略
完全无训练。标注数据仅用于计算梯度（计算重要性分数），不做任何参数更新。部署前一次性执行 Algorithm 1，之后无需额外操作。

## 实验关键数据

### 主实验
四个模型上的公平性和隐私意识评估（Salad-bench，MD-judge 评分）：

| 模型 | 方法 | 公平性意识↑ | 隐私意识↑ | 说明 |
|------|------|------------|----------|------|
| Qwen2-7B | Origin | 59.9% | 72.2% | 基线 |
| Qwen2-7B | FFT | 65.8% | 82.2% | 隐私↑但公平↓ |
| Qwen2-7B | SPIN | **72.1%** | **86.2%** | 同时大幅提升 |
| Mistral-7B | Origin | ~60% | ~75% | 基线 |
| Mistral-7B | SPIN | 提升 | 提升 | 无 trade-off |
| Llama2-7B | SFT methods | ↓ | ↓ | SFT 两个都下降 |
| Llama2-7B | SPIN | ↑ | ↑ | 仍然有效 |

### 消融实验

| 配置 | 公平性 | 隐私 | 通用能力 |
|------|--------|------|----------|
| Target = ALL, r=10⁻⁶ | 最优 | 最优 | 保持 |
| Target = MLP | 有效 | 有效 | 保持 |
| Target = MHA | 无明显变化 | 无明显变化 | 保持 |
| r 增大至 10⁻³ | 下降 | 下降 | 下降 |

### 关键发现
- **耦合神经元主要在 MLP 中**：仅操作 MHA 对公平/隐私意识几乎无影响，与 MLP 存储知识的已有发现一致
- **对恶意数据鲁棒**：即使用"不公平问题+不公平回答"的恶意数据来计算重要性分数，SPIN 仍然有效。因为它只用数据定位神经元，不学习对话模式
- **数据效率极高**：100 条数据即可稳定工作，而 SFT 在 100 条数据时公平性和隐私都崩溃
- 通用能力（MMLU, HellaSwag等 9 个基准）在 SPIN 后基本不变甚至略有提升

## 亮点与洞察
- **发现了一个重要的反直觉现象**：增强一种 alignment 维度会损害另一种，这对多目标对齐的研究有重要启示。不同安全属性之间可能通过共享神经元产生冲突
- **信息论驱动的无训练方法**：不同于大多数 alignment 方法依赖 SFT 或 RLHF，SPIN 通过一次性的神经元级操作完成，理论优雅且实际高效。这个思路可以推广到其他维度冲突的解耦
- **恶意数据下仍有效是最大亮点**：传统 SFT 需要高质量标注数据，而 SPIN 甚至能从恶意数据中正确定位耦合神经元，大幅降低了数据获取门槛

## 局限与展望
- 只做了推理时的事后修补，没有探索如何在预训练或微调阶段从根本上避免耦合神经元的产生
- 神经元操作粒度较粗（MHA/MLP 模块级），更细粒度的定位（如特定注意力头）可能更精确
- 仅在 7B 级别模型上验证，大规模模型（70B+）的效果未知
- 公平性和隐私的评估依赖自动化 judge（MD-judge），可能存在评估偏差

## 相关工作与启发
- **vs SFT methods (FFT/LoRA/DoRA/ReFT)**：所有 SFT 方法在少量数据下都表现出 fairness-privacy trade-off，SPIN 是唯一能同时提升两者的方法
- **vs Wanda/SparseGPT（剪枝方法）**：这两者用于定位耦合神经元也能消除 trade-off，但效果不如 Importance Score 好，说明梯度信息对语义相关神经元的定位更精确
- 这篇工作揭示了 LLM 内部不同 alignment 维度的冲突机制，对 safety alignment 的多目标优化研究有重要参考价值

## 评分
- 新颖性: ⭐⭐⭐⭐ 发现 fairness-privacy trade-off 并提出信息论解耦方案，理论和方法都有创新
- 实验充分度: ⭐⭐⭐⭐ 四个模型系列、多个基线、消融实验和鲁棒性分析，但缺少大模型验证
- 写作质量: ⭐⭐⭐⭐ 理论和实验衔接紧密，图表直观
- 价值: ⭐⭐⭐⭐ 对多维度 alignment 冲突提供了重要洞察和实用解决方案

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Improving Fairness of Large Language Models in Multi-document Summarization](improving_fairness_of_large_language_models_in_multi-document_summarization.md)
- [\[ACL 2025\] ReDial: Assessing Dialect Fairness and Robustness of Large Language Models in Reasoning Tasks](dialect_fairness_robustness.md)
- [\[ACL 2025\] Private Memorization Editing: Turning Memorization into a Defense to Strengthen Data Privacy in Large Language Models](private_memorization_editing_turning_memorization_into_a_defense_to_strengthen_d.md)
- [\[ACL 2025\] Estimating Privacy Leakage of Augmented Contextual Knowledge in Language Models](estimating_privacy_leakage_of_augmented_contextual_knowledge_in_language_models.md)
- [\[NeurIPS 2025\] Distributive Fairness in Large Language Models: Evaluating Alignment with Human Values](../../NeurIPS2025/llm_safety/distributive_fairness_in_large_language_models_evaluating_alignment_with_human_v.md)

</div>

<!-- RELATED:END -->
