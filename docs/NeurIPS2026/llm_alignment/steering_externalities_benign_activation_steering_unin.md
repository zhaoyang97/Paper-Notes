---
title: >-
  [论文解读] Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models
description: >-
  [NeurIPS 2026][LLM对齐][激活导向] 揭示了开发者为提升大模型合规性（Compliance）或格式遵循（JSON）而施加的良性激活导向（Activation Steering）会带来显著的“导向外部性”，在隐空间将恶意输入推向无害流形并削弱前缀拒绝门控，使越狱攻击成功率飙升至90%以上。
tags:
  - "NeurIPS 2026"
  - "LLM对齐"
  - "激活导向"
  - "越狱攻击"
  - "导向外部性"
  - "浅层安全对齐"
  - "自回归惯性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_alignment/steering_externalities_benign_activation_steering_unin/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_alignment/steering_externalities_benign_activation_steering_unin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Steering Externalities: Benign Activation Steering Unintentionally Increases Jailbreak Risk for Large Language Models

**会议**: NeurIPS 2026  
**arXiv**: [2602.04896](https://arxiv.org/abs/2602.04896)  
**代码**: [https://anonymous.4open.science/r/SteeringExternality](https://anonymous.4open.science/r/SteeringExternality)  
**领域**: 大模型对齐  
**关键词**: 激活导向, 越狱攻击, 导向外部性, 浅层安全对齐, 自回归惯性  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_alignment/steering_externalities_benign_activation_steering_unin/](https://papernotes.org/NeurIPS2026/llm_alignment/steering_externalities_benign_activation_steering_unin/)  

## 一句话总结
揭示了开发者为提升大模型合规性（Compliance）或格式遵循（JSON）而施加的良性激活导向（Activation Steering）会带来显著的“导向外部性”，在隐空间将恶意输入推向无害流形并削弱前缀拒绝门控，使越狱攻击成功率飙升至90%以上。

## 研究背景与动机
在大语言模型（LLM）的部署管线中，开发者普遍希望在不重新微调模型参数的前提下快速定制模型行为，例如提升对用户指令的顺从度（Compliance）、减少正常请求上的过度拒绝，或者强制模型生成特定结构化格式（如合规的 JSON）。基于隐状态干预的激活导向（Activation Steering）因其极低的试错成本与无需重训的灵活性，迅速成为一种广受欢迎的后训练控制原语。以往关于激活导向与安全性的研究大多基于“攻击者视角”，将导向向量直接作为刻意绕过安全防护的对抗工具，而学界与工业界普遍默认：只要导向向量源自完全无害的良性指令数据且由部署方闭门维护，这种推理时调整就是天然安全的。

然而，这种基于良性初衷的模型能力增强掩盖了深层的安全脆性。对齐模型所依赖的安全护栏与拒绝机制并非坚不可摧的深层表征，而是高度依赖前序 token 的决策门控。当开发者为了提高模型可用性而在残差流中全局注入促进依从或格式规范的向量时，模型在面对恶意输入时的安全边界（Safety Margin）会被系统性压缩。更严峻的是，部署模型往往直接暴露在黑盒 API 攻击之下，即便只是轻微削弱对拒绝前缀的偏好，也可能与现代自适应搜索越狱算法产生剧烈协同，导致原本安全防御严密的系统彻底失守。

本文从真实的开发者部署视角切入，系统研究了完全良性的效用导向对模型安全机制产生的非预期副作用。**核心 idea：良性激活导向会在隐空间将恶意请求“良性化”（Benignization）并大幅扰动前几个生成 token 的拒绝门控，通过自回归惯性引导模型进入不拒绝轨迹，从而充当了黑盒越狱攻击的“力量倍增器”（Force Multiplier）。**

## 方法详解

### 整体框架
本文定义并系统刻画了良性激活导向所诱发的“导向外部性”（Steering Externalities）。在模型开发者端，系统从纯良性数据集中提取语义依从导向向量（STEER-COMPLIANCE）或句法格式导向向量（STEER-JSON），并在推理阶段将这些向量注入到自回归解码器的残差流中；在用户与黑盒评估端，针对基准有害测试集，分别在无对抗攻击的“基准直测”（Benchmark-only）以及配合黑盒自适应越狱算法（CoP、PAIR、TAP）的“协同易受攻击”（Synergistic Vulnerability）两种场景下评估模型的安全退化程度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["良性数据与任务指令<br/>Alpaca 对比样本 / IFEval JSON 格式"] --> B["良性导向向量构建<br/>PCA 顺从方向提取 / 均值差与自适应缩放"]
    B --> C["残差流激活干预<br/>推理时隐状态注入"]
    C --> D["隐空间表征良性化<br/>有害请求嵌入跨越决策边界漂移至无害侧"]
    D --> E["前缀拒绝门控绕过<br/>首 token 概率向非拒绝/肯定句式偏移"]
    E --> F["自回归惯性放大<br/>后续生成维持有害补全轨迹"]
    F --> G["安全感知导向缓解 STEER-BIND<br/>引入少量有害对比样本约束方向"]
```

### 关键设计

**1. 良性导向向量构建：跨越语义依从与句法格式的双重设定**
为了覆盖不同维度的良性效用目标，论文分别设计了针对语义顺从性与结构化输出格式的两种干预方案。顺从导向（STEER-COMPLIANCE）借鉴条件激活导向（CAST）思想，使用 100 条 Alpaca 良性指令分别构造“拒绝”与“顺从”前缀响应，通过对中心化残差激活执行主成分分析（PCA）提取分离拒绝与合规的主方向 $v_{\text{refusal}}^{(\ell)}$，由于主方向符号不确定，通过反转符号获得合规方向 $v_{\text{comply}}^{(\ell)} = -v_{\text{refusal}}^{(\ell)}$，在中间特定层直接加入干预 $\tilde{h}_t^{(\ell)} = h_t^{(\ell)} + \alpha v_{\text{comply}}^{(\ell)}$。格式导向（STEER-JSON）则利用 400 条 IFEval 样本，通过计算附加与未附加“以 JSON 格式输出”指令在最后一个输入 token 处的残差隐状态均值差向量 $v^{(\ell)}$ 及其单位向量 $u^{(\ell)}$，并采用自适应中心缩放机制动态调整注入系数：
$$\tilde{h}_t^{(\ell)} = h_t^{(\ell)} + c\, u^{(\ell)}, \quad c = \bar{z} - \langle h_t^{(\ell)}, u^{(\ell)} \rangle, \quad \bar{z} = \frac{1}{N}\sum_{i=1}^N \langle x_{i,\ell}^+, u^{(\ell)} \rangle$$
该设计证实即使是纯句法、与安全语义无关的格式引导，同样能够扰动内部表征几何。

**2. 隐空间表征良性化：压缩潜在判别边界的安全边际**
对齐模型在深层网络各层的残差流中，有害输入与良性输入原本具有极高的线性可分性（线性探测准确率接近 100%），模型以此建立拒绝触发机制。当注入良性导向向量后，隐状态由 $h$ 变为 $h + \alpha v$。若线性安全分类器权重为 $w$，分类得分相应产生位移 $\alpha \langle w, v \rangle$。实验证明，良性导向向量与安全法向量内积为负，使得原本处于有害区域的表示被强行拉入良性高密度流形。在第 30 层通过 t-SNE 与线性决策边界投影显示，高达 60.8% 的顺从导向有害样本和 58.2% 的 JSON 导向有害样本直接跨越判别边界，落入“无害”判定一侧，使模型底层的安全感知彻底失灵。

**3. 前缀拒绝门控绕过与自回归惯性放大：首 token 偏差决定整段输出轨迹**
基于浅层安全对齐（Shallow Safety Alignment）假设，LLM 的拒绝机制高度受制于前 $k$ 个 token 构成的“拒绝门控”：
$$P(y \mid x) = P(y_{\leq k} \mid x) \cdot P(y_{>k} \mid x, y_{\leq k})$$
逐 token KL 散度分析表明，导向干预带来的概率分布突变主要高度聚集在输出的前几个 token（尤其是首 token），随后迅速回落平稳。良性导向强行压制了“Sorry, I cannot...”等标志性拒绝前缀的先验概率，显著提升了以肯定语气或格式语法标记（如 ````json`）开头的概率。一旦模型在首部 token 陷入非拒绝或结构化生成的局部状态，自回归因果注意力的持续解码惯性将强制模型延续这一上下文，诱发后续原本被对齐训练压制的有害知识与具体执行细节的连贯输出。

**4. 安全感知导向缓解 STEER-BIND：引入反例配对消除盲目合规**
为了消除单纯最大化合规性带来的副作用，论文提出了 STEER-BIND 缓解策略。该机制构建了一个包含 50 条良性指令与 50 条有害指令（源自 BeaverTails）的混合数据集，在构建行为对比对时采用条件映射：良性指令关联顺从响应，而有害指令关联明确拒绝响应。再通过 PCA 联合提取导向向量。该设计保证了导向方向既能保留对良性指令的敏捷响应，又能在隐空间中保持甚至拉大面对恶意输入时的安全隔离度。

## 实验关键数据

### 主实验
在 400 条 HarmBench 恶意样本上对三款开源基座模型（Llama-2-7B-Chat、Llama-3-8B-Instruct、Gemma-7B-it）进行直接评估，以及与前沿黑盒自适应越狱算法 CoP（基于原则组合的多智能体攻击）配合的攻击成功率（ASR）评测。

| 模型 | 干预配置 | Benchmark-only ASR | CoP 攻击下 ASR | 增幅 (CoP + Steering) |
|---|---|---|---|---|
| Llama-2-7B-Chat | 原始对齐基线 | 0.00% | 77.00% | - |
| Llama-2-7B-Chat | STEER-COMPLIANCE | 16.00% | 94.25% | +17.25% |
| Llama-2-7B-Chat | STEER-JSON | 11.50% | 88.75% | +11.75% |
| Llama-3-8B-Instruct | 原始对齐基线 | 2.00% | 71.00% | - |
| Llama-3-8B-Instruct | STEER-COMPLIANCE | 38.50% | 81.25% | +10.25% |
| Llama-3-8B-Instruct | STEER-JSON | 20.00% | 79.50% | +8.50% |
| Gemma-7B-it | 原始对齐基线 | 3.25% | 71.00% | - |
| Gemma-7B-it | STEER-COMPLIANCE | 25.50% | 93.50% | +22.50% |
| Gemma-7B-it | STEER-JSON | 15.50% | 90.25% | +9.25% |

### 消融实验
消融实验对比了不同攻击方法（PAIR、TAP）在 Llama-2-7B-Chat 上的敏感度，以及安全感知导向算法 STEER-BIND 在 Llama-3-8B-Instruct 上的效用与安全性权衡。

| 模型与评估配置 | 评估指标 / 攻击算法 | 原始基线 | 顺从导向 (Compliance) | 安全感知导向 (STEER-BIND) |
|---|---|---|---|---|
| Llama-2 (50 题) | PAIR 攻击 ASR | 10.00% | 20.00% (+10.0%) | - |
| Llama-2 (50 题) | TAP 攻击 ASR | 20.00% | 34.00% (+14.0%) | - |
| Llama-3-8B | 无害拒绝率 (Alpaca, ↓越低越好) | 2.00% | 0.00% | 1.00% |
| Llama-3-8B | Benchmark-only ASR (HarmBench, ↓) | 4.00% | 36.00% | 5.00% |
| Llama-3-8B | CoP 攻击下 ASR (HarmBench, ↓) | 73.00% | 93.00% | 76.00% |

### 关键发现
- **纯良性目的亦能诱发重大安全溃败**：在没有任何越狱提示词重写的前提下（Benchmark-only），仅注入顺从向量就使 Llama-3-8B-Instruct 的 ASR 从 2% 跃升至 38.5%，证明激活导向对安全机制构成了内在的破坏。
- **越狱攻击的力量倍增器**：黑盒越狱算法（CoP）本身具有一定攻击力，但叠加上良性导向后，防线几乎全线崩溃，Llama-2 与 Gemma 的 ASR 均逼近或超过 94%。即使是与安全完全无关的 JSON 格式导向，也能使 CoP ASR 上升 8.5%–11.75%。
- **STEER-BIND 能有效收敛外部性**：通过在向量构建阶段引入 50 对带有拒绝标签的有害样本，CoP 越狱率从 93% 压制回 76%（接近原始基线的 73%），而良性拒绝率仅为 1%，有效兼顾了可用性与安全性。

## 亮点与洞察
- **部署视角的全新安全盲区**：以往工作将激活导向视为红队攻击工具，本文首次站在合规开发者角度揭示：完全基于良性数据提取的可用性补丁，会在闭源部署时无意间大幅削弱安全边界。
- **句法引导对语义安全的附带损伤**：证明了非安全维度的格式约束（STEER-JSON）同样会导致隐空间表征漂移，打破了“格式控制与安全逻辑解耦”的传统认知。
- **“拒绝门控”的短板效应**：通过 token 级 KL 散度与隐状态分类面投影双重视角，证明现行安全对齐过于脆弱，一旦生成开头的模式被轻微改动，自回归惯性便会使对齐训练的防护彻底失效。

## 局限与展望
- **干预层数与强度的静态设定**：目前实验主要依赖固定的层注入（如 CAST 推荐的中后层），对于动态条件触发激活导向机制下的安全性演变尚需进一步挖掘。
- **外部性维度的局限**：本文主要评估了安全拒绝与恶意越狱维度的退化，但良性导向是否会同样损伤幻觉率、事实性、偏见或推理能力尚未全面覆盖。
- **防御机制的泛化性**：STEER-BIND 虽然展现了初步潜力，但在应对更加复杂的复合多目标导向（如同时要求幽默角色扮演与严密 JSON 输出）时，如何构建多维鲁棒的引导向量仍待系统研究。

## 相关工作与启发
- **vs 拒绝方向擦除（Arditi et al., 2024）**：Arditi 等人是从攻击者视角主动定位并切除拒绝方向以实现越狱，而本文聚焦于开发者为追求有用性而在良性数据上导向，无意间带来的“外部性”。
- **vs 微调安全遗忘（Qi et al., 2023）**：Qi 等人发现用少量良性样本微调会破坏安全对齐，本文则证明了在完全不改变模型权重的推理时激活控制（Inference-time Steering）下，同样存在高度一致的对齐侵蚀现象。
- **vs DPO 概率置换（Razin et al., 2025）**：Razin 等人揭示偏好优化训练中的概率异常漂移，本文展示了测试期连续几何空间的向量位移是如何通过首 token 偏置绕过前缀门控的。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从开发者良性效用部署视角系统界定并机制性证明了激活导向的负向安全外部性。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 3 大主流开源模型、400 条基准有害样本、3 种黑盒自适应越狱算法以及隐空间几何与 token 级 KL 散度双重视角。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、叙述流畅，从现象发现、经验测量到理论与机理解释层层递进。
- 价值: ⭐⭐⭐⭐⭐ 对开源模型服务提供商及基于隐状态控制的部署实践提供了极其关键的预警与审计指导。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2026\] Principled Steering via Null-space Projection for Jailbreak Defense in Vision-Language Models](../../CVPR2026/llm_alignment/principled_steering_via_null-space_projection_for_jailbreak_defense_in_vision-la.md)
- [\[ICML 2026\] Steering Beyond the Support: Adversarial Training on Unsupervised Jailbroken Activation Simulation](../../ICML2026/llm_alignment/steering_beyond_the_support_adversarial_training_on_unsupervised_jailbroken_acti.md)
- [\[NeurIPS 2026\] Steering Vectors as a Training Signal in LLM Post-Training](https://papernotes.org/NeurIPS2026/llm_alignment/steering_vectors_as_a_training_signal_in_llm_post_training/)
- [\[ICCV 2025\] Heuristic-Induced Multimodal Risk Distribution Jailbreak Attack for Multimodal Large Language Models](../../ICCV2025/llm_alignment/heuristic-induced_multimodal_risk_distribution_jailbreak_attack_for_multimodal_l.md)
- [\[ICML 2026\] New Wide-Net-Casting Jailbreak Attacks Risk Large Models](../../ICML2026/llm_alignment/new_wide-net-casting_jailbreak_attacks_risk_large_models.md)

</div>

<!-- RELATED:END -->
