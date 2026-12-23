---
title: >-
  [论文解读] Learning from the Undesirable: Robust Adaptation of Language Models without Forgetting
description: >-
  [AAAI 2026][LLM安全][监督微调] 提出 Learning-from-the-Undesirable (LfU)，一种面向 SFT 的正则化方法，通过对辅助模型施加梯度上升模拟"不良行为"，再通过表示级一致性损失约束原模型与不良模型的内部表征保持一致，有效缓解有限数据微调中的过拟合、遗忘和对抗脆弱性问题。
tags:
  - "AAAI 2026"
  - "LLM安全"
  - "监督微调"
  - "过拟合缓解"
  - "一致性正则化"
  - "知识保留"
  - "对抗鲁棒性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2026/llm_safety/learning_from_the_undesirable_robust_adaptation_of_language_models_without_forge/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2026/llm_safety/learning_from_the_undesirable_robust_adaptation_of_language_models_without_forge/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning from the Undesirable: Robust Adaptation of Language Models without Forgetting

**会议**: AAAI 2026  
**arXiv**: [2511.13052](https://arxiv.org/abs/2511.13052)  
**代码**: [yunpal/LfU](https://github.com/yunpal/LfU)  
**领域**: LLM安全  
**关键词**: 监督微调, 过拟合缓解, 一致性正则化, 知识保留, 对抗鲁棒性  
**网页版**: [https://papernotes.org/AAAI2026/llm_safety/learning_from_the_undesirable_robust_adaptation_of_language_models_without_forge/](https://papernotes.org/AAAI2026/llm_safety/learning_from_the_undesirable_robust_adaptation_of_language_models_without_forge/)  

## 一句话总结

提出 Learning-from-the-Undesirable (LfU)，一种面向 SFT 的正则化方法，通过对辅助模型施加梯度上升模拟"不良行为"，再通过表示级一致性损失约束原模型与不良模型的内部表征保持一致，有效缓解有限数据微调中的过拟合、遗忘和对抗脆弱性问题。

## 研究背景与动机

**SFT 过拟合严重**：在数据有限的场景下对 LM 做监督微调，模型容易依赖虚假模式(spurious patterns)，导致域内泛化差、域外能力严重退化。

**知识遗忘问题**：微调到某一下游任务后，模型往往丧失预训练阶段积累的通用知识，如数学能力在微调后反而下降。

**对提示变体的脆弱性**：SFT 模型在推理时对提示(prompt)的微小语义等价变化高度敏感，输出表现的标准差极大。

**对抗微调攻击**：SFT 得到的安全对齐(alignment)容易被极少步的对抗微调推翻，表明 SFT 学到的是浅层拒绝模式而非鲁棒的安全行为。

**已有方法的局限**：NEFTune 仅向输入嵌入注入高斯噪声，增益有限；Instruction Modelling 将损失扩展到指令部分，改进不大；GEM 通过熵最大化保持输出多样性，但域内外均提升有限；SDFT 需要一个已经指令调优的模型来重写训练数据输出，不兼容未调优的原始模型。

**核心洞察**：过拟合本质上是模型对有限数据的记忆——数据增强可以缓解这一问题。作者提出在**表示层面**做数据增强：通过模拟一步"不良方向"的参数更新来生成多样化的内部表征，然后用一致性正则化迫使模型对这些扰动保持稳定。

## 方法详解

### 整体框架

LfU 在标准 SFT 损失之外引入一个一致性正则项。训练时，首先构造一个辅助模型 $\theta_{\text{aux}}$，对其做一步梯度上升使其偏向不良方向；然后提取原模型与辅助模型每一层的内部表征，通过 MSE 损失约束二者保持一致。最终训练目标为：

$$\ell_{\text{LfU}}(\theta, \theta_{\text{aux}}) = \ell_{\text{SFT}}(\theta) + \lambda \cdot \ell_{\text{cons.}}(\theta, \theta_{\text{aux}})$$

### 关键设计 1：模拟不良更新（One Step towards the Undesirable）

- **功能**：定义辅助模型 $\theta_{\text{aux}}$，在原始参数 $\theta$ 上添加额外可训练组件。计算 SFT 损失关于 $\theta_{\text{aux}}$ 的梯度，然后沿梯度上升方向走一步，使辅助模型偏向不良行为。
- **更新公式**：$\theta_{\text{aux}} \leftarrow \theta_{\text{aux}} + \alpha \cdot \frac{\nabla_{\theta_{\text{aux}}} \ell_{\text{SFT}}(\theta_{\text{aux}})}{\|\nabla_{\theta_{\text{aux}}} \ell_{\text{SFT}}(\theta_{\text{aux}})\|_2}$
- **关键细节**：步长 $\alpha$ 控制扰动幅度；梯度归一化确保扰动方向稳定、不受梯度范数波动影响。
- **与 SAM 的区别**：SAM 对全部参数做梯度上升寻找平坦最小值，LfU 仅对额外添加的辅助组件做上升，原模型参数 $\theta$ 保持冻结。

### 关键设计 2：两种辅助模型构造方式

**方式一：基于 LoRA 的参数扰动**

- 每一层 $\theta_l$ 上添加可训练的低秩矩阵 $\text{LoRA}_l$，构成 $\theta_{\text{aux}} = [\theta_1 + \text{LoRA}_1, \dots, \theta_K + \text{LoRA}_K]$。
- 只更新 LoRA 参数，$\theta$ 冻结。LoRA 参数在每次一致性计算后重新初始化。
- **优势**：直接在参数空间引入结构化扰动，与 LoRA 微调流程天然兼容。

**方式二：基于表示导向的扰动（Representation Steering）**

- 在每一层 $l$ 的内部表征上直接添加可学习的导向向量 $d_l$：$h'_{l,t} = h_{l,t} + d_l$。
- 不修改 $\theta$，仅通过向量加法改变表征。
- **优势**：计算更高效，无需引入额外的矩阵乘法。

### 关键设计 3：表示级一致性正则化

- **损失函数**：$\ell_{\text{cons.}}(\theta, \theta_{\text{aux}}) = \mathbb{E}_{(x,y)\sim\mathcal{D}} \left[\frac{1}{TK} \sum_{t=1}^{T} \sum_{l=1}^{K} \|\text{detach}(h_{l,t}) - h'_{l,t}\|^2\right]$
- **detach 操作**：对原模型表征 $h_{l,t}$ 停止梯度回传，使其成为固定的参考目标，避免一致性损失将原模型拉向不良方向。
- **核心直觉**：一致性损失鼓励辅助模型的不良表征 $h'_{l,t}$ 靠近原模型的表征 $h_{l,t}$，间接使原模型学习到对不良扰动具有内在抵抗力的参数配置。
- **全层覆盖**：对所有 $K$ 层和所有 $T$ 个 token 位置求平均，确保每一层的表征稳定性。

### 训练流程

1. 前向传播计算 SFT 损失 $\ell_{\text{SFT}}(\theta)$
2. 构造辅助模型并前向传播计算 $\ell_{\text{SFT}}(\theta_{\text{aux}})$
3. 对辅助组件做一步归一化梯度上升
4. 再次前向传播辅助模型，提取不良表征 $h'_{l,t}$
5. 计算原模型与辅助模型之间的 MSE 一致性损失
6. 合并 $\ell_{\text{SFT}} + \lambda \cdot \ell_{\text{cons.}}$，反向传播更新 $\theta$

---

## 实验与结果

### 实验设置

- **模型**：Llama-3.1-8B、Llama-3.1-8B-Instruct、Llama-2-7B、Mistral-7B-v0.3
- **微调数据**：GSM8k（数学）、Alpagasus Dolly 3k（多任务）
- **评估**：11 个任务涵盖数学(3)、知识(4)、推理(2)、有用性(2)四大类；另有提示鲁棒性和对抗微调实验

### 核心结果

| 指标 | SFT 基线 | LfU |
|------|---------|-----|
| 数学平均(Llama-3.1-8B) | 51.5 | **54.2**（+16.8% vs vanilla） |
| 提示变体标准差 | 高 | **降低 92.1%** |
| 对抗微调 ASR (HEx-PHI) | 高 | **降低 45.0%** |
| 综合排名 | 3-5 | **1.0-1.5**（稳居第一） |

### 关键发现

1. **域内提升显著**：在 GSM8k 微调+数学评估场景，LfU 在 Llama-3.1-8B 上比 SFT 域内数学得分提高 16.8%，超越所有基线。
2. **域外保持最好**：知识、推理、有用性三大类均未退化，综合排名在所有模型上均为第一。
3. **提示鲁棒性极强**：同义不同表述的提示下，LfU 输出的标准差降低 92.1%。
4. **抗对抗微调**：通过 BeaverTails 安全对齐后做对抗微调，LfU 的攻击成功率远低于 SFT，在 HEx-PHI 上 ASR 降低 45%。
5. **兼容性好**：两种辅助模型构造方式（LoRA 和表示导向）均有效，LoRA 方式略优。

---

## 论文评价

### 优势

- 方法设计精巧：利用"不良更新"做表示级数据增强的思路新颖，与一致性正则化的结合自然。
- 实验全面：覆盖域内外泛化、提示鲁棒性、对抗安全三个正交维度，说服力强。
- 即插即用：不改变 SFT 的基本流程，只添加一个正则项，工程上容易集成。

### 局限

- 计算开销增加：需要额外的前向和梯度计算来构建辅助模型，训练时间约增 30-50%。
- 超参数敏感性：$\lambda$ 和 $\alpha$ 的选择对效果有影响，论文未提供充分的自动化调参指导。
- 仅验证了 7-8B 规模模型，对更大规模模型（如 70B）的效果尚未确认。

---

## 相关工作与关联

- **NEFTune**：向输入嵌入注入噪声，是 LfU 的一个特例（仅在输入端扰动，而 LfU 在参数/表征端扰动），效果弱于 LfU。
- **SAM（Sharpness-Aware Minimization）**：在全参数上做梯度上升寻找平坦损失面，LfU 则仅对辅助组件上升且工作在表示层面。
- **一致性正则化**：源自半监督学习(FixMatch/MixMatch)，LfU 将其从"输入扰动后预测一致"推广到"参数扰动后表征一致"。
- **DPO/RLHF**：对齐阶段的方法，LfU 在 SFT 阶段即可增强泛化，二者可叠加使用。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[AAAI 2026\] TOFA: Training-Free One-Shot Federated Adaptation for Vision-Language Models](tofa_training-free_one-shot_federated_adaptation_for_vision-language_models.md)
- [\[CVPR 2026\] The Blind Spot of Adaptation: Quantifying and Mitigating Forgetting in Fine-tuned Driving Models](../../CVPR2026/llm_safety/blind_spot_of_adaptation_quantifying_and_mitigating_forgetting_in_fine_tuned_driving_models.md)
- [\[AAAI 2026\] Anti-adversarial Learning: Desensitizing Prompts for Large Language Models](anti-adversarial_learning_desensitizing_prompts_for_large_la.md)
- [\[ICCV 2025\] LATTE: Collaborative Test-Time Adaptation of Vision-Language Models in Federated Learning](../../ICCV2025/llm_safety/latte_collaborative_test-time_adaptation_of_vision-language_models_in_federated_.md)
- [\[CVPR 2026\] Revisiting Learning with Noisy Labels: Active Forgetting and Noise Suppression](../../CVPR2026/llm_safety/revisiting_learning_with_noisy_labels_active_forgetting_and_noise_suppression.md)

</div>

<!-- RELATED:END -->
