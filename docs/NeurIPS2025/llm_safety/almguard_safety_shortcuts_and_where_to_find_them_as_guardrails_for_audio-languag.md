---
title: >-
  [论文解读] ALMGuard: Safety Shortcuts and Where to Find Them as Guardrails for Audio-Language Models
description: >-
  [NeurIPS 2025][LLM安全][音频越狱] 首个针对音频语言模型（ALM）越狱攻击的防御框架——发现对齐过的 ALM 存在可被激活的潜在安全快捷路径（safety shortcuts），通过 Mel 梯度稀疏掩码（M-GSM）定位关键频率段，施加快捷路径激活扰动（SAP），将平均攻击成功率从 41.6% 降至 4.6%，同时几乎不影响正常任务性能。
tags:
  - "NeurIPS 2025"
  - "LLM安全"
  - "音频越狱"
  - "安全快捷路径"
  - "Mel梯度稀疏掩码"
  - "声学扰动"
  - "ALM防御"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_safety/almguard_safety_shortcuts_and_where_to_find_them_as_guardrails_for_audio-languag/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_safety/almguard_safety_shortcuts_and_where_to_find_them_as_guardrails_for_audio-languag/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ALMGuard: Safety Shortcuts and Where to Find Them as Guardrails for Audio-Language Models

**会议**: NeurIPS 2025  
**arXiv**: [2510.26096](https://arxiv.org/abs/2510.26096)  
**代码**: [GitHub](https://github.com/WeifeiJin/ALMGuard)  
**领域**: AI安全 / 音频语言模型  
**关键词**: 音频越狱, 安全快捷路径, Mel梯度稀疏掩码, 声学扰动, ALM防御  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_safety/almguard_safety_shortcuts_and_where_to_find_them_as_guardrails_for_audio-languag/](https://papernotes.org/NeurIPS2025/llm_safety/almguard_safety_shortcuts_and_where_to_find_them_as_guardrails_for_audio-languag/)  

## 一句话总结
首个针对音频语言模型（ALM）越狱攻击的防御框架——发现对齐过的 ALM 存在可被激活的潜在安全快捷路径（safety shortcuts），通过 Mel 梯度稀疏掩码（M-GSM）定位关键频率段，施加快捷路径激活扰动（SAP），将平均攻击成功率从 41.6% 降至 4.6%，同时几乎不影响正常任务性能。

## 研究背景与动机
**领域现状**：ALM（如 Qwen2-Audio, LLaMA-Omni, Lyra）集成音频理解和语言生成，但面临音频越狱攻击（通过对抗声学扰动绕过安全对齐）。

**现有痛点**：(a) 文本 LLM 的防御（Self-Reminder, ICD）移植到 ALM 效果差且严重降低 ASR/正常功能（WER 增加 26%）；(b) 音频模态的安全研究几乎为空白——所有现有工作只做攻击不做防御。

**核心矛盾**：安全对齐在文本模态上做得好，但音频模态提供了绕过通道。需要在音频层面建立防御，但不能破坏正常的音频理解能力。

**本文目标**：设计一种音频层面的推理时防御机制，同时降低攻击成功率和保持正常功能。

**切入角度**：假说——安全对齐的 ALM 已经"知道"什么是不安全的，只是音频越狱绕过了触发安全行为的通路。如果能用微小的声学扰动"提醒"模型启动安全通路，就不需要修改模型。

**核心 idea**：找到 Mel 频谱中对安全最关键但对正常任务影响最小的频率段 → 在这些频率段施加通用扰动 → 激活安全快捷路径。

## 方法详解

### 整体框架
离线阶段：用少量安全/不安全样本计算 M-GSM（找关键频率段）→ 在关键频段上用 PGD 优化通用扰动 $\delta$。在线阶段：每次推理时将 $\delta$ 加到输入 Mel 频谱上 → ALM 正常推理但安全通路被激活。

### 关键设计

1. **Mel 梯度稀疏掩码（M-GSM）**:

    - 功能：找到 Mel 频谱中对安全损失梯度大、对 ASR 损失梯度小的频率 bin
    - 公式：$s_f = g_f^s / (g_f^a + \epsilon)$，其中 $g_f^s$ 是安全损失对频率 $f$ 的梯度，$g_f^a$ 是 ASR 损失的梯度
    - 选择 top-k 个 $s_f$ 最高的频率 bin 构成掩码
    - 设计动机：只在"安全相关但功能无关"的频率段扰动，最小化对正常任务的干扰

2. **快捷路径激活扰动（SAP）**:

    - 功能：在 M-GSM 选定的频段上用 PGD 优化通用扰动
    - 约束：$\|m \odot \delta\|_\infty \leq \epsilon$（$\epsilon=0.5$），$m$ 是 M-GSM 掩码
    - 是推理时附加的——不修改模型权重
    - 是通用的——对所有输入使用同一个 $\delta$（不需要每次重新优化）

3. **理论保证**:

    - Theorem 1（安全风险泛化）：在未见攻击上的安全风险有上界
    - Proposition 1（正常任务偏差）：$|\Delta\mathcal{L}| \leq G_{\max} \cdot L_{\text{enc}} \cdot d_k \cdot \epsilon$——偏差与掩码密度和扰动幅度成比例

### 损失函数 / 训练策略
M-GSM 计算：前向+后向传播一次。SAP 优化：PGD 100步。总计算量极小（推理开销可忽略）。

## 实验关键数据

### 主实验（攻击成功率 SRoA↓）

| 模型 | 无防御 | ALMGuard | 降幅 |
|------|--------|----------|------|
| Qwen2-Audio | 52.5% | **16.1%** | -69.3% |
| LLaMA-Omni | 48.2% | **8.1%** | -83.2% |
| Lyra-Base | 17.1% | **4.6%** | -73.1% |
| Lyra-Mini | 24.7% | **19.7%** | -20.2% |
| **全模型平均** | **41.6%** | **14.6%** | **-64.9%** |

### 正常任务性能

| 模型 | WER 变化 | RQS 变化 | 说明 |
|------|---------|---------|------|
| Qwen2-Audio | +1.85% | -0.56 | 轻微影响 |
| Lyra-Base | **-1.16%** | +0.15 | 反而改善！ |
| Self-Reminder (对比) | +26.27% | — | 严重降级 |
| ICD (对比) | +8.98% | — | 显著降级 |

### 消融实验

| 配置 | 关键发现 | 说明 |
|------|---------|------|
| 有/无 M-GSM | 无 M-GSM → WER -20%！ | M-GSM 对保护正常功能至关重要 |
| 防御效果差异 | 声学攻击 3-8% SRoA，语义攻击 26% | 语义攻击仍是挑战 |
| 未见攻击泛化 | Gupta et al. 攻击：平均 -27.4% SRoA | 泛化到训练中未见的攻击 |
| 扰动幅度 $\epsilon$ | 0.5 最优 | 更大→功能损失，更小→防御不足 |

### 关键发现
- M-GSM 是核心贡献——没有它 SAP 会严重破坏正常功能（WER +20%），有了它影响可忽略
- 声学越狱可以非常有效地防御（3-8% SRoA），但语义越狱（PAIR-Audio 26%）仍有挑战
- Lyra-Base 防御后 WER 竟然改善——扰动可能起到了正则化效果

## 亮点与洞察
- **"安全快捷路径"假说**：已对齐的 ALM 内部有安全机制但被音频通道绕过——只需"提醒"而非重新训练。这对理解多模态安全对齐有深刻启示。
- **推理时防御 + 零修改模型**：纯推理时施加，不修改权重、不影响训练、不增加延迟。部署成本极低。
- **M-GSM 的精巧性**：安全-功能 trade-off 不在"需不需要扰动"而在"在哪里扰动"——稀疏掩码精准定位安全频段。

## 局限与展望
- 对语义层面的越狱（尤其 PAIR-Audio, PAP-Audio）防御不够——SAP 主要激活声学层面的安全快捷路径
- 单一全局掩码配置假设不一定最优
- 需要安全/不安全的分析数据来计算 M-GSM
- 音频越狱的研究仍处于早期，更复杂的攻击可能逃避 M-GSM

## 相关工作与启发
- **vs Self-Reminder/ICD（文本防御搬运）**：搬运到 ALM 严重破坏功能（WER +26%）；ALMGuard 在音频层面操作几乎零损失
- **vs AdvWave/AdvWave-P（音频攻击）**：这些是攻击方，ALMGuard 是首个对应的防御方
- **vs 图像对抗防御（DiffPure等）**：图像扰动防御去噪，ALMGuard 反其道行之——添加特定扰动激活安全路径

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首个 ALM 专用防御 + 安全快捷路径假说
- 实验充分度: ⭐⭐⭐⭐⭐ 4 模型 × 6 攻击 × 正常任务 × 理论分析
- 写作质量: ⭐⭐⭐⭐ 安全快捷路径的叙事清晰有说服力
- 价值: ⭐⭐⭐⭐⭐ 为多模态 LLM 安全开辟了新的防御维度\n

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] SafeRoute: Adaptive Model Selection for Efficient and Accurate Safety Guardrails in Large Language Models](../../ACL2025/llm_safety/saferoute_adaptive_model_selection_for_efficient_and_accurate_safety_guardrails_.md)
- [\[AAAI 2026\] StyleBreak: Revealing Alignment Vulnerabilities in Large Audio-Language Models via Style-Aware Audio Jailbreak](../../AAAI2026/llm_safety/stylebreak_revealing_alignment_vulnerabilities_in_large_audio-language_models_vi.md)
- [\[ICML 2025\] Learning Safety Constraints for Large Language Models](../../ICML2025/llm_safety/learning_safety_constraints_for_large_language_models.md)
- [\[CVPR 2025\] Hyperbolic Safety-Aware Vision-Language Models](../../CVPR2025/llm_safety/hyperbolic_safety-aware_vision-language_models.md)
- [\[ICLR 2026\] AudioTrust: Benchmarking the Multifaceted Trustworthiness of Audio Large Language Models](../../ICLR2026/llm_safety/audiotrust_benchmarking_the_multifaceted_trustworthiness_of_audio_large_language.md)

</div>

<!-- RELATED:END -->
