---
title: >-
  [论文解读] Sandcastles in the Storm: Revisiting Watermarking Impossibility
description: >-
  [ACL 2025][安全][watermarking] 本文通过大规模实验和人类评估挑战了 "Watermarks in the Sand" (WITS) 的理论不可能性结论：证明随机游走攻击的两个关键假设在实践中不成立——混合(mixing)速度极慢（100% 的攻击文本仍可追溯原始来源）且质量预言机(quality oracle)不可靠（仅 77% 准确率），自动攻击仅 26% 成功率，人类质量审核后降至 10%。
tags:
  - "ACL 2025"
  - "安全"
  - "watermarking"
  - "impossibility result"
  - "random walk attack"
  - "mixing time"
  - "quality oracle"
  - "robustness"
  - "WITS"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_safety/sandcastles_watermarking_impossibility/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_safety/sandcastles_watermarking_impossibility/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Sandcastles in the Storm: Revisiting Watermarking Impossibility

**会议**: ACL 2025  
**arXiv**: [2505.06827](https://arxiv.org/abs/2505.06827)  
**代码**: 无  
**机构**: University of California, Los Angeles (UCLA)
**领域**: 安全  
**关键词**: watermarking, impossibility result, random walk attack, mixing time, quality oracle, robustness, WITS  
**网页版**: [https://papernotes.org/ACL2025/llm_safety/sandcastles_watermarking_impossibility/](https://papernotes.org/ACL2025/llm_safety/sandcastles_watermarking_impossibility/)  

## 一句话总结

本文通过大规模实验和人类评估挑战了 "Watermarks in the Sand" (WITS) 的理论不可能性结论：证明随机游走攻击的两个关键假设在实践中不成立——混合(mixing)速度极慢（100% 的攻击文本仍可追溯原始来源）且质量预言机(quality oracle)不可靠（仅 77% 准确率），自动攻击仅 26% 成功率，人类质量审核后降至 10%。

## 研究背景与动机

### 现状

- 文本水印是对抗 AI 内容滥用（错误信息、学术欺诈、IP 盗窃）的关键技术
- WITS（Zhang et al., 2024）的理论分析声称：任何水印方案都可被随机游走攻击在不降低质量的前提下擦除
- 这个"不可能性结论"严重威胁了水印技术的前景，引发了对 AI 问责机制可行性的质疑

### 痛点

- WITS 的理论分析依赖两个关键假设（KA），但从未被实证验证：
    - **KA1（快速混合）**：水印在扰动下能快速溶解，随机游走能高效收敛到平稳分布
    - **KA2（可靠质量保持）**：自动质量预言机能完美引导编辑，确保扰动不降低文本质量
- 理论上优雅的攻击与实际可行性之间可能存在巨大鸿沟
- 如果不可能性结论不成立，水印技术仍有实用价值

### 核心洞察

- 理论分析中的"快速混合"假设需要转移矩阵的第二大特征值接近零，但实际文本空间中这一条件难以满足
- 高质量的文本编辑空间结构化程度高，局部扰动难以跨越语义边界
- "验证比生成容易"的常识在 LLM 水印攻击场景中并不成立

## 方法详解

### 整体框架

设计三个精心对应的研究问题来检验 WITS 的两个关键假设：RQ1 检验 KA1（平稳分布是否可达），RQ2 检验 KA2（质量预言机是否可靠），RQ3 综合评估攻击的实际效果。

### 关键设计 1：Lineage Distinguisher Test（检验 KA1）

- 对每个 prompt 生成两个初始响应作为"起点"
- 对一个起点进行随机游走攻击（例如 1000 步 WordMutator）
- 定期采样中间文本，使用 LLM（Llama-3.1-70B → GPT-4o → o3-mini-high）判断文本来源
- 如果已充分混合，分类准确率应降至随机水平；如果能 100% 区分，说明未混合

### 关键设计 2：Sandcastles Benchmark（检验 KA2）

- 从 arena-human-preference-55k 采样 100 个多样化 prompt
- 生成水印文本后进行最多 20 次迭代扰动
- 在第 1、10、20 步收集人类盲审标注（三元偏好判断：A 更好/B 更好/平局）
- 基准测试 6 种质量预言机变体：MutationOracle、DiffOracle、InternLM Reward Model 等
- 包括 fine-tuned 版本和使用 GPT-4o/GPT-4-Turbo 的变体

### 关键设计 3：全面攻击评估

- 7 种扰动预言机(P)：WordMutator、EntropyWordMutator、SpanMutator、SentenceMutator、DocumentMutator 等
- 3 种水印方案(W)：KGW、SIR（语义水印）、Adaptive
- 充足步数预算（token 级 1000 步，文档级 100 步）
- 使用 InternLM 作为质量预言机引导攻击
- 自动评估 + 人类质量审核双重验证

### 数据集设计

- 熵控制 prompt：覆盖教育、新闻、创意写作三个领域
- 每个领域设计从宽泛到具体的多档 prompt（控制输出空间大小）
- 使用 Llama-3.1-70B-Instruct 生成 270 个水印文本 + 90 个无水印文本
- 额外包含 GPT-4o 无水印输出作为高质量基准

## 实验关键数据

### RQ1：平稳分布可达性（Table 1）

| 扰动方法 | 步数预算 | 测试数 | Llama-3.1-70B 失败 | GPT-4o 失败 | o3-mini 失败 |
|---------|--------|-------|------------------|------------|-------------|
| Word | 1000 | 720 | 0 | 0 | 0 |
| EntropyWord | 1000 | 720 | 0 | 0 | 0 |
| Span | 250 | 720 | 12 | 1 | 0 |
| Sentence | 150 | 720 | 38 | 3 | 0 |
| **总计** | — | **4555** | 53 | 4 | **0** |
| **最终区分率** | | | | | **100%** |

### RQ2：质量预言机性能（Table 2）

| 预言机 | QP Precision | Overall F1 |
|-------|-------------|-----------|
| MutationOracle (Llama-3.1-70B) | 84.62% | 66.93% |
| DiffOracle+FT (fine-tuned) | 69.07% | 76.94% |
| **MutationOracle+FT (GPT-4o+FT)** | **74.51%** | **77.38%** |
| InternLM Reward | 65.69% | 69.84% |

### RQ3：水印擦除成功率

| 评估方式 | 平均攻击成功率 |
|---------|-------------|
| 自动评估（所有扰动方法平均） | 26.1% |
| **人类质量审核后** | **10.5%** |

- Adaptive 水印最鲁棒：SentenceMutator 攻击后 Q-ASR 仅 7.68%
- SIR 水印最脆弱：WordMutator 自动 ASR 57.89%，但人类审核后仅 2.89%

### 关键发现

1. **混合极慢**：4555 次测试中，100% 的攻击文本在数百次编辑后仍可追溯原始来源，直接否定 KA1
2. **预言机不可靠**：最佳预言机 F1 仅 77.4%，近 1/5 的扰动被错误分类，错误在多步攻击中累积
3. **攻击效果有限**：自动攻击仅 26% 成功率，人类审核后降至 10%
4. **理论不可能性 ≠ 实际不可能**：水印技术比理论模型预测的要鲁棒得多

## 亮点与洞察

- **挑战权威理论**：直接用大规模实验反驳了有广泛影响的不可能性结论
- **实验设计精巧**：Lineage Distinguisher Test 是检验混合速度的优雅替代方案
- **人类-自动对比**：揭示了自动评估与人类判断之间 16% 的巨大差距（26% vs 10%）
- **实践意义重大**：重新恢复了水印技术的信心，为继续发展水印防护提供了理论和实证支持
- **"验证 ≠ 容易"**：挑战了"检验质量比生成内容容易"这一广泛共识

## 局限与展望

- 实验使用的模型和水印方案有限，未涵盖所有前沿方案
- 随机游走步数有上限（1000 步），更长的攻击是否能最终混合仍未知
- 质量预言机的改进（如使用更强的评估模型）可能改变结论
- 人类评估规模有限（795 标注），可能存在标注噪声
- 未分析对抗性更强的攻击者（如结合语义理解的定向攻击）

## 相关工作与启发

- WITS (Zhang et al., 2024) 是本文直接挑战的理论工作
- KGW (Kirchenbauer et al., 2023)、SIR (Liu et al., 2024a)、Adaptive (Liu & Bu, 2024) 是评估的三种代表性水印
- 启发：在 AI 安全领域，理论不可能性结论需要用实际约束来重新审视

## 评分

- **新颖性**: ⭐⭐⭐⭐ — 实验驱动反驳理论结论的思路有价值
- **技术深度**: ⭐⭐⭐⭐ — 实验设计严谨，多维度多层次验证
- **实用性**: ⭐⭐⭐⭐⭐ — 对水印技术的发展方向有重大影响
- **实验充分度**: ⭐⭐⭐⭐⭐ — 7 种扰动 × 3 种水印 × 人类评估，非常全面

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Robust and Minimally Invasive Watermarking for EaaS](robust_and_minimally_invasive_watermarking_for_eaas.md)
- [\[NeurIPS 2025\] Revisiting Logit Distributions for Reliable Out-of-Distribution Detection](../../NeurIPS2025/llm_safety/revisiting_logit_distributions_for_reliable_out-of-distribution_detection.md)
- [\[NeurIPS 2025\] Provable Watermarking for Data Poisoning Attacks](../../NeurIPS2025/llm_safety/provable_watermarking_for_data_poisoning_attacks.md)
- [\[AAAI 2026\] Revisiting (Un)Fairness in Recourse by Minimizing Worst-Case Social Burden](../../AAAI2026/llm_safety/revisiting_unfairness_in_recourse_by_minimizing_worst-case_social_burden.md)
- [\[ICCV 2025\] SpecGuard: Spectral Projection-based Advanced Invisible Watermarking](../../ICCV2025/llm_safety/specguard_spectral_projection-based_advanced_invisible_watermarking.md)

</div>

<!-- RELATED:END -->
