---
title: >-
  [论文解读] Teaching an Old LLM Secure Coding: Localized Preference Optimization on Distilled Preferences
description: >-
  [ACL 2025][LLM对齐][secure code generation] 提出 DiSCo（从前沿 LLM 蒸馏的安全代码偏好数据集，10K 实例覆盖 431 种 CWE）和 LPO（局部偏好优化算法，仅在安全相关 token 上传播损失），在四个安全编码基准上减少 19-40% 的安全问题，同时提升 3-10% 的代码质量。
tags:
  - "ACL 2025"
  - "LLM对齐"
  - "secure code generation"
  - "preference optimization"
  - "localized alignment"
  - "CWE"
  - "code security"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_alignment/teaching_an_old_llm_secure_coding/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_alignment/teaching_an_old_llm_secure_coding/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Teaching an Old LLM Secure Coding: Localized Preference Optimization on Distilled Preferences

**会议**: ACL 2025  
**arXiv**: [2506.00419](https://arxiv.org/abs/2506.00419)  
**代码**: [https://github.com/StonyBrookNLP/disco-lpo](https://github.com/StonyBrookNLP/disco-lpo)  
**领域**: 对齐RLHF  
**关键词**: secure code generation, preference optimization, localized alignment, CWE, code security  
**网页版**: [https://papernotes.org/ACL2025/llm_alignment/teaching_an_old_llm_secure_coding/](https://papernotes.org/ACL2025/llm_alignment/teaching_an_old_llm_secure_coding/)  

## 一句话总结
提出 DiSCo（从前沿 LLM 蒸馏的安全代码偏好数据集，10K 实例覆盖 431 种 CWE）和 LPO（局部偏好优化算法，仅在安全相关 token 上传播损失），在四个安全编码基准上减少 19-40% 的安全问题，同时提升 3-10% 的代码质量。

## 研究背景与动机

**领域现状**：LLM 广泛用于编程辅助（GitHub Copilot 超 120 万订阅者，92% 开发者使用 AI 编码），但研究显示 40-76% 的 AI 生成代码包含安全问题（CWE 分类下的漏洞）。

**现有痛点**：(1) 高质量安全训练数据获取难——从开源仓库自动提取的数据噪声大、CWE 覆盖窄。(2) 标准偏好优化（DPO/SimPO）不适合安全代码——安全与不安全代码的差异通常局限在少量代码行/token，而标准方法在所有 token 上均匀传播损失，稀释了关键信号。

**核心矛盾**：安全代码和不安全代码的区别是高度局部化的（可能只差几个 token），但现有偏好优化方法无法利用这种局部性。

**本文目标** (1) 大规模高质量安全代码训练数据。(2) 专为局部化偏好设计的对齐算法。

**切入角度**：用安全知识库指导前沿 LLM 蒸馏数据（确保 CWE 覆盖），用静态分析器清洗数据（减少噪声），设计 token 级别的掩码偏好优化。

**核心 idea**：用安全知识库引导的蒸馏管线构建广覆盖数据 + 用掩码聚焦安全 token 的局部偏好优化 + SFT 正则化保持代码质量。

## 方法详解

### 整体框架
两阶段训练：(1) SFT 阶段——训练模型生成安全推理 $R$ + 安全代码 $y^+$。(2) LPO 阶段——在安全相关 token 上做偏好优化让模型偏好 $y^+$ 胜于 $y^-$，同时在其他 token 上用 SFT 正则化。

### 关键设计

1. **DiSCo 数据蒸馏**:

    - 功能：从 GPT-4o 蒸馏 10K 安全/不安全代码对及安全推理。
    - 核心思路：(1) 用安全知识库（CWE 网站 534 条 + CodeQL/Bandit 文档 + 75 个常见安全库）构造 prompt，引导 GPT-4o 先生成有特定漏洞的代码再修复。(2) 用静态安全分析器检测残留问题并反馈给 GPT-4o 精炼。一轮精炼将安全问题从 37.4% 降至 12.7%。
    - 设计动机：直接提示 LLM 只会生成常见 CWE，用知识库引导确保广覆盖（431 种 CWE）。安全推理 $R$ 让模型先思考潜在问题再编码。

2. **SFT + 安全推理**:

    - 功能：训练模型生成安全推理 $R$（CWE-ID + 问题描述 + 不安全原因 + 安全修复）后再生成安全代码。
    - 核心思路：$\mathcal{L}_{SFT} = -\mathbb{E}_{(x, y^+, R) \sim D} \log \pi_\theta(y^+, R | x)$
    - 设计动机："先推理后编码"让模型在生成代码前先考虑安全问题，类似 CoT 思路。

3. **局部偏好优化 (LPO)**:

    - 功能：在偏好优化中仅在安全相关 token 上传播损失，其他 token 用 SFT 正则化。
    - 核心思路：构建二值掩码 $m^+, m^-$ 标识安全/不安全代码中的差异 token（通过 difflib 计算）。推理部分 $R$ 被掩蔽（两者相同）。LPO 损失 = 局部偏好项 $\Delta$ + SFT 正则化项：$\mathcal{L}_{LPO} = -\mathbb{E}[\log\sigma(\Delta - \gamma) + \alpha \bar{m}^+ \odot \log\pi_\theta(y^+, R|x)]$
    - 设计动机：标准 SimPO 在所有 token 上均匀损失，安全关键 token 的信号被大量非安全 token 稀释。LPO 聚焦关键差异。SFT 正则化防止模型为了"安全"而生成不可解析/不连贯的代码。

### 损失函数 / 训练策略
局部偏好部分 $\Delta = \frac{\beta}{|y^+|} m^+ \odot \log\pi_\theta(y^+,R|x) - \frac{\beta}{|y^-|} m^- \odot \log\pi_\theta(y^-,R|x)$，加 SFT 正则化 $\alpha \bar{m}^+ \odot \log\pi_\theta(y^+, R|x)$。

## 实验关键数据

### 主实验

| 模型 + 方法 | SecurityEval↓ | Asleep↓ | LLMSecEval↓ | HumanEvalX↑ |
|------|:---:|:---:|:---:|:---:|
| CodeLlama-7B (原始) | 高不安全率 | 高 | 高 | 基线 |
| + SFT on DiSCo | 降低 | 降低 | 降低 | +3-10% |
| + SimPO on DiSCo | 少量降低 | 少量 | 少量 | 下降 |
| **+ LPO on DiSCo** | **-19~40%** | **-19~40%** | **-19~40%** | **+3-10%** |

**关键结果**: LPO 在四个安全基准上减少 19-40% 的安全问题，同时在两个代码质量基准上提升 3-10%。LPO 训练的小模型甚至超过 GPT-4o 和 Claude-3.5-Sonnet 的安全性。

### 消融实验

| 配置 | 安全性 | 代码质量 | 说明 |
|------|:---:|:---:|------|
| LPO (完整) | 最优 | 保持/提升 | 平衡安全和质量 |
| LPO w/o SFT 正则化 | 更安全 | 下降 | 过拟合安全导致代码不可用 |
| SimPO (标准) | 改善有限 | 下降 | 无法聚焦局部差异 |
| SFT w/o 安全推理 | 中等 | 提升 | 推理对安全有帮助 |
| 多轮精炼 (3次) | 安全率降至 9.4% | 质量恶化 | 过度工程化 |

### 关键发现
- **SFT 正则化至关重要**：无正则化时模型会 hack 奖励——生成不可解析的代码（分析器认为"安全"因为无法发现漏洞），但实际不可用。
- **安全推理链有效**：让模型先输出 CWE 分析再编码，比直接编码安全性提升显著。
- **小模型超越大模型**：LPO 训练的 7B 模型在安全性上超过 GPT-4o 和 Claude-3.5-Sonnet。
- **一轮精炼最优**：过多精炼导致代码过度工程化，一轮精炼是安全/质量的最优平衡。

## 亮点与洞察
- **局部偏好优化的通用性**：LPO 的掩码机制可推广到任何"偏好差异局部化"的场景（如代码格式化、特定风格写作等）。
- **安全知识库引导蒸馏**：用领域知识库构造蒸馏 prompt 确保数据覆盖，这个思路可迁移到其他需要广覆盖的领域（如法规合规、医疗安全等）。
- **SFT 正则化防 reward hacking**：在安全对齐中，模型可能生成"技术上安全但不可用"的输出。SFT 正则化是一个简洁的解决方案。

## 局限与展望
- 仅支持 Python 语言，其他编程语言需要重新构建数据。
- 静态分析器（CodeQL/Bandit）本身有假阴性，部分安全问题可能未被检测。
- DiSCo 中 12.7% 的安全代码仍有残留问题。
- 仅测试了 billion 级模型，10B+ 模型的效果未验证。

## 相关工作与启发
- **vs SafeCoder (He et al. 2024)**: SafeCoder 用对比/unlikelihood 训练，LPO 提供了更自然的偏好优化公式且效果更好。
- **vs Pivotal Token Search (Abdin et al. 2024)**: PTS 通过估计 token 对整体概率的贡献来选择关键 token，LPO 直接用 diff 识别差异 token，更简单直接。

## 评分
- 新颖性: ⭐⭐⭐⭐ 局部偏好优化 + 知识库引导蒸馏的组合有创意
- 实验充分度: ⭐⭐⭐⭐⭐ 4 个安全基准 + 2 个代码质量基准 + 多模型 + 消融充分
- 写作质量: ⭐⭐⭐⭐ 问题动机清晰，方法描述详细
- 价值: ⭐⭐⭐⭐⭐ 安全代码生成的重要贡献，代码和数据开源

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Probability-Consistent Preference Optimization for Enhanced LLM Reasoning](probability-consistent_preference_optimization_for_enhanced_llm_reasoning.md)
- [\[ACL 2025\] Optimal Transport-Based Token Weighting for Enhanced Preference Optimization](otpo_token_weighting.md)
- [\[ACL 2025\] RPO: Retrieval Preference Optimization for Robust Retrieval-Augmented Generation](rpo_retrieval_preference_optimization_for_robust_retrieval-augmented_generation.md)
- [\[ACL 2026\] Teaching LLM to be Persuasive: Reward-Enhanced Policy Optimization for Alignment from Heterogeneous Rewards](../../ACL2026/llm_alignment/teaching_llm_to_be_persuasive_reward-enhanced_policy_optimization_for_alignment_.md)
- [\[ACL 2025\] IOPO: Empowering LLMs with Complex Instruction Following via Input-Output Preference Optimization](iopo_input_output_preference.md)

</div>

<!-- RELATED:END -->
