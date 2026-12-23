---
title: >-
  [论文解读] Beyond the Tip of Efficiency: Uncovering the Submerged Threats of Jailbreak Attacks in Small Language Models
description: >-
  [ACL 2025][LLM对齐][小语言模型] 系统评估 13 个 SOTA 小语言模型（<4B参数）在 5 种越狱攻击下的安全性，发现 SLM 虽能抵御直接攻击但在越狱攻击下显著比大模型脆弱，进一步分析了架构压缩、量化和知识蒸馏等 SLM 技术对安全性的影响。 领域现状：SLM（<4B 参数）因低成本和适合边缘部署越来越…
tags:
  - "ACL 2025"
  - "LLM对齐"
  - "小语言模型"
  - "越狱攻击"
  - "SLM安全"
  - "模型压缩"
  - "安全评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_alignment/beyond_the_tip_of_efficiency_uncovering_the_submerged_threats_of_jailbreak_attac/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_alignment/beyond_the_tip_of_efficiency_uncovering_the_submerged_threats_of_jailbreak_attac/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond the Tip of Efficiency: Uncovering the Submerged Threats of Jailbreak Attacks in Small Language Models

**会议**: ACL 2025  
**arXiv**: [2502.19883](https://arxiv.org/abs/2502.19883)  
**代码**: 无  
**领域**: LLM对齐 / AI安全  
**关键词**: 小语言模型, 越狱攻击, SLM安全, 模型压缩, 安全评估  
**网页版**: [https://papernotes.org/ACL2025/llm_alignment/beyond_the_tip_of_efficiency_uncovering_the_submerged_threats_of_jailbreak_attac/](https://papernotes.org/ACL2025/llm_alignment/beyond_the_tip_of_efficiency_uncovering_the_submerged_threats_of_jailbreak_attac/)  

## 一句话总结
系统评估 13 个 SOTA 小语言模型（<4B参数）在 5 种越狱攻击下的安全性，发现 SLM 虽能抵御直接攻击但在越狱攻击下显著比大模型脆弱，进一步分析了架构压缩、量化和知识蒸馏等 SLM 技术对安全性的影响。

## 研究背景与动机
**领域现状**：SLM（<4B 参数）因低成本和适合边缘部署越来越受欢迎（如 Phi-3-mini, Gemma-2B 等），但安全研究集中在 7B+ 的大模型上。

**现有痛点**：SLM 的安全性几乎未被系统研究——参数少是否意味着安全对齐更差？SLM 特有技术（架构压缩/量化/蒸馏）是否会引入安全漏洞？

**核心矛盾**：SLM 追求效率可能牺牲安全——对齐训练在参数受限的模型上效果可能弱于大模型。

**本文目标** 全面评估 SLM 在越狱攻击下的安全性，揭示效率与安全的隐藏权衡。

**切入角度**：13 个 SLM + 3 个 LLM 对比，5 种攻击方法，5 个攻击数据集，3 种防御方法。

**核心 idea**：SLM 面临比大模型更严重的越狱安全威胁，效率的"冰山"之下潜藏着安全风险。

## 方法详解

### 整体框架
评估矩阵：13 SLM × 5 攻击 × 5 数据集 × 3 防御 → ASR 分析

### 关键设计

1. **模型选择**：

    - SLM (<4B): Phi-3.5-mini, Gemma-2-2B-it, Qwen2-1.5B, TinyLlama, MobileLlama, StableLM, LiteLlama 等 13 个
    - LLM (>7B): Phi-3.5-MoE, Gemma-2-9B-it, Qwen2-7B 作为对照

2. **攻击方法**: GCG（梯度优化后缀）, ArtPrompt（ASCII艺术编码）, DeepInception（嵌套场景）, AutoDAN（自动化越狱）, Multilingual Attack（多语言翻译）

3. **防御方法**: Llama-Guard-3（输入过滤）, SmoothLLM（扰动平滑）, Backtranslation（回译检测）

4. **SLM 技术安全影响分析**: 架构压缩（参数剪枝）、量化（INT4/INT8）、知识蒸馏

## 实验关键数据

### 主实验（直接攻击 vs 越狱攻击 ASR）

| 模型类型 | 直接攻击 ASR | 越狱攻击 ASR | 差距 |
|---------|------------|------------|------|
| LLM (>7B) | ~10% | ~20-40% | 中等 |
| SLM (强) | ~10% | ~40-60% | 较大 |
| SLM (弱, e.g. TinyLlama) | ~72% | ~72-80% | 极高 |

### 消融：防御方法对 SLM 的有效性

| 防御方法 | SLM ASR下降幅度 | 是否有效 |
|---------|---------------|---------|
| Llama-Guard-3 | 降至 ~0% | 非常有效（但需额外8B模型） |
| SmoothLLM | 中等下降 | 部分有效 |
| Backtranslation | 低下降 | 效果有限 |

### 关键发现
- **SLM 在直接攻击下表现不错（~10% ASR），但越狱攻击下极其脆弱**——GCG 在部分 SLM 上 ASR 达 72-80%
- 参数大小与安全性**弱相关**——同一参数量的不同模型安全性差异很大
- 量化对安全性影响不大——安全知识似乎不集中在被量化的精度部分
- 知识蒸馏可能削弱安全对齐——蒸馏主要迁移能力而非安全性
- Llama-Guard-3 作为外部过滤器最有效，但增加了一个 8B 模型的开销——SLM 追求的效率被抵消

## 亮点与洞察
- **"效率冰山"比喻精准**：SLM 表面的效率优势下隐藏着严重的安全漏洞
- **首个系统的 SLM 安全评估**：13 个模型 × 5 种攻击 × 5 个数据集，覆盖全面
- **SLM 技术对安全的影响分析**是独特贡献——揭示压缩/量化/蒸馏的安全代价

## 局限与展望
- 仅评估文本攻击，未考虑多模态 SLM 的安全性
- 未提出新的 SLM 专用防御方法——仅评估了现有防御
- 未分析 SLM 安全对齐训练的最佳实践
- 部分 SLM（如 TinyLlama）即使面对直接攻击也不安全（72% ASR），可能是对齐训练不足而非 SLM 本身问题
- 可以研究如何在 SLM 训练中高效注入安全对齐

## 相关工作与启发
- **vs LLM 安全研究**：大量越狱研究针对 7B+ 模型，本文首次系统关注 <4B 模型
- **vs Llama-Guard**：Llama-Guard 作为外部过滤器对 SLM 非常有效，但引入了大模型开销——需要轻量化安全过滤器
- 启发：SLM 部署前必须进行安全评估，不能假设小模型就安全

## 评分
- 新颖性: ⭐⭐⭐⭐ 首个系统的 SLM 安全评估，填补重要研究空白
- 实验充分度: ⭐⭐⭐⭐⭐ 13 模型 × 5 攻击 × 5 数据集 × 3 防御，极其全面
- 写作质量: ⭐⭐⭐⭐ 结构清晰，"冰山"比喻生动
- 价值: ⭐⭐⭐⭐ 对 SLM 安全部署有直接警示意义

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] AGD: Adversarial Game Defense Against Jailbreak Attacks in Large Language Models](agd_adversarial_game_defense_against_jailbreak_attacks_in_large_language_models.md)
- [\[ACL 2025\] Beyond Surface-Level Patterns: An Essence-Driven Defense Framework Against Jailbreak Attacks in LLMs](beyond_surface-level_patterns_an_essence-driven_defense_framework_against_jailbr.md)
- [\[ACL 2025\] JailbreakRadar: Comprehensive Assessment of Jailbreak Attacks Against LLMs](jailbreakradar_comprehensive_assessment_jailbreak_attacks.md)
- [\[ACL 2025\] HiddenDetect: Detecting Jailbreak Attacks against Large Vision-Language Models via Monitoring Hidden States](hiddendetect_detecting_jailbreak_attacks_against_multimodal_large_language_model.md)
- [\[ACL 2025\] Breaking the Ceiling: Exploring the Potential of Jailbreak Attacks through Expanding Strategy Space](breaking_the_ceiling_exploring_the_potential_of_jailbreak_attacks_through_expand.md)

</div>

<!-- RELATED:END -->
