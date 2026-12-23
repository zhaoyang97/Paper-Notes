---
title: >-
  [论文解读] A Survey on Proactive Defense Strategies Against Misinformation in Large Language Models
description: >-
  [ACL 2025][社会计算][主动防御] 提出从被动检测到主动防御的范式转换，构建知识可信度、推理可靠性、输入鲁棒性"三支柱"框架，将 127 种防御技术系统映射到三支柱中，元分析 48 项基准研究表明主动防御相比传统方法提升 42-63%，同时识别了计算开销和跨域泛化的非平凡权衡。 领域现状：LLM 在医疗诊断、法律分…
tags:
  - "ACL 2025"
  - "社会计算"
  - "主动防御"
  - "错误信息"
  - "三支柱框架"
  - "知识编辑"
  - "RAG安全"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/social_computing/a_survey_on_proactive_defense_strategies_against_misinformation_in_large_languag/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/social_computing/a_survey_on_proactive_defense_strategies_against_misinformation_in_large_languag/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Survey on Proactive Defense Strategies Against Misinformation in Large Language Models

**会议**: ACL 2025  
**arXiv**: [2507.05288](https://arxiv.org/abs/2507.05288)  
**代码**: 无  
**领域**: 社会计算  
**关键词**: 主动防御, 错误信息, 三支柱框架, 知识编辑, RAG安全  
**网页版**: [https://papernotes.org/ACL2025/social_computing/a_survey_on_proactive_defense_strategies_against_misinformation_in_large_languag/](https://papernotes.org/ACL2025/social_computing/a_survey_on_proactive_defense_strategies_against_misinformation_in_large_languag/)  

## 一句话总结

提出从被动检测到主动防御的范式转换，构建知识可信度、推理可靠性、输入鲁棒性"三支柱"框架，将 127 种防御技术系统映射到三支柱中，元分析 48 项基准研究表明主动防御相比传统方法提升 42-63%，同时识别了计算开销和跨域泛化的非平凡权衡。

## 研究背景与动机

**领域现状**：LLM 在医疗诊断、法律分析等关键领域的广泛部署带来了前所未有的错误信息风险。不同于人工制造的传统虚假信息，LLM 生成的错误信息具有三个危险的涌现特性：通过连贯推理链形成的自增强可信性、经由 API 自动化的指数级传播速度、以及超出人类审核能力的跨语言污染。

**现有痛点**：传统事后检测方法面临根本性的范式失配——ACL 研究表明其对 LLM 生成错误信息的假阴性率高达 38.7%（Liu 2023），反应式防御存在两个固有缺陷：(1) 高延迟——只能在错误信息产生后才能干预，初始传播无法阻止；(2) 适应性差——难以应对快速演化的对抗攻击。

**核心矛盾**：三个维度的风险正在加速恶化——知识衰减（LLM 对时间敏感事实的季度准确率侵蚀达 22.1%，Bajpai 2024）；幻觉级联（多轮医学 QA 的错误放大达 39.8%，Liu 2023）；对抗利用（基于梯度的越狱攻击对商业防护成功率达 79%，Zou 2023）。

**本文目标** → 将错误信息防御从"事后检测"转变为"事前预防"，建立覆盖知识、推理、输入三个层面的系统性防御框架。

**切入角度**：将主动防御概念化为贯穿知识内化、推理认证和输入净化的连续体，而非模块化安全组件。

**核心 idea**：通过三支柱框架将 LLM 重塑为"自疫苗系统"——每次知识检索、推理步骤和用户交互都内嵌对抗虚假信息的固有防御。

## 方法详解

### 整体框架

提出"三支柱预防性保障"（Three Pillars of Preventative Assurance）框架，将主动防御组织为三个互联支柱，覆盖从训练数据到推理过程到用户交互的完整防线：

- **知识可信度**（Knowledge Credibility）：强化训练和部署数据的事实完整性
- **推理可靠性**（Inference Reliability）：在推理过程中嵌入自修正机制
- **输入鲁棒性**（Input Robustness）：增强模型接口对对抗操纵的抵抗力

127 种技术被系统映射到三支柱中，通过 48 项基准研究的元分析验证各支柱的有效性。

### 关键设计

1. **支柱一：知识可信度——内外知识双层防御**:

    - 功能：从源头强化 LLM 的事实基础，覆盖内部参数化知识和外部检索知识
    - 核心思路：
        - **构建更真实的训练数据**：三种策略——对抗设计（TruthfulQA 通过 817 个对抗问题暴露认知盲点，FRESHQA 整合实时搜索引擎验证应对知识衰减）、结构化知识注入（R-Tuning 将数据划分为确定/不确定子集，通过"I Don't Know"回应减少幻觉 63%）、多阶段验证（Selective Reflection-Tuning 的迭代师-生精炼周期）
        - **知识编辑**：参数高效方法（DeCK 对比编辑 vs 参数化知识 logits，MQuAKE 上信心提升 219%）、局部编辑（ROME 定位"知识神经元"实现 98% 编辑成功率仅修改 <0.1% 权重）、记忆增强架构（SERAC 显式记忆库 + 反事实推理，编辑稳定性高 37%）
        - **RAG 检索增强**：FRESHPROMPT 注入实时搜索结果提升时间敏感准确率 38%；CRAG 引入轻量检索评估器提升噪声检索下可靠性 33%
    - 设计动机：知识是 LLM 的根基——如果训练数据和检索知识本身不可信，后续防御都是空中楼阁

2. **支柱二+三：推理可靠性与输入鲁棒性的纵深防御**:

    - 功能：在推理阶段和输入阶段建立多层安全保障
    - 核心思路：
        - **推理可靠性**三层机制——解码策略（对比解码 Li 2023a 放大专家-业余概率差距减少幻觉 42%、DoLa 对比高低层 logits 提升事实准确性 28%）、事实对齐（SELF-ALIGN 通过迭代响应验证减少幻觉 58%、CoVe 实现 92% 多跳推理验证准确率）、对抗训练（SheepDog 跨风格一致性预测减少假新闻易感性 63%）
        - **输入鲁棒性**双管齐下——提示工程（HiSS 层次化逐步验证比 vanilla CoT 提升 12.7% 准确率、自校准提示优化 Luo 2023 减少 89.3% 生物医学幻觉）、注入防御（Jatmo 实现 173:1 攻击抑制比将成功率从 87% 降至 0.5%、LLM SELF DEFENSE 91.4% 有害内容检测率）
    - 设计动机：三支柱不是独立模块而是纵深防线——每一层失效时下一层可以兜底

### 损失函数 / 训练策略

本文为综述论文。总结的关键训练策略包括：强化学习保持知识编辑的时间一致性（TeCFaP 维持 89.7% 修订一致性）、对比学习用于风格无关的假新闻检测（SheepDog）、DPO 直接偏好优化用于事实对齐（FLAME 减少幻觉 33% 同时保留 98% 指令遵循能力）、以及对抗训练的多阶段课程设计（基于风险分类框架硬化 78% 已识别漏洞）。

## 实验关键数据

### 主实验（三支柱有效性元分析）

| 支柱 | 代表技术 | 关键指标 | 提升幅度 |
|------|---------|---------|---------|
| 知识可信度 | R-Tuning | 幻觉减少 | 63% |
| 知识可信度 | ROME 局部编辑 | 编辑成功率/权重修改 | 98% / <0.1% |
| 知识可信度 | FRESHPROMPT RAG | 时间敏感准确率 | +38% |
| 推理可靠性 | 对比解码 (Li 2023a) | TruthfulQA 幻觉减少 | 42% |
| 推理可靠性 | SELF-ALIGN | 幻觉减少 | 58% |
| 推理可靠性 | SheepDog 对抗训练 | 假新闻易感性降低 | 63% |
| 输入鲁棒性 | Jatmo 注入防御 | 攻击成功率 | 87% → 0.5% |
| 输入鲁棒性 | HiSS 层次验证 | 事实检查准确率 | +12.7% |
| 总体 | 主动防御 vs 传统检测 | 错误信息预防能力 | +42-63% |

### 消融实验（权衡分析）

| 方法类别 | 有效性提升 | 计算开销 | 跨域泛化差距 |
|---------|----------|---------|------------|
| 知识编辑 | 高（98% 编辑成功） | 低 | 68% 矛盾率（编辑对立事实时） |
| RAG 验证 | 中-高（33-38%） | 高（3.2× 延迟） | 31% 对抗证据注入漏洞 |
| 对比解码 | 中（28-42%） | 中（2.3× 延迟） | 38% token 熵非单调时失效 |
| 对抗训练 | 高（63%） | 极高（3.8× 资源） | 19% 领域特定准确率下降 |

### 关键发现

- **主动防御整体优于被动检测 42-63%**：但伴随 1.5-3× 延迟增加和 18-25% 跨域泛化差距等非平凡代价
- **知识编辑存在安全隐患**：BadEdit 攻击可利用知识编辑接口用 15 个中毒样本植入 100% 有效后门
- **逻辑矛盾是知识编辑的阿喀琉斯之踵**：编辑对立事实时矛盾率放大至 68%（Li 2023b）
- **RAG 的受信源问题**：开放检索系统有 31% 漏洞被对抗性证据注入利用
- **78% 的基准缺乏时间有效性指标**：大多数评估未考虑事实的时效性，削弱了可持续性
- **PMI 优化与 ROUGE-L 存在 15% 冲突**：最大化忠实度时生成多样性下降

## 亮点与洞察

- **"自疫苗系统"隐喻**精确捕捉了主动防御的本质——不是外挂安全模块，而是让每个知识检索、推理步骤和用户交互都内嵌防线
- **三支柱不是三个独立组件而是连续体**：知识可信度（数据层）→ 推理可靠性（模型层）→ 输入鲁棒性（接口层），形成纵深防御架构
- **127 种技术的系统映射**极具参考价值——为领域新手提供了完整的技术地图
- **权衡分析**实事求是——明确指出主动防御的 1.5-3× 延迟代价和跨域泛化挑战，而非一味鼓吹优势
- **BadEdit 安全隐患的揭示**非常重要——知识编辑接口本身可能成为新的攻击向量

## 局限与展望

- 范围限于算法防御策略，基本排除了社会技术干预（如人工审核框架）——而后者在实际部署中同样关键
- 缺乏标准化的跨方法基准和评估指标，限制了方法间有效性比较的确定性
- 主动防御的计算开销（1.5-3× 延迟增加）在延迟敏感场景（实时对话、搜索引擎）中可能不可接受
- 对多模态错误信息（如 deepfake 视频配合 LLM 文本）的防御讨论不足
- 未深入讨论多种主动防御策略组合使用时的兼容性和冲突问题

## 相关工作与启发

- Chen & Shu 2024 综述了 LLM 时代的错误信息对抗但未系统化为主动防御框架；Zou 2023 的通用后缀攻击揭示了当前输入净化技术的根本脆弱性
- 本文的三支柱框架可推广到其他 AI 安全领域——如代码生成安全（知识：安全编码规范 → 推理：漏洞检测 → 输入：恶意提示防护）
- **启发**：(1) 主动防御应嵌入模型全生命周期而非事后补丁；(2) 知识编辑的安全审计迫在眉睫——编辑接口可能成为后门攻击新入口；(3) 未来需要三支柱的联合优化而非各自独立改进

## 评分

⭐⭐⭐⭐ 将 LLM 错误信息防御从被动检测重新定义为主动预防的"三支柱"框架很有创见，127 种技术的系统映射和 48 项基准的元分析提供了扎实的参考价值，权衡分析实事求是，但缺乏统一基准的定量对比验证且社会技术维度讨论不足。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] How does Misinformation Affect Large Language Model Behaviors and Preferences?](how_does_misinformation_affect_large_language.md)
- [\[ACL 2025\] BiasGuard: A Reasoning-Enhanced Bias Detection Tool for Large Language Models](biasguard_a_reasoning-enhanced_bias_detection_tool_for_large_language_models.md)
- [\[ACL 2025\] Exploring Gender Bias in Large Language Models: An In-depth Dive into the German Language](exploring_gender_bias_in_large_language_models_an_in-depth_dive_into_the_german_.md)
- [\[ACL 2025\] Explicit vs. Implicit: Investigating Social Bias in Large Language Models through Self-Reflection](explicit_vs_implicit_investigating_social_bias_in_large_language_models_through_.md)
- [\[ACL 2026\] Probing Multimodal Large Language Models on Cognitive Biases in Chinese Short-Video Misinformation](../../ACL2026/social_computing/probing_multimodal_large_language_models_on_cognitive_biases_in_chinese_short-vi.md)

</div>

<!-- RELATED:END -->
