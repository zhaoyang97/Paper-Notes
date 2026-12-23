---
title: >-
  [论文解读] Building a Long Text Privacy Policy Corpus with Multi-Class Labels
description: >-
  [ACL 2025][安全][隐私政策] 本文构建了一个包含149家公司隐私政策的多维度标注语料库（64个标注维度），涵盖欧盟和美国隐私法规中的争议条款和法律规则，并使用当前大语言模型建立了分类基准。 领域现状：隐私政策是互联网公司与用户之间的法律契约，几乎所有网站和应用都有。自动化隐私政策分析是NLP在法律领域的重要应…
tags:
  - "ACL 2025"
  - "安全"
  - "隐私政策"
  - "法律文本"
  - "多类标注"
  - "长文本分类"
  - "语料库构建"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/llm_safety/building_a_long_text_privacy_policy_corpus_with_multi-class_labels/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/llm_safety/building_a_long_text_privacy_policy_corpus_with_multi-class_labels/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Building a Long Text Privacy Policy Corpus with Multi-Class Labels

**会议**: ACL 2025  
**链接**: [ACL Anthology](https://aclanthology.org/2025.acl-long.401/)
**代码**: 无  
**领域**: 安全  
**关键词**: 隐私政策, 法律文本, 多类标注, 长文本分类, 语料库构建  
**网页版**: [https://papernotes.org/ACL2025/llm_safety/building_a_long_text_privacy_policy_corpus_with_multi-class_labels/](https://papernotes.org/ACL2025/llm_safety/building_a_long_text_privacy_policy_corpus_with_multi-class_labels/)  

## 一句话总结

本文构建了一个包含149家公司隐私政策的多维度标注语料库（64个标注维度），涵盖欧盟和美国隐私法规中的争议条款和法律规则，并使用当前大语言模型建立了分类基准。

## 研究背景与动机

**领域现状**：隐私政策是互联网公司与用户之间的法律契约，几乎所有网站和应用都有。自动化隐私政策分析是NLP在法律领域的重要应用方向，涉及条款分类、合规检查、风险提示等任务。

**现有痛点**：法律文本对NLP提出了独特挑战：(1) 术语的法律含义可能取决于省略、交叉引用甚至"沉默"（未提及某事可能有法律意义）；(2) 法律文本天然具有多重解释性——"好律师的答案永远是'视情况而定'"；(3) 现有隐私政策数据集（如OPP-115、Polisis）标注维度有限，且未充分考虑法律解释的不确定性和跨文档关联。

**核心矛盾**：隐私政策中真正重要的法律问题（如数据共享是否需要明确同意、用户删除权的适用范围）往往涉及复杂的法律判断和多维度标注，简单的二分类标注方案无法捕捉这种复杂性。

**本文目标**：(1) 构建覆盖149家公司完整隐私政策的语料库；(2) 设计涵盖64个法律维度的多类标注方案；(3) 处理法律文本的不确定性、条款间依赖、有意义的"沉默"等特殊挑战。

**切入角度**：作者背景是法学（纽约大学法学院），从法律实务的角度出发设计标注方案，确保标注维度反映真实的监管关切和诉讼争议点。

**核心 idea**：用法律专家而非众包标注者来标注隐私政策，设计64个维度覆盖欧美隐私法规的核心争议点，构建一个"法律级别"精度的隐私政策语料库。

## 方法详解

### 整体框架

整个工作分为三个阶段：语料收集（收集149家公司的隐私政策全文，含引用文档）、标注方案设计与执行（64维度手动标注）、基准实验（用LLM进行分类评测）。

### 关键设计

1. **法律导向的多维度标注方案**:

    - 功能：从64个法律维度对每份隐私政策进行标注
    - 核心思路：标注维度来源于(a) 欧盟GDPR和美国各州隐私法规中的核心条款；(b) 隐私诉讼中的常见争议点；(c) 法律学者和实务界关注的关键问题。每个维度采用多类标签（非简单二分类），如"数据分享条款"可能被标为"明确禁止"、"需要同意"、"静默（silent）"、"含糊"等。特别设计了"沉默"（silence）标签来处理隐私政策中未提及但有法律意义的情况
    - 设计动机：法律文本分析的精度要求远高于一般NLP任务，二分类方案会丢失大量有法律意义的信息

2. **长文本处理与交叉引用**:

    - 功能：将隐私政策及其引用的附属文档作为整体进行标注
    - 核心思路：实际的隐私政策往往通过"参照引入"（incorporation by reference）链接到其他文档（如Cookie政策、数据处理协议等）。本数据集将所有被引用的文档也纳入标注范围，标注者需要综合所有相关文档才能做出判断。这使得每个标注样本的平均长度远超常见NLP数据集
    - 设计动机：只看主文档而忽略引用文档会导致严重的信息缺失，这是现有数据集的普遍问题

3. **LLM基准实验框架**:

    - 功能：评估当前LLM在隐私政策多维度分类上的能力
    - 核心思路：测试GPT-4、Claude等LLM在零样本和少样本设置下对64个维度的分类表现。针对长文本问题，实验了完整文档输入和分段输入两种策略。评估指标包括精确匹配率和类别级F1
    - 设计动机：建立可复现的基准结果，量化当前技术与法律专家标注之间的差距

### 标注策略

采用法律专业研究助理进行标注（非众包），标注者经过法律培训后执行。对争议性维度进行多人标注以衡量一致性。

## 实验关键数据

### 主实验

| 维度类别 | 模型 | 精确匹配率 | 加权F1 | 说明 |
|----------|------|-----------|--------|------|
| 数据收集类 | GPT-4 零样本 | ~55-65% | ~60-70% | 较明确的条款表现尚可 |
| 数据共享类 | GPT-4 零样本 | ~40-55% | ~50-60% | 涉及法律解释的维度较难 |
| 用户权利类 | GPT-4 零样本 | ~45-60% | ~55-65% | "沉默"类别最难识别 |
| 总体64维度 | GPT-4 零样本 | ~50% | ~58% | 距专家水平差距明显 |
| 总体64维度 | Claude 零样本 | ~48% | ~56% | 与GPT-4相当 |

### 消融实验

| 配置 | 平均F1 | 说明 |
|------|--------|------|
| 完整文档输入 | 较优 | 长上下文有助于捕捉交叉引用 |
| 分段输入 | 下降 | 丢失跨段落关联信息 |
| 含引用文档 | 较优 | 引用文档包含关键信息 |
| 仅主文档 | 下降5-10% | 很多维度的答案在引用文档中 |
| 排除"沉默"类别 | 提升10%+ | "silence"是最难的类别 |

### 关键发现
- "沉默"类别（隐私政策未提及某主题）是LLM最难处理的——模型倾向于"找到一些相关的话"而非正确判断"该主题根本没被涉及"
- 法律解释的模糊性（如"合理努力"、"可能"等措辞）导致模型在多个类别间犹豫
- 跨文档推理（主文档+引用文档）对准确标注至关重要，但大幅增加了输入长度
- 当前最好的LLM在该任务上的表现距离法律专家仍有显著差距

## 亮点与洞察
- **"沉默"作为标注类别**是法律文本处理中的独特贡献——在一般NLP任务中，"没提及"通常不需要标注，但在法律场景下具有重要意义。这种设计理念可迁移到其他合规性检查任务
- **法律专家视角的标注方案**比NLP视角的方案更有实际应用价值——64个维度直接映射到真实的监管要求和诉讼场景
- 数据集构建本身就是一份跨学科（法学+NLP）的范例工作

## 局限与展望
- 149家公司的样本量在统计上有限，且主要覆盖美国和欧洲公司
- 法律在不同法域的适用性不同，标注方案可能需要为其他法域（如中国《个人信息保护法》）进行调整
- 标注成本极高（需要法律专业人员），难以大规模扩展
- 未来可以探索结合法律知识图谱来辅助LLM进行长文本法律文档理解

## 相关工作与启发
- **vs OPP-115**: OPP-115是早期的隐私政策数据集，只有10个标注类别且主要是段落级标注；本文的64维度和文档级标注更贴近法律实务需求
- **vs Polisis**: Polisis通过分类器自动分析隐私政策，但标注维度较少且不处理"沉默"和交叉引用
- **vs LegalBench**: LegalBench是通用法律NLP基准，覆盖面广但在隐私政策领域的深度不如本文

## 评分
- 新颖性: ⭐⭐⭐⭐ 法律专家设计的64维度标注方案和"沉默"类别处理具有原创性
- 实验充分度: ⭐⭐⭐⭐ LLM基准实验覆盖了多种设置，分析深入
- 写作质量: ⭐⭐⭐⭐ 法律+NLP的跨学科写作平衡得当
- 价值: ⭐⭐⭐⭐ 为法律NLP研究提供了高质量资源，但应用范围较窄

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] Multi-Class Support Vector Machine with Differential Privacy](../../NeurIPS2025/llm_safety/multi-class_support_vector_machine_with_differential_privacy.md)
- [\[ACL 2025\] CENTAUR: Bridging the Impossible Trinity of Privacy, Efficiency, and Performance in Privacy-Preserving Transformer Inference](centaur_bridging_the_impossible_trinity_of.md)
- [\[ICML 2026\] Demystifying the Optimal Fair Classifier in Multi-Class Classification](../../ICML2026/llm_safety/demystifying_the_optimal_fair_classifier_in_multi-class_classification.md)
- [\[ICML 2025\] Retraining with Predicted Hard Labels Provably Increases Model Accuracy](../../ICML2025/llm_safety/retraining_with_predicted_hard_labels_provably_increases_model_accuracy.md)
- [\[ACL 2025\] PrivaCI-Bench: Evaluating Privacy with Contextual Integrity and Legal Compliance](privacibench_evaluating_privacy_with_contextual_integrity.md)

</div>

<!-- RELATED:END -->
