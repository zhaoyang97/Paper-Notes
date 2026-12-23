---
title: >-
  [论文解读] ACORD: An Expert-Annotated Retrieval Dataset for Legal Contract Clause Retrieval
description: >-
  [ACL 2025][Contract Clause Retrieval] 构建首个面向合同起草的专家标注条款检索基准ACORD（114查询、126K+对、1-5星评分），评估20种检索方法发现BM25+GPT-4o pointwise重排序最优（NDCG@5=76.9%），但高质量条款精度极低（5星precision@5仅17.2%），揭示模型距真实律师需求的巨大差距。
tags:
  - "ACL 2025"
  - "Contract Clause Retrieval"
  - "Legal NLP"
  - "Expert Annotation"
  - "Information Retrieval"
  - "RAG"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ACL2025/others/acord_an_expert-annotated_retrieval_dataset_for_legal_contract_drafting/)  
📖 在 [papernotes.org](https://papernotes.org/ACL2025/others/acord_an_expert-annotated_retrieval_dataset_for_legal_contract_drafting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ACORD: An Expert-Annotated Retrieval Dataset for Legal Contract Clause Retrieval

**会议**: ACL 2025  
**arXiv**: [2501.06582](https://arxiv.org/abs/2501.06582)  
**代码**: [GitHub](https://github.com/wang-steven-h/ACORD)  
**领域**: 其他  
**关键词**: Contract Clause Retrieval, Legal NLP, Expert Annotation, Information Retrieval, RAG  
**网页版**: [https://papernotes.org/ACL2025/others/acord_an_expert-annotated_retrieval_dataset_for_legal_contract_drafting/](https://papernotes.org/ACL2025/others/acord_an_expert-annotated_retrieval_dataset_for_legal_contract_drafting/)  

## 一句话总结

构建首个面向合同起草的专家标注条款检索基准ACORD（114查询、126K+对、1-5星评分），评估20种检索方法发现BM25+GPT-4o pointwise重排序最优（NDCG@5=76.9%），但高质量条款精度极低（5星precision@5仅17.2%），揭示模型距真实律师需求的巨大差距。

## 研究背景与动机

**领域现状**：合同是现代商业的基础——43%公司法务花费过半时间在起草/编辑/谈判合同上。律师几乎从不从零起草合同，而是检索和改编先例条款（precedent clauses）。条款检索是合同起草的核心任务。

**现有痛点**：(1) LLM直接起草合同质量不可靠——论文Table 1清晰展示律师标注的LLM起草缺陷：条款间冲突（"Notwithstanding"使例外条款无效化了限制条款）、非标准语言（"Application of Limitations"在商业合同中罕见）、缺少关键概念（"paid"而非"paid and payable"）。(2) 条款检索面临独特挑战：多层结构（章节/子章节/段落/例外/交叉引用，可跨数页）、语义复杂性（相关性判断高度主观，标注者间21%不一致率）、专业壁垒高。(3) 缺乏领域基准——现有法律NLP数据集多为QA/分类格式（如CUAD、LegalBench），无专门的合同条款检索基准。

**核心矛盾**：RAG（检索增强生成）是解决LLM合同起草不可靠问题的关键路径，但RAG的前提是高质量检索——而目前缺乏评估合同条款检索质量的基准数据集。

**本文目标** 构建首个面向合同起草的专家标注条款检索基准，填补法律IR评估的空白。

**切入角度**：与律师深度合作，用真实的合同起草工作流定义检索任务——查询由资深律师编写、条款从SEC EDGAR公开合同中提取、相关性由律师团队评分。

**核心 idea**：通过构建高质量专家标注基准ACORD，为合同条款检索这一律师核心工作提供系统性评估工具。

## 方法详解

### 整体框架

ACORD构建流程包括四个阶段：(1) 律师编写114个检索查询，覆盖9大条款类别；(2) 从SEC EDGAR合同+财富500强ToS中提取条款语料库；(3) 标注员检索相关条款并三人评分（两位律师+一位标注员），不一致时由3-6人律师委员会审核；(4) 用CUAD数据集补充1星不相关条款消除假阴性。评估覆盖BM25、bi-encoder、cross-encoder和LLM重排序等20种方法。

### 关键设计

1. **查询设计与条款分类体系**:

    - 功能：确保基准覆盖合同起草中最常见、最复杂的条款类型
    - 核心思路：114个查询由资深律师编写，覆盖9大类——责任限制（Limitation of Liability）、赔偿（Indemnification）、肯定性契约（Affirmative Covenants）、限制性契约（Restrictive Covenants）、终止条款（Term & Termination）、适用法律（Governing Law）、控制权变更（Change of Control）、知识产权（IP）、最惠国条款（MFN）。每个查询对应一个具体的起草场景，如"liability cap is based on purchase price"
    - 设计动机：聚焦"复杂且需要重度谈判的条款"而非简单的模板条款，因为这些才是律师最需要检索先例的场景

2. **多层质量控制的标注流程**:

    - 功能：确保126K+查询-条款对的标注质量和一致性
    - 核心思路：五步标注流程——(1) 提取：标注员从合同语料库中提取各类条款；(2) 检索：为每个查询找10个相关条款（3-5星）+20个不相关（2星）；(3) 评分：三人独立评分（1-5星），使用4页详细评分标准；(4) 调和：评分差>2星或相关性不一致时，3-6人律师委员会审核调和；(5) 扩展：用CUAD补充1星条款消除假阴性。估计标注成本按律师时薪$550+非律师$150计算超过100万美元
    - 设计动机：法律条款相关性判断本质高度主观（21%不一致率），多层质控最大程度保证数据质量

3. **任务特定评估指标设计**:

    - 功能：提供比NDCG更能反映律师实际需求的评估指标
    - 核心思路：除标准NDCG@5/10外，引入归一化的x星precision@5——5-star precision@5衡量top5结果中最高质量条款的占比（因为多数查询的5星条款<5个，需归一化到0-1）。论文指出NDCG过于宽容——NDCG@5=76.9%看似可用，但5-star precision@5仅17.2%，即top5中几乎没有最高质量条款
    - 设计动机：在合同起草场景中，律师需要的不是"大致相关"的3星条款，而是"可直接采用"的4-5星条款——衡量这一点需要更精细的指标

## 实验关键数据

### 主实验：检索方法对比

| 检索器 | 重排序器 | NDCG@5 | NDCG@10 | 3星prec@5 | 4星prec@5 | 5星prec@5 |
|--------|---------|--------|---------|----------|----------|----------|
| OpenAI Embed (large) | 无 | 62.1% | 64.1% | 58.6% | 38.9% | 11.0% |
| BM25 | 无 | 52.5% | 54.0% | 50.9% | 38.9% | 9.0% |
| BM25 | MiniLM Cross-Encoder | 59.3% | 60.9% | 60.0% | 43.5% | 6.2% |
| BM25 | GPT-4o | **76.9%** | **79.7%** | **81.1%** | **60.0%** | **17.2%** |
| BM25 | GPT-4o-mini | 75.2% | 78.2% | 78.6% | 58.2% | 18.6% |
| BM25 | Llama-3B | 62.6% | 65.3% | 63.9% | 48.1% | 9.7% |
| BM25 | Llama-1B | 13.8% | 14.4% | 13.0% | 10.5% | 4.1% |

### 消融分析：模型大小与重排序策略

| 分析维度 | 发现 | 影响 |
|---------|------|------|
| 模型规模 | Llama 1B→3B: 大多数指标提升40%+ | 小模型完全无法胜任法律检索 |
| 微调效果 | MiniLM微调后NDCG@5提升2.0%，5星precision提升5.1% | 领域微调有效但提升有限 |
| Pointwise vs Pairwise | Pointwise在除Llama-1B外所有方法上优于Pairwise | 与现有文献结论相反的发现 |
| 查询长度 | 长查询（含更多上下文）显著优于短查询 | 法律术语需上下文解释 |

### 关键发现

- **NDCG是误导性指标**：NDCG@5=76.9%看似良好，但4-star precision@5仅60%，5-star precision@5仅17.2%——40%的查询4星精度低于50%。在合同起草中，3星条款可能导致合同质量问题
- **模型理解法律术语能力强但排序能力弱**：对"change of control"能返回"ownership changes"和"sale of substantially all assets"等语义等价概念，但无法将最优质条款排到最前
- **法律术语无上下文时检索失败**："as-is clause"的NDCG@5为0，但加上解释后显著提升
- **Pointwise优于Pairwise与现有文献相反**：可能因法律条款的绝对质量判断比相对比较更适合pointwise方式

## 亮点与洞察

- **LLM起草缺陷的律师标注极具说服力**：Table 1不是学术化的定量指标，而是律师逐字标注的实际问题（条款冲突、非标准语言、缺少关键概念），直观展示为什么"先检索再起草"比"直接生成"更可靠
- **标注成本>$1M的投入保证了数据质量**：在AI fast-and-cheap的时代，这种"慢工出细活"的基准构建方式为高stakes领域的AI评估树立了标杆
- **5星precision@5这一指标的设计是核心创新**：暴露了NDCG掩盖的真实差距——模型能找到"大致相关"的条款但找不到"可直接使用"的高质量条款

## 局限与展望

- **仅覆盖英语合同**：其他法律体系/语言（如大陆法系的德国、法国合同）未涉及
- **条款已从合同中预提取**：简化了真实场景——实际中模型需先从整份合同中提取相关条款，再排序
- **9类条款覆盖有限**：未包含陈述与保证（Representations & Warranties）、付款条款等常见类型
- **SEC EDGAR公开合同可能不代表企业私有合同库**：尽管条款类型标准化，但谈判深度和复杂度可能不同
- **21%标注不一致率**：法律相关性固有主观性，但这也意味着模型的"错误"部分可能是标注者未达成共识的边界case

## 相关工作与启发

- **vs CUAD (Hendrycks et al., 2021)**：CUAD是大规模专家标注合同数据集（2000+条款、41类），但设计用于条款分类和提取（NER式任务），不含检索排序评估；ACORD填补了检索维度的空白
- **vs BEIR (Thakur et al., 2021)**：BEIR是通用IR基准，覆盖多领域；ACORD为法律合同提供了专业化基准，task定义和评估指标都针对律师需求定制
- **vs BigLaw Bench (Harvey AI, 2024)**：BigLaw覆盖多种法律任务但标注量级小得多；ACORD专注条款检索但深度远超BigLaw

## 评分

- 新颖性: ⭐⭐⭐⭐ 首个合同条款检索专家标注基准，填补了重要的法律IR空白
- 实验充分度: ⭐⭐⭐⭐ 20种方法全面对比，引入任务特定指标，分析深入
- 写作质量: ⭐⭐⭐⭐⭐ LLM vs 律师的对比展示设计精巧，动机论证令人信服
- 价值: ⭐⭐⭐⭐ 对法律AI从业者有直接实用价值，开源数据集可推动领域发展

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2025\] Towards Text-Image Interleaved Retrieval](towards_text-image_interleaved_retrieval.md)
- [\[ACL 2025\] Adaptive Retrieval without Self-Knowledge? Bringing Uncertainty Back Home](adaptive_retrieval_without_self-knowledge_bringing_uncertainty_back_home.md)
- [\[ACL 2025\] MIR: Methodology Inspiration Retrieval for Scientific Research Problems](mir_methodology_inspiration_retrieval_for_scientific_research_problems.md)
- [\[ACL 2025\] Hard Negative Mining for Domain-Specific Retrieval in Enterprise Systems](hard_negative_mining_for_domain-specific_retrieval_in_enterprise_systems.md)
- [\[ACL 2025\] Improve Rule Retrieval and Reasoning with Self-Induction and Relevance ReEstimate](improve_rule_retrieval_and_reasoning_with_self-induction_and_relevance_reestimat.md)

</div>

<!-- RELATED:END -->
