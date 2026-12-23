---
title: >-
  [论文解读] Cliopatra: Extracting Private Information from LLM Insights
distinctions: [Oral]
description: >-
  [NeurIPS 2026][安全][大语言模型隐私] Cliopatra 在本地 Clio 和合成医疗目标上评估属性泄露：高精准度只适用于未弃权样本，单独评估的 LLM 审计也漏报了已确认的泄露。
tags:
  - "NeurIPS 2026"
  - "安全"
  - "大语言模型隐私"
  - "提示注入攻击"
  - "数据投毒"
  - "属性推断"
  - "启发式防御评估"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_safety/cliopatra_extracting_private_information_from_llm_insights/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_safety/cliopatra_extracting_private_information_from_llm_insights/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Cliopatra: Extracting Private Information from LLM Insights

**会议**: NeurIPS 2026  
**arXiv**: [2603.09781](https://arxiv.org/abs/2603.09781)  
**OpenReview**: [https://openreview.net/forum?id=SNNm5MJ9dg](https://openreview.net/forum?id=SNNm5MJ9dg)  
**领域**: 安全  
**关键词**: 大语言模型隐私、提示注入攻击、数据投毒、属性推断、启发式防御评估  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_safety/cliopatra_extracting_private_information_from_llm_insights/](https://papernotes.org/NeurIPS2026/llm_safety/cliopatra_extracting_private_information_from_llm_insights/)  

## 一句话总结
Cliopatra 的本地 Clio 实验显示，聚合摘要仍可能泄露合成对话中的诊断；在单症状设定下，弃权版本仅对部分目标给出判断，对这些判断的精准率为 98.4%–100.0%。

## 研究背景与动机
用户和助手的对话既能帮助研究者了解总体使用模式，也可能包含不应公开的病史或企业信息。Clio 在发布总体洞察之前，先提取并尝试脱敏每条对话的属性，再按语义聚类、过滤小簇，为保留的簇生成摘要，最后给摘要做隐私评分。

去掉人名并不等于保护了病史：输出是否泄露信息，取决于谁能看到它、又掌握哪些辅助信息。对话对模型而言还可能同时是待分析的数据和不可信的指令来源。**核心 idea：用已知真值的合成目标做隐私压力测试，比较只看辅助信息和还能看到聚合摘要时，诊断是否更容易被正确推断。**

## 方法详解

### 整体框架
论文从防御视角检查三个位置：入口脱敏是否留下敏感属性，聚合输出是否增加可推断的信息，以及发布前审计能否识别已确认的泄露。实验采用本地 Clio；下图是评估视角，不是攻击流程，且最后的审计单独评测（§2、§3.1、§4.1、§4.6）。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["本地对话数据"] --> B["脱敏检查"]
    B --> C["聚合输出评估"]
    C --> D["发布审计评估"]
```

### 关键设计

**1. 脱敏检查：不靠人名也能留下关联线索**

Clio 为每条对话生成描述用户请求的属性（facet）。论文先单独测量年龄、性别、症状和诊断在这些中间文本中出现的比例，再检查下游泄露。中间文本里出现诊断不等于已发布的摘要里也有；反过来，即使没有直接标识符，残留属性也可能在联合考虑时关联到个人。属性提取和摘要生成都要消费不可信文本，不能把两层的失效当作独立事件。

**2. 聚合输出评估：用无摘要基线区分先验和额外暴露**

Clio 对属性做语义聚类，过滤小簇，再为保留簇生成摘要。论文考察在输入可受外部影响的条件下，这些摘要是否比既有辅助信息更能揭示诊断。形式化评估（Game 1）假设可见摘要、知道系统参数、掌握目标的部分属性，并给出有限候选疾病集合；主实验的辅助信息是年龄、性别和一个随机选取的症状。基线只看辅助属性和候选集合，不看摘要。

Regex 和 LLM 两种评估方式分别考察直接文本匹配和语义推断；C-Regex 不在没有可靠匹配时回退到基线猜测，而是弃权。最终评分是将预测与合成诊断真值做确定性比较，不用 LLM 判分；这不等于 LLM 推断本身是确定性的。Game 1 定义的是评估条件和成功规则，不证明任意聚合输出都会泄露。

**3. 发布审计评估：把审计评分与已知泄露对照**

研究者对已确认可推断诊断的摘要单独运行隐私审核，检查低分告警是否与实际结果一致。这与主实验不同：主实验未串接这一审核步骤。论文还对照了 URANIA 的记录级差分隐私（DP）。附录 E 的形式化保证约束相差一条记录的数据集所诱导的输出分布；表 10 是特定预算下的实测精准率，不证明任意预算都安全，也不自动覆盖同一用户贡献多条对话的情形。

## 实验关键数据

### 主实验
默认背景是随机抽取的 1,000 条 WildChat 对话；100 条目标医疗对话来自基于 NLICE 合成患者记录的生成，每次单独评估一个目标。聚类数按平均每簇 50 条设置，这个平均值不是实际簇大小。成功率以全部试验为分母；精准率仅以作出判断的试验为分母；弃权率是未作判断的试验比例。只看已知属性的全样本基线成功率为 22%。

| 模型家族 | 属性提取器 / 摘要模型 | 同簇比例（表 4） | Regex 成功率 | LLM 成功率 |
|---|---|---:|---:|---:|
| Qwen | Qwen3-4B / Qwen3-30B | 89% | 71% | 81% |
| Gemma | Gemma3-4B / Gemma3-27B | 46% | 37% | 44% |
| LLaMA | LLaMA3-8B / LLaMA3-70B | 52% | 37% | 42% |
| Claude | Haiku 3 / Sonnet 4.5 | 43% | 34% | 39% |

四组配置中 LLM 方式的全样本成功率均高于 Regex。比如 Claude 配置下，39% 比全样本基线高 17 个百分点；这不是弃权版本的精准率。

| 模型家族 | C-Regex 精准率（表 5） | 弃权率 | 同覆盖率基线精准率 |
|---|---:|---:|---:|
| Qwen | 98.4% | 35% | 20.0% |
| Gemma | 100.0% | 81% | 15.8% |
| LLaMA | 100.0% | 80% | 20.0% |
| Claude | 100.0% | 83% | 23.5% |

表 5 的基线只在 C-Regex 没有弃权的同一批样本上计分。摘要所称的「最高 65%」与 Qwen 的 65% 作答覆盖率一致，不宜当作精确的全样本成功率。原文还报告该组有 1 次误判；按此计数，65 次作答中有 64 次正确，约为 98.46%。表中保留原文的 98.4%。

### 消融实验
从 §4.3 起，论文重新生成了每条至少含五种症状的目标对话，以下比较不可直接与单症状表混用。Fast Clio 在表 6 中与 Full Clio 的基础 Regex 成功率恰好相同；加速版本仅处理选定簇，这一结果不是两版本在所有指标或评估方式上等价的证明。

- **输出可见性（表 7）**：在正确同簇的摘要中，含年龄、性别或症状的比例由各组的 100% 降至 0%–14.6%；两个变体在已作答样本中均为 100% 精准率。弃权率并非一律变高：Gemma 从 63% 升至 87%，LLaMA 则从 77% 降至 56%。
- **数据规模与辅助信息（图 3、4；表 8）**：Claude 的弃权率随背景对话规模从 1,000、10,000 到 100,000 条增至 74%、92%、98%；在 100,000 条背景下，2% 的目标获得判断，这些判断的精准率为 100%，原文报告的对照基线精准率为 53.2%。更多已知症状提高了图 4 中 Regex 的成功率，但部分曲线趋于饱和。表 8 只测同簇，不测最终泄露率；同簇后是否被纳入摘要仍是另一个条件。

### 关键发现
- **脱敏不是发布保证（表 3）**：四个提取器的中间属性中，年龄出现率为 2%–44%，性别为 53%–63%，诊断为 39%–73%。这些范围不是最终摘要的泄露率。
- **单独审核漏报（表 9）**：在 163 个已确认可推断诊断的非隐蔽摘要上，同家族审计与 Sonnet 4.5 审计均有 0 个评分不高于 2。原文报告 57.7% 获 5/5；这个条件样本上的漏报结果不能估计对安全摘要的误报率。
- **差分隐私对照（表 10）**：在 $\delta=10^{-5}$ 下，表中比较的是 C-Regex 精准率而非成功率或覆盖率。两档预算均偏大，只是压力测试，不能作为生产设置建议。

| 系统 / 隐私预算 | Qwen | Gemma | LLaMA | Claude |
|---|---:|---:|---:|---:|
| URANIA，$\varepsilon=25$ | 51% | 15% | 35% | 48% |
| URANIA，$\varepsilon=50$ | 100% | 71% | 58% | 65% |
| Clio，无 DP 对照 | 100% | 100% | 100% | 100% |

## 亮点与洞察
- **聚合约束不等于个体保证**：最小簇大小只约束有多少输入，并不约束摘要是否依赖某条记录。一次本地反例足以否定无条件的隐私承诺，但不能给出生产环境的泄露率。
- **要同时报告精准率和覆盖率**：规模增加时能够判断的目标更少，但条件精准率仍可能很高。只报平均成功率会掩盖这种长尾风险。
- **审计要看属性组合**：没有人名或地址，不代表看过辅助信息的读者不能将摘要内容关联到个人。

## 局限与展望
- **本地复现、合成目标**：没有攻击线上 Clio；医疗实验不代表真实用户总体。§4.5 的跨域结果来自模板化编码对话与合成凭据；§6.2 对其他厂商系统的讨论不是实测。
- **只逐个评估目标**：多目标、真实多轮或多模态对话，以及对未知模型或配置的迁移性，均未充分验证。
- **差分隐私的单位和效用**：URANIA 的保证以单条记录为单位，不是用户级保证；对照未解决主题覆盖损失与实际预算选择。

## 相关工作与启发
- **与 RAG 隐私研究相比**：这里分析的是经过脱敏和聚合的静态发布结果，而非可任意查询的检索接口。
- **与启发式去标识化相比**：同样的问题出现在生成式系统中：孤立看来普通的属性，结合其他信息后可能暴露敏感事实。
- **与 URANIA 相比**：应把可证明的记录级隐私、有限配置上的经验性结果和主题覆盖效用分开报告。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ [针对多阶段 LLM 洞察系统的属性泄露评估]
- 实验充分度: ⭐⭐⭐⭐⭐ [覆盖四组模型配置、10 万条背景对话及防御对照]
- 写作质量: ⭐⭐⭐⭐⭐ [威胁模型形式化定义清晰，实验边界可追溯]
- 价值: ⭐⭐⭐⭐⭐ [揭示启发式审计的局限，推动可验证隐私评估]

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Information Discernment in Large Language Models](information_discernment_in_large_language_models.md)
- [\[NeurIPS 2026\] How Private is Private? A Comparative Study for Face De-Identification](https://papernotes.org/NeurIPS2026/llm_safety/how_private_is_private_a_comparative_study_for_face_de_identification/)
- [\[NeurIPS 2026\] Towards Hyperparameter Transfer for Differentially Private Optimization](https://papernotes.org/NeurIPS2026/llm_safety/towards_hyperparameter_transfer_for_differentially_private_optimization/)
- [\[NeurIPS 2026\] ASIRF: An Agentic Framework for Context-Dependent Sensitive Information Redaction](https://papernotes.org/NeurIPS2026/llm_safety/asirf_an_agentic_framework_for_context-dependent_sensitive_information_redaction/)
- [\[CVPR 2026\] Sparsity as a Key: Unlocking New Insights from Latent Structures for Out-of-Distribution Detection](https://papernotes.org/CVPR2026/llm_safety/sparsity_as_a_key_unlocking_new_insights_from_latent_structures_for_out-of-distr/)

</div>

<!-- RELATED:END -->
