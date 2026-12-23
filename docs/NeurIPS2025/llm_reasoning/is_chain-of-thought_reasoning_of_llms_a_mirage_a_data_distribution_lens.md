---
title: >-
  [论文解读] Is Chain-of-Thought Reasoning of LLMs a Mirage? A Data Distribution Lens
description: >-
  [NeurIPS 2025][LLM推理][Chain-of-Thought] 通过构建完全可控的抽象环境DataAlchemy，本文揭示CoT推理是一种幻觉——其有效性完全由训练数据分布主导，在分布外场景表现极其脆弱。 1. CoT提示技术在推理任务上表现出众，但近期研究发现其失败案例普遍存在，引发对CoT本质的根本性质疑…
tags:
  - "NeurIPS 2025"
  - "LLM推理"
  - "Chain-of-Thought"
  - "数据分布"
  - "分布漂移"
  - "DataAlchemy"
  - "推理能力"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_reasoning/is_chain-of-thought_reasoning_of_llms_a_mirage_a_data_distribution_lens/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_reasoning/is_chain-of-thought_reasoning_of_llms_a_mirage_a_data_distribution_lens/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Is Chain-of-Thought Reasoning of LLMs a Mirage? A Data Distribution Lens

**会议**: NeurIPS 2025  
**arXiv**: [2508.01191](https://arxiv.org/abs/2508.01191)  
**代码**: [GitHub](https://github.com/ChengshuaiZhao0/DataAlchemy)  
**领域**: LLM推理  
**关键词**: Chain-of-Thought, 数据分布, 分布漂移, DataAlchemy, 推理能力  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_reasoning/is_chain-of-thought_reasoning_of_llms_a_mirage_a_data_distribution_lens/](https://papernotes.org/NeurIPS2025/llm_reasoning/is_chain-of-thought_reasoning_of_llms_a_mirage_a_data_distribution_lens/)  

## 一句话总结
通过构建完全可控的抽象环境DataAlchemy，本文揭示CoT推理是一种幻觉——其有效性完全由训练数据分布主导，在分布外场景表现极其脆弱。

## 研究背景与动机
1. CoT提示技术在推理任务上表现出众，但近期研究发现其失败案例普遍存在，引发对CoT本质的根本性质疑
2. 现有评估方法存在三大缺陷：(i)评估场景局限，(ii)数据混杂无法隔离因素，(iii)数据泄露问题
3. 缺乏系统化框架理解"何时"和"为何"CoT推理成功或失败，这是当前急需解决的问题
4. 本文提出数据分布透镜假说：CoT推理反映从训练数据学到的结构化归纳偏差，其有效性由训练分布与测试分布的discrepancy决定

## 方法详解

### 整体框架
作者引入**DataAlchemy**——一个完全可控的抽象环境，将NLP任务抽象为三层：
- **原子(Atoms)**：字母表$\mathcal{A}=\{A,B,C,...,Z\}$代表符号空间
- **元素(Elements)**：有序原子序列$\mathbf{e}=(a_0,a_1,...,a_{l-1})$，长度$l$可变
- **转换(Transformations)**：操作$F:\mathbf{e}\rightarrow\hat{\mathbf{e}}$，包括ROT(字母循环移位)和CPS(位置循环移位)

### 关键设计
1. **分布discrepancy量化**：采用总变差距离$\Delta(\mathcal{D}_{train},\mathcal{D}_{test}):=TV(\mathcal{D}_{train},\mathcal{D}_{test})$，通过广义泛化界证明测试风险与分布discrepancy线性相关

2. **三维分布分析框架**：
    $\Delta(\mathcal{D}_{train},\mathcal{D}_{test})=\Phi(\Delta_{task},\Delta_{length},\Delta_{format})$
    - 任务维度：组合方式、参与转换
    - 长度维度：文本长度、推理步数
    - 格式维度：扰动(插入/删除/修改)

3. **组合转换**：支持多步推理，自然生成CoT中间步骤：
    $f_S(\mathbf{e}): \underbrace{\mathbf{e}\xrightarrow{f_1}\mathbf{e}^{(1)}\xrightarrow{f_2}...\xrightarrow{f_k}}_{\text{推理轨迹}}\hat{\mathbf{e}}$

## 实验关键数据

### 主实验：任务泛化(转换泛化)

| 场景 | 精确匹配(%) | 编辑距离 | BLEU得分 |
|:---:|:---:|:---:|:---:|
| 分布内(ID) | 100.00 | 0 | 1.0 |
| 组合(CMP) | 0.01 | 0.1326 | 0.6867 |
| 部分OOD(POOD) | 0.00 | 0.1671 | 0.4538 |
| 完全OOD | 0.00 | 0.2997 | 0.2947 |

### 细粒度分析(基于精确匹配)

| 转换对 | 推理正确 | 答案正确 | 完整链 |
|:---:|:---:|:---:|:---:|
| $\{f_1∘f_1,f_1∘f_2,f_2∘f_1\}→f_2∘f_2$ | 100.00% | 0.01% | 0.01% |
| $f_1∘f_2→f_2∘f_1$ | 0.00% | 100.00% | 0.00% |

### 关键发现
1. **分布内完美，分布外崩溃**：分布内准确率100%，任何分布偏移即导致准确率跌至0-1%
2. **推理-答案不一致**：模型生成逻辑上正确的推理路径但得出错误答案(或反之)，证明pattern matching本质
3. **数据补充快速缓解**：仅需0.015%的无标签分布外数据即可使模型快速泛化到新转换

## 亮点与洞察
1. **核心洞察**：证明了CoT可能是一种"优雅的幻觉"——利用训练数据中学到的模式，而非真正的推理能力
2. **方法创新**：DataAlchemy框架突破了三大评估瓶颈，实现真正的可控实验
3. **普适性验证**：跨越62K到14B模型、不同架构(GPT/LLaMA)重复验证，内部效度强
4. **外部效度确认**：在LLaMA3和Qwen3等SOTA模型上验证，结论具有泛化力

## 局限性
1. 合成环境(符号转换)与自然语言的语义复杂性仍有差距，真实语言的混淆程度可能不同
2. 无法准确量化商业模型的训练分布与测试分布discrepancy(数据不透明)
3. 仅覆盖三个维度推理任务，跨语言/多模态/文化背景等其他分布偏移未探索

## 相关工作
- CoT提示技术(Wei et al., 2022)与其扩展(零样本CoT、树搜索、符号推理)
- 对LLM推理幻觉的质疑(扰动鲁棒性、表面形式优先、步长问题)
- OOD泛化研究(位置编码、监督信号粒度、潜在结构共享)

## 评分
⭐⭐⭐⭐⭐

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] The Illusion of Thinking: Understanding the Strengths and Limitations of Reasoning Models via the Lens of Problem Complexity](the_illusion_of_thinking_understanding_the_strengths_and_limitations_of_reasonin.md)
- [\[NeurIPS 2025\] Latent Chain-of-Thought for Visual Reasoning](latent_chain-of-thought_for_visual_reasoning.md)
- [\[NeurIPS 2025\] ReasonFlux-PRM: Trajectory-Aware PRMs for Long Chain-of-Thought Reasoning in LLMs](reasonfluxprm_trajectoryaware_prms_for_long_chainofthought_r.md)
- [\[NeurIPS 2025\] Mind the Gap: Bridging Thought Leap for Improved Chain-of-Thought Tuning](mind_the_gap_bridging_thought_leap_for_improved_chain-of-thought_tuning.md)
- [\[NeurIPS 2025\] SafePath: Preventing Harmful Reasoning in Chain-of-Thought via Early Alignment](safepath_preventing_harmful_reasoning_in_chain-of-thought_via_early_alignment.md)

</div>

<!-- RELATED:END -->
