---
title: >-
  [论文解读] Adaptive Kernel Design for Bayesian Optimization Is a Piece of CAKE with LLMs
description: >-
  [NeurIPS 2025][LLM 其他][Bayesian Optimization] 提出 CAKE (Context-Aware Kernel Evolution)，利用 LLM 作为遗传算法的交叉和变异算子，在贝叶斯优化过程中自适应地生成和进化 GP 核函数表达式，结合 BAKER 排序机制平衡模型拟合（BIC）与期望改进（EI），在超参数优化、控制器调参和光子芯片设计等任务上持续超越固定核和自适应核基线。
tags:
  - "NeurIPS 2025"
  - "LLM 其他"
  - "Bayesian Optimization"
  - "Gaussian Process"
  - "Kernel Design"
  - "LLM"
  - "遗传算法"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2025/llm_nlp/adaptive_kernel_design_for_bayesian_optimization_is_a_piece_of_cake_with_llms/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2025/llm_nlp/adaptive_kernel_design_for_bayesian_optimization_is_a_piece_of_cake_with_llms/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Adaptive Kernel Design for Bayesian Optimization Is a Piece of CAKE with LLMs

**会议**: NeurIPS 2025  
**arXiv**: [2509.17998](https://arxiv.org/abs/2509.17998)  
**代码**: [https://github.com/richardcsuwandi/cake](https://github.com/richardcsuwandi/cake)  
**领域**: 贝叶斯优化 / LLM 应用  
**关键词**: Bayesian Optimization, Gaussian Process, Kernel Design, LLM, 遗传算法  
**网页版**: [https://papernotes.org/NeurIPS2025/llm_nlp/adaptive_kernel_design_for_bayesian_optimization_is_a_piece_of_cake_with_llms/](https://papernotes.org/NeurIPS2025/llm_nlp/adaptive_kernel_design_for_bayesian_optimization_is_a_piece_of_cake_with_llms/)  

## 一句话总结
提出 CAKE (Context-Aware Kernel Evolution)，利用 LLM 作为遗传算法的交叉和变异算子，在贝叶斯优化过程中自适应地生成和进化 GP 核函数表达式，结合 BAKER 排序机制平衡模型拟合（BIC）与期望改进（EI），在超参数优化、控制器调参和光子芯片设计等任务上持续超越固定核和自适应核基线。

## 研究背景与动机

**领域现状**：贝叶斯优化 (BO) 依赖高斯过程 (GP) 作为代理模型，核函数的选择决定了探索与利用的平衡。大多数 BO 工具默认使用 SE 或 Matérn-5/2 核。

**现有痛点**：固定核假设可能与目标函数的实际特性不匹配（如周期性、非平稳性），导致收敛缓慢或次优解。现有自适应核方法要么受限于有限的核字典，要么需要复杂的结构搜索。

**核心矛盾**：BO 中评估预算有限（通常几十到几百次），只有极少数据点可用于核选择，传统优化方法无法在少样本设置下有效工作。

**本文目标** 如何在 BO 过程中自适应地构造和进化表达力强的核函数，在少样本条件下快速找到与目标函数匹配的核？

**切入角度**：LLM 天然擅长少样本学习和上下文推理，可以"理解"观测数据中的模式并用核函数文法表达出来。

**核心 idea**：把 LLM 当遗传算法的智能算子，让它根据观测数据提议和进化核函数表达式。

## 方法详解

### 整体框架
维护一个核函数种群 $\mathbb{K}$。每轮 BO 迭代中：(1) 用 LLM 做交叉/变异产生新核；(2) 用 BIC 评估核拟合度；(3) BAKER 综合 BIC 权重和期望改进选核；(4) 用选中的核确定下一个查询点。

### 关键设计

1. **LLM 作为遗传算子**:

    - 功能：将 LLM (GPT-4o-mini) 用作交叉和变异算子，基于观测数据上下文提议新核表达式
    - 核心思路：交叉——从种群中按适应度采样两个父核，提示 LLM 用算子（+, ×）组合生成新核；变异——选最优核，提示 LLM 将其中一个基础核替换为另一个。基础核集 = {SE, PER, LIN, RQ, Matérn-3/2, Matérn-5/2}
    - 设计动机：LLM 的上下文学习能力相当于隐式贝叶斯推断，可以从少量数据点推断出函数的结构特征（周期性、线性趋势等），比随机搜索更高效。且 LLM 会解释推理过程，增强可解释性

2. **BAKER 排序 (BIC-Acquisition Kernel Ranking)**:

    - 功能：综合模型拟合质量和采集函数值选择最佳核
    - 核心思路：每个核的权重 $w_k = \frac{\exp(-\text{BIC}_k)}{\sum_{k'} \exp(-\text{BIC}_{k'})}$，选择 $k^* = \arg\max_{k} w_k \cdot \alpha(\mathbf{x}_{t,k}; \mathcal{D}, k)$，其中 $\alpha$ 为归一化 EI
    - 设计动机：有些核拟合好（BIC 低）但提议的查询点改进不大，BAKER 避免这种陷阱

3. **核文法和种群管理**:

    - 功能：基于广义核文法递归构建核空间，维护 top-$n_p$ 种群
    - 核心思路：$\mathbb{K}_i = \{\mathcal{T}_j(k_1, k_2) | k_1, k_2 \in \mathbb{K}_{i-1}\} \cup \mathbb{K}_{i-1}$，交叉 $n_c=5$ 次，变异概率 $p_m=0.7$，种群大小 $n_p=10$
    - 设计动机：种群进化保持多样性，避免过早收敛到单一核结构

### 损失函数 / 训练策略
- LLM 完全以 in-context 方式使用，无需微调
- GP 超参数通过 MLE 拟合
- BIC 作为核适应度：$\text{BIC} = -2 \log \hat{L} + p \log n$
- EI (Expected Improvement) 作为默认采集函数

## 实验关键数据

### 主实验 (HPOBench: 60 tasks = 12 datasets × 5 ML models)

| 方法 | 平均排名 | 说明 |
|------|---------|------|
| CAKE (本文) | **1st** | 在 60 个任务上平均排名最高 |
| ABO | 2nd | 用 BO 做核选择 |
| CKS | 3rd | 贪心核结构搜索 |
| EGP | 4th | GP 集成 |
| DGP | 5th | 深度 GP |
| Fixed (M5) | ~6th | 固定 Matérn-5/2 核 |

### 消融实验

| 配置 | 效果 | 说明 |
|------|------|------|
| CAKE (full) | 最佳 | 完整方法 |
| w/o BAKER (仅 BIC 选核) | 下降 | BIC 好不等于 EI 高 |
| w/o 变异 | 中等下降 | 变异增加核多样性 |
| w/o LLM (随机交叉/变异) | 显著下降 | LLM 的推理能力是关键 |

### 关键发现
- **CAKE 在优化早期（数据少时）优势最大**：说明 LLM 的少样本推理能力确实在数据稀缺时发挥了关键作用
- **学到的核表达式可解释**：如 "LIN + (PER × SE)" 表示"带线性趋势的局部周期性"，LLM 会用自然语言解释为什么选择这个结构
- **性能差异跨任务显著**：固定核方法在不同任务上表现不一致（M5 在 SVM/RF 好但在 LR/XGB 差），CAKE 统一优势

## 亮点与洞察
- **LLM + 遗传算法的结合是新颖的核搜索范式**：不需要梯度、不需要核字典预定义，LLM 自动提议和解释核结构。这个框架可迁移到任何需要结构搜索的机器学习问题
- **BAKER 平衡拟合与改进**：简单但有效的机制，解决了 BIC 和 EI 可能不一致的问题
- **Zero-shot 核设计**：LLM 在不知道目标函数的情况下，仅从少量评估点推断函数结构并提议合适的核，展示了 LLM 作为"科学假设生成器"的潜力

## 局限与展望
- **依赖商业 LLM API**：使用 GPT-4o-mini，每次 BO 迭代需多次 API 调用，成本和延迟不可忽视
- **核文法有限**：仅使用 +/× 两种算子和 6 种基础核，未探索更复杂的核构造（如卷积核、深度核）
- **LLM 输出不可控**：有时会生成无效的核表达式，需要错误处理
- **可扩展性**：高维（d>20）目标函数上的表现未充分验证
- **与 vanilla BO 的公平比较**：CAKE 使用了额外的 LLM 计算资源

## 相关工作与启发
- **vs CKS (Compositional Kernel Search)**: CKS 用贪心搜索遍历核文法空间，CAKE 用 LLM 智能提议，避免了组合爆炸问题
- **vs ABO (Automated BO)**: ABO 对核选择本身做 BO（meta-BO），CAKE 用 LLM 上下文推理更高效
- **vs Deep GP**: DGP 通过堆叠 GP 层增加表达力但增加计算复杂度，CAKE 在核表达式层面增加表达力更轻量

## 评分
- 新颖性: ⭐⭐⭐⭐ LLM 作为核进化算子是新颖的想法，但整体思路是 LLM-for-optimization 的常见模式
- 实验充分度: ⭐⭐⭐⭐⭐ 60 个超参数优化任务 + 控制器调参 + 光子芯片设计，覆盖面广
- 写作质量: ⭐⭐⭐⭐ 方法描述清晰，食物主题命名有趣 (CAKE/BAKER)
- 价值: ⭐⭐⭐⭐ 对 BO 实践者有直接价值，但依赖 LLM API 限制了部分场景的应用

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] PRESTO: Preimage-Informed Instruction Optimization for Prompting Black-Box LLMs](presto_preimage-informed_instruction_optimization_for_prompting_black-box_llms.md)
- [\[NeurIPS 2025\] AutoDiscovery: Open-ended Scientific Discovery via Bayesian Surprise](autodiscovery_open-ended_scientific_discovery_via_bayesian_surprise.md)
- [\[ACL 2025\] Gradient-Adaptive Policy Optimization: Towards Multi-Objective Alignment of Large Language Models](../../ACL2025/llm_nlp/gapo_multi_objective_alignment.md)
- [\[ACL 2025\] Enough Coin Flips Can Make LLMs Act Bayesian](../../ACL2025/llm_nlp/coin_flips_bayesian.md)
- [\[ACL 2025\] AutoExp: Automatic Experiment Design and Execution by LLMs](../../ACL2025/llm_nlp/autoexp_automatic_experiment_design_and_execution_by_llms.md)

</div>

<!-- RELATED:END -->
