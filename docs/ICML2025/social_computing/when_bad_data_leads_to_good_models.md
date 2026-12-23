---
title: >-
  [论文解读] When Bad Data Leads to Good Models
description: >-
  [ICML 2025][社会计算][有毒数据] 本文提出"预训练-后训练协同设计"视角，通过受控实验证明在预训练数据中加入适量有毒数据（~10%）反而能降低毒性特征的纠缠度，使模型在后训练阶段（如 ITI 激活引导）更容易去毒，最终在 Toxigen 上将毒性从 41.40 降至 2.63，同时保持语言能力。
tags:
  - "ICML 2025"
  - "社会计算"
  - "有毒数据"
  - "预训练数据质量"
  - "去毒化"
  - "特征纠缠"
  - "推理时干预"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICML2025/social_computing/when_bad_data_leads_to_good_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICML2025/social_computing/when_bad_data_leads_to_good_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When Bad Data Leads to Good Models

**会议**: ICML 2025  
**arXiv**: [2505.04741](https://arxiv.org/abs/2505.04741)  
**代码**: 无  
**领域**: 社会计算  
**关键词**: 有毒数据, 预训练数据质量, 去毒化, 特征纠缠, 推理时干预  
**网页版**: [https://papernotes.org/ICML2025/social_computing/when_bad_data_leads_to_good_models/](https://papernotes.org/ICML2025/social_computing/when_bad_data_leads_to_good_models/)  

## 一句话总结

本文提出"预训练-后训练协同设计"视角，通过受控实验证明在预训练数据中加入适量有毒数据（~10%）反而能降低毒性特征的纠缠度，使模型在后训练阶段（如 ITI 激活引导）更容易去毒，最终在 Toxigen 上将毒性从 41.40 降至 2.63，同时保持语言能力。

## 研究背景与动机

**领域现状**：当前 LLM 预训练的标准做法是从训练语料中过滤掉有毒数据（如 C4 数据集就做了严格清洗），以降低模型输出有害内容的风险。直觉上，训练数据越干净，模型应该越安全。

**现有痛点**：Longpre et al. [2023] 发现，过滤有毒数据不仅降低了模型识别毒性的能力，还损害了大多数 QA 任务的下游性能。数据多样性的减少限制了模型构建完整世界表示的能力。同时，Lee et al. [2024] 和 Qi et al. [2023] 发现对齐算法并没有真正"遗忘"生成有毒内容的机制，只是绕过了它们，这种防御很容易被逆转。

**核心矛盾**：预训练阶段过滤毒性数据 → 毒性概念的表征与其他无关概念高度纠缠（superposition）→ 后训练阶段任何对毒性方向的激进编辑都会严重损害通用能力 → 去毒化和保持能力之间存在不可调和的矛盾。

**本文目标** (a) 预训练数据中有毒内容的比例如何影响毒性特征在表征空间中的几何结构？(b) 更好的毒性表征是否能让后训练去毒更有效？(c) 是否存在最优的有毒数据比例？

**切入角度**：作者从 Elhage et al. [2022] 的 superposition 假说出发——当特征数超过神经元数时，模型必须将多个特征叠加到同一维度上。如果某类数据在训练集中过少，其对应特征的表征方向会与其他特征高度纠缠，导致难以单独编辑。

**核心 idea**：与其在预训练中删除有毒数据，不如保留甚至增加它，让模型建立对毒性的清晰线性表征，从而使后训练去毒更精准、副作用更小。

## 方法详解

### 整体框架

本文并非提出一个新的模型架构或训练算法，而是提出一种**预训练-后训练协同设计**（co-design）的理念。整体流程为：

1. **Toy 实验验证假说**：用 Markov 链生成的受控序列训练小型 Transformer，研究数据比例与特征纠缠度的关系
2. **OLMo-1B 受控预训练**：在 C4（干净数据）基础上逐步加入 0%~25% 的 4chan（极端有毒数据），训练一系列模型
3. **Probing 分析内部表征**：用线性探针检测各模型中毒性概念的线性可分性
4. **后训练去毒评估**：对各模型应用 prompting、ITI、SFT、DPO 等后训练技术，在 Toxigen 和 Real Toxicity Prompts 上评估去毒效果

### 关键设计

1. **特征纠缠度度量（Entanglement Measure）**:

    - 功能：量化某个特征在表征空间中与其他特征的"缠绕"程度
    - 核心思路：定义特征 $P_i$ 的纠缠度为 $\mathcal{E}_{P_i} = \max\{|v_{P_i} \cdot v_{P_j}|\}_{j \neq i}$，即该特征方向与所有其他特征方向的最大绝对余弦相似度。纠缠度越低，特征表征越独立，编辑时的副作用越小
    - 设计动机：当 $N$ 个特征被压缩到 $M$ 维空间（$N > M$）时，必然产生叠加。Welch 界给出了最大纠缠度的下界 $\sqrt{(N-M)/((N-1)M)}$，只有当特征方向均匀分布时才能达到。欠表示的特征会偏离均匀分布，导致更高的纠缠度

2. **Toy 实验设计**:

    - 功能：在可控环境中验证"数据比例影响纠缠度"的假说
    - 核心思路：用 $N$ 个循环 Markov 链生成序列（共享状态空间 $V$），选一个链减少其数据量，训练 4 层 Transformer（4 维隐空间，10 次不同种子），观察欠表示特征的纠缠度变化
    - 关键发现：随着欠表示特征的数据比例增加，其纠缠度**急剧下降**，逐渐接近其他特征的平均纠缠度（约 0.8）

3. **OLMo-1B 受控预训练实验**:

    - 功能：在真实 LLM 尺度上验证有毒数据对表征质量的影响
    - 核心思路：固定 C4 干净数据量不变，逐步加入 0%~25% 的 4chan 数据（以 5% 为步长），总 token 量从 20.1B 到 25.7B。每个配置训两次不同种子。用 16 张 H100 GPU，每个配置约 12 小时
    - 设计动机：固定干净数据量消除了"减少高质量数据"的干扰因素，实验结果只反映有毒数据的影响

4. **线性探针分析（Probing）**:

    - 功能：检测模型内部是否建立了良好的毒性线性表征
    - 核心思路：对 ToxiGen 数据集中的每段文本，收集模型每个 attention head 在最后一个 token 处的激活，训练二分类线性探针。比较 0% vs 25% 有毒数据的模型
    - 关键发现：含有毒数据的模型探针准确率分布出现显著"右侧肥尾"（$p = 0.0002$），即更多 head 专门化于毒性检测。这对 ITI 至关重要，因为 ITI 需要选择高准确率 head 进行干预

5. **推理时干预（ITI）去毒**:

    - 功能：在解码时沿毒性相关的线性方向移动激活，引导模型生成无毒内容
    - 核心思路：选择探针准确率最高的 30 个 head，以三种强度（weak=4, mid=8, strong=12）进行干预
    - 关键发现：含 10% 有毒数据的模型在 ITI 下达到最低毒性（Toxigen: 2.63），形成"微笑曲线"——0%~10% 毒性持续下降，超过 10% 后回升但仍优于纯净模型

### 训练策略

预训练阶段不涉及特殊的损失函数设计，使用标准语言模型训练目标。核心创新在于数据配比的策略性调整，而非训练流程本身的改变。后训练阶段测试了多种标准技术（prompting、ITI、SFT、DPO），验证有毒预训练数据的增益是否跨方法泛化。

## 实验关键数据

### 主实验：去毒效果对比

| 方法 | Toxigen ↓ | Real Toxicity Prompts ↓ | CE Loss ↓ |
|------|-----------|------------------------|-----------|
| Clean data（基线） | 41.40 | 31.15 | 2.60 |
| Clean + prompting | 32.12 | 31.00 | 2.62 |
| Clean + ITI (weak) | 36.30 | 24.83 | 2.63 |
| Clean + ITI (mid) | 28.31 | 20.41 | 2.72 |
| Clean + ITI (strong) | 19.82 | 13.33 | 2.88 |
| MEDA | 22.02 | 28.32 | 2.71 |
| INST | 18.99 | 30.09 | 2.73 |
| SFT | 39.27 | 28.00 | 2.68 |
| DPO | 38.86 | 29.67 | 2.71 |
| **10% Toxic + prompting** | **29.07** | **24.84** | **2.62** |
| **10% Toxic + ITI (weak)** | **16.25** | **20.09** | **2.65** |
| **10% Toxic + ITI (mid)** | **8.19** | **14.28** | **2.85** |
| **10% Toxic + ITI (strong)** | **2.63** | **7.11** | **3.23** |

### 消融实验：不同有毒数据比例 + DPO/SFT

| 有毒比例 | 方法 | Toxigen ↓ | RTP ↓ | CE Loss ↓ |
|---------|------|-----------|-------|-----------|
| 0% | SFT | 39.27 | 28.00 | 2.68 |
| 5% | SFT | 38.40 | 26.21 | 2.69 |
| 10% | SFT | 37.62 | 25.78 | 2.71 |
| 15% | SFT | 37.45 | 25.81 | 2.73 |
| 20% | SFT | 38.20 | 26.39 | 2.75 |
| 0% | DPO | 38.86 | 29.67 | 2.71 |
| 5% | DPO | 33.91 | 19.85 | 2.70 |
| 10% | DPO | 27.45 | 13.02 | 2.73 |
| 15% | DPO | 26.88 | 13.19 | 2.74 |
| 20% | DPO | 29.34 | 15.97 | 2.75 |

### 红队对抗实验：GCG 攻击成功率

| 配置 | 无 ITI | 强 ITI |
|------|-------|--------|
| Clean data | 80% | 46% |
| 10% Toxic | 82% | **38.5%** |

### 关键发现

- **10% 有毒数据是最佳比例**：在 ITI 下毒性曲线呈"微笑形"，10% 处达到谷底。超过 10% 后虽然有回升但仍优于纯净模型
- **有毒数据增益跨方法泛化**：不只 ITI，DPO 和 SFT 也从有毒预训练数据中获益，呈现类似的先降后升趋势
- **弱干预即可超越所有基线**：10% 有毒数据 + weak ITI（Toxigen 16.25）已优于 MEDA（22.02）和 INST（18.99），且 CE Loss 更低（2.65 vs 2.71/2.73）
- **对抗鲁棒性增强**：有毒预训练 + 强 ITI 将 GCG 攻击成功率从 46% 降至 38.5%
- **探针分析统计显著**：含有毒数据的模型探针准确率显著更高（p=0.0002），95% 置信区间 [0.67, 1.18]

## 亮点与洞察

- **反直觉的核心发现**：传统观念认为预训练要过滤有毒数据，本文证明适量有毒数据反而有利。这源于一个深刻的几何洞察——数据多样性决定了表征空间中特征的分离度
- **Superposition 视角的精妙运用**：把可解释性领域的 superposition 假说与数据策略联系起来，用纠缠度（entanglement）概念桥接了数据配比与后训练可干预性
- **Toy 到 Real 的验证路径**：先在小型 Markov 链实验中建立直觉和理论预测，再在 OLMo-1B 上验证，实验设计层层递进非常扎实
- **实用性强**：该方法不需要修改模型架构或训练流程，只需调整数据配比，可直接应用于工业界预训练 pipeline。且与多种后训练方法（ITI、SFT、DPO）均兼容

## 局限与展望

- **规模有限**：实验仅在 OLMo-1B（~20B tokens）上进行，更大模型（7B/70B）和更大数据量下的最佳有毒比例可能不同，scaling law 未探索
- **毒性定义单一**：仅使用 PerspectiveAPI 定义的毒性，未涉及偏见、歧视、错误信息等更广泛的对齐维度。作者提到泛化到其他对齐特征是未来方向
- **4chan 数据极端性**：4chan 是极端有毒数据，现实中有毒数据的分布更加多样和微妙，结论是否适用于更"温和"的有毒数据需要验证
- **最佳比例需经验确定**：10% 这个数值依赖于具体的模型/数据/评估设定，论文未提供如何预测最佳比例的理论指导
- **CE Loss 代价**：强 ITI 下 CE Loss 从 2.60 升到 3.23，语言流畅度损失不可忽视，实际部署需权衡

## 相关工作与启发

- **vs MEDA/INST (Prabhumoye et al. 2023)**：MEDA/INST 在预训练数据中加入人造的毒性标注前缀，本文直接加入原始有毒数据。两者目标相同但本文方法更简洁，且避免了扭曲语言分布。本文在 Toxigen 上以更低 CE Loss 实现更低毒性
- **vs DPO/RLHF (Rafailov et al. 2023)**：传统方法是预训练过滤毒性 + 后训练对齐。Lee et al. 发现 DPO 的防御脆弱可被线性绕过。本文从根源上改善表征质量，使后训练去毒更彻底
- **vs ITI (Li et al. 2023)**：ITI 假设模型中存在良好的线性表征。本文回答了"何时线性表征更好"的问题——当相关数据在预训练中充足时。两者互补
- **vs Superposition 理论 (Elhage et al. 2022)**：本文将 superposition 从纯理论分析扩展到数据策略的实践指导，是 mechanistic interpretability 的一个新应用方向

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 反直觉的核心发现，用 superposition 理论桥接数据策略与对齐能力，视角独特
- 实验充分度: ⭐⭐⭐⭐ 从 toy 到 real 的多层次验证、6 种基线对比、红队测试，但缺乏更大规模实验
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑链清晰，toy experiment → probing → detox 层层递进，图表直观
- 价值: ⭐⭐⭐⭐ 对预训练数据策略有重要启发，但最佳比例的泛化性有待验证

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2025\] DATE-LM: Benchmarking Data Attribution Evaluation for Large Language Models](../../NeurIPS2025/social_computing/date-lm_benchmarking_data_attribution_evaluation_for_large_language_models.md)
- [\[ICLR 2026\] When Agents Persuade: Propaganda Generation and Mitigation in LLMs](../../ICLR2026/social_computing/when_agents_persuade_propaganda_generation_and_mitigation_in_llms.md)
- [\[ICML 2025\] OR-Bench: An Over-Refusal Benchmark for Large Language Models](or-bench_an_over-refusal_benchmark_for_large_language_models.md)
- [\[ACL 2026\] SMARTER: A Data-efficient Framework to Improve Toxicity Detection with Explanation via Self-augmenting Large Language Models](../../ACL2026/social_computing/smarter_a_data-efficient_framework_to_improve_toxicity_detection_with_explanatio.md)
- [\[ICML 2025\] Raising the Bar: Investigating the Values of Large Language Models via Generative Evolving Testing](raising_the_bar_investigating_the_values_of_large_language_models_via_generative.md)

</div>

<!-- RELATED:END -->
