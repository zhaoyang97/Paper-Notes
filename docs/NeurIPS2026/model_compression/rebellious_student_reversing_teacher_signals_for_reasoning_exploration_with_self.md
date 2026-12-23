---
title: >-
  [论文解读] Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR
description: >-
  [NeurIPS 2026][模型压缩][自蒸馏] 针对自蒸馏在正确轨迹上抹杀模型自主推理的弊端，本文提出 RLRT 算法，反向利用教师信号在正确样本上放大模型独立探索的高价值 token，在数学推理多基准上显著超越 GRPO 与传统自蒸馏。 基于可验证奖励的强化学习（RLVR）已成为后训练大语言模型数学与逻辑推理的核心范式…
tags:
  - "NeurIPS 2026"
  - "模型压缩"
  - "自蒸馏"
  - "强化学习"
  - "可验证奖励"
  - "推理探索"
  - "优势重加权"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/model_compression/rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/model_compression/rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Rebellious Student: Reversing Teacher Signals for Reasoning Exploration with Self-Distilled RLVR

**会议**: NeurIPS 2026  
**arXiv**: [2605.10781](https://arxiv.org/abs/2605.10781)  
**论文**: [https://arxiv.org/abs/2605.10781](https://arxiv.org/abs/2605.10781)  
**代码**: [https://github.com/beanie00/self-distillation-analysis](https://github.com/beanie00/self-distillation-analysis)  
**领域**: 模型压缩  
**关键词**: 自蒸馏, 强化学习, 可验证奖励, 推理探索, 优势重加权  
**网页版**: [https://papernotes.org/NeurIPS2026/model_compression/rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self/](https://papernotes.org/NeurIPS2026/model_compression/rebellious_student_reversing_teacher_signals_for_reasoning_exploration_with_self/)  

## 一句话总结
针对自蒸馏在正确轨迹上抹杀模型自主推理的弊端，本文提出 RLRT 算法，反向利用教师信号在正确样本上放大模型独立探索的高价值 token，在数学推理多基准上显著超越 GRPO 与传统自蒸馏。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR）已成为后训练大语言模型数学与逻辑推理的核心范式，但其仅依赖轨迹终末标量奖励的机制面临着严重的信用分配瓶颈。为缓解这一问题，自蒸馏技术应运而生：利用同一模型的两个视角——注入额外特权信息（如真值解答或成功同行轨迹）的“教师”与缺乏特权上下文的“学生”，通过分布对齐或基于差异的置信加权，将稀疏标量奖励转化为密集的 token 级别监督信号。

然而，将教师信号强行灌输给学生的合理性完全取决于生成轨迹本身的正确性。在模型失败的轨迹上，教师利用特权上下文指出纠错方向，逐 token 传递修正信号确实有效；但当学生模型已经凭借自身推理找到了正确答案时，自蒸馏机制却适得其反。在此类成功轨迹上，传统的教师对齐会强行用特权教师偏好的表达模式覆盖学生自发探索出的解题思路，剥夺模型的独立思考多样性，甚至引发自蒸馏在数学推理中的优化冲突与性能崩塌。

这一核心矛盾启发我们反向审视自蒸馏信号的作用机制：当学生模型沿一条教师未曾预测的路径成功推导出正确答案时，那些与教师预测产生剧烈分歧的 token 绝非随机噪声，而是承载学生自主推理突破的关键决策点。**核心 idea：逆转成功轨迹上的自蒸馏信号，利用特权教师与学生的信息不对称性定位高影响决策位置，并将奖励加权从“对齐教师”反转为“强化自主探索”，构建扎根于正确推理的有效探索机制。**

## 方法详解

### 整体框架
RLRT（RLVR with Reversed Teacher）针对标准 GRPO 框架中的 token 级信用分配进行了正向改造。在每个训练批次中，学生策略对输入题目采样一组候选解答并计算可验证奖励及组相对优势；对于验证正确的成功轨迹，模型同时计算条件在特权解答上的教师分布，量化二者间的信息不对称性，并反向调整优势权重；对于失败轨迹，则完全保持标准 GRPO 更新，避免对错误探索的盲目放大。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入题目 x"] --> B["学生策略采样候选轨迹集合 {y^(k)}"]
    B --> C["可验证奖励判别 r(y^(k)) 与组相对优势 A^(k)"]
    C -->|r=1 成功轨迹| D["信息不对称性度量与关键位置识别<br/>D_t = log P_S(y_t) - log P_T(y_t)"]
    C -->|r=0 失败轨迹| G["保持标准 GRPO 标量优势 A^(k)"]
    D --> E["反向教师加权与优势截断<br/>w_t = (P_S / P_T)^sign(A)"]
    E --> F["奖励门控自适应更新<br/>A_t^RLRT 调制策略梯度"]
    G --> F
    F --> H["参数更新: 强化自主探索与推理覆盖度"]
```

### 关键设计

**1. 信息不对称性度量与关键位置识别：利用贝叶斯视角精确定位高价值决策步**

传统 RLVR 方法对轨迹内所有 token 赋予均等或启发式的探索权重，无法区分结构性关键词与惰性语法词。RLRT 首先形式化了单 token 级信息不对称性 $\hat{D}_t(y_t) = \log \frac{P_S^t(y_t)}{P_T^t(y_t)}$ 与位置级平均不对称性 $\bar{D}_t = \mathrm{KL}(P_S^t \parallel P_T^t)$。在理论上，将特权教师建模为在成功事件 $R=1$ 条件下的后验分布 $P_T^t(v) = \pi_\theta(v \mid h_t, R=1)$，根据贝叶斯法则可得单步正确概率与分布差异的精确对应关系。更重要的是，定义位置 $t$ 对推理成功率的影响力为 $\mathrm{Inf}_S(t) := \mathbb{E}_{v \sim P_S^t}[|f(v) - \bar{f}_S^t|]$，本文给出了基于 Pinsker 不等式的理论上界控制：

$$\mathrm{Inf}_S(t)^2 \le 2 \bar{D}_t$$

这一理论保证表明，当位置级不对称性 $\bar{D}_t \approx 0$ 时，该位置各 token 对最终正确性的影响方差趋于零（惰性 token）；而 $\bar{D}_t$ 显著偏大的位置，正是决定解题走向的关键分水岭。同时，$\hat{D}_t(v)$ 的符号清晰界定了更新方向：$\hat{D}_t(v) < 0$ 代表教师偏好但学生原本概率较低的利用方向（exploit），而 $\hat{D}_t(v) > 0$ 则代表学生违逆教师预测却仍能成功的自主探索方向（explore）。

**2. 反向教师加权与优势截断：在成功轨迹上放大自主推理决策**

基于上述判别准则，针对传统自蒸馏（如 RLSD）中一味强化教师倾向 token 的弊端，RLRT 将权重比例完全反置。在组相对优势为正的成功轨迹上，将每个 token 的调制权重定义为：

$$w_t^{\mathrm{RLRT}} = \exp\left(\mathrm{sign}(A) \cdot \hat{D}_t\right) = \left(\frac{P_S^t(y_t)}{P_T^t(y_t)}\right)^{\mathrm{sign}(A)}$$

当学生采样的 token 满足 $P_S^t(y_t) > P_T^t(y_t)$ 时，$w_t^{\mathrm{RLRT}} > 1$，梯度更新将进一步放大这一由学生模型自发产生的独特解法；反之若该 token 属于随波逐流对齐教师的选择，其权重则被相对弱化。为了防止策略更新过于激进导致训练崩塌，RLRT 设置了混合系数 $\lambda$ 与对称截断阈值 $\varepsilon_w$：

$$A_t^{\mathrm{RLRT}, (k)} = A^{(k)} \cdot \left[(1 - \lambda) + \lambda \cdot \mathrm{clip}\left(w_t^{\mathrm{RLRT}}, 1 - \varepsilon_w, 1 + \varepsilon_w\right)\right]$$

**3. 奖励门控自适应更新：严格隔绝错误探索对策略梯度的污染**

反向权重的放大效应是一把双刃剑：如果将其应用于生成错误的失败轨迹（$r=0$），将会灾难性地放大那些误导模型走向谬误的偏离 token，导致策略熵与生成长度无节制膨胀。RLRT 引入了严格的奖励门控机制（Reward-Gated Update）：仅当轨迹完全正确（$r(y^{(k)}) = 1$）时才启用反向权重调制；对于错误轨迹（$r(y^{(k)}) = 0$），优势项直接回退至原始 GRPO 标量优势 $A^{(k)}$。消融实验证实，缺少该门控的变体（RLRT-all）会在短短 40 步内出现长度爆炸与训练崩溃，而门控机制确保了探索更新始终锚定在“已验证成功”的有效解空间之内。

### 损失函数 / 训练策略
RLRT 完全继承 GRPO 的优势估计与裁剪代理目标，仅将每个样本在时间步 $t$ 的优势项替换为门控反向优势 $A_t^{\mathrm{RLRT}, (k)}$。优化器采用 AdamW，最大学习率配置适配相应骨干模型，裁剪参数遵循 DAPO 设定的非对称区间 $\varepsilon_{\mathrm{low}}=0.2, \varepsilon_{\mathrm{high}}=0.28$，禁用额外 KL 惩罚，保留针对优势的标准差归一化以稳定不同 prompt 之间的梯度幅度。

## 实验关键数据

### 主实验
实验在数学推理训练集 DAPO-Math-17k 上微调各模型，并在 6 个权威数学基准（AIME24、AIME25、AIME26、HMMT26、AMC23、MATH500）上全面评测采样 16 次的平均正确率（avg@16）与至少一次命中率（pass@16）。涵盖基础模型（Base）、指令微调模型（Instruct）与长思维微调模型（Thinking-tuned）。

| 骨干模型 | 方法 | AIME24 (avg/pass) | AIME26 (avg/pass) | HMMT26 (avg/pass) | AMC23 (avg/pass) | MATH500 (avg/pass) |
|---|---|---|---|---|---|---|
| Qwen3-4B-Base | GRPO | 15.0 / 40.0 | 12.3 / 36.7 | 10.0 / 27.3 | 58.3 / 87.5 | 80.2 / 94.2 |
| Qwen3-4B-Base | RLSD | 13.3 / 40.0 | 9.0 / 26.7 | 6.2 / 27.3 | 55.2 / 82.5 | 77.9 / 91.2 |
| Qwen3-4B-Base | **RLRT (本文)** | **22.5 / 50.0** | **19.8 / 40.0** | **15.9 / 33.3** | **63.9 / 95.0** | **83.8 / 94.2** |
| Qwen3-8B-Base | GRPO | 19.8 / 40.0 | 16.5 / 36.7 | 11.0 / 33.3 | 62.5 / 90.0 | 83.6 / 95.4 |
| Qwen3-8B-Base | RLSD | 17.3 / 40.0 | 13.5 / 36.7 | 8.1 / 27.3 | 64.2 / 87.5 | 80.9 / 92.4 |
| Qwen3-8B-Base | **RLRT (本文)** | **27.9 / 63.3** | **21.9 / 53.3** | **15.9 / 33.3** | **67.3 / 97.5** | **84.4 / 95.6** |
| Qwen3-8B (Thinking off) | GRPO | 70.2 / 86.7 | 62.9 / 86.7 | 41.7 / 66.7 | 93.6 / 100.0 | 94.8 / 98.2 |
| Qwen3-8B (Thinking off) | SDPO | 26.9 / 63.3 | 14.4 / 36.7 | 18.6 / 30.3 | 72.8 / 95.0 | 82.2 / 94.4 |
| Qwen3-8B (Thinking off) | SRPO | 15.4 / 26.7 | 8.3 / 26.7 | 9.7 / 21.2 | 49.2 / 77.5 | 75.0 / 90.2 |
| Qwen3-8B (Thinking off) | RLSD | 65.4 / 83.3 | 57.7 / 83.3 | 39.2 / 51.5 | 93.6 / 100.0 | 93.1 / 98.2 |
| Qwen3-8B (Thinking off) | **RLRT (本文)** | **70.6 / 93.3** | **65.0 / 86.7** | **43.2 / 69.7** | **95.5 / 100.0** | **94.9 / 98.2** |

### 消融实验
消融实验重点验证反向权重范围 $\varepsilon_w$ 对训练动态的影响，以及奖励门控（$r=1$ 筛选）的不可或缺性。

| 模型设置 | 消融配置 | 训练最终奖励 / 表现 | 说明 |
|---|---|---|---|
| Qwen3-4B-Instruct | RLRT (完整门控) | 稳定收敛，准确率持续领先 | 正常训练，生成长度稳定受控 |
| Qwen3-4B-Instruct | w/o 奖励门控 (RLRT-all) | 步数约 40 步即发生崩溃 | 序列长度急剧发散，策略熵爆炸 |
| Qwen3-8B-Base | 裁剪半径 $\varepsilon_w = 0.2$ | 接近 GRPO 曲线 | 权重受限过严，难以形成显著探索增益 |
| Qwen3-8B-Base | 裁剪半径 $\varepsilon_w = 0.5$ | 优于 GRPO，略逊于 1.0 | 探索强度适中 |
| Qwen3-8B-Base | 裁剪半径 $\varepsilon_w = 1.0$ (本文默认) | 训练曲线最优，全阶段最高 | 在 Base 模型上充分激发自主探索多样性 |

### 关键发现
- **信息不对称性对关键分支的因果性验证**：在因果干预实验中，于最大 KL 位置（$\max \bar{D}_t$）注入反思 prompt（“Wait, let me reconsider.”），在难题上的纠错翻转率（flip $\to$ Right）达到随机位置或最小 KL 位置的两倍以上；RLRT 训练后该位置翻转率由 18% 跃升至 40% 以上，证明其精准放大了关键思维分岔点的调控能力。
- **真长尾创新而非表层重排序**：通过对 fine-tuned 策略相对于基座模型的 JS 散度分析，GRPO 与 RLSD 仅在基座原有的高概率候选集内微调排序（top-20 重合度仍在 80% 左右），而 RLRT 的重合度降低至 50% 左右，将原本基座概率低于 $10^{-3}$ 的长尾有效 token 提升至首选的频率高达基线的 10 倍以上。
- **基座越原始，探索收益越显著**：RLRT 在 Qwen3-4B-Base 上的基准平均增益达 18.0%，而在经过充分长思维微调的 Qwen3-8B 上增益为 2.2%，表明未经指令坍缩的模型具有更广阔的潜在推理空间，最能受益于逆转自蒸馏的探索激励。

## 亮点与洞察
- **反直觉的逆向监督视角**：传统自蒸馏始终将教师视为不容置疑的模仿范本，本文首次指出在正确样本上模仿教师反而会扼杀自主推理，提出反转差异比率以强化模型的独立解题突破。
- **扎根成功的有效探索范式**：不同于引入均匀熵正则或启发式多样性奖励等易引入无效噪声的探索机制，RLRT 仅在已被最终奖励核验成功的轨迹内部定向放大叛逆 token，实现了“高效且保真”的深度探索。
- **可复用的信用分配即插即用组件**：无需引入额外的判别器或复杂的双循环强化学习网络，仅通过对前向通过中现有特权分布的轻量级比值运算与门控即可无缝增强现存主流 RLVR 流水线。

## 局限与展望
- **依赖强可验证奖励环境**：方法假设奖励信号非 0 即 1 且极其准确（如数学解与代码运行），在缺乏确定性验证器、奖励带噪或主观性较强的开放域生成任务上，反向加权可能因误判正确性而放大有害幻觉。
- **特权上下文形态较为单一**：当前实验主要依赖标准参考解答作为教师上下文，未来仍需探索包含逐步反思痕迹、多视角跨模态提示或异构更优大模型作为非同源教师的更广泛不对称形态。
- **自蒸馏框架的潜在局限**：目前的实验限制在共享模型参数的自蒸馏体系内，对于外源黑盒教师模型的离线/半离线蒸馏场景仍有待进一步验证。

## 相关工作与启发
- **vs RLSD**：RLSD 将教师与学生分布比值作为单纯的幅度加权，在成功轨迹上强化贴合教师的 token；RLRT 则颠倒比值，在成功轨迹上专门强化违背教师预测的自主决策，彻底由模仿转向探索。
- **vs SDPO / SRPO**：SDPO 直接添加分布对齐 KL 损失，在数学基座模型上极易引发灾难性崩溃；SRPO 虽按结果分流，但由于正反样本梯度风格冲突仍落后于纯 GRPO。RLRT 保持统一策略梯度框架，避免了优化目标冲突。
- **vs 基于熵的探索方法（GRPO+EB, DIVER）**：传统方法盲目鼓励 token 级别无序发散或序列嵌入层面的表层文本差异，RLRT 的探索完全锚定在成功轨迹中的逻辑决策点，在 pass@k 扩展曲线上展现出决定性的覆盖优势。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 逆向解读自蒸馏信号的概念极具颠覆性，为 RLVR 探索机制提供了全新的信息不对称视角。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖因果干预、分布偏移深度分析、消融实验以及多尺度多阶段模型全面验证。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导严密自洽，贝叶斯解释与 Pinsker 界紧密咬合，问题陈述引人入胜。
- 价值: ⭐⭐⭐⭐⭐ 对大模型后训练阶段缓解推理策略坍缩、打破模仿瓶颈具有极高启发性与工程落地价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] AVSD: Adaptive-View Self-Distillation by Balancing Consensus and Teacher-Specific Privileged Signals](avsd_adaptive-view_self-distillation_by_balancing_consensus_and_teacher-specific.md)
- [\[NeurIPS 2026\] Training with Harnesses: On-Policy Harness Self-Distillation for Complex Reasoning](training_with_harnesses_on-policy_harness_self-distilla.md)
- [\[NeurIPS 2026\] Procedural Memory Distillation: Online Reflection for Self-Improving Language Models](procedural_memory_distillation_online_reflection_for_self-improving_language_mod.md)
- [\[CVPR 2026\] Masking Teacher and Reinforcing Student for Distilling Vision-Language Models](../../CVPR2026/model_compression/masking_teacher_and_reinforcing_student_for_distilling_vision-language_models.md)
- [\[NeurIPS 2026\] Few-Step Diffusion Language Models via Trajectory Self-Distillation](few_step_diffusion_language_models_via_trajectory_self_distillation.md)

</div>

<!-- RELATED:END -->
