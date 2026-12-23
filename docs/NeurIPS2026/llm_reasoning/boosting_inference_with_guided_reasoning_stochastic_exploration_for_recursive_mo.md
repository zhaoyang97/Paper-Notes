---
title: >-
  [论文解读] Boosting Inference with Guided Reasoning: Stochastic Exploration for Recursive Models
description: >-
  [NeurIPS 2026][Reasoning][递归模型] 针对微型递归模型在测试期仅依赖单条确定性隐式推理轨迹容易陷入局部解的问题，本文将递归推理形式化为隐式轨迹上的近似贝叶斯推断，引入随机扰动生成粒子云并复用预训练 Q-head 实施在线重加权（SMC 框架），在无需重新训练的情况下大幅提升 Sudoku-Extreme 等任务的求解率，并提出了三项无需标签即可预先诊断引导有效性与不确定性的理论准则。
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "递归模型"
  - "隐空间推理"
  - "序列蒙特卡洛"
  - "费曼-卡茨倾斜"
  - "测试期计算"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Boosting Inference with Guided Reasoning: Stochastic Exploration for Recursive Models

**会议**: NeurIPS 2026  
**arXiv**: [2605.25230](https://arxiv.org/abs/2605.25230)  
**OpenReview**: [https://openreview.net/forum?id=nZD0FHMUmR](https://openreview.net/forum?id=nZD0FHMUmR)  
**领域**: Reasoning  
**关键词**: 递归模型、隐空间推理、序列蒙特卡洛、费曼-卡茨倾斜、测试期计算  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo/](https://papernotes.org/NeurIPS2026/llm_reasoning/boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo/)  

## 一句话总结
针对微型递归模型在测试期仅依赖单条确定性隐式推理轨迹容易陷入局部解的问题，本文将递归推理形式化为隐式轨迹上的近似贝叶斯推断，引入随机扰动生成粒子云并复用预训练 Q-head 实施在线重加权（SMC 框架），在无需重新训练的情况下大幅提升 Sudoku-Extreme 等任务的求解率，并提出了三项无需标签即可预先诊断引导有效性与不确定性的理论准则。

## 研究背景与动机
近年来，参数量极小（仅约 7M 参数）的双循环递归架构（如 Tiny Recursive Model, TRM / HRM）在数独、迷宫与关系推理等高难度结构化任务上展现出匹敌超大规模语言模型的推理潜力。这类架构通过在隐空间内反复迭代更新潜在表征与候选答案，将高算力开销转化为隐状态循环计算，具有极高的部署效率、私密性与低延迟优势。然而，现有微型递归模型在推理阶段完全遵循确定性展开，一旦早期的隐状态演化偏离正确求解流形或跌入局部吸引子陷阱，后续循环将陷入死循环或产生不可逆的错误解码。

这一现象的核心矛盾在于：递归模型的参数表征容量内实际上已经蕴含了到达全局正确答案的隐式演化轨迹（即“解潜藏在状态空间中”），但确定性单轨迹推断无法跨越局部吸引子的势垒；与此同时，若单纯在连续隐状态中进行全局无偏探索，又极易迅速脱离稳定的任务流形导致隐状态发散。现有文献虽然通过自监督测试期微调或强化学习尝试改变网络参数，但这破坏了冻结模型轻量即插即用的推理优势。

本文的切入角度是重新审视 TRM 内部既有的组件：TRM 在训练时为了自适应计算时间（ACT）专门学习了一个用于早停的辅助分类头（Q-head）。**核心 idea：将微型递归模型的测试期推理重新解释为隐式推理轨迹空间上的近似概率推断（确定性展开仅是单粒子、零噪声极限），通过向内循环注入局部随机扰动生成多候选推理粒子云，并直接复用冻结的 Q-head 进行在线费曼-卡茨（Feynman–Kac）指数倾斜重加权与重采样，在零参数重训的前提下最大化释放隐式推理潜能。**

## 方法详解

### 整体框架
本文提出的引导式随机探索（Guided Stochastic Exploration）框架将推理轨迹建模为一个离散时间的顺序重要性采样与重采样系统。输入问题在进入系统后被编码为初始联合隐状态；在每个外循环时间步，算法维持一个包含多个粒子的隐状态集合，内循环递归则通过向潜在更新注入各向同性高斯噪声进行局部领域探索，拓展出多样化的候选轨迹；随后，网络自带的二值分类 Q-head 评估各个粒子的解码可信度，通过指数倾斜动态分配粒子权重；当有效样本量（ESS）不足时触发系统重采样以剔除低效分支，最终在外循环终止时通过加权最大后验（MAP）概率解码输出最终答案。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入题目 x 与初始联合状态 h0"] --> B["阶段 1：局部随机扰动采样<br/>向内循环潜在步注入各向同性噪声展开候选粒子"]
    B --> C["阶段 2：Q-head 引导指数倾斜<br/>复用早停分类头计算对数似然进行在线重加权"]
    C --> D{"有效样本量判定<br/>ESS < τ·S ?"}
    D -->|是| E["阶段 3：系统化分层重采样<br/>复制高置信度粒子并淘汰退化轨迹"]
    D -->|否| F["维持当前粒子权重分布"]
    E --> G["阶段 4：加权 MAP 终端解码<br/>聚合终端粒子云投票输出最终确定性答案"]
    F --> G
```

### 关键设计
**1. 局部随机扰动采样：在保持局部管收缩性的前提下探索邻域候选轨迹**
为了在不修改网络权重的前提下打破确定性循环陷入的局部吸引子，该机制在每个外循环步骤 $n$ 的内循环展开过程引入随机扰动。设联合状态为 $h_n=(y_n, z_n) \in \mathbb{R}^{L\times D} \times \mathbb{R}^{L\times D}$，其中 $y_n$ 为答案潜状态，$z_n$ 为推理潜状态。内循环以步长 $m=1,\dots,M-1$ 递归展开：
$$
\zeta_{n,1} = z_{n,1} + \sigma \xi_{n,0}, \quad \zeta_{n,m+1} = f_\theta(x + y_n + \zeta_{n,m}) + \sigma \xi_{n,m}
$$
其中 $\xi_{n,m} \sim \mathcal{N}(0, I_{LD})$ 为均值为 0 的各向同性高斯噪声，$\sigma \geq 0$ 为探索噪声强度。当 $\sigma = 0$ 时，该核精确退化为标准 TRM 的确定性更新。理论分析表明，若局部映射 $f_\theta$ 在半径为 $r$ 的管状邻域内满足局部收缩性（Lipschitz 常数 $\rho_r < 1$），则偏差均方误差满足几何衰减上界 $\mathbb{E}[\|e_m\|^2 \mathbf{1}_{\{\tau_r > m\}}] \leq \frac{\sigma^2 \nu^2}{1 - \rho_r^2}$。这一设计保证了探索过程既能有效发散至临近可行轨迹，又不会使隐状态彻底脱离解空间流形。

**2. Q-head 引导指数倾斜：将停止分类头重构为贝叶斯路径势函数**
单纯增加随机扰动会显著增大状态空间的体积，导致大量无效粒子分散算力。本文的关键洞察在于直接利用 TRM 中原用于 ACT 的标量早停预测头 $\tilde{q}_\theta(y) \in \mathbb{R}$。该预测头在预训练时通过二值交叉熵（BCE）监督学习解的正确性。定义对数概率评分 $q_\theta(h) := \log \text{sigmoid}(\tilde{q}_\theta(y))$，构造费曼-卡茨势函数 $G_\beta(h) := \exp(\beta q_\theta(h))$，其中 $\beta \ge 0$ 为逆温度系数。对于第 $s$ 个粒子，其权重依据势能以步进方式更新：
$$
\widetilde{w}_{n+1}^{(s)} = w_n^{(s)} \exp\bigl(\beta\, q_\theta(h_{n+1}^{(s)})\bigr), \quad w_{n+1}^{(s)} = \frac{\widetilde{w}_{n+1}^{(s)}}{\sum_{r=1}^S \widetilde{w}_{n+1}^{(r)}}
$$
由于 Q-head 满足单调对齐引理（Lemma 5.4），倾斜更新保证了解集概率测度的期望单调上升。在实践中，无标签先验下粒子云内部的导引散度上界 $|\Delta p_n| \le \frac{\beta}{2} \sup \widehat{\text{std}}_s[q_\theta]$ 构成了非平凡增益的必要条件，直观指示了引导头是否有足够的区分度对正确轨迹进行聚拢。

**3. 自适应序贯重采样与加权 MAP 解码：抑制粒子退化并聚合稳定解**
随着外循环迭代深度推进，未加干预的多步重要性采样会不可避免地面临粒子退化问题（极少数粒子占据接近 1 的权重）。算法通过实时追踪归一化有效样本量 $\text{ESS}_n = (\sum_{s=1}^S (w_n^{(s)})^2)^{-1}$ 监控退化情况。当 $\text{ESS}_{n+1} / S < \tau_{\text{ESS}}$（设定阈值 $\tau_{\text{ESS}} \in (0, 1]$）时，触发系统化分层重采样机制：根据累积权重分布以均匀网格偏移复制优势状态粒子、淘汰权重衰减分支，并将重采样后的所有粒子权重重置为 $1/S$。在经历全部 $N$ 个外循环展开后，终端模块统计每个独立输出解所归属粒子的最终权重和，通过加权最大后验概率输出确定性解答：$\widehat{a}_N(x) = \arg\max_a \sum_{s:\text{Decode}(y_N^{(s)})=a} w_N^{(s)}$。

### 损失函数 / 训练策略
本方法为纯测试期推断算法（Training-Free），不涉及任何微调或权重修改，全流程在冻结的预训练 TRM 参数上运行。超参数配置为：粒子数 $S=16$，外循环总步数 $N=48$，重采样阈值 $\tau_{\text{ESS}}=0.3$。数独任务上噪声尺度设为 $\sigma=0.3$，逆温度 $\beta=0.25$；迷宫任务上设为 $\sigma=0.5$，$\beta=1.0$。所有独立粒子的内循环演化完全解耦，可在 GPU 上并行批量前向计算，实现与单粒子基线相当的执行延迟。

## 实验关键数据

### 主实验
在代表性复杂推理基准 Sudoku-Extreme（数独极端题型，10k 测试集与 1.4k 确定性失败集 DF）与 Maze-Hard（硬迷宫寻路）上，对比原始确定性 TRM、无引导随机搜索（Unguided, $\beta=0$）、粒子云最优上限（Oracle Particle）以及本文引导式 MAP 解码（Guided MAP）。

| 基准任务 | 评测数据集切分 | 样本量 | 确定性 TRM (Baseline) | 无引导探索 (Unguided) | 潜在上限 (Oracle Particle) | 本文引导推断 (Guided MAP) |
|---|---|---|---|---|---|---|
| Sudoku-Extreme | Test Split | 10,000 | 85.9 ± 0.6% | 84.3 ± 0.7% | 98.0 ± 0.2% | **98.0 ± 0.3%** |
| Sudoku-Extreme | DF (确定性失败子集) | 1,400 | 0.0% | 35.7 ± 2.8% | 86.0 ± 1.5% | **85.9 ± 1.5%** |
| Maze-Hard | Test Split | 1,000 | 86.6 ± 2.1% | 85.3 ± 3.0% | 90.9 ± 2.4% | 85.3 ± 2.5% |

### 消融实验
针对粒子数目规模 $S$、逆温度系数 $\beta$、探索噪声 $\sigma$ 以及重采样策略进行细致消融验证（以 Sudoku-Extreme 上的求解精度为基准）：

| 配置类别 | 变体条件 | 最终求解准确率 (%) | 机制分析与现象说明 |
|---|---|---|---|
| 粒子规模 $S$ | $S = 2$ | ~89.2% | 粒子探索空间受限，仅覆盖少量邻域轨迹 |
| 粒子规模 $S$ | $S = 4$ | ~93.1% | 随着粒子数增加，探索覆盖率与解命中概率显著攀升 |
| 粒子规模 $S$ | $S = 8$ | ~96.4% | 算力与精度平衡良好，大部分困难样本被命中 |
| 粒子规模 $S$ | $S = 16$ (Full) | **98.0 ± 0.3%** | 充分逼近 Oracle 上限（98.0%），完全释放潜空间解 |
| 逆温度 $\beta$ | $\beta = 0$ (无引导) | 84.3 ± 0.7% | 仅随机探索缺乏筛选，部分原本可解样本因噪声偏离 |
| 逆温度 $\beta$ | $\beta = 0.25$ (Ours) | **98.0 ± 0.3%** | 适度倾斜，精准聚焦高置信度成功轨迹 |
| 逆温度 $\beta$ | $\beta = 2.0$ (过大) | ~94.5% | 过早发生权重崩溃，过早收敛至局部伪高置信度分支 |
| 重采样控制 | 无重采样自适应更新 | ~91.8% | 粒子权重严重退化，有效样本量急剧萎缩至极值 |
| 噪声强度 $\sigma$ | $\sigma = 0.05$ (过小) | ~88.4% | 摄动幅度过弱，无法逃离确定性局部吸引子势阱 |
| 噪声强度 $\sigma$ | $\sigma = 0.3$ (最佳) | **98.0 ± 0.3%** | 在满足局部管收缩边界下实现最大化有效探索 |
| 噪声强度 $\sigma$ | $\sigma = 0.8$ (过大) | ~72.1% | 违反局部 Lipschitz 约束，频繁跃出稳定流形引发发散 |

### 关键发现
- **关闭 Oracle 鸿沟的能力**：在 Sudoku-Extreme 的测试集上，算法直接将准确率从 85.9% 提升至 98.0%，几乎 100% 捕获并选取了粒子云内部潜藏的最优解；特别是在确定性基线全部答错的 DF 子集上，Guided MAP 取得了 85.9% 的惊人表现（Oracle 理论上限为 86.0%），说明绝大多数失败并非模型“无法表示解”，而是确定性搜索“走错了路”。
- **无标签诊断工具的预警能力**：在 Maze-Hard 上，随机探索虽然同样发掘了超过 5% 的潜在求解余量（Oracle 达 90.9%），但 Guided MAP 最终与基线持平。作者提出的免标签引导散度上界（Q-spread bound）在不依赖真实标签的前提下，直接计算出 Maze-Hard 的粒子云标准差小于 0.04，从数学上推断出其权重质量转移率不足 0.5%，精准预测了引导失效；后续分析证实 Maze-Hard 的 Q-head 在训练期受多模最优路径的二值分类混淆而未能收敛。
- **Token 级熵作为极佳的拒识 / 可靠性指标**：由粒子云终端边际概率分布计算得到的归一化 Shannon 熵（以及沿轨迹路径累积的时间平均熵）对解答中的错误 Token 展现出极高区分度（AUROC 达 0.834）。通过设定拒识阈值（放弃熵最高的前 10% 样本），测试集求解准确率达到 100.0%，DF 失败集求解准确率达到 99.7%。

## 亮点与洞察
- **将启发式架构操作严格上升为贝叶斯路径测度理论**：巧妙地将深度循环网络中粗糙的“早停分类头”和“内部循环”重构成经典的费曼-卡茨（Feynman–Kac）非线性滤波与粒子系统，赋予了测试期计算分配扎实而优美的概率解释。
- **免标签先验诊断体系**：提出了包括局部管收缩稳定性（基于 Lipschitz 界的几何衰减）、引导头散度上界（Q-spread bound）以及路径熵收缩在内的完整诊断工具链，使得研究人员在无需真实标签且无需完整推理的情况下，就能前瞻性判断模型是否适合使用该测试期扩展机制。
- **训练加速与解耦扩展性**：在训练过程诊断中发现，由于 Q-head 是简单的二值分类器且收敛极快，在训练前期（仅需主模型 1/3 的训练步数）配合 Guided MAP 即可达到确定性模型完全收敛时的求解精度，这为未来设计独立轻量引导器解耦控制冻结基座提供了全新范式。

## 局限与展望
- **作者承认的局限**：方法高度依赖预训练导引头（Q-head）的学习质量。若导引头在某些具有全局约束敏感度极高（如迷宫中任意局部走偏导致路径全盘皆输）的任务上训练崩溃或平坦，算法将退化回无偏搜索而无法提取潜空间增益。
- **方法本身的潜在限制**：尽管粒子前向计算可高度并行，但粒子数 $S=16$ 依然带来了 16 倍的峰值 FLOPs 消耗；此外高维连续空间中的简单高斯扰动缺乏任务先验结构，在序列极长或连续动作规划场景中可能会导致探索效率下降。
- **改进与延伸方向**：引入更具结构化约束的专用引导模块（如符号逻辑求解器或外部轻量检验器作为组合势函数）；将这一连续潜变量粒子滤波框架拓展至自回归大语言模型（LLM）的隐状态思考（Latent Reasoning）与思维链束搜索（Beam Search / MCTS）结合中。

## 相关工作与启发
- **vs TRM / HRM (Jolicoeur-Martineau 2025; Wang et al., 2025)**：原方法采用单粒子确定性递归演化，容易陷入局部陷阱；本文在完全冻结其模型权重的前提下，将其扩展为包含随机扰动与重要性重采样的连续粒子滤波系统，且在参数极限下精确兼容原模型。
- **vs 测试期参数更新方法 (McGovern, 2025)**：后者通过测试期自监督损失进行梯度回传反向微调，不仅计算开销庞大且破坏了模型轻量不变性；本文无需梯度回传与网络更新，仅靠前向粒子传播与权重代数重加权即实现了更大幅度的效果跃升。
- **vs 大语言模型测试期计算扩展 (Twisted SMC / Zhao et al., 2024; Lightman et al., 2024)**：LLM 的测试期计算通常在离散 Token 空间采样多条长链并用 PRM 评估；本文则证明了在超小型循环模型的连续隐空间动力学中，通过连续随机摄动配合学习势函数，同样能以极低代价复现乃至超越大模型的测试期扩展红利。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ (将递归隐状态动态建模为费曼-卡茨流，赋予 Q-head 全新的贝叶斯倾斜含义，理论与形式极其漂亮)
- 实验充分度: ⭐⭐⭐⭐☆ (在数独极难集上表现惊艳且消融扎实，但验证任务主要集中于数独与迷宫等玩具级合成推理基准)
- 写作质量: ⭐⭐⭐⭐⭐ (数学推导严密自洽，理论界与实证现象对应极强，图表信息量密集)
- 价值: ⭐⭐⭐⭐☆ (为边缘微型模型低成本推理突破提供了行之有效的工具，对隐式推理及测试期计算扩展具有深刻启示)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Illusory Pattern Perception Drives Spurious Inference in Large Language Models](https://papernotes.org/NeurIPS2026/llm_reasoning/illusory_pattern_perception_drives_spurious_inference_in_large_language/)
- [\[NeurIPS 2026\] Confidence-Calibrated Inference Expansion for Evaluator-Guided Test-Time Reasoning](https://papernotes.org/NeurIPS2026/llm_reasoning/confidence_calibrated_inference_expansion_for_evaluator_guided_test_time_reasoni/)
- [\[NeurIPS 2026\] Parameter Exploration for RLVR via Variational Learning](https://papernotes.org/NeurIPS2026/llm_reasoning/parameter_exploration_for_rlvr_via_variational_learning/)
- [\[CVPR 2026\] ReLaX: Reasoning with Latent Exploration for Large Reasoning Models](../../CVPR2026/llm_reasoning/relax_reasoning_with_latent_exploration_for_large_reasoning_models.md)
- [\[NeurIPS 2026\] Are Your Reasoning Models Reasoning or Guessing? A Mechanistic Analysis of Hierarchical Reasoning Models](are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar.md)

</div>

<!-- RELATED:END -->
