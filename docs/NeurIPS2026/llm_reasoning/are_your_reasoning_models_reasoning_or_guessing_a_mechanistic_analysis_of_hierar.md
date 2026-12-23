---
title: >-
  [论文解读] Are Your Reasoning Models Reasoning or Guessing? A Mechanistic Analysis of Hierarchical Reasoning Models
description: >-
  [NeurIPS 2026][Reasoning][隐空间推理] 本文通过对分层推理模型（HRM）的隐空间轨迹进行机械可解释性分析，揭示了其本质上是在“猜测”不动点而非渐进推理的动力学机制，进而提出数据增强、输入扰动和模型自举策略，将极难数独准确率从 55.0% 提升至 96.9%。 基于显式思维链（CoT）或强化学习的推理…
tags:
  - "NeurIPS 2026"
  - "Reasoning"
  - "隐空间推理"
  - "机械可解释性"
  - "不动点假设"
  - "虚假吸引子"
  - "推理时缩放"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_reasoning/are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_reasoning/are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Are Your Reasoning Models Reasoning or Guessing? A Mechanistic Analysis of Hierarchical Reasoning Models

**会议**: NeurIPS 2026  
**arXiv**: [2601.10679](https://arxiv.org/abs/2601.10679)  
**OpenReview**: [https://openreview.net/forum?id=GL0HgZuYCW](https://openreview.net/forum?id=GL0HgZuYCW)  
**代码**: [https://github.com/renrua52/hrm-mechanistic-analysis](https://github.com/renrua52/hrm-mechanistic-analysis)  
**领域**: Reasoning  
**关键词**: 隐空间推理, 机械可解释性, 不动点假设, 虚假吸引子, 推理时缩放  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_reasoning/are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar/](https://papernotes.org/NeurIPS2026/llm_reasoning/are_your_reasoning_models_reasoning_or_guessing_a_mechanistic_analysis_of_hierar/)  

## 一句话总结
本文通过对分层推理模型（HRM）的隐空间轨迹进行机械可解释性分析，揭示了其本质上是在“猜测”不动点而非渐进推理的动力学机制，进而提出数据增强、输入扰动和模型自举策略，将极难数独准确率从 55.0% 提升至 96.9%。

## 研究背景与动机
基于显式思维链（CoT）或强化学习的推理大模型在 token 级别展开逐步推理，但近期研究表明即使顶尖模型在极端复杂的逻辑任务（如 Sudoku-Extreme 与复杂迷宫）上也常遭遇 0% 成功率的彻底失败。作为一种突破 token 长度与自回归瓶颈的新范式，分层隐空间推理模型（Hierarchical Reasoning Model, HRM）通过在外层循环中反复递归调用内部变换模块，在隐空间中动态延展推理深度，成功在此类高难度逻辑基准上取得了高达 55% 的卓越表现，断崖式领先于传统的语言模型。

然而，现有研究对 HRM 为什么能成功、其内部递归状态到底如何演化缺乏深入的机理认知，通常将其假设为类似人类 System-2 思维的“渐进式求精过程”；同时，HRM 理论证明赖以成立的“不动点假设”（即找到正确解后隐状态保持恒定不再漂移）在实践中是否真正成立也从未被严格检验。研究者在测试中意外发现，HRM 面对甚至只缺失一个格子的极简数独时也会发生诡异的推理失败，这种理论与实践的严重脱节暴露了现有隐空间推理范式底层认知的空白。

本文的核心切入点是通过主成分分析（PCA）等几何动力学工具直观解构隐状态轨迹，探明 HRM 到底是在严谨推导还是盲目猜测。**核心 idea：HRM 的递归本质上是在隐空间中离散地“猜测”不动点而非连续细化解，其性能瓶颈源于违反不动点稳定性以及被局部假局部极小值（虚假吸引子）捕获；通过多难度数据混合恢复不动点属性，并在输入空间与参数空间引入受控扰动放大有效猜测次数，即可系统性突破隐空间推理的局部陷阱。**

## 方法详解

### 整体框架
分层推理模型 HRM 在每个前向传播中通过输入网络 $f_I$ 将原始问题 $x$ 映射为嵌入 $\tilde{x} = f_I(x; \theta_I)$，维护隐状态 $z^i$（初始化为固定向量 $z^0$），并经过 $M$ 个分段（segment）模块 $\mathcal{F}$ 递归演化：$z^{i+1} = \mathcal{F}(z^i, \tilde{x}; \theta)$。内部采用单步梯度（one-step gradient）截断 BPTT 计算图以实现深度缩放，最后由输出头预测解答 $\hat{y} = f_O(z^M; \theta_O)$ 并由自适应计算时间（ACT）机制判定是否提前终止。

针对 HRM 易陷入虚假吸引子与极简题目不稳定的问题，Augmented HRM 框架系统集成了面向训练阶段的数据混合（Data Mixing），以及面向推理阶段的多角度视角扰动（Token Relabeling）和模型参数扰动（Model Bootstrapping），通过集成与多数投票实现猜测空间的尺度扩展。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["输入难题样本 x"] --> Aug["数据混合增强<br/>构造不同完备度样本注入隐式曲率"]
    Aug --> Train["单步梯度循环训练<br/>深度解耦优化 ℱ(z, x)"]
    Train --> Infer["推理阶段扰动集成"]
    Infer --> Relabel["输入空间等价变换<br/>符号重排保持语义拓扑不变"]
    Infer --> Bootstrap["参数空间检查点自举<br/>提取同Run不同步数模型权重"]
    Relabel & Bootstrap --> Seg["隐状态递归迭代<br/>跳出能量势垒与虚假吸引子"]
    Seg --> Halt{"ACT机制判定<br/>是否收敛并提前退出"}
    Halt -->|已收敛| Vote["有效路径多数投票"]
    Halt -->|超长发散| Drop["标记失败截断"]
    Vote --> Out["最终求解预测 y_hat"]
```

### 关键设计

**1. 数据混合增强：恢复不动点稳定性与轨迹对称性**
单步梯度将各个递归分段解耦为独立的单步预测任务，由于训练集全部为极度困难的数独全集，模型只学习了“从极高噪声状态直接跳跃到干净解”，缺乏维持中间平滑过渡状态的显式监督，导致其在遇到几乎完整的谜题（如仅缺 1 格）时无法保持不动点 $z^* = \mathcal{F}(z^*, \tilde{x}; \theta)$，而是在后续 segment 中发生错误漂移甚至全盘崩溃。为弥补这一缺失的稳定性隐式课程，该设计针对训练集中的每个样本随机揭示一部分未知位置生成简化副本，使得模型在不同难度梯度的输入混合训练下显式学会“已解状态保持不变”的闭环约束。实验证实，数据混合不仅将基线准确率由 55.0% 提升至 59.9%，并彻底杜绝了极简样本上的漂移故障，还使得相同掩码拓扑的不同样本在隐空间呈现高度对称的泛化轨迹。

**2. 隐空间推理动力学诊断：顿悟与虚假吸引子捕获**
通过对单样本逐 step 损失轨迹分析，论文否定了“推理模型通过递归步数累积渐进逼近解”的传统假设，揭示了单样本误差在长时间高位徘徊后突然降为零的“顿悟（Grokking）”现象。进一步将轨迹投影到前两个主成分平面后，研究归纳出四种推理模式：平凡成功（初始化即临近解，数步收敛）、非平凡成功（在前序固定点盘旋后突然发生正交跃迁收敛到真解）、平凡失败（隐状态在无结构区域发散振荡）、非平凡失败（隐状态收敛到一个伴随高预测误差的虚假不动点并永久受困）。这证明 HRM 并不是在推理，而是在有限步内随机“猜测”候选不动点。

**3. 启发式冲突能量函数：刻画假不动点的局部极小值势垒**
为了形式化解释为什么 HRM 会长期困于非真实解且缺乏逃逸动机，作者定义了一个无监督的规则冲突能量函数 $\mathcal{E}(\hat{y})$。该函数在不依赖真实标签的前提下，统计预测结果在行 $r(\hat{y})$、列 $c(\hat{y})$ 和九宫格 $b(\hat{y})$ 中各数字 $d \in \{1,\dots,9\}$ 的重复违规惩罚：
$$\mathcal{E}(\hat{y}) = \sum_{u \in \{r(\hat{y}), c(\hat{y}), b(\hat{y})\}} \sum_{d=1}^{9} \operatorname{ReLU}\bigl(\operatorname{count}(d, u) - 1\bigr)$$
对竞争吸引子之间的 PCA 平面进行该指标投影后发现，虚假不动点在几何上恰好对应 $\mathcal{E}$ 的浅层局部极小值；在虚假吸引子与真实吸引子之间横亘着一条能量先升后降的势垒，导致基于局部收缩的隐式动力学极易被引力域锁死，构成了制约模型准确率的关键瓶颈。

**4. 猜测次数缩放：输入等价扰动与参数空间模型自举**
直接在隐状态空间添加随机高斯噪声会瞬间破坏连续特征的语义连贯性，因此方案采用两类正交的间接扰动来增加有效猜测采样次数：输入端采用符号重排变换（Token Relabeling），利用神经网络将 token 视为离散独立嵌入且天然缺乏代数置换等价先验的特性，将输入数独进行保真数字符号重排输入模型并反变换还原，从而诱导不同的初始搜索轨迹；参数端采用模型自举（Model Bootstrapping），从训练后半程每隔 1000 步挑选 10 个验证集损失相近但优化路径微异的 checkpoint 组成异质集成。推理时各分支结合 ACT 机制，仅保留正常终止的有效解并进行多数投票，本质上以极低代价实现了隐空间采样的“猜测次数缩放”。

### 损失函数 / 训练策略
训练采用深度监督（Deep Supervision）与单步梯度截断机制。对每个分段 $i$ 的输出 $\hat{y}^i = f_O(z^i, \tilde{x}; \theta_O)$ 计算交叉熵损失 $L^i = l(\hat{y}^i, y)$，梯度在反向传播时仅回传到第 $i$ 分段的内部参数，截断 $z^i$ 传递给 $z^{i-1}$ 的历史梯度图，将 $O(T^2)$ 的 BPTT 计算复杂度严格压缩至 $O(T)$。在结合数据混合策略后，模型在极端困难样本与带掩码的各级简化样本之间按 1:1 比例混合训练，强制规范隐空间流动向量在接近合法解时收敛于零导数。

## 实验关键数据

### 主实验
在代表高难度离散推理的 Sudoku-Extreme 与路径规划 Maze-Hard 评测集上，Augmented HRM 相比原始 HRM 基线及现有开源大模型取得了决定性优势。

| 数据集 | 评测指标 | 本文 (Augmented HRM) | 原版 HRM 基线 | 提升 / 对比基线 |
|---|---|---|---|---|
| Sudoku-Extreme | 精确解率 (Accuracy) | **96.9%** | 55.0% | +41.9% (vs o3-mini/R1 的 0.0%) |
| Maze-Hard (30×30) | 精确解率 (Accuracy) | **93.3%** | 74.5% | +18.8% |

### 消融实验
在 Sudoku-Extreme 任务上系统消融各扰动策略及数据混合技术对破解局部不动点陷阱的贡献：

| 配置 | 精确匹配率 (%) | 相比前序变化说明 |
|---|---|---|
| Vanilla HRM Baseline | 55.0% | 原始单一模型单次前向通过 |
| + Bootstrap (模型自举) | 64.2% | 利用训练随机性集成 10 个相邻 checkpoint (+9.2%) |
| + Relabel (输入重排扰动) | 73.2% | 9 组等价变换多数投票 (+18.2%) |
| + Bootstrap + Relabel | 85.4% | 输入与参数双重扰动集成 (+30.4%) |
| + Data Mixing (数据混合) | 59.9% | 恢复不动点属性，彻底修复单格简单样本崩溃 |
| + Data Mixing + Bootstrap | 79.3% | 数据混合配合模型自举集成 |
| + Data Mixing + Relabel | 78.4% | 数据混合配合输入变换多数投票 |
| **+ All (Augmented HRM)** | **96.9%** | 全模块集成，达成 SOTA |

在 Maze-Hard 数据集上的消融表现：

| 配置 | 精确匹配率 (%) | 说明 |
|---|---|---|
| Baseline | 74.5% | 原始 HRM 迷宫求解率 |
| + Bootstrap | 92.1% | 参数扰动显著缓解不动点漂移 (+17.6%) |
| + Relabel (起终点对调) | 76.7% | 迷宫逆向搜索带来轻微增益 (+2.2%) |
| **+ All (Augmented HRM)** | **93.3%** | 综合提升 18.8 个百分点 |

### 关键发现
- 单一技术中，输入重排（Relabeling）带来的单项增益最高（+18.2%），证明 HRM 对输入表征的置换敏感度极高，输入扰动有效提供了完全异质的隐空间起点。
- 相同训练 run 下相隔仅 1000 步的相邻 checkpoint 表现出极强的解空间互补性，推翻了“后序最强模型涵盖前序弱模型全部能力”的传统假设。
- 在 Maze-Hard 任务中，成功轨迹普遍非常短（几乎在极早期 step 即可找到答案），主要失败归咎于不动点漂移导致后期答案损坏；而 Sudoku-Extreme 则深刻受困于虚假吸引子诱导的长时间停滞。

## 亮点与洞察
- **顿悟机制的微观动力学证伪**：推翻了隐式推理逐步逼近的平滑假设，揭示平均损失的平滑下降只是群体均值假象，单样本实质上是在高误差平台期与零误差吸引子之间的离散跃迁。
- **将“猜测”转化为新的缩放维度**：确立了在模型参数量和训练数据量之外，通过无损推理扰动扩展“猜测次数（guess attempts）”作为提升递归隐空间推理上限的低成本新轴线。
- **物理视角的能量势垒映射**：引入无监督冲突度量清晰勾画了真实吸引子与虚假不动点之间的几何鞍点，为未来基于能量引导的隐式修正算法提供了重要基石。

## 局限与展望
- **计算开销换精度**：输入变换和自举集成依赖多次前向循环与 ACT 判定，虽然通过多数投票大幅提升了最终正确率，但成倍增加了推理阶段的浮点计算开销。
- **等价扰动的任务特异性**：符号重排和起终点对调强依赖于具体任务的离散代数对称性或几何拓扑，在非结构化自由文本等通用自然语言推理场景下的泛化设计仍待探索。
- **缺乏显式逃逸动力机制**：当前方法主要依赖外部扰动寻找不同起点，网络内部仍未建立起感知局部能量陷阱并主动向正交方向施加脉冲跳出势垒的自省能力。

## 相关工作与启发
- **vs Vanilla HRM (Wang et al., 2025a)**: 原作通过理论不动点假设推导单步梯度并展示深度缩放潜力，但遗漏了不动点在简易样本上的崩溃与虚假吸引子陷阱；本文通过力学可解释性打补丁，无需修改网络参数量即实现性能质的飞跃。
- **vs Tiny Recursive Model (Jolicoeur-Martineau, 2025)**: TRM 通过强化递归外循环实现了 87.4% 的准确率，但牺牲了推理深度的灵活可缩放性；本文在保持 HRM 原始优雅架构和单步梯度特性的前提下，达到了更高的 96.9% 准确率。
- **vs LLM CoT 与 Pass@k (Chen et al., 2021)**: LLM 多轮采样的随机性源自 softmax 输出概率采样，各路径本质重合度较高；本文的扰动针对确定性递归系统的不同参数域与输入嵌入流形，实现了具有确定性拓扑差异的隐空间多路径探索。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从动力学系统与不动点破缺角度剖析隐空间推理模型的微观机制，视角极为深刻。
- 实验充分度: ⭐⭐⭐⭐⭐ 深入可视化隐状态轨迹，严谨归纳四种模式，并在高难数独和迷宫基准上呈现了详实的消融证据。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑层层推进，从极简样本反直觉崩溃出发引导出系统性诊断与策略，论述极其流畅清晰。
- 价值: ⭐⭐⭐⭐⭐ 彻底澄清了递归推理模型“在猜还是在推”的学术争论，为下一代连续隐空间推理架构设计指明了关键突破方向。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] A Mechanistic Analysis of Looped Reasoning Language Models](a_mechanistic_analysis_of_looped_reasoning_language_models.md)
- [\[NeurIPS 2026\] Do Latent-CoT Models Think Step-by-Step? A Mechanistic Study on Sequential Reasoning Tasks](do_latent_cot_models_think_step_by_step_a_mechanistic_study_on_sequential_reason.md)
- [\[NeurIPS 2026\] Boosting Inference with Guided Reasoning: Stochastic Exploration for Recursive Models](boosting_inference_with_guided_reasoning_stochastic_exploration_for_recursive_mo.md)
- [\[NeurIPS 2026\] Inside the Loop: A Mechanistic Study of Weight-Tied Transformers on Depth-Bound Algorithmic Tasks](https://papernotes.org/NeurIPS2026/llm_reasoning/inside_the_loop_a_mechanistic_study_of_weight_tied_transformers_on_depth_bound_a/)
- [\[NeurIPS 2026\] Convex Compositional Reasoning Models](https://papernotes.org/NeurIPS2026/llm_reasoning/convex_compositional_reasoning_models/)

</div>

<!-- RELATED:END -->
