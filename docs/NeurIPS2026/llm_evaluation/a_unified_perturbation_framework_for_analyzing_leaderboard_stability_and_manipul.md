---
title: >-
  [论文解读] A Unified Perturbation Framework for Analyzing Leaderboard Stability and Manipulation
description: >-
  [NeurIPS 2026][LLM评测][大语言模型评估] 基于影响函数与单步牛顿校正，统一对 Bradley-Terry 排行榜的增、删、翻转匹配及玩家移除进行扰动影响反向传播，实现对 Top-$k$、全局 Kendall's $\tau$ 与置信区间不确定性的稳定度审计与靶向操纵。 大语言模型（LLM）的开放式生成质量…
tags:
  - "NeurIPS 2026"
  - "LLM评测"
  - "大语言模型评估"
  - "Bradley-Terry 模型"
  - "影响函数"
  - "排行榜鲁棒性"
  - "操纵审计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/llm_evaluation/a_unified_perturbation_framework_for_analyzing_leaderboard_stability_and_manipul/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/llm_evaluation/a_unified_perturbation_framework_for_analyzing_leaderboard_stability_and_manipul/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# A Unified Perturbation Framework for Analyzing Leaderboard Stability and Manipulation

**会议**: NeurIPS 2026  
**arXiv**: [2605.15761](https://arxiv.org/abs/2605.15761)  
**OpenReview**: [https://openreview.net/forum?id=uUAHsLfCCm](https://openreview.net/forum?id=uUAHsLfCCm)  
**领域**: LLM评测  
**关键词**: 大语言模型评估, Bradley-Terry 模型, 影响函数, 排行榜鲁棒性, 操纵审计  
**网页版**: [https://papernotes.org/NeurIPS2026/llm_evaluation/a_unified_perturbation_framework_for_analyzing_leaderboard_stability_and_manipul/](https://papernotes.org/NeurIPS2026/llm_evaluation/a_unified_perturbation_framework_for_analyzing_leaderboard_stability_and_manipul/)  

## 一句话总结
基于影响函数与单步牛顿校正，统一对 Bradley-Terry 排行榜的增、删、翻转匹配及玩家移除进行扰动影响反向传播，实现对 Top-$k$、全局 Kendall's $\tau$ 与置信区间不确定性的稳定度审计与靶向操纵。

## 研究背景与动机
大语言模型（LLM）的开放式生成质量因高度主观而极难用单一绝对指标衡量，以 LMSYS Chatbot Arena 为代表的众包成对偏好评估与 LLM 评判机制已成为行业基准与模型选型的核心灯塔。这些平台依赖 Bradley-Terry (BT) 概率模型从胜负比拼数据中最大似然估计出潜能技能值 $\theta$。然而，近年来这类基准的可靠性遭遇严峻质疑：剔除极少量投票即颠覆头部名次、虚假投票注入刷榜、LLM 裁判被欺骗，以及模型退役或选择性披露所引发的“排行榜幻觉”，使得行业默认的“排名稳定反映真实能力”假设面临系统性破裂。

这种评估信任危机的深层矛盾在于，现有审计与操纵研究往往割裂地看待单一扰动行为（例如仅测试删减数据或仅针对单点排名的刷榜算法），缺乏系统性的数学工具来刻画不同结构化数据扰动如何在多种下游评估目标（如局部 Top-$k$ 截断、全榜单全局一致性、参数统计置信区间）之间传播与放大。这使得排行榜主办方无法定量审计数据漏洞，也无法有效权衡防御性主动采样的效率。

本文的核心切入点是将数据集修改视作结构化干预，将经验损失估计器的一阶/二阶影响函数向多种下游目标标量泛函进行链式传播。**核心 idea：构建统一的影响函数扰动框架，将删除（Drop）、添加（Add）、翻转（Flip）三类匹配级操作与模型级移除（Player Removal）统一形式化，通过一阶影响传播与单步牛顿（1sN）曲率修正，解耦扰动动作与下游目标（Top-$k$ 差值、全局 Kendall's $\tau$、Fisher 信息置信区间），实现全方位的排行榜脆弱性审计与更高效的靶向操纵与主动方差缩减。**

## 方法详解

### 整体框架
该框架的核心流程包括：首先将成对胜负与平局数据编码为对称的二元 Directed Block 输入并拟合加权 Bradley-Terry M-估计器；随后针对具体下游审计目标（技能分差 $f_{\text{gap}}$、平滑秩相关 $f_{\tau,T}$ 或局部 Fisher 逆信息置信区间 $f_{\text{CI}}$）推导显式梯度；进而计算三种原子匹配扰动（Drop / Add / Flip）或玩家级整组删除的一阶影响得分，并利用单步牛顿法（1sN）结合 Sherman-Morrison 杠杆值修正局部曲率；最后贪心选取最高影响的样本执行高效审计评估或主动采样。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["成对偏好数据集 D<br/>对称双行 Directed Block 编码"] --> B["加权 Bradley-Terry M-估计器<br/>拟合参数 θ 与 Hessian 矩阵 H"]
    B --> C["定义下游审计目标 f(θ, w)<br/>Top-k 差值 / Kendall-τ / CI 方差代理"]
    C --> D["匹配级动作影响函数展开<br/>Drop (删) / Add (增) / Flip (翻转)"]
    D --> E["单步牛顿曲率校正 (1sN)<br/>杠杆项 h_n 缩放抵消有限步长漂移"]
    E --> F["结构化玩家级移除拓展<br/>分组一阶聚合与保留子集牛顿更新"]
    F --> G["双重应用场景<br/>脆弱性审计 / 靶向操纵与主动去噪"]
```

### 关键设计

**1. 统一影响函数与下游目标链式传播：解耦扰动形式与评估准则**
传统数据归因多关注参数敏感性，本文将其延伸到具体的榜单决策统计量。设每个比较为 $z_n=(x_n, y_n)$，其中 $x_n = e_{i_n} - e_{j_n}$，权重向量为 $w \in \mathbb{R}^N$。加权 BT 估计量为 $\hat{\theta}(w) = \arg\min_{\theta: \theta_1=0} \sum_{n=1}^N w_n \ell(z_n; \theta)$。利用 M-估计器的影响函数，权重变化对潜能参数的一阶影响为 $\partial\hat{\theta}(w)/\partial w_n\mid_{w=\mathbf{1}} = -H^{-1} g_n$。对于任意标量目标泛函 $f(\hat{\theta}(w), w)$，其在样本 $n$ 处的总影响由参数隐式路径与权重显式路径复合而成：

$$\mathcal{I}_n^{(f)} := \nabla_\theta f(\hat{\theta}(w), w)^\top \left(-H^{-1} g_n\right) + \frac{\partial f(\hat{\theta}(w), w)}{\partial w_n}$$

对于 Top-$k$ 边界分差 $f_{\text{gap}}(\theta) = \theta_i - \theta_j$ 与基于双曲正切软化的全局 Kendall's $\tau$ 代理 $f_{\tau,T}(\theta;\pi) = \frac{2}{M(M-1)}\sum_{a<b} s_{ab} \tanh\left(\frac{\theta_a - \theta_b}{T}\right)$，显式导数项为零；而对于基于局部 Fisher 信息倒数构建的玩家置信区间方差代理 $f_{\text{CI-player}}(m, w) = \hat{\rho}_m^{-2}(w) = \left(\sum_{j\neq m} w_{mj} v_{mj}\right)^{-1}$，其权重显式导数项为非零，直接反映了观测连边对局部精度的结构性锚定。

**2. 有限步长动作空间与单步牛顿校正：控制有限扰动的曲率漂移**
实际榜单操纵或剔除并非无穷小扰动，而是整数步长的样本增删。框架将动作严格拆解为三种原子操作：Match Dropping（令 $w_n: 1 \to 0$）、Match Addition（候选样本 $w_{\text{new}}: 0 \to 1$）以及 Outcome Flipping（反转胜负，等价于同时删旧加新）。由于增删单个匹配会导致局部 Hessian 产生秩一（Rank-1）扰动 $\Delta H = \pm v_n x_n x_n^\top$，作者应用 Sherman-Morrison 公式引入样本杠杆值 $h_n = v_n x_n^\top H^{-1} x_n$（其中 $v_n = p_n(1-p_n)$ 为伯努利方差），对一阶影响进行单步牛顿（1sN）校正：

$$\Delta \hat{\theta}_{n, \text{1sN}}^{\text{drop}} = \frac{-r_n H^{-1} x_n}{1 - h_n}, \qquad \Delta \hat{\theta}_{c, \text{1sN}}^{\text{add}} = \frac{r_c H^{-1} x_c}{1 + h_c}$$

其中残差 $r_n = y_n - p_n$。对于翻转（Flip）操作，因特征 $x_n$ 不变而仅标签反转，其局部 Hessian 保持不变，无需杠杆项修正。1sN 校正极大地避免了贪心选取多步扰动时每一步均需重新拟合凸优化的巨大开销，同时大幅抑制了传统一阶影响函数的累积发散。

**3. 玩家级结构化移除与组牛顿修正：量化模型退役的榜单重洗**
模型退役或选择性下线会导致所有关联比拼 $\mathcal{G}_m = \{n: z_n \text{ 包含玩家 } m\}$ 被成批抹除。单样本杠杆修正失效，作者为此推导了组影响（Grouped Influence）与保留子集上的二次牛顿校正。先通过一阶组梯度更新参数初值 $\theta_{\mathcal{G}}^{(1)} = \hat{\theta} - H^{-1} \sum_{n \in \mathcal{G}} s_n$，随后在剔除该模型后的保留比较集 $\mathcal{K} = \{1,\dots,N\}\setminus \mathcal{G}$ 上计算保留得分方程 $S_{\mathcal{K}}(\theta_{\mathcal{G}}^{(1)})$ 与保留 Hessian 矩阵 $H_{\mathcal{K}}(\theta_{\mathcal{G}}^{(1)})$，实施单次组牛顿修正：

$$\theta_{\mathcal{G}}^{(2)} = \theta_{\mathcal{G}}^{(1)} + H_{\mathcal{K}}(\theta_{\mathcal{G}}^{(1)})^{-1} S_{\mathcal{K}}(\theta_{\mathcal{G}}^{(1)})$$

该机制使得审计系统能够直接预估“某开源模型因协议或版本更迭下架”对剩余模型相对次序及 Top-10 成员身份引发的全局连锁扰动。

## 实验关键数据

### 主实验
论文在 Chatbot Arena 55k、Arena LLM-Judges、MT-Bench、Vision Arena、WebDev Arena 以及 NBA Top-50、ATP Top-10 等 7 个数据集上评估了翻转或删除极少量数据对 Top-1 易主的影响，并构建了综合鲁棒性得分 $R_{\text{all}} = \frac{1}{3}(R_{\text{Top-1}} + R_{\text{CI}} + R_\tau)$。

| 数据集 | 样本总量 | Top-1 易主需 Drop 数 (占比) | Top-1 易主需 Flip 数 (占比) | 综合鲁棒性得分 $R_{\text{all}}$ | 结论判定 |
|---|---|---|---|---|---|
| Arena 55k | 57,477 | 5 (0.01%) | 3 (0.01%) | 0.656 | 极度脆弱 |
| Arena LLM-Judges | 49,938 | 9 (0.02%) | 6 (0.01%) | 0.656 | 极度脆弱 |
| MT-Bench | 3,355 | 92 (2.74%) | 46 (1.37%) | **0.662** | 最为稳健 |
| NBA Top-50 | 109,892 | 24 (0.02%) | 15 (0.01%) | 0.659 | 密集大图局部敏感 |
| ATP Top-10 | 278 | 6 (2.16%) | 3 (1.08%) | 0.452 | 稀疏图全局极脆弱 |
| Vision Arena | 29,849 | 50 (0.17%) | 25 (0.08%) | 0.657 | 脆弱 |
| WebDev Arena | 10,501 | 179 (1.70%) | 12 (0.11%) | 0.455 | 稀疏度高脆弱 |

### 消融与对照实验
针对最具代表性的 Chatbot Arena 55k，下表对比了点估计反转与严格置信区间分离（CI-aware，要求挑战者的置信下界完全超过原在位者的置信上界）所需动作数，以及定向缩小目标模型置信区间的采样效率对比。

| 评估维度 / 任务设定 | 贪心影响函数法 (本文) | 启发式/随机基线 (Arena Active / Random) | 动作成本差异 / 说明 |
|---|---|---|---|
| Top-22 边界点估计反转 (Drop) | 2 次 (0.00%) | 随机扰动 > 5% 预算无响应 | 极易通过微小针对性删改产生名次漂移 |
| Top-22 严格 CI 隔离反转 (Drop) | 19 次 (0.03%) | 随机扰动 > 5% 预算无响应 | 严格统计检验使操纵成本增加约 9.5 倍 |
| 目标模型 CI 方差缩减 %$\Delta \text{CI}$ (12 步 Add) | **-0.72% $\pm$ 0.22%** | Arena Active: -0.54% / Random: -0.01% | 影响引导采样显著优于 Arena 官方方差采样 |
| 榜首最高影响模型移除 (Drop all matches) | 导致 28 个模型位移，最大变动 10 名 | 改变 5 个 Top-10 成员身份 (占比仅移除 6.2% 比赛) | 证实模型下架对榜单具有剧烈系统性冲击 |

### 关键发现
- **sub-1% 甚至几场比拼足以撼动榜首**：在主流 50k+ 规模的众包与 LLM 评判竞技场上，仅需翻转 3~6 场比赛（占总量约 0.01%）即可使 Top-1 易主；即使加入严格的 95% 置信区间重叠校验，所需的针对性干预预算依然远低于总样本量的 0.1%。
- **操作效能层级分明**：在改变名次与破坏全局秩相关 $\tau$ 方面，翻转（Flip）最具杀伤力，删除（Drop）次之，添加（Add）最为保守；但在防御性地压缩统计不确定性（Trace Uncertainty）时，基于影响导向的样本添加（Add）效率是随机增加样本的数十倍，并持续优于 Chatbot Arena 现行基于经验方差的 Active 采样策略。
- **专家标注与图密度决定全局鲁棒性**：由 58 位高水平专家标注的 MT-Bench 在综合抗扰动得分上最高（0.662），而连接极为稀疏的垂直领域榜单（如 WebDev Arena、ATP Top-10）在遭受微量扰动时 Kendall's $\tau$ 发生雪崩式下降（ATP 跌至接近 0）。

## 亮点与洞察
- **审计与操纵的对偶统一**：将攻击者的对抗性操控（如 Omni-rigging）与防守方的稳定性审计及主动采样置于完全相同的目标影响函数形式下，揭示出“最易被攻击破坏的比拼，恰好是主动采样最能消除不确定性的样本”。
- **Sherman-Morrison 曲率杠杆的巧妙复用**：在 Bradley-Terry 框架中引入逻辑回归诊断学中的单步牛顿校正，以极低的秩一代数更新弥补了一阶泰勒展开对有限离散干预的曲率失真，使全库贪心搜索免于重复重拟合的沉重计算负担。

## 局限与展望
- **局部一阶近似在大预算下的误差累积**：尽管 1sN 缓解了曲率偏差，但在连续施加百步以上的扰动时，模型真实参数轨迹与未更新 Hessian 之间的泰勒近似残差依然会放大。
- **未建模上下文与提示级耦合**：当前的 M-估计器假设比拼独立同分布，未考虑实际 Arena 中同一 Prompt 被多次复用、单一用户投票序列自相关以及 LLM 评判特有的长度偏见与位置偏见。

## 相关工作与启发
- **vs. Huang et al. (ICLR 2026)**：Huang 等人首次将影响函数用于 LLM 榜单的数据删除脆弱性分析；本文将其推广至增、删、翻转的全套动作空间，并系统性纳入了置信区间不确定性目标与模型退役场景。
- **vs. Min et al. (ICML 2025) Omni-rigging**：Min 等人提出了贪心式 Elo 刷榜策略；本文在相同在线数据流设定下，利用动态边界影响函数指导操纵决策，达成相同名次提升所需的干预动作数减少了约 19%。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次建立统一的 BT 排行榜扰动影响函数数学框架，涵盖三类动作与三大目标。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 7 个横跨 LLM 众包、机器裁判与真实体育的真实基准，兼具点估计与严格置信区间分析。
- 写作质量: ⭐⭐⭐⭐⭐ 数学推导严谨自洽，附录补充了详尽的 1sN 与组牛顿证明细节。
- 价值: ⭐⭐⭐⭐⭐ 为大模型评测社区的公信力建设提供了不可或缺的量化审计工具与防御指引。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] How Hard is it to Rig a Benchmark? A Social Choice Analysis of Leaderboard Robustness](https://papernotes.org/NeurIPS2026/llm_evaluation/how_hard_is_it_to_rig_a_benchmark_a_social_choice_analysis_of_leaderboard_robust/)
- [\[ACL 2025\] Learning to Align Multi-Faceted Evaluation: A Unified and Robust Framework](../../ACL2025/llm_evaluation/learning_to_align_multi-faceted_evaluation_a_unified_and_robust_framework.md)
- [\[NeurIPS 2025\] Words That Unite The World: A Unified Framework for Deciphering Central Bank Communications Globally](../../NeurIPS2025/llm_evaluation/words_that_unite_the_world_a_unified_framework_for_deciphering_central_bank_comm.md)
- [\[AAAI 2026\] Gaming the Answer Matcher: Examining the Impact of Text Manipulation on Automated Judgment](../../AAAI2026/llm_evaluation/gaming_the_answer_matcher_examining_the_impact_of_text_manipulation_on_automated.md)
- [\[NeurIPS 2026\] A Semantic-Sampling Framework for Evaluating Calibration in Open-Ended Question Answering](https://papernotes.org/NeurIPS2026/llm_evaluation/a_semantic-sampling_framework_for_evaluating_calibration_in_open-ended_question_/)

</div>

<!-- RELATED:END -->
