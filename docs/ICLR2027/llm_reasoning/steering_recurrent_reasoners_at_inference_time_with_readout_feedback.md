---
title: >-
  [论文解读] Steering Recurrent Reasoners at Inference Time with Readout Feedback
description: >-
  [ICLR 2027][Reasoning][循环推理模型] 本文提出不重训模型的闭环推理时干预方法 Readout Feedback（RoFB），将循环推理模型每步的中间读出概率转化为潜空间 token 间的排斥耦合力，在 AKOrN、ItrSA++、TRM 与 Sudoku、Maze 的 6 组模型-任务配对中于 4 组取得超越更长步数与多轨迹投票基线的显著提升。
tags:
  - "ICLR 2027"
  - "Reasoning"
  - "循环推理模型"
  - "推理时控制"
  - "读出反馈"
  - "潜空间聚类"
  - "测试时计算"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_reasoning/steering_recurrent_reasoners_at_inference_time_with_readout_feedback/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_reasoning/steering_recurrent_reasoners_at_inference_time_with_readout_feedback/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Steering Recurrent Reasoners at Inference Time with Readout Feedback

**会议**: ICLR 2027  
**arXiv**: [2608.24136](https://arxiv.org/abs/2608.24136)  
**OpenReview**: [https://openreview.net/forum?id=uGG2zuJPp4](https://openreview.net/forum?id=uGG2zuJPp4)  
**领域**: LLM 推理  
**关键词**: 循环推理模型, 推理时控制, 读出反馈, 潜空间聚类, 测试时计算  
**网页版**: [https://papernotes.org/ICLR2027/llm_reasoning/steering_recurrent_reasoners_at_inference_time_with_readout_feedback/](https://papernotes.org/ICLR2027/llm_reasoning/steering_recurrent_reasoners_at_inference_time_with_readout_feedback/)  

## 一句话总结
本文提出不重训模型的闭环推理时干预方法 Readout Feedback（RoFB），将循环推理模型每步的中间读出概率转化为潜空间 token 间的排斥耦合力，在 AKOrN、ItrSA++、TRM 与 Sudoku、Maze 的 6 组模型-任务配对中于 4 组取得超越更长步数与多轨迹投票基线的显著提升。

## 研究背景与动机
循环推理模型（recurrent reasoning models）通过反复复用同一组参数块迭代更新潜状态，将测试时计算显式暴露为循环步数。无论是面向语言模型的循环深度架构，还是面向组合推理的紧凑模型——如基于振子动力学的 AKOrN、双层迭代自注意力模型 ItrSA++，以及紧凑分层模型 TRM——都在 Sudoku、Maze 与 ARC-AGI 等结构化推理基准上展现了强劲表现。然而，现有的推理时扩展手段几乎都是被动利用这种迭代结构：要么拉长循环步数 $T_{\text{eval}}$，要么从多个随机初值采样 $K_{\text{vote}}$ 条轨迹并按最低势能或最低熵（confidence-based voting）择优。

这种被动策略存在明确瓶颈：单条轨迹一旦落入错误的动力学吸引域，单纯延长步数只会饱和或原地停滞；而多轨迹投票的计算量随候选数近似线性增长，且对采用固定学习初值的模型（如 TRM）根本无法使用。与此同时，作者在观察 AKOrN 的推理轨迹时发现了一个关键几何现象：当模型尚未解出谜题时，所有空白格的潜表示高度趋同（余弦相似度接近 1.0）、读出熵居高不下；而一旦轨迹命中正确答案，潜空间中的 token 会按预测类别自发分化成簇——同类 token 紧致对齐，异类 token 彼此拉开。现有推理方式完全忽略了轨迹内部每一步已经暴露出的中间读出信息。

由此引出一个自然问题：能否在不修改任何模型权重的前提下，在推理过程中实时读取模型自身的中间概率分布，主动引导潜状态向“类间分离”的几何结构演化？**核心 idea：提出 Readout Feedback（RoFB），在每一步循环更新中将空白格 token 之间的读出概率分歧转化为流形切空间上的排斥耦合力，并配合预热与最大熵门控形成闭环控制，在几乎不增加推理开销的情况下释放冻结循环推理模型的潜能。**

## 方法详解

### 整体框架
RoFB 面向一类通用的循环推理模型：输入嵌入 $\varphi$ 将原始离散序列映射为固定条件嵌入，循环模块 $R$ 在紧流形 $\mathcal{M}$（如超球面或乘积球面）上迭代更新潜状态，最后由读出头 $\psi$ 经 softmax 输出逐 token 类别概率。RoFB 不改动任何训练权重，而是在常规循环更新旁接入一条闭环反馈支路：在满足门控条件时，读取当前潜状态经冻结读出头得到的概率分布，计算空白格 token 间的排斥耦合矩阵，将其映射为切空间反馈力叠加回潜状态动力学，再投影回流形进入下一步迭代。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["当前潜状态 + 输入嵌入"] --> B["常规循环更新<br/>AKOrN / ItrSA++ / TRM"]
    A --> C["冻结读出头<br/>计算各 token 概率分布"]
    C --> D["读出分歧排斥耦合<br/>仅作用于空白格 token"]
    C --> E["预热与最大熵门控<br/>不确定时开启、高置信收敛时减弱"]
    D --> F["切空间投影与流形适配<br/>按架构注入速度项或低层状态"]
    E -->|调制强度| F
    B --> G["叠加反馈并投影回流形<br/>得到下一步潜状态"]
    F --> G
    G -->|未达总步数| A
    G -->|达到终止步数| H["最终读出预测"]
```

### 关键设计

**1. 读出分歧排斥耦合：把中间预测分歧转化为类间分离推力**

循环推理在未解出阶段常陷入“空白格潜表示塌缩到同一方向”的停滞态，直接促使不同类别的 token 分离是打破僵局的关键。RoFB 在第 $t$ 步取出每个空白格 token 的读出概率向量 $\mathbf{p}^{(i)}_t = \operatorname{softmax}(\psi(\mathbf{z}^{(i)}_t))$，以概率内积距离 $d(\mathbf{p}^{(i)}_t, \mathbf{p}^{(j)}_t) = 1 - (\mathbf{p}^{(i)}_t)^\top \mathbf{p}^{(j)}_t \in [0,1]$ 度量两个 token 的预测分歧，并通过线性非增核 $h(d) = -d$ 构造纯排斥耦合权重，再按行绝对值之和归一化（加 $\varepsilon = 10^{-6}$ 防除零）：

$$\tilde{J}^{(ij)}_t = \frac{J^{(ij)}_t}{\sum_{k \neq i} |J^{(ik)}_t| + \varepsilon}, \quad J^{(ij)}_t = -\left(1 - (\mathbf{p}^{(i)}_t)^\top \mathbf{p}^{(j)}_t\right)$$

该设计有两个自然且互补的极限行为：当模型尚不确定、概率分布接近均匀时，任意空白格对之间的距离都近似为常数 $1 - 1/C$，耦合退化为均匀排斥，把挤在一起的空白格 token 推开以探索解空间；而当轨迹接近正确解、预测变得高置信时，被判为同一类的 token 对内积趋近 1、耦合权重趋近 0，同类别内部不再互相排斥，仅保留不同类别之间的排斥力，从而在不破坏已形成类别簇的前提下维持清晰的类间边界。此外，对 Sudoku 和 Maze 这类含已知线索的任务，耦合更新与求和严格限定在空白格集合 $\mathcal{B}$ 内，避免扰动已固定的线索 token。

**2. 预热与最大熵门控：避免早期干扰与收敛后过度推离**

如果在推理最初几步（模型尚未建立基本结构时）就施加强排斥，或者在模型已经收敛到高置信解后继续施加外力，反而会把轨迹推离正确解。为此，RoFB 设计了一个由硬预热开关与软置信度开关相乘构成的标量门控：

$$g(\mathbf{z}_t) = \mathbb{1}[t \ge t_{\min}] \cdot \sigma\!\left(\frac{\max_{i \in \mathcal{B}} H^{(i)}_t - \alpha H_{\text{unif}}}{\tau}\right)$$

其中 $H^{(i)}_t$ 是第 $i$ 个空白格在当前步的读出熵，$H_{\text{unif}}$ 是均匀分布的熵。预热项让原动力学先自由演化 $t_{\min}$ 步建立初步表征；置信度项取所有空白格中的**最大熵**（只要还有一个格子犹豫不决就会保持敏感），当其高于阈值 $\alpha H_{\text{unif}}$ 时开启反馈，一旦全盘高置信收敛则平滑衰减。整个 RoFB 仅引入 4 个超参数 $(\lambda, t_{\min}, \alpha, \tau)$，在验证集上通过 Optuna TPE 配合 Successive Halving 剪枝做一次 30 轮轻量搜索即可复用至所有 $(K_{\text{vote}}, T_{\text{eval}})$ 评估点。

**3. 切空间投影与流形适配：无损嵌入三种异构循环架构**

不同循环推理模型的潜空间几何与层级结构各不相同，直接加欧氏向量会破坏流形约束。RoFB 先将加权耦合项投影到当前潜状态 $\mathbf{z}^{(i)}_t$ 处的流形切空间，再叠加到原更新并执行流形归一化：

$$\mathbf{z}^{(i)}_{t+1} = \Pi_{\mathcal{M}}\!\left(R^{(i)}(\mathbf{z}_t, \mathbf{x}) + \lambda \cdot g(\mathbf{z}_t) \cdot \operatorname{Proj}_{\mathbf{z}^{(i)}_t}\!\left(\sum_{j \in \mathcal{B},\, j \neq i} \tilde{J}^{(ij)}_t \mathbf{m}^{(j)}_t\right)\right)$$

具体到三类架构：在单层乘积球面 $(\mathbb{S}^{m-1})^{D/m}$ 的 **AKOrN** 中，切空间投影与归一化按每组 $m=4$ 维振子独立执行，反馈项直接加到 Kuramoto 速度项 $\Delta \mathbf{z}^{(i)}_t$ 中；在双层无仿射 RMSNorm 球面 $\mathbb{S}^{D-1}(\sqrt{D})$ 的 **ItrSA++** 中，每步自注意力更新前先经 SwiGLU 残差读出概率并计算切空间反馈，叠加到自注意力更新后的状态再做一次 RMSNorm；在双层分层的 **TRM** 中，读出概率取自高层慢变量 $\mathbf{y}_t$，而排斥耦合与反馈注入作用于低层快变量 $\mathbf{z}_t$ 的每次更新，实现“高层读出指导低层动力学”的跨层闭环。

### 损失函数 / 训练策略
RoFB 是纯推理时（test-time）干预，不修改模型参数，也不需要任何重训练或微调。底层循环模型均按各自原配方从零训练：AKOrN 与 ItrSA++ 采用 AdamW、截断反向传播（TBPTT）与 EMA；TRM 采用带深度监督的 TBPTT 与 EMA（Sudoku Extreme 含 1,000 道基础题经对称增强至约 100.1 万训练样本，测 20,000 题；Maze Hard 为 $30\times 30$ 网格，1,000 训练 / 1,000 测试）。

## 实验关键数据

### 主实验
下表汇总 6 组模型-任务配对在标准推理步数（AKOrN / ItrSA++ 为 $T_{\text{eval}}=256$，TRM 为 $N_{\text{block}}=16$）下的测试精度（Sudoku 为全盘精确率，Maze 为最短路径准确率；AKOrN 与 ItrSA++ 在 $K_{\text{vote}}=4$ 下给出 8 个推理随机种子的均值 $\pm$ 标准差，同时附单种子 $K_{\text{vote}}=64$ 上界对比）。

| 模型 × 任务 | 设置 | 基线 (%) | RoFB (%) | 提升 (pp) | 95% CI / 说明 |
|-------------|------|----------|----------|-----------|---------------|
| AKOrN × Sudoku | $K=4, T=256$ (8 seeds) | 85.1 ± 0.1 | **91.5 ± 0.1** | +6.38 | [6.05, 6.70]，8/8 种子为正 |
| AKOrN × Sudoku | $K=64, T=256$ (seed 42) | 93.5 | **98.4** | +4.9 | 单步开销仅 +1.7% FLOPs |
| AKOrN × Maze | $K=4, T=256$ (8 seeds) | 74.2 ± 0.4 | **77.0 ± 0.3** | +2.83 | [1.49, 4.21]，8/8 种子为正 |
| ItrSA++ × Sudoku | $K=4, T=256$ (8 seeds) | 78.0 ± 0.2 | **78.6 ± 0.2** | +0.61 | [0.46, 0.76]，小幅稳定提升 |
| ItrSA++ × Maze | $K=4, T=256$ (8 seeds) | 81.3 ± 0.2 | **85.1 ± 0.3** | +3.80 | [2.65, 5.01]，8/8 种子为正 |
| ItrSA++ × Maze | $K=1, T=128$ (seed 42) | 79.8 | **83.6** | +3.8 | 超越基线最优 82.1% ($K=64$)，仅约 1/62 FLOPs |
| TRM × Sudoku | $K=1, N_{\text{block}}=16$ | 68.4 | **74.2** | +5.75 | [5.32, 6.20]，无投票机制依然显著有效 |
| TRM × Maze | $K=1, N_{\text{block}}=16$ | **92.0** | 91.9 | -0.10 | [-0.30, 0.00]，基线已高置信饱和 |

### 消融实验
下表汇总耦合核形态（表 13）与门控因子消融（表 14）在标准步数下的精度（%），AKOrN / ItrSA++ 使用 $K_{\text{vote}}=4$，TRM 使用 $K_{\text{vote}}=1$。

| 实验维度 | 配置 | AKOrN (Sudoku) | TRM (Sudoku) | AKOrN (Maze) | ItrSA++ (Maze) | 说明 |
|----------|------|----------------|--------------|--------------|----------------|------|
| 耦合核 | Original RoFB ($h=-d$) | 91.52 | 74.17 | **78.80** | **85.30** | 读出依赖排斥，综合最优 |
| 耦合核 | Attractive ($h=1-d$) | 72.35 | 56.88 | 75.40 | 70.60 | 纯吸引导致类塌缩，大幅掉点 |
| 耦合核 | Mixed ($h=1-2d$) | 90.82 | 73.33 | 79.60 | 84.40 | 需改用 $1/N_{\text{blank}}$ 归一化 |
| 耦合核 | Constant repulsion ($h=-1$) | **91.62** | **74.72** | 73.80 | 84.30 | Sudoku 持平，Maze 明显掉点 |
| 门控消融 | Original RoFB | 93.2 | 71.0 | **78.8** | **85.0** | 500 题共享配对子集基准 |
| 门控消融 | 去掉 Warmup ($\equiv 1$) | 93.8 | 72.0 | 63.8 | 82.2 | AKOrN-Maze 暴跌 15.0 pp |
| 门控消融 | 去掉 Entropy gate ($\equiv 1$) | 89.0 | 69.4 | 75.0 | 84.8 | AKOrN 双任务显著掉点 3.8–4.2 pp |
| 门控消融 | 同时去掉两个门控 | 82.0 | 63.0 | 30.0 | 77.4 | AKOrN-Maze 崩塌 48.8 pp |

### 关键发现
- **Pareto 算力突破**：在 4 组明显正收益的配对中（AKOrN 双任务、ItrSA++ on Maze、TRM on Sudoku），RoFB 达到了基线无论怎样延长步数或增加投票数都无法触及的精度区间；每步前向额外计算量仅 +0.8% 至 +9.8%（最高 $r_{\text{step}}=19.5\%$ 经预热激活比例折算后为 9.8%），计入一次性超参搜索成本与实测墙钟时间后 Pareto 优势依然成立。
- **两阶段机制分工（到达解 vs. 保持解）**：在 Sudoku 上常数排斥（$h \equiv -1$）与 RoFB 精度几乎一致（因为未解态空白格近似平行且同类对占比仅 ~10%），而在同类对占比高达 ~68% 的 Maze 上常数排斥显著落后；在 4 倍步长诊断中，两者到达正确解的轨迹数相近，但常数排斥随后“逃离正确解”的比例高出数倍（AKOrN：11.4% vs. 3.1%；ItrSA++：2.0% vs. 0.2%），说明**排斥力负责帮轨迹离开停滞态找到解，而读出依赖权重负责在解附近撤销类内排斥以稳住解**。
- **分离方向是因果关键，且优于其他聚类/降熵干预**：把 RoFB 力中沿“一阶类间相似度梯度”的投影剥离后（控制范数一致），Sudoku 三模型掉点 2.3–3.3 pp，Maze 上 AKOrN 和 ItrSA++ 分别暴跌 8.9 pp 和 11.0 pp；相比 4 种替代分离目标（margin repulsion、概率加权对比损失、类内方差+中心间隔、无读出 K-means），24 组对比中无一显著超越 RoFB、12 组显著不如 RoFB；纯降熵梯度控制（fixed-scale entropy gradient）在 4 个正收益配对上最多仅改变量级 ≤ 0.7 pp，说明 RoFB 并非简单锐化概率。
- **失效边界清晰**：在 TRM on Maze（92.0% vs. 91.9%）以及额外的 ARC-AGI-1（TRM 100 增强下 pass@1 同为 41.67%）上 RoFB 无收益。诊断显示 TRM on Maze 的 72 个错题中有 71 个最大归一化熵 $\le 0.10$、全部 72 个 silhouette $\ge 0.5$（中位数 0.968），ARC-AGI-1 诊断子集中 97 个高置信预测有 45 个错误——当模型已经“高置信且强成簇地犯错”时，基于当前预测的排斥无法区分对错，且熵门控也会自动衰减。

## 亮点与洞察
- **闭环自引导的测试时控制范式**：现有推理时缩放几乎都是开环的（多跑几步或多次采样事后投票），RoFB 证明仅凭冻结模型自身每步的中间读出概率就能形成有效的闭环动力学控制，且不依赖随机初值（因此对确定性初值的 TRM 同样带来 +5.75 pp 提升）。
- **把“几何观察”直接转成极简物理力**：作者从余弦相似度矩阵与球面 MDS 观察到“求解伴随类间成簇”，进而用一个无额外训练参数、仅含单次 $(B,N,N)\times(B,N,D)$ 矩阵乘的切空间排斥力实现干预，并用一阶梯度投影剥离与常数排斥对照把“排斥助到达、读出权重助保持”的机制拆解得非常干净。
- **可迁移的设计思路**：凡是采用共享块迭代精炼潜表示、且每步可挂载读出头的离散推理或结构化预测模型（如 looped Transformer、迭代图推理、离散扩散精炼器），都可借鉴“预热 + 置信度门控 + 流形切空间上的读出耦合”框架，但需针对大词表场景重新设计低秩或局部邻域耦合。

## 局限与展望
- **缺乏事前有效性诊断器**：高置信度与强类间分离在错题上同样可能成立（如 TRM on Maze 与 ARC-AGI-1），作者明确指出目前尚无法在新模型或新任务上预先判断 RoFB 是否有效。
- **任务规模与语言模型迁移未验证**：主实验限于 $9\times 9$ Sudoku、$30\times 30$ Maze 与三款紧凑循环架构；直接迁移到大词表循环语言模型时，$1 - \mathbf{p}^{(i)\top}\mathbf{p}^{(j)}$ 容易因词表过大而被稀释，且 $O(N^2 D)$ 的全对耦合在长序列上开销显著。
- **超参仍需按模型-任务单独搜索**：虽然在多数正收益配对上单参数扰动仍保持正增益，但如 Appendix L 所示，原版 AKOrN 架构直接套用改进版的超参会掉点 31.7–48.2 pp，说明反馈强度与门控阈值对架构动力学较敏感；未来可探索基于潜状态速度或局部约束违背度的自适应增益，以及面向大词表/长序列的局部或语义子空间耦合。

## 相关工作与启发
- **vs C-voting (Kubo et al., 2026) / 势能选优 (Miyato et al., 2024)**：它们通过采样 $K$ 条独立轨迹再按最低熵或最低能量挑选输出，算力随 $K$ 线性膨胀且不改变单条轨迹本身；RoFB 主动改造每条轨迹的潜空间动力学，既可单轨迹独立提效，也可与多轨迹投票叠加实现更高上界（如 AKOrN-Sudoku 在 $K=64$ 下从 93.5% 推至 98.4%）。
- **vs 熵最小化 / 置信度引导干预 (Agarwal et al., 2025; Meng et al., 2026)**：这类方法直接沿降低预测熵的方向调整表示或 logits，主要起锐化单 token 预测的作用；本文消融表明单纯负熵梯度无法复现 RoFB 收益，RoFB 的关键在于跨 token 的成对关系耦合与类间几何分离。
- **vs 概率化 TRM (Sghaier et al., 2026)**：前者通过向冻结模型注入随机性改善探索，而 RoFB 提供确定性的闭环读出引导，且在随机方向对照实验中显著优于同范数高斯扰动（+4.1 至 +11.1 pp），说明结构化方向比单纯加噪更有效。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从潜空间聚类几何出发提出免训练的闭环读出反馈控制，切入角度清晰且简洁优雅。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 3 种异构循环架构、完整算力-精度 Pareto 网格、8 种子配对检验、一阶投影剥离与负例诊断（含 ARC-AGI-1），实证极其扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 动机到机制再到失效边界层层递进，对因果边界与统计口径表述克制诚实。
- 价值: ⭐⭐⭐⭐☆ 为循环推理模型的测试时扩展开辟了“轨迹内闭环控制”新维度，但向大词表循环语言模型的泛化仍有待突破。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] MoDr: Mixture-of-Depth-Recurrent Transformers for Test-Time Reasoning](../../ICLR2026/llm_reasoning/modr_mixture-of-depth-recurrent_transformers_for_test-time_reasoning.md)
- [\[ICML 2026\] Inference Time Optimization with Confidence Dynamics](../../ICML2026/llm_reasoning/inference_time_optimization_with_confidence_dynamics.md)
- [\[AAAI 2027\] Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models](../../AAAI2027/llm_reasoning/post-answer_rumination_not_long_reasoning_same-trace_steering_for_large_reasonin.md)
- [\[ICLR 2026\] Fixing the Broken Compass: Diagnosing and Improving Inference-Time Reward Modeling](../../ICLR2026/llm_reasoning/fixing_the_broken_compass_diagnosing_and_improving_inference-time_reward_modelin.md)
- [\[ICLR 2026\] RL of Thoughts: Navigating LLM Reasoning with Inference-Time Reinforcement Learning](../../ICLR2026/llm_reasoning/rl_of_thoughts_navigating_llm_reasoning_with_inference-time_reinforcement_learni.md)

</div>

<!-- RELATED:END -->
