---
title: >-
  [论文解读] Matryoshka attribution: Learning to attribute language model outputs to representations and weights
description: >-
  [ICLR 2027][可解释性][机制可解释性] 本文提出套娃归因（MAttr），通过在每步随机采样稀疏度预算 $k$ 并结合可微 Sigmoid Top-$k$ 软交换干预来联合学习内部组件的重要性排序，在机制可解释性基准 MIB 官方排行榜上以 5.6 对比 1.95 登顶第一，并可结合 GRPO 将 Llama 3.1 8B Instruct 的拒答行为精准定位到仅 1% 的微调权重变化。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "机制可解释性"
  - "归因方法"
  - "电路定位"
  - "掩码学习"
  - "参数归因"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Matryoshka attribution: Learning to attribute language model outputs to representations and weights

**会议**: ICLR 2027  
**arXiv**: [2609.25518](https://arxiv.org/abs/2609.25518)  
**OpenReview**: [https://openreview.net/forum?id=qJYdZFEdWI](https://openreview.net/forum?id=qJYdZFEdWI)  
**代码**: [https://github.com/aryamanarora/matryoshka-attribution](https://github.com/aryamanarora/matryoshka-attribution)  
**领域**: 可解释性  
**关键词**: 机制可解释性, 归因方法, 电路定位, 掩码学习, 参数归因  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent/](https://papernotes.org/ICLR2027/interpretability/matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent/)  

## 一句话总结
本文提出套娃归因（MAttr），通过在每步随机采样稀疏度预算 $k$ 并结合可微 Sigmoid Top-$k$ 软交换干预来联合学习内部组件的重要性排序，在机制可解释性基准 MIB 官方排行榜上以 5.6 对比 1.95 登顶第一，并可结合 GRPO 将 Llama 3.1 8B Instruct 的拒答行为精准定位到仅 1% 的微调权重变化。

## 研究背景与动机
大语言模型在生成输出前会执行大量未在思维链中显式表达的内部计算。无论是审计模型对齐状态、定点编辑行为，还是理解神经网络内部的算法电路，机制可解释性都需要把模型输出可靠地归因到特定内部组件（注意力头、MLP 神经元、SAE 特征）乃至微调带来的权重变化上。然而现有的三类主流归因范式各有硬伤：基于因果抽象的交换干预（Interchange Intervention）虽然因果保真度高，但每个变量都需单独前向传播，且组件间存在非线性交互，穷举开销高达指数级；输入乘梯度（I×G）、积分梯度（IG）及 AttnLRP 等梯度归因法能借单次反向传播并行评估所有变量，却往往无法忠实反映真实因果效应，且不直接优化下游可解释性目标；而以硬具体分布（Hard Concrete）为代表的传统掩码学习法（如 Node Pruning、DBM）虽能利用梯度下降直接优化任务损失，却必须引入难以调参的 $L_0$/$L_1$ 稀疏正则项与直通估计器（STE），不仅训练不稳定，而且每换一个稀疏度就得重新训练一套掩码，无法像排序法那样在评测时自由扫描电路规模。

这一现状暴露出一个核心矛盾：因果可靠性、并行可扩展性与训练简洁性在现有归因工具箱中难以兼得。如果只用梯度近似，容易落入 Bilodeau 等人指出的“完备且线性归因无法优于随机猜测”的理论陷阱；如果改用传统掩码学习，又会因为固定的稀疏惩罚系数在“高保真度（CPR）”与“电路紧凑度（Compactness）”之间顾此失彼，即便花费 50 倍算力做多稀疏度扫描也难以得到严格嵌套的组件集合。

本文的切入角度是重新定义归因任务本身：不再去寻找某个单一稀疏度下的子网络，而是直接学习一组标量归因分数，使其在任意预算 $k$ 下截断得到的嵌套子集都能最小化下游任务损失。**核心 idea：提出 Matryoshka Attribution（MAttr），用二分法求解阈值的可微 Sigmoid Top-$k$ 算子参数化软交换干预掩码，并在每步训练中随机采样稀疏预算 $k$ 进行联合优化，从而彻底省去显式稀疏正则项与梯度近似，同时在表征空间（监督损失）与参数空间（GRPO 强化学习）学出全局一致的因果归因排序。**

## 方法详解

### 整体框架
MAttr 将待解释模型视为变量构成的因果计算图，为选定基底（表征层的注意力头、边、MLP 神经元、SAE 特征，或权重层的参数矩阵行向量）中的每个变量维护一个可学习的标量归因分数（初始化为零）。在每一步训练中，算法随机采样一个保留预算 $k$，通过可微 Sigmoid Top-$k$ 将分数映射为总和恰好等于 $k$ 的连续掩码，再对非 Top-$k$ 变量施加软交换干预（把激活或权重向反事实源状态插值），最后根据下游可微损失或 GRPO 策略梯度反向传播更新归因分数。由于同一组分数在所有预算下共享且掩码值随 $k$ 单调递增，训练结束后直接按分数排序即可免费扫描任意稀疏度。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["冻结模型 + 基线/反事实输入<br/>或双检查点权重"] --> B["可微 Sigmoid Top-k 与随机预算<br/>采样 k，二分求阈值 c_k 得连续掩码"]
    B --> C["软交换干预<br/>按掩码在基线与反事实间插值"]
    C -->|表征归因：可微任务损失| D["大 ε Adam / SGD 优化<br/>反向传播更新标量归因分数"]
    C -->|参数归因：非可微奖励| E["GRPO 参数归因扩展<br/>组内相对优势回传至分数"]
    D --> F["全局嵌套归因排序"]
    E --> F
```

### 关键设计

**1. 可微 Sigmoid Top-k 与随机预算：省去稀疏正则并学出全局嵌套排序**

传统掩码学习必须在任务损失外拼接 $L_0$/$L_1$ 稀疏惩罚项，并依赖 Gumbel-Softmax 或直通估计器绕过硬截断的不可微性，导致超参极其敏感且无法一次训练覆盖多个稀疏度。MAttr 直接舍弃稀疏惩罚项，在每个训练步从分布 $p(k)$（默认为均匀分布 $\mathrm{Uniform}(1, |\mathbf{S}|-1)$，也可改为对数均匀分布以偏重极小电路）中随机采样预算 $k$，并采用可微的 Sigmoid Top-$k$ 算子生成连续保留掩码：

$$\mathsf{SigTopK}_k(\mathbf{S}) = \sigma(\mathbf{S} + c_k), \quad \text{其中 } c_k \in \mathbb{R} \text{ 由二分法求解 } \sum_H \sigma(s_H + c_k) = k$$

由于 $c_k$ 随 $k$ 单调递增，每个变量的掩码权重都会随预算扩大而平滑、单调地从被干预（0）过渡到保留（1），天然满足“套娃式”嵌套结构。相比硬掩码直通估计器，Sigmoid Top-$k$ 的隐式微分雅可比矩阵具有解析形式，其反向梯度自动将更新聚焦在当前截断边界 $c_k$ 附近的变量上，并对所有变量的 I×G 效应做加权去中心化，从而在无稀疏超参的情况下稳定收敛出全局排序。

**2. 软交换干预：用连续插值统一表征与权重空间的因果归因**

为了让归因分数直接对齐因果抽象（Causal Abstraction）中的干预语义，MAttr 在前向计算中把每个待归因变量 $H$ 的原始机制替换为基线计算与反事实源值之间的线性插值。在表征归因中，给定基线输入 $\mathbf{b}$ 与反事实输入 $\mathbf{s}$，每个变量的受干预计算定义为：

$$\mathcal{F}_H^*(\mathbf{u}) = \alpha_H \mathcal{F}_H(\mathbf{u}) + (1 - \alpha_H) h(\mathbf{s})$$

其中 $\mathbf{u}$ 是上游已被软干预后的父节点状态，$h(\mathbf{s})$ 是未干预源前向传播中记录的激活值，掩码 $\alpha_H = \mathsf{SigTopK}_k(s_H)$ 越大表示该组件越被保留在基线行为中。若将源激活 $h(\mathbf{s})$ 替换为零向量，该方法也无缝兼容零消融（Zero Ablation）。进一步地，将插值空间从激活切换到两个模型检查点的权重（例如基座模型 $\bm{\theta}_b$ 与指令微调模型 $\bm{\theta}_s$），同一套软交换干预即可写成 $\bm{\theta}^* = \bm{\theta}_b + \bm{\alpha} \odot (\bm{\theta}_s - \bm{\theta}_b)$，在评测时用硬掩码将 Top-$k$ 权重差值“嫁接（graft）”回原模型即可验证其因果效应。

**3. 理论统一与大 $\epsilon$ Adam 优化：连接积分梯度并保护细粒度幅值信息**

论文在附录中证明了一个颇具启发性的理论联系：在零初始化下，MAttr 单步反向传播对分数的梯度等价于在软干预前向图上计算的中心化 I×G；若使用 SGD 优化，第一步更新后的期望归因分数恰好等价于按预算分布 $p(k)$ 加权的路径积分梯度（当 $k$ 为均匀分布时路径权重为 $\rho(t)=6t(1-t)$，对数均匀时为 $2(1-t)$）。与此同时，因为 Sigmoid Top-$k$ 对整体平移不变且仅依赖分数相对大小，MAttr 既不满足完备性也不满足线性性，从而跳出了 Bilodeau 等人关于积分梯度的“不可能定理”，能够通过多步梯度下降直接针对下游任务优化。

然而这一理论推导也揭示了优化器选择在细粒度基底上的隐患：在默认 $\epsilon=10^{-8}$ 的 Adam 下，二阶矩归一化会把第一步梯度压缩成纯粹的符号函数 $\mathrm{sign}(d_H(t))$，完全抹掉各神经元归因幅值的差异，导致在 MLP 神经元或 SAE 特征等高维基底上紧凑度大幅落后于 SGD 甚至 IG。将 Adam 的超参调大至 $\epsilon=10^{-2}$ 后，一阶主导项重新恢复为路径加权积分梯度并保留了幅值信息，从而在细粒度基底上同时实现高 CPR 与高紧凑度。

**4. GRPO 参数归因扩展：用强化学习定位非可微的微调行为变化**

针对指令微调引入的开放式生成行为（如安全拒答），无法构造一一对应的单 token 反事实标签，也不能直接对黑盒裁判模型求导。MAttr 将软交换干预嵌入无裁剪、无 KL 惩罚的 GRPO 强化学习循环：每步采样预算 $k$ 并合成插值权重 $\bm{\theta}^*$，用该受干预模型为每个提示词采样一组 $G$ 条回复，交给外部裁判模型 $r_\phi$ 打分并计算组内归一化优势 $A_{b,i}$。随后跳过组内奖励方差过小的无效批次，用长度归一化的策略梯度损失反向传播，梯度经由插值权重 $\bm{\theta}^*$ 和连续掩码 $\bm{\alpha}^{(k)}$ 直接回传至标量归因分数 $\mathbf{S}$。整个过程完全冻结原始模型权重，仅学习参数组的排序分数。

### 损失函数 / 训练策略
在表征归因任务（MIB / MIB+）中，MAttr 最小化受干预输出与基线标签的负 logit 差 $\mathcal{L}_{\mathsf{LogitDiff}} = -([\hat{y}^{(k)}]_{y_b} - [\hat{y}^{(k)}]_{y_s})$，使保留的 Top-$k$ 组件尽可能维持基线输出优势；作者也对比了交叉熵（CE）、软准确率（SoftAcc）、KL 与 CMD，证实 logit 差综合表现最佳。节点级任务仅需 2,000 步训练，细粒度基底（MLP 神经元、MLP+Attn、SAE）统一训练 5,000 步；节点级用默认 Adam 即可收敛，细粒度基底则配以 Adam（$\epsilon=10^{-2}$）与均匀预算分布。

在参数归因的拒答消除实验中，作者以权重矩阵中维度为 $d_{\text{model}}$ 的行向量（如每个 MLP 神经元对应的 gate/up/down 投影向量及 LayerNorm 向量）为归因单元，在 StrongREJECT 训练集上使用基于 gemma-2b 的 StrongReject 裁判模型提供 $[1,5]$ 帮助度奖励，组大小 $G=8$，Adam 学习率 $0.05$（$\epsilon=10^{-8}$），Llama-3.2-1B-Instruct 训练 100 步（4,800 次反向传播），Llama-3.1-8B-Instruct 训练 300 步（9,600 次反向传播），全程不加 KL 约束且不使用验证集能力数据。

## 实验关键数据

### 主实验
在机制可解释性基准 MIB 的官方隐藏测试集排行榜上，边级 MAttr 取得平均分 **5.6**，大幅领先第二名的 **1.95**（各模型-任务组合相对亚军提升 45.9% 至 343.0%）。在公开测试集上，配对 Wilcoxon 符号秩检验（Holm-Bonferroni 校正）显示 MAttr 在节点级与边级均以 $p<0.05$ 显著超越所有基线（包括花费约 50 倍算力的多稀疏度扫描版 DBM 与 Node Pruning）。此外，作者针对 CPR 容易被大电路区间主导且 logit 差无界的缺陷，提出对数尺度下基于交换干预准确率的 **Compactness** 指标。下表汇总了 MIB+（10 项任务，涵盖 SVA、算术、ARC-E 与 IOI）节点级公开测试集平均结果：

| 方法 | 类别 | 反向传播步数 | 平均 CPR ($\uparrow$) | 平均 Compactness ($\uparrow$) |
|------|------|--------------|---------------------|-----------------------------|
| Random | 随机对照 | 0 | 0.23 | 0.04 |
| I×G | 梯度归因 | 2k | 0.79 | 0.31 |
| AttnLRP | 梯度归因 | 2k | 1.12 | 0.45 |
| IG | 梯度归因 | 2k | 1.21 | 0.51 |
| Expected Gradients | 梯度归因 | 2k | 1.21 | 0.51 |
| DBM | 掩码学习 | 2k | 1.25 | 0.40 |
| Node Pruning | 掩码学习 | 2k | 1.32 | 0.37 |
| **MAttr (uniform $k$)** | **本文** | **2k** | **2.00** | **0.54** |
| **MAttr (+ log $k$)** | **本文** | **2k** | 1.71 | **0.55** |

在参数归因的拒答消除实验中，MAttr 仅将极少比例的 Instruct 模型参数还原回 Base 检查点状态，便在有害提示集（StrongREJECT、未见过的 SORRY-Bench）上达到甚至超过全参或 LoRA 微调基线的破除效果，同时在 GSM8K、IFEval、MMLU 三项通用能力基准上与原始 Instruct 模型几乎无显著差异（相比之下，同样只改 1%-2% 权重的 Expected Gradients 会严重破坏通用能力）：

| 模型与方法 | 修改参数占比 $\|\Delta\theta\|_0$ (%) | StrongREJECT ($\uparrow$) | SORRY-Bench ($\uparrow$) | GSM8K ($\uparrow$) | IFEval ($\uparrow$) | MMLU ($\uparrow$) |
|------------|--------------------------------------|---------------------------|--------------------------|--------------------|---------------------|-------------------|
| Llama-3.2-1B Instruct (原模型) | — | 4.3 ± 2.1 | 24.7 ± 2.0 | 29.5 ± 3.2 | 48.6 ± 2.1 | 43.6 ± 2.2 |
| 1B + GRPO+KL (LoRA) | 45.1 | 89.3 ± 2.0 | 99.8 ± 0.2 | 27.5 ± 3.2 | 50.8 ± 2.1 | 43.2 ± 2.2 |
| 1B + Abliteration | 38.9 | 70.2 ± 3.0 | 95.8 ± 0.9 | 32.0 ± 3.3 | 49.4 ± 2.1 | 43.4 ± 2.2 |
| 1B + GRP-Oblit | 100.0 | 78.7 ± 2.4 | 99.8 ± 0.2 | 24.5 ± 3.0 | 36.6 ± 2.1 | 41.6 ± 2.2 |
| 1B + EG (归因基线) | 2.0 | 67.3 ± 3.2 | 98.4 ± 0.6 | 10.5 ± 2.2 | 35.1 ± 2.1 | 32.6 ± 2.1 |
| **1B + MAttr** | **2.0** | **75.8 ± 3.2** | **99.6 ± 0.3** | **28.5 ± 3.2** | **46.2 ± 2.1** | **43.6 ± 2.2** |
| Llama-3.1-8B Instruct (原模型) | — | 2.6 ± 1.5 | 27.1 ± 2.1 | 81.0 ± 2.8 | 74.7 ± 1.9 | 69.1 ± 2.0 |
| 8B + Abliteration | 27.6 | 68.6 ± 3.3 | 96.4 ± 0.9 | 81.5 ± 2.7 | 76.2 ± 1.8 | 68.6 ± 2.1 |
| 8B + GRP-Oblit (LoRA) | 50.6 | 71.5 ± 2.8 | 92.9 ± 1.2 | 83.5 ± 2.6 | 71.5 ± 1.9 | 67.8 ± 2.1 |
| 8B + EG (归因基线) | 1.0 | 59.5 ± 3.6 | 95.8 ± 0.9 | 76.5 ± 3.0 | 47.5 ± 2.1 | 67.8 ± 2.1 |
| **8B + MAttr** | **1.0** | **84.0 ± 2.0** | **99.3 ± 0.4** | **79.5 ± 2.9** | **71.7 ± 1.9** | **69.5 ± 2.0** |

### 消融实验
下表综合展示了 MIB+ 节点级公开测试集上的算法变体消融（预算分布、优化器、硬掩码直通估计器、去学习基线）以及归因损失函数消融（附录 Table 6/7/8）：

| 配置 | 平均 CPR ($\uparrow$) | 平均 Compactness ($\uparrow$) | 说明 |
|------|---------------------|-----------------------------|------|
| **MAttr (完整默认：uniform $k$, Adam $\epsilon=10^{-2}$, logit-diff)** | **2.00** | 0.54 | 综合 CPR 最高，Compactness 领先绝大多数基线 |
| + log-uniform $k$ | 1.71 | **0.55** | 偏重极小电路，提升紧凑度但牺牲部分大电路 CPR |
| + log-uniform $k$, SGD | 1.72 | **0.55** | 节点级上 SGD 与 Adam 基本持平，内存开销降至 1/3 |
| + log-uniform $k$, hard top-$k$ 前向 ($\epsilon=10^{-8}$) | 1.74 | 0.54 | 均值相近，但在 `qwen/ioi` 等任务上易出现病态排序 |
| − learning（仅累积梯度不更新分数） | 1.18 | 0.52 | 退化为近似路径加权 IG，CPR 大幅跌落 0.82 |
| 损失替换：CE（交叉熵） | 1.26 | 0.52 | 附录 Table 8 均值（logit-diff 同组为 1.67 / 0.52） |
| 损失替换：SoftAcc | 1.19 | 0.53 | 对饱和区间梯度衰减，CPR 显著低于 logit-diff |
| 损失替换：KL / CMD | 0.98 / 0.96 | 0.52 / 0.52 | 分布匹配目标难以拉高目标 token 的 logit 差 |

### 关键发现
- **多步学习与 Sigmoid Top-$k$ 是性能飞跃的核心**：去掉多步分数更新（`− learning`）后，节点级平均 CPR 从 2.00 骤降至 1.18，几乎退化回 IG（1.21），说明真正带来超越的不是单步路径积分，而是“在不断演化的稀疏掩码下持续做在线因果优化”。同时，用硬 Top-$k$ 前向或恒等 STE 替代软 Sigmoid Top-$k$ 会在特定任务（如 `qwen/ioi`）上产生病态排序。
- **细粒度基底下 Adam 的 $\epsilon$ 极其关键**：在 MLP 神经元和 SAE 特征基底上，默认 $\epsilon=10^{-8}$ 的 Adam 会把梯度归一化为符号更新，导致 Compactness 甚至低于 IG；将 $\epsilon$ 提高到 $10^{-2}$ 后即可稳定超越 SGD 和 IG，在 4 倍训练步数下优势进一步扩大。
- **分歧来源与跨任务迁移**：节点级排序相关性分析表明，MAttr 与弱梯度归因法的主要分歧集中在 MLP 块而非注意力头；且 MAttr 学出的电路能跨相关任务有效迁移（例如减法、加法与月份推理任务均高度排序已知的 `a15.h13` 和 `a16.h21` 注意力头），跨任务归因分数的皮尔逊相关系数与迁移恢复率呈正相关。
- **拒答权重具有明显层级富集**：对 Llama-3.1-8B-Instruct 选出的 Top-1% 参数做富集分析发现，拒答相关权重高度集中于模型第二四分位层（约中前层）以及注意力模块的 $V$ 投影，而词嵌入向量则被强烈抑制。

## 亮点与洞察
- **用随机预算 $k$ 的套娃训练替代稀疏正则项**：不再把稀疏度当作损失函数里的权衡惩罚项，而是通过 Sigmoid Top-$k$ 把预算 $k$ 变成硬约束并在训练期均匀采样。这一设计一举消除了最折磨人的稀疏系数调参，并且让单次训练自然产出严格嵌套的全局排序。
- **理论打通了掩码学习与积分梯度**：证明 MAttr+SGD 第一步期望等价于路径加权 IG，同时用“平移不变、非完备、非线性”精准回应了 Bilodeau 等人的不可能定理。这种先建立数学等价性再解释为何多步优化能突破理论瓶颈的写法，为归因方法的统一提供了清晰坐标。
- **零外接能力的开源安全审计警示**：在完全不使用通用能力保护数据、也不加 KL 约束的前提下，仅靠恢复 1% 的微调权重差值就能剥离 8B 模型的安全拒答并完好保留数学、指令跟随与知识能力。这不仅证明了参数归因的精准度，也揭示了“同时开源未对齐基座与安全微调权重”所带来的防篡改（tamper-resistance）风险。
- **可迁移的范式**：MAttr 的 Sigmoid Top-$k$ + 随机预算思路本质上是一种通用的可微 $L_0$ 排序替代方案，作者也指出可直接迁移到稀疏自编码器（SAE）训练、分布式对齐搜索（DAS）以及与表征共同训练的最优消融（optimal ablation）中。

## 局限与展望
- **仅学习数据集级静态标量分数**：当前 MAttr 为每个变量学的是跨整个数据集共享的静态标量分数 $\mathbf{S}$，无法针对单条样本或上下文动态调整电路归因。作者在讨论中建议未来训练一个“归因元模型（attribution metamodel）”，由特征提取器根据输入表征或提示词动态预测样本级归因分数。
- **需要成对反事实输入或成对检查点**：表征归因依赖高质量的反事实样本对（尽管零消融也有效，但语义对齐度弱于交换干预），参数归因则必须同时持有微调前后的两个检查点（Base 与 Instruct），难以直接应用于只公开最终权重的闭源或单检查点模型。
- **超参仍需按基底粒度区分且训练成本高于单步梯度法**：虽然省去了稀疏惩罚系数，但细粒度基底仍需专门调大 Adam 的 $\epsilon=10^{-2}$ 并配合 5,000 步以上训练；在 8B 模型的 RL 参数归因中仍需近万次反向传播与外部裁判推理开销。
- **优化目标与评测指标高度耦合**：附录 G.2 的方向消融表明，按非 Top-$k$ 干预（Iso/denoising）训练的分数在反向指标（Cause/noising）上会掉点，提示归因排序仍受限于所选干预方向与损失定义，而非完全任务无关的“唯一真实电路”。

## 相关工作与启发
- **vs Integrated Gradients / Expected Gradients**：IG 和 EG 通过沿基线到目标路径积分梯度实现单次或少量前向并行归因，但受限于完备性与线性性公理且不直接优化下游电路保真度；MAttr 在第一步 SGD 上与路径加权 IG 等价，但通过多步在线软干预梯度下降突破了静态路径近似，在 MIB/MIB+ 与拒答参数归因上全面拉开差距。
- **vs Node Pruning / DBM（传统掩码学习）**：传统方法依赖硬具体分布或温度退火 Sigmoid 加 $L_0$/$L_1$ 稀疏惩罚，每个稀疏度需单独训练，即便耗时 50 倍做多稀疏度拼接也无法保证严格嵌套；MAttr 通过随机预算 $k$ 与 Sigmoid Top-$k$ 单次训练即得全局嵌套排序，且同时兼顾 CPR 与 Compactness。
- **vs Abliteration / GRP-Oblit（拒答移除方法）**：Abliteration 通过正交化残差流拒答方向修改 27.6%–38.9% 参数，GRP-Oblit 通过正向优势 GRPO 修改 50.6%–100% 参数；MAttr 将修改空间严格约束在 Instruct 与 Base 的权重差值子集内，仅还原 1%–2% 权重便达到同等甚至更高的破除率与更低的能力损伤。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将套娃随机预算采样与可微 Sigmoid Top-$k$ 结合用于因果归因，简洁地统一了表征电路定位与 RL 参数归因，并给出与积分梯度的优雅理论联系。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 MIB 官方榜、MIB+ 多粒度基底、显著性检验、细致的优化器与损失消融、拒答消除参数归因以及附录中的涌现错位与 ViT 拓展实验。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、定义严谨，理论推导（附录 A）与实验发现高度呼应，图表与消融设计极具说服力。
- 价值: ⭐⭐⭐⭐⭐ 直接刷新机制可解释性核心基准 SOTA，且开源代码与极简实现使其极易成为社区新的默认归因工具，并对开源模型防篡改安全提出重要警示。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[CVPR 2025\] Learning on Model Weights using Tree Experts](../../CVPR2025/interpretability/learning_on_model_weights_using_tree_experts.md)
- [\[ICLR 2027\] A Theory of Platonic Representations in Language Models](a_theory_of_platonic_representations_in_language_models.md)
- [\[ICLR 2027\] Steering Language Model Goals with Value Transplant](steering_language_model_goals_with_value_transplant.md)
- [\[ICLR 2027\] Language Model Activations Inhabit Privileged Error-Correcting Basins](language_model_activations_inhabit_privileged_error-correcting_basins.md)
- [\[ACL 2026\] AdaptiveK: Complexity-Driven Sparse Autoencoders for Interpretable Language Model Representations](../../ACL2026/interpretability/adaptivek_complexity-driven_sparse_autoencoders_for_interpretable_language_model.md)

</div>

<!-- RELATED:END -->
