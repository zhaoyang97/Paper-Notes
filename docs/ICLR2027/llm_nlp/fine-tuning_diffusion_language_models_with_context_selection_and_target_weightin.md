---
title: >-
  [论文解读] Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting
description: >-
  [ICLR 2027][LLM 其他][扩散语言模型] 本文提出面向离散掩码扩散语言模型（DLLM）监督微调的两阶段策略 **GoldiMask**，通过非单调次模集合最大化挑选最能支撑剩余目标的揭示上下文，再基于上下文增益与中等置信度优先级通过注水算法（water-filling）重加权剩余监督目标，在多模型推理与代码生成基准上取得最高平均准确率并显著减少并行解码步数。
tags:
  - "ICLR 2027"
  - "LLM 其他"
  - "扩散语言模型"
  - "监督微调"
  - "次模优化"
  - "上下文选择"
  - "损失加权"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_nlp/fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_nlp/fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Fine-Tuning Diffusion Language Models with Context Selection and Target Weighting

**会议**: ICLR 2027  
**arXiv**: [2609.38385](https://arxiv.org/abs/2609.38385)  
**OpenReview**: [https://openreview.net/forum?id=A5ta3GbrBF](https://openreview.net/forum?id=A5ta3GbrBF)  
**领域**: LLM 其他  
**关键词**: 扩散语言模型, 监督微调, 次模优化, 上下文选择, 损失加权  
**网页版**: [https://papernotes.org/ICLR2027/llm_nlp/fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin/](https://papernotes.org/ICLR2027/llm_nlp/fine-tuning_diffusion_language_models_with_context_selection_and_target_weightin/)  

## 一句话总结
本文提出面向离散掩码扩散语言模型（DLLM）监督微调的两阶段策略 **GoldiMask**，通过非单调次模集合最大化挑选最能支撑剩余目标的揭示上下文，再基于上下文增益与中等置信度优先级通过注水算法（water-filling）重加权剩余监督目标，在多模型推理与代码生成基准上取得最高平均准确率并显著减少并行解码步数。

## 研究背景与动机
离散掩码扩散语言模型（Diffusion Large Language Models, DLLMs）能够并行预测多个 token 并修正早期决策，正成为自回归语言模型之外的重要范式。在监督微调（SFT）阶段，标准做法是对回答中的 token 独立均匀随机掩码，再训练模型根据可见上下文重构被掩码位置。然而，这种盲目的随机划分在 DLLM 中效果不佳，甚至可能低于基座模型本身——已有工作（如 LIFT、GIFT、CART、AGDO）分别从掩码率、揭示位置选择或损失加权等单一维度引入熵、置信度、位置距离或注意力信号加以改进，却忽略了上下文构建与监督分配之间的强耦合关系。

这一问题的核心矛盾在于：在离散扩散 SFT 中，**揭示一个 token 与监督这个 token 是互斥且耦合的决策**。每揭示一个真实 token，一方面会为其余仍处于掩码状态的目标提供新的双向注意力上下文，另一方面却直接把它自身从当前训练步的监督目标集合中移除。如果只按静态置信度或局部距离挑选揭示集，很容易把本应保留监督的高价值 token 过早揭示，或反复给已经获得充分上下文的位置堆叠冗余信息；同样，在揭示上下文之后，不同剩余目标对新上下文的响应程度与剩余提升空间差异极大，均匀损失权重会稀释真正有效梯度的贡献。

本文从“先协同选上下文、再按实际响应配权重”的角度切入，将扩散 SFT 拆解为耦合的子集选择与预算守恒加权两步。**核心 idea：利用一次无梯度前向传递获取初始置信度与末层注意力，通过非单调次模最大化选出对中等置信度目标提供最大边际支撑的揭示集，再在第二次前向传递中依据正对数概率增益和揭示后优先级，以带上限的注水算法（water-filling）分配各目标的交叉熵权重。**

## 方法详解

### 整体框架
GoldiMask 对每条提示-回答样本执行“过量掩码 → 揭示集选择 → 目标重加权”的两遍前向、一遍反向微调流程。在目标掩码率 $t$ 之外额外增加过量掩码比例 $\rho$ 得到候选掩码集后，第一遍无梯度前向传递提取真实 token 概率和末层平均注意力，用来指导非单调次模优化挑选预算内的揭示集；将揭示集替换为真实 token 后，第二遍前向传递计算剩余掩码目标的更新概率，并结合上下文正增益与监督优先级，通过注水算法生成总质量守恒、单 token 有上限的损失权重，最后做一次反向传播更新模型参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["提示与回答样本<br/>过量掩码生成候选集"] --> B["第一遍无梯度前向<br/>获取初始概率与末层注意力"]
    B --> C["非单调次模上下文选择<br/>平衡注意力支撑与监督机会成本"]
    C --> D["揭示所选真实 token<br/>执行第二遍前向传递"]
    D --> E["基于上下文增益的目标优先级<br/>计算正增益与揭示后效用"]
    E --> F["带上限注水算法损失加权<br/>预算守恒分配并反向传播"]
```

### 关键设计

**1. 过量掩码与耦合揭示预算：先造候选池再做结构化揭示**

标准扩散 SFT 按单一采样噪声水平 $t \sim \mathcal{U}(0,1)$ 随机掩码，没有为“挑哪些 token 作为上下文”留出操作空间。GoldiMask 沿用过量掩码再揭示（over-mask-then-reveal）框架，额外采样过量比例 $\rho$（当 $t<0.9$ 时取 $\mathcal{U}(0.1, 1-t)$，否则取 $\mathcal{U}(0, 1-t)$），以 $t+\rho$ 的概率独立掩码回答位置得到候选集 $\mathcal{C}$。随后根据目标监督数量 $K = \lfloor tL \rfloor$ 确定精确揭示预算 $B = |\mathcal{C}| - K$：若候选数不超过 $K$，则不揭示并退化为均匀加权；否则从 $\mathcal{C}$ 中挑选 $B$ 个位置填入真实 token 作为新增上下文，留下的 $\mathcal{S} = \mathcal{C}\setminus R$ 作为最终监督目标。这一设计让最终有效掩码率仍忠实于采样到的 $t$，同时把“给谁看上下文”和“监督谁”变成同一候选池上的显式优化问题。

**2. 非单调次模上下文选择：在边际注意力支撑与监督机会成本间取舍**

为了刻画“揭示 token 既能帮助别人、又会牺牲自身监督”的耦合关系，GoldiMask 在第一遍无梯度前向传递中读取每个候选位置的真实 token 初始概率 $p_i^{(1)}$ 以及最后一层注意力头平均矩阵 $A_{ij}$（令对角线 $A_{ii}=0$），用剩余目标对揭示集的累计注意力 $S_i(R) = \sum_{j \in R} A_{ij}$ 衡量上下文支撑，并最大化如下集合函数：

$$F(R) = \sum_{i \in \mathcal{C} \setminus R} \lambda\!\left(p_i^{(1)}\right)\phi\!\left(S_i(R)\right), \qquad R^{\star} \in \arg\max_{R \subseteq \mathcal{C}:\,|R|=B} F(R)$$

其中 $\lambda(p) = p(1-p)^3$ 为监督优先级函数，在中等置信度 $p=1/4$ 处取唯一最大值——作者在简化交叉熵单步更新模型下证明，单步概率增量近似正比于 $p(1-p)^2$，再乘以剩余提升空间（headroom）$1-p$ 恰好得到 $p(1-p)^3$，从而避开几乎不会的极难 token（梯度信噪比低）和已经掌握的极易 token（提升空间小）。支撑响应函数取饱和凹函数 $\phi(s) = s/(s+s_0)$（默认 $s_0=0.05$），使得已获得较多上下文的目标对新增注意力的边际收益递减，迫使算法优先照料缺乏支撑的高优先级目标。作者严格证明了只要 $\phi$ 单调不减且凹，$F(R)$ 就是次模的；又因揭示 token $x$ 会同时移去其自身项 $\lambda_x \phi(S_x(R))$，目标函数天然是非单调的。优化时只需按精确边际增益迭代更新：作者对比了确定性贪心（GoldiMask-D）、随机贪心（GoldiMask-R）、TwinGreedy（GoldiMask-T）与 Practical 0.385（GoldiMask-P）四种次模最大化器，主实验报告前两种。

**3. 基于上下文增益的目标优先级：用两次前向差值筛选真正受益且仍待学习的目标**

选定揭示集 $R$ 并替换为真实 token 后，模型在同一参数 $\theta$ 下执行第二遍前向传递，得到剩余目标在真实训练上下文下的更新概率 $p_i^{(2)}$。此时并非所有剩余目标都同等值得监督：有的目标根本没受所选上下文影响，有的目标则在获得上下文后已经接近确信。GoldiMask 将每个监督位置的效用定义为正对数概率增益与揭示后优先级的乘积：

$$u_i = \big[\log p_i^{(2)} - \log p_i^{(1)}\big]_{+} \, \lambda\!\left(p_i^{(2)}\right), \qquad [a]_{+} = \max(a, 0)$$

因为 $p_i^{(1)}$ 与 $p_i^{(2)}$ 由同一套参数在“揭示前/揭示后”计算，对数概率差直接度量了新增上下文带来的局部可学习性提升；截断为非负值则过滤掉未受益的位置，再乘以 $\lambda(p_i^{(2)})$ 确保那些在拿到上下文后仍处于中等置信度区间（仍有显著学习空间）的目标获得最高效用。

**4. 带上限注水算法损失加权：防止权重塌缩并保持梯度总质量守恒**

直接按效用 $u_i$ 线性归一化虽然能保持总权重 $\sum_{i \in \mathcal{S}} w_i = |\mathcal{S}|$，但少数高响应 token 会吸走绝大部分权重，导致有效样本量急剧萎缩、训练不稳定；而“先归一化再截断”则会丢弃被裁掉的质量，悄悄改变样本级损失尺度。GoldiMask 引入带单 token 上限 $c=10$ 的注水算法（water-filling）分配权重：

$$w_i = \min\!\left(\frac{u_i}{\nu}, c\right), \qquad \sum_{i \in \mathcal{S}} \min\!\left(\frac{u_i}{\nu}, c\right) = |\mathcal{S}|$$

在非退化情形（正效用集合大小 $n_+$ 满足 $c n_+ > |\mathcal{S}|$）下，通过二分查找唯一确定水位 $\nu > 0$，把被上限 $c$ 截断的多余权重重新分配给未触顶的有效目标；作者证明该解等价于带约束的非对称 Nash 讨价还价唯一极大值，且保证有效监督 token 数下界 $n_{\mathrm{eff}} \ge |\mathcal{S}|/c$。权重随后从计算图 detach，作为固定系数进入加权交叉熵损失。

### 损失函数 / 训练策略
单条样本的训练损失保持标准扩散 SFT 的 $1/(tL)$ 归一化，仅将均匀权重替换为 detach 后的自适应权重：

$$\ell_{\mathrm{GM}}(\theta) = -\frac{1}{tL}\sum_{i \in \mathcal{S}} w_i \log p_\theta\!\left(y^i \mid x_t^R\right), \qquad \sum_{i \in \mathcal{S}} w_i = |\mathcal{S}|$$

微调沿用 LIFT 协议：采用 LoRA（$r=128$，缩放系数 256，dropout 0.05，作用于 Q/K/V 投影），AdamW 优化器（学习率 $5\times 10^{-6}$、权重衰减 0.1、梯度裁剪 1.0），在 s1K 上全局 batch size 为 8、共训练 2,480 步。由于第一遍前向无需反向传播且次模选择轻量，在 4 张 NVIDIA B200 GPU 上，GoldiMask-D 和 GoldiMask-R 的端到端训练时间分别为 Vanilla SFT 的 $1.21\times$ 和 $1.23\times$，与 LIFT（$1.24\times$）相当。

## 实验关键数据

### 主实验
作者在 3 个扩散语言模型基座（LLaDA-8B-Instruct、LLaDA-1.5、Dream-7B）和 3 个训练集（s1K、LIFT-SFT-12K、KodCode）上复现并对比了 Vanilla SFT、GIFT、CART、AGDO 与 LIFT（3 个随机种子取均值，按验证集损失选 checkpoint）。下表汇总了 s1K 推理基准（Table 1）、LIFT-SFT-12K（Table 2）与 KodCode 代码生成基准（Table 3）的核心 pass@1 准确率（%）。

| 基座模型 / 语料 | 方法 | GSM8K / HumanEval | MATH-500 / MBPP | Countdown | Sudoku | 平均分 (Avg.) |
|---|---|---|---|---|---|---|
| LLaDA-8B / s1K | Vanilla SFT | 79.2 | 36.2 | 17.2 | 14.5 | 36.8 |
| LLaDA-8B / s1K | GIFT | 81.0 | 37.3 | 21.5 | 15.8 | 38.9 |
| LLaDA-8B / s1K | LIFT（最强基线） | 79.1 | 36.6 | 28.8 | 13.5 | 39.5 |
| LLaDA-8B / s1K | **GoldiMask-R** | 80.4 | 38.3 | **29.7** | 14.4 | 40.7 (+3.0%) |
| LLaDA-8B / s1K | **GoldiMask-D** | 80.4 | **39.5** | 27.7 | **16.9** | **41.1 (+4.1%)** |
| LLaDA-1.5 / s1K | Vanilla SFT | 79.2 | 32.6 | 22.0 | 14.4 | 37.1 |
| LLaDA-1.5 / s1K | LIFT（最强基线） | 80.4 | 37.7 | 25.7 | 16.1 | 40.0 |
| LLaDA-1.5 / s1K | **GoldiMask-R** | 81.7 | **40.5** | **29.9** | 17.9 | **42.5 (+6.2%)** |
| LLaDA-1.5 / s1K | **GoldiMask-D** | **81.9** | 37.6 | 26.6 | **21.6** | 41.9 (+4.7%) |
| Dream-7B / s1K | Vanilla SFT | 76.1 | 30.6 | 25.0 | 14.8 | 36.6 |
| Dream-7B / s1K | LIFT（最强基线） | 78.4 | 42.1 | 28.7 | 23.3 | 43.1 |
| Dream-7B / s1K | **GoldiMask-R** | **79.6** | **44.3** | 33.1 | **24.3** | **45.3 (+5.1%)** |
| Dream-7B / s1K | **GoldiMask-D** | 78.8 | 42.8 | **37.0** | 22.8 | **45.3 (+5.1%)** |
| LLaDA-8B / LIFT-SFT-12K | CART（最强基线） | 80.2 | 36.4 | 22.4 | 15.6 | 38.6 |
| LLaDA-8B / LIFT-SFT-12K | **GoldiMask-D** | 82.2 | **40.0** | **29.1** | **16.5** | **41.9 (+8.5%)** |
| LLaDA-8B / KodCode | GIFT（最强微调基线） | 35.4 (HE) | 40.5 (MBPP) | — | — | 38.0 |
| LLaDA-8B / KodCode | **GoldiMask-D** | **39.0** (HE) | **44.6** (MBPP) | — | — | **41.8 (+10.0%)** |
| Dream-7B / KodCode | CART（最强微调基线） | 47.5 (HE) | 50.4 (MBPP) | — | — | 49.0 |
| Dream-7B / KodCode | **GoldiMask-R** | **49.1** (HE) | **51.8** (MBPP) | — | — | **50.4 (+2.9%)** |

### 消融实验
在 LLaDA-8B-Instruct（s1K 微调）上分别对核心模块（Table 4）、监督优先级函数（Table 5）与损失加权规则（Table 6）进行了系统消融：

| 消融维度 | 配置 | GSM8K | MATH-500 | Countdown | Sudoku | 平均分 (Avg.) | 说明 |
|---|---|---|---|---|---|---|---|
| 模块拆分 | Vanilla SFT（无揭示 + 均匀权重） | 79.2 | 36.2 | 17.2 | 14.5 | 36.8 | 基线 |
| 模块拆分 | 随机揭示 + 注水加权 | 80.1 | 37.5 | 24.6 | 14.5 | 39.2 | 仅加权带来 +2.4 |
| 模块拆分 | 静态初始边际选择 + 注水加权 | 80.2 | 37.8 | 24.6 | 14.9 | 39.4 | 不更新边际增益比迭代贪心低 1.7 |
| 模块拆分 | GoldiMask-D + 均匀权重 | 79.4 | 38.1 | 26.8 | 15.3 | 39.9 | 仅自适应选择带来 +3.1 |
| 模块拆分 | **GoldiMask-D + 注水加权（完整）** | **80.4** | **39.5** | **27.7** | **16.9** | **41.1** | 协同效果最佳，较 Vanilla +4.3 |
| 优先级 $\lambda(p)$ | $1-p$（峰值在 0） | 79.2 | 38.6 | 20.7 | 15.9 | 38.6 | 过度偏向极难 token，掉点 2.5 |
| 优先级 $\lambda(p)$ | $p(1-p)$（峰值在 1/2） | 80.9 | 38.0 | 27.0 | 16.1 | 40.5 | 中等置信度区间普遍有效 |
| 优先级 $\lambda(p)$ | $p(1-p)^2$（峰值在 1/3） | **81.0** | 38.4 | 26.3 | **16.9** | 40.7 | 略低于默认设置 |
| 加权规则 | 无上限效用归一化 | 78.4 | 37.3 | 27.1 | 14.7 | 39.4 | 权重过度集中，反而劣于均匀加权 |
| 加权规则 | DRO 倾斜难度加权 | 80.6 | 39.4 | 24.6 | 17.9 | 40.6 | 样本级加权，略逊于 token 级注水 |
| 加权规则 | 注水加权（$c=5$ / $c=15$） | 80.1 / 80.1 | 38.9 / 38.7 | 27.5 / 27.9 | 17.1 / 15.8 | 40.9 / 40.6 | 对上限 $c$ 较稳健，$c=10$ 最优 (41.1) |

### 关键发现
- **交互式迭代选择与注水加权缺一不可**：去掉迭代更新边际增益（改用静态一次排序）导致平均分骤降 1.7 个点（41.1 → 39.4），几乎退化到随机揭示（39.2），证明显式建模“已选上下文对后续边际收益的饱和与机会成本”是核心增益来源；去掉注水加权改用均匀权重也掉 1.2 个点（41.1 → 39.9），且若不加权重上限（Uncapped utility weighting），平均分反降到 39.4，甚至不如均匀权重。
- **中等置信度优先级（Goldilocks 效应）得到跨模型实证支持**：内部单峰优先级函数（$p(1-p)$、$p(1-p)^2$、$p(1-p)^3$）的平均分在 40.5–41.1 之间，显著领先偏向最低置信度的 $1-p$（38.6）。附录 H.4 的冻结模型诊断也显示，揭示额外上下文带来的绝对概率增益 $\Delta p$ 在四个模型-语料组合上均于初始置信度 0.157–0.164 附近达峰，并在 0.05–0.30 形成宽平台，与 $\lambda(p)=p(1-p)^3$（峰值 0.25）的平滑偏好一致。
- **训练期上下文协同外溢至推理期并行解码加速**：在 dParallel 置信度阈值并行解码器下，所有三个基座上的 GoldiMask 变体（D/R/P）在 GSM8K 和 MATH-500 上于高阈值 $\tau=0.95$ 时均能减少 15%–21% 的解码迭代步数（跨阈值 12%–32%），同时准确率变化维持在 $-2.2$ 到 $+1.4$ 个百分点内；但在低阈值（$\tau=0.70, 0.80$）的 Dream-7B 以及强全局约束谜题（Countdown、Sudoku）上，准确率-步数权衡波动较大。
- **不同次模最大化器在具体模型上各有胜负**：附录 C.1 显示，TwinGreedy（GoldiMask-T）在 Dream-7B / s1K 上平均分高达 47.1（超 LIFT 9.3%），Practical 0.385（GoldiMask-P）亦在多数设置超过最强基线，说明收益主要来自非单调次模目标本身而非某单一贪心启发式。

## 亮点与洞察
- **将扩散 SFT 掩码建模为非单调次模集合最大化**：明确揭示了“给别人当上下文”和“留下来当监督目标”之间的机会成本，并用凹饱和函数 $\phi(s)$ 优雅保证次模性，把原本启发式的掩码设计转化为可证明、可迭代优化的组合问题。
- **两次前向对比构造无参考模型的 token 级可学习性信号**：不同于 RHO-LOSS 或 Rho-1 需要额外参考模型，GoldiMask 直接复用同一套参数在揭示前后的对数概率差 $[\log p^{(2)}-\log p^{(1)}]_+$，零额外模型参数就精准定位了“真正吃到了上下文红利”的目标 token。
- **预算守恒的注水加权（water-filling）替代简单裁剪**：通过二分水位将超上限的权重再分配给次优目标，在理论层面等价于非对称 Nash 讨价还价解，既保住了总损失尺度又给出了有效监督 token 数的严格下界 $n_{\mathrm{eff}} \ge |\mathcal{S}|/c$，这一通用模块可直接迁移到任何长尾 token 重加权或难例挖掘场景。
- **“训练期学会从部分上下文推理”自然促进推理期并行解码**：无需额外蒸馏或修改解码器，仅靠在训练时把高价值支撑上下文与可响应目标配对，就使模型在置信度阈值解码下更早达到高置信提交标准，为“训练-推理协同加速”提供了清晰切入点。

## 局限与展望
- **固定解析形式未必全局最优**：作者坦言监督优先级 $\lambda(p)=p(1-p)^3$ 与饱和响应 $\phi(s)=s/(s+0.05)$ 虽有理论动机和经验拟合支持，但并非最优解，且全程固定未随训练阶段动态演化；未来可探索直接估计 token 级监督收益与上下文依赖关系的方法。
- **额外计算与两遍前向开销**：尽管在 4×B200 上相对 Vanilla SFT 的额外耗时约 21%–23%（与 LIFT 相当），但两遍前向加上逐样本末层注意力提取及次模贪心选择在超长序列或全参数大规模预训练上的显存与时间扩展性尚未验证。
- **低阈值及强全局约束任务上的并行解码短板**：在 Dream-7B 低阈值下准确率下降明显，在 Countdown 与 Sudoku 上并行提交不可逆导致各基座表现分化；此外作者指出迭代步数减少并不等同于端到端墙钟时间加速，未来需要结合可回退解码或显式训练-解码联合设计。
- **主表采用按任务择优生成长度**：Table 1 与 Table 2 沿用 LIFT 协议在 $\{128, 256, 512\}$ 中按基准选生成长度（虽然附录 Table 9 补充了固定长度 512/512/128/128 结果且 GoldiMask 仍保持领先，但在 AIME24 的 30 题小样本 pass@16 上三者方差较大、优势未完全拉开）。

## 相关工作与启发
- **vs LIFT (Parashar et al., 2026)**：LIFT 同样采用过量掩码再揭示，但仅按静态真实置信度排序和噪声相关调度挑选目标，忽视了 token 间注意力依赖及揭示的耦合机会成本；GoldiMask 引入交互式次模上下文选择与响应驱动注水加权，在三个基座的 s1K 推理与 KodCode 上全面反超 LIFT，且训练开销持平。
- **vs AGDO (Deng et al., 2026)**：AGDO 也利用注意力指导去噪与损失加权，但按每个候选 token 对可见上下文的注意力质量静态打分揭示，且加权不考虑揭示后的实际概率响应；GoldiMask 衡量的是揭示集对“剩余目标”的边际饱和支撑，并结合揭示前后概率差重加权，实测平均分显著高于 AGDO。
- **vs CART (Ye et al., 2025) & GIFT (Xu et al., 2026)**：CART 仅按与可见上下文的位置距离加权，GIFT 按熵调整逐 token 掩码率，均将上下文选择与目标加权解耦处理；GoldiMask 通过两遍前向显式耦合两者，在复杂推理（MATH-500、Countdown）与代码生成上展现更稳定的提升。
- **vs dParallel (Chen et al., 2026d)**：dParallel 在推理/蒸馏侧通过确定性强制蒸馏加速并行解码，而 GoldiMask 仅改动 SFT 训练机制就在同一 dParallel 置信度阈值解码器下额外减少 15%–21% 步数，两者在训练与解码两端天然互补。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 首次将扩散语言模型 SFT 的揭示-监督耦合形式化为非单调次模最大化并结合注水加权，建模优雅且直击痛点。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 3 基座、3 训练语料、推理/代码/并行解码及详尽的理论与实证附录，但缺少超长序列和墙钟推理延迟实测。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰克制，理论推导、实验边界与局限性交代诚实透明，极少夸大其词。
- 价值: ⭐⭐⭐⭐☆ 即插即用的扩散 SFT 范式，开销与现有自适应方法持平却同时带来准确率与并行解码步数双收益，对离散扩散后训练极具参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Clock Diffusion: Efficient Semi-Autoregressive Continuous Diffusion Language Models](clock_diffusion_efficient_semi-autoregressive_continuous_diffusion_language_mode.md)
- [\[ICLR 2027\] On Trajectory-Aware Training for Masked Diffusion Language Models](on_trajectory-aware_training_for_masked_diffusion_language_models.md)
- [\[ICLR 2027\] Learned Relay Representations for Forward-Thinking Discrete Diffusion Models](learned_relay_representations_for_forward-thinking_discrete_diffusion_models.md)
- [\[ACL 2026\] Investigating the Representation of Backchannels and Fillers in Fine-tuned Language Models](../../ACL2026/llm_nlp/investigating_the_representation_of_backchannels_and_fillers_in_fine-tuned_langu.md)
- [\[ICLR 2026\] Planner Aware Path Learning in Diffusion Language Models Training](../../ICLR2026/llm_nlp/planner_aware_path_learning_in_diffusion_language_models_training.md)

</div>

<!-- RELATED:END -->
