---
title: >-
  [论文解读] Not How Many, But Which: Parameter Placement in Low-Rank Adaptation
description: >-
  [ICLR 2027][模型压缩][参数高效微调] 本文揭示了极稀疏 LoRA 中「训练哪些参数」在 SFT 与 RL 下的根本分化：通过初始化阶段仅 50 次前向反向传播计算梯度幅度或对角 Fisher 得分，挑选不到 0.05% 的 $\mathbf{B}$ 矩阵元素即可在基座模型的 GRPO 强化学习中完全恢复全量 LoRA 性能，而随机选参则彻底失效。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "参数高效微调"
  - "LoRA 稀疏化"
  - "参数放置"
  - "GRPO 强化学习"
  - "梯度结构"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/not_how_many_but_which_parameter_placement_in_low-rank_adaptation/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/not_how_many_but_which_parameter_placement_in_low-rank_adaptation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Not How Many, But Which: Parameter Placement in Low-Rank Adaptation

**会议**: ICLR 2027  
**arXiv**: [2605.12207](https://arxiv.org/abs/2605.12207)  
**OpenReview**: [https://openreview.net/forum?id=v9o0A0YbXt](https://openreview.net/forum?id=v9o0A0YbXt)  
**领域**: 模型压缩  
**关键词**: 参数高效微调, LoRA 稀疏化, 参数放置, GRPO 强化学习, 梯度结构  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/not_how_many_but_which_parameter_placement_in_low-rank_adaptation/](https://papernotes.org/ICLR2027/model_compression/not_how_many_but_which_parameter_placement_in_low-rank_adaptation/)  

## 一句话总结
本文揭示了极稀疏 LoRA 中「训练哪些参数」在 SFT 与 RL 下的根本分化：通过初始化阶段仅 50 次前向反向传播计算梯度幅度或对角 Fisher 得分，挑选不到 0.05% 的 $\mathbf{B}$ 矩阵元素即可在基座模型的 GRPO 强化学习中完全恢复全量 LoRA 性能，而随机选参则彻底失效。

## 研究背景与动机
低秩适应（LoRA）已成为大语言模型参数高效微调（PEFT）的默认方案，近年来的 VeRA、FourierFT、LoRA-XS 等工作进一步把可训练参数压到极小规模，甚至有研究在指令微调模型上用随机低维投影仅靠十几个参数完成推理强化学习。然而，这一整条研究路线隐含了一个未经检验的假设：微调效果主要由「训练多少参数」决定，而「具体训练哪些参数」无关紧要。已有研究在监督微调（SFT）中通过超参和随机种子搜索发现，随机抽取的极少量参数确实能恢复可观性能，但这究竟是微调的普遍规律，还是只适用于特定训练范式的表象？

作者在将极稀疏 LoRA 从 SFT 推向基座模型的 GRPO 强化学习时，发现了尖锐的范式分化：在 SFT 下，随机选参和有信息选参的差距很小；但在基座模型的 GRPO 下，无论如何调大预算或缩放因子，随机放置都完全停留在基座水平，无法学到任何有效策略。背后的核心矛盾在于两种范式的梯度几何截然不同——SFT 梯度低秩、跨步方向高度一致，几乎任意子集都能沿主方向稳定累积更新；而 GRPO 梯度高秩、跨步近乎正交，绝大多数坐标的更新在步间互相抵消，呈随机游走状态，只有极少数梯度方向稳定的元素才能保留学习信号。

由此，本文把「参数量」与「参数身份」解耦，正式提出 LoRA 中的参数放置问题（parameter placement problem），并利用标准 LoRA 初始化 $\mathbf{B}=\mathbf{0}$ 时模型输出与预训练模型完全一致的特性，在训练前直接从初始梯度统计量中定位高信号子集。**核心 idea：冻结 $\mathbf{A}$ 并将极稀疏预算全部投入 $\mathbf{B}$，在初始化时用少量监督前向反向传播计算每个元素的梯度均值幅度 $\hat{S}$ 或对角 Fisher 得分 $\hat{F}$，以全局 top-$k$ 掩码锁定残差流接口处的稳定「电路」参数，在极低开销下于高噪 GRPO 中恢复甚至超越全量 LoRA。**

## 方法详解

### 整体框架
给定一个在所有线性层插入 LoRA 适配器 $\{\mathbf{B}^{(\ell)}, \mathbf{A}^{(\ell)}\}$ 的预训练模型，方法首先冻结所有 $\mathbf{A}^{(\ell)}$（保持随机初始化）并将 $\mathbf{B}^{(\ell)}$ 置零，把全部 $k$ 个可训练参数预算集中在 $\mathbf{B}$ 矩阵上。随后进入极短的「电路发现」阶段：在目标训练分布上执行 $N=50$ 次监督交叉熵的前向反向传播，逐元素累计初始梯度统计量并给出得分。最后，跨全网所有层按得分选取全局 top-$k$ 元素生成二值掩码，在后续的 SFT 或 GRPO 训练中通过梯度钩子固定只更新这 $k$ 个元素，同时配合 $\alpha$ 缩放补偿稀疏适配器范数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练模型 + 全线性层 LoRA<br/>A 随机初始化并冻结, B = 0"] --> B["冻结 A 与 B-only 预算分配<br/>将全部 k 个参数集中于 B"]
    B --> C["初始化电路发现<br/>N=50 次监督前向反向传播<br/>计算梯度幅度 Ŝ 或对角 Fisher F̂"]
    C --> D["全局 Top-k 稀疏掩码训练<br/>梯度钩子 m ⊙ ∇B + α 缩放"]
    D -->|SFT 或 GRPO| E["推理与部署<br/>仅 k 个非零 B 元素, 合并回基座"]
```

### 关键设计

**1. 冻结 A 与 B-only 预算分配：消除初始化零梯度浪费**

如果在固定参数预算 $k$ 下把一半名额分给 $\mathbf{A}$、一半给 $\mathbf{B}$，在 $\mathbf{B}=\mathbf{0}$ 的初始化点，$\mathbf{B}\mathbf{A}\mathbf{x}=\mathbf{0}$ 对任何 $\mathbf{A}$ 都成立，导致 $\nabla_{\mathbf{A}}\mathcal{L}=\mathbf{0}$。这意味着分配给 $\mathbf{A}$ 的参数在训练初期完全闲置，即便后续 $\mathbf{B}$ 离开零点，$\mathbf{A}$ 的梯度仍被很小的 $\|\mathbf{B}\|$ 压制，白白挤占极稀疏条件下的宝贵容量。

因此本文沿用固定随机投影的思路，彻底冻结 $\mathbf{A}$ 并将全部 $k$ 个可训练名额分配给 $\mathbf{B}$。问题被严格形式化为：为各层选择二值掩码 $\mathbf{m}^{(\ell)} \in \{0,1\}^{h_\ell \times r_\ell}$ 满足 $\sum_\ell \|\mathbf{m}^{(\ell)}\|_0 = k$，训练时只更新 $\{\mathbf{m}^{(\ell)} \odot \mathbf{B}^{(\ell)}\}$。实验表明，在匹配预算下只训 $\mathbf{B}$ 全面压制同时训 $\mathbf{A}+\mathbf{B}$：例如在 Qwen2.5-1.5B、$k=1600$ 的 GSM8K 上，只训 $\mathbf{B}$ 达到 61.2%，而 $\mathbf{A}+\mathbf{B}$ 只有 9.3%。

**2. 初始化电路发现：用 50 步梯度统计量锁定高信号元素**

为了在不增加明显训练成本的前提下识别出能在高噪更新中存活的关键元素，本文利用 $\mathbf{B}=\mathbf{0}$ 时模型预测等同于原预训练模型的性质，直接取前 $N$ 个样本的初始梯度 $g_{k,ij} = [\nabla_{\mathbf{B}}\mathcal{L}(x_k)]_{ij}$ 定义两种逐元素打分函数：

$$\hat{S}_{ij} = \left|\frac{1}{N}\sum_{k=1}^{N} g_{k,ij}\right|, \qquad \hat{F}_{ij} = \frac{1}{N}\sum_{k=1}^{N} g_{k,ij}^2$$

梯度幅度得分 $\hat{S}_{ij}$ 估计期望梯度的绝对值 $|\mathbb{E}[g_{ij}]|$，专门筛出跨样本方向一致、损失面有持续推力的元素；对角 Fisher 得分 $\hat{F}_{ij}$ 估计二阶矩 $\mathbb{E}[g_{ij}^2] = \mu_{ij}^2 + \sigma_{ij}^2$，同时捕捉均值推力和扰动敏感度。由于得分分布呈极端重尾特征（头部元素比中位数高出 $100\text{--}1000\times$），哪怕 $N=50$ 就足以和 $N=100$ 的参考集保持 97%–99% 的 top-10K 重合度。尤为实用的是，即便下游要做 GRPO 强化学习，发现阶段依然只需跑标准监督交叉熵损失，无需优化器状态，在单卡上对 7B 模型也仅耗时 8.5 秒（不到 SFT 计算量的 0.5%、GRPO 的 0.2%），发现出的 10K 电路仅占不到 40 KB 且可跨实验复用。

**3. 全局 Top-k 稀疏掩码训练：凭梯度几何差异解释范式分化并自动分配层与模块**

拿到全网所有线性层的得分后，方法不按层均分，而是全局挑选 top-$k$ 元素构建二值掩码，在反向传播时通过梯度钩子执行 $\nabla \mapsto \nabla \odot \mathbf{m}$（零入选元素的层直接设 `requires_grad=False`）。同时，因为极稀疏掩码会显著缩小适配器有效更新范数，稀疏训练将缩放系数设为 $\alpha = 32 \times r$（如 $r=32$ 时 $\alpha=1024$，而全量 LoRA 为 $\alpha=32$）。

作者从梯度信号保留率 $\rho(\mathbf{m}, g) = \|\mathbf{m}\odot g\|^2 / \|g\|^2$ 和步间累积效率解释了为何该机制在 GRPO 中不可或缺：虽然全局 top-0.05% 的 $\mathbf{B}$ 元素能捕获约 8%–15% 的单步梯度能量（比随机高 $160\text{--}300\times$），但单步能量并非全部原因。在 SFT 下，梯度有效秩仅 2.0–5.8，步间余弦相似度高达 0.61–0.85，81%–93% 的梯度能量能相干累积，所以随机子集也能沿主方向学到东西；而在 GRPO 下，梯度有效秩升至 7.7–21.8，步间余弦相似度跌至 $-0.03$ 至 $0.04$，累积效率仅 18%–28%，绝大多数坐标在随机游走中互相抵消，唯有全局 top-$k$ 选出的方向稳定子集才能产生净位移（GRPO 下电路元素的累积更新能量是随机元素的 $1.4\text{--}2.1\times$）。跨层全局挑选还自动将大部分预算集中到前 20% 浅层，以及直接读写残差流的 V、O、Down 模块（在 VLM 中甚至自动把 73%–99% 的预算导向视觉编码器瓶颈）。

### 损失函数 / 训练策略
- **电路发现**：在目标训练集（如 GSM8K train、MATH train 或 Alpaca）上以 bfloat16、batch size 1、最大长度 1024 执行 $N=50$ 次监督交叉熵前向反向传播，累计梯度存 CPU（7B 仅占 178 MB）。
- **GRPO 训练**：Qwen2.5 基座模型采用 DAPO（1.5B/3B GSM8K）或 DR-GRPO（3B MATH、7B），$\beta=0$，lr $1\times 10^{-6}$，每提示采样 4 条回复，二值正确性奖励（`math_verify` 符号校验），训练 2,000 步；Llama 指令模型采用 4-bit Unsloth + BNPO 损失（$\beta=0.002$）。
- **SFT 训练**：使用 TRL `SFTTrainer` 在 Alpaca / Bespoke-Stratos / MathV360K 上微调，默认 rank 32、lr $2\times 10^{-4}$（7B/8B 降至 $5\times 10^{-5}$）、1,000 步；所有主评测均使用温度 0.0 贪心解码，OOD 采用 $n=64$、温度 0.7 测 `pass@k`。

## 实验关键数据

### 主实验

下表汇总了 GRPO 强化学习在 GSM8K 与 MATH-500 上的主结果（贪心解码准确率 %；标 `★` 为 $k=10\text{K}$，其余为 $k=50\text{K}$，不到适配器参数的 0.1%）：

| 模型 | 任务 | Pretrained | Random | $\hat{S}$ (本文) | $\hat{F}$ (本文) | Full LoRA |
|------|------|------------|--------|------------------|------------------|-----------|
| Qwen2.5-1.5B★ | GSM8K | 9.5 | 9.8 | **64.2** | 63.2 | 62.8 |
| Qwen2.5-3B★ | GSM8K | 62.1 | 62.3 | 70.6 | **73.6** | 71.9 |
| Qwen2.5-7B | GSM8K | 79.3 | 79.6 | 85.2 | 86.3 | **87.6** |
| Llama-3.2-3B-Inst | GSM8K | 70.4 | 67.9 | 73.9 | 72.6 | **74.7** |
| Llama-3.1-8B-Inst | GSM8K | 82.9 | 83.4 | 86.2 | 85.9 | **86.4** |
| Qwen2.5-1.5B★ | MATH-500 | 17.4 | 18.8 | **43.6** | 42.2 | 41.4 |
| Qwen2.5-3B | MATH-500 | 50.6 | 51.0 | 60.4 | **63.2** | 62.6 |
| Qwen2.5-7B | MATH-500 | 53.6 | 55.2 | 74.8 | **76.0** | 74.6 |
| Llama-3.2-3B-Inst | MATH-500 | 43.6 | 50.2 | 50.8 | **51.0** | 50.8 |
| Llama-3.1-8B-Inst | MATH-500 | 50.4 | 53.2 | 54.6 | 55.8 | **56.6** |

在 SFT 方面，Alpaca 指令微调（7 基准 5 种子均值）中随机与电路差距温和（如 Qwen2.5-7B 在 $k=100\text{K}$ 下 Random 71.1%、$\hat{S}$ 71.4%、$\hat{F}$ 71.5%、Full LoRA 71.5%）；多模态 MathVista 上 Qwen2.5-VL-7B 在 $k=10\text{K}$ 时 $\hat{S}$ 达 67.8%，略超 Full LoRA（66.9%）；而在较难的 Bespoke-Stratos → GPQA Diamond（$k=5\text{K}$）上，$\hat{S}$（43.3%）领先 Random（41.1%）与 $\hat{F}$（31.1%），与 Full LoRA（50.7%）仍有差距。

### 消融实验

下表对比了不同打分函数（元素级 vs 行级）在 Qwen2.5-1.5B 上的 GSM8K 表现（SFT 用 $k=5\text{K}$，GRPO 用 $k=10\text{K}$；Base = 9.5%），以及 Qwen2.5-1.5B/3B 上的 GRPO 极稀疏预算缩放：

| 配置 / 打分方式 | 范式 | 预算 $k$ | GSM8K (%) | 说明 |
|-----------------|------|----------|-----------|------|
| Full LoRA | GRPO | 全量 (~20.6M) | 62.8 | 1.5B 基线 |
| Random | GRPO | 1K / 5K / 10K | 9.5 / 9.8 / 9.5 | 全预算彻底失效，调大 $\alpha$ 至 4096 仍停在 9.3–9.8% |
| $\hat{S}$ (元素级梯度幅度) | GRPO | 1K / 5K / 10K | 43.2 / 62.2 / **64.2** | 随预算平滑提升，10K 超越全量 LoRA |
| $\hat{F}$ (元素级对角 Fisher) | GRPO | 1K / 5K / 10K | 47.5 / 62.8 / 63.2 | 1K 极稀疏下领先 $\hat{S}$，10K 匹配全量 LoRA |
| Weight Magnitude (元素级) | GRPO | 10K | 34.2 | 纯权重幅值在 GRPO 下大幅崩塌 |
| Wanda (元素级) | GRPO | 10K | 44.8 | 权重×梯度在 GRPO 下仅恢复部分性能 |
| Row Fisher / Row Mag / Row Wanda | GRPO | ~10K (行级) | 41.6 / 33.1 / 43.2 | 粗粒度选整行远逊于元素级电路 |
| $\hat{F}$ (Qwen2.5-3B, MATH-500) | GRPO | 1K (0.002%) | **62.4** | 仅 1,000 参数几乎追平 Full LoRA (62.6%) |

### 关键发现
- **梯度结构决定放置是否关键**：Table 1 显示，在 MATH 上 Qwen2.5-1.5B/3B/7B 的 SFT 梯度有效秩仅 2.0–5.8、步间余弦 0.61–0.85、累积效率 0.81–0.93；而 GRPO 梯度有效秩高达 7.7–21.8、步间余弦 $-0.03$ 至 $0.04$、累积效率仅 0.18–0.28。合成 2 层 MLP 实验进一步证实，稠密信号下随机与有信息选参无差别，集中稀疏+高噪信号下仅 2% 预算的有信息选参即可逼近全量 LoRA。
- **电路高度集中在浅层与残差流接口，并呈现「读者 vs 写者」分化**：Top-10K 电路有 70%–98% 落在前 0–4 层；虽然 Gate 和 Up 占了 $\mathbf{B}$ 总参数的 76.8%，在电路中却严重欠代表，而只占 0.9% 参数的 V 占据了 21.3%–39.2% 的名额，7B 上 O 更占 38.2%–59.9%。SVD 与梯度符号一致性分析揭示了双因素机制：梯度符号一致只是必要条件（Gate/Up 一致性也很高），真正入选的是位于残差流接口的两类模块——高左奇异向量对齐的「注意力读者」（V、K）与高谱集中度的「残差写者」（O、Down），且该分化在 Qwen2.5 与 Llama-3.2 间跨架构保持一致。
- **OOD 泛化与隐式正则化**：不同数学数据集（GSM8K、MATH、NuminaMath）发现的电路重合率达 21%–30%（比随机高数百倍）。在 Qwen2.5-3B 上，MATH 训练的 $\hat{F}$（50K）在跨任务 GSM8K（74.4% vs 73.8%）和 AMC 2023（pass@1 35.0% vs 32.5%、pass@64 达 100%）上匹配或超越 Full LoRA；在 GSM8K→MATH-500 迁移中，Full LoRA 严重掉点至 34.2%（低于基座 14.8pp），而 $\hat{S}$（10K）反升至 53.8%。
- **因果敲除与行为动力学验证**：对已训练好的全量 LoRA 按 $\hat{F}$ 得分从高到低置零，掉点速度在全部 4 组配置中显著快于随机置零（7B MATH 最大差距 $-12.2\text{pp}$），证明得分确实定位了因果功能参数。Logit lens 分析显示，尽管电路参数集中在浅层，其引发的词表分布变化在深层逐层放大；随机电路虽然产生了相近的权重有效范数变化，输出分布相对基座的偏移却几乎为零。

## 亮点与洞察
- **把「SFT 随机选参有效」与「RL 随机选参崩塌」统一在梯度几何框架下**：论文没有止步于提出一个剪枝打分器，而是用有效秩、步间余弦相似度、累积效率和合成高噪实验把两种训练范式的差异讲透了。这解释了为什么以往在 SFT 或已指令微调模型上成立的「极少随机参数即可激发能力」结论，迁移到基座模型 RL 时会突然失效。
- **用监督交叉熵初始梯度零成本预测 GRPO 关键子集**：电路发现阶段不需要跑昂贵的 RL 采样 rollout，仅靠 50 步标准交叉熵前向反向传播就能在 10 秒内找出 GRPO 下真正能累积位移的元素。最巧妙的是，这套跨范式迁移之所以成立，是因为它捕捉的是基座模型在残差流接口处的固有结构敏感性，而非某个特定优化轨迹的偶然噪声。
- **自动定位多模态架构的训练瓶颈**：在 Qwen2.5-VL-7B 的 MathVista 实验中，全局 top-$k$ 不靠人工先验就自动把 73%（$\hat{S}$）到 99%（$\hat{F}$）的预算分配给视觉编码器，而随机选参按参数比例把 84% 扔进了已经擅长数学的语言模型。这一思路可直接迁移到任意多模块/多模态 PEFT 场景，作为「先诊断瓶颈模块、再分配适配器预算」的通用前处理工具。

## 局限与展望
- **RL 实验任务面偏窄**：作者明确指出 GRPO 实验仅覆盖数学推理（GSM8K、MATH-500）及二值正确性奖励，代码生成、多轮对话或软奖励（如 RM 打分）场景下梯度结构分化是否同样极端仍待验证。
- **缺少实际系统加速的稀疏算子实现**：当前实现依赖反向传播梯度钩子 $\nabla \odot \mathbf{m}$ 对稠密 $\mathbf{B}$ 矩阵做掩码，显存与计算量在训练期并未真正降到 $O(k)$；虽然论文指出可通过自定义稀疏核和 7B 以上规模的通信压缩兑现收益，但尚未给出端到端实测加速数据。
- **依赖固定初始掩码与超参缩放**：掩码在训练前一次性静态锁定，且需要人工将稀疏适配器的 $\alpha$ 放大到 $32 \times r$ 才能补偿更新范数；在长周期、分布剧烈漂移的持续学习或复杂推理任务中，动态周期性重估电路或自适应缩放可能进一步提升上限。
- **可改进方向**：结合结构化块稀疏或行/列混合稀疏以适配 GPU Tensor Core，实现真正的 $O(k)$ 训练加速；并将该电路发现机制与 LoRA+、DoRA 或量化 QLoRA 结合，测试在 32B–70B 大模型分布式 RL 中的通信压缩收益。

## 相关工作与启发
- **vs VeRA / FourierFT / LoRA-XS / Morris et al. (2026)**：这些极低参数 PEFT 方法通过共享随机基、傅里叶基或随机低维投影压缩参数量，本质上属于「无信息随机基」；本文不改变标准 $\mathbf{B}\mathbf{A}$ 参数化，而是证明在基座模型 GRPO 下，随机放置完全失效，必须依靠梯度统计量做有信息的元素级放置。
- **vs AdaLoRA / SoRA / SparseAdapter / LoRA-Drop**：这类方法在训练中或训练后按奇异值、秩或整层重要性动态剪枝与分配预算；本文在训练前 $\mathbf{B}=\mathbf{0}$ 处一次性完成元素级静态选参，零迭代剪枝开销，且在极稀疏（$<0.05\%$）的 RL 场景中显著优于粗粒度行级选择。
- **vs SNIP / Wanda / Movement Pruning**：经典剪枝利用初始梯度或权重幅值筛选连接，但本文对比表明 Wanda 与 Weight Magnitude 在高噪 GRPO 下会严重退化（仅 34.2%–44.8%），只有直接反映梯度一致性和敏感度的 $\hat{S}$ 与 $\hat{F}$ 能在 SFT 与 GRPO 下全部稳定胜出。
- **vs LoRA-FA**：LoRA-FA 提出冻结 $\mathbf{A}$ 只训 $\mathbf{B}$ 以节省激活显存；本文进一步在极稀疏预算下证明 $\mathbf{B}$-only 是避免初始化零梯度浪费的必要前提，并在此基础上深入到 $\mathbf{B}$ 矩阵内部的元素级放置问题。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 清晰提出并形式化 LoRA 参数放置问题，用梯度秩与步间对齐机制漂亮解释了 SFT 与 RL 下的截然相反现象。
- 实验充分度: ⭐⭐⭐⭐☆ 覆盖 1.5B–8B 多家族基座/指令模型与 VLM、SFT/GRPO/OOD、因果敲除、SVD 与动力学分析，唯独 RL 任务局限于数学领域且缺少稀疏核实际加速测试。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑严密、叙事克制，从现象观察、理论解释、合成验证到实证解剖环环相扣，附录细节极为扎实。
- 价值: ⭐⭐⭐⭐☆ 兼具理论洞见与工程实用性，10 秒即可定位高杠杆参数并在 OOD 上起正则化作用，对未来极高效 RL 后训练和分布式通信压缩启发很大。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Come Together, But Not Right Now: A Progressive Strategy to Boost Low-Rank Adaptation](../../ICML2025/model_compression/come_together_but_not_right_now_a_progressive_strategy_to_boost_low-rank_adaptat.md)
- [\[ACL 2026\] Not All Directions Matter: Towards Structured and Task-Aware Low-Rank Model Adaptation](../../ACL2026/model_compression/not_all_directions_matter_towards_structured_and_task-aware_low-rank_model_adapt.md)
- [\[ICLR 2027\] Parameter-Efficient Temporal Domain Generalization](parameter-efficient_temporal_domain_generalization.md)
- [\[AAAI 2027\] HERA: High Effective Rank Adaptation via Kronecker-Structured Bases for Parameter-Efficient Fine-Tuning](../../AAAI2027/model_compression/hera_high_effective_rank_adaptation_via_kronecker-structured_bases_for_parameter.md)
- [\[ACL 2025\] Low-Rank Interconnected Adaptation across Layers](../../ACL2025/model_compression/low-rank_interconnected_adaptation_across_layers.md)

</div>

<!-- RELATED:END -->
