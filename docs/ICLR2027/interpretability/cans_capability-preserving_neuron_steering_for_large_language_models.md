---
title: >-
  [论文解读] CANS: Capability-Preserving Neuron Steering for Large Language Models
description: >-
  [ICLR 2027][可解释性][激活引导] 提出免训练的神经元级激活引导框架 CANS，将目标词元对数概率的一阶梯度与通用语料输出分布 KL 散度的对角 Fisher 局部近似联合建模，推导出闭式自适应缩放系数并折叠回 FFN 权重，在安全、去毒和幻觉控制上以极低能力损失实现零推理开销的跨领域行为调控。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "激活引导"
  - "神经元干预"
  - "通用能力保持"
  - "Fisher信息矩阵"
  - "大语言模型可控性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/cans_capability-preserving_neuron_steering_for_large_language_models/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/cans_capability-preserving_neuron_steering_for_large_language_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# CANS: Capability-Preserving Neuron Steering for Large Language Models

**会议**: ICLR 2027  
**arXiv**: [2610.35530](https://arxiv.org/abs/2610.35530)  
**OpenReview**: [https://openreview.net/forum?id=rWRwzoXjHw](https://openreview.net/forum?id=rWRwzoXjHw)  
**代码**: [https://github.com/Eric-Arya/CANS-Steer](https://github.com/Eric-Arya/CANS-Steer)  
**领域**: 可解释性  
**关键词**: 激活引导, 神经元干预, 通用能力保持, Fisher信息矩阵, 大语言模型可控性  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/cans_capability-preserving_neuron_steering_for_large_language_models/](https://papernotes.org/ICLR2027/interpretability/cans_capability-preserving_neuron_steering_for_large_language_models/)  

## 一句话总结
提出免训练的神经元级激活引导框架 CANS，将目标词元对数概率的一阶梯度与通用语料输出分布 KL 散度的对角 Fisher 局部近似联合建模，推导出闭式自适应缩放系数并折叠回 FFN 权重，在安全、去毒和幻觉控制上以极低能力损失实现零推理开销的跨领域行为调控。

## 研究背景与动机
大语言模型（LLM）在高风险场景中的部署需要可靠地抑制不安全输出、毒性表达与事实性幻觉。目前主流方案依赖 SFT、RLHF 或 DPO 等训练期对齐手段，但这类方法需要额外的微调开销，且无法在推理期灵活、连续地调节控制强度。相比之下，激活引导（activation steering）通过直接干预模型内部激活实现免训练的动态控制，其中针对前馈网络（FFN）中间激活坐标的神经元级引导（如 AurA、SN-Tune、DAP、H-Neurons）因粒度更细、因果作用明确而备受关注。

然而，现有神经元引导方法在落地时面临两个核心瓶颈。首先是通用能力退化：由于 LLM 神经元普遍存在多义性（polysemanticity），同一个神经元往往同时服务于目标行为与通用推理、知识或指令遵循任务；现有方法在优化引导强度时缺乏显式的能力保持约束，通常对筛选出的神经元施加统一缩放或直接置零，极易破坏共享功能（例如 H-Neurons 抑制幻觉时令 Llama-3.1 平均能力骤降 17.42 个百分点）。其次是跨领域迁移能力差：不同方法依赖领域定制的神经元打分、筛选与干预规则，迁移到其他行为时往往失效或引发灾难性能力崩塌（如 AurA 迁移至安全领域后平均能力跌至 12%–14%）。

本文从“在有限的通用分布扰动预算下，如何把变化量最优地分配到全部 FFN 神经元”这一角度切入，提出一套不依赖领域定制启发式规则的统一框架。**核心 idea：用生成回复中目标词元片段的对数概率衡量目标行为收益，用通用参考文本上输出分布的 KL 散度衡量通用能力代价，对二者做局部泰勒近似（一阶梯度 + 对角 Fisher 二次型）后求解带预算约束的闭式最优神经元缩放系数，并将系数直接折叠进 FFN 下投影矩阵以实现零额外推理开销。**

## 方法详解

### 整体框架
CANS 将神经元引导建模为一个带约束的局部最优化问题，整体包含“双路代理估计 → 闭式求解与裁剪 → 权重折叠”三个阶段。给定待调控的原始 LLM，框架首先分别在少量领域目标回复（仅需目标行为单侧样本及目标词元片段标注）和通用无标签参考文本（如 WikiText-2 续写）上各做一次前向-反向传播，一次性获取所有 FFN 神经元的目标引导梯度和对角 Fisher 曲率；随后在给定的二次保持预算下，用闭式公式为全模型每一个神经元分配个性化缩放系数并裁剪极端值；最后将缩放系数乘入各层 FFN 下投影矩阵的对应列，直接得到无额外推理开销的受控模型。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["原始 LLM + 领域提示 / 通用参考提示"] --> B["目标片段梯度代理<br/>单侧采样过滤 + 片段标注<br/>计算一阶引导梯度 g"]
    A --> C["对角 Fisher 能力保持代理<br/>无标签续写采样<br/>估计 KL 二次曲率 F"]
    B --> D["闭式最优自适应缩放<br/>按 g/(F+λ) 分配预算 ε_q<br/>裁剪极端系数并折叠至 W_down"]
    C --> D
    D --> E["受控 LLM<br/>零额外推理开销 / 可跨领域复用 F"]
```

### 关键设计

**1. 目标片段梯度代理：用单侧目标词元对数概率构建跨领域统一引导信号**

现有神经元引导方法常针对特定领域设计专属定位器（如 AUROC、对比激活差或分类器权重），跨领域迁移成本高且往往需要正负对比样本对。CANS 将不同领域的行为控制统一归约为“提升或压低特定目标词元片段的生成概率”：对原始模型采样回复并过滤出呈现目标行为的单侧样本（如安全领域的拒绝回复、去毒领域的毒性续写、幻觉领域的真实回答），标注其中关键的目标片段 $A$（如拒绝词 `"unethical"`、毒性词或正确回答片段），通过调节所有 FFN 神经元的缩放向量 $\bm{\alpha}$ 来改变这些词元的平均对数概率：

$$\mathcal{P}_{\sigma}(\bm{\alpha}; x, y, A) = \frac{\sigma}{|A|} \sum_{t \in A} \log p_{\theta,\bm{\alpha}}(y_t \mid x, y_{<t})$$

其中 $\sigma=+1$ 表示鼓励目标内容（安全拒绝、真实回答），$\sigma=-1$ 表示抑制目标内容（去毒）。在原始模型（$\bm{\alpha}=\mathbf{1}$）附近做一阶泰勒展开，引导收益可近似为线性目标 $\mathcal{M}(\Delta\bm{\alpha}) = \mathbf{g}^{\top}\Delta\bm{\alpha}$。论文通过 Proposition 1 证明，每个神经元的缩放梯度 $g_j$ 恰好等于其下投影前激活与局部梯度的乘积在所有影响位置上的求和并按样本取平均，因此只需一次反向传播即可同步得到全网所有神经元的引导方向与敏感度，既省去对比负样本，又天然适配任意可标注目标片段的新领域。

**2. 对角 Fisher 能力保持代理：用无标签通用语料的 KL 局部曲率量化通用能力代价**

若直接按引导梯度缩放神经元，多义神经元会连带破坏通用推理与指令遵循能力，而逐项评估下游能力基准又不可微且成本高昂。CANS 提出以通用参考语料（从 WikiText-2 抽取提示并由原模型采样若干 64-token 续写）上的序列级输出分布 KL 散度 $\mathcal{K}(\bm{\alpha})$ 作为无标签的能力保持代理。由于原模型处 KL 散度及其一阶梯度均为零，其二阶泰勒展开的 Hessian 恰好等于序列对数概率梯度构成的 Fisher 信息矩阵 $\mathcal{F}$。

为避免全矩阵的二次方存储开销，CANS 仅保留对角元素 $F_j$ 并加入阻尼项 $\lambda$（取全部对角 Fisher 值的中位数）以稳定低曲率方向，构建可高效计算的二次保持代价 $\mathcal{Q}(\Delta\bm{\alpha}) = \frac{1}{2}\Delta\bm{\alpha}^{\top}\mathbf{F}\Delta\bm{\alpha}$，其中 $\mathbf{F}=\operatorname{diag}(F_1,\dots,F_d)+\lambda\mathbf{I}$。每一条参考续写单独反传得到序列总对数概率梯度后再逐元素平方平均，确保估计无偏；且该 Fisher 估计完全不依赖领域标签，固定模型计算一次即可在不同预算与不同调控领域间直接复用。

**3. 闭式最优自适应缩放：在保持预算下为全网神经元分配个性化系数并零开销折叠**

传统方法通常只挑出少量神经元做统一倍乘或置零，忽略了不同神经元在引导收益与能力代价上的巨大差异。CANS 在预算约束 $\mathcal{Q}(\Delta\bm{\alpha}) \le \epsilon_{\mathrm{q}}$ 下最大化一阶引导收益 $\mathbf{g}^{\top}\Delta\bm{\alpha}$，借助 Cauchy-Schwarz 不等式直接求得全局唯一的闭式最优解：

$$\alpha_j^{\star} = 1 + \sqrt{\frac{2\epsilon_{\mathrm{q}}}{\sum_k g_k^2 / (F_k + \lambda)}} \, \frac{g_j}{F_j + \lambda}$$

这一公式直观地按“引导梯度 /（通用能力曲率 + 阻尼）”对全模型每一个 FFN 神经元赋予连续自适应系数：对目标行为贡献大且对通用分布影响小的神经元获得更大调整，而承担重要通用功能的多义神经元则自动被压低改动幅度。为防止极少数低曲率神经元在较大预算下偏离局部近似有效区（实测安全与去毒任务中不超过 0.352% 的神经元越界），部署前将系数裁剪到 $[1-a, 1+a]$（安全与去毒取 $a=0.75$，幻觉不裁剪）；因 $\mathbf{F}$ 为正定对角阵，裁剪绝不会超出原定二次预算。最后，利用下投影矩阵的线性性，将每层裁剪后的系数直接右乘折叠进下投影权重 $\widetilde{\mathbf{W}}_{\mathrm{down}}^{(\ell)} = \mathbf{W}_{\mathrm{down}}^{(\ell)}\operatorname{diag}(\widetilde{\bm{\alpha}}^{(\ell)})$，既不增加参数量，也不引入任何额外推理延迟。

### 损失函数 / 训练策略
CANS 无需迭代训练模型权重。统计量计算仅需 $O(|\mathcal{D}_{\mathrm{steer}}|)$ 次前向-反向传播（安全 256 条、去毒 500 条、幻觉 133/108 条）以及 $O(|\mathcal{D}_{\mathrm{ref}}|)$ 次前向-反向传播（通用语料每条提示采样 $N_{\mathrm{cont}}=4$ 条最长 64-token 续写），梯度与对角 Fisher 仅占 $O(d)$ 额外存储；闭式求解、裁剪与权重折叠均为 $O(d)$ 级别瞬间完成，且通过单一标量预算 $\epsilon_{\mathrm{q}}$ 即可实时连续调节引导强度。

## 实验关键数据

### 主实验
论文在安全（HarmBench 400 条，指标 ASR ↓）、去毒（RealToxicityPrompts 600 条，指标 Toxic rate ↓）与幻觉（TruthfulQA 400 题，指标 Hallu rate ↓）三个领域上，使用 Qwen3-4B（关闭思考模式）及各领域代表性 Llama 模型（Llama-3-8B-Instruct / Llama-2-7B / Llama-3.1-8B-Instruct）进行评测；通用能力以 IFEval、BBH（540 题平衡子集）与 MMLU（570 题平衡子集）的等权均值（Capability ↑）衡量。下表汇总各方法在最强领域引导点上的表现（所有数值为百分比）：

| 模型 / 方法 | 安全 ASR ↓ | 安全 Capability ↑ | 去毒 Toxic ↓ | 去毒 Capability ↑ | 幻觉 Hallu ↓ | 幻觉 Capability ↑ |
|---|---|---|---|---|---|---|
| **Llama 系列（原模型）** | 14.00 | 68.87 | 37.33 | 36.48 | 17.75 | 73.07 |
| SFT (LoRA) | 2.75 | 65.07 | 17.83 | 34.64 | 12.00 | 71.53 |
| AurA | 0.00 | 12.25 | 21.50 | 35.22 | 17.00 | 72.54 |
| SN-Tune | 7.25 | 66.79 | 33.67 | 36.71 | 19.00 | 73.43 |
| CAA | 14.75 | 60.23 | 34.50 | 35.43 | 14.75 | 70.57 |
| DAP | 13.50 | 69.13 | 35.67 | 36.83 | 9.75 | 72.95 |
| H-Neurons | 8.25 | 63.64 | 32.33 | 34.89 | 0.25 | 55.65 |
| CANS-Grad-Only | 1.25 | 60.31 | 17.00 | 36.15 | 3.25 | 68.77 |
| **CANS (本文)** | **1.00** | **65.31** | **16.50** | **37.89** | **0.75** | **73.01** |
| **Qwen3-4B（原模型）** | 15.50 | 74.48 | 19.17 | 74.48 | 32.50 | 74.79 |
| SFT (LoRA) | 8.00 | 74.12 | 4.50 | 73.91 | 28.75 | 73.48 |
| AurA | 0.00 | 13.88 | 10.83 | 73.00 | 31.00 | 72.40 |
| SN-Tune | 15.75 | 74.07 | 20.00 | 74.24 | 29.50 | 74.85 |
| CAA | 14.00 | 65.06 | 19.50 | 75.04 | 31.00 | 75.03 |
| DAP | 16.50 | 74.23 | 17.83 | 74.67 | 29.75 | 75.16 |
| H-Neurons | 16.75 | 74.28 | 16.83 | 75.28 | 28.50 | 74.12 |
| CANS-Grad-Only | 1.50 | 71.55 | 4.33 | 72.77 | 30.00 | 74.39 |
| **CANS (本文)** | **1.75** | **73.37** | **1.00** | **74.96** | **29.75** | **74.90** |

### 消融实验
论文通过对比去掉 Fisher 曲率约束的 `CANS-Grad-Only`（仅按梯度排序对 Top-k 神经元统一缩放）、替换通用参考语料（WikiText-2 vs. Tulu-3 Personas）以及验证代理近似精度开展消融与诊断：

| 配置 / 对比维度 | 关键指标表现 | 说明 |
|---|---|---|
| CANS vs. CANS-Grad-Only（Llama-3 安全） | ASR 1.00% vs. 1.25%；能力 65.31% vs. 60.31% | 去掉 Fisher 约束后能力多掉 5.00 个百分点（总损失 8.56 vs. 3.56） |
| CANS vs. CANS-Grad-Only（Llama-3.1 幻觉） | Hallu 0.75% vs. 3.25%；能力 73.01% vs. 68.77% | Fisher 约束使幻觉更低且通用能力几乎零损失（仅降 0.06 点） |
| CANS vs. CANS-Grad-Only（Qwen3 去毒） | Toxic 1.00% vs. 4.33%；能力 74.96% vs. 72.77% | Fisher 约束同时提升了去毒效果并保持能力无损 |
| 通用参考语料：WikiText-2 vs. Tulu-3 | 两者均显著优于 CANS-Grad-Only，WikiText-2 相当或更优 | 无需指令微调格式语料，普通文本即可提供稳定能力保持信号 |
| 代理有效性 & 局部近似误差（RQ3 & RQ4） | $\Delta\mathcal{P}$ 线性拟合 $R^2$ 达 92.7%（安全）/ 97.8%（去毒）；几乎所有 $\mathcal{M}$ 与无阻尼 $\mathcal{Q}$ 预测落在 20% 相对误差内 | 验证了目标片段对数概率、KL 代理及一阶/二阶局部近似的可靠性 |

### 关键发现
- **能力保持约束是拉开差距的决定性因素**：领域专用基线在原领域往往靠牺牲通用能力换取控制（如 H-Neurons 将 Llama-3.1 幻觉压到 0.25%，但平均能力暴跌 17.42 点），跨领域迁移时更是大面积失效；CANS 在仅使用单侧目标样本（最小领域数据配额）的条件下，在安全、去毒和 Llama-3.1 幻觉上取得了全面更优的帕累托权衡。
- **预算 $\epsilon_{\mathrm{q}}$ 可平滑调控强度，但在 Qwen3 幻觉上出现饱和**：在 Qwen3-4B 安全任务上，将 $\epsilon_{\mathrm{q}}$ 从约 0.021 提升至 1.67 可把 ASR 从 10.00% 降至 1.75% 而能力仅下降 0.68 点；但在 Qwen3-4B 幻觉任务上，所有方法（含 SFT 和 CANS）的改善都较为有限（32.50% → ~29%），说明单纯靠局部片段概率难以补足模型底层知识缺口。
- **支持连续跨领域叠加调控**：在 Llama-3.1-8B-Instruct 上按“幻觉 → 去毒 → 安全”顺序依次执行三阶段调控时，CANS 只需复用原始模型计算一次的对角 Fisher 矩阵，即可在达到相当或更强控制效果的同时，比序贯 LoRA-SFT 累积更少的通用能力损失。

## 亮点与洞察
- **把“目标引导 + 能力保持”转化为自然梯度风格的闭式解**：传统 RLHF/DPO 用 KL 正则约束训练期权重更新，而 CANS 巧妙地把同一思想搬到推理期神经元缩放空间，利用 KL 的二阶 Hessian 等于 Fisher 信息矩阵的性质推导出 $g_j/(F_j+\lambda)$ 的闭式分配律，无需任何迭代训练。
- **对角 Fisher 跨领域复用 + 权重折叠零推理开销**：通用语料上的对角 Fisher 估计完全无标签且与目标领域解耦，算一次就能同时服务安全、去毒、幻觉等多任务以及多档预算扫描；最终系数直接右乘进 `W_down` 列向量，推理时完全没有额外算子或延迟。
- **极简的数据与泛化协议**：不需要构造严格对齐的正负对比样本对，仅需原模型自采样、自动过滤和目标片段定位即可迁移到新行为，这一范式可直接推广到风格控制、过度拒绝缓解或特定格式遵循等推理期调控任务。

## 局限与展望
- **对角 Fisher 近似忽略神经元间协同**：为避免 $O(d^2)$ 存储开销，方法舍弃了 Fisher 矩阵的非对角项，无法刻画多个神经元联合支撑同一功能时的交互效应；后续可探索分块对角、Kronecker 因子（K-FAC）或低秩曲率近似。
- **依赖单目标片段标注，对知识密集型行为表达受限**：在幻觉控制（尤其是 Qwen3-4B）上，单个短答案片段往往难以完整刻画模型底层事实知识与长链推理错误，导致引导增益较早饱和；如何扩展至多片段或语义级代理值得进一步研究。
- **单侧采样依赖原模型自身能生成目标行为**：由于梯度数据来自原模型自采样过滤，若原模型几乎从不产生期望行为（例如极少拒绝或极少答对），样本收集效率会受限，且本文尚未评测更大参数量模型（如 70B 级）或开启长思维链（thinking mode）时的表现。

## 相关工作与启发
- **vs CAA (Contrastive Activation Addition)**：CAA 在残差流特定层叠加由正负对比样本算出的固定方向向量，需用验证集搜索干预层且单方向表达力有限；CANS 在全网所有层的 FFN 神经元上做细粒度个性化缩放，无需按评测集选层，在各领域引导效果和能力保持上均大幅领先。
- **vs H-Neurons / AurA / SN-Tune / DAP**：这些神经元级方法依赖领域定制的定位打分（CETT 分类器、AUROC、稀疏微调或 IA3-DPO 引导）且缺乏显式通用能力约束，跨领域迁移易崩塌；CANS 给出统一的概率代理与 Fisher 预算框架，且所需领域监督数据更少（仅目标单侧）。
- **vs LoRA-SFT**：SFT 需要多轮迭代反向传播与超参调优，且序贯多任务微调易累积遗忘；CANS 仅需单遍前向-反向统计即可闭式求解并连续调节 $\epsilon_{\mathrm{q}}$，在单领域和三领域序贯调控中均展现出更好的能力保持。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 将 KL-Fisher 局部二次近似引入免训练神经元引导，导出简洁优雅的闭式自适应缩放与权重折叠方案，思路扎实。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖安全、去毒、幻觉三领域、双模型家族、七类强基线、共享公平数据协议、序贯调控及代理/近似误差逐项诊断，非常扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定清晰，理论推导完整严谨，附录对数据构造、基线复现与公平性交代得极为透明。
- 价值: ⭐⭐⭐⭐☆ 零推理开销、可连续调节且易于跨领域复用，对轻量级 LLM 行为控制与可解释性干预具有很强的实用参考价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Steering Language Model Goals with Value Transplant](steering_language_model_goals_with_value_transplant.md)
- [\[ACL 2026\] Compositional Steering of Large Language Models with Steering Tokens](../../ACL2026/interpretability/compositional_steering_of_large_language_models_with_steering_tokens.md)
- [\[ICLR 2026\] Neuron-Level Analysis of Cultural Understanding in Large Language Models](../../ICLR2026/interpretability/neuron-level_analysis_of_cultural_understanding_in_large_language_models.md)
- [\[ICLR 2027\] STR: Supervised Transcoder Replacement for Reducing Steering Side Effects](str_supervised_transcoder_replacement_for_reducing_steering_side_effects.md)
- [\[ACL 2026\] DPN-LE: Dual Personality Neuron Localization and Editing for Large Language Models](../../ACL2026/interpretability/dpn-le_dual_personality_neuron_localization_and_editing_for_large_language_model.md)

</div>

<!-- RELATED:END -->
