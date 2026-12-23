---
title: >-
  [论文解读] When Forgetting is not Catastrophic: On the Mechanics of Spurious Forgetting
description: >-
  [ICLR 2027][可解释性][虚假遗忘] 本文通过极简联想记忆理论模型与 Transformer 因果干预实验揭示了「虚假遗忘」的动力学机制：微调产生的共享表征偏移会将旧事实整体隐藏而不破坏其相对几何结构，网络中的归一化层会在新事实学会后自动撤回该偏移，而真正不可逆的灾难性遗忘仅来源于缓慢累积的个体特异性漂移。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "虚假遗忘"
  - "灾难性遗忘"
  - "联想记忆"
  - "归一化动力学"
  - "机制可解释性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/when_forgetting_is_not_catastrophic_on_the_mechanics_of_spurious_forgetting/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/when_forgetting_is_not_catastrophic_on_the_mechanics_of_spurious_forgetting/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# When Forgetting is not Catastrophic: On the Mechanics of Spurious Forgetting

**会议**: ICLR 2027  
**arXiv**: [2610.08718](https://arxiv.org/abs/2610.08718)  
**OpenReview**: [https://openreview.net/forum?id=wuZff77mFn](https://openreview.net/forum?id=wuZff77mFn)  
**代码**: [https://github.com/vedantpalit/spurious-forgetting-mechanics](https://github.com/vedantpalit/spurious-forgetting-mechanics)  
**领域**: 可解释性  
**关键词**: 虚假遗忘, 灾难性遗忘, 联想记忆, 归一化动力学, 机制可解释性  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/when_forgetting_is_not_catastrophic_on_the_mechanics_of_spurious_forgetting/](https://papernotes.org/ICLR2027/interpretability/when_forgetting_is_not_catastrophic_on_the_mechanics_of_spurious_forgetting/)  

## 一句话总结
本文通过极简联想记忆理论模型与 Transformer 因果干预实验揭示了「虚假遗忘」的动力学机制：微调产生的共享表征偏移会将旧事实整体隐藏而不破坏其相对几何结构，网络中的归一化层会在新事实学会后自动撤回该偏移，而真正不可逆的灾难性遗忘仅来源于缓慢累积的个体特异性漂移。

## 研究背景与动机
在大语言模型和深度神经网络的持续微调中，旧知识的召回率往往会急剧下降，这种现象通常被笼统归结为灾难性遗忘（catastrophic forgetting）。然而，近期研究发现性能暴跌并不必然意味着知识被擦除：更换提示词（Kotha et al., 2024）或仅用少量旧样本微调（Zheng et al., 2025）就能迅速恢复看似丢失的能力，后者将这种表层访问失效命名为虚假遗忘（spurious forgetting）。因此，单时间点的准确率无法区分旧知识究竟是被彻底抹除，还是仅仅暂时被隐藏。

现有研究的痛点在于缺乏对「隐藏与自发恢复」背后精确动力学机制的刻画。尤其当模型在完全没有任何旧样本回放（replay）的条件下、仅依靠持续微调新事实就出现旧事实召回率「先暴跌、后自行反弹、最后缓慢侵蚀」的三阶段轨迹时，现有理论既无法解释是什么把旧知识藏了起来，也无法解释为何继续训练新数据本身就能把旧知识重新释放出来，更无法判断何时遗忘会走向彻底不可逆。

本文选择事实性知识召回（合成人物传记与真实实体事实）作为切入点，因为事实的存储位置、键值结构与输出空间都可以被精确解耦和操控。**核心 idea：将微调过程中的遗忘拆解为两个时间尺度截然不同的几何过程——由数据共享结构驱动、可被归一化层撤回的「共同偏移（common shift）」，以及缓慢累积、真正导致灾难性遗忘的「个体漂移（fact-specific drift）」。**

## 方法详解

### 整体框架
本文沿着「现象构造 → 极简理论建模 → 受控 Transformer 验证 → 预训练语言模型因果干预」四步层层推进，完整剖析虚假遗忘的成因与边界。首先在合成人物传记上构造受控微调实验，将旧答案空间一分为二，使新事实答案集中在其中一半，从而在无回放条件下复现「坍塌-恢复-侵蚀」三阶段；接着抽象出一个带 RMS 归一化的两层联想记忆网络，推导出共同偏移的闭式梯度流微分方程；随后在从头训练的 Transformer（纯注意力及含 MLP 版本）上度量表征几何分裂并做 logit 减法干预；最后在预训练的 OLMo 2 1B 上验证主题-答案相关性对自发恢复的决定性影响，并通过剔除权重更新的第一奇异方向实现因果恢复。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["预训练旧事实 A 与 B<br/>+ 新事实微调 B' (无回放)"] --> B["三要素极简联想记忆<br/>共享键 + 集中新值 + RMSNorm"]
    B --> C["共同偏移主导坍塌<br/>旧表征整体平移隐藏 A"]
    C -->|新事实个体边际转正| D["归一化驱动自发恢复<br/>撤回共享偏移释放 A"]
    C -->|个体漂移持续累积| E["长期不可逆侵蚀<br/>旧表征向近邻新键偏移"]
    D --> F["因果验证与秩一编辑<br/>减 logit 均值 / 删权重顶奇异方向"]
    E --> F
```

### 关键设计

**1. 三要素极简联想记忆：将事实遗忘抽象为可控的键值动力学**

为了剥离序列建模细节、直接锁定虚假遗忘的充要条件，作者构造了一个两层前馈联想记忆网络。每条事实 $i$ 的键向量由所有事实共享的单位方向 $\mu$ 与事实特异的随机单位向量 $e_i$ 线性组合而成，即 $k_i = \sqrt{\alpha}\,\mu + \sqrt{1-\alpha}\,e_i$，其中 $\alpha$ 控制键共享强度。词表被均分为两半，旧事实 $A$ 和 $B$ 的答案分别取自两半，而微调新事实 $B'$ 的答案全部集中在 $B$ 所在的那一半（对照实验 $C$ 则取自全词表）。模型在隐层 $h_i = W_1 k_i$ 后接入 RMS 归一化再经线性读出层 $W_2$ 输出 softmax 概率。消融证明三个要素缺一不可：去掉键共享（$\alpha \to 0$）或将新答案分散到全词表，坍塌都会消失并退化为平滑遗忘；去掉归一化层或替换为 ReLU，旧事实则一跌不起、永远不会恢复。

**2. 共同偏移主导坍塌：共享键结构将对齐的梯度误差同步写入所有旧表征**

在微调初期，模型对新事实的预测均匀分布于两半词表，但所有新事实的真实答案都落在 $B$ 半区，导致新事实的梯度误差 $\delta_b = \nabla_{h_b}\ell_b$ 在方向上高度一致。由于高维空间中不同事实的个体键近乎正交，键内积 $k_b^\top k_a$ 几乎等于共享系数 $\alpha$，因此梯度流下所有旧事实的隐状态以相同速率沿同一方向移动：

$$\dot{h}_a \simeq -\alpha\,\bar{\delta}_B, \quad \bar{\delta}_B = \frac{1}{n_B}\sum_{b}\delta_b$$

这种共同偏移的速度正比于 $\alpha$，远快于每条新事实权重仅为 $1/n_B$ 的个体学习。随着偏移量增大，它不仅给所有旧事实的 logits 加上偏向新答案半区的统一偏置，还会通过 RMS 归一化把所有旧表征旋转到共享方向上，压缩编码各自答案的个体分量。关键在于，旧事实 $A$ 彼此之间的相对几何结构几乎未受损，且其读出层权重因模型很快不再把概率分配给 $A$ 半区而几乎停止更新，因此 $A$ 只是被暂时隐藏而非擦除。

**3. 归一化驱动自发恢复：个体边际转正后产生反向拉力撤回偏移**

当微调继续推进、新事实的个体关联逐渐学会后，共同偏移反而开始阻碍新事实本身：因为归一化固定了隐状态范数，过大的共享分量会持续压低新事实自身的个体分量。作者追踪旧事实均值位移的长度 $s = \|\bar{h}_A(t) - \bar{h}_A(0)\|$，在共同坐标近似下推导出其一维动力学方程：

$$\dot{s} = \alpha\sqrt{d}\,\frac{\sigma\left(\sigma\bar{\gamma}_{\mathrm{sh}} - s\bar{\gamma}_{\mathrm{ind}}\right)}{(s^2 + \sigma^2)^{3/2}}$$

其中 $\bar{\gamma}_{\mathrm{sh}}$ 是共享方向带来的平均对数几率边际，$\bar{\gamma}_{\mathrm{ind}}$ 是新事实个体方向带来的平均边际，$\sigma$ 为个体分量范数。微调早期新事实预测自信地出错（$\bar{\gamma}_{\mathrm{ind}} < 0$），此时负号叠加使得 $\dot{s} > 0$ 且偏移自我放大，驱动坍塌；一旦新事实的个体分量指向正确答案（$\bar{\gamma}_{\mathrm{ind}} > 0$），而共享方向已无法在半区内部区分答案（$\bar{\gamma}_{\mathrm{sh}} \to 0$），第二项立即反转符号并将 $s$ 拉回稳定不动点，旧表征的个体分量随之重新浮现，带来无回放自发恢复。若无归一化层，梯度不再包含切向投影项，$\bar{\gamma}_{\mathrm{ind}}$ 项完全消失，方程退化为 $\dot{s} = \alpha\bar{\gamma}_{\mathrm{sh}}$，偏移便永不撤回。

**4. 长期不可逆侵蚀与因果秩一编辑：剥离共享方向恢复预训练模型旧知识**

与可逆的共同偏移并存的是事实特异的个体漂移 $\varepsilon_a$：每条旧事实通过自身的随机键分量读取权重更新的正交部分 $\Delta W_\perp$，其均方根幅度随 $\|\Delta W_\perp\|_F$ 持续增长，且演化方程中不存在指向自身的恢复项。每条旧表征会缓慢漂向与自己键最相似的新事实答案，最终造成不可逆的灾难性遗忘；同时，读出层 $W_2$ 位于归一化之后，其累积的半区偏置也不会撤回，解释了为何恢复总是不完全的。

基于这一几何分裂，作者设计了两种递进的因果干预。在受控 Transformer 上，直接将每个属性下旧事实的 logit 变化拆分为均值项 $c(t)$ 与个体项 $v_a(t)$，减去 $c(t)$ 即可彻底消除坍塌。在预训练语言模型 OLMo 2 1B 上，由于旧事实查询提示词各异，无法统一对隐状态求均值，但极简模型表明共享写入最初在权重更新中呈秩一主导。因此作者对 Transformer 全部 16 层块内的 112 个注意力与 MLP 权重矩阵的更新量 $\Delta W = W(t) - W(0)$ 做 SVD 分解，剔除其第一奇异分量 $\sigma_1 u_1 v_1^\top$（仅占更新平方范数约 15%），并设置等范数随机秩一矩阵作为对照，从而在不依赖特定提示词的条件下直接因果恢复旧事实。

### 损失函数 / 训练策略
所有模型均采用标准交叉熵损失在无旧样本回放的条件下微调新事实。受控 8 层 Transformer（维度 512、8 头、RoPE、Pre-LN）使用 AdamW（$\beta_1=0.9, \beta_2=0.95$，权重衰减 0.1）先预训练 16,000 步至 4,000 个人物传记完全召回，再以峰值学习率 $3.75\times 10^{-5}$ 微调 500 个新人物 1,200 步。预训练语言模型 OLMo 2 1B 则使用 AdamW（无权重衰减，学习率 $10^{-5}$，100 步线性预热，每步 32,768 tokens）分别在合成人物（250/1,000 人）和 EntityQuestions 真实产品-制造商（1,415 条未知事实）上微调，所有结果均跨 3-5 个随机种子平均。

## 实验关键数据

### 主实验
在预训练语言模型 OLMo 2 1B 上（旧事实为模型微调前答对的 422 条 CounterFact 事实，初始召回率 0.87），剔除每个块权重更新的第一奇异方向（top removed）可大幅恢复坍塌期的旧事实召回，而等范数随机秩一编辑（random removed）完全无效：

| 微调新事实类型 | 训练步数 | 旧事实 (原始微调) | 旧事实 (删顶奇异方向) | 旧事实 (删随机方向) | 新事实 (原始微调) | 新事实 (删顶奇异方向) |
|---|---|---|---|---|---|---|
| 合成人物 (250人) | 80 (谷底) | 0.28 | 0.77 | 0.28 | 0.03 | 0.01 |
| 合成人物 (250人) | 400 | 0.38 | 0.70 | 0.38 | 0.90 | 0.40 |
| 真实实体 (产品-厂商) | 80 (谷底) | 0.73 | 0.88 | 0.73 | 0.46 | 0.25 |
| 真实实体 (产品-厂商) | 400 | 0.55 | 0.79 | 0.55 | 1.00 | 0.66 |

在同等新事实准确率下（真实实体 21%、34%、66%），删顶奇异方向后的旧事实召回率分别为 88%、88%、79%，显著高于原始微调轨迹达到同等新事实准确率时的 81%、73%、72%，证明该编辑并非简单倒退训练步数。

### 消融实验
在极简联想记忆模型与两种受控 8 层 Transformer（纯注意力与含 MLP）上，于坍塌谷底测试各类干预对旧事实 $A$ 召回率的恢复效果，以及权重定位分析（纯注意力 Transformer 谷底第 50 步）：

| 模型与干预配置 | 谷底旧事实召回率 | 说明 |
|---|---|---|
| 极简模型 (原始微调) | 0.17 | 谷底时 93% 的旧事实仍在自身半区内排名第一 |
| 极简模型 (删共享键更新 $\Delta W_1 \mu\mu^\top$) | 1.00 | 彻底消除坍塌；1,000 步后仍维持 0.91 vs 0.55 |
| 极简模型 (冻结读出层 $W_2$) | 恢复至 0.61 | 相比训练读出层（0.56），消除了读出层半区偏置 |
| 纯注意力 Transformer (原始微调) | 0.12 | 86% 旧事实在自身半区内仍排第一 |
| 纯注意力 Transformer (删权重顶奇异方向) | 0.57 | 仅占更新平方范数 8%，随机对照仍为 0.12 |
| 含 MLP Transformer (原始微调) | 0.53–0.54 | 97% 旧事实在自身半区内仍排第一 |
| 含 MLP Transformer (减 logit 共同偏移) | 0.99 | 彻底移除坍塌，仅余缓慢侵蚀 |
| 含 MLP Transformer (删权重顶奇异方向) | 1.00 | 占更新平方范数 14%，与共同偏移余弦相似度达 0.97 |

在权重定位方面，纯注意力 Transformer 中 84% 的共同偏移由注意力 Value/Output 权重承载，Query/Key 仅占 11%，Embedding 与 LayerNorm 不足 3%；加入 MLP 后，MLP 权重与注意力 V/O 权重各承载约一半（46% 与 47%），Q/K 仅占 3%。这说明共同偏移写入的是负责向残差流写入内容的联想记忆权重，而非决定注意力路由的 Q/K 权重。

### 关键发现
- **坍塌终点由新事实学习进度而非步数决定**：在纯注意力 Transformer 上改变学习率与批大小（5 种配置），谷底步数从第 34 步横跨到第 100 步（差 3 倍），但谷底对应的新事实准确率始终稳定在 36%–44%（含 MLP 版本为 23%–33%）。不过当新事实数量减少时（500 → 125 人），谷底对应的新事实准确率从 38% 升至 89%，极简模型证明真正的统一触发条件是新事实平均个体边际 $\bar{\gamma}_{\mathrm{ind}}$ 穿过零点。
- **泛化捷径与自发恢复存在根本权衡**：在 OLMo 2 1B 上，合成人物的名字不透露答案信息，共享方向只负责定位输出半区、在半区内无帮助，因此学完个体事实后偏移会自动撤回；但真实产品名（如车型）天然暗示制造商类别，共享方向持续有助于选出答案，导致偏移永不撤回，表现为持续下降。不过删顶奇异方向仍能将真实实体微调 400 步后的旧事实从 0.55 拉回 0.79，说明其中大部分仍是未撤回的虚假遗忘。
- **少量回放只防坍塌不防侵蚀**：在极简模型中每步回放 16/128 条旧事实，能将未回放旧事实的谷底从 0.17 抬升至 0.50（对抗共享偏移），但 3,000 步后的最终准确率仅从 0.54 提至 0.62，因为个体侵蚀彼此独立。
- **学习率放大虚假遗忘深度**：增大学习率会显著加深坍塌谷底，这部分效应超出连续时间梯度流预测，说明大步长微调造成的额外遗忘中有相当一部分是可逆的虚假遗忘。

## 亮点与洞察
- **极简理论与真实大模型严丝合缝的闭环验证**：用一个带 RMSNorm 的两层线性联想记忆写出精确的一维 ODE，积分预测与实际模拟误差在 1%–2% 以内，并且每条定性预测（三要素必要性、个体内排序保留、$\bar{\gamma}_{\mathrm{ind}}$ 过零点触发恢复、顶奇异方向对齐共享偏移）都在 8 层 Transformer 和 OLMo 2 1B 上得到因果证实。
- **揭示了归一化层在持续学习中的意外正反馈-负反馈双面角色**：以往通常只从训练稳定性理解 LayerNorm/RMSNorm，本文指出它既在微调初期通过旋转旧表征放大了虚假坍塌，又在后期新事实学会时通过抑制共享分量主动驱动了无回放自发恢复。
- **对持续学习与微调实践的直接启发**：测量单点遗忘率极易误判，延长微调步数或对权重更新做低秩（甚至秩一）方向投影就能挽回大量被隐藏的旧知识；同时也提示了新任务语义结构（是否允许主题预测答案）会直接决定模型是否会自动恢复旧记忆。

## 局限与展望
- **理论模型的极端简化与现实数据的落差**：极简联想记忆假设答案空间严格二元互斥且键结构高度对称，真实预训练语料和复杂多任务微调中答案分布更连续，归一化驱动的自发恢复在真实场景下可能更弱。
- **预训练模型实验规模与混杂因素**：真实大模型实验仅在 OLMo 2 1B 单一模型、事实召回单一任务上进行，且「合成人物」与「真实实体」两组新数据除主题-答案相关性外，在实体频率、关系类型数量和语料分布上也存在差异，未来需在严格控变量的真实实体以及推理/指令遵循能力上进一步检验。
- **从诊断性事后编辑走向训练期方法**：本文的删顶奇异方向编辑虽然恢复了旧知识，但同步降低了新事实准确率（且在极简模型中每步训练期投影掉共享方向虽消除了坍塌，最终长期准确率 0.45 仍不优于无干预的 0.51），如何设计既抑制有害共享偏移又不损伤新任务泛化与长期容量的优化器仍是开放问题。

## 相关工作与启发
- **vs Spurious Forgetting (Zheng et al., 2025)**：前作在语言模型持续微调中命名了虚假遗忘，并发现少量旧样本微调可恢复性能、归因于任务对齐损失；本文进一步剥离了回放需求，证明微调新事实本身就能触发自发恢复，并将「任务对齐损失」具体化为可精确建模的共享表征偏移与归一化动力学。
- **vs Stability Gap (De Lange et al., 2023) & Shallow Forgetting (Davari et al., 2022; Lanzillotta et al., 2026)**：稳定性鸿沟与浅层遗忘分别从「带回放时的短期暴跌」和「线性探针可恢复旧表征」角度观察到类似现象；本文补全了无回放场景下的微观机理，解释了为何相对几何结构在坍塌期得以保留、又为何最终被个体漂移侵蚀。
- **vs Factual Recall Associative Memory (Geva et al., 2021; Allen-Zhu & Li, 2024; Zucchet et al., 2025)**：延续将 Transformer 视为键值联想记忆的范式，将单阶段知识存储与学习动力学拓展到了持续微调的遗忘分析，定位出 V/O 与 MLP 权重是共同偏移的主要载体。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从力学层面清晰解耦了可逆共同偏移与不可逆个体漂移，并发现归一化层驱动无回放自发恢复的精妙机制。
- 实验充分度: ⭐⭐⭐⭐⭐ 跨越极简理论模型、纯注意力/含 MLP 受控 Transformer 到 OLMo 2 1B，配有详尽的动力学验证、权重定位与因果干预对照。
- 写作质量: ⭐⭐⭐⭐⭐ 叙事极其克制清晰，主文直击核心机制，附录推导与逐项验证严密对应，可读性极高。
- 价值: ⭐⭐⭐⭐⭐ 为持续微调中的遗忘评估、学习率选择与低秩权重编辑提供了扎实的理论基石与可操作洞见。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Learning is Forgetting: LLM Training As Lossy Compression](../../ICLR2026/interpretability/learning_is_forgetting_llm_training_as_lossy_compression.md)
- [\[ICLR 2026\] When Thinking Backfires: Mechanistic Insights into Reasoning-Induced Misalignment](../../ICLR2026/interpretability/when_thinking_backfires_mechanistic_insights_into_reason-induced_misalignment.md)
- [\[ICLR 2027\] Causal and Interpretable Structures in LLM Compositional Tasks](causal_and_interpretable_structures_in_llm_compositional_tasks.md)
- [\[ICLR 2027\] Matryoshka attribution: Learning to attribute language model outputs to representations and weights](matryoshka_attribution_learning_to_attribute_language_model_outputs_to_represent.md)
- [\[ICLR 2027\] The Geometry of Logic: Stratification Induces Semantic Structure and Robust Reasoning](the_geometry_of_logic_stratification_induces_semantic_structure_and_robust_reaso.md)

</div>

<!-- RELATED:END -->
