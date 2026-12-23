---
title: >-
  [论文解读] Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation
description: >-
  [NeurIPS 2026][模型压缩][在线策略蒸馏] 本文首次系统揭示了在线策略蒸馏（OPD）中高损失且难以收敛的“Rock Tokens”现象，通过因果干预证明其绝大多数为缺乏功能贡献的格式残差，提出选择性冻结策略实现 1.7 倍训练加速且保持推理性能无损。 在线策略蒸馏（On-Policy Distillation…
tags:
  - "NeurIPS 2026"
  - "模型压缩"
  - "在线策略蒸馏"
  - "高损失Token"
  - "Rock Tokens"
  - "梯度稀疏化"
  - "剪枝对齐"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/model_compression/cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/model_compression/cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Cornerstones or Stumbling Blocks? Deciphering the Rock Tokens in On-Policy Distillation

**会议**: NeurIPS 2026  
**arXiv**: [2605.09253](https://arxiv.org/abs/2605.09253)  
**代码**: [https://github.com/YuxuanJiang1/Rock-Token](https://github.com/YuxuanJiang1/Rock-Token)  
**领域**: 模型压缩  
**关键词**: 在线策略蒸馏, 高损失Token, Rock Tokens, 梯度稀疏化, 剪枝对齐  
**网页版**: [https://papernotes.org/NeurIPS2026/model_compression/cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil/](https://papernotes.org/NeurIPS2026/model_compression/cornerstones_or_stumbling_blocks_deciphering_the_rock_tokens_in_on_policy_distil/)  

## 一句话总结
本文首次系统揭示了在线策略蒸馏（OPD）中高损失且难以收敛的“Rock Tokens”现象，通过因果干预证明其绝大多数为缺乏功能贡献的格式残差，提出选择性冻结策略实现 1.7 倍训练加速且保持推理性能无损。

## 研究背景与动机
在线策略蒸馏（On-Policy Distillation, OPD）通过让学生模型在其自身采样的长推理轨迹上匹配更强大的教师模型策略，已成为大语言模型后训练阶段激发深度推理潜能的核心基石，被广泛集成于 DeepSeek-V4、MiMo 和 Qwen-3 等前沿系统的后训练对齐管线中。区别于可验证奖励强化学习（RLVR）依赖任务终末稀疏奖励和策略熵去定位关键“分叉 Token”（Forking Tokens），OPD 依赖逐 Token 的逆向 KL 散度提供稠密监督信号，其中高损失 Token 直观反映了学生与教师策略间最剧烈的错配，传统优化直觉认为此类位置理应是驱动策略对齐的核心纠错点，并随着训练收敛逐渐下降至极低水平。

然而实证分析表明，在 OPD 训练进入饱和平台期后，依然存在大量始终维持极高 KL 损失的顽固 Token 群体，占据生成文本多达 18% 的位置却仅覆盖约 6% 的词表，且在长序列中表现出极强的上下文持久性。更反常的是，虽然这些 Token 产生巨大的梯度范数总和，且其局部更新方向与全局优化目标高度正向对齐，但经过完整的在线蒸馏周期后，其自身的 KL 损失却几乎未见任何有效缩减，呈现出令人困惑的“优化停滞”悖论。

面对巨量算力带宽被消耗在这些高阻抗位置上的现状，研究者面临着一个关键选择：这些顽固的 Token 究竟是维持学生推理骨架不崩塌的“奠基石”（Pillars），还是拖慢对齐效率的无用“绊脚石”（Stumbling Blocks）？**核心 idea：本文提出了识别稳定高损上下文的上下文感知 Rock Token 评估准则，结合解码期因果敲除（Knockout）与训练期窗口感知选择性梯度冻结，证明了该类 Token 主要是学生路径依赖所致的结构性浅层残差，将其梯度主动屏蔽不仅不损推理能力，还能消除优化冗余实现训练大幅提速。**

## 方法详解

### 整体框架
本文构建了一套涵盖“识别发现 (What) - 机制溯源 (Why) - 功能效用 (How)”的完整分析与干预流水线。首先，系统通过两阶段离线预热与在线策略采样，解构全词表在收敛终点的损失与频次分布，引入滑动上下文窗口表征过滤孤立高损噪声，提取具备上下文一致性的核心 Rock Token 集合；接着，在推理端施加逐 Token 及局部窗口的因果置负 Logit 敲除，统计基准测试上的准确率衰减以判定其功能必要性；最后，在在线蒸馏的优化目标中引入窗口级自适应重加权机制，对比完全冻结 Rock 区域与基线及随机窗口冻结的收敛轨迹。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["学生模型在线采样轨迹<br/>Qwen3-4B vs Qwen3-30B Teacher"] --> B["上下文感知 Rock Token 识别<br/>Rctx 负担打分与滑动窗口一致性过滤"]
    B --> C["因果敲除探针<br/>解码期 Logit 屏蔽与 Pillar 敏感度检验"]
    C --> D["窗口感知选择性蒸馏<br/>Rock 关联高歧义窗口梯度冻结"]
    D --> E["轻量高效对齐模型<br/>保持 AIME 准确率且训练提速 1.7x"]
```

### 关键设计

**1. 上下文感知 Rock Token 识别：兼顾全局优化负担与局部上下文稳定性**
为了从常规低频长尾噪声中精准剥离出真正的系统性高损 Token，方法首先定义了基于最终检查点经验平均损失 $\bar{\ell}_v$ 与词频 $\text{Freq}(v)$ 的初始蒸馏负担得分 $R(v) = \bar{\ell}_v \cdot \text{Freq}(v)$。然而，简单的词频乘积无法排除空格、换行符和标点在个别罕见位置偶然产生的孤立损失尖峰，因此算法在训练前（Pre-OPD）和训练后（Post-OPD）引入持久高损集合 $\mathcal{O}_{\mathrm{PH}} = \{(i,t) : \ell^{\mathrm{pre}}_{i,t} \geq \tau_{\mathrm{pre}}, \ell^{\mathrm{post}}_{i,t} \geq \tau_{\mathrm{post}}\}$。对属于词 $v$ 的高损出现位置，截取其前后半径为 $w$ 的局部窗口并计算表征向量 $h_{i,t}^{(w)}$，通过余弦相似度阈值 $\gamma$ 计算上下文一致性得分：

$$\rho(o) = \frac{1}{|\mathcal{O}_{\mathrm{PH}}(v)| - 1} \sum_{o' \neq o} \mathbf{1}\left[\mathrm{sim}\left(h_{i,t}^{(w)}, h_{j,k}^{(w)}\right) \geq \gamma\right]$$

仅保留满足 $\rho(o) \geq \eta$ 的一致出现构成持久岩石集合 $\mathcal{R}(v)$，定义上下文一致率 $\mathrm{CCR}(v) = |\mathcal{R}(v)| / \text{Freq}(v)$，最终上下文感知 Rock 得分为 $R_{\mathrm{ctx}}(v) = R(v) \cdot \mathrm{CCR}(v)$。实验截断经验选取平衡损失覆盖率与 Jaccard 稳定性的 $K=100$ 个 Token，覆盖了全语料近 60% 的总 KL 蒸馏负担。对这 100 个 Token 进行语义聚类发现，它们高密度集中于四大功能簇：LaTeX 语法边界（如 `\$`、`\\`、`=`、`{`、`}`）、Markdown 与空白结构（如 `\n\n`、`**`、`###`）、句首转折连词（如 `So`、`Wait`、`Let`）以及纯数字标点，几乎全部承担格式骨架与语篇转换职能，而非具体的数理内容。

**2. 因果敲除探针：探寻不可替代的推理支柱（Pillars）**
为探明模型内部是否存在对 Rock Token 的强推理依赖，研究在推理期施加直接的因果干预。针对筛选出的候选词集合 $\widetilde{\mathcal{R}}$（扩充至 $K_{\text{screen}}=200$），构建敲除策略 $\pi_{\theta}^{\setminus v}$：在解码的每一步自回归采样时强制将候选词 $v$ 的 logits 置为 $-\infty$。评估其在数学推理评测集 MATH-500 和指令跟随评测集 IFEval 上的性能落差 $\Delta_{\mathcal{B}}(v) = \mathrm{Acc}_{\mathcal{B}}(\pi_{\theta}^{\setminus v}) - \mathrm{Acc}_{\mathcal{B}}(\pi_{\theta})$。同时，考虑到 Token 在局部窗口内的联合作用，扩展定义了抑制整个高歧义窗口 $W(v)$ 内关联 Token 的窗口级因果落差 $\Delta_{\mathcal{B}}(W(v))$。当满足：

$$\min\{\Delta_{\mathcal{B}}(v), \Delta_{\mathcal{B}}(W(v))\} \leq -\varepsilon \quad (\varepsilon = 0.01)$$

且通过 10,000 次配对 Bootstrap 显著性检验（$\alpha=0.05$）时，该 Token 被正式裁决为核心支柱（Strong Pillar）。惊人的是，在 MATH-500 上仅有 3.5%（7个）候选 Token 达到 Pillar 门槛，IFEval 上仅有 1.5%（3个），超过 96% 以上的高损 Token 处于功能中立区；并且破坏性能的强绊脚石候选为 0，呈现显著的单侧负向偏斜（二项检验 $p < 0.002$）。进一步的相关性分析显示，Pillar 特性与 Token 出现频率、学生/教师熵以及残差 KL 散度的皮尔逊相关系数均满足 $|r| < 0.07$（$p > 0.30$），证实传统基于熵或损失大小的样本重要性重标定机制在理论上与真实的因果推理必要性正交，极易错误惩罚真正不可或缺的内容节点。

**3. 窗口感知选择性蒸馏：屏蔽顽固残差的梯度带宽浪费**
既然绝大多数高损 Token 既不提供实质性推理增益，又因为 Adam 等自适应优化器对高频特征二阶动量累积导致的有效学习率衰减而无法被教师纠正，论文提出了窗口感知的梯度稀疏化训练策略。对识别出的 Rock 集合 $\mathcal{R}$ 及其关联高分歧窗口 $\mathcal{W}_{\mathcal{R}} = \bigcup_{v \in \mathcal{R}} W(v)$，在在线蒸馏的逐 Token 逆向 KL 损失上引入加权标量 $w(x_t, t)$：

$$\mathcal{L}_{\text{weighted}} = \mathbb{E}_{x \sim \pi_{\theta}} \left[ \sum_{t=1}^{T} w(x_t, t) \cdot \ell_t \right], \quad w(x_t, t) = \begin{cases} \lambda, & x_t \in \mathcal{R} \text{ 或 } t \in \mathcal{W}_{\mathcal{R}} \\ 1, & \text{其他} \end{cases}$$

在核心方案（Rock-Freeze）中直接令 $\lambda = 0$（即 "Just Not Train"），完全切断流经该 18% 顽固生成位置的优化反向传播。与基线无差别蒸馏（$\lambda=1$）以及频次/窗口长度完全对齐的随机窗口冻结基线（Freq-Matched Window Freeze）进行对比，证实了选择性剥离结构性残差对梯度的保护作用。

### 损失函数 / 训练策略
训练采用两阶段蒸馏策略。第一阶段为离线 KD，利用 OpenThoughts3 的 20k 教师解答（Qwen3-30B-A3B-Instruct），采用正向 KL 与交叉熵各半的组合损失（kd_ratio=0.5）在学生模型 Qwen3-4B-Instruct 上训练 1 个 Epoch，学习率设为 $2 \times 10^{-5}$，最大序列长度 16,384。第二阶段为在线策略蒸馏（On-Policy KD），使用独立的 10k Prompts，每道题目由学生采样 4 条轨迹（温度 1.0），基于纯逆向 KL 散度（kd_ratio=1.0）进行蒸馏，学习率降至 $2 \times 10^{-6}$，梯度裁剪设为 1.0，全局 Batch Size 设为 4。

## 实验关键数据

### 主实验
主实验在数学奥林匹克级高难度基准 AIME 2024、AIME 2025 以及 HMMT 2025-Feb（MathArena，共 90 道题）上进行 Pass@1 综合评测，并在 MATH-500 和 IFEval 上验证通用能力。

| 模型与蒸馏配置 | AIME/HMMT 平均准确率 | 训练端到端耗时加速比 | MATH-500 Pass@1 | IFEval 准确率 |
|---|---|---|---|---|
| Stage 1 离线预热基线 | 28.9% | - | 71.4% | 72.8% |
| 标准在线策略蒸馏 (Original OPD, $\lambda=1$) | 34.6% | 1.0× | 75.0% | 75.2% |
| 随机频次匹配窗口冻结 (Random Freeze, $\lambda=0$) | 30.2% | 1.7× | 72.1% | 73.1% |
| **Rock-Freeze 窗口选择性冻结 (Ours, $\lambda=0$)** | **34.2%** | **1.7×** | **74.8%** | **75.1%** |

### 消融实验
针对候选词库筛选大小 $K$ 以及不同统计特征与因果重要性关联度的检验分析如下表所示：

| 分析维度 / 评估特征 | 截断规模 / 指标定义 | MATH-500 表现 / 相关系数 $r$ | IFEval 表现 / 相关系数 $r$ | 说明 |
|---|---|---|---|---|
| Rock 截断规模 $K=50$ | 词表占比 ~1.2% | Jaccard 稳定性 0.81 | KL 累积覆盖 49% | 覆盖不足，部分关键顽固区遗漏 |
| **核心截断规模 $K=100$ (本文)** | **词表占比 ~2.5%** | **Jaccard 稳定性 0.72** | **KL 累积覆盖 60%** | **稳定性与损失覆盖的最优平衡点** |
| 宽松截断规模 $K=150$ | 词表占比 ~3.8% | Jaccard 稳定性 0.57 | KL 累积覆盖 66% | 引入较多偶发采样的长尾噪声 |
| 敲除效应 vs Token 出现频次 | $\Delta_{\mathcal{B}}$ 与 $\log_{10}(\text{Freq})$ | $r = +0.015\ (p=0.832)$ | $r = +0.030\ (p=0.677)$ | 频率与因果支柱性无统计相关 |
| 敲除效应 vs 教师模型熵 | $\Delta_{\mathcal{B}}$ 与 $H(\pi_T)$ | $r = +0.063\ (p=0.378)$ | $r = -0.036\ (p=0.611)$ | 教师不确定性无法反映学生支柱 |
| 敲除效应 vs 蒸馏后残差 KL | $\Delta_{\mathcal{B}}$ 与 $\text{KL}_{\text{post}}$ | $r = +0.010\ (p=0.883)$ | $r = -0.048\ (p=0.503)$ | 单纯高损失绝非高功能价值标志 |

### 关键发现
- **随机冻结大幅掉点，选择性冻结精准避损**：如果无差别地随机屏蔽 18% 相同窗口长度与频次的 Token 梯度，AIME/HMMT 准确率将剧烈暴跌 4.4 个百分点（跌至 30.2%）；而选择性冻结 Rock Token 仅有不到 0.4 个百分点的微弱波动，说明模型性能并不依赖这部分高梯度信号的强制对齐。
- **训练壁钟时间大幅压缩**：由于免除了大量顽固长序列 Token 的复杂反向传播梯度计算与自适应状态更新，整个在线训练阶段获得了 1.7 倍的端到端提速。
- **Pillarhood 与常规注意力/熵指标完全正交**：因果探针证明了极少数的真“支柱 Token”（如 MATH-500 中的 `certain`、`strategic`、`Initialize`）具有显著内容指向性，且其重要性完全无法被传统的逆向 KL、交叉熵或分叉 Token 判据预测。

## 亮点与洞察
- 首次从 Token 细粒度几何与动力学视角解剖了在线策略蒸馏的失效模式，指出并非所有高损失样本都蕴含学习价值，打破了全 Token 均等监督的教条。
- 巧妙地利用因果敲除（Knockout）与 Bootstrap 符号非对称检验，以极低的评估代价严密论证了模型偏离教师分布的大多数行为属于无害的排版偏好与句式习惯。
- 提供了可无缝嵌入工业级后训练流程的实用工程原则：在长链条推理蒸馏中，应当对 LaTeX 符号边界和冗余语气助词施加梯度抑制，将算力聚焦于语义分支。

## 局限与展望
- 实验基准主要聚焦于竞技级数学推理和结构化指令跟随任务，在代码补全或开放域文学创作等自由度更高的场景中，格式符号的灵活度更大，Rock Token 的分布特征可能存在漂移。
- 目前在 30B 教师对 4B 学生的单向蒸馏架构下进行了深入验证，尚未在千亿级参数模型或同构跨层自蒸馏系统中考察该现象。
- 当前采用的硬性二值化梯度屏蔽（$\lambda=0$）略显激进，未来可探索根据训练动态损失曲率自适应退火衰减权重的连续平滑正则化方案。

## 相关工作与启发
- **vs TIP (Token Importance in On-Policy Distillation)**: TIP 假设高熵与高 KL 散度的交集构成了核心重要 Token 并施加放大权重；本文反其道而行之，通过因果敲验证实最高损失集内部绝大多数是无意义残差，盲目按 KL 放大将加剧优化停滞。
- **vs RLVR 中的 Forking Tokens**: 分叉 Token 强调逻辑分支点的熵增；本文针对 OPD 特有的密集教师指导场景，指出结构性提示词虽然梯度方向与整体目标共线，但受优化器更新机理制约无法闭合，需要正交维度的因果裁剪。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次提出并系统刻画了 OPD 中高损不收敛的 Rock Token 现象，视角独到。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖梯度几何解构、因果敲除、多假设显著性检验与大规模训练对比。
- 写作质量: ⭐⭐⭐⭐⭐ 论证环环相扣，从问题现象、因果验证到最终工程落地层次极清晰。
- 价值: ⭐⭐⭐⭐⭐ 为大模型长思考链蒸馏提供了兼顾效果与吞吐的新范式，工业界落地价值巨大。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Co-Evolving Policy Distillation](co_evolving_policy_distillation.md)
- [\[NeurIPS 2026\] AsyncOPD: How Stale Can On-Policy Distillation Be?](asyncopd_how_stale_can_on-policy_distillation_be.md)
- [\[NeurIPS 2026\] SEAD: Competence-Aware On-Policy Distillation via Entropy-Guided Supervision](sead_competence-aware_on-policy_distillation_via_entropy-guided_supervision.md)
- [\[NeurIPS 2026\] Rethinking On-Policy Self-Distillation for Thinking Models](rethinking_on-policy_self-distillation_for_thinking_models.md)
- [\[NeurIPS 2026\] Learning from the Self-future: On-policy Self-distillation for dLLMs](learning_from_the_self_future_on_policy_self_distillation_for_dllms.md)

</div>

<!-- RELATED:END -->
