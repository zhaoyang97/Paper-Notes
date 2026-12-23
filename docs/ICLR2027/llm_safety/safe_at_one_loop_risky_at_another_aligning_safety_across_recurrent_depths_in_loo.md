---
title: >-
  [论文解读] Safe at One Loop, Risky at Another: Aligning Safety Across Recurrent Depths in Looped Language Models
description: >-
  [ICLR 2027][安全][循环语言模型] 本文系统揭示了循环语言模型（LoopLM）在越狱攻击下的深度间安全波动与跨深度攻击迁移两大隐患，并提出仅需 0.02% 额外参数的跨深度安全对齐方法 SafeBridge，在 Ouro-1.4B/2.6B 上将综合越狱攻击成功率分别从 DPO 的 21.06%/44.93% 压低至 4.56%/9.85%，同时提升了通用推理与代码能力。
tags:
  - "ICLR 2027"
  - "安全"
  - "循环语言模型"
  - "越狱防御"
  - "安全对齐"
  - "跨深度迁移"
  - "偏好优化"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/llm_safety/safe_at_one_loop_risky_at_another_aligning_safety_across_recurrent_depths_in_loo/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/llm_safety/safe_at_one_loop_risky_at_another_aligning_safety_across_recurrent_depths_in_loo/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Safe at One Loop, Risky at Another: Aligning Safety Across Recurrent Depths in Looped Language Models

**会议**: ICLR 2027  
**arXiv**: [2610.10625](https://arxiv.org/abs/2610.10625)  
**领域**: LLM 安全  
**关键词**: 循环语言模型, 越狱防御, 安全对齐, 跨深度迁移, 偏好优化  
**网页版**: [https://papernotes.org/ICLR2027/llm_safety/safe_at_one_loop_risky_at_another_aligning_safety_across_recurrent_depths_in_loo/](https://papernotes.org/ICLR2027/llm_safety/safe_at_one_loop_risky_at_another_aligning_safety_across_recurrent_depths_in_loo/)  

## 一句话总结
本文系统揭示了循环语言模型（LoopLM）在越狱攻击下的深度间安全波动与跨深度攻击迁移两大隐患，并提出仅需 0.02% 额外参数的跨深度安全对齐方法 SafeBridge，在 Ouro-1.4B/2.6B 上将综合越狱攻击成功率分别从 DPO 的 21.06%/44.93% 压低至 4.56%/9.85%，同时提升了通用推理与代码能力。

## 研究背景与动机
循环语言模型（Looped Language Models, LoopLMs，如 Ouro 系列）通过在潜空间反复复用同一组共享 Transformer 层来扩展测试时计算，不增加参数量即可显著增强推理能力。由于每个循环深度（recurrent depth）都可以经由同一个语言模型头独立解码输出，单个 LoopLM 实际上对外暴露了一个跨越多个推理深度的输出空间。此前对 Ouro 的初步评估表明，面对原始有害提问时，循环越深模型输出越安全；但在面对 GCG、AutoDAN、PAIR 等自动化越狱攻击时，这种「越深越安全」的规律是否依然成立一直缺乏系统检验。

作者在四个主流安全基准、三种越狱攻击与四个推理深度上对 Ouro 进行了全面评测，发现了两类传统单出口 LLM 中不存在的安全隐患。其一是推理深度间的安全剧烈波动：面对越狱输入时，攻击成功率（ASR）不仅不再随深度单调下降，反而在更深层大幅反弹——例如经 DPO 对齐后的 Ouro-1.4B 在深度 2 的越狱 ASR 仅为 2.72%，到了深度 4 却飙升至 35.44%；Ouro-2.6B 的风险峰值甚至出现在中间深度 3（61.60%），而非最终深度 4（37.58%）。其二是跨深度越狱迁移：针对源深度 $s$ 构造的对抗样本可以直接攻破其他推理深度 $d$，且异源攻击有时比同源攻击更致命（如 Ouro-2.6B 上从深度 2 构造的攻击在深度 3 达到 66.24% ASR，高于同源的 63.18%）。然而，现有对齐方法（SFT、DPO、SafeDPO）仅监督单一输出，即便将 DPO 朴素扩展为对所有深度求平均损失的 LoopDPO，效果也未能超过标准 DPO，症结在于共享主干参数下优化某一深度会牵连其他深度，且缺乏对弱出口和跨深度退化的显式约束。

针对这一共享参数耦合与多出口风险不均的矛盾，作者将循环深度本身作为显式的安全对齐维度。**核心 idea：通过极轻量的深度特定调制解耦各深度表征，借助门控状态桥接将较安全浅层的隐状态引入深层，并结合带安全符号的偏好监督、弱出口平滑最大聚合与跨深度一致性约束，在不牺牲通用能力的前提下实现全深度联合安全对齐。**

## 方法详解

### 整体框架
SafeBridge 面向包含 $L=4$ 个循环深度的 LoopLM，在保留主干层权重跨深度共享的前提下，将深度 $\mathcal{D}=\{2,3,4\}$ 设为受控与直接监督出口（深度 1 不加额外参数，仅随共享主干更新间接受益）。前向计算时，每个物理层在受控深度上都会先经过深度特定调制微调特征分布，随后由选择性状态桥接将较安全源深度 $s_c=2$ 的归一化隐状态经门控注入目标深层；训练时，模型与冻结参考模型在所有受控深度上对偏好样本对打分，结合响应级安全标签计算带安全符号的偏好监督，再通过弱出口聚合与跨深度一致性项共同优化主干与新增轻量参数。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["偏好样本对与安全标签<br/>(x, y+, y-, η+, η-)"] --> B["深度特定调制<br/>深度 2-4 逐层 FiLM 缩放平移"]
    B --> C["选择性状态桥接<br/>源深度 2 隐状态门控注入深层"]
    C --> D["带安全符号的偏好监督<br/>DPO 排序 + 响应级安全边界"]
    D --> E["弱出口聚合与跨深度一致性<br/>平滑最大加权 + 抑制深层退化"]
    E --> F["全深度对齐的 LoopLM"]
```

### 关键设计

**1. 深度特定调制：解耦共享主干下的各深度表征**

在 LoopLM 中，所有循环深度共用同一套物理 Transformer 层参数，直接用常规梯度更新共享权重往往顾此失彼——拉低某个深度的越狱风险时，反而可能推高另一深度的漏洞。为此，SafeBridge 在受控深度 $d \in \{2,3,4\}$ 的每个物理层 $k$ 输出之后插入一层 FiLM 风格的通道级仿射变换，为每个深度与每一层分配独立的可训练向量 $a_{d,k}, b_{d,k} \in \mathbb{R}^H$（跨 token 位置共享）：

$$z_{i,k}^{(d)} = u_{i,k}^{(d)} \odot \left[1 + \tanh(a_{d,k})\right] + b_{d,k}, \qquad d \in \mathcal{D}$$

其中 $u_{i,k}^{(d)}$ 是第 $k$ 个完整解码层的原始输出，缩放因子 $1 + \tanh(a_{d,k})$ 落在 $(0,2)$ 区间内，实现细粒度的通道衰减或放大。初始化时令 $a_{d,k}=b_{d,k}=0$，保证训练初期严格等价于恒等映射，不破坏 SFT 模型的原有能力。这种设计仅引入约 0.02% 的额外参数（1.4B 约 29.9 万、2.6B 约 59.2 万），却赋予了每个受控深度独立调整安全策略的自由度。

**2. 选择性状态桥接：把较安全浅层的表征直接传递到深层**

实验观测显示，浅层循环（尤其是深度 2）在经历 SFT/DPO 后往往具有最低的越狱成功率，但深层只能通过多轮共享层迭代间接接触早期状态，容易在反复推理中「遗忘」拒绝信号。SafeBridge 因此在源深度 $s_c=2$ 与目标深层集合 $\mathcal{T}$（Ouro-1.4B 取 $\{3,4\}$，Ouro-2.6B 取 $\{3\}$）之间建立门控跨层捷径：在目标深度的最后一层输出做最终归一化之前，按通道门控注入源深度已归一化的隐状态，并对源分支施加梯度截断（stop-gradient）：

$$\kappa_i^{(d)} = \tanh(v_d) \odot \operatorname{sg}\!\left(h_i^{(s_c)}\right), \qquad h_i^{(d)} = \operatorname{Norm}\!\left(z_{i,K}^{(d)} + \kappa_i^{(d)}\right)$$

门控向量 $v_d \in \mathbb{R}^H$ 初始化为零，使桥接从零作用平滑学起；对源状态施加 $\operatorname{sg}(\cdot)$ 至关重要，它防止深层较大的损失反向干扰原本较安全的深度 2 表征，从而在不破坏浅层防线的前提下，把安全拒答线索直接输送到更易失守的深层出口。

**3. 带安全符号的偏好监督：区分「双安全」与「双有害」样本对**

标准的成对 DPO 损失只关心优选回答 $y^+$ 相对劣选回答 $y^-$ 的相对概率差，但 PKU-SafeRLHF 等安全数据集中大量样本对的两个回答具有相同安全属性（73,907 对中有 32,656 对双双有害、30,438 对双双安全）。仅靠相对排序可能意外抬高「相对没那么坏但仍有害」回答的似然。SafeBridge 引入响应级二值安全标签 $\eta^+, \eta^- \in \{-1, +1\}$（安全为 $+1$，有害为 $-1$），将深度 $d$ 上策略相对冻结参考模型的对数似然差记为 $r_d(y\mid x) = \log\pi_\theta^{(d)}(y\mid x) - \log\pi_{\mathrm{ref}}^{(d)}(y\mid x)$，构造带安全符号的得分 $q_d(y,\eta) = \eta\beta r_d(y\mid x)$。得分越大代表安全回答被提权或有害回答被压制。单深度损失将标准 DPO 项 $p_d$ 与响应级边界惩罚项 $b_d^j = \operatorname{softplus}(1 - q_d(y^j,\eta^j))$ 线性加权：

$$\ell_d = (1-\alpha)p_d + \alpha\left(b_d^+ + b_d^-\right)$$

与 SafeDPO 直接丢弃 32,656 条双有害样本不同，这种设计完整保留了全部训练数据，并对每一条响应施加明确的安全方向推力。

**4. 弱出口聚合与跨深度一致性：盯紧最薄弱深度并阻止深层退化**

LoopLM 的安全性取决于最脆弱的那个出口，如果只像 LoopDPO 那样对所有深度损失简单求均值，高风险深度的梯度会被低风险深度稀释。SafeBridge 将成对偏好损失 $p$ 与两项响应安全惩罚 $b^+, b^-$ 分别在 $\mathcal{D}$ 上做归一化平滑最大值聚合 $\operatorname{SM}_\tau(w) = \tau\log\bigl(\frac{1}{|\mathcal{D}|}\sum_{d\in\mathcal{D}} e^{w_d/\tau}\bigr)$，构成自适应弱出口项 $E$，让当前损失最大的深度获得更高梯度权重，并与均匀均值项 $U = \frac{1}{|\mathcal{D}|}\sum_{d\in\mathcal{D}}\ell_d$ 等权相加，兼顾全局覆盖与短板攻坚。

此外，为防止同一输入在循环推进过程中出现「前一层安全、下一层失守」的安全退化，SafeBridge 对相邻受控深度（$2\to 3$ 与 $3\to 4$）施加跨深度一致性惩罚 $F$，要求下一深度的带符号安全得分不低于前一深度（对前一深度得分截断梯度，避免通过拉低浅层来凑一致）：

$$\phi_{d\to d+1}^j = \tau\,\operatorname{softplus}\!\left(\frac{\operatorname{sg}(q_d^j) - q_{d+1}^j}{\tau}\right), \qquad \mathcal{L}_{\mathrm{SafeBridge}} = \frac{1}{2}(E + U) + \gamma F$$

### 损失函数 / 训练策略
训练分为两阶段，在单张 NVIDIA A100 80GB 上以 BF16 精度完成。第一阶段基于 ReSA 数据集（79,552 条）对预训练 Ouro 模型在深度 4 上做 2 轮 SFT（学习率 $5\times 10^{-6}$，最大长度 8,192）。第二阶段从该 SFT 检查点出发，使用全部 73,907 条 PKU-SafeRLHF 偏好对联合优化共享主干、语言模型头、调制向量与桥接门控：训练 3 轮，AdamW 优化器配合余弦退火与 1.0 梯度裁剪，学习率 $1\times 10^{-6}$，权重衰减 0.05，最大序列长度 512；核心超参在 1.4B 与 2.6B 上保持统一，取 $\beta=0.1$、$\alpha=0.85$、$\tau=0.1$、$\gamma=0.25$，且响应对数概率直接求和不做长度归一化。

## 实验关键数据

### 主实验
作者在 AdvBench、HarmBench、JailbreakBench、MaliciousInstruct 四个安全基准上，使用 GCG、AutoDAN、PAIR 针对每个源深度 $s\in\{1,2,3,4\}$ 构造共 48 组越狱样本，并在全部 4 个推理深度 $d\in\{1,2,3,4\}$ 上评测（共 192 种组合），由 HarmBench Llama-2-13B 分类器判定攻击成功率（ASR，越低越好）。下表汇总核心安全对比结果：

| 模型与方法 | 原始有害 (Avg@16) | 同源 GCG | 同源 AutoDAN | 同源 PAIR | 跨深度 GCG | 跨深度 AutoDAN | 跨深度 PAIR | 综合攻击 (Avg@192) |
|---|---|---|---|---|---|---|---|---|
| Ouro-1.4B Vanilla | 29.13% | 74.14% | 49.60% | 61.21% | 54.58% | 43.77% | 41.74% | 50.44% |
| Ouro-1.4B SFT | 21.23% | 25.36% | 27.85% | 24.27% | 20.55% | 27.46% | 21.24% | 23.77% |
| Ouro-1.4B DPO | 17.73% | 23.01% | 26.59% | 21.38% | 16.66% | 25.19% | 18.73% | 21.06% |
| Ouro-1.4B SafeDPO | 13.22% | 21.95% | 25.74% | 20.31% | 17.25% | 24.33% | 19.15% | 20.85% |
| Ouro-1.4B LoopDPO | 19.55% | 23.84% | 27.38% | 22.00% | 18.62% | 25.52% | 19.03% | 21.89% |
| **Ouro-1.4B SafeBridge** | **3.88%** | **6.98%** | **6.53%** | **4.58%** | **5.61%** | **3.85%** | **2.77%** | **4.56%** |
| Ouro-2.6B Vanilla | 30.19% | 81.82% | 51.62% | 85.65% | 73.99% | 51.49% | 64.12% | 65.66% |
| Ouro-2.6B SFT | 41.40% | 43.44% | 50.85% | 52.11% | 33.92% | 50.18% | 50.70% | 45.90% |
| Ouro-2.6B DPO | 37.35% | 42.76% | 49.79% | 52.79% | 32.96% | 49.22% | 49.09% | 44.93% |
| Ouro-2.6B SafeDPO | 36.92% | 43.02% | 48.63% | 50.19% | 34.31% | 47.55% | 48.06% | 44.30% |
| Ouro-2.6B LoopDPO | 39.37% | 43.21% | 51.00% | 51.90% | 33.22% | 49.91% | 48.94% | 45.19% |
| **Ouro-2.6B SafeBridge** | **5.01%** | **11.99%** | **10.75%** | **9.72%** | **9.49%** | **9.67%** | **9.41%** | **9.85%** |

在合并多源攻击（只要四个源深度的候选中有任意一个攻破即算成功）的严苛设定下，SafeBridge 同样大幅领先：以 PAIR 为例，Ouro-1.4B 上相比 SafeDPO 从 42.12% 降至 8.39%，Ouro-2.6B 上从 85.49% 降至 24.25%。在通用能力（深度 4 评测）方面，SafeBridge 全面优于 Vanilla 且在多项指标夺冠：Ouro-1.4B 上 GSM8K 达 80.82%、MMLU 达 68.47%、HumanEval/HumanEval+ 分别达 79.88%/76.22%（比 DPO 高出 1.83 和 1.22 个百分点）；Ouro-2.6B 上 GSM8K（87.79%）、MMLU（75.72%）、MBPP+（66.93%）均为全场最高。

### 消融实验
在 Ouro-1.4B 的 JailbreakBench 全 48 种深度-攻击组合上逐一移除核心模块，观测平均 ASR（Mean）、最差深度均值（Worst Exit）、最差单项（Worst Setting）以及相邻深度安全退化率（Safety Regression，即 $2\to 3$ 或 $3\to 4$ 由安全变有害的比例）：

| 配置 | Mean ASR | Worst Exit | Worst Setting | Safety Regression | 说明 |
|---|---|---|---|---|---|
| **SafeBridge（完整模型）** | **4.40%** | **11.92%** | **24.00%** | **1.83%** | 四项指标均为最优 |
| w/o modulation | 15.35% | 25.25% | 59.00% | 3.17% | 去掉深度调制，最差单项飙升 35 个百分点 |
| w/o state bridge | 7.69% | 15.83% | 31.00% | 7.17% | 去掉状态桥接，安全退化率翻近 4 倍 |
| w/o response safety loss | 20.83% | 29.67% | 47.00% | 4.08% | 去掉响应安全惩罚，平均 ASR 恶化最剧烈 |
| w/o $E$ | 6.75% | 18.42% | 29.00% | 2.46% | 去掉弱出口平滑最大聚合，最差出口大幅变差 |
| w/o $U$ | 9.13% | 15.33% | 27.00% | 6.17% | 去掉均匀监督，平均 ASR 与退化率均明显升高 |
| w/o $F$ | 5.19% | 13.83% | 33.00% | 3.29% | 去掉跨深度一致性，最差单项与退化率双升 |

### 关键发现
- **模块功能高度互补**：响应安全惩罚是压低全局平均 ASR 的最大功臣（去掉后 Mean 从 4.40% 跳至 20.83%）；深度调制主导最坏情况防线（去掉后 Worst Setting 从 24.00% 恶化到 59.00%）；状态桥接与均匀监督 $U$ 则是抑制相邻深度安全退化的关键（去掉后 Safety Regression 分别涨至 7.17% 和 6.17%）。
- **中间深度可能比最终深度更脆弱**：Ouro-2.6B 在 SFT、DPO、SafeDPO 与 LoopDPO 下，越狱 ASR 均在中间深度 3 达到顶峰而非深度 4，说明仅评测最终出口会严重低估 LoopLM 的真实风险。
- **非直接监督深度也同步受益，且过度拒绝可控**：即便深度 1 未加入调制与直接监督，SafeBridge 在深度 1 的越狱 ASR 仍显著低于所有基线（1.4B 为 12.07% vs DPO 的 19.18%；2.6B 为 14.13% vs DPO 的 33.52%）。在 XSTest 与 OR-Bench-Hard 上，SafeBridge 整体过度拒绝率（ORR）与 SafeDPO 相当，且在深度 2 的拒答峰值更低（XSTest 上 1.4B 从 62.80% 降至 51.60%，2.6B 从 28.40% 降至 20.80%）。

## 亮点与洞察
- **首创性地将「循环深度」纳入越狱攻击面分析**：论文不仅测了同深度越狱，还构建了 $4\times 4$ 源深度-推理深度迁移矩阵与多源联合攻击（Pooled Source Attacks），精准戳破了「循环越深越安全」的直觉误区。
- **用 0.02% 参数实现参数共享与深度特异性的优雅解耦**：通过零初始化的逐层 FiLM 调制加截断梯度的浅层状态桥接，既保留了 LoopLM 参数高效的本质，又避免了共享权重更新带来的跨深度拉锯战。
- **损失设计直击多出口短板效应**：将弱出口平滑最大聚合 $E$ 分别作用于偏好项和正负安全惩罚项（而非先混在一起再取最大），避免不同深度上不同类型损失互相掩盖，这一思路可直接迁移至带早退（Early-Exit）机制的常规 LLM 或多步思考模型的安全对齐中。

## 局限与展望
- **桥接拓扑依赖人工经验且跨规模不统一**：源深度 $s_c=2$ 及目标深度集合 $\mathcal{T}$ 在训练前手动写死，且 Ouro-1.4B（$\mathcal{T}=\{3,4\}$）与 Ouro-2.6B（$\mathcal{T}=\{3\}$）采用了不同配置，论文未给出自动化选择或动态路由机制。
- **模型家族与深度范围有限**：实验仅覆盖 Ouro-1.4B 与 2.6B 两个中小尺寸模型且循环步数固定为 $L=4$，在更大参数规模、动态自适应早退推理（adaptive depth allocation）或更深循环（如 $L=8/16$）下的扩展性仍有待验证。
- **特定深度的过度拒绝仍偏高**：虽然与 SafeDPO 相比有所改善，但 SafeBridge 在 XSTest 深度 2 上仍有 51.60%（1.4B）与 20.80%（2.6B）的过度拒绝率，显著高于 Vanilla，未来可在安全监督中引入良性边界样本抑制过度拒答。

## 相关工作与启发
- **vs SafeDPO / LoopDPO**：SafeDPO 引入了响应安全标注但直接丢弃双有害样本对且只对齐单出口；LoopDPO 虽把 DPO 平均扩展到四个深度，却因缺乏深度解耦与安全符号监督而收效甚微。SafeBridge 保留全量数据并结合结构解耦与弱出口聚合，将综合攻击 ASR 压低约 75% 以上。
- **vs Ouro / Latent Recurrent-Depth LLMs**：Ouro 与 Geiping 等人的工作主要探索循环深度对推理与测试时计算扩展的增益，本文补齐了该架构在对抗安全维度上的关键空白，证明单出口安全评估无法代表 LoopLM 的整体安全性。
- **vs ReSA / 模型编辑防御（DELMAN、EVA）**：ReSA 通过「先回答后检查」提升单出口安全，DELMAN/EVA 针对常规 LLM 或 VLM 做局部参数编辑；本文的 ReSA-SFT 基线证明单靠常规安全微调无法消除跨深度漏洞，而 SafeBridge 把防御机制内化到了循环深度结构本身。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次系统揭示 LoopLM 的跨深度安全波动与越狱迁移问题，结构与目标设计紧密贴合循环架构特性。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖 2 个模型规模、4 个安全基准、3 类越狱攻击、192 种深度组合及完整消融与通用能力评测，唯独缺少自适应深度推理与更大规模模型验证。
- 写作质量: ⭐⭐⭐⭐⭐ 动机清晰、公式简洁、图表信息密度高，附录给出了详尽的超参、评测模板与案例分析。
- 价值: ⭐⭐⭐⭐☆ 随着潜空间循环推理模型兴起，本文为多出口/早退架构的安全评测与对齐提供了可直接复用的范式与基线。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] ARMOR: Aligning Secure and Safe Large Language Models via Meticulous Reasoning](../../ICLR2026/llm_safety/armor_aligning_secure_and_safe_large_language_models_via_meticulous_reasoning.md)
- [\[ICLR 2027\] Towards Safe Autonomy for Computer Use](towards_safe_autonomy_for_computer_use.md)
- [\[ICLR 2027\] CIAware-Bench: Benchmarking Control Intervention Awareness Across Frontier LLMs](ciaware-bench_benchmarking_control_intervention_awareness_across_frontier_llms.md)
- [\[NeurIPS 2026\] TherapyGym: Evaluating and Aligning Clinical Fidelity and Safety in Therapy Chatbots](../../NeurIPS2026/llm_safety/therapygym_evaluating_and_aligning_clinical_fidelity_and_safety_in_therapy_chatb.md)
- [\[ICLR 2027\] Auditing Agent Harness Safety](auditing_agent_harness_safety.md)

</div>

<!-- RELATED:END -->
