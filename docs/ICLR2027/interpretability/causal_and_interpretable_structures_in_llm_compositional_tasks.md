---
title: >-
  [论文解读] Causal and Interpretable Structures in LLM Compositional Tasks
description: >-
  [ICLR 2027][可解释性][机制可解释性] 本文通过函数 ANOVA 分解将大模型残差流激活精确拆分为单变量与高阶交互分量，在 4 个主流模型家族与 4 类循环概念组合任务上揭示了「中层编码隐式二元差值关系 $\gamma = B - A$、深层接力组合为三元答案表示 $D = C + \gamma$」的逐层几何与因果机制，并发现仅保留三元交互项反而能提升预测准确率且关系表示支持跨领域迁移。
tags:
  - "ICLR 2027"
  - "可解释性"
  - "机制可解释性"
  - "函数 ANOVA 分解"
  - "组合关系表示"
  - "因果干预"
  - "激活操控"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/interpretability/causal_and_interpretable_structures_in_llm_compositional_tasks/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/interpretability/causal_and_interpretable_structures_in_llm_compositional_tasks/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Causal and Interpretable Structures in LLM Compositional Tasks

**会议**: ICLR 2027  
**arXiv**: [2609.35970](https://arxiv.org/abs/2609.35970)  
**领域**: 可解释性  
**关键词**: 机制可解释性, 函数 ANOVA 分解, 组合关系表示, 因果干预, 激活操控  
**网页版**: [https://papernotes.org/ICLR2027/interpretability/causal_and_interpretable_structures_in_llm_compositional_tasks/](https://papernotes.org/ICLR2027/interpretability/causal_and_interpretable_structures_in_llm_compositional_tasks/)  

## 一句话总结
本文通过函数 ANOVA 分解将大模型残差流激活精确拆分为单变量与高阶交互分量，在 4 个主流模型家族与 4 类循环概念组合任务上揭示了「中层编码隐式二元差值关系 $\gamma = B - A$、深层接力组合为三元答案表示 $D = C + \gamma$」的逐层几何与因果机制，并发现仅保留三元交互项反而能提升预测准确率且关系表示支持跨领域迁移。

## 研究背景与动机
大语言模型（LLM）在许多推理任务中不仅依赖单个输入 token 的语义，还需要隐式推断多个 token 之间的关系并进行组合运算。例如在“会议安排在 1 月 13 日到 3 月 13 日之间，与 5 月 13 日到 ___ 相同”这类提示词中，模型必须先从 $A$（1 月）和 $B$（3 月）推断出未显式给出的时间差 $\gamma = B - A \pmod{12}$，再将其与 $C$（5 月）组合得到下一个 token $D = C + \gamma \pmod{12}$。尽管已有机制可解释性研究揭示了月份、星期等单个循环概念在隐空间中呈低维流形分布，也有工作分析了给定显式偏移量时的模算术神经元回路，但当关系本身并未显式输入、而是由多个独立变化的 token 联合决定时，残差流中如何表示并逐层演化这种联合依赖仍缺乏系统刻画。

这一问题的核心困难在于「表示叠加」与「几何-因果脱节」。一方面，在最后一 token 的残差流激活中，来自均值背景、单个实体 $A,B,C$ 以及二元/三元联合交互的变化混杂在同一高维向量里，直接看原始激活很难分离出纯粹的关系信号；另一方面，即便某些内部表示呈现出清晰的低维几何结构或高线性可解码性，也不代表模型在下游计算中真正因果地使用了它。

本文选择在可控的循环概念组合任务（月份、小时、星期、音符）上，引入统计学中的精确正交分解工具来剥离各阶依赖，并结合频谱度量与激活干预完成从几何到因果的闭环验证。**核心 idea：利用函数 ANOVA 分解将残差流激活精确拆解为加性项与各阶交互集合（$H_{AB}, H_{BC}, H_{CA}, H_{ABC}$），用傅里叶模式占比与能量占比追踪其逐层几何组织，再通过集合消融、替换、关系向量操控与子空间对齐迁移，证明 LLM 按「中层二元关系 $\to$ 深层三元答案」的因果接力完成组合推理。**

## 方法详解

### 整体框架
本文围绕「分离联合表示 $\to$ 量化几何结构 $\to$ 验证因果角色 $\to$ 测试操控与跨领域复用」四步构建表征级分析管线。给定一组固定句式模板（仅替换不影响任务的复现变量 `name`/`noun`/`dates`/`day` 且严格保持 token 长度一致），令 $(A,B,C)$ 独立遍历循环词表 $\mathcal{X}$（如 $N=12$ 的月份/小时或 $N=7$ 的星期/音符），收集每个 Transformer 块输出处最后一 token 的残差流激活集合 $\Phi_\ell^r$，进而逐层剖析交互分量的几何组织、因果必要性、可控性与跨领域可迁移性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    IN["循环概念组合提示词集合<br/>遍历 (A, B, C) ∈ X³"] --> S1["函数 ANOVA 激活集合分解<br/>拆出均值、加性项与 H_AB / H_BC / H_CA / H_ABC"]
    S1 --> S2["傅里叶模式占比与能量占比度量<br/>量化按 γ 或 D 的几何组织与相对幅值"]
    S2 --> S3["逐层因果消融、替换与接力验证<br/>区分因果有效交互与因果惰性结构"]
    S3 --> S4["关系向量操控与 Procrustes 跨领域迁移<br/>沿 γ / D 偏移预测并跨循环域移植交互子空间"]
    S4 --> OUT["揭示中层 H_AB → 深层 H_ABC 组合机制"]
```

### 关键设计

**1. 函数 ANOVA 激活集合分解：无损剥离单变量与高阶交互分量**

原始残差流激活 $\bm{\phi}^r(A,B,C)$ 同时混杂了提示词模板均值、三个实体的各自语义以及实体间的联合关系，直接做 PCA 或探针容易被单实体流形淹没。本文采用精确的函数 ANOVA 恒等式，按对变量求期望的方式将激活逐阶正交分解为均值项、一阶加性项、二阶两两交互项和三阶交互项：

$$\bm{\phi}^r(A,B,C) = \bm{\mu}^r + \bm{h}_A^r + \bm{h}_B^r + \bm{h}_C^r + \bm{h}_{AB}^r + \bm{h}_{BC}^r + \bm{h}_{CA}^r + \bm{h}_{ABC}^r$$

其中 $\bm{\mu}^r = \mathbb{E}_{ABC}(\bm{\phi}^r)$，$\bm{h}_A^r = \mathbb{E}_{BC}(\bm{\phi}^r) - \bm{\mu}^r$，$\bm{h}_{AB}^r = \mathbb{E}_C(\bm{\phi}^r) - \bm{\mu}^r - \bm{h}_A^r - \bm{h}_B^r$，余项 $\bm{h}_{ABC}^r$ 则捕获剔除所有低阶效应后的纯三元联合依赖。由于所有非零阶分量对所依赖的每个变量都满足零均值，它们在集合平均内积下严格两两正交，且二元差值 $\gamma = B - A$ 的依赖不可能出现在低于 $H_{AB}^r$ 的项中，三元答案 $D = C + B - A$ 的依赖也不可能出现在低于 $H_{ABC}^r$ 的项中。同时作者注意到 $A=B$、$B=C$ 或 $C=A$ 等重合样本的交互向量范数显著偏大，因此分解基于全集合计算，但在主文定量分析中剔除重合样本以防指标失真（并在附录保留全样本复现验证）。

**2. 傅里叶模式占比与能量占比度量：联合刻画几何有序度与表征强度**

为了避免仅靠二维 PCA 视觉判断流形结构，本文利用变量 $A,B,C$ 的循环对称性，对每个交互集合做离散傅里叶变换（DFT）。若二阶交互 $\bm{h}_{AB}^r$ 仅由差值 $\gamma = B - A \pmod{N}$ 决定，则其频谱能量会完全集中在满足 $k_A + k_B \equiv 0 \pmod{N}$ 的对角模式上；类似地，若三阶交互 $\bm{h}_{ABC}^r$ 仅由答案 $D = C + B - A$ 决定，则频谱能量集中在 $(k_A, k_B, k_C) = (-k, k, k)$ 模式上。据此定义模式占比 $m(H_S^r) \in [0, 1]$（附录证明其由 Parseval 恒等式严格等价于按 $\gamma$ 或 $D$ 分簇的质心方差占比）：

$$m(H_{AB}^r) := \frac{\sum_{k_A = -k_B} \|\widehat{\bm{h}}_{k_A k_B}^r\|_2^2}{\sum_{k_A, k_B} \|\widehat{\bm{h}}_{k_A k_B}^r\|_2^2}, \qquad e(H_S^r) := \frac{\mathbb{E}_S(\|\bm{h}_S^r\|_2^2)}{\mathbb{E}_{ABC}(\|\bm{\phi}^r(A,B,C) - \bm{\mu}^r\|_2^2)}$$

高模式占比本身可能出现在范数趋近于零的噪声分量上，而跨层直接比向量范数又会被随深度膨胀的均值项 $\bm{\mu}^r$ 干扰。因此能量占比 $e(H_S^r)$ 利用正交分解的方差可加性（所有非空子集能量占比之和恒为 1），归一化衡量每个交互集合在去均值激活总能量中的真实份额，两者合用才能准确锁定「既有序又有显著强度」的活跃层段。

**3. 逐层因果消融、替换与接力验证：区分真实因果回路与几何副产物**

几何上高度有序并不意味着下游计算真正依赖它。本文在每一层的最后一 token 位置实施两类互补的残差流干预：一是集合消融（$\widetilde{\bm{\phi}}^r = \bm{\phi}^r - \bm{h}_S^r$），检验移除某交互项是否导致准确率骤降（测必要性）；二是集合替换（$\widetilde{\bm{\phi}}^r = \bm{\mu}^r + \bm{h}_S^r$），剔除除均值和单一交互项外的所有其他分量并与仅保留 $\bm{\mu}^r$ 的基线对照，检验单一交互项能否支撑后续计算（测充分性）。

为进一步确认深层 $H_{ABC}^r$ 是否由中层 $H_{AB}^r$ 计算而来，作者设计了因果接力实验：在第 15 层消融 $H_{AB}^r$ 后放行模型继续前向传播，在后续各层重新计算 ANOVA 分解。结果显示第 18 层原本急剧攀升的 $H_{ABC}^r$ 模式占比与能量占比均被显著抑制，直接证实了 $H_{AB}^r \to H_{ABC}^r$ 的跨层计算依赖；与之形成鲜明对比的是，$H_{BC}^r$ 与 $H_{CA}^r$ 虽然同样呈现极高的差值模式占比，但消融它们几乎不降分、单独保留它们也不能维持性能，证明二者是随循环 token 共现自然产生却在预测中「因果惰性」的几何副产物。

**4. 关系向量操控与 Procrustes 跨领域迁移：验证按 $\gamma / D$ 的定向可控性与领域共享性**

仅有整体消融尚不足以证明模型利用了交互项内部按 $\gamma$ 或 $D$ 排列的几何结构。作者按相同关系值求平均构造类质心操控向量 $\bar{\bm{h}}_\gamma^r = \mathbb{E}_{AB}[\bm{h}_{AB}^r \mid B-A=\gamma]$ 与 $\bar{\bm{h}}_D^r = \mathbb{E}_{ABC}[\bm{h}_{ABC}^r \mid C+B-A=D]$（附录证明其差值严格等价于均值差操控），在目标层注入 $\alpha(\bar{\bm{h}}_{S+\delta}^r - \bar{\bm{h}}_S^r)$，并以目标答案 $D^* = D + \delta$ 的 Top-3 logit 间隔变化 $\Delta m_3 = m_3^{\text{steered}} - m_3^{\text{baseline}}$ 量化操控效果。同时也在附录用对称化逐样本反事实向量 $\widetilde{\bm{h}}_{AB|\delta}^r$ 与 $\widetilde{\bm{h}}_{ABC|\delta}^r$ 做了交叉验证。

在跨领域迁移部分，作者将域 2（如 12 小时制时间）提取的 $H_{AB}^{(2)}$ 直接移植替换掉域 1（月份）被消融的 $H_{AB}^{(1)}$，甚至用跨领域差值 $\bar{\bm{h}}_{\gamma+\delta}^{(2)} - \bar{\bm{h}}_\gamma^{(1)}$ 操控预测。对于直接移植效果不稳定的 $H_{ABC}$，作者进一步在 70% 复现样本上对两域交互矩阵的前 $q = N - 1$ 个右奇异向量子空间求解正交 Procrustes 对齐矩阵 $R^*$，构造映射 $Q = V_q^{(2)} R^* (V_q^{(1)})^T$ 并在 30% 留出复现样本上评估，验证跨领域失败的主因是残差流子空间基旋转而非底层组合结构不同。

### 一个完整示例
以 Llama-3.1-8B 的月份任务为例，输入提示词为 “Hi John, the conference is scheduled between January 13 and March 13. This is the same time as between May 13 and”，其中 $A=\text{January}$、$B=\text{March}$、$C=\text{May}$，隐含差值 $\gamma = 2$，正确答案 $D = \text{July}$。前向传播至中层（第 14–17 层，峰值在第 15 层）时，最后一 token 残差流中的 $H_{AB}^r$ 能量占比达到峰值且按 $\gamma=2$ 高度聚簇；此时若将其替换为 $\bar{\bm{h}}_{\gamma+4}^r$（偏移 $\delta=4$），输出答案会稳定平移至 November，而若在第 15 层消融 $H_{AB}^r$，模型既无法在第 18 层长出按 $D$ 组织的 $H_{ABC}^r$，最终准确率也大幅跌落。进入第 17–18 层后，残差流完成交接：$H_{AB}^r$ 能量回落、因果作用消失，而 $H_{ABC}^r$ 能量骤增并按 $D=\text{July}$ 高度有序；此后仅保留 $\bm{\mu}^r + \bm{h}_{ABC}^r$ 剔除其他全部加性与交互项，反而能消除尾部干扰、使 Top-3 准确率超过未修改的原模型。

## 实验关键数据

### 主实验
实验覆盖 4 大模型家族共 7 个基座模型（3B–24B）与 4 类循环概念（月份、小时、星期、音符），每组设置随机采样 10 组复现模板；表 1 汇总了各模型在全提示词集上的基线 Top-1 / Top-3 准确率（Qwen、Gemma、Mistral 因单数字分词导致小时变量 token 宽度不统一而标注 N/A；主文在 Llama-3.1-8B 月份任务上剔除重合样本后 Top-1 为 $62.2\% \pm 5.1\%$，Top-3 为 $85.4\% \pm 3.3\%$）。

| 模型 | 指标 | Months ($N=12$) | Hours ($N=12$) | Weekdays ($N=7$) | Music ($N=7$) |
|------|------|-----------------|----------------|------------------|---------------|
| Llama-3.2-3B | Top-1 / Top-3 | 53.4±2.2% / 72.2±2.8% | 78.5±3.2% / 95.2±1.1% | 78.3±2.5% / 96.8±0.8% | 70.9±0.3% / 91.9±0.5% |
| Llama-3.1-8B | Top-1 / Top-3 | 66.0±3.9% / 84.8±2.6% | 79.9±1.8% / 94.7±1.5% | 78.8±1.1% / 98.6±0.3% | 79.3±0.7% / 90.2±0.4% |
| Qwen-2.5-7B | Top-1 / Top-3 | 62.7±7.0% / 82.5±6.8% | N/A | 75.4±2.4% / 98.7±0.8% | 89.5±0.6% / 99.7±0.2% |
| Qwen-3-8B | Top-1 / Top-3 | 68.5±4.5% / 86.5±2.6% | N/A | 67.5±3.4% / 94.0±1.0% | 84.9±1.7% / 99.5±0.3% |
| Gemma-2-9B | Top-1 / Top-3 | 58.3±5.9% / 78.8±6.2% | N/A | 85.4±2.6% / 98.8±1.7% | 70.7±0.6% / 87.0±0.3% |
| Gemma-3-12B | Top-1 / Top-3 | 66.5±1.8% / 84.1±1.7% | N/A | 85.5±1.4% / 98.3±1.1% | 75.1±1.3% / 94.0±0.8% |
| Mistral-small-24B | Top-1 / Top-3 | 76.7±2.7% / 94.3±1.6% | N/A | 79.5±0.7% / 95.7±0.7% | 76.7±0.7% / 99.1±0.3% |

### 消融实验
表 2 汇总了 Llama-3.1-8B 在月份任务上的关键表征诊断、因果干预与重合样本范数分析结果（随机零模型下二阶模式占比期望为 $0.09$，三阶为 $0.008$；均匀先验下 Top-3 随机准确率为 $25\%$）。

| 实验配置 / 交互项 | 关键层段与现象 | 定量指标 / 因果结论 |
|-------------------|----------------|---------------------|
| 消融 $H_{AB}^r$ | 第 15–17 层（第 15 层掉点最大） | Top-3 准确率大幅下降；且阻断第 18 层 $H_{ABC}^r$ 模式与能量涌现 |
| 消融 $H_{ABC}^r$ | 第 17 层之后急剧恶化 | 临近末层消融时准确率跌至接近随机水平（25%） |
| 消融 $H_{BC}^r$ / $H_{CA}^r$ | 全深度（0–31 层） | 对 Top-3 准确率几乎无影响，虽模式占比高但属因果惰性 |
| 仅保留 $\bm{\mu}^r + H_{AB}^r$ | 第 0–17 层维持基线，17 层后骤降 | 证明中层仅靠 $H_{AB}^r$ 足以支撑后续组合，深层不再够用 |
| 仅保留 $\bm{\mu}^r + H_{ABC}^r$ | 第 17 层前同 $\bm{\mu}^r$ 基线，17 层后跃升 | 显著优于 $\bm{\mu}^r$ 基线，且**超过未修改原模型**（>85.4% Top-3） |
| 控制模板（非循环 / Off-by-1 / List） | 全深度对照（Appendix E） | 非循环无结构；Off-by-1 与 List 仍有高二阶模式占比但低能量，且 $H_{ABC}^r \approx 0$ |
| 重合变量范数诊断（第 15 层，Table 5） | $\gamma=0$ vs. $\gamma \in \{1,\dots,11\}$ | $H_{AB}$ 均范数 7.445 vs. 2.307–5.875；$H_{BC}$ 4.343 vs. 0.853–1.921；$H_{CA}$ 6.448 vs. 1.220–3.189 |

### 关键发现
- **全家族一致的两阶段分工**：全部 7 个模型与 4 类循环域都复现了「中层 $H_{AB}$ 占优 $\to$ 深层 $H_{ABC}$ 接管」的几何与因果跃迁；多数模型在单层附近发生陡峭切换（如 Llama-3.1-8B 的第 17–18 层），而 Gemma-2-9B / Gemma-3-12B 的过渡分散在连续数层中。
- **去噪增益现象**：在深层仅保留均值与三阶交互项 $\bm{\mu}^r + \bm{h}_{ABC}^r$ 反而超越未修改基线，说明其余低阶与无关交互项在末层计算中存在破坏性干扰。
- **几何结构不等于因果使用**：$H_{BC}$ 与 $H_{CA}$ 在主任务及 Off-by-1、List 控制模板中都保持很高的差值模式占比，但能量占比很低且消融无损，说明循环词共现即可诱发二阶几何，而真正与任务绑定的 $H_{ABC}$ 必须依赖组合任务结构才会涌现。
- **跨领域迁移的不对称性与子空间对齐**：Llama 上将 $H_{AB}$ 从 Hours 直接移植到 Months 能恢复并提升性能，但 Months $\to$ Hours 反而降分；而直接移植 $H_{ABC}$ 在多数模型-领域对上不稳定，经 $q=N-1$ 维正交 Procrustes 子空间对齐后，两者（尤其是 $H_{ABC}$）的跨领域恢复效果均大幅增强。

## 亮点与洞察
- **函数 ANOVA 用于残差流解耦**：相比训练线性探针或稀疏自编码器，函数 ANOVA 是无参数、无近似的精确正交恒等式，无需任何训练就能把单变量流形与各阶联合关系彻底分开，且与 DFT 模式占比、均值差操控在数学上严格贯通。
- **「几何有序却因果惰性」的强力反例**：论文同时观察到高度按差值组织的 $H_{BC}, H_{CA}$ 与真正驱动预测的 $H_{AB}$，为机制可解释性领域敲响警钟——仅靠流形可视化或高解码精度无法断言表征在推理中被因果使用。
- **与神经元级机制的深度呼应**：Feucht et al. (2026) 在 Llama-3.1-8B 第 18 层定位到负责循环算术的少量 MLP 傅里叶神经元，而本文在完全不看单个神经元的情况下，仅靠交互集合分解就在同一层锁定了 $H_{ABC}$ 的陡峭涌现，展示了「表征级定位关键层 $\to$ 神经元级精确定位回路」的可迁移分析范式。
- **仅留三元交互项反超原模型**：这一意外发现说明大模型残差流中并存的无关特征和次级交互在输出前会产生干扰，为测试时表示净化与精准干预提供了新思路。

## 局限与展望
- **变量数指数爆炸**：精确计算函数 ANOVA 需要遍历全笛卡尔积 $\mathcal{X}^p$，提示词数量随变量数 $p$ 按 $|\mathcal{X}|^p$ 指数增长，难以直接扩展到高元组合推理或超大词表。
- **受控循环算术设定**：当前实验限于同源循环概念且具有唯一确定算术答案的 3 变量模板，尚未验证非循环、异质概念或开放式多步推理任务中是否存在类似的正交交互层级。
- **分词与复现约束严格**：为避免位置偏移混淆，要求所有循环词与复现变量具有完全相同的 token 长度，导致 Qwen、Gemma、Mistral 无法评估小时领域；此外部分论文图表未给出全部干预曲线的精确表格数值。
- **可改进方向**：未来可结合抽样近似（如蒙特卡洛 Sobol / 稀疏 ANOVA 估计）突破 $|\mathcal{X}|^p$ 限制，并将表征级关键层定位与注意力头/MLP 神经元级回路追踪联动，解释第 15–18 层之间 $H_{AB}$ 与 $C$ 具体如何合成 $H_{ABC}$。

## 相关工作与启发
- **vs Feucht et al. (2026)**：他们研究显式给出偏移量 $\gamma$ 时的循环加法，在神经元层面识别出 Llama-3.1-8B 第 18 层的通用十进制加法 MLP 神经元；本文研究偏移量需从 $(A,B)$ 隐式推断的组合任务，在表征级用 ANOVA 跨 7 个模型揭示中层二元关系向深层三元答案的因果交接，两者在关键层位上高度互补。
- **vs Engels et al. (2025) / Kantamneni & Tegmark (2025)**：前人聚焦单个循环概念（月份、星期、数字）的低维圆周/螺旋流形或两数直接相加的三角几何，本文将其推进至三元组合任务，分离出超越单实体流形的高阶交互几何并严格检验其因果必要性。
- **vs Rimsky et al. (2024) / Todd et al. (2024)**：均值差操控与 Function Vectors 展示了残差流向量的定向控制与跨语境复用；本文从理论上证明基于 ANOVA 交互质心的操控向量严格等价于均值差操控，并进一步展示 Procrustes 子空间对齐可打通三阶交互表示的跨领域移植。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将精确函数 ANOVA 分解引入 LLM 组合关系可解释性，并发现「仅留三元交互反超原模型」与「几何有序但因果惰性」的清晰对照。
- 实验充分度: ⭐⭐⭐⭐⭐ 覆盖 4 大模型家族 7 个模型、4 类循环概念及 3 种控制模板，几何、消融、替换、接力、操控与跨领域对齐实验环环相扣。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑清晰克制，数学推导与直觉解释平衡得当，主文精炼而附录证明与复现极为详尽。
- 价值: ⭐⭐⭐⭐☆ 为组合推理表征研究提供了简洁可复用的分析框架，受限于 $|\mathcal{X}|^p$ 采样复杂度与受控循环任务设定。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Multitask Interactions in Recurrent Dynamics across 100 Cognitive Tasks](multitask_interactions_in_recurrent_dynamics_across_100_cognitive_tasks.md)
- [\[ACL 2026\] Constructing Interpretable Features from Compositional Neuron Groups](../../ACL2026/interpretability/constructing_interpretable_features_from_compositional_neuron_groups.md)
- [\[ICLR 2027\] Bilinear autoencoders find interpretable manifolds](bilinear_autoencoders_find_interpretable_manifolds.md)
- [\[ICLR 2026\] How Transformers Learn Causal Structures In-Context: Explainable Mechanism Meets Theoretical Guarantee](../../ICLR2026/interpretability/how_transformers_learn_causal_structures_in-context_explainable_mechanism_meets_.md)
- [\[ICLR 2027\] dattri-LLM: A Unified and Efficient Library for Training Data Attribution at LLM Scale](dattri-llm_a_unified_and_efficient_library_for_training_data_attribution_at_llm_.md)

</div>

<!-- RELATED:END -->
