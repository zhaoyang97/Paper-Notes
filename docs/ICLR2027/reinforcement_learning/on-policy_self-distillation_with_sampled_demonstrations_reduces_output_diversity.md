---
title: >-
  [论文解读] On-Policy Self-Distillation with Sampled Demonstrations Reduces Output Diversity
description: >-
  [ICLR 2027][强化学习][在线策略自蒸馏] 本文从理论与实验两方面揭示了基于采样示范的在线策略自蒸馏（SDSD）虽能取得较高 pass@1 准确率，却因最优策略按期望点态条件互信息（PCMI）而非均匀奖励对基座分布进行锐化，导致功能多样性与语义多样性显著坍缩、pass@k 曲线趋平并在需要多策略的分布外任务上失效。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "在线策略自蒸馏"
  - "输出多样性坍缩"
  - "点态条件互信息"
  - "GRPO"
  - "pass@k 扩展性"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# On-Policy Self-Distillation with Sampled Demonstrations Reduces Output Diversity

**会议**: ICLR 2027  
**arXiv**: [2606.26091](https://arxiv.org/abs/2606.26091)  
**OpenReview**: [https://openreview.net/forum?id=YrFQfNdCBC](https://openreview.net/forum?id=YrFQfNdCBC)  
**领域**: 强化学习  
**关键词**: 在线策略自蒸馏, 输出多样性坍缩, 点态条件互信息, GRPO, pass@k 扩展性  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity/](https://papernotes.org/ICLR2027/reinforcement_learning/on-policy_self-distillation_with_sampled_demonstrations_reduces_output_diversity/)  

## 一句话总结
本文从理论与实验两方面揭示了基于采样示范的在线策略自蒸馏（SDSD）虽能取得较高 pass@1 准确率，却因最优策略按期望点态条件互信息（PCMI）而非均匀奖励对基座分布进行锐化，导致功能多样性与语义多样性显著坍缩、pass@k 曲线趋平并在需要多策略的分布外任务上失效。

## 研究背景与动机
在大语言模型后训练中，监督微调（SFT）适合注入初始行为，在线策略强化学习（如 GRPO）擅长探索与精炼策略，而介于两者之间的在线策略蒸馏则借助更强教师模型对学生自身生成轨迹提供稠密的词元级监督。近期兴起的在线策略自蒸馏方法（如 SDPO、SDFT、OPSD 和 OPCD）进一步去掉了外部强教师，直接将同一模型（或其指数滑动平均 EMA）条件化在特权信息（例如采样得到的正确解题示范）上，从而为学生轨迹提供细粒度的逐词元反馈，在科学问答、持续学习和智能体任务上取得了亮眼的平均准确率。

然而，高平均准确率背后隐藏着未被充分审视的代价。当任务存在多条等价正确的解题路径，或在测试时通过增加采样次数来扩大解题覆盖率时，基于采样示范的自蒸馏（SDSD）表现出明显平坦的 `pass@k` 曲线：继续采样新轨迹几乎无法解决新问题；相比之下，使用二值验证奖励的 GRPO 仍能随采样数增加陡峭提升 `pass@k`。更重要的是，现有文献多把这种多样性下降笼统归因于在线策略优化共有的模式追逐（mode-seeking）效应，并常用词元级熵（token-level entropy）作为多样性代理指标，却忽略了自蒸馏本身在训练目标与最优策略层面引入的结构性偏差，也未检验词元熵是否真能反映高层策略差异。

本文从自蒸馏中「学生轨迹采样 + 示范轨迹采样」的双重采样交互切入，剖析教师条件化反馈如何放大模型既有偏好。**核心 idea：证明 SDSD 的最优策略并非像 KL 正则化强化学习那样按任务奖励均匀调制基座分布，而是按学生轨迹与采样示范之间的期望点态条件互信息（PCMI）进行指数倾斜，从而在理论上就会放大等价正确解之间的概率差距；并借助受控图路径搜索与科学问答实验，用功能多样性与语义多样性系统刻画这一坍缩现象。**

## 方法详解

### 整体框架
本文围绕「机理剖析 → 理论刻画 → 受控与真实基准诊断 → 多样性度量重构」四步展开，系统对比基于采样示范的在线策略自蒸馏（SDSD）与标准在线策略强化学习（GRPO）。在训练侧，本文先拆解 SDSD 中学生轨迹与正确示范之间的双重采样对齐偏差，再通过闭式推导比较 KL 正则化 RL 与 SDSD-KL 的最优策略差异；在验证侧，本文设计了最小离散动作环境、可控概念图路径搜索（Concept-Graph）以及科学问答（SciKnowEval）三套实验，并提出功能多样性与语义多样性两类指标以替代失灵的词元级熵。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入问题与基座策略"] --> B["双重采样与对齐偏差机制<br/>学生轨迹 + 正确示范条件化教师"]
    B --> C["基于期望 PCMI 的最优策略锐化理论<br/>序列级与词元级概率比放大"]
    C -->|对比标准 RL 均匀奖励| D["可控 Concept-Graph 与受控验证环境<br/>一维双峰 / 概念图 / 科学问答 / 外部示范"]
    D --> E["功能多样性与语义多样性评估指标<br/>pass@k 斜率与独立概念数诊断"]
    E --> F["结论：SDSD 提升 pass@1<br/>但引发多样性坍缩与 OOD 失效"]
```

### 关键设计

**1. 双重采样与对齐偏差机制：揭示自蒸馏强化常见解的反馈闭环**

现有对在线策略坍缩的解释大多停留在反向 KL 或优化动态层面，而本文指出 SDSD 额外存在两层相互叠加的采样偏差。在每道题上，学生策略先采样一组轨迹，再从验证正确的子集（或外部示范集）中均匀抽取示范作为教师上下文。当存在「常见正确解」与「新颖正确解」两条等价路线时，常见解不仅更容易被抽中充当示范，还更容易与其他轨迹共享结构与风格特征。

由于教师与学生同源并共享归纳偏置，条件化在常规示范上的教师会对风格相近的学生轨迹赋予更高似然、提供更强正反馈，而对同样正确但思路迥异的轨迹给予较弱甚至抑制性的梯度信号。随着迭代推进，与先前示范高度对齐的轨迹不断被放大，形成比标准 RL 更强烈的「富者愈富（likely-get-likelier）」自强化闭环。

**2. 基于期望 PCMI 的最优策略锐化理论：从理论上区分自蒸馏与标准 RL**

为证明多样性坍缩并非仅源于优化噪声，本文在带基座 KL 正则的框架下推导了 SDSD-KL 的闭式最优策略。对于标准 KL 正则化 RL，其最优策略为 $\pi^{*}_{\mathrm{RL}}(y \mid x) \propto \pi_0(y \mid x)\exp\!\left(\frac{1}{\beta_{\mathrm{RL}}} R(y \mid x)\right)$，对任意两个奖励相同的正确轨迹，二者的概率比与基座策略完全一致。而对于以固定基座模型为教师、在示范分布 $p_{\mathrm{corr}}(\cdot \mid x)$ 上取期望的 SDSD-KL 目标，其最优策略为：

$$\pi^{*}_{\mathrm{SD\text{-}KL}}(y \mid x) \propto \pi_0(y \mid x)\exp\!\left(\frac{1}{1+\beta}\,\mathbb{E}_{y^{\mathrm{corr}} \sim p_{\mathrm{corr}}(\cdot \mid x)}\big[i(y; y^{\mathrm{corr}} \mid x)\big]\right)$$

其中点态条件互信息（PCMI）定义为 $i(y; y^{\mathrm{corr}} \mid x) := \log \frac{\pi_0(y \mid x, y^{\mathrm{corr}})}{\pi_0(y \mid x)}$，刻画给定示范后教师对候选轨迹的偏好增量。由此可得关键推论：若两条正确轨迹在基座下满足 $\pi_0(y_1 \mid x) = k\,\pi_0(y_2 \mid x)$（$k \ge 1$），SDSD-KL 最优策略下的概率比变为：

$$\frac{\pi^{*}_{\mathrm{SD\text{-}KL}}(y_1 \mid x)}{\pi^{*}_{\mathrm{SD\text{-}KL}}(y_2 \mid x)} = k\,\exp\!\left(\frac{1}{1+\beta}\,\mathbb{E}_{y^{\mathrm{corr}} \sim p_{\mathrm{corr}}(\cdot \mid x)}\big[i(y_1; y^{\mathrm{corr}} \mid x) - i(y_2; y^{\mathrm{corr}} \mid x)\big]\right)$$

只要示范平均更支持原本概率更高的 $y_1$，指数项便大于 1，概率差距在理论最优点上就被进一步拉大。本文在附录 B.3 中进一步将推导推广到词元级目标：每一步下一词元分布同样受到词元级期望 PCMI 倾斜，且教师在中间步对未来后缀是「短视」的，序列层面的共性难以在局部词元对齐，导致锐化效应沿自回归生成过程逐词累积。

**3. 可控 Concept-Graph 与受控验证环境：将策略多样性与 OOD 泛化直接挂钩**

真实问答基准难以精确量化「解题思路是否真正不同」，因此本文设计了两套受控测试床。第一套是最小离散动作环境（$D=100$ 个动作均分为四段，第一段与第三段获得同等奖励，其余为零），用高斯核局部加权学生分布构造教师 $\pi_{\bar{\theta}}(y \mid y^{\mathrm{corr}}) \propto \pi_\theta(y)\cdot K(y, y^{\mathrm{corr}})$，直观检验无论 KL 系数 $\beta$ 取何值，SDSD 都会坍缩到单一高奖励峰，而 GRPO 在任意 $\beta > 0$ 下都能覆盖双峰。

第二套是面向 LLM 的 **Concept-Graph 路径搜索任务**：每张图呈星形结构，从中心 `start` 节点出发延伸出多条概念链（每条链由同一概念下的实例组成，如鸟类 `pigeon -> parrot -> sparrow` 或水果 `plum -> mango`），末端连接四个形状节点（其中两个同名节点为有效目标，另两个为干扰项）。训练图被刻意设计为存在难度偏差：通往目标的部分路径较短（11 节点，容易），另一部分较长（15 节点，较难）。测试时除同分布集外，还构造了两个分布外（OOD）评测集——**Larger Graphs**（所有路径固定长度为 20）和 **Harder Graphs**（路径长度为 11，但移除通往其中一个目标节点链上的一条边，迫使模型必须掌握多样路径才能求解）。此外，本文还用 `GRPO+diversity` 检查点生成不同多样性梯度的外部示范，验证即便示范来自外部且高度多样，SDSD 依然发生坍缩；并在科学问答上加入 $K=3$ 多教师集成基线检验集成能否缓解问题。

**4. 功能多样性与语义多样性评估指标：替代失灵的词元级熵**

为了准确捕捉对推理和泛化真正有意义的多样性，本文跳出单一的词元级熵，明确区分两种高层多样性：**功能多样性（functional diversity）** 指额外采样解决新问题的速率，直接体现在 `pass@k` 曲线随 $k$ 增长的斜率上；**语义多样性（semantic diversity）** 指多条轨迹在高层策略上的差异，在 Concept-Graph 中精确定义为每道题采样 64 条轨迹所覆盖的独立概念类别的平均数量。配合作为对照的 `GRPO+diversity` 基线（将组内其他 $N-1$ 条轨迹中使用不相交概念集合的比例作为多样性奖励），本文得以清晰分离「表面措辞随机性」与「实质策略覆盖度」。

### 损失函数 / 训练策略
实际训练采用 SDPO 风格的词元级反向 KL 自蒸馏目标。对问题 $x$ 采样一组 $N$ 条学生轨迹 $\mathcal{Y}(x)=\{y_1,\dots,y_N\}$，记正确子集为 $\mathrm{C}(x) \subseteq \mathcal{Y}(x)$，教师为学生参数的指数滑动平均 $\bar{\theta}$ 并施加梯度截断 $\mathrm{sg}[\cdot]$：

$$\mathcal{L}_{\mathrm{SD}}(\theta; x) = \frac{1}{N}\sum_{y \in \mathcal{Y}(x)}\mathbb{E}_{y^{\mathrm{corr}} \sim \mathrm{C}(x)}\left[\sum_{t=1}^{|y|}\mathrm{KL}\!\left(\pi_{\theta}(\cdot \mid x, y_{<t}) \,\middle\|\, \mathrm{sg}\!\left[\pi_{\bar{\theta}}(\cdot \mid x, y^{\mathrm{corr}}, y_{<t})\right]\right)\right]$$

- **Concept-Graph 训练配置**：基座模型为 Qwen3-1.7B，16k 训练图与 128 测试图，训练 1000 步，小批量 16 题、每题 $N=4$ 条轨迹、最大生成长度 8,192 tokens，所有方法均加参考模型 KL 正则；单卡运行（基于 `nano-aha-moment`），3 个随机种子。
- **Science QA（SciKnowEval）训练配置**：基座模型为 Qwen3-8B 与 Olmo-3-7B-Instruct，覆盖 Biology、Chemistry、Material、Physics 四个子任务；使用 AdamW 优化器，在 4 张 H200 GPU 上受 5 小时时间预算约束最多训练 30 个 epoch，每步 32 题（GRPO 小批量为 8）、每题 $N=8$ 条轨迹、采样温度 1.0，测试时每题采样 $N=16$ 条轨迹计算 `pass@1` 与 `pass@16`，均跑 3 个种子。SDSD（$K=3$）对每条学生轨迹收集最多 3 条不同正确示范并平均 3 个独立教师的蒸馏损失，因学生轨迹采样占主导耗时，每步仅增加 5.8% 的墙钟时间。

## 实验关键数据

### 主实验
下表汇总了 SciKnowEval 四个科学问答子任务上，各方法按平均准确率选取最佳检查点后的 `Pass@1` 与 `Pass@16` 表现（3 个随机种子的均值 $\pm$ 标准差，加粗为同模型同列最优）：

| 模型 / 方法 | Biology (P@1 / P@16) | Chemistry (P@1 / P@16) | Material (P@1 / P@16) | Physics (P@1 / P@16) | Average (P@1 / P@16) |
|---|---|---|---|---|---|
| **Qwen3-8B** — GRPO | $57.2_{\pm 3.9}$ / **$\mathbf{69.3_{\pm 2.9}}$** | $76.6_{\pm 3.6}$ / **$\mathbf{87.3_{\pm 1.7}}$** | **$\mathbf{79.3_{\pm 0.4}}$** / **$\mathbf{82.3_{\pm 0.7}}$** | $74.4_{\pm 2.9}$ / **$\mathbf{95.6_{\pm 0.5}}$** | $71.9_{\pm 2.0}$ / **$\mathbf{83.6_{\pm 1.1}}$** |
| **Qwen3-8B** — SDSD ($K=1$) | $57.5_{\pm 1.2}$ / $60.3_{\pm 3.2}$ | **$\mathbf{78.8_{\pm 0.9}}$** / $86.5_{\pm 0.1}$ | $78.1_{\pm 2.3}$ / $80.1_{\pm 2.6}$ | **$\mathbf{76.6_{\pm 2.6}}$** / $88.1_{\pm 2.7}$ | $72.7_{\pm 1.1}$ / $78.7_{\pm 1.2}$ |
| **Qwen3-8B** — SDSD ($K=3$) | **$\mathbf{61.8_{\pm 1.5}}$** / $64.8_{\pm 1.0}$ | $78.5_{\pm 0.4}$ / $83.9_{\pm 1.1}$ | $77.7_{\pm 1.0}$ / $80.1_{\pm 0.6}$ | $75.8_{\pm 2.8}$ / $85.4_{\pm 3.3}$ | **$\mathbf{73.4_{\pm 0.8}}$** / $78.5_{\pm 0.6}$ |
| **Olmo-3-7B-Instruct** — GRPO | $50.2_{\pm 3.2}$ / **$\mathbf{80.9_{\pm 5.8}}$** | $59.8_{\pm 5.7}$ / **$\mathbf{85.2_{\pm 2.6}}$** | $74.9_{\pm 0.6}$ / $79.6_{\pm 1.0}$ | $63.1_{\pm 1.3}$ / **$\mathbf{90.5_{\pm 1.4}}$** | $62.0_{\pm 2.4}$ / **$\mathbf{84.0_{\pm 1.4}}$** |
| **Olmo-3-7B-Instruct** — SDSD ($K=1$) | **$\mathbf{53.4_{\pm 1.4}}$** / $56.4_{\pm 2.4}$ | $79.5_{\pm 0.5}$ / $83.2_{\pm 0.8}$ | $76.6_{\pm 1.3}$ / $84.1_{\pm 1.4}$ | $67.1_{\pm 2.7}$ / $78.3_{\pm 1.5}$ | **$\mathbf{69.1_{\pm 0.9}}$** / $75.5_{\pm 0.9}$ |
| **Olmo-3-7B-Instruct** — SDSD ($K=3$) | $53.2_{\pm 3.3}$ / $56.4_{\pm 3.3}$ | **$\mathbf{80.8_{\pm 1.1}}$** / $84.3_{\pm 0.3}$ | **$\mathbf{78.6_{\pm 1.2}}$** / **$\mathbf{85.1_{\pm 1.7}}$** | **$\mathbf{67.4_{\pm 1.8}}$** / $79.5_{\pm 2.7}$ | $68.7_{\pm 2.7}$ / $75.3_{\pm 2.6}$ |

### 消融实验
下表汇总了本文围绕 KL 正则、多教师集成、外部多样示范及多样性代理指标开展的关键诊断与对照实验：

| 实验配置 / 变量 | 核心观测指标 | 关键结果与说明 |
|---|---|---|
| 最小双峰离散环境（变化 KL 系数 $\beta$） | 双峰覆盖情况 | GRPO 在任意 $\beta > 0$ 下均覆盖两个等值奖励区域；SDSD 在所有 $\beta$ 下均坍缩到基座略占优的单一模态 |
| Concept-Graph（ID / Larger / Harder） | `pass@k` 斜率与独立概念数 | SDSD 在 ID 与 Larger Graphs 上 `pass@1` 领先或持平，但 `pass@k` 曲线平坦、语义多样性最低，且在 Harder Graphs 上基本无法求解 |
| Concept-Graph：GRPO vs GRPO+diversity | 语义多样性与 Harder Graphs | GRPO+diversity 显著提升语义多样性并改善 Harder Graphs 表现，但两者词元级熵几乎无法区分 |
| Concept-Graph：外部多样示范 SDSD | ID `pass@8`、Harder `pass@8` 与语义多样性 | 即便外部示范来自不同多样性梯度的 GRPO+diversity 检查点，学生模型仍呈现高 ID 准确率、低语义多样性与低 Harder Graphs 性能 |
| Science QA：多教师集成 SDSD ($K=3$ vs $K=1$) | 平均 `Pass@1` / `Pass@16` 与训练耗时 | 仅增 5.8% 步耗时；Qwen3-8B 上 P@1 提至 73.4（+0.7），但 P@16 仍为 78.5（落后 GRPO 5.1 个百分点）；Olmo 上 P@16 为 75.3（落后 GRPO 8.7 个百分点） |
| 词元级熵诊断（Concept-Graph vs Science QA） | 词元级熵与功能/语义多样性相关性 | 在 Science QA 中 SDSD 的词元级熵反而高于 GRPO，但其 `Pass@16` 和功能多样性明显更低，证实词元熵不能充分刻画策略多样性 |

### 关键发现
- **高 `pass@1` 与低 `pass@16` 的系统性剪刀差**：在两个模型家族上，SDSD 的平均 `Pass@1` 均优于 GRPO（Qwen3-8B 上高 0.8–1.5 个百分点，Olmo-3-7B-Instruct 上高 6.7–7.1 个百分点），但平均 `Pass@16` 全面落后（Qwen3-8B 低 4.9–5.1 个百分点，Olmo 低 8.5–8.7 个百分点），且这一差距贯穿整个 5 小时训练过程。
- **提高示范多样性或增加教师数量无法根治坍缩**：无论是将示范替换为外部高多样性正确解，还是将单教师扩展为 $K=3$ 多教师集成，都未能恢复语义多样性或拉陡 `pass@k` 曲线，说明坍缩根植于期望 PCMI 倾斜本身，而非单次采样的偶然方差。
- **语义多样性直接决定 OOD 鲁棒性**：在 Concept-Graph 中，SDSD 依赖训练时较短的捷径路径，导致语义多样性垫底，在需要备选路径的 Harder Graphs 上彻底失灵；而显式奖励不同概念链的 `GRPO+diversity` 能有效维持策略覆盖。
- **词元级熵具有误导性**：词元级熵既无法分辨 Concept-Graph 中 GRPO 与 `GRPO+diversity` 的实质策略差异，又在 Science QA 中与 `pass@16` 呈现反向关系，表明评估后训练多样性必须引入功能与语义层面指标。

## 亮点与洞察
- **将自蒸馏目标改写为「期望 PCMI 倾斜」的理论视角**：把 SDSD-KL 与 KL 正则化 RL 放在同一变分最优框架下对比，一眼看清 RL 的有效奖励是任务奖励 $R(y|x)$ 而 SDSD 的有效奖励是期望 PCMI。这解释了为什么即便在理想最优点、即便加大对基座的 KL 正则，自蒸馏依然会锐化等价正确解之间的概率比。
- **将「多样性」从模糊直觉落到可测的 Concept-Graph 测试床**：通过星形概念链加上「长短路径偏差 + OOD 断边评测」的设计，把抽象的「解题思路多样性」精确定义为独立概念覆盖数，并与 OOD 成败建立了直接因果链。
- **对多教师集成与外部高多样性示范的反直觉证伪**：直觉上人们会认为「只要给教师换更多样、来自外部的示范，或者多抽几个教师平均」就能避免坍缩，但实验证明两者均无效，直指条件化教师与学生共享偏置的深层原因。
- **可迁移的评测规范**：任何依赖测试时扩展（test-time scaling）、best-of-N 或多路径探索的后训练方法，都不应只看 `pass@1` 与词元熵，而应常规报告 `pass@k` 斜率以及任务定制的高层语义多样性指标。

## 局限与展望
- **未覆盖富含交互反馈的特权信号**：作者明确指出，本文仅分析以「采样正确示范」为上下文的 SDSD 变体，未分析以代码运行报错、环境反馈或外部验证器为特权信号的自蒸馏场景——后者反馈直接针对当前学生轨迹生成，对齐方式与动态可能显著不同。
- **理论假设与实际实现存在简化**：闭式推导假设教师冻结在基座策略 $\pi_0$ 且示范来自固定分布 $p_{\mathrm{corr}}$，而实际训练使用学生参数的 EMA 教师及动态自生成示范，会叠加额外的自选择偏差（通常使坍缩比理论预测更剧烈）。
- **仅做诊断未给出自蒸馏侧的修复算法**：本文成功定位了 PCMI 锐化机制并证伪了简单集成/外部示范方案，但尚未提出如何在保留自蒸馏稠密词元监督效率的同时消除 PCMI 偏差的具体新算法。
- **改进思路**：可探索对 PCMI 项做去偏或截断（例如对高频/高似然示范做逆倾向加权）、采用解耦或异构教师以打破师生偏置共振，或结合 `pass@k` 感知目标与语义多样性正则化来平衡平均精度与覆盖率。

## 相关工作与启发
- **vs SDPO（Hübotter et al., 2026）与 OPSD（Zhao et al., 2026）**：前两篇工作确立了利用自生成或外部正确示范进行在线策略自蒸馏的高效范式并重点展示 `pass@1` 收益；本文则揭示其在 `pass@k` 覆盖率与 OOD 泛化上的隐性代价，并指出即便采用 OPSD 式外部示范仍难逃多样性坍缩。
- **vs RLSD（Yang et al., 2026）**：RLSD 指出小批量自蒸馏存在特权信息泄漏，提出仅用教师引导调节 RL 梯度幅值而保留验证奖励方向；本文从最优策略层面的 PCMI 锐化给出互补视角，解释了为何纯蒸馏方向本身会压制稀有正确解。
- **vs Pass@k 训练与多样性奖励 RL（Chen et al., 2025b; Li et al., 2025）**：这些工作面向标准 RLHF/RLVR 的熵坍缩问题，通过直接优化 `pass@k` 或聚类多样性奖励提升覆盖度；本文证明词元级熵不足以刻画策略多样性，为后续在自蒸馏中引入语义级多样性约束提供了评测基线。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 从期望 PCMI 倾斜视角揭示自蒸馏在最优策略层面的锐化机制，切入点敏锐且具有理论说服力。
- 实验充分度: ⭐⭐⭐⭐☆ 涵盖一维双峰、可控 Concept-Graph、外部多样示范、多教师集成及双模型 SciKnowEval，若能补充代码/数学等长思维链任务及修复方案会更完整。
- 写作质量: ⭐⭐⭐⭐⭐ 问题界定清晰、理论与实验呼应紧密、图表直观易读。
- 价值: ⭐⭐⭐⭐☆ 为火热的在线策略自蒸馏研究敲响了多样性坍缩警钟，提醒社区在测试时扩展时代必须同时审视 `pass@1` 与 `pass@k`。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Privileged Likelihood is not Automatically Value: Three Checks for Token Credit in On-Policy Self-Distillation](privileged_likelihood_is_not_automatically_value_three_checks_for_token_credit_i.md)
- [\[ICML 2026\] Making Expert Reasoning Learnable with Self-Distillation](../../ICML2026/reinforcement_learning/making_expert_reasoning_learnable_with_self-distillation.md)
- [\[NeurIPS 2025\] Dynamic Regret Reduces to Kernelized Static Regret](../../NeurIPS2025/reinforcement_learning/dynamic_regret_reduces_to_kernelized_static_regret.md)
- [\[ICLR 2027\] Fine-Tuning on Self-Generated and Reward-Weighted Data: Learning Dynamics, Convergence Rates, and Benefits of Off-Policyness](fine-tuning_on_self-generated_and_reward-weighted_data_learning_dynamics_converg.md)
- [\[ACL 2025\] Learning to Generate Structured Output with Schema Reinforcement Learning](../../ACL2025/reinforcement_learning/learning_to_generate_structured_output_with_schema_reinforcement_learning.md)

</div>

<!-- RELATED:END -->
