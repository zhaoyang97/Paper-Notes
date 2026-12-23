---
title: >-
  [论文解读] Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?
description: >-
  [ICLR 2027][模型压缩][在线策略蒸馏] 本文证明大语言模型在线策略蒸馏（OPD）并不需要精确的逆向 KL 散度幅度，仅保留极少数高分歧 token 朝向教师的二值更新方向即可复现甚至超越标准 OPD，并据此提出共识多教师在线蒸馏（C-MOPD），在数学与代码多领域融合上全面优于传统 MOPD。
tags:
  - "ICLR 2027"
  - "模型压缩"
  - "在线策略蒸馏"
  - "KL 散度"
  - "二值方向奖励"
  - "高分歧词元"
  - "多教师蒸馏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/model_compression/do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/model_compression/do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?

**会议**: ICLR 2027  
**arXiv**: [2609.33791](https://arxiv.org/abs/2609.33791)  
**OpenReview**: [https://openreview.net/forum?id=kK5dgC2n6K](https://openreview.net/forum?id=kK5dgC2n6K)  
**领域**: 模型压缩  
**关键词**: 在线策略蒸馏, KL 散度, 二值方向奖励, 高分歧词元, 多教师蒸馏  
**网页版**: [https://papernotes.org/ICLR2027/model_compression/do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod/](https://papernotes.org/ICLR2027/model_compression/do_we_really_need_kl_divergence_for_on-policy_distillation_of_large_language_mod/)  

## 一句话总结
本文证明大语言模型在线策略蒸馏（OPD）并不需要精确的逆向 KL 散度幅度，仅保留极少数高分歧 token 朝向教师的二值更新方向即可复现甚至超越标准 OPD，并据此提出共识多教师在线蒸馏（C-MOPD），在数学与代码多领域融合上全面优于传统 MOPD。

## 研究背景与动机
自 Hinton 等人提出知识蒸馏以来，KL 散度几乎一直被视为蒸馏目标的默认选择，因为软目标分布蕴含了教师模型的“暗知识”。近年来，在线策略蒸馏（On-Policy Distillation, OPD）逐渐成为大语言模型后训练的重要范式：学生模型在自己采样的轨迹上最小化与教师模型之间的逆向 KL 散度（reverse KL），既保持了在线策略特性，又能获得稠密的 token 级监督。由此衍生的多教师在线策略蒸馏（MOPD）则按样本领域把每条轨迹路由给对应的单一领域教师，试图让一个学生逐步融合多个专精教师的能力。

然而，学术界长期默认逆向 KL 提供的精确对数概率比幅度（$\log(\pi_T / \pi_\theta)$）是 OPD 奏效的前提，却很少检验蒸馏真正依赖的究竟是分布匹配幅度，还是更粗糙的信号。另一方面，在多教师场景下，标准 MOPD 的单教师路由存在明显隐患：当学生在数学样本上只按数学教师更新时，可能会破坏代码教师所对应的能力分布，造成跨领域退化；但如果简单要求所有教师在每个 token 上严格一致才更新，冲突比例又会随着训练迅速飙升，导致绝大多数 token 无法获得梯度。

本文从“去掉 KL 幅度会发生什么”这一最直接的问题切入，将每个 token 的逆向 KL 奖励简化为只看正负号的二值方向奖励，并进一步按师生分歧大小拆分 token 集合，定位真正驱动蒸馏的关键子集。**核心 idea：在线策略蒸馏依赖的不是精确的 KL 分布匹配，而是极少数高分歧 token 朝向教师的更新方向；由于占绝大多数的低分歧 token 容忍逆向更新，多教师蒸馏可以在全教师共识的基础上，对轻度冲突 token 安全回退到领域教师方向。**

## 方法详解

### 整体框架
本文的工作由两条递进的机制发现与一个多教师算法构成：首先提出 **BinaryOPD**，用仅保留更新方向的 $\pm 1$ 二值奖励替代逆向 KL 散度，并从 OPD 状态空间高度冗余的闭环反馈视角解释其为何有效；接着通过阈值划分实验证明，只有占比不足 2% 的高分歧 token 决定训练成败，而超过 90% 的低分歧 token 即使方向相反也不致崩溃；最后将这两条结论直接落地为 **C-MOPD**，让每个 token 同时接受所有教师的约束，在全教师一致时共同拉近、在冲突时依据非领域教师的分歧阈值决定回退领域教师还是置零。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["学生模型采样轨迹 o"] --> B["所有教师计算 token 概率与对数比"]
    B --> C{"全体教师方向是否一致？"}
    C -->|一致：全大于或全小于学生| D["二值方向奖励<br/>全体教师同向 ±1"]
    C -->|存在冲突| E{"高分歧检测<br/>非领域教师冲突是否轻度？"}
    E -->|轻度冲突：满足阈值 ε| F["共识多教师回退<br/>采纳领域教师方向 ±1"]
    E -->|严重冲突：超出阈值 ε| G["屏蔽更新<br/>赋予奖励 0"]
    D --> H["策略梯度更新学生参数"]
    F --> H
    G --> H
```

### 关键设计

**1. 二值方向奖励（BinaryOPD）：去掉 KL 幅度、仅保留朝向教师的更新方向**

标准 OPD 在学生自采样轨迹上的梯度等价于给每个 token 赋予对数概率比奖励 $\log(\pi_T(o_t \mid q, o_{<t}) / \pi_\theta(o_t \mid q, o_{<t}))$。BinaryOPD 彻底丢弃了其中的幅度信息，只比较当前位置教师概率与学生概率的大小关系：只要教师更偏好该 token 就给 $+1$，学生更偏好就给 $-1$（两者完全相等在实践中几乎不会出现，实现中置 $0$）：

$$
r_t = \begin{cases}
+1, & \text{if } \pi_T(o_t \mid q, o_{<t}) > \pi_\theta(o_t \mid q, o_{<t}), \\
-1, & \text{if } \pi_T(o_t \mid q, o_{<t}) < \pi_\theta(o_t \mid q, o_{<t}).
\end{cases}
$$

之所以丢掉幅度仍能复现 OPD，作者从“重复反馈（repeated-feedback）”视角给出了机制解释与实证支撑。不同于离线蒸馏中每个状态只见一次、必须靠精确幅度决定迈多大步，OPD 训练中访问到的上下文状态在固定教师表征空间里高度冗余：在 30 个训练步收集的 61,440 个不同样本前缀状态中，跨 prompt 最近邻的平均余弦相似度高达 0.893，29.5% 的状态有相似度 $\ge 0.95$ 的跨题近邻，18.5% 甚至达到 $\ge 0.99$；仅第 1 步的 2,048 个状态就能覆盖后续 29 步中 24.9%（$\ge 0.95$）和 10.4%（$\ge 0.99$）的状态，且不同训练步间的平均余弦相似度矩阵始终平稳落在 $[0.138, 0.149]$。在如此高频的重复访问下，蒸馏变成了一个闭环控制过程：每次只需告诉学生概率该往上调还是往下调，一旦越过教师概率，下次重访同一表征区域时符号会自动翻转，迭代本身就完成了幅度校准。

**2. 高分歧 Token 临界机制：极少数高分歧 Token 决定蒸馏成败**

在确认幅度非必需后，论文进一步追问：是不是每个 token 的更新方向都同样重要？作者用对数概率比 $\ell_t = \log\frac{\pi_T(o_t \mid q, o_{<t})}{\pi_\theta(o_t \mid q, o_{<t})}$ 衡量师生分歧，并设阈值 $\epsilon > 0$（默认 $\epsilon = 0.8$）将全部 token 划分为三组：教师明显更偏好的高分歧组 A（$\ell_t > \epsilon$）、师生意见相近的低分歧组 B（$-\epsilon \le \ell_t \le \epsilon$，占全部 token 的 90% 以上），以及学生明显高估的高分歧组 C（$\ell_t < -\epsilon$）。

通过完全对称的正奖励（统一赋 $+1$）与负奖励（统一赋 $-1$）消融，论文揭示了一个极具反直觉的临界现象：在正奖励实验中，仅保留占比不到 1.5% 的组 A 并赋 $+1$，就能完整复现 OPD 的效果；把超过 90% 的组 B 也一起赋 $+1$（其中一部分 token 实际上被推离教师）依然能正常训练；但只要再把占比不到 5% 的组 C 加入并赋 $+1$，训练立即崩溃。负奖励实验呈现出精确的镜像规律（只留组 C 或组 C+B 均成功，加入组 A 立即失败）。此外，附录 B 还将 BinaryOPD 与可验证结果奖励（RLVR 风格的 verifier 信号）做彻底反相测试，发现在答对轨迹上只做负更新、答错轨迹上只做正更新的 Verifier-Conflicted 变体与标准 OPD 表现持平，说明只要高分歧 token 的更新方向指向教师，轨迹级对错验证信号本身对 OPD 影响甚微。

**3. 共识多教师在线蒸馏（C-MOPD）：全局共识叠加轻度冲突回退**

上述发现直接给出了解决多教师蒸馏跨领域退化的钥匙：既然低分歧 token 容忍背离教师的更新，那么在面对 $K$ 个领域教师 $\{\pi_{T_1}, \dots, \pi_{T_K}\}$ 时，就不必像 MOPD 那样把每条样本孤立地交给单个领域教师 $k^*$，而可以让每个 token 都同时接收全部教师的监督信号。记学生概率为 $p_s$，第 $k$ 个教师的概率为 $p_k$，对数比为 $\ell_k = \log(p_k / p_s)$，当前样本所属领域教师的方向为 $d = \operatorname{sign}(\ell_{k^*}) \in \{+1, -1\}$，C-MOPD 的逐 token 奖励定义为：

$$
r_t = \begin{cases}
+1, & \text{if } p_k > p_s \ \forall k, \\
-1, & \text{if } p_k < p_s \ \forall k, \\
+1, & \text{if teachers conflict, } d = +1,\text{ and } \ell_k > -\epsilon \ \forall k \neq k^*, \\
-1, & \text{if teachers conflict, } d = -1,\text{ and } \ell_k < \epsilon \ \forall k \neq k^*, \\
0, & \text{otherwise}.
\end{cases}
$$

该规则清晰地分出三种情形：当所有教师意见一致时，直接把学生同时拉向所有教师；当教师发生分歧、但其他非领域教师在反方向上的分歧幅度未超过安全阈值 $\epsilon$（默认取 0.8）时，安全采纳领域教师 $k^*$ 的方向，既吸收领域专长又避免伤及其他领域的关键高分歧 token；只有当采纳领域教师会严重违背某个非领域教师的高分歧意见时，才将该 token 奖励置零以屏蔽破坏性更新。

### 损失函数 / 训练策略
BinaryOPD 与 C-MOPD 均采用统一的策略梯度目标，直接在学生自采样轨迹上最大化带权对数似然：

$$
\max_{\theta}\ \mathbb{E}_{q,\, o \sim \pi_{\theta}(\cdot \mid q)} \left[ \sum_{t=1}^{|o|} r_t \log \pi_{\theta}(o_t \mid q, o_{<t}) \right].
$$

所有实验基于 Verl 框架实现，使用完全一致的优化超参数进行公平对比：学习率 $1\times 10^{-6}$，训练批大小 256，最大提示长度 1024，训练最大回复长度 8192，评估最大回复长度 16384；采样温度为 1.0，评估温度为 0.7、top-$p$ 为 0.95，所有基准指标均报告 8 次采样的平均分（Avg@8）。多教师训练数据由 25,276 道 DeepMath 数学题与 CodeContests（9,639）、TACO（9,579）、APPS（3,462）、Codeforces（2,596）代码题混合构成。

## 实验关键数据

### 主实验
表 1 对比了 BinaryOPD 与标准逆向 KL OPD 在 5 组数学师生对和 2 组代码师生对上的表现（均为 Avg@8，%）。数学平均分覆盖 AIME24、AIME25、AMC、MATH500、Minerva 与 OlympiadBench；代码平均分覆盖 LiveCodeBench v6、HumanEval 与 MBPP。

| 任务与师生对（Student ← Teacher） | 数据集 | Student | Teacher | OPD (Reverse KL) | BinaryOPD |
|---|---|---|---|---|---|
| **Math**: DeepSeek-Distill-Qwen-1.5B ← JustRL-1.5B | DAPO-Math-17k | 41.0 | 56.5 | 54.7 | **54.9** |
| **Math**: Qwen3-1.7B-Base ← Qwen3-4B-Base-RL | DAPO-Math-17k | 17.3 | 30.9 | 21.2 | **22.2** |
| **Math**: Llama-3.2-3B-Instruct ← GT-Llama3.2-3B-MATH | DeepMath | 11.3 | 18.8 | **18.2** | 17.9 |
| **Math**: Qwen3-4B-Non-Thinking ← Qwen3-4B-RL-Math | DeepMath | 42.0 | 66.0 | 64.1 | **65.1** |
| **Math**: Qwen3-30B-A3B-Non-Thinking ← Qwen3-30B-A3B-Instruct-2507 | DeepMath | 48.1 | 70.5 | 54.8 | **55.2** |
| **Code**: Qwen3-4B-Non-Thinking ← Qwen3-4B-RL-Code | Eurus | 51.5 | 60.9 | **55.4** | 55.2 |
| **Code**: DeepSeek-Distill-Qwen-1.5B ← Nemotron-Research-Reasoning-1.5B | Eurus | 41.6 | 51.9 | **51.0** | 50.6 |

表 2 展示了 C-MOPD 与 MOPD 在数学+代码双教师融合任务上的结果（学生为 Qwen3-4B-Non-Thinking，Avg@8，%）。

| 模型 / 方法 | AIME24 | AIME25 | AMC | MATH500 | Minerva | Olympiad | LCB v6 | HumanEval | MBPP |
|---|---|---|---|---|---|---|---|---|---|
| Student | 25.0 | 16.7 | 58.4 | 81.3 | 27.7 | 42.9 | 25.1 | 80.8 | 48.7 |
| Math Teacher | 61.2 | 56.3 | 88.0 | 93.2 | 36.7 | 60.5 | – | – | – |
| Code Teacher | – | – | – | – | – | – | 36.0 | 90.6 | 56.2 |
| MOPD | 60.0 | 52.5 | 86.4 | 92.9 | 34.3 | 58.8 | 27.9 | 85.9 | 53.5 |
| C-MOPD ($\epsilon=0.0$) | 59.8 | 52.8 | 86.2 | 92.8 | 34.6 | 58.9 | 28.2 | 85.7 | 53.8 |
| **C-MOPD ($\epsilon=0.8$)** | **61.3** | **53.9** | **88.0** | **93.0** | **35.5** | **60.4** | **32.9** | **87.8** | **54.3** |

### 消融实验
表 3 为 Qwen3-4B-Non-Thinking 数学蒸馏上的高分歧 token 正奖励消融（$\epsilon=0.8$，Avg@8，%），以及附录 B 的 Verifier 方向对齐对比。

| 配置 | AIME24 | AIME25 | AMC | MATH500 | Minerva | Olympiad | Avg | 说明 |
|---|---|---|---|---|---|---|---|---|
| OPD | 60.4 | 51.7 | 85.7 | 93.0 | 34.5 | 59.2 | 64.1 | 标准逆向 KL 基线 |
| BinaryOPD | 61.3 | 55.0 | 85.7 | 92.8 | 35.9 | 59.8 | 65.1 | 全部 token 二值方向奖励 |
| ALL+1(A) | 60.8 | 52.0 | 85.9 | 92.9 | 35.0 | 59.5 | 64.5 | 仅保留 <1.5% 高分歧正组即复现 OPD |
| ALL+1(A+B) | 60.5 | 51.5 | 86.0 | 92.7 | 34.8 | 59.0 | 64.3 | 纳入 >90% 低分歧组仍稳定收敛 |
| ALL+1(A+B+C) | 24.0 | 15.5 | 56.0 | 79.5 | 26.0 | 41.0 | 40.3 | 仅多加 <5% 反向高分歧组 C 即彻底崩溃 |
| Verifier-Aligned | 61.3 | 55.0 | 84.6 | 92.7 | 34.6 | 59.3 | 64.6 | 仅保留与轨迹对错一致的方向更新 |
| Verifier-Conflicted | 61.3 | 51.7 | 84.9 | 93.2 | 34.4 | 59.8 | 64.2 | 与轨迹对错完全反相，仍与 OPD 持平 |

### 关键发现
- **二值方向足以复现 OPD 的完整训练动力学**：在 7 组跨家族（Qwen3、Llama-3.2、DeepSeek-Distill）、跨规模（1.5B 到 30B-A3B MoE）师生对上，BinaryOPD 不仅最终成绩与逆向 KL OPD 持平甚至略高（如 Qwen3-4B 数学 65.1 vs 64.1，Qwen3-1.7B 数学 22.2 vs 21.2），而且训练准确率、熵、回复长度和梯度范数曲线几乎完全重合。
- **极少数高分歧 token 主导成败，绝大多数低分歧 token 高度容错**：仅对占比不到 1.5% 的组 A 施加 $+1$ 奖励即可拿到 64.5 的平均分（超过标准 OPD 的 64.1）；但将不到 5% 的组 C 推向反方向就会让成绩暴跌至 40.3（低于未训练学生 42.0）。对称的负奖励实验及 $\epsilon \in \{0.2, 0.5\}$、JustRL-1.5B 师生对上的结果均复现了同一规律。
- **轻度冲突容忍阈值 $\epsilon$ 是 C-MOPD 奏效的关键**：当 $\epsilon=0.0$ 时策略过于保守，随着训练推进，不同教师之间的轻度分歧不断增多，Zero Reward Ratio 单调攀升并超过 90%，导致性能只停留在 MOPD 水平；放宽到 $\epsilon=0.8$ 后，数学 6 项指标全面反超 MOPD（AIME24 达 61.3、AMC 达 88.0，基本追平纯数学教师），代码侧 LiveCodeBench v6 更从 27.9 跃升至 32.9（+5.0）。
- **轨迹级 Verifier 信号对 OPD 影响微弱**：在全部 4 组数学师生对与 1 组代码师生对上，与答案对错完全相反的 Verifier-Conflicted 均未掉点，在 DeepSeek-Distill-Qwen-1.5B 上反而取得最高平均分（55.1 vs Verifier-Aligned 54.4），在代码 LiveCodeBench v6 上也达到 29.1（高于 OPD 的 27.9）。

## 亮点与洞察
- **用极简反证动摇“KL 散度不可或缺”的默认假设**：直接把逆向 KL 替换成 $\pm 1$ 符号函数，在完全相同的超参数和 rollout 预算下复现了几乎一致的熵、长度与准确率轨迹，干净利落地剥离了“幅度”与“方向”的各自贡献。
- **从状态空间冗余与闭环反馈解释二值蒸馏的机理**：附录 A 对 61,440 个在线采样状态做了跨 prompt 最近邻几何分析，证明 OPD 轨迹反复落入相近的教师表征区域，从而让无幅度的符号反馈通过多次迭代自然收敛到教师分布附近，而不是只停留在经验观察。
- **从机理发现到多教师算法的无缝转化**：高分歧/低分歧分组实验直接催生了 C-MOPD 的 $\epsilon$ 容忍机制——既然非领域教师在低分歧 token 上不怕被轻微拉偏，就可以在“全员共识”与“硬屏蔽”之间切出高效更新区间，这种“高分歧保护 + 低分歧放行”的思路很容易迁移到多目标对齐或持续学习防遗忘中。

## 局限与展望
- **C-MOPD 仅验证了双教师场景与单一学生模型**：多教师实验只在 Qwen3-4B-Non-Thinking 上融合了数学与代码两个教师；当教师数量扩展到 5 个以上、或涵盖风格差异更大的通用对话/安全/长文本领域时，全教师一致比例与固定阈值 $\epsilon=0.8$ 的适用性仍待验证。
- **多教师前向计算开销增加**：标准 MOPD 每条样本只需查询 1 个路由教师，而 C-MOPD 需要让全部 $K$ 个教师对每个 token 计算概率，虽然论文未详细报告吞吐量与显存开销，但教师数增多时推理成本会线性上升。
- **缺少对高分歧 token 语义特征的深入统计分析与自适应阈值设计**：目前仅在附录 E 展示了单条样本的可视化，未系统剖析这 <2% 的关键 token 具体对应推理链中的哪类位置（如转折词、关键计算步或格式标记），且 $\epsilon$ 为人工固定常数，未来可结合分歧分布分位数或训练阶段做动态调整。

## 相关工作与启发
- **vs 标准逆向 KL OPD（Agarwal et al., 2024; Yang et al., 2025 等）**: 标准 OPD 将逐 token 对数概率比作为稠密奖励以匹配教师分布；本文证明幅度信息在高频重访的在线策略训练中是冗余的，仅靠二值方向（乃至 <1.5% 高分歧 token 的单边方向）即可达到同等或更优效果，大幅降低了蒸馏目标设计的复杂度。
- **vs 传统多教师在线蒸馏 MOPD（Ma et al., 2026; Blakeman et al., 2025 等）**: MOPD 按查询领域将样本路由给单一教师，容易在跨领域交替训练中发生能力互相侵蚀；C-MOPD 让每个 token 同时接受所有教师的方向校验，在全员共识与轻度冲突安全回退之间取得平衡，显著提升了数学与代码的联合表现，但代价是每步需查询全部教师。
- **vs OPD + RLVR 结合工作（Wang et al., 2026; Lin et al., 2026 等）**: 近期大量工作试图把轨迹级可验证奖励与 OPD 融合以兼顾稠密监督与最终正确率；本文附录 B 通过 Verifier-Conflicted 反相实验泼了一盆有价值的冷水，提示在强教师主导的 OPD 阶段，简单叠加或门控 verifier 信号可能并不如预期有效。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 对“OPD 必须依赖逆向 KL”提出直击本质的质疑，并给出 <2% 高分歧 token 临界性与状态冗余闭环反馈的清晰解释。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 7 组跨规模/跨家族数学与代码师生对、对称 token 消融、状态冗余几何分析、verifier 反相实验与多教师对比，但 C-MOPD 仅测试了双教师与单一学生规模。
- 写作质量: ⭐⭐⭐⭐⭐ 问题提出、实验剥离、机理解释到算法落地的逻辑链极为紧凑清晰，公式克制且论证直白有力。
- 价值: ⭐⭐⭐⭐⭐ 深刻刷新了对大模型在线蒸馏机制的理解，为多教师融合、低通信开销蒸馏与防遗忘后训练提供了直接可用的设计原则。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2027\] Do Vision Transformers Need All-to-All Attention? Global Communication Through Elastic Learned Cores](do_vision_transformers_need_all-to-all_attention_global_communication_through_el.md)
- [\[NeurIPS 2026\] KL for a KL: On-Policy Distillation with Control Variate Baseline](../../NeurIPS2026/model_compression/kl_for_a_kl_on_policy_distillation_with_control_variate_baseline.md)
- [\[ICLR 2027\] ReCal: Calibrating Structured Pruning for On-Policy Distillation Recovery](recal_calibrating_structured_pruning_for_on-policy_distillation_recovery.md)
- [\[ICLR 2027\] UP-MOPD: Update Projection in Multi-Teacher On-Policy Distillation](up-mopd_update_projection_in_multi-teacher_on-policy_distillation.md)
- [\[ICLR 2027\] From Gradients to Capabilities: Understanding Multi-Teacher On-Policy Distillation](from_gradients_to_capabilities_understanding_multi-teacher_on-policy_distillatio.md)

</div>

<!-- RELATED:END -->
