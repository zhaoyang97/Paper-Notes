---
title: >-
  [论文解读] Beyond Augmented-Action Surrogates for Multi-Expert Learning-to-Defer
description: >-
  [NeurIPS 2026][学习理论][learning-to-defer] 针对多专家延迟决策（Multi-Expert L2D）在增广动作空间中面临的目标畸变、梯度放大与专家饥饿等优化病态，本文跳出增广动作框架提出解耦代理损失（Decoupled Surrogate），分别用 Softmax 建模类别后验与独立 Sigmoid 建模各专家效用，实现坐标级解耦更新并建立了与专家数量无关的超额风险一致性界。
tags:
  - "NeurIPS 2026"
  - "学习理论"
  - "learning-to-defer"
  - "multi-expert routing"
  - "surrogate loss"
  - "optimization geometry"
  - "consistency bound"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/learning_theory/beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/learning_theory/beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Beyond Augmented-Action Surrogates for Multi-Expert Learning-to-Defer

**会议**: NeurIPS 2026  
**arXiv**: [2604.09414](https://arxiv.org/abs/2604.09414)  
**领域**: 学习理论  
**关键词**: learning-to-defer, multi-expert routing, surrogate loss, optimization geometry, consistency bound  
**网页版**: [https://papernotes.org/NeurIPS2026/learning_theory/beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer/](https://papernotes.org/NeurIPS2026/learning_theory/beyond_augmented_action_surrogates_for_multi_expert_learning_to_defer/)  

## 一句话总结
针对多专家延迟决策（Multi-Expert L2D）在增广动作空间中面临的目标畸变、梯度放大与专家饥饿等优化病态，本文跳出增广动作框架提出解耦代理损失（Decoupled Surrogate），分别用 Softmax 建模类别后验与独立 Sigmoid 建模各专家效用，实现坐标级解耦更新并建立了与专家数量无关的超额风险一致性界。

## 研究背景与动机
学习延迟决策（Learning-to-Defer, L2D）致力于在分类器与外部专家之间建立动态路由机制，使模型对每个输入样本自主决策是独立预测还是转交给某位可用专家处理。在多专家设定下，贝叶斯最优准则具备极为直观的二元判定结构：它直接权衡属于单纯形 $\Delta^K$ 的类别后验 $\eta_k(x) = \Pr(Y=k \mid X=x)$ 与落于 $[0,1]^J$ 且互无归一化约束的独立专家效用 $\alpha_j(x) = \Pr(M_j=Y \mid X=x)$，当最大类别后验高于最大专家效用时自主预测，否则转交最优专家。然而，主流多专家代理损失均沿袭了增广动作空间（Augmented-Action）范式，将 $K$ 个类别动作与 $J$ 个延迟转交动作强行嵌入同一个 $(K+J)$ 维的共享动作几何中，通过共享得分向量同时推导分类与路由监督信号。

这一人为构建的共享动作几何引发了严重的统筹与优化失衡。现有文献虽已注意到增广 Softmax 会导致无界的延迟概率估计或在专家冗余时产生严重欠拟合，但后续补救方案大多仅在增广空间内做局部修补，往往顾此失彼：加性交叉熵（Additive CE）不仅在总体层面上将贝叶斯目标拉平压缩了 $1+\sum_j \alpha_j(x)$ 倍，更在样本级引入 $1+|\mathcal{J}(y,m)|$ 倍的梯度与曲率放大，过度牵引模型拟合高一致性容易样本；赢者通吃方案（PiCCE）虽控制了总梯度预算，却因斥力机制对非胜出的正确专家施加正梯度惩罚，产生致命的“饥饿效应”并扼杀小众专才；可接受集代理（Mao25）退化为集合级 MAE 损失而丧失专家内部效用排序；非对称 Softmax（A-SM）虽纠正了估计目标，但保留了随专家规模 $O(\sqrt{J})$ 增长的类别-专家梯度泄漏；单对多框架（OvA）虽消除耦合，却把分类后验拆解为独立二分类而脱离概率单纯形。

这一系列病态的根源在于将两类本质不同的统计对象强行揉合入共享归一化空间中。本文的切入角度是打破增广动作几何的思维定势，在损失设计与参数架构上彻底将类别后验估计与各专家效用评估回归其本真概率空间。**核心 idea：彻底摒弃增广动作空间，提出解耦代理损失（Decoupled Surrogate），由独立的 Softmax 分类头建模类别后验 $\Delta^K$ 与 $J$ 个独立 Sigmoid 头建模专家效用 $[0,1]^J$，实现完全解耦的坐标级梯度更新与零类别-专家 Hessian 交叉项，并建立常数在每专家权重固定时不随专家池规模增长的紧致一致性界。**

## 方法详解

### 整体框架
解耦代理损失（Decoupled Surrogate）从输入表征出发，分立两条独立估计通路：分类器头部输出 $K$ 维 logits 向量 $w(x) \in \mathbb{R}^K$，通过标准 Softmax 映射为概率单纯形上的类别后验估计 $p(x) \in \Delta^K$；专家路由头部输出 $J$ 维 logits 向量 $s(x) \in \mathbb{R}^J$，由各维独立的 Logistic Sigmoid 映射为专家正确率效用估计 $u_j(x) = \sigma(s_j(x)) \in (0,1)$。在训练阶段，分类头仅接收真实类别标签 $y$ 的标准多类对数交叉熵监督，各专家头则以指示变量 $t_j = \mathbf{1}\{m_j=y\}$ 独立接收二元伯努利对数损失监督，按统一的归一化权重 $\lambda / J$ 平衡专家侧与分类侧学习速率。在推理阶段，直接在原生概率空间执行即插即用（plug-in）的贝叶斯比较，若 $\max_{k} p_k(x) \ge \max_{j} u_j(x)$ 则输出最优类别，否则路由给效用预估最高的专家。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入样本 x 与专家预测 M"] --> B["原生双头概率解耦建模<br/>Softmax 类别后验与独立 Sigmoid 专家效用"]
    B --> C["坐标级分立监督与无耦合曲率控制<br/>多类对数损失与独立伯努利对数损失"]
    C --> D["即插即用概率比较推理<br/>原生置信度最大值比较与确定性路由"]
    D --> E["决策输出：自主预测或转交专家"]
```

### 关键设计

**1. 原生双头概率解耦建模：消除动作空间强行耦合与目标畸变**
传统增广动作范式强迫 $K$ 个类别与 $J$ 个专家在同一个单纯形 $\Delta^{K+J}$ 内竞争概率质量，导致加性交叉熵在总体水平将贝叶斯目标除以 $1+U(x)$（其中 $U(x)=\sum_{j=1}^J \alpha_j(x)$），当冗余专家增加时将所有概率压向零。解耦代理将两类决策量置于其原生尺度上进行参数化：
$$p_k(x) = \frac{\exp(w_k(x))}{\sum_{\ell=1}^K \exp(w_\ell(x))}, \qquad u_j(x) = \sigma(s_j(x)) = \frac{1}{1 + \exp(-s_j(x))}$$
类别后验估计 $p(x)$ 天然保证为严格的单纯形分布 $\Delta^K$（避免了 OvA 将多分类拆为独立二分类导致的未校准超额问题）；专家效用估计 $u_j(x)$ 彼此独立落在 $(0,1)$ 区间内（克服了增广 Softmax 强制所有动作和为 1 导致的概率无界及相互挤压）。二者在条件极小值点严格精准恢复贝叶斯充分统计量 $p^\star(x) = \eta(x)$ 与 $u_j^\star(x) = \alpha_j(x)$，从数学根源上杜绝了目标畸变。

**2. 坐标级分立监督与无耦合曲率控制：根除梯度放大、专家饥饿与跨域泄漏**
增广损失在反向传播时会导致灾难性的相互干扰：加性 CE 产生 $1+|\mathcal{J}(y,m)|$ 倍的梯度与曲率放大；PiCCE 的赢者通吃对非胜出正确专家产生 $2 q_{K+k} > 0$ 的抑制梯度；A-SM 存在 $O(\sqrt{J})$ 的类别-专家二阶混合项。解耦代理定义的样本级损失为：
$$\Phi^{\mathrm{dec}}_\lambda(w, s; x, y, m) = -\log p_y(x) - \frac{\lambda}{J} \sum_{j=1}^J \Bigl( t_j \log u_j(x) + (1 - t_j) \log (1 - u_j(x)) \Bigr)$$
其中 $t_j = \mathbf{1}\{m_j=y\}$。该损失对分类参数与专家参数求导呈现完全坐标级的整洁结构：
$$\frac{\partial \Phi^{\mathrm{dec}}_\lambda}{\partial w_r} = p_r(x) - \mathbf{1}\{r=y\}, \qquad \frac{\partial \Phi^{\mathrm{dec}}_\lambda}{\partial s_j} = \frac{\lambda}{J} (u_j(x) - t_j)$$
分类梯度的计算完全独立于专家预测和专家数量，彻底切断了 A-SM 中的专家梯度泄漏；专家 $j$ 的梯度仅取决于其自身的效用估计误差 $u_j(x) - t_j$，即便其他多位专家同时正确，只要自身正确（$t_j=1$ 且 $u_j < 1$），梯度必为负值并驱动参数增加，从而彻底根除 PiCCE 的赢者通吃饥饿效应，同时完全消除加性 CE 的放大系数。二阶 Hessian 呈现严格的分块对角形态：
$$\nabla^2_{(w,s)} \Phi^{\mathrm{dec}}_\lambda = \begin{pmatrix} \mathrm{Diag}(p) - p p^\top & \mathbf{0} \\ \mathbf{0} & \frac{\lambda}{J} \mathrm{Diag}\bigl(u_j(1 - u_j)\bigr) \end{pmatrix}$$
混合交叉块恒等于零，分类侧谱范数恒定有界 $\lambda_{\max} \le 1/2$，专家侧对角线元素上界为 $\lambda / (4J)$。

**3. 即插即用概率比较推理：免阈值重标定的 Bayes 规则直接映射**
测试阶段无需进行启发式的分数变换或阈值后验调整，直接基于两头输出的原生校准概率执行即插即用判别：
$$r_{\mathrm{dec}}(x) \in \begin{cases} \{0\}, & \text{if } \max_{k \in [K]} p_k(x) \ge \max_{j \in [J]} u_j(x) \\ \argmax_{j \in [J]} u_j(x), & \text{otherwise} \end{cases}$$
分类器在 $r_{\mathrm{dec}}(x) = 0$ 时输出 $h_{\mathrm{dec}}(x) \in \argmax_{k \in [K]} p_k(x)$。由于两组概率均为贝叶斯后验的无偏估计，比较直接反映了误分类惩罚与转交成本的客观优劣。

### 损失函数 / 训练策略
损失函数由超参数 $\lambda > 0$ 调节两类任务的相对更新步长。理论分析表明，真正起决定性作用的是单专家有效权重 $\beta = \lambda / J$。当向系统接入更多专家时，只要保持 $\lambda/J$ 固定（即让总权重 $\lambda$ 随 $J$ 线性缩放），各专家的局部更新尺度与曲率性质便恒定不变。

论文证明了关于超额风险传递的紧致定量一致性界（Theorem 10）：对于任意数据分布 $\mathcal{D}$，解耦策略诱导的真实 L2D 超额风险 $\mathcal{E}_\perp(f_{p,u}) - \mathcal{E}_\perp^\star$ 受控于解耦代理超额风险 $\mathcal{E}_{\mathrm{dec}}(p,u) - \mathcal{E}_{\mathrm{dec}}^\star$：
$$\mathcal{E}_\perp(f_{p,u}) - \mathcal{E}_\perp^\star \le \max\left\{2\sqrt{2}, \sqrt{\frac{2J}{\lambda}}\right\} \sqrt{\mathcal{E}_{\mathrm{dec}}(p,u) - \mathcal{E}_{\mathrm{dec}}^\star}$$
只要满足单专家权重 $\lambda / J \ge 1/4$，校准常数即恒定达到最佳值 $2\sqrt{2}$，且完全不随专家池规模 $J$ 的扩大而增长。这在多专家 L2D 领域尚属首个与专家规模无关的常数上界。

## 实验关键数据

### 主实验
在 CIFAR-10 数据集上采用 ResNet-12 骨干网络，在不同规模的嵌套冗余合成专家池（$J \in \{8, 16, 32\}$）下进行端到端训练评估（4 次独立随机种子）。

| 方法 | 系统准确率 (J=8) ↑ | 系统准确率 (J=16) ↑ | 系统准确率 (J=32) ↑ | 分类器准确率 (J=8) ↑ | 分类器准确率 (J=16) ↑ | 分类器准确率 (J=32) ↑ |
|---|---|---|---|---|---|---|
| **Decoupled (本文)** | **.918±.001** | **.919±.003** | **.919±.002** | .909±.001 | .909±.002 | **.908±.003** |
| Standalone Classifier | .910±.002 | .911±.001 | .908±.002 | **.910±.002** | **.911±.001** | **.908±.002** |
| OvA | .901±.001 | .890±.002 | .880±.003 | .875±.001 | .859±.004 | .844±.003 |
| PiCCE | .858±.007 | .860±.011 | .859±.008 | .888±.008 | .895±.006 | .880±.014 |
| A-SM | .860±.002 | .827±.003 | .783±.006 | .831±.002 | .772±.003 | .680±.009 |
| Add. CE | .815±.002 | .790±.013 | .712±.015 | .902±.004 | .895±.003 | .872±.009 |
| Mao25 | .703±.000 | .703±.000 | .703±.000 | .105±.024 | .111±.010 | .105±.025 |

在 CIFAR-10H 真实人类标注者子集上微调固定特征提取器（55 次独立人群抽样）：

| 方法 | 系统准确率 (J=5) ↑ | 系统准确率 (J=10) ↑ | 系统准确率 (J=20) ↑ | 分类器准确率 (J=5) ↑ | 分类器准确率 (J=10) ↑ | 分类器准确率 (J=20) ↑ |
|---|---|---|---|---|---|---|
| **Decoupled (本文)** | **.960±.005** | **.958±.003** | **.961±.004** | **.892±.001** | **.892±.003** | .889±.001 |
| OvA | .959±.005 | .954±.008 | .956±.006 | .889±.001 | .799±.203 | **.890±.002** |
| A-SM | .959±.004 | .952±.007 | .949±.005 | .890±.002 | .747±.313 | .470±.435 |
| PiCCE | .954±.003 | .957±.004 | .953±.002 | .889±.001 | .890±.002 | .890±.001 |
| Add. CE | .953±.004 | .952±.004 | .951±.003 | .889±.002 | .888±.001 | .742±.331 |
| Mao25 | .950±.005 | .948±.003 | .948±.004 | .116±.133 | .077±.024 | .045±.014 |

### 消融与病态隔离实验
在四个合成测试集上精确隔离验证理论预测的优化病态：

| 测试场景与病态假说 | 考察指标 | Decoupled (本文) | 对应受困基线与实测表现 | 理论验证结论 |
|---|---|---|---|---|
| 嵌套冗余专家 ($J=24$)：加性放大 | 延迟遗憾值 (Regret) ↓ | **0.0002** | Add. CE: 0.348 (最优基准 PiCCE: 0.238) | 彻底消除 $1+\|\mathcal{J}\|$ 梯度放大诱导的严重欠拟合 |
| 小众专才场景：赢者通吃饥饿 | 共同正确样本专才选中率 ↑ | **0.994** | PiCCE: 0.000 | 证实 PiCCE 对非胜出正确专家施加正梯度排挤导致专才饥饿 |
| 共享可接受集合：集合质量坍缩 | 延迟遗憾值 (Regret) ↓ | **0.0008** | Mao25: 0.154 | 证实 MAE 形式的可接受集合损失无法分辨集合内部效用差异 |
| 类别-专家耦合度 ($J=1 \to 17$) | 混合 Hessian 谱范数 ↓ | **0.000 (恒定)** | A-SM: 0.12 增至 0.48 ($\approx 0.12\sqrt{J}$) | 证实 A-SM 存在 $O(\sqrt{J})$ 的梯度与曲率交叉泄漏 |

### 关键发现
- **对专家池规模扩张的鲁棒性**：在 CIFAR-10 上，随着冗余专家从 8 增加到 32，增广动作方法均发生明显退化，A-SM 分类器准确率从 83.1% 暴跌至 68.0%，Add. CE 系统准确率从 81.5% 跌至 71.2%；而 Decoupled 的系统准确率稳定保持在 91.9%，分类器精度保持在 90.8% 以上。
- **保护稀缺专才的能力**：在小众专家与宽领域通用专家并存时，PiCCE 的 argmax 机制造成竞争排挤与马太效应，导致稀缺专才选中概率完全为零；Decoupled 独立更新每一位正确专家，使专才选中率达到 99.4%。
- **真实表格专家路由中的提升**：在 Forest CoverType 数据集上，Decoupled 系统准确率达 0.934，分类器自身准确率达 0.941，超越了单机分类器（0.929），是全部参评 L2D 方法中唯一实现正向协同提升的方法。

## 亮点与洞察
- **跳出增广动作范式的一体化解耦思维**：过去五年 L2D 文献普遍受困于将类别与专家强行塞入统一动作空间的技术惯性，本文明确指出统计一致性不等于良态优化几何，通过分离架构优雅统一了最优目标与优良几何。
- **与专家数量无关的理论上界**：通过将总专家预算以 $\lambda/J$ 归一化分配，首次在多专家 L2D 领域建立了常数项与专家池规模 $J$ 无关的 $\mathcal{O}(1)$ 超额风险传递界（当 $\lambda/J \ge 1/4$ 时恒为 $2\sqrt{2}$）。
- **通用性与易用性**：无需复杂的不对称构造、赢者索引查找或可接受集合维护，两行标准损失相加即可部署，极具工程落地价值。

## 局限与展望
- **推断期专家可用性假设**：模型假设训练阶段见过的所有专家在推理阶段均完整可用，尚未建模专家缺失、动态到达或带成本约束的推断路由。
- **非平稳专家与信度校准**：实际人类专家的能力可能随疲劳度、领域漂移而发生非平稳变化，如何在解耦架构中融入在线不确定性估计与动态信任校准值得进一步探索。

## 相关工作与启发
- **vs Additive CE (Mozannar & Sontag, 2020)**：Add. CE 在增广 Softmax 内累加正类与正确专家损失，导致目标压缩 $1+U(x)$ 倍且样本梯度被放大 $1+|\mathcal{J}|$ 倍；本文将其解耦为两路独立损失，无任何放大与目标漂移。
- **vs PiCCE (Liu et al., 2026)**：PiCCE 试图通过每样本只选一名胜出专家遏制放大，但引入了赢者通吃正梯度排挤导致专才饥饿；本文赋予所有正确专家独立的正向更新，保留小众专才。
- **vs A-SM (Cao et al., 2024)**：A-SM 在非对称 Softmax 下虽纠正了估计目标，但保留了 $O(\sqrt{J})$ 的类别-专家梯度交叉泄漏；本文二阶混合 Hessian 严格为零。
- **vs OvA (Verma et al., 2022)**：OvA 虽实现了梯度解耦，但将分类任务强拆为 $K$ 个独立二分类导致输出脱离单纯形；本文完整保留了分类头的多项式 Softmax 分布特性。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 突破多专家 L2D 长期的增广动作空间范式，系统揭示了五大优化病态并提出双头解耦方案。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖针对四种病态的受控合成验证、CIFAR-10/10H 与 CoverType 真实专家基准，论据极为扎实。
- 写作质量: ⭐⭐⭐⭐⭐ 理论推导清晰严谨，从统计目标与局部几何双重视角层层剖析，脉络行云流水。
- 价值: ⭐⭐⭐⭐⭐ 为人机协同与多模型路由提供了坚实的理论基石与即插即用的轻量实用算法。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Pure Exploration Beyond Reward Feedback: The Role of Post-Action Context](pure_exploration_beyond_reward_feedback_the_role_of_post-action_context.md)
- [\[NeurIPS 2026\] The Pareto Frontier of Randomized Learning-Augmented Online Bidding](https://papernotes.org/NeurIPS2026/learning_theory/the_pareto_frontier_of_randomized_learning-augmented_online_bidding/)
- [\[NeurIPS 2026\] Beyond Pessimism: Offline Learning in KL-regularized Games](beyond_pessimism_offline_learning_in_kl_regularized_games.md)
- [\[NeurIPS 2026\] Augmented Lagrangian Predictive Coding](augmented_lagrangian_predictive_coding.md)
- [\[ICLR 2026\] Why Ask One When You Can Ask k? Learning-to-Defer to the Top-k Experts](../../ICLR2026/learning_theory/why_ask_one_when_you_can_ask_k_learning-to-defer_to_the_top-k_experts.md)

</div>

<!-- RELATED:END -->
