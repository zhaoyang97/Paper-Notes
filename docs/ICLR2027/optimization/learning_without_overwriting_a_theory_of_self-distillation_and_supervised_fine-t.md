---
title: >-
  [论文解读] Learning without Overwriting: A Theory of Self-Distillation and Supervised Fine-Tuning in Continual Reasoning
description: >-
  [ICLR 2027][优化/理论][在线自蒸馏] 本文将大语言模型的思维链（CoT）推理建模为有向无环图（DAG）上的马尔可夫搜索，从理论上证明在线自蒸馏（OPSD）借助提示诱导的稀疏梯度更新实现无遗忘持续学习，而监督微调（SFT）因沿完整示范路径做稠密更新会覆写旧路径导致灾难性遗忘，同时揭示预训练策略的多样性覆盖决定了模型从中间状态续推的成败。
tags:
  - "ICLR 2027"
  - "优化/理论"
  - "在线自蒸馏"
  - "监督微调"
  - "持续推理"
  - "灾难性遗忘"
  - "推理图理论"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/optimization/learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/optimization/learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Learning without Overwriting: A Theory of Self-Distillation and Supervised Fine-Tuning in Continual Reasoning

**会议**: ICLR 2027  
**arXiv**: [2610.05200](https://arxiv.org/abs/2610.05200)  
**OpenReview**: [https://openreview.net/forum?id=zQnQL2xLJ9](https://openreview.net/forum?id=zQnQL2xLJ9)  
**代码**: [https://github.com/yuukiizayoi/continual-reasoning-experiments](https://github.com/yuukiizayoi/continual-reasoning-experiments)  
**领域**: 优化/理论  
**关键词**: 在线自蒸馏, 监督微调, 持续推理, 灾难性遗忘, 推理图理论  
**网页版**: [https://papernotes.org/ICLR2027/optimization/learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t/](https://papernotes.org/ICLR2027/optimization/learning_without_overwriting_a_theory_of_self-distillation_and_supervised_fine-t/)  

## 一句话总结
本文将大语言模型的思维链（CoT）推理建模为有向无环图（DAG）上的马尔可夫搜索，从理论上证明在线自蒸馏（OPSD）借助提示诱导的稀疏梯度更新实现无遗忘持续学习，而监督微调（SFT）因沿完整示范路径做稠密更新会覆写旧路径导致灾难性遗忘，同时揭示预训练策略的多样性覆盖决定了模型从中间状态续推的成败。

## 研究背景与动机
后训练阶段通过监督微调（SFT）和强化学习（RL）显著提升了大语言模型的复杂推理能力，但二者在持续学习场景下表现出截然不同的遗忘特性。离策略 SFT 直接拟合固定的外部示范轨迹，在顺序学习新任务时容易覆写已有参数，引发严重的灾难性遗忘；相比之下，近期兴起的在线自蒸馏（On-Policy Self-Distillation, OPSD，代表方法如 SDFT、SDPO、OPCD）让学生模型自主采样轨迹，再由同一个模型在条件化于专家示范或反馈提示（hint）后充当教师提供 token 级监督，在实证上既能高效习得新推理能力，又能大幅缓解遗忘。

尽管经验结果亮眼，OPSD 在持续推理中的优化动力学及其对预训练策略的依赖仍缺乏严格的理论解释。已有的自蒸馏理论分析（如基于高斯混合模型或固定教师窗口的策略漂移界）往往直接假设教师分布已知，未能从「提示信息如何塑造教师分布、进而影响多步推理中的学生更新」这一核心机制出发，解释为什么同为正确轨迹的监督，OPSD 与 SFT 在新任务可学性与旧任务保持上会走向分叉，也未阐明预训练多样性不足会给自蒸馏带来何种隐蔽风险。

本文借用将思维链（CoT）抽象为聚类有向无环图上马尔可夫搜索的理论框架，把「简单簇内等价改写」与「困难簇间关键跃迁」剥离开来，在存在任务路径冲突的持续学习设定下统一对比 OPSD 与 SFT 的梯度更新结构。**核心 idea：通过引入平滑松弛提示构造贝叶斯自教师，证明 OPSD 的梯度更新天然稀疏地局限于提示关联的簇间边界节点，从而在习得新跃迁的同时保留簇内多样性与旧任务路径；而 SFT 对示范路径上所有源节点施加稠密更新，必然把与新任务冲突的旧路径概率压向零，且若预训练阶段在某关键入口覆盖不足，即便原起点准确率很高，OPSD 仍会在中间状态续推时失效。**

## 方法详解

### 整体框架
论文建立了一套「推理图建模 → 提示松弛与自教师构造 → 单任务与持续学习动力学证明 → 预训练覆盖度分析」的统一理论框架。具体而言，作者将 CoT 推理过程建模为聚类 DAG $G=(V,E)$ 上的马尔可夫状态转移，每个节点代表一步逻辑或数学推理状态，图划分为 $K$ 个簇 $C_1,\dots,C_K$。簇内边对应容易的等价变换，簇间边对应关键的跨概念推理跃迁；每个簇分为仅含簇内出边的内部节点 $\mathring{C}_k$ 和存在簇间出边的边界节点 $\partial C_k$。顺序学习的 $L$ 个任务各自拥有线性无关的输入向量 $x_\ell \in \{0,1\}^d$、固定起点与互不相交的目标终结簇 $\tilde{C}_\ell$，模型采用关于任务输入与边指示向量的 softmax 策略 $\pi_{\mathbf{W}}(\cdot\mid u,x)$。在此统一模型上，论文对比了使用同一均匀正确路径分布 $\gamma \sim \mathrm{Unif}(\mathcal{P}_\ell)$ 派生的两种微调范式：SFT 直接以整条路径做交叉熵监督，而 OPSD 仅抽取路径中的簇间跃迁作为提示 $c$，经贝叶斯规则构造自教师并以停梯度逆向 KL 散度更新学生参数。

### 关键设计

**1. 聚类 CoT 推理图与路径冲突设定：剥离关键跃迁与任务干扰源**

要解释持续学习中「学新忘旧」的根源，理论模型必须同时刻画多步推理的难度分层与任务间的参数竞争。作者将推理状态组织为无重边的聚类 DAG，规定所有簇间跃迁的目标都落入下一簇的内部节点，并提出核心结构假设（Assumption 1）：在同一边界节点上，每个任务至多有一条正确的簇间跃迁，且非正交任务共享相同的正确簇间跃迁，任务间的路径冲突因此主要发生在琐碎的簇内内部转移上。这一抽象呼应了大模型跨任务复用核心推理电路的实证现象，也清晰界定了后续比较的舞台。

在此基础上，作者用预训练多样性假设（Assumption 2）刻画后训练前的基座能力：从任意合法起点出发，预训练策略 $\mathbf{W}^{(0)}$ 到达无效边界的路由误差为极小量 $O(\epsilon_1)$，对每个有效边界的访问概率都有均匀下界 $\Omega(1/M)$（$M$ 为单簇最大有效边界数），同时每条困难的簇间边初始概率都很小但非零（$\Theta(\epsilon_2)$）。这意味着预训练模型已经掌握了基础的簇内改写能力，但尚未掌握跨簇关键跃迁；作者还在分层 DAG 上给出了有限参数矩阵 $\mathbf{W}^{(0)}$ 的显式构造（Proposition B.1），证明该设定是可实现的。

**2. 松弛提示与贝叶斯自教师：诱导严格稀疏的边界梯度更新**

如果直接要求提示 $c=\{(u_i,v_i)\}$ 强制轨迹经过所有指定簇间边，教师分布的支撑集将成为学生支撑集的真子集，导致逆向 KL 散度发散。为消除发散并保留自蒸馏的局部纠错特性，论文引入平滑参数 $\epsilon_{\mathrm{rel}}\in(0,1)$ 定义每条提示的似然因子 $\chi_{\mathbf{W}}(c_i\mid y_{0:T},x)$：当学生轨迹访问到边界节点 $u_i$ 且下一步走对 $v_i$ 时赋予权重 $1$，走错时赋予 $\epsilon_{\mathrm{rel}}$；若整条轨迹根本未访问 $u_i$，则赋予该节点在当前策略下的期望局部反馈 $Z_{\mathbf{W},i}(x)=\pi_{\mathbf{W}}(v_i\mid u_i,x)+\epsilon_{\mathrm{rel}}(1-\pi_{\mathbf{W}}(v_i\mid u_i,x))$。随后按贝叶斯规则将先验学生轨迹分布与提示似然相乘得到自教师分布：

$$\pi_{\mathbf{W}}(y_{0:T}\mid c,x)\propto \pi_{\mathbf{W}}(y_{0:T}\mid x)\cdot \chi_{\mathbf{W}}(c\mid y_{0:T},x)$$

这一设计的精妙之处在梯度推导（Lemma 4）中彻底显露：由于未访问节点的似然因子与后继选择无关，对停梯度逆向 KL 损失求导后，所有非提示节点以及未被当前轨迹访问的节点梯度精确为零，最终梯度只作用于「被轨迹访问且出现在提示中的边界节点 $u_i$」的出边参数。与 SFT 沿示范路径逐点更新所有源节点（包括大量簇内内部节点）形成鲜明对比，OPSD 的参数更新天然具有结构稀疏性，既能集中拉高困难簇间跃迁的概率，又完整保留了预训练建立的簇内转移多样性。

**3. 单任务可学性与持续学习遗忘界：定量刻画 OPSD 保持与 SFT 覆写**

在单任务场景下（Theorems 1–2），OPSD 与 SFT 均能以高概率学会目标任务，但收敛极限存在微妙权衡：SFT 监督了示范路径上的全部转移（含簇内边），能够纠正预训练的内部路由错误，使正确路径概率趋近于 $1$；OPSD 则因不修改簇内转移，其单任务成功率下界保留了 $1-O(KM\epsilon_1)-O(KM\xi_{\ell,n}^{(K)}(\delta))$ 中的预训练残余路由误差 $O(KM\epsilon_1)$，其中收敛项 $\xi_{\ell,n}^{(K)}$ 随提示强度（$\epsilon_{\mathrm{rel}}$ 减小）单调改善。

一旦进入多任务顺序学习（Theorems 3–4），两者的命运便彻底分化。对于 OPSD，因为更新被严格限制在提示关联的簇间边界节点，后续任务不会破坏此前任务依赖的簇内路由与已学簇间跃迁，Theorem 3 证明所有历史任务成功率下界保持不变，共享正确簇间边的转移概率甚至满足单调不减 $\pi_{\mathbf{W}_{\mathrm{SD}}^{[L]}}(v\mid u,x_\ell)\ge \pi_{\mathbf{W}_{\mathrm{SD}}^{[\ell]}}(v\mid u,x_\ell)$。相反，对于 SFT，设旧任务正确路径中与新任务存在冲突的比例为 $\theta\in[0,1]$，且输入内积比 $\lambda=\langle x_{\mathrm{old}},x_{\mathrm{new}}\rangle/\|x_{\mathrm{new}}\|_2^2>0$，Theorem 4 给出旧任务成功概率 $\Pi(\mathbf{W}_{\mathrm{new}}^{(n)})$ 的上下界：

$$\Pi(\mathbf{W}_{\mathrm{new}}^{(0)})-\mathfrak{C}_{\mathrm{old}}(\theta)\le \Pi(\mathbf{W}_{\mathrm{new}}^{(n)})\le \mathfrak{C}_{\mathrm{old}}(1-\theta)+\widetilde{O}\!\left(\theta|\mathcal{P}_{\mathrm{old}}||\mathcal{P}_{\mathrm{new}}|^{\lambda}\left[\frac{1+B^{-1}\log(1/\delta)}{n^{\nu}}\right]^{\lambda}\right)$$

其中集中度轮廓 $\mathfrak{C}_{\mathrm{old}}(\phi)$ 表示旧任务最多占 $\phi$ 比例的正确路径所能承载的最大初始概率质量。随着新任务迭代步数 $n$ 增大，SFT 将所有冲突旧路径的概率压向零，旧任务最终只能保住无冲突路径上的残余质量 $\mathfrak{C}_{\mathrm{old}}(1-\theta)$；当持续学习多个后续任务时，冲突路径并集比例 $\theta_{\mathrm{total}}$ 累积上升，遗忘进一步加剧。

**4. 预训练覆盖度与中间状态续推失效：揭示在线自蒸馏的隐蔽盲区**

由于 OPSD 是完全在线（on-policy）的，只有学生轨迹实际访问到的边界节点才能触发有效提示梯度。作者在 Section 3.3 引入「稀有入口」假设（Assumption 3）：仅放松某一个正确边界节点 $u^*$ 的预训练覆盖下界，使其从原始起点被访问的概率仅为 $O(1/M')$（$M'\gg M$），且其出边是进入某个非终结下游簇 $C_k$ 的唯一入口。

Proposition 1 证明了一个极具警示意义的分离现象：只要训练步数 $n$ 处于常规收敛尺度但远小于稀有入口的未访问周期（$M'$ 足够大），以至少 $1-\delta$ 的概率整个训练过程都不会访问 $u^*$。此时模型从原始起点 $y_{\ell,0}$ 评估能达到 $1-O(KM\epsilon_1)$ 的「误导性高准确率」，但一旦在推理阶段要求模型从下游簇 $C_k$ 的任意合法中间状态 $s\in\mathcal{S}_{\ell,k}$ 续推，其成功率会暴跌至 $O(M\epsilon_2)$。这表明原始起点准确率无法检测出由预训练多样性不足导致的下游覆盖盲区，预训练阶段的广泛状态覆盖对中间态推理鲁棒性不可或缺。

### 损失函数 / 训练策略
在理论设定中，OPSD 与 SFT 均采用固定批大小 $B$ 的随机梯度下降（SGD）与多项式衰减步长 $\eta_j=\Theta(j^{-\nu})$（$\nu\in[0,1/2)$）。OPSD 最小化学生轨迹每一步上学生分布与停梯度贝叶斯自教师分布之间的逆向 KL 散度；SFT 最小化固定正确示范路径上的标准交叉熵损失。

在面向真实大语言模型（Qwen3-1.7B）的验证实验（B）中，为在保持局部纠错的同时稳定训练，作者引入指数移动平均（EMA）教师（更新率 $0.05$）并对提示节点施加 KL 受限（上限 $0.1$ nats）的指数重加权目标 $q_\beta$，仅在学生偏离最短可达目标路径的错误分支处触发提示，同时通过局部化权重系数 $\lambda\in\{1,0.1,0.01,0\}$ 控制未提示访问节点上与 EMA 教师的一致性约束强度：$\lambda=0$ 表示仅在提示节点施加直接损失，$\lambda=1$ 表示对所有访问节点等权计算逆向 KL。

## 实验关键数据

### 主实验
论文包含两组核心实验：**实验（A）**在满足理论假设的合成聚类分层 DAG（$K=13$ 个簇、$123$ 个节点、$214$ 条有向边、$L=4$ 个顺序任务、每任务 $10$ 条正确路径，批大小 $B=32$，每任务训练 $2\times 10^6$ 步，10 组随机种子）上定量验证 Theorems 1–4；**实验（B）**基于 MATH 数据集中的代数（Algebra）与计数概率（Probability）题目（每域 100 题，共 4,800 条 CoT 轨迹聚类构建 160 个内部状态与 966 条边的真实推理图），使用 Qwen3-1.7B 全参数微调（1.72B 参数，AdamW，学习率 $10^{-6}$，16 步更新，4 组种子）检验从已掌握的代数任务顺序适配到高干扰概率任务时的学习与保持表现。

下表为实验（A）在顺序学完全部 4 个任务后的最终正确生成概率对比（10 组种子均值及最小–最大范围）：

| 任务 | SFT 最终正确率 | SD 最终正确率 | 累积冲突率 $\theta_{\mathrm{total}}$ | 对比说明 |
|------|----------------|---------------|--------------------------------------|----------|
| Task 1 | $0.002799$ $[0.002701, 0.002955]$ | **$0.980386$** $[0.980386, 0.980386]$ | $1.0$ | SFT 几乎完全遗忘，SD 零遗忘 |
| Task 2 | $0.100312$ $[0.065468, 0.149365]$ | **$0.980386$** $[0.980386, 0.980386]$ | $0.9$ | SFT 仅剩约 10% 无冲突路径质量 |
| Task 3 | $0.304232$ $[0.263488, 0.334231]$ | **$0.980386$** $[0.980386, 0.980386]$ | $0.7$ | SFT 留存比例与 $1-\theta_{\mathrm{total}}=0.3$ 高度吻合 |
| Task 4 | **$0.999998$** $[0.999998, 0.999998]$ | $0.980386$ $[0.980386, 0.980386]$ | $0.0$ | SFT 单任务极限略高（无残余路由误差） |

### 消融实验
下表为实验（B）中 Qwen3-1.7B 从共享代数检查点 $\theta_A$（初始概率成功率 $50.51\%$，代数成功率 $94.86\%$）出发，针对 SD 未提示节点权重 $\lambda$ 的敏感性消融以及与 SFT 的对比（16 次更新后，4 组种子均值 $\pm$ 标准差，变化量为相对初始值的百分点 pp）：

| 配置 | 新任务 Probability (%) | 旧任务 Algebra (%) | 新任务增益 (pp) | 旧任务变化 (pp) | 说明 |
|------|------------------------|---------------------|------------------|------------------|------|
| SD ($\lambda=1$) | $54.68 \pm 1.44$ | $94.97 \pm 0.15$ | $+4.16$ | $+0.10$ | 强一致性约束，学得慢但完全无遗忘 |
| SD ($\lambda=0.1$) | $62.31 \pm 0.92$ | $95.33 \pm 0.16$ | $+11.80$ | $+0.47$ | 平衡新任务学习与旧能力保持 |
| SD ($\lambda=0.01$) | $71.82 \pm 2.12$ | **$95.71 \pm 0.13$** | $+21.30$ | **$+0.84$** | 旧任务轻微正向迁移，新任务显著超越 SFT |
| SD ($\lambda=0$) | **$75.69 \pm 2.17$** | $95.40 \pm 0.39$ | **$+25.18$** | $+0.54$ | 仅在提示访问处施加直接损失，新任务提升最大且不遗忘 |
| SFT | $64.73 \pm 0.30$ | $71.12 \pm 0.87$ | $+14.22$ | $-23.74$ | 严重覆写旧任务，代数成功率暴跌 23.74 pp |

### 关键发现
- **理论界高度贴合实际动力学**：在实验（A）中，SFT 在每个任务刚学完时准确率均超过 $0.999997$，但随后续任务推进，Task 1–3 的准确率精准跌落至与剩余无冲突路径比例 $1-\theta_{\mathrm{total}}$ 对应的集中度上界 $\mathfrak{C}_{\mathrm{old}}(1-\theta_{\mathrm{total}})$ 附近（如 $0.0028$、$0.1003$、$0.3042$ 分别对应 $0.0$、$0.1$、$0.3$）；而 SD 的 10 组种子在全部任务结束后均精确稳定在 $0.980386$（种子间极差小于 $1.2\times 10^{-8}$），且所有评估点均满足条件保持下界。
- **梯度局部化系数 $\lambda$ 直接放大新任务收益而不牺牲旧任务**：在 Qwen3-1.7B 上将未提示节点的一致性权重 $\lambda$ 从 $1$ 降至 $0$ 时，新任务概率成功率增益从 $+4.16$ pp 跃升至 $+25.18$ pp（远高于 SFT 的 $+14.22$ pp），同时旧任务代数成功率始终维持在 $94.97\%$–$95.71\%$（甚至略有正向提升），彻底打破了 SFT 上「学新必忘旧」的权衡。
- **未提示状态的分布漂移验证稀疏更新机制**：在全部 16 组 SD 运行中从未收到提示的 114 个共享内部状态上，SD 的平均 KL 漂移始终保持在极低水平，而 SFT 在这些未提示状态上产生了剧烈的分布偏移，直接印证了「提示驱动的局部稀疏更新是缓解遗忘核心机制」的理论判断。

## 亮点与洞察
- **将「提示如何诱导稀疏梯度」数学化**：本文没有像以往工作那样直接把教师分布当作黑盒外生给定，而是通过松弛似然 $\chi_{\mathbf{W}}$ 与期望局部反馈 $Z_{\mathbf{W},i}(x)$ 从第一性原理推导出贝叶斯自教师，严格证明未访问和非提示节点的梯度精确抵消为零。这一推导清晰连接了工程上「只给关键纠错提示」与优化动力学中「局部参数更新」之间的因果链。
- **用累积冲突率 $\theta_{\mathrm{total}}$ 与集中度轮廓 $\mathfrak{C}_{\mathrm{old}}$ 精确刻画 SFT 遗忘极限**：Theorem 4 不仅说明 SFT 会遗忘，还定量区分了「会被压向零的冲突路径」和「得以幸存的非冲突路径」，解释了为什么多任务顺序微调下的遗忘会随任务并集冲突非线性累积。
- **提出「原始起点高准确率 vs. 中间态续推失败」的诊断视角**：Proposition 1 揭示了在线自蒸馏的隐蔽风险——仅看端到端任务准确率会掩盖预训练覆盖不足造成的下游盲区。这一洞察可直接迁移到 RLVR 和自蒸馏的评测设计中，即在评估推理模型时应加入从中间推理步骤强制重启（intermediate restart）的鲁棒性测试，并在预训练或冷启动阶段显式维护路径多样性。

## 局限与展望
- **强结构假设限制了跨任务簇间冲突的刻画**：Assumption 1 假设非正交任务在共享边界节点上的正确簇间跃迁完全一致，将任务冲突完全限定在簇内内部转移上；而在真实开放域推理中，不同任务在关键概念跃迁层面也可能存在直接矛盾，如何在允许簇间冲突的图上扩展遗忘界仍是开放问题。
- **线性特征 softmax 策略与结果型提示的简化**：理论分析采用表格化/线性特征 softmax 策略，忽略了深度 Transformer 中跨状态参数共享与表征漂移带来的非局部耦合；同时提示仅对应整条轨迹的静态结果型簇间边（outcome-style hint），正如作者在未来工作中所指出的，将分析拓展到带反思机制的过程奖励（process reward）与上下文学习（ICL）能力如何通过预训练涌现是重要方向。
- **实验（B）仍依托离散化推理图而非自由文本生成**：虽然实验（B）使用了真实的 Qwen3-1.7B 参数与 MATH 题目，但动作空间被约束为聚类图上的单 token 选项选择，且尚未对 Proposition 1 的「中间态续推失效」进行实证验证，未来在自由自回归生成与多轮中间态评测上的检验将使结论更具说服力。

## 相关工作与启发
- **vs Kim et al. (2025)（亚稳态 CoT 推理图分析）**：他们首次将 CoT 建模为聚类图上的亚稳态马尔可夫过程，用于证明搜索、RL 与蒸馏跨越稀有簇间跃迁的优势；本文沿用了这一推理图抽象，但将其扩展到含路径冲突的多任务持续学习场景，重点剖析 OPSD 与 SFT 在梯度稀疏性与遗忘动力学上的本质差异。
- **vs Shenfeld et al. (2026a)（SDFT）与 Hübotter et al. (2026)（SDPO）**：这些实证工作分别提出利用专家示范或执行反馈构造在线自蒸馏教师，观察到显著低于 SFT 的遗忘率与更高的训练效率；本文为这些经验发现补齐了严格的优化与遗忘理论担保，并进一步指出了预训练覆盖度不足时的潜在失效边界。
- **vs Balasubramanian & Kasiviswanathan (2026) 与 Sang et al. (2026)（既有遗忘/蒸馏理论）**：前者在高斯混合模型中分析 SFT 的遗忘，后者在固定教师窗口内界定策略漂移，均直接假设教师分布给定；本文则显式从提示结构推导随学生演化的自教师分布，从而在多步 CoT 推理中建立了提示稀疏性与知识保持的直接理论联系。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次从提示诱导的贝叶斯自教师出发，在统一 CoT 推理图框架下严格分离并证明了 OPSD 稀疏保持与 SFT 稠密覆写的持续学习动力学，并给出预训练多样性的中间态续推理论。
- 实验充分度: ⭐⭐⭐⭐☆ 合成图实验与理论上下界严丝合缝，Qwen3-1.7B 真实推理图实验也有力支撑了局部化机制，但尚未对自由文本生成及 Proposition 1 的中间态续推失效做实证验证。
- 写作质量: ⭐⭐⭐⭐☆ 理论脉络清晰、直观解释与数学推导衔接自然，附录细节与代码复现完备，仅正文中偶有笔误（如 `uniforum`、`Experimetal`）。
- 价值: ⭐⭐⭐⭐⭐ 为当前火热的在线自蒸馏（SDFT/OPSD/SDPO）为何「学新不遗忘」以及预训练多样性为何关键提供了极具启发性的理论基石与评测思路。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2026\] Utility-Diversity Aware Online Batch Selection for LLM Supervised Fine-tuning](../../ICML2026/optimization/utility-diversity_aware_online_batch_selection_for_llm_supervised_fine-tuning.md)
- [\[ICLR 2027\] Multi-Objective Generative Optimization via Expected Hypervolume Fine-Tuning](multi-objective_generative_optimization_via_expected_hypervolume_fine-tuning.md)
- [\[ICCV 2025\] Federated Continual Instruction Tuning](../../ICCV2025/optimization/federated_continual_instruction_tuning.md)
- [\[ICML 2026\] Towards Understanding Continual Factual Knowledge Acquisition of Language Models: From Theory to Algorithm](../../ICML2026/optimization/towards_understanding_continual_factual_knowledge_acquisition_of_language_models.md)
- [\[ICML 2026\] Learning a Zeroth-Order Optimizer for Fine-Tuning LLMs](../../ICML2026/optimization/learning_a_zeroth-order_optimizer_for_fine-tuning_llms.md)

</div>

<!-- RELATED:END -->
