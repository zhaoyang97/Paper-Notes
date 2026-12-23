---
title: >-
  [论文解读] ISO: An RLVR-Native Optimization Stack
description: >-
  [ICLR 2027][强化学习][RLVR] 本文通过功能性干预证实了 RLVR 中的“谱继承”现象（基础模型奇异值谱可复用，新能力主要通过左右奇异基适配获得），据此提出面向 RLVR 的等谱优化技术栈 ISO，涵盖无需采样与训练的离线专家合并器 ISO-Merger 以及固定谱在线优化器 ISO-Optimizer，在数学推理、代码生成与多专家合并任务上全面超越基线，并在 Qwen3-4B-Base 上以 1.5 倍更少的更新步数和 34% 更短的训练时间追平 AdamW 最终精度、在 400 步时高出 2.2 个百分点。
tags:
  - "ICLR 2027"
  - "强化学习"
  - "RLVR"
  - "等谱优化"
  - "Stiefel 流形"
  - "模型合并"
  - "优化器设计"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2027/reinforcement_learning/iso_an_rlvr-native_optimization_stack/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2027/reinforcement_learning/iso_an_rlvr-native_optimization_stack/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# ISO: An RLVR-Native Optimization Stack

**会议**: ICLR 2027  
**arXiv**: [2607.19331](https://arxiv.org/abs/2607.19331)  
**OpenReview**: [https://openreview.net/forum?id=7TlYUWak6o](https://openreview.net/forum?id=7TlYUWak6o)  
**领域**: 强化学习  
**关键词**: RLVR, 等谱优化, Stiefel 流形, 模型合并, 优化器设计  
**网页版**: [https://papernotes.org/ICLR2027/reinforcement_learning/iso_an_rlvr-native_optimization_stack/](https://papernotes.org/ICLR2027/reinforcement_learning/iso_an_rlvr-native_optimization_stack/)  

## 一句话总结
本文通过功能性干预证实了 RLVR 中的“谱继承”现象（基础模型奇异值谱可复用，新能力主要通过左右奇异基适配获得），据此提出面向 RLVR 的等谱优化技术栈 ISO，涵盖无需采样与训练的离线专家合并器 ISO-Merger 以及固定谱在线优化器 ISO-Optimizer，在数学推理、代码生成与多专家合并任务上全面超越基线，并在 Qwen3-4B-Base 上以 1.5 倍更少的更新步数和 34% 更短的训练时间追平 AdamW 最终精度、在 400 步时高出 2.2 个百分点。

## 研究背景与动机
基于可验证奖励的强化学习（RLVR）已经成为提升大语言模型推理能力的核心扩展轴，但近年的进展主要集中在环境数据、策略目标函数与分布式系统上，将奖励反馈转化为权重空间更新的“优化层”却几乎原封不动地沿用了预训练时期的工具（如直接在欧氏权重空间运行的 AdamW 或 Muon）。预训练依赖稠密的 token 级监督，而 RLVR 是在已有强策略的基础上利用稀疏的结果级奖励做微调，两者的优化几何结构存在本质差异。已有研究观察到 RLVR 更新在欧氏空间中稀疏、偏离主方向且谱漂移极小，但始终缺少一个清晰的坐标系来区分 RLVR 到底“复用了什么”以及“改变了什么”。

作者首先对无约束 RLVR 轨迹做了精细的几何诊断与维度校准。虽然 RLVR 权重与基础模型的固定谱家族距离极小（例如在超过 3000 步的 DeepSeek-R1-Distill-Qwen-1.5B 推理 RLVR 终点上，池化相对谱残差仅 3%，而前置 SFT 阶段高达约 32%），但按矩阵维度归一化后的首阶变谱能量 $\kappa_{\mathrm{spec}}$ 在 RLVR 中仍为量级 1（1.02–1.35，接近各向同性参考值，而 SFT 高达 89–1364）。这意味着“谱变化小”本身不能直接等同于优化器主动抑制了谱变化，更关键的问题是功能性的：那点微小的谱变化究竟是不是获得新能力所必需的？通过两项互补干预（训练后将奇异值还原为基础谱仍保留绝大部分 RL 增益；训练中冻结基础谱仅优化奇异基可超越标准 AdamW，而冻结奇异基仅训奇异值几乎无效），再结合两阶段具身视觉-语言-动作 RL（空间推理 → 具身操作）的秩截断重构诊断（单侧或双侧固定入参子空间会留下 42%–87% 的未解释更新残差，而固定谱并允许双侧奇异基同时变化仅留 1.8% 残差），作者确立了“谱继承（Spectral Inheritance）”与双侧奇异基适配规律。

基于这一规律，本文的切入角度是将其直接提升为 RLVR 专属的归纳偏置：**核心 idea：继承基础模型的奇异值谱、在固定谱家族上显式优化左右奇异基（Inherit the spectrum, optimize the frames），并以此构建统一的等谱优化栈 ISO，同时打通离线无数据专家合并（ISO-Merger）与在线 RLVR 训练（ISO-Optimizer）。**

## 方法详解

### 整体框架
ISO 的核心是一个跨离线合并与在线训练共享的固定谱参数化：对每个二维权重矩阵 $W_0 = U_0 \Sigma_0 V_0^\top$（薄 SVD，$q=\min\{d_{\mathrm{out}}, d_{\mathrm{in}}\}$），将后训练权重约束在共享基础谱 $\Sigma_0$ 的固定谱家族 $\mathcal{F}(W_0) = \{U \Sigma_0 V^\top : U \in \mathrm{St}(d_{\mathrm{out}}, q),\, V \in \mathrm{St}(d_{\mathrm{in}}, q)\}$ 中。在线与离线两条路径均围绕 $(U, V)$ 坐标系展开：离线端 ISO-Merger 将多个同源 RL 专家的奇异基变化投影到基础锚点的 Stiefel 切空间，经尾模掩码、保留度感知加权与极分解回缩重构出融合权重；在线端 ISO-Optimizer 则将权重梯度通过链式法则映射为双侧奇异基梯度，直接套用 AdamW 或 Muon 等常规优化器更新 $(U, V)$ 并经极分解恢复列正交性。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400, 'subGraphTitleMargin': {'top': 8, 'bottom': 16}}}}%%
flowchart TD
    Base["基础权重 W0<br/>薄 SVD 分解为 U0 Σ0 V0⊤"] --> Param["固定谱双侧奇异基参数化<br/>冻结 Σ0，仅在 Stiefel 流形上更新 U 与 V"]

    subgraph Offline ["离线路径：ISO-Merger（无数据专家合并）"]
        direction TB
        Exp["同源 RL 专家 {Wi}"] --> Proj["符号对齐 + Stiefel 切空间投影<br/>与尾部奇异模掩码"]
        Proj --> Ret["保留度感知组合<br/>线性化代理 Gram 矩阵求权重 c*"]
        Ret --> RecOff["极分解回缩与固定谱重构<br/>W* = U* Σ0 V*⊤"]
    end

    subgraph Online ["在线路径：ISO-Optimizer（在线 RLVR 训练）"]
        direction TB
        Grad["RLVR 损失权重梯度 GW"] --> FacGrad["双侧奇异基梯度映射<br/>GU = GW V Σ0, GV = GW⊤ U Σ0"]
        FacGrad --> OptStep["通用优化器帧坐标更新<br/>AdamW / Muon 分别维护 U, V 状态"]
        OptStep --> RecOn["FP64 极分解回缩与权重重构<br/>W+ = U+ Σ0 (V+)⊤"]
    end

    Param -->|离线合并| Exp
    Param -->|在线训练| Grad
```

### 关键设计

**1. 固定谱双侧奇异基参数化：用几何约束分离可复用谱与可适配方向**

常规欧氏空间微调把所有参数视为无结构向量，允许更新自由改变奇异值分布，而前文诊断已经证明 RLVR 真正需要的是双侧奇异基的协同旋转而非重塑谱结构。ISO 因此对每个二维投影矩阵（在线训练覆盖注意力与 MLP 的 2D 权重，离线合并还包含词嵌入与输出层）做薄 SVD 初始化，将基础奇异值矩阵 $\Sigma_0$ 永久冻结，仅保留左奇异基 $U \in \mathrm{St}(d_{\mathrm{out}}, q)$ 与右奇异基 $V \in \mathrm{St}(d_{\mathrm{in}}, q)$ 作为可优化变量，按 $W(U,V) = U \Sigma_0 V^\top$ 重构权重。

作者在 Proposition 4.1 中证明，只要帧切向量满足 Stiefel 切空间条件（即 $U^\top \xi_U$ 与 $V^\top \xi_V$ 均为反对称矩阵），诱导出的权重一阶变化必然满足 $\operatorname{diag}(U^\top \dot{W} V) = 0$，在一阶上严格消除变谱分量；再配合精确列正交约束，重构矩阵在精确算术下严格落回 $\mathcal{F}(W_0)$。与仅限制单侧正交或低秩子空间的方法不同，双侧满秩帧参数化保留了全部 $q$ 个奇异模式，使模型在零谱漂移的前提下仍具备足够表达力来承载多阶段、跨目标的 RLVR 能力迁移。

**2. ISO-Merger：面向同源 RL 专家的固定谱切空间无数据合并**

多领域 RLVR 训练常采用“共享基座分训专家 + 在线蒸馏合并”的流程，但蒸馏成本高昂且依赖额外 rollout 数据；而传统无数据合并（如 Task Arithmetic、TIES）直接在欧氏空间加权任务向量 $W_i - W_0$，容易因谱畸变与方向冲突导致跨领域能力折损。ISO-Merger 改在共同基础锚点 $(U_0, V_0)$ 的 Stiefel 切空间里组合各专家的奇异基位移：先对每个专家按列内积符号做联合符号对齐以消除 SVD 符号歧义，再通过正交投影 $\Pi_{U_0}(Z) = Z - U_0 \operatorname{sym}(U_0^\top Z)$ 将位移 $(U_i - U_0, V_i - V_0)$ 映射到基础切空间。

由于尾部奇异方向在不同专家间不稳定且易引入干扰，ISO-Merger 仅保留前 $\operatorname{round}(\rho_{\mathrm{keep}} q)$ 列（默认 $\rho_{\mathrm{keep}} = 0.9$）的切空间位移，注意该掩码只作用在位移坐标上，最终重构仍保留完整的 $q$ 维基础谱 $\Sigma_0$。为缓解专家方向重叠带来的相互抵消，方法在 $(U_0, V_0)$ 处将重构映射线性化，构造每个专家的一阶局部效应代理：

$$g_i = \widetilde{\xi}_{U,i}\Sigma_0 V_0^\top + U_0 \Sigma_0 \widetilde{\xi}_{V,i}^\top$$

随后由代理矩阵的 Gram 矩阵 $\Gamma_{ij} = \langle g_i, g_j \rangle_F$ 求解单位自保留目标 $(\Gamma_{\mathcal{I}\mathcal{I}} + \lambda_{\mathrm{ridge}} I)\bar{c}_{\mathcal{I}} = \operatorname{diag}(\Gamma_{\mathcal{I}\mathcal{I}})$（$\lambda_{\mathrm{ridge}}=10^{-12}$）并将权重裁剪至 $[0, 1.5]$，使合并后的局部效应在每个活跃专家方向上的投影系数尽量贴近 1。最后将加权位移重新投影回切空间，通过 SVD 极分解 $\operatorname{polar}(X) = P_X Q_X^\top$ 回缩回 Stiefel 流形并按 $W_\star = U_\star \Sigma_0 V_\star^\top$ 重构权重（一维参数如归一化缩放与偏置直接取算术平均）。

**3. ISO-Optimizer：帧坐标下的通用优化器变换与高精度极分解回缩**

在线 RLVR 中，若只在普通权重空间更新一步再把结果投影回固定谱家族，动量与自适应二阶矩仍混杂在欧氏坐标中，无法利用谱继承的几何解耦。ISO-Optimizer 定义了通用的优化器变换 $\mathrm{Opt} \mapsto \mathrm{ISO}[\mathrm{Opt}]$：给定 RLVR 损失对当前重构权重的梯度 $G_W = \nabla_W \mathcal{L}(W)$，按链式法则直接算出左右奇异基的欧氏因子梯度：

$$G_U = G_W V \Sigma_0, \qquad G_V = G_W^\top U \Sigma_0$$

接着把任何现成优化器（如 AdamW 或 Muon）的更新规则与内部状态独立维护在 $U$ 和 $V$ 上，分别得到试探因子 $\bar{U}, \bar{V}$，再通过极分解 $U^+ = \operatorname{polar}(\bar{U})$、$V^+ = \operatorname{polar}(\bar{V})$ 恢复正交性并写回 $W^+ = U^+ \Sigma_0 (V^+)^\top$。

在工程实现上，作者发现 PyTorch 的 FP32 GPU SVD 会引入约 $7.79\times 10^{-4}$ 的均方谱重构误差，严重削弱等谱不变量，而改用 FP64 GPU SVD 可将误差降低约 $2.7\times 10^4$ 倍（至 $2.89\times 10^{-8}$）且耗时几乎不变（单矩阵 0.923 s vs 0.894 s）。结合类似 DION 的多卡分布式回缩调度，整个 `optimizer.step()` 额外耗时在 Qwen3-4B-Base 上仅约 49.2 秒/步，占端到端 RLVR 单步时间（约 3,958 秒）的 1.2%；在 16 卡 FSDP 下每卡峰值显存仅增加 1.8 GB（含 0.63 GB 动量增量与可按需重算/卸载的 1.2 GB 因子缓存）。

### 损失函数 / 训练策略
在线 RLVR 实验均基于 Verl 框架与 DAPO 算法实现，严格固定非优化器超参以公平对比：采用非对称策略比率裁剪 $(\epsilon_{\mathrm{low}}, \epsilon_{\mathrm{high}}) = (0.2, 0.28)$，KL 惩罚系数 $\beta_{\mathrm{KL}} = 10^{-3}$（作为 loss-shaping 项而非奖励扣减），开启在线动态过滤（剔除全对或全错的 prompt 组），所有方法均设权重衰减为 0。数学推理在 DeepMath-103K 上训练 Qwen3-1.7B-Base（16 rollouts/prompt）与 Qwen3-4B-Base（12 rollouts/prompt），批大小 256，最大响应长度 16,384，共 400 步，ISO-AdamW 统一使用学习率 $1\times 10^{-6}$（ISO-Muon 为 $2.5\times 10^{-5}$）；代码任务在 ArcherCodeR（6,753 题）上训练 DeepSeek-R1-Distill-Qwen-1.5B，批大小 128，16 rollouts/prompt，最大响应长度 32,768，共 200 步，ISO-AdamW 学习率为 $1.5\times 10^{-6}$。

## 实验关键数据

### 主实验

下表汇总离线专家合并（Qwen2.5-7B-Instruct 三专家与 DS-1.5B 双专家，取 10 项/9 项指标均值）与在线数学/代码 RLVR 训练的核心对比结果：

| 任务与模型 | 对比方法 | 关键细分指标 | 综合均值 | 相对最强基线提升 |
|---|---|---|---|---|
| 离线合并：Qwen2.5-7B-Instruct（代码+工具+长记忆三专家） | Base / 最强单专家 (Memory) | LB ACC 36.25 / 37.32；BFCL Live 62.96 / 63.82；HotpotQA 32K 49.87 / 78.60 | 49.92 / 60.80 | - |
| 离线合并：Qwen2.5-7B-Instruct | RAM（最强无数据基线） | LB ACC 38.59；BFCL Live 72.56；HotpotQA 32K 76.17 | 62.88 | - |
| 离线合并：Qwen2.5-7B-Instruct | **ISO-Merger** | **LB ACC 41.81**；BFCL Live 72.32；**HotpotQA 32K 79.46** | **63.80** | **+0.92**（相对三专家达 106.2% / 99.8% / 99.5%） |
| 离线合并：DS-1.5B（Archer2.0 代码 + JustRL 数学双专家） | TIES（最强无数据基线） | LCB v5 UT 39.45；AIME24 54.51；AIME25 35.76；Olympiad 55.36 | 43.52 | - |
| 离线合并：DS-1.5B | **ISO-Merger** | **LCB v5 UT 41.84**；**AIME24 55.00**；**AIME25 37.81**；**Olympiad 56.64** | **44.38** | **+0.86** |
| 在线数学 RLVR：Qwen3-1.7B-Base (avg@16, 400步) | Base / AdamW / Muon | AIME24: 3.33 / 14.38 / 15.22；AIME25: 2.50 / 10.21 / 11.26 | 13.36 / 28.20 / 29.01 | - |
| 在线数学 RLVR：Qwen3-1.7B-Base (avg@16, 400步) | **ISO-AdamW** | **AIME24 16.67**；**AIME25 11.67**；Minerva **33.92**；Olympiad **40.30** | **29.41** | **+1.21** vs AdamW / **+0.40** vs Muon |
| 在线数学 RLVR：Qwen3-4B-Base (avg@16, 400步) | Base / AdamW / Muon | AIME24: 5.00 / 32.92 / 32.29；AIME25: 3.96 / 22.08 / 25.00 | 15.58 / 44.82 / 45.51 | - |
| 在线数学 RLVR：Qwen3-4B-Base (avg@16, 400步) | **ISO-AdamW** / **ISO-Muon** | ISO-AdamW: **AIME24 33.54**；**AIME25 28.13**；**AMC23 68.60**；**Minerva 46.97** | **46.98** / **46.2** | **+2.16** vs AdamW（260 步追平，省 124h/34%）/ **+0.7** vs Muon |
| 在线代码 RLVR：DS-1.5B (avg@8, 200步) | Base / AdamW | LCB v5: 16.31 / 24.60；LCB v6: 18.32 / 25.00 | 17.31 / 24.80 | - |
| 在线代码 RLVR：DS-1.5B (avg@8, 200步) | **ISO-AdamW** | **LCB v5 24.64**；**LCB v6 26.53** | **25.58** | **+0.78**（AdamW 延训至 260 步仍未达 ISO 200 步峰值 25.7） |

### 消融实验

下表整合了 ISO-Merger 核心模块消融（DS-1.5B 双专家合并）与 ISO-Optimizer 可训练谱消融（Qwen3-1.7B-Base 数学 400 步）的关键数据：

| 配置 | 关键指标 | 说明 |
|---|---|---|
| ISO-Merger (完整模型，DS-1.5B) | Avg 44.38（代码均值 32.91） | 保留 90% 切空间模式 + 保留度感知权重 + 固定谱回缩 |
| w/o retention-aware composition ($c_1=c_2=1$) | Avg 44.14（代码均值 32.06） | 均等加权使部分数学指标微升，但代码均分掉 0.85，跨领域失衡 |
| w/o mode masking ($\rho_{\mathrm{keep}}=1.0$) | Avg 42.02 | 去掉尾模掩码掉点最多（-2.36），代码与数学双双退化 |
| TIES + spec-rebase | Avg 43.09 | 仅在欧氏合并后重置基础谱甚至低于原生 TIES (43.52)，说明单纯保谱不够 |
| ISO-AdamW 冻结基础谱 $\Sigma_0$ (Qwen3-1.7B) | Math Avg 29.4 | 固定基础谱，仅优化 $(U, V)$ |
| ISO-AdamW 可训练谱 $\Sigma$ (Qwen3-1.7B) | Math Avg 29.6 | 放开谱训练后精度几乎一致，且相对谱漂移仅 0.0065%，反向印证谱可复用 |

### 关键发现
- **尾模掩码是 ISO-Merger 贡献最大的组件**：去掉 $\rho_{\mathrm{keep}}=0.9$ 掩码导致总分骤降 2.36 分，表明尾部奇异方向在跨专家组合中噪声最重；而仅仅对 TIES 结果做谱还原（43.09）反不如原版 TIES（43.52），证明收益来自“在共享固定谱切空间中做掩码与保留度加权”的整体几何结构，而非事后强行保谱。
- **极值稳定性与并发保谱优化器对比**：在更苛刻的 worst@4 指标上，ISO-Merger 在 7B 与 1.5B 两个设置下分别领先最强无数据基线 1.62 分（54.85 vs 53.23）和 1.36 分（34.98 vs 33.62）。在线训练中，与同期基于李代数左右正交旋转的保谱优化器 Pion 相比，ISO-AdamW 在 Qwen3-4B-Base 上以约 40% 的步数即可追平 Pion 400 步精度，并在终点高出 2.2 个百分点，说明“同样保谱”并不等价，帧坐标加现成自适应优化器的动力学优势显著。
- **加速来自更快学习而非调大学习率**：在 Qwen3-4B-Base 上把 AdamW 学习率拉高到 $5\times 10^{-6}$ 虽然前期略快，但在约 200 步后即出现精度下滑；ISO-AdamW 无需激进学习率调参（1.7B 和 4B 统一用 $1\times 10^{-6}$）即可稳定收敛。此外，ISO-AdamW 单步平均耗时比 AdamW 高约 20%，主要原因是策略学得更快、提前生成更长推理链，而非 1.2% 的优化器回缩开销。

## 亮点与洞察
- **从“现象观察”到“维度校准 + 功能干预”的严谨科学方法论**：作者没有停留在“RLVR 奇异值变化小”的表面结论，而是引入各向同性维度参考 $\kappa_{\mathrm{spec}}$ 澄清了“近等谱”与“隐式偏好”的区别，再通过事后还原谱、冻谱训练和跨阶段具身 RL 秩截断重构三套干预把直觉坐实为可工程化的设计原则。
- **一套几何参数化同时统一在线训练与离线合并**：绝大多数工作把模型合并和优化器当成两个割裂的子领域，ISO 指出两者共享同一个问题——寻找 RLVR 权重更新的原生坐标系。在固定谱 Stiefel 坐标系中，在线端直接复用成熟优化器生态（AdamW/Muon），离线端则自然获得公共锚点与一阶线性化代理。
- **可直接迁移的工程细节**：FP64 GPU SVD 极分解在几乎不增加延迟的前提下将谱误差压缩四个数量级；在线性化代理空间求解带岭正则和裁剪的单位自保留方程，为任意同源微调/RL 专家的无数据融合提供了轻量、免超参搜索的通用模板。

## 局限与展望
- **离线合并的适用边界明确受限于“同源互补专家”**：作者明确指出 ISO-Merger 针对的是从同一基座出发、各自专攻不同领域的专家；若待合并模型本身已是覆盖高度重叠混合数据的通才策略，或来自不同预训练/SFT 谱结构的基座，固定共享基础谱的前提不再成立。
- **在线实验的模型规模与硬件成本**：主实验集中在 1.5B–4B 参数规模，尚未在 32B/70B+ 超大规模模型上验证分布式 FP64 SVD 回缩的通信瓶颈与扩展性；同时，虽然 16 卡 FSDP 下每卡仅增 1.8 GB 显存，但算法本身的模型级动量开销仍固有增加约 31%（受矩阵长宽比决定，方阵最高 2 倍）。
- **修订说明中揭示的未解机制与未来方向**：论文修订注提到，早期实验中误将 Muon 的谱学习率缩放开启在了 ISO-AdamW 上并带来了额外增益，修正后仍保持全面领先，但“为何帧坐标与特定谱缩放耦合有效”以及“如何将固定谱回缩与低秩/结构化近似结合以进一步降低大规模全矩阵 SVD 通信成本”仍是值得深挖的方向。

## 相关工作与启发
- **vs Pion (2026)**：Pion 同样通过左右正交等价变换保持权重谱，但它直接在权重空间用自定义李代数动量与近似指数映射更新且在 RLVR 中交替更新左右侧；ISO 则直接暴露双侧奇异基变量，无缝复用 AdamW/Muon 的成熟状态动力学，在 Qwen3-4B 上以约 2.5 倍更少步数追平 Pion 并高出 2.2 分。
- **vs OrthoMerge / TIES / TSV-Merge / RAM**：传统无数据合并多在欧氏任务向量上通过符号投票或低秩 SVD 降噪，OrthoMerge 则在李代数空间合并正交微调变换；ISO-Merger 专为同源 RL 专家设计，直接在基础锚点 Stiefel 切空间结合尾部模式掩码与局部代理自保留求解，既避免谱漂移又显著改善跨领域均衡与 worst@4 下界。
- **vs Muon / DION / POET**：Muon 与 DION 对动量更新做正交化，POET/POET-X 通过双侧正交重参数化服务通用预训练稳定；ISO 并非泛用预训练优化器，而是从 RLVR 的谱继承实证出发，把双侧固定谱参数化做成同时覆盖在线 RL 训练与离线专家整合的专用技术栈。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 将 RLVR 的近等谱观察经严谨功能干预提炼为“谱继承”原则，并首创统一在线优化与离线合并的等谱技术栈。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖诊断分析、双阶段具身 RL 压力测试、7B/1.5B 多专家合并、1.5B–4B 数学与代码 RLVR、并发方法 Pion 对比及完整显存/耗时剖析。
- 写作质量: ⭐⭐⭐⭐⭐ 从几何观察、校准、干预到算法与工程细节层层递进，理论命题与实证图表衔接紧密，对实验修订也坦诚透明。
- 价值: ⭐⭐⭐⭐⭐ 为 RLVR 后训练提供了即插即用的优化器范式与零成本专家合并方案，对推理模型高效训练与模块化演进具有直接工程价值。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ACL 2026\] From Isolated Scoring to Collaborative Ranking: A Comparison-Native Framework for LLM-Based Paper Evaluation](../../ACL2026/reinforcement_learning/from_isolated_scoring_to_collaborative_ranking_a_comparison-native_framework_for.md)
- [\[ICLR 2027\] When to Stop Reusing: Dynamic Gradient Gating for Sample-Efficient RLVR](when_to_stop_reusing_dynamic_gradient_gating_for_sample-efficient_rlvr.md)
- [\[NeurIPS 2026\] Self-Distilled RLVR](../../NeurIPS2026/reinforcement_learning/self-distilled_rlvr.md)
- [\[ICLR 2026\] Generalization of RLVR Using Causal Reasoning as a Testbed](../../ICLR2026/reinforcement_learning/generalization_of_rlvr_using_causal_reasoning_as_a_testbed.md)
- [\[ICLR 2026\] Menlo: From Preferences to Proficiency – Evaluating and Modeling Native-like Quality Across 47 Languages](../../ICLR2026/reinforcement_learning/menlo_from_preferences_to_proficiency_--_evaluating_and_modeling_native-like_qua.md)

</div>

<!-- RELATED:END -->
