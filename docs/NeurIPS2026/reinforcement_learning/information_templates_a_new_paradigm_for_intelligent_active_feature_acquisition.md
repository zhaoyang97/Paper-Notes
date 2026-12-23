---
title: >-
  [论文解读] Information Templates: A New Paradigm for Intelligent Active Feature Acquisition
description: >-
  [NeurIPS 2026][强化学习][主动特征获取] 本文针对主动特征获取（AFA）面临的组合爆炸与训练困难痛点，提出基于信息模板的非贪心框架 TAFA，通过遗传变异贪心搜索与 Gumbel-Softmax 连续松弛联合构建紧凑特征模板库，并将其蒸馏为显式规则的步进决策树，在大幅降低推理延迟的同时取得优于 RL 与贪心基线的信息获取效用。
tags:
  - "NeurIPS 2026"
  - "强化学习"
  - "主动特征获取"
  - "信息模板"
  - "子模优化"
  - "连续松弛"
  - "可解释决策树蒸馏"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/reinforcement_learning/information_templates_a_new_paradigm_for_intelligent_active_feature_acquisition/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/reinforcement_learning/information_templates_a_new_paradigm_for_intelligent_active_feature_acquisition/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Information Templates: A New Paradigm for Intelligent Active Feature Acquisition

**会议**: NeurIPS 2026  
**arXiv**: [2508.18380](https://arxiv.org/abs/2508.18380)  
**领域**: 强化学习  
**关键词**: 主动特征获取、信息模板、子模优化、连续松弛、可解释决策树蒸馏  
**网页版**: [https://papernotes.org/NeurIPS2026/reinforcement_learning/information_templates_a_new_paradigm_for_intelligent_active_feature_acquisition/](https://papernotes.org/NeurIPS2026/reinforcement_learning/information_templates_a_new_paradigm_for_intelligent_active_feature_acquisition/)  

## 一句话总结
本文针对主动特征获取（AFA）面临的组合爆炸与训练困难痛点，提出基于信息模板的非贪心框架 TAFA，通过遗传变异贪心搜索与 Gumbel-Softmax 连续松弛联合构建紧凑特征模板库，并将其蒸馏为显式规则的步进决策树，在大幅降低推理延迟的同时取得优于 RL 与贪心基线的信息获取效用。

## 研究背景与动机
在常规监督学习场景中，模型通常默认推断时所有输入特征均完整可见；然而在医疗诊断、故障排查、复杂传感等实际工程应用中，测量和采集特征往往需要付出高昂的金钱、时间或侵入性代价。主动特征获取（Active Feature Acquisition, AFA）旨在构建一个序列决策智能体，在测试时根据当前已观测特征动态选择下一步应采集哪些未观测特征，权衡获取成本与下游预测增益。随着特征维度 $D$ 增加，潜在特征子集的空间达到指数级 $\mathcal{O}(2^D)$，使得端到端策略的学习与即时推理极其困难。

现有主流路线在处理该问题时各有瓶颈：一类方法借助强化学习（RL）将 AFA 建模为马尔可夫决策过程（MDP），但由于状态空间稀疏、动作空间巨大以及稀疏终局奖励造成的信用分配困难，RL 策略普遍存在样本效率低下、训练剧烈震荡与灾难性遗忘等顽疾；另一类基于条件互信息（CMI）的贪心搜索算法则严重受制于单步短视，不仅无法捕获只有联合出现才具有判别力的高阶组合特征，往往还需要训练高成本的生成模型来拟合复杂的边缘数据分布；而非贪心预言机方法（如 ACO）虽然从理论上克服了短视缺陷，却因穷举遍历未来采集序列而带来无法在实际系统部署的指数级推断延迟。

这导致主动特征获取领域长期陷入一个两难境地：追求全局联合信息量往往必须忍受不可承受的组合搜索开销，而追求低延迟策略又不得不牺牲高阶组合特征。本文的切入视角在于：在任何特定任务中，真正对分类与成本权衡起决定性作用的高价值特征组合（即“规范特征子集”）实际上非常稀疏。**核心 idea：将巨大的无约束特征组合决策空间压缩为预先学出的一小簇联合高信息量“特征模板库”（Templates），以子模集合优化与连续松弛确定候选库，并以模板索引为动作空间蒸馏出具备显式采集规则的步进决策树策略。**

## 方法详解

### 整体框架
TAFA（Template-based AFA）包含三个紧密耦合的阶段：
1. **离线集合优化（模板发现）**：将构建最优模板集合建模为子模集合优化问题，提出变异引导的贪心遗传搜索（Mutation-Guided Greedy Template Search），从指数级特征子集空间中筛选出能够覆盖多类别样本判别需求的离散模板库 $\mathcal{B}$。
2. **端到端连续微调（连续松弛与策略联合优化）**：引入基于 Gumbel-Softmax 的可微松弛机制，通过神经网络 Actor 在软模板库与离散观测之间执行端到端梯度回传，联合微调模板参数 $\mu$ 与选择策略 $\theta$。
3. **可解释步进蒸馏（规则提取与落地）**：利用高维教师策略生成专家推断轨迹，蒸馏为按采集步长划分的步进决策树集合（Step-wise Decision Trees），将全局决策解耦，并在终止叶节点导出人类可读的“满足何种条件采集何种特征组合”的显式逻辑规则。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    In["初始观测特征 x_o 与特征成本 c"] --> Stage1["1. 变异引导贪心搜索<br/>子模优化筛选候选模板库 B"]
    Stage1 --> Stage2["2. Gumbel-Softmax 连续松弛微调<br/>Actor 网络与参数化模板 mu 联合反向传播"]
    Stage2 --> Stage3["3. 双阶段模板策略推断<br/>选取最优模板 b* 并贪心拾取其中最低成本特征"]
    Stage3 --> Stage4["4. 步进决策树知识蒸馏<br/>多步局部树拼接成全局显式规则与可读决策流"]
    Stage4 --> Out["输出：预测类别 y^ 与可解释特征采集路径"]
```

### 关键设计

**1. 变异引导贪心搜索：在指数子集空间中以子模性近似最优模板库**
针对离散特征子集搜索空间达到 $\mathcal{O}\left(\binom{2^D}{B}\right)$ 的组合爆炸难题，作者首先将寻找最优大小为 $B$ 的模板集合 $\mathcal{B}^\star = \{\mathbf{b}^{(i)}\}_{i=1}^B$ 严格公式化为集合函数最小化问题：
$$g(\mathcal{B}) = \mathbb{E}_{x,y \sim \mathcal{P}}\left[\min_{\mathbf{b}\in\mathcal{B}} l(\hat{y}(x_\mathbf{b}), y) + \lambda \sum_{b\in\mathbf{b}} c(b)\right]$$
该目标函数在数学形式上等价于经典的设施选址问题（Facility Location Problem）。作者严格证明了其对应的经验收益最大化形式具有子模性（Submodularity），在单调性假设下贪心选择可获得 $(1 - 1/e)$ 的理论近似比。然而在实际特征维度下直接枚举依然不可行，因此设计了轮次迭代的变异搜索策略（Algorithm 1）：在每轮 $r$ 中维护规模为 $S$ 的候选模板集合 $\mathcal{C}^{(r)}$，首先贪心选取边缘效益最大的 $B$ 个模板，随后在保留当前优质模板的同时，以 $0.5$ 的概率随机丢弃特征生成变异模板，并注入全新的随机模板。这种“开发已有模板骨干 + 随机变异与全局探索”的机制使得算法在极少迭代轮次内就能收敛到极具代表性的高信息量模板库。

**2. Gumbel-Softmax 连续松弛微调：跨越离散组合鸿沟的端到端梯度优化**
虽然离散遗传搜索能快速收敛，但由于评估依靠预先固定的预言机选择准则，模板并不能自适应于连续神经网络策略的微调动态。作者为此提出了参数化模板库微调机制（Algorithm 2）。将每个模板参数化为实数向量 $\mu_i \in \mathbb{R}^D$，并经 Sigmoid 映射为连续掩码 $\widetilde{\mathcal{M}} = \langle \text{Sigmoid}(\mu_i) \rangle_{i=1}^B$。初始化时，利用变异搜索所得离散模板直接冷启动：若特征 $j \in \mathbf{b}^{(i)}$ 则赋为 $+\kappa$，否则为 $-\kappa$，并强制锁死初始特征 $o_{\text{init}}$ 避免梯度将其置零。在每步采集时，策略网络 $f_\theta([x_\mathbf{o}, \mathbf{o}])$ 输出对 $B$ 个模板的分类对数几率，使用 Straight-Through Gumbel-Softmax 采样连续选择向量 $\tilde{z}$，推导出软更新掩码 $\bar{s} = \widetilde{\mathcal{M}} \cdot \tilde{z}$，从而使下游分类损失与新增特征成本构成的目标函数可对参数 $\mu$ 和 $\theta$ 同时求导。训练完成后，对 $\mu_{i,j} \ge 0$ 进行阈值二值化即可无损恢复离散模板。

**3. 步进决策树知识蒸馏：将黑盒序列推断压缩为显式人类可读规则**
尽管连续 Actor 或基于 $k$-NN 的模板策略推断准确且低延迟，但对高敏领域（如医疗和关键工业）而言，缺乏对“模型为何对该样本选择特定特征”的机理解释。传统可解释强化学习直接以单个特征索引为动作训练单颗庞大决策树，受困于动作空间维度高且无法感知多特征联合效用，导致树深度爆炸且精度骤降。TAFA 提出了步进决策树蒸馏框架（Step-wise Student Decision Trees）：借助 DAgger 框架收集教师策略的推断轨迹，针对采集步长 $t \in \{1,\dots,K\}$ 分别训练轻量局部决策树 $\text{Tree}_t$。由于每棵树只负责当前特定基数 $|\mathbf{o}|=t$ 下的模板索引选择 $v \in \{1,\dots,B\} \cup \{\varnothing\}$，问题维度被压缩到模板库大小 $B$（通常仅为 4 到 16），大幅降低拟合难度。更进一步，通过“树拼接”（Tree Stitching），所有局部树在推断时串联为单一完整树结构，叶节点汇总为若干代表性特征组合集合，向上回溯便可自动提取如“若特征 $x_6 \in (-0.004, 1.043]$ 且 $x_7 \le 0.492$，则采集集合 $\{x_4, x_9\}$”这类无歧义的一阶逻辑规则。

### 一个完整示例
以人工合成的高难度评测基准 CUBE-$\sigma=0.3$ 数据集（$D=20$，8 个类别，每个样本仅有 3 个连续维度的连续高斯分布承载真实类别信息，其余 17 维皆为均匀分布噪声）为例：
- **阶段 0（初始状态）**：模型预设观测先验特征 $o_{\text{init}} = x_6$。
- **阶段 1（规则触发与模板初筛）**：步进决策树第一层 $\text{Tree}_1$ 检验 $x_6$ 的数值范围。若 $x_6 < -0.019$，规则判断该样本绝不可能属于特征 $x_6$ 呈均匀分布噪声的类别（排除类别 1, 2, 3, 7, 8），高概率落入均值为负的类别 4 或 5；决策树直接激活模板 $\mathbf{b}^{(3)}$。
- **阶段 2（定向低成本获取）**：依据策略准则 $\pi(x_\mathbf{o}) = \arg\min_{a \in \mathbf{b}^{(3)} \setminus \mathbf{o}} c(a)$，模型定向采集特征 $x_5$。
- **阶段 3（置信推断与终止）**：在补全 $\{x_6, x_5\}$ 后，后验判别器迅速区分类别 4 与 5，终止采集并输出预测，总特征消耗仅为 2。
在该数据集中，全测试集 99.9% 的推断轨迹被 TAFA 成功提炼为仅仅 5 个紧凑特征子集及对应的不超过 2 层判断的判定分支，彻底告别了传统黑盒 RL 的不可审计性。

### 损失函数 / 训练策略
在连续微调阶段，Actor 网络参数 $\theta$ 与模板连续参数 $\mu$ 的端到端训练目标定义为负累积回报的经验松弛形式：
$$\mathcal{L}_{\text{actor}}(\theta, \mu; x, y, \mathbf{o}) = \ell\left(\widehat{y}_{\phi}\left(x \odot \mathbf{o}^{+}, \mathbf{o}^{+}\right), y\right) + \lambda \sum_{j=1}^{D} c(j) \left[\bar{s}_{j} - \mathbf{o}_{j}\right]_{+}$$
其中：
- $\ell(\cdot, \cdot)$ 为监督分类交叉熵损失，$\widehat{y}_\phi$ 为支持任意子集特征输入的分类器网络；
- $\mathbf{o}^{+} = \mathbf{o} + \bar{s} \odot (1 - \mathbf{o})$ 为根据软选择模板更新后的观测特征掩码；
- $[\bar{s}_j - \mathbf{o}_j]_+ = \max(\bar{s}_j - \mathbf{o}_j, 0)$ 精确计算当前步新激活特征的边际成本；
- $\lambda \ge 0$ 为超参数，控制分类准确率与特征采集开销之间的帕累托权衡。优化过程采用 Adam 优化器，并沿推断时序展开 $D$ 步 rollout，各时间步独立执行前向采样与梯度累加。

## 实验关键数据

### 主实验
实验覆盖 1 个合成数据集 CUBE-$\sigma=0.3$ 与 5 个真实世界公开基准数据集（Big5 人格特质问卷、Gas 传感器家庭活动监测、Grid 电网稳定性、以及高维全图 $16\times 16$ 像素输入无特征预筛选的 MNIST 与 Fashion-MNIST）。所有特征获取成本设为均匀成本 $c(d)=1$。

下表梳理了各基准数据集下的模型超参数配置与输入输出维度规范（源自原文 Table 1 与实验设置）：

| 数据集 | 特征维度 $D$ | 分类头结构 | 隐藏层单元数 | 激活函数 | $\lambda$ 权衡区间 (低, 高, 步长) | $k$-NN 邻居数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Big5** | 50 | 2-layer FCN | [256, 256] | ReLU | [0.0, 0.31, 0.02] | 10 |
| **Cube** | 20 | Linear Layer | — | — | [0.0, 0.31, 0.02] | 10 |
| **Gas** | 10 | 2-layer FCN | [256, 256] | ReLU | [0.0, 0.31, 0.02] | 10 |
| **Grid** | 11 | 2-layer FCN | [128, 128] | ReLU | [0.0, 1.161, 0.02] | 10 |
| **MNIST** | 256 | 2-layer FCN | [512, 512] | ReLU | [0.05, 0.0751, 0.0005] | 100 |
| **Fashion** | 256 | 2-layer FCN | [512, 512] | ReLU | [0.05, 0.0751, 0.0005] | 100 |

下表展示各方法在跨基准场景下的核心性能维度与计算开销横向评测（对比 SOTA 无 RL 算法 AACO、SEFA、DIME 及静态特征选择）：

| 方法体系 | 策略范式 | 决策空间复杂度 | 256 维高维缩放能力 | 单样本推断延迟量级 | 联合高阶信息感知 | 是否提供显式采集规则 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Static** | 固定基线 | $\mathcal{O}(1)$ | 支持 | 极快（$10^{-5}$ s） | 否（实例无自适应性） | 否 |
| **DIME** | CMI 判别贪心 | $\mathcal{O}(D)$ | 良好 | 较快（$10^{-3}$ s） | 弱（单步近视，易卡死） | 否（黑盒神经网络） |
| **SEFA** | 随机潜在梯度 | 连续隐空间 | 依赖预筛选（原版 $D=20$） | 中等（$10^{-2}$ s） | 间接（非 MDP 奖励对齐） | 否（黑盒潜在表征） |
| **AACO** | 轨迹预言机采样 | $\mathcal{O}(S \cdot 2^{T})$ | 极慢（组合受限） | 极慢（$10^0 \sim 10^1$ s） | 强（全轨迹估计） | 否（采样黑盒） |
| **TAFA-actor (本文)** | 连续模板策略 | $\mathcal{O}(B)$ | **优秀（无缝扩展至 256 维）** | **极快（$10^{-4} \sim 10^{-3}$ s）** | **强（子模模板显式联合）** | 部分（可观察模板掩码） |
| **TAFA-interp (本文)** | 步进树蒸馏 | $\mathcal{O}(B)$ | **优秀（树叶上限 8）** | **快速（$10^{-4}$ s，纯规则树）** | **强（继承教师模板质量）** | **是（全透明 If-Else 规则）** |

### 消融实验
原文在 Big5、Grid、Cube 及 Fashion-MNIST 数据集上对 TAFA 的优化组件与树蒸馏结构进行了系统消融（汇总见下表）：

| 模型变体配置 | 相对完整变体性能 / 奖励变动 | 核心机理与说明 |
| :--- | :---: | :--- |
| **tafa-knn (含 Gumbel 松弛)** | 基准最优 | 结合遗传离散先验与 Gumbel-Softmax 连续微调，性能在所有数据集居首 |
| **tafa-knn-no-gumbel** | 准确率在多数据集下降 2%~5% | 仅采用算法 1 离散变异模板，未经过针对 Actor 的连续梯度微调 |
| **tafa-actor (遗传初始化 + 微调)** | 准确率与成本帕累托前沿极优 | 遗传初始化注入高价值先验，训练极度稳定且快速收敛 |
| **tafa-actor-no-genetic** | 收敛变慢，Fashion/Big5 上掉点 5%~8% | 纯随机参数初始化 $\mu$，易陷入局部极小与次优模板组合 |
| **tafa-interp (模板动作空间)** | 接近黑盒教师水平，叶节点数 4~8 | 动作空间压缩为 $B$，步进树在有限叶子预算下取得最高总奖励 |
| **tafa-interp-action-feature** | 同叶子预算下奖励大幅下降 | 决策树直接在 $D$ 个离散特征索引上选动作，动作空间过大致使树策略过拟合/欠拟合 |
| **tafa-interp-non-ensemble** | 同叶子预算下奖励显著下降 | 全局共用单颗大决策树而非按步进分解，单树难以兼顾不同采集深度的状态分布 |

### 关键发现
- **模板连续微调的增益在高维场景尤为显著**：在 Fashion-MNIST（$D=256$）等高维复杂数据中，连续微调（`tafa-knn` vs `tafa-knn-no-gumbel`）带来了高达 5%~8% 的绝对性能增益，表明梯度信息能敏锐补齐贪心变异遗漏的弱信号像素。
- **遗传搜索为连续松弛提供了至关重要的正则化冷启动**：若缺失遗传搜索（`tafa-actor-no-genetic`），神经网络极易在非凸目标中随机游走，证明了子模组合优化与端到端梯度的互补协同价值。
- **模板动作空间是轻量可解释决策树成立的决定性前提**：传统决策树强化学习（DDT、SYMPOL）直接以具体特征为动作，树节点被迫兼顾“挑哪个特征”与“多特征相关性”，导致叶节点预算急剧飙升；而 `tafa-interp` 仅需预测模板编号，即使单树叶子数限制为 4（Big5/Cube）或 8（Grid/MNIST），依然达到了逼近黑盒教师的高奖励。

## 亮点与洞察
- **将指数特征动作空间正交解耦为“离散模板发现 + 单步连续微调”**：避开了传统强化学习在超大动作空间下的灾难性信用分配，又克服了近视互信息贪心算法无法发现协同特征的天然缺陷。
- **子模性证明为启发式搜索提供了坚实的理论立足点**：论文在理论上严谨证明了模板目标与设施选址问题的等价性，从数学上解释了为什么少量的模板库（如 $B=8 \sim 16$）就能在逼近 AFA MDP 价值下界的同时捕获数据集的绝大部分高阶相关性。
- **树拼接机制实现了黑盒策略向临床/工业可解释系统的完美跨越**：不仅给出了高性能模型，还能从拼接树的叶节点直接导出类似于“诊断手册”的显式规则库（如车机故障排查中依车速区间判定采集转速还是尾气氧分压），对安全高敏场景具有重大的落地价值。

## 局限与展望
- **初始特征强依赖启发式先验**：算法在生成候选模板与推断时均需要固定预选初始特征 $o_{\text{init}}$，若初始特征选取不当，可能会对后续模板选择产生级联负面影响。
- **特征成本目前仅评测了均匀加权**：实验中各特征成本均设为 $c(d)=1$，而在医疗影像、化验单等现实场景中特征成本可能呈现数个数量级的异构差异甚至非线性分组打包成本（Group Cost），模板构建逻辑需进一步扩展。
- **面向流式高维时序特征的扩展性待验证**：当前评测主要集中于静态表格与图像向量，未来可探索将信息模板机制迁移至多模态具身交互或动态传感器流调度任务中。

## 相关工作与启发
- **vs AACO (Acquisition Conditioned Oracle)**: AACO 通过采样前瞻未来轨迹来消除贪心短视，但其实时推理需要展开指数级序列，推断耗时高达数秒；TAFA 预先离线学习高质量模板字典，推断时仅在常量级模板间选择，耗时降低 3 个数量级以上。
- **vs DIME / EDDI**: 基于 CMI 的方法强依赖单特征边际互信息增益，无法捕捉“异或（XOR）型”多特征联合有效模式，且往往依赖高昂的生成模型拟合；TAFA 属于判别式框架，模板内部天然包含协同特征集合。
- **vs DDT / SYMPOL (可解释 RL)**: 传统基于决策树的 RL 策略将每个单特征作为动作，受困于维度灾难，在树深度较浅时性能急剧崩溃；TAFA 将动作空间映射为模板库并采用步进分层树架构，在极小叶子预算下显著胜出。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ (将子模组合模板库引入 AFA，巧妙打破了强化学习与贪心互信息的两难困境)
- 实验充分度: ⭐⭐⭐⭐⭐ (覆盖低维合成、中维真实表格、高维图像以及真实车机故障案例，消融与基线极度扎实)
- 写作质量: ⭐⭐⭐⭐⭐ (数学证明推导严密，框架图与理论下界自洽，方法论与工程落地兼备)
- 价值: ⭐⭐⭐⭐⭐ (为兼顾极致推理效率与决策可解释性的主动特征采集提供了全新的范式参考)

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICML 2025\] Stochastic Encodings for Active Feature Acquisition](../../ICML2025/reinforcement_learning/stochastic_encodings_for_active_feature_acquisition.md)
- [\[NeurIPS 2025\] ALINE: Joint Amortization for Bayesian Inference and Active Data Acquisition](../../NeurIPS2025/reinforcement_learning/aline_joint_amortization_for_bayesian_inference_and_active_data_acquisition.md)
- [\[NeurIPS 2026\] Performance-Driven Policy Optimization for Speculative Decoding with Adaptive Windowing](https://papernotes.org/NeurIPS2026/reinforcement_learning/performance-driven_policy_optimization_for_speculative_decoding_with_adaptive_wi/)
- [\[ECCV 2026\] From Illusion to Intention: Visual Rationale Learning for Reliable Evidence Acquisition](https://papernotes.org/ECCV2026/reinforcement_learning/from_illusion_to_intention_visual_rationale_learning_for_reliable_evidence_acqui/)
- [\[ICLR 2026\] Offline Reinforcement Learning with Adaptive Feature Fusion](../../ICLR2026/reinforcement_learning/offline_reinforcement_learning_with_adaptive_feature_fusion.md)

</div>

<!-- RELATED:END -->
