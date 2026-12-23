---
title: >-
  [论文解读] Barriers for Learning in an Evolving World: Mathematical Understanding of Loss of Plasticity
description: >-
  [ICLR2026][学习理论][塑性丧失] 这篇论文用动力系统的视角把"塑性丧失（Loss of Plasticity, LoP）"重新定义为梯度轨迹被困在参数空间的**不变子流形**里，证明了冻结单元和克隆单元会形成这种"陷阱流形"，并指出一个反直觉的结论——正是那些在静态任务上促进泛化的低秩压缩机制，把网络一步步推进了这些丧失塑性的流形。
tags:
  - "ICLR2026"
  - "学习理论"
  - "持续学习"
  - "优化动力学"
  - "塑性丧失"
  - "不变流形"
  - "梯度动力学"
  - "有效秩"
  - "神经坍缩"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICLR2026/learning_theory/barriers_for_learning_in_an_evolving_world_mathematical_understanding_of_loss_of/)  
📖 在 [papernotes.org](https://papernotes.org/ICLR2026/learning_theory/barriers_for_learning_in_an_evolving_world_mathematical_understanding_of_loss_of/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Barriers for Learning in an Evolving World: Mathematical Understanding of Loss of Plasticity

**会议**: ICLR2026  
**OpenReview**: [https://openreview.net/forum?id=g6kof5fSba](https://openreview.net/forum?id=g6kof5fSba)  
**代码**: https://github.com/ajoudaki/loss-of-plasticity  
**领域**: 学习理论 / 持续学习 / 优化动力学  
**关键词**: 塑性丧失、不变流形、梯度动力学、有效秩、神经坍缩  
**网页版**: [https://papernotes.org/ICLR2026/learning_theory/barriers_for_learning_in_an_evolving_world_mathematical_understanding_of_loss_of/](https://papernotes.org/ICLR2026/learning_theory/barriers_for_learning_in_an_evolving_world_mathematical_understanding_of_loss_of/)  

## 一句话总结
这篇论文用动力系统的视角把"塑性丧失（Loss of Plasticity, LoP）"重新定义为梯度轨迹被困在参数空间的**不变子流形**里，证明了冻结单元和克隆单元会形成这种"陷阱流形"，并指出一个反直觉的结论——正是那些在静态任务上促进泛化的低秩压缩机制，把网络一步步推进了这些丧失塑性的流形。

## 研究背景与动机
**领域现状**：深度网络在数据分布固定（stationary）的设定下表现极好，但放到持续学习 / 终身学习这类分布不断漂移的非平稳环境里，会出现"学不动新东西"的现象，即塑性丧失（LoP）。这和灾难性遗忘是两回事：遗忘是把旧知识抹掉，而 LoP 是**无法获取新知识**——旧任务表现可以完好，但学新任务的能力急剧下降。

**现有痛点**：以往文献基本停留在**描述症状**：权重范数爆炸、出现大量"死亡单元"（saturated units）、表示的有效秩（effective rank）坍缩。也有工作把 LoP 归因于反向传播机制退化或 NTK 变低秩。但这些都是现象学的——它们刻画了一个失败网络长什么样，却没回答**机制层面的核心问题**：为什么梯度下降偏偏救不回来？如果 LoP 只是一个糟糕的参数配置，为什么梯度不把模型推回有用的区域、为什么在新任务分布下网络恢复不了特征多样性？

**核心矛盾**：作者主张 LoP 不是"统计量（秩、权重范数）的退化"，而是一种**拓扑陷阱**——优化轨迹一旦进入某些几何结构，梯度流就被牢牢约束在里面出不来。更深一层的矛盾是：让网络在当前任务上泛化得好的力（特征压缩成低秩、神经坍缩），恰恰就是把网络往这些陷阱里推的力。当前任务的"优等生行为"在为未来任务亲手砌墙。

**本文目标**：（1）给 LoP 一个超越症状的、基于动力系统的**形式化定义**；（2）找出制造这些陷阱的具体几何机制并证明梯度下降无法逃离；（3）解释这些陷阱**为什么会在正常训练中自发形成**；（4）给出能打破陷阱、恢复塑性的干预手段。

**切入角度**：把梯度下降看作参数空间里的一条轨迹，用动力系统理论去找充当"汇点（sink）"的几何结构——即一进去就出不来的不变子流形。

**核心 idea**：把 LoP 形式化为**LoP 流形**——参数空间中的不变子流形，损失梯度在其上处处相切，于是梯度流一旦踏入就永远留在其中，除非外部扰动介入。

## 方法详解

### 整体框架
全文是一条"定义 → 机制 → 成因 → 解药"的理论链条，不是一个可训练的模型。整体逻辑：先在动力系统框架下**定义**什么是 LoP 流形（梯度处处与流形相切的不变子空间）；再**证明**两类具体流形真实存在——冻结单元流形 $\mathcal{M}_F$ 和克隆单元流形 $\mathcal{M}_C$，且标准梯度优化进去就出不来；接着回答这些流形**从哪来**——通过一个"秩增益 vs 神经坍缩"的张力定理，说明正常训练的低秩压缩天然把网络推向这些流形；最后给出**怎么逃**——归一化预防、噪声/dropout/持续反传打破对称性。

把 LoP 想成参数空间 $\Theta$ 里嵌着的一些低维"暗礁" $\mathcal{M}\subset\Theta$：独立任务下轨迹还能在全空间探索，但持续学习时早期任务会把参数推上暗礁，一旦搁浅，后续任务的梯度全部变得与暗礁相切，未来动力学被锁死在这块受限子空间里，再也恢复不了学习新分布所需的塑性。

### 关键设计

**1. LoP 流形：把"塑性丧失"从统计退化重定义为梯度的拓扑陷阱**

针对"只描述症状、说不清为何不可逆"这个痛点，作者给出形式化定义（Def 2.1）：一个流形 $\mathcal{M}\subset\Theta$ 诱发 LoP，当且仅当损失梯度在其上每一点都与流形相切，即 $\nabla_\theta L(\theta)\in T_\theta\mathcal{M}$ 对所有 $\theta\in\mathcal{M}$ 成立，其中 $T_\theta\mathcal{M}$ 是切空间。这个相切条件保证：连续时间梯度流 $\dot\theta=-\nabla_\theta L(\theta)$ 一旦从 $\mathcal{M}$ 内出发就永远留在 $\mathcal{M}$ 内。对一般弯曲流形，离散更新 $\theta_{k+1}=\theta_k-\eta_k\nabla_\theta L$ 可能因离散化步长逃出；但对**仿射（affine）LoP 流形**，梯度流和（随机）梯度下降都严格不变，离散步也逃不掉。

最关键的概念是作者强调的**功能性 LoP（functional LoP）**：如果相切条件**与具体数据分布无关**地成立，那这种陷阱就纯由网络架构和梯度动力学本身决定，**任务/分布怎么变都救不了**——这正是持续学习里最致命的那一类。这一步把模糊的"网络学不动了"翻译成了一个可证明、可分析的几何对象。

**2. 两类陷阱流形：冻结单元 $\mathcal{M}_F$ 与克隆单元 $\mathcal{M}_C$，并把克隆推广到 equitable 划分**

光有定义不够，得证明这种流形在真实网络里确实存在。Theorem 2.1 在网络的计算 DAG $G=(V,E)$ 上给出两类仿射 LoP 流形：

- **冻结单元流形 $\mathcal{M}_F$**：若某些单元 $v\in F$ 对所有有限输入持续饱和（导数 $f'(z_v)=0$，例如 tanh 的 $\|\theta_{in(v)}\|$ 极大、或 ReLU 偏置极负），则流入这些单元的所有参数梯度恒为 0，这些坐标被冻住。把这些线性约束写成 $\theta_{in(v)}=\text{const}$，得到的仿射子空间 $\mathcal{M}_F:=\{\theta:\theta_{in(v)}=\text{const}\ \forall v\in F\}$ 满足 $\nabla L(\theta)\in T_\theta\mathcal{M}_F$，GD/SGD 一旦进去就出不来。

- **克隆单元流形 $\mathcal{M}_C$**：把节点划分成不相交的块 $\{S_1,\dots,S_k\}$，要求每对块 $(S_i,S_j)$ 满足"等行和、等列和"约束——$\sum_{v\in S_j}\theta_{uv}$ 对块内不同 $u,u'\in S_i$ 都相等，列方向同理。满足约束时：(i) 同块单元对任意输入前向值相同，(ii) 反传误差也相同，于是 (iii) 连接同一对块的每条边的梯度都相等。这意味着梯度天然满足等行/列和约束、与 $\mathcal{M}_C$ 相切，更新留在流形内。

这里一个被作者反复强调的**推广点**：以往对奇异点（Fukumizu & Amari）或不变集（Chen et al.）的分析都要求克隆单元的权重**严格相等**；而本文证明只要满足**equitability（等行/列和）**这个更松的条件，不变性就成立——单个权重可以不一样，只要特定的进/出权重和守恒即可。这把被识别为 LoP 流形的结构类大大拓宽了。此外 Theorem 2.2 给出**模块化版本**：只要每个模块局部满足"克隆输入→克隆输出（前向不变）、克隆反传→克隆反传（后向不变）、更新保持不变性（持久性）"，且模块接口处的克隆划分一致，整网就落在克隆流形上——这让人能给现代架构（ResNet/ViT）开"克隆证书"。作者还指出：SGD、动量、Adam 只要在克隆发生时初始化，都逃不出去；唯一例外是 weight decay，它可能打破某些对称。

**3. 秩-塑性张力：让网络泛化的低秩压缩，正是把它推入 LoP 流形的力**

证明了陷阱存在还不够，得回答它们**为什么会在正常训练中自发形成**。作者通过 Theorem 3.1（秩增益与去相关势）把"秩动力学"和"塑性"连起来。先用可微的秩代理刻画特征多样性，比如 Rényi-2 有效秩 $\mathrm{er}_2(M)=(\mathrm{tr}\,M)^2/\|M\|_F^2$，或 Shannon 有效秩 $\mathrm{er}(M)=\exp(H(\lambda(M)/\mathrm{tr}\,M))$——特征值越均匀越大，越被少数值主导越小。对归一化非线性 $\phi$，定义去相关核 $K_\phi(r)=\mathrm{Corr}(\phi(x),\phi(y))$、去相关强度 $\gamma_\phi=\frac{1-K'_\phi(0)}{1+K'_\phi(0)}$ 与去相关势 $\Psi(C)=\sum_{i\neq j}C_{ij}^2(1-C_{ij}^2)$，则非线性层带来的有效秩非降，且满足

$$\frac{\mathrm{er}_2(K_\phi(C))}{\mathrm{er}_2(C)}\ \ge\ 1+\gamma_\phi\frac{\Psi(C)}{\|C\|_F^2}.$$

含义是：只要相关系数落在 $(0,1)$ 之间就提供正的势 $\Psi(C)>0$，非线性会"消耗"它来增秩，增速由 $\gamma_\phi\in[0,1]$ 控制。张力恰恰从这里冒出来：

- **冻结单元的成因**：$\gamma_\phi$ 随饱和参数单调——ReLU 有效偏置越负、tanh 增益越大，$\gamma_\phi$ 越大。于是"追求特征多样性（高去相关）"反过来产生把单元推向导数消失区的压力，**想恢复秩的训练同时在制造死亡单元**。
- **克隆单元的成因**：神经坍缩（neural collapse）是公认的训练终点，类内方差消失、类均值构成单纯形/ETF、特征塌到低秩子空间。定理预测：要让秩稳定（比值 ≈1）同时保留非线性（$\gamma_\phi>0$），必须 $\Psi(C)\to 0$，这逼着相关系数收敛到 $\{0,\pm 1\}$——即正交子空间 + 克隆单元，**正好就是 LoP 流形的几何**。

作者把这归为"富（Rich）/特征学习"区特有的病理：让深网学到高效压缩表示的同一机制，最终把它困进低秩流形、损害未来适应力（"懒惰"/NTK 区因权重几乎不动反而保持高秩、避开了这个坑）。

**4. 缓解与逃逸：归一化预防、噪声/dropout/持续反传打破对称性**

既然知道了成因，解药就有了针对性，且**预防和补救是两套逻辑**。预防靠**归一化**（BN/LN）：通过标准化预激活统计量，让激活保持在动态非线性区，避免漂进饱和区；即便带可学习仿射参数 $(\gamma,\beta)$，它们通常也把预激活维持在"健康"范围。归一化会把表示的 Gram 矩阵偏向等距（单位阵），从而抵抗与 LoP 相伴的秩坍缩，实验中显著维持更高有效秩、抑制死亡/重复单元。

补救则要靠**打破对称的扰动**：流形一旦真的形成（大量冻结或克隆已既成事实），归一化这种"前摄"手段往往不够（它打不破已建立的完美克隆）。但若 LoP 流形是不稳定的/鞍状的，扰动能给优化器找到逃逸方向。Noisy SGD 在梯度上加（与梯度范数成比例的）高斯噪声，使克隆单元的反传变得不对称、参数缓慢分化；Dropout 随机置零激活，让不同克隆在不同掩码下分别激活，前向后向都不对称。实验里 MLP 上**单步、相对梯度范数仅 0.01 的噪声**就足以启动逃逸（噪声越大逃得越快），但 ViT 上即便逃出也走不远。作者特别提醒：扰动的作用**依情境而定**——dropout 在人工诱导的克隆里能打破对称，但在持续学习的 bit-flipping 任务里可能反而阻碍新知识巩固、加剧遗忘。

## 实验关键数据

这是一篇理论论文，实验以数值模拟**验证理论预言**为主（多为曲线图，无传统 SOTA 对比表）。下面把核心定性结论整理成表。

### 主实验：症状随持续学习同步涌现
在 Tiny ImageNet 派生的 40 个 5 类任务序列上对 MLP/CNN/ResNet/ViT 做持续训练（Fig 3.1 / 3.2），观察到性能下降与 LoP 症状**同步发生**：

| 架构 | 主导症状 | 与训练精度的关系 | 有效秩 |
|------|----------|------------------|--------|
| MLP | 死亡单元比例↑ | 精度随死亡单元增多而下降 | 同步退化 |
| CNN | 死亡 / 重复单元↑ | 精度下降伴随单元退化 | 同步退化 |
| ResNet | 重复单元↑ | 精度下降 | 同步退化 |
| ViT | 重复单元比例↑（最明显） | 精度下降 | 同步退化 |

结论与 Theorem 2.1/3.1 一致：性能退化总是和死亡/重复单元涌现、表示多样性下降**并发**，两条路径（克隆、冻结）都被观测到。

### 克隆与逃逸实验（Fig 2.1，MLP）
先训基模型，再"加倍"扩展出激活完全相同的克隆块，继续训练：

| 优化设置 | 克隆 R² | 是否逃出克隆流形 |
|----------|---------|------------------|
| 克隆 + SGD | 维持 ≈1（困住） | 否 |
| 克隆 + Adam | 维持高位（困住） | 否（验证 Remark 2.4） |
| 克隆 + Noisy SGD | R² 下降 | 是 |
| 克隆 + Dropout | R² 下降 | 是 |

克隆 R² 衡量块内单元激活被块均值解释的方差比例（1=完美克隆，0=无相关）。Adam 尽管与 SGD 机制差异大，仍逃不出流形，精确印证了理论。

### 干预与恢复

| 干预 | 现象 | 机制 |
|------|------|------|
| BN / LN（含/不含仿射） | 全程维持更高有效秩，抑制死亡/重复单元 | 标准化预激活、Gram 偏向等距 |
| SGD → CBP 切换（bit-flipping，5M 样本，后半切 CBP） | 秩回升、在线训练损失回落，塑性被找回 | 持续注入随机性打破对称 |
| 模型规模↑ | SGD 与 CBP 差距被放大 | 规模可能加剧 LoP 症状 |

### 关键发现
- **所有梯度类优化器（SGD/动量/Adam）都被克隆流形困住**，唯一可能破坏对称的是 weight decay——说明陷阱来自梯度动力学的结构性对称，而非某个优化器的偏好。
- **逃逸难度依架构和流形曲率而定**：MLP 极小噪声即可逃，ViT 逃出后却走不远，提示不同流形的法向曲率（稳定性）差异巨大。
- **预防 ≠ 补救**：归一化能阻止流形形成，却打不破已建立的完美克隆；后者要靠噪声/CBP。而 dropout 的作用在持续学习里可能反成负担。

## 亮点与洞察
- **把"学不动"翻译成几何不可逆性**：用"梯度处处与流形相切"这一条相切条件，把模糊的塑性丧失变成可证明的拓扑陷阱，并区分出"与数据分布无关"的功能性 LoP——这是全文最漂亮的概念跃迁。
- **equitability 推广很关键**：把克隆从"权重严格相等"放宽到"等行/列和"，意味着现实中大量"近似冗余但权重不完全相同"的结构其实也是陷阱，解释了为什么 LoP 在真实训练里如此普遍且顽固。
- **秩-塑性张力是反直觉的好结论**：低秩压缩、神经坍缩这些被当作"泛化友好"的好东西，被证明正是把网络推进陷阱的力；它把静态泛化和动态适应放到了对立面，给持续学习一个明确指引——必须主动保留/再生表示多样性。
- **跨领域桥接**：把模型压缩里研究的"单元克隆"和持续学习里的 LoP 用同一套定理连起来，提示 CBP、noisy backprop 这类工具可能反向用于模型扩展/逃逸克隆态。

## 局限与展望
- **只覆盖线性/仿射 LoP 流形**：作者明说非线性 LoP 流形是否存在、是否在实际训练中出现，仍是开放问题——离散更新在弯曲流形上可能逃逸，理论保证只对仿射情形成立。
- **稳定性分析缺位**：流形是稳定、不稳定还是鞍状，决定了能否逃以及逃逸代价（法向曲率近平的不稳定流形可能需要巨大扰动或大量步数）。论文承认对各类流形的稳定性条件、以及哪种架构/数据偏向哪类流形，都还没系统刻画。
- **"恢复后能否真正复原"未解**：模型从克隆态被噪声/dropout 救回后，能否像新初始化那样有效探索参数空间、找到同样可泛化的解？这关乎补救是不是"治标"。
- **干预效果情境依赖**：dropout 在人工克隆里有效、在 bit-flipping 持续学习里可能有害，说明缺乏一个普适的塑性维持策略——这既是局限也是未来方向。

## 相关工作与启发
- **vs 症状学解释（Nikishin / Sokar / Lyle 等）**：他们把 LoP 归因于权重爆炸、死亡单元、NTK 低秩等可观测症状；本文从机制上解释这些症状为何**持久不可逆**——它们是 LoP 流形的外在表现，而非根因。
- **vs 奇异点 / 不变集分析（Fukumizu & Amari 2000；Chen et al. 2023 Stochastic Collapse）**：前者要求克隆单元权重严格相等才构成奇异点/不变集；本文用 equitability 把这一类大幅推广，并把"塑性丧失"明确接到这条几何谱系上。
- **vs Continual Backprop（Dohare et al. 2024）**：CBP 是经验性的持续注入随机性以维持塑性；本文为"为什么注入噪声能逃逸"提供了动力系统层面的解释（打破流形的切向约束/对称），并把 CBP 放进"补救已成形陷阱"的角色里。
- **启发**：低秩/简洁性偏好在静态任务是优点、在持续学习是隐患，提示设计持续学习算法时应显式加入"维持/再生表示秩"的目标；模型压缩与持续学习这两条本来分离的研究线，可在 LoP 流形框架下互相借工具。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 把塑性丧失重定义为不变流形上的拓扑陷阱，并用 equitability 推广克隆流形，视角和工具都很新
- 实验充分度: ⭐⭐⭐⭐ 跨 MLP/CNN/ResNet/ViT 验证了理论预言，但以曲线图/定性验证为主，缺少与现有缓解方法的系统量化对比
- 写作质量: ⭐⭐⭐⭐⭐ 定义—机制—成因—解药的链条清晰，定理陈述与直觉解释配合得当
- 价值: ⭐⭐⭐⭐⭐ 为持续学习/终身学习的核心障碍给出可证明的数学刻画，并指明"主动保留表示多样性"的设计方向

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICLR 2026\] Learning Correlated Reward Models: Statistical Barriers and Opportunities](learning_correlated_reward_models_statistical_barriers_and_opportunities.md)
- [\[ICLR 2026\] PAC-Bayes Bounds for Cumulative Loss in Continual Learning](pac-bayes_bounds_for_cumulative_loss_in_continual_learning.md)
- [\[ICLR 2026\] Understanding the Dynamics of Forgetting and Generalization in Continual Learning via the Neural Tangent Kernel](understanding_the_dynamics_of_forgetting_and_generalization_in_continual_learnin.md)
- [\[ICLR 2026\] Towards a Theoretical Understanding of In-Context Learning: Stability and Non-i.i.d. Generalisation](towards_a_theoretical_understanding_of_in-context_learning_stability_and_non-iid.md)
- [\[ICLR 2026\] Understanding In-Context Learning on Structured Manifolds: Bridging Attention to Kernel Methods](understanding_in-context_learning_on_structured_manifolds_bridging_attention_to_.md)

</div>

<!-- RELATED:END -->
