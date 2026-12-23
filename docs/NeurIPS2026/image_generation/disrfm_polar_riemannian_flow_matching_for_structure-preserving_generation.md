---
title: >-
  [论文解读] DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation
description: >-
  [NeurIPS 2026][图像生成][图域适应] 针对图域适应中无条件对抗混淆导致的拓扑结构退化与极大极小优化不稳定性，本文提出 DisRFM，在常曲率黎曼流形上构建测地极坐标分解，通过径向一维 Wasserstein 标定与置信度过滤的角度对齐实现极坐标端点正则化，并结合类条件极坐标流匹配在相容流形测地线上实现稳定的保结构几何传输。
tags:
  - "NeurIPS 2026"
  - "图像生成"
  - "图域适应"
  - "黎曼流匹配"
  - "测地极坐标"
  - "结构保持"
  - "极坐标解耦"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DisRFM: Polar Riemannian Flow Matching for Structure-Preserving Graph Domain Adaptation

**会议**: NeurIPS 2026  
**arXiv**: [2602.00656](https://arxiv.org/abs/2602.00656)  
**领域**: 图像生成  
**关键词**: 图域适应、黎曼流匹配、测地极坐标、结构保持、极坐标解耦  
**网页版**: [https://papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation/](https://papernotes.org/NeurIPS2026/image_generation/disrfm_polar_riemannian_flow_matching_for_structure-preserving_generation/)  

## 一句话总结
针对图域适应中无条件对抗混淆导致的拓扑结构退化与极大极小优化不稳定性，本文提出 DisRFM，在常曲率黎曼流形上构建测地极坐标分解，通过径向一维 Wasserstein 标定与置信度过滤的角度对齐实现极坐标端点正则化，并结合类条件极坐标流匹配在相容流形测地线上实现稳定的保结构几何传输。

## 研究背景与动机
图域适应（Graph Domain Adaptation, GDA）旨在将有标签源图域训练的分类模型迁移至无标签的目标图域。与标准特征分布偏移不同，图数据上的域偏移往往是语义属性与拓扑结构的双重偏移：不同域之间可能伴随图规模、节点度分布、模体模式、稠密度及社区结构的剧烈差异。传统的图域适应方法普遍在欧氏隐空间内采用对抗训练（通过判别器施加对抗 minimax 博弈）促使源域与目标域表征不可区分。然而，欧氏空间中的各向同性对齐忽略了度量尺度与方向的几何差异，导致语义与拓扑特征耦合在相同坐标轴中，无条件域混淆在抹除域差异的同时，极易破坏对目标任务判别至关重要的拓扑结构，产生严重的“结构退化”（Structural Degeneration）。

同时，对抗博弈在面临剧烈拓扑结构分布偏移时，极大极小训练极易产生振荡或病态梯度，导致训练过程发生“优化不稳定性”（Optimization Instability）。这揭示出图域适应的核心矛盾：简单的全域无条件混淆会抹杀标签相关的图结构信息，但图结构本身通常呈现出复杂的层级树状或非欧氏关系，在平坦的欧氏空间中难以无失真地容纳。要实现可靠的图迁移，模型必须避免粗暴的无条件对抗对齐，转而在尊重图固有几何特性的前提下，在语义与拓扑相容的局部流形区域之间执行连续、受控的几何传输。

针对上述困境，本文从表示几何与连续最优传输的视角出发，将图表征嵌入至常曲率黎曼流形中，并利用测地极坐标将表征分解为对拓扑尺度敏感的径向分量（半径）与尺度归一化的角度方向分量。**核心 idea：利用常曲率黎曼流形的测地极坐标将图表征解耦为拓扑代理（半径）与类别语义（角度），通过一维 Wasserstein 径向标定与置信度过滤的角度对齐正则化端点，并利用拓扑条件化的极坐标黎曼流匹配替代对抗博弈，在保持度量耦合的测地线上实现保结构的平滑跨域传输。**

## 方法详解

### 整体框架
DisRFM 的核心流程包含表征流形编码、极坐标端点正则化（Polar Endpoint Regularization）与拓扑条件化极坐标流匹配（Topology-Conditioned Polar Flow Matching）三大协同模块。首先，输入图经由双曲/常曲率图卷积编码器映射至常曲率流形 $\mathcal{M}_c$，并在原点切空间展开为测地极坐标 $(r, \mathbf{u})$。随后，在端点处，径向正则化校准拓扑尺度，角度正则化利用源分类器原型对齐语义方向；在传输阶段，通过计算综合测地距离、径向差、角度距离和置信度的传输代价构建类别内熵正则最优传输耦合，沿测地插值轨迹通过解耦的径向/角度速度回归监督连续流匹配矢量场，最终联合源域任务损失完成稳定端到端训练。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["源域与目标域输入图<br/>G_S, G_T"] --> B["常曲率流形编码器 HGCN<br/>投影至 M_c 并求切空间极坐标 (r, u)"]
    B --> C["极坐标端点正则化<br/>径向一维 Wasserstein 标定 + 置信度过滤角度对齐"]
    B --> D["类别条件极坐标耦合<br/>结合流形/径向/角度/置信度代价构建 Sinkhorn 传输方案"]
    D --> E["测地插值与极坐标流匹配<br/>沿测地线计算解析速度并回归度量校正的极坐标矢量场"]
    C --> F["联合优化目标<br/>L_task + λ1 L_rad + λ2 L_ang + λ3 L_FM"]
    E --> F
```

### 关键设计

**1. 常曲率流形极坐标分解与端点正则化：解耦拓扑尺度与类别方向**

传统欧氏对齐将特征的模长与朝向混杂在一起，导致对齐域分布时误伤拓扑特异性。DisRFM 借助常曲率黎曼流形 $\mathcal{M}_c$ 在原点测地正规邻域内的极坐标分块度量：
$$ds^2 = dr^2 + S_c(r)^2 d\Omega^2, \quad S_c(r) = \begin{cases} \sin(\sqrt{c}r)/\sqrt{c}, & c>0 \\ r, & c=0 \\ \sinh(\sqrt{-c}r)/\sqrt{-c}, & c<0 \end{cases}$$
将切空间表征 $\mathbf{v} = \operatorname{Log}_{\mathbf{0}}^c(\mathbf{z})$ 分解为测地半径 $r = \|\mathbf{v}\|_{g_o}$ 和单位切向量 $\mathbf{u} = \mathbf{v}/\|\mathbf{v}\|_2$。半径 $r$ 作为图规模与复杂度的标量代理，采用一维 Wasserstein 距离对源域与目标域的分位数排序统计量进行边际对齐：
$$\mathcal{L}_{rad} = \frac{1}{B}\sum_{k=1}^B \left|\mathcal{R}_S[k] - \mathcal{R}_T[k]\right|$$
对于角度方向 $\mathbf{u}$，利用源分类器原型 $\mathbf{w}_k$ 计算余弦相似度进行尺度归一化的语义对齐；同时引入阈值掩码 $M_i = \mathbb{I}(\max_k p(k|\mathbf{v}_T^{(i)}) > \zeta)$ 过滤不确定伪标签，并以半径作为软可靠度衰减因子 $\alpha_i = \exp(-\tau r_T^{(i)})$，避免边缘复杂图引入伪标签确认偏差：
$$\mathcal{L}_{ang} = \frac{\sum_{i=1}^B M_i \cdot \alpha_i \cdot \ell_{ce}(\gamma \cdot \mathbf{s}_i, \hat{y}_i)}{\sum_{i=1}^B M_i \cdot \alpha_i + \epsilon}$$
理论证明（Theorem 2），在极坐标黎曼度量下，纯径向损失与纯角度损失的第一阶梯度在流形内积意义下严格正交（$\langle \nabla_g \mathcal{L}_{rad}, \nabla_g \mathcal{L}_{ang} \rangle_g = 0$），极大降低了多任务对齐时的梯度相互干扰。

**2. 类别相容的停止极坐标耦合：构建语义与结构对齐的源-目标配对**

在流匹配传输之前，必须确定源域图与目标域图之间有物理意义的配对关系。传统无条件匹配容易跨类别或跨结构形态盲目混合。DisRFM 在每个类别 $y$ 的候选集内定义归一化极坐标传输代价：
$$C_{ij}^{(y)} = \widetilde{d}_{\mathcal{M}_c}(z_i^S, z_j^T)^2 + |\widetilde{r}_i^S - \widetilde{r}_j^T|^2 + \widetilde{d}_{\mathbb{S}}(u_i^S, u_j^T)^2 - \log(\rho_j + \epsilon)$$
其中各项分别通过批内均值与方差进行 z-score 归一化（通过 stop-gradient 操作固定统计量），实现流形局部邻近、拓扑尺度相近、语义朝向一致及高置信度优先的统一评价，无需额外手工超参数配比。随后通过熵正则化 Sinkhorn 求解最优传输方案 $\pi_y^\star$，并在梯度反向传播时应用 $\operatorname{sg}(\pi_B)$，阻断复杂 Sinkhorn 迭代展开产生的数值不稳定梯度。

**3. 度量校正的极坐标黎曼流匹配：沿测地线实现稳定速度场回归**

为了彻底摆脱 GAN 式判别器带来的极大极小振荡，DisRFM 采用流匹配（Flow Matching）提供直接的几何矢量场回归监督。对于耦合对 $(\mathbf{z}_i^S, \mathbf{z}_j^T) \sim \operatorname{sg}(\pi_B)$，构建等速测地插值 $\mathbf{z}_t = \operatorname{Exp}_{\mathbf{z}_i^S}^c(t \operatorname{Log}_{\mathbf{z}_i^S}^c(\mathbf{z}_j^T))$，并推导出其解析瞬时测地速度 $\xi_t$ 的径向投影速度 $\dot{r}_t$ 与球面角速度 $\dot{u}_t$。参数化极坐标矢量场 $\mathbf{v}_\psi(\mathbf{z}_t, t) = a_\psi(\mathbf{z}_t, t)\partial_r + b_\psi(\mathbf{z}_t, t)$ 分别拟合这两项。根据极坐标度量张量，推导出度量校正的统一极坐标流匹配损失：
$$\mathcal{L}_{FM} = \mathbb{E}_{t, (\mathbf{z}_i^S, \mathbf{z}_j^T)}\left[ |a_\psi(\mathbf{z}_t, t) - \dot{r}_t|^2 + S_c(r_t)^2 \|b_\psi(\mathbf{z}_t, t) - \dot{u}_t\|_{\mathbb{S}}^2 \right]$$
该损失显式包含常曲率扭曲因子 $S_c(r_t)^2$，将流形几何内嵌于速度场优化中，保证了学习到的传输轨迹能够严格贴合黎曼测地线并保持流形完整性。

### 损失函数与训练策略
模型采用多任务联合端到端优化，总损失函数定义为：
$$\mathcal{L}_{total} = \mathcal{L}_{task} + \lambda_1 \mathcal{L}_{rad} + \lambda_2 \mathcal{L}_{ang} + \lambda_3 \mathcal{L}_{FM}$$
其中 $\mathcal{L}_{task}$ 为源域有监督交叉熵分类损失（在切空间基于全体特征计算，保持全局判别力）。实验默认设定平衡系数 $\lambda_1 = \lambda_2 = \lambda_3 = 0.1$，曲率 $c = -1.0$（双曲流形 $\mathbb{H}^n$），伪标签置信度阈值 $\zeta = 0.7$。优化器选用 Adam，学习率 $1\times 10^{-4}$，隐藏层维度 128，骨干网络采用 3 层 HGCN（搭配 GIN 消息传递聚合）。

## 实验关键数据

### 主实验
论文在节点密度偏移、边密度偏移及特征分布偏移等多种基准场景下进行广泛评测。表 1 展示了 Mutagenicity 数据集在拓扑偏移下，以及 6 个分子/蛋白质生物数据集在特征偏移下的分类准确率对比。

| 方法类型 | 方法 | 节点偏移 M0→M1 | 节点偏移 M0→M3 | 边偏移 M0→M1 | 边偏移 M0→M3 | 特征偏移 P→D | 特征偏移 B→BM |
|---|---|---|---|---|---|---|---|
| 图核 | WL subtree | 34.3 | 52.7 | 34.4 | 52.7 | 43.0 | 51.3 |
| 传统 GNN | GCN | 64.1±1.4 | 56.9±2.1 | 66.3±1.7 | 56.0±1.4 | 48.9±2.0 | 48.7±2.0 |
| 传统 GNN | GIN | 66.5±2.1 | 53.7±1.7 | 67.1±1.7 | 55.4±1.9 | 57.3±2.2 | 49.9±2.4 |
| 欧氏 GDA | DEAL | 77.1±0.9 | 60.3±1.1 | 76.6±1.6 | 60.2±2.1 | 61.7±2.0 | 52.4±2.9 |
| 欧氏 GDA | SGDA | 77.5±0.6 | 65.5±0.8 | 75.9±1.6 | 64.4±0.4 | 48.3±2.0 | 50.3±2.1 |
| 欧氏 GDA | GAA | 79.3±1.2 | 65.6±1.3 | 77.5±1.2 | 66.5±1.3 | 62.4±0.6 | 57.2±3.3 |
| 流形 GDA | GeoAdapt | 76.9±1.5 | 60.1±1.3 | 75.5±1.2 | 60.5±0.6 | 63.1±1.2 | 57.5±2.7 |
| 本文方法 | DisRFM-$\mathbb{E}^n$ | 79.4±0.7 | 65.2±0.2 | 77.6±0.4 | 66.1±0.3 | 61.9±1.0 | 56.8±2.4 |
| 本文方法 | DisRFM-$\mathbb{S}^n$ | 79.7±0.7 | 65.9±0.9 | 78.0±0.5 | 68.2±1.0 | **63.8±1.2** | 57.5±1.8 |
| 本文方法 | DisRFM-$\mathbb{H}^n$ | **79.8±0.8** | **66.7±0.8** | **78.3±0.7** | **67.7±0.9** | 63.3±1.3 | **58.0±1.9** |

### 消融实验
为验证各模块设计对抑制结构退化与促进跨域传输的作用，作者在 Mutagenicity 数据集上对 4 种变体进行了双向迁移消融评测。

| 模型配置 | M0→M1 | M1→M0 | M0→M2 | M2→M0 | M0→M3 | M3→M0 | 说明 |
|---|---|---|---|---|---|---|---|
| DisRFM (Full) | **78.3** | **76.3** | **71.3** | **76.1** | **67.7** | **69.2** | 完整模型（双曲极坐标 + 流匹配） |
| w/o FM | 76.2 | 73.6 | 69.6 | 74.0 | 65.3 | 66.2 | 移除流匹配传输机制 |
| w/o RA | 76.9 | 74.4 | 70.7 | 73.9 | 66.1 | 67.1 | 移除径向 Wasserstein 标定损失 |
| w/o AA | 76.4 | 74.0 | 70.2 | 73.5 | 65.7 | 66.0 | 移除置信度过滤角度对齐损失 |
| w/o PE | 75.9 | 72.9 | 69.0 | 72.5 | 64.6 | 64.8 | 完全禁用极坐标解耦与端点约束 |

### 关键发现
- **极坐标解耦的关键性**：完全移除极坐标解耦（w/o PE）导致全场景性能剧烈下跌（例如 M0→M3 下降 3.1%），证实了各向同性欧氏对齐对图拓扑特异性的侵蚀作用。
- **流形曲率的选择优势**：双曲流形变体 DisRFM-$\mathbb{H}^n$ 在绝大多数（12 个场景中的 8 个）结构偏移任务上拔得头筹，表明负常曲率对图的层级组织结构具有优秀的归纳偏置；同时球面和欧氏变体也表现出强竞争力，证明极坐标流匹配框架本身的普适性。
- **因果干预分析的一致性**：在潜空间干预实验中，固定角度 $\mathbf{u}$ 缩放半径 $r$（0.5 倍至 2.0 倍）使得预测节点数从 30.77 单调上升至 32.67，而类别预测概率严格保持 68.52% 不变；固定半径 $r$ 线性插值角度 $\mathbf{u}$ 时，结构预测值稳定在 31.45，类别概率平滑翻转，充分证实极坐标在操作层面上达成了拓扑尺度与语义判别的高度分离。

## 亮点与洞察
- **将图的结构与语义操作性解耦在黎曼测地极坐标中**：利用原点测地距离 $r$ 捕捉拓扑复杂度，切向单位向量 $\mathbf{u}$ 承载归一化语义，巧妙规避了全局不可辨识的表征解耦难题，给出了清晰可控的几何操作界面。
- **以可微的度量校正流匹配完全替代对抗判别器**：将跨域迁移建模为流形上的测地传输初值问题，通过构造带有曲率形变因子 $S_c(r_t)^2$ 的速度回归损失，从根源上消除了对抗 minimax 训练的梯度振荡与不收敛。
- **理论推导完备自洽**：给出了无条件域混淆引发结构退化的严格全变差下界证明（Theorem 1），并建立了端点流形正交性定理与基于流匹配误差、伪标签噪声的目标域泛化风险上界（Theorem 6）。

## 局限与展望
- **固定常曲率的预设限制**：当前框架依赖全局固定的常曲率流形（如默认 $c=-1.0$），对于跨域过程中各局部子图曲率差异显著的异构网络，无法动态自适应调整局部曲率几何。
- **极坐标依赖原点的参考选择**：测地极坐标的展开严重依赖参考原点 $o$ 的选择，若图嵌入的中心发生整体漂移，极坐标半径与角度的语义指代可能会出现偏差。
- **未来方向**：作者指出可进一步探索数据驱动的局部自适应曲率学习，并将极坐标流匹配拓展至异构图域适应以及图生成扩散建模任务中。

## 相关工作与启发
- **vs DEAL / GAA 等欧氏对抗 GDA**：传统方法在平坦欧氏空间中使用判别器强行混淆源域与目标域特征，导致结构退化与优化动荡；DisRFM 在常曲率流形上采用极坐标解耦并以流匹配进行类相容测地传输，兼顾拓扑保留与稳定训练。
- **vs GeoAdapt / GOTDA 等流形域适应**：已有流形方法主要侧重于格拉斯曼流形或 Siegel 空间上的矩匹配/静态对齐，缺乏对图层次结构与传输轨迹的连续动力学建模；DisRFM 首次将黎曼流匹配与极坐标结构正则化深度结合。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 首次将测地极坐标分解与黎曼流匹配引入图域适应，优雅解决了拓扑侵蚀与对抗优化不稳定两大难题。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖节点/边密度及特征偏移等数十种迁移设定，包含消融、流形可视化、反事实干预与梯度稳定性分析。
- 写作质量: ⭐⭐⭐⭐⭐ 几何公式推导严谨自洽，论证逻辑环环相扣，从问题分析到理论界定与实验验证高度统一。
- 价值: ⭐⭐⭐⭐⭐ 为非欧氏几何图表征学习与连续流驱动的领域自适应提供了极具启发性的通用范式。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Learning Domain Trajectories with Flow Matching for Gradual Domain Adaptation](https://papernotes.org/NeurIPS2026/image_generation/learning_domain_trajectories_with_flow_matching_for_gradual_domain_adaptation/)
- [\[NeurIPS 2026\] Total Variation Rates for Riemannian Flow Matching](https://papernotes.org/NeurIPS2026/image_generation/total_variation_rates_for_riemannian_flow_matching/)
- [\[NeurIPS 2026\] LAFP: Preserving Latent Action Structure in Latent Policy Learning via Flow Matching](https://papernotes.org/NeurIPS2026/image_generation/lafp_preserving_latent_action_structure_in_latent_policy_learning/)
- [\[NeurIPS 2026\] Flowette: Flow Matching with Graphette Priors for Graph Generation](https://papernotes.org/NeurIPS2026/image_generation/flowette_flow_matching_with_graphette_priors_for_graph_generation/)
- [\[NeurIPS 2026\] Direct Product Flow Matching: Decoupling Radial and Angular Dynamics for Few-Shot Adaptation](https://papernotes.org/NeurIPS2026/image_generation/direct_product_flow_matching_decoupling_radial_and_angular_dynamics_for_few-shot/)

</div>

<!-- RELATED:END -->
