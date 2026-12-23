---
title: >-
  [论文解读] Closed-Form Linear-Probe Dataset Distillation for Pre-Trained Vision Models
description: >-
  [NeurIPS 2026][模型压缩][数据集蒸馏] 针对预训练冻结特征下的线性探测场景，本文提出闭式线性探测数据集蒸馏（CLP-DD），利用样本空间核岭回归精确求出合成集诱导的闭式分类器，并将其作为特征空间类锚点，在无数据增强和内层展开的情况下逼近或超越轨迹匹配方法，同时实现约 14 倍加速与内存下降至八分之一。
tags:
  - "NeurIPS 2026"
  - "模型压缩"
  - "数据集蒸馏"
  - "线性探测"
  - "闭式解求解器"
  - "类锚点交叉熵"
  - "预训练视觉模型"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/model_compression/closed_form_linear_probe_dataset_distillation_for_pre_trained_vision_models/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/model_compression/closed_form_linear_probe_dataset_distillation_for_pre_trained_vision_models/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Closed-Form Linear-Probe Dataset Distillation for Pre-Trained Vision Models

**会议**: NeurIPS 2026  
**arXiv**: [2605.07194](https://arxiv.org/abs/2605.07194)  
**领域**: 模型压缩  
**关键词**: 数据集蒸馏, 线性探测, 闭式解求解器, 类锚点交叉熵, 预训练视觉模型  
**网页版**: [https://papernotes.org/NeurIPS2026/model_compression/closed_form_linear_probe_dataset_distillation_for_pre_trained_vision_models/](https://papernotes.org/NeurIPS2026/model_compression/closed_form_linear_probe_dataset_distillation_for_pre_trained_vision_models/)  

## 一句话总结
针对预训练冻结特征下的线性探测场景，本文提出闭式线性探测数据集蒸馏（CLP-DD），利用样本空间核岭回归精确求出合成集诱导的闭式分类器，并将其作为特征空间类锚点，在无数据增强和内层展开的情况下逼近或超越轨迹匹配方法，同时实现约 14 倍加速与内存下降至八分之一。

## 研究背景与动机
在大规模预训练视觉模型（如 CLIP、DINOv2、MoCo-v3 和 EVA-02）主导下游迁移学习的背景下，冻结骨干网络并仅训练顶层线性分类头（Linear Probing）已成为极为通用的轻量化适配范式。伴随骨干网络规模的急剧扩大，传统面向从头训练网络（from-scratch）的全网络数据集蒸馏（Dataset Distillation）带来了难以承受的反复前向与反向传播计算负担。因此，探索在冻结特征空间下进行高效数据集蒸馏，将海量训练数据压缩为极小规模的合成集（如每个类别仅 1 张图像，IPC=1），成为推动蒸馏技术向大规模实际场景落地的关键方向。

然而，现有适用于该场景的蒸馏方法存在显著的结构性计算冗余。以线性梯度匹配（LGM）为代表的轨迹匹配方法，仍需沿着内层线性探测器的更新轨迹显式展开多步迭代优化，并极度依赖可微孪生数据增强（DSA）来稳定元梯度，这带来了沉重的显存开销与缓慢的训练耗时；另一方面，经典的闭式核方法（如 KIP、FRePo）虽然避免了内层轨迹展开，但其设计初衷是逼近无限宽神经网络的非凸训练动态，依赖神经正切核（NTK）近似。事实上，在骨干网络参数固定的线性探测设定下，特征提取器是静态的，内层探测器本质上是一个强凸的岭回归优化问题，其闭式解直接由冻结特征与其样本协方差严格决定，根本不需要复杂的内层展开，更无需任何 NTK 无穷宽假设。

本文的切入角度是充分挖掘冻结特征下线性探测自带的代数解析特性：在低 IPC 场景下，合成样本总数 $N$ 远小于特征维度 $d$，原本高维特征协方差求逆可以通过 Push-through 恒等式转换为小维度的样本 Gram 矩阵闭式求解。然而，若将该闭式内层解直接与常规核岭回归的均方误差（MSE）外层目标结合，其蒸馏性能会大幅落后于轨迹匹配方法，因为 MSE 在所有类别维度上均等惩罚与独热编码的二阶偏差，无法精准建模分类决策面的相对分离度。**核心 idea：将冻结特征线性探测转化为样本空间精确核岭回归闭式解，并将其作为特征空间可微的类锚点代入带温度系数的 softmax 交叉熵外层目标中，以完全闭式、免展开、免 DSA 的纯代数形式实现判别式数据集蒸馏。**

## 方法详解

### 整体框架
CLP-DD 采用双层优化解耦架构，将内层模型适配与外层合成图像更新彻底分离。在内层，利用当前合成图像的冻结特征建立带岭正则的线性探测目标，并通过样本空间核岭回归直接求出全局唯一最优解 $W^*$，省去了传统方法中的分类头初始化、学习率调整与内层迭代步数展开；在外层，将求得的闭式分类头权重矩阵的各列视为特征空间中的动态类别锚点，将一批真实的冻结特征投影到这些锚点上，计算带温度调节的 softmax 交叉熵损失，最后通过自动微分穿透闭式求解器与冻结骨干网络，直接将元梯度反传并更新合成图像的像素。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入：合成图像集 S_syn 与真实批次 S_real"] --> B["冻结骨干特征提取<br/>X_syn = ϕ(S_syn), X_real = ϕ(S_real)"]
    B --> C["样本空间核岭回归求解器<br/>计算 K_syn 并闭式求解 W* = X_syn^T (K_syn + λ I_N)^(-1) Y_syn"]
    C --> D["外层类锚点判别目标<br/>真实特征与各类别锚点计算温度缩放交叉熵 L_meta"]
    D --> E["穿透求解器的闭式梯度流<br/>解析微分逆矩阵 d(A^(-1)) 协同冻结骨干雅可比回传像素"]
    E --> F["输出：优化后的蒸馏合成图像 S_syn"]
```

### 关键设计

**1. 样本空间核岭回归求解器：规避特征高维求逆与内层展开**
传统在冻结特征上做线性探测时，标准的岭回归最优解为 $W^* = (X_{\mathrm{syn}}^\top X_{\mathrm{syn}} + \lambda I_d)^{-1} X_{\mathrm{syn}}^\top Y_{\mathrm{syn}}$，这需要对 $d \times d$ 的特征协方差矩阵求逆（例如 ViT-B 特征维度 $d=768$）。在极低 IPC 设定下，合成集样本总量 $N = C \times \mathrm{IPC}$ 往往远小于 $d$（例如 ImageNet-100 在 IPC=1 时 $N=100 \ll 768$）。为消除内层多步梯度下降迭代轨迹的显存占用与误差累积，本文利用 Push-through 矩阵恒等式，将内层解严格重构为对偶的样本空间核形式：
$$W^* = X_{\mathrm{syn}}^\top (X_{\mathrm{syn}} X_{\mathrm{syn}}^\top + \lambda I_N)^{-1} Y_{\mathrm{syn}} = X_{\mathrm{syn}}^\top (K_{\mathrm{syn}} + \lambda I_N)^{-1} Y_{\mathrm{syn}}$$
其中 $K_{\mathrm{syn}} = X_{\mathrm{syn}} X_{\mathrm{syn}}^\top \in \mathbb{R}^{N \times N}$ 为合成样本在冻结特征空间的 Gram 矩阵。该设计将矩阵求逆的维度开销从特征维度 $d$ 转移至极小的合成样本数 $N$，不仅数值稳定且具有严格的解析唯一性，完美等价于内层梯度下降收敛至无穷步的稳态，彻底消除了未展开内层可能引入的截断误差。

**2. 外层类锚点判别目标：弥合 MSE 与下游分类任务的语义鸿沟**
若直接将闭式求解器与从头训练时代的核方法（如 KIP）一样搭配外层均方误差（MSE）目标，蒸馏效果会大幅下滑。这是因为 MSE 强行让网络在各个维度拟合 $0$ 和 $1$ 的绝对离散目标，对已经正确分类但在模长上产生偏差的样本施加不必要的惩罚，无法契合下游真实线性探测对相对类别边界的决策需求。为此，CLP-DD 将闭式求解得到的分类器权重列向量 $w_j^*$ 视为特征空间中代表各类的判别锚点，并在采样的类均衡真实特征批次 $X_{\mathrm{real}}$ 上构建带温度系数 $\tau$ 的类锚点交叉熵损失：
$$\mathcal{L}_{\mathrm{meta}} = -\frac{1}{M} \sum_{i=1}^M \log \frac{\exp(x_{\mathrm{real},i}^\top w_{y_i}^* / \tau)}{\sum_{j=1}^C \exp(x_{\mathrm{real},i}^\top w_j^* / \tau)}$$
该目标驱动真实样本与其所属类别的合成锚点高度对齐，同时推开竞争类别的锚点，直接针对 softmax 决策规则进行优化，使合成图像生成的特征不仅保留类内代表性，更能主动向类间决策边界迁移。

**3. 穿透求解器的闭式梯度流：高效无状态的反向传播机制**
由于内层解 $W^*$ 以矩阵逆运算显式表达，反向传播无须像传统元学习或轨迹匹配方法那样缓存前向各步的中间激活状态。根据矩阵求导法则，记正规化 Gram 矩阵为 $A = K_{\mathrm{syn}} + \lambda I_N$，其微分具有紧凑形式 $\mathrm{d}(A^{-1}) = -A^{-1} (\mathrm{d}A) A^{-1}$。结合上游交叉熵关于分类头的梯度 $G = \frac{\partial \mathcal{L}_{\mathrm{meta}}}{\partial W^*} = \frac{1}{M\tau} X_{\mathrm{real}}^\top (\Pi - T)$，梯度经由代数解析链直接推导回合成特征 $X_{\mathrm{syn}}$：
$$\nabla_{X_{\mathrm{syn}}} \mathcal{L}_{\mathrm{meta}} = P G^\top - S X_{\mathrm{syn}} G P^\top X_{\mathrm{syn}} - P G^\top X_{\mathrm{syn}}^\top S X_{\mathrm{syn}}$$
其中 $S = A^{-1}$，$P = A^{-1} Y_{\mathrm{syn}}$。最终结合冻结特征提取器的输入雅可比矩阵 $J_\phi(\mathcal{S}_{\mathrm{syn}})$，直接更新合成图像的像素空间。整个优化过程完全是无状态单步代数求导，计算与内存效率达到理论极值。

### 损失函数 / 训练策略
蒸馏过程中，骨干网络参数严格冻结，每个类别随机初始化合成图像，在 $224 \times 224$ 分辨率下迭代优化 4,000 轮。每次迭代从真实数据集中动态抽取类均衡批次（默认每个类别 $B=4$ 个真实样本）。合成图像采用 Adam 优化器，初始学习率设为 0.05 并配合余弦退火策略；默认岭正则系数 $\lambda = 0.1$，外层温度系数 $\tau = 0.07$。整个蒸馏流程仅采用基础的随机裁剪与高斯噪声注入，坚决摒弃了耗时的可微孪生增强（DSA）。在蒸馏完成后，重新随机初始化下游线性探测头，在冻结特征上仅利用合成数据训练 500 个 epoch（学习率 0.01）并在测试集上评测分类准确率。

## 实验关键数据

### 主实验
在 ImageNet-100 与大规模 ImageNet-1K 基准上，针对 DINOv2、MoCo-v3、CLIP 和 EVA-02 四种代表性预训练 ViT-B 骨干网络，在极端低样本设定（IPC=1）下进行全面评测（三次独立运行的均值 $\pm$ 标准差）：

| 数据集 | 方法 | DINOv2 | MoCo-v3 | CLIP | EVA-02 | 平均准确率 (%) |
|---|---|---|---|---|---|---|
| ImageNet-100 | Random | 74.8±2.6 | 61.3±2.6 | 57.6±1.5 | 64.4±2.5 | 64.5±2.5 |
| ImageNet-100 | Centroid | 86.9±0.3 | 77.7±0.1 | 77.1±0.1 | 80.9±0.2 | 80.6±0.2 |
| ImageNet-100 | Neighbor | 86.0±0.2 | 77.1±0.2 | 67.8±0.2 | 78.8±0.1 | 77.4±0.2 |
| ImageNet-100 | LGM (w/o DSA) | 82.6±0.2 | 59.5±0.5 | 58.4±0.3 | 73.9±0.2 | 68.6±0.4 |
| ImageNet-100 | **CLP-DD (本文)** | **89.2±0.1** | **83.9±0.1** | **79.2±0.1** | **87.6±0.0** | **85.0±0.1** |
| ImageNet-100 | LGM w/ DSA | 91.4±0.1 | 83.3±0.1 | 84.6±0.1 | 88.6±0.1 | 87.0±0.1 |
| ImageNet-100 | Full dataset | 95.1±0.1 | 89.3±0.2 | 92.4±0.0 | 94.0±0.1 | 92.7±0.1 |
| ImageNet-1K | Random | 50.3±0.5 | 38.7±0.5 | 31.7±0.4 | 37.7±0.6 | 39.6±0.5 |
| ImageNet-1K | Centroid | 69.5±0.0 | 57.4±0.1 | 53.8±0.1 | 58.0±0.0 | 59.6±0.1 |
| ImageNet-1K | Neighbor | 67.7±0.1 | 56.3±0.1 | 38.7±0.1 | 50.0±0.1 | 53.2±0.1 |
| ImageNet-1K | LGM w/ DSA | 75.0±0.1 | 63.2±0.0 | 62.9±0.0 | 70.3±0.1 | 67.8±0.1 |
| ImageNet-1K | **CLP-DD (本文)** | **75.6±0.1** | **63.4±0.1** | 62.4±0.1 | **71.2±0.1** | **68.3±0.1** |
| ImageNet-1K | Full dataset | 83.0±0.1 | 76.5±0.0 | 78.7±0.0 | 81.7±0.0 | 80.0±0.1 |

### 消融实验与效率对比

**1. 外层目标类型消融（ImageNet-100, IPC=1）**
验证类锚点交叉熵（CA）相比传统均方误差（MSE）的性能增益：

| 配置 / 方法 | DINOv2 | MoCo-v3 | CLIP | EVA-02 | 平均准确率 (%) | 说明 |
|---|---|---|---|---|---|---|
| LGM (无 DSA 基线) | 82.6±0.2 | 59.5±0.5 | 58.4±0.3 | 73.9±0.2 | 68.6±0.4 | 传统梯度匹配 |
| CLP-DD w/o CA (采用 MSE) | 88.3±0.0 | 82.1±0.1 | 74.1±0.1 | 84.1±0.1 | 82.1±0.1 | 闭式求解配合 MSE 损失 |
| **CLP-DD 完整模型 (采用 CA)** | **89.2±0.1** | **83.9±0.1** | **79.2±0.1** | **87.6±0.0** | **85.0±0.1** | 闭式求解配合类锚点交叉熵 |

**2. 运行效率与显存对比（ImageNet-100, DINOv2, 单张 RTX 5090）**

| 方法 | 单步迭代耗时 | 峰值显存占用 | 最终测试准确率 (%) |
|---|---|---|---|
| LGM w/ DSA | 57.49 s | 19,320 MB | 91.4±0.1 |
| LGM (无 DSA) | 4.25 s | 2,334 MB | 82.6±0.2 |
| **CLP-DD (本文)** | **4.07 s** | **2,361 MB** | **89.2±0.1** |

### 关键发现
- **闭式求解完全碾压免增强的轨迹匹配**：在不使用 DSA 增强的前提下，CLP-DD 在 ImageNet-100 上平均准确率达到 85.0%，较无 DSA 的 LGM（68.6%）高出足足 16.4 个百分点；在 ImageNet-1K 全量千类数据上，CLP-DD 更是反超了依赖复杂 DSA 的 LGM，在 DINOv2（75.6% vs 75.0%）、MoCo-v3（63.4% vs 63.2%）和 EVA-02（71.2% vs 70.3%）上均取得优势。
- **类锚点交叉熵是性能释放的关键催化剂**：消融表明将外层损失由普通的 MSE 替换为类锚点交叉熵，在全部骨干网络上带来 2.9 个百分点的平均提点（82.1% 升至 85.0%），其中在对比学习模型 CLIP 上收益最为剧烈（+5.1%）。
- **极高的计算与内存性价比**：如效率对比表所示，CLP-DD 凭借样本空间核求解与免展开设计，单步耗时（4.07s）与显存占用（2.3GB）与基础 LGM 相当，相比 LGM w/ DSA 实现了约 14 倍的单步速度提升，并将显存需求压缩到了其八分之一以下。
- **几何表征向决策边界迁移**：PCA 可视化揭示，CLP-DD 蒸馏出的合成特征并未坍缩在类别的几何中心（Centroid），而是有组织地分布在不同类别的边缘交界处，证明其通过类锚点有效捕获了判别决策边界，而非仅仅拟合类内典型样本。

## 亮点与洞察
- **抓住结构特性以解析代数颠覆迭代优化**：敏锐地发现了冻结骨干网络下线性探测具备强凸特性与严格闭式解，利用 Push-through 恒等式将复杂内循环展开替换为小规模样本核逆运算，从根本上摆脱了内层微调轨迹展开的计算桎梏。
- **类锚点视角巧解核回归与分类对齐困境**：不仅将闭式解视作线性参数，更将分类器列权重抽象为特征空间的几何锚点，巧妙地通过有温度缩放的 softmax 交叉熵连接外层梯度，成功打破了经典核蒸馏（如 KIP）长久以来受制于 MSE 目标而难以匹敌梯度匹配的魔咒。
- **低成本扩展至大规模分类场景**：在千类别的 ImageNet-1K 极端压缩设定下，无需任何复杂可微数据增强即达到 SOTA 水平，为未来十万级以上大词表或多模态下游任务的轻量化数据集压缩提供了可复用的数学骨架。

## 局限与展望
- **强烈的骨干网络耦合性**：由于蒸馏过程深度绑定了选定冻结骨干的特征空间几何结构，所生成的合成图像高度特定于该编码器，跨不同骨干网络（Cross-backbone）迁移泛化能力较为有限。
- **受制于合成样本总数规模**：本文样本空间核变换的优势建立在低 IPC（$N \ll d$）的前提下。当扩展到极高 IPC（如 IPC $\ge 50$）时，样本 Gram 矩阵 $K_{\mathrm{syn}} \in \mathbb{R}^{N \times N}$ 的求逆复杂度将随 $N$ 的三次幂快速膨胀，届时需切换回特征空间原问题或引入分块近似解法。
- **未来方向**：探索跨预训练模型联合优化的不变性蒸馏特征空间，以及将闭式求解框架推广至带适配器（LoRA / Adapter）的部分参数微调场景。

## 相关工作与启发
- **vs LGM (Linear Gradient Matching)**：两者均针对冻结预训练自监督视觉模型，但 LGM 沿用传统的内层循环多步梯度展开与匹配，高度依赖 DSA 增强且计算开销庞大；CLP-DD 采用解析核岭回归解与类锚点外层目标，在免 DSA 的前提下以 14 倍速度和八分之一显存取得了更优的整体精度。
- **vs KIP / FRePo (核方法蒸馏)**：KIP 与 FRePo 针对从头训练网络，采用 NTK 线性化近似且普遍使用 MSE 损失；CLP-DD 明确了冻结特征下真实 Gram 矩阵即是精确核，完全无需无穷宽 NTK 近似，并通过创新的类锚点交叉熵克服了 MSE 在判别任务上的固有缺陷。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 巧妙抓住冻结特征线性探测的闭式解析机遇，提出样本核重构与类锚点外层优化，理论与算法兼具极高优雅度。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 4 种主流视觉大模型（自监督与多模态）、100 类与 1000 类 ImageNet，附带细致的消融、效率评测、长尾背景偏移测试及 PCA 可视化。
- 写作质量: ⭐⭐⭐⭐⭐ 结构清晰严密，数学推导完备自洽，对双层优化的几何意义与外层目标差异阐述极其透彻。
- 价值: ⭐⭐⭐⭐⭐ 显著降低了预训练模型数据蒸馏的算力门槛，以极低显存和极高速度刷新低 IPC 准确率基准，极具工程实用价值与理论启发性。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] C-LoRA: Continual Low-Rank Adaptation for Pre-trained Visual Models](c-lora_continual_low-rank_adaptation_for_pre-trained_visual_models.md)
- [\[NeurIPS 2026\] CORP: Closed-Form One-Shot Representation-Preserving Structured Pruning for Transformers](https://papernotes.org/NeurIPS2026/model_compression/corp_closed_form_one_shot_representation_preserving_structured_pruning_for_trans/)
- [\[AAAI 2026\] Compensating Distribution Drifts in Class-incremental Learning of Pre-trained Vision Transformers](../../AAAI2026/model_compression/compensating_distribution_drifts_in_class-incremental_learning_of_pre-trained_vi.md)
- [\[AAAI 2026\] From Parameter to Representation: A Closed-Form Approach for Controllable Model Merging](../../AAAI2026/model_compression/from_parameter_to_representation_a_closed-form_approach_for_controllable_model_m.md)
- [\[NeurIPS 2026\] DD-Ranking: Rethinking the Evaluation of Dataset Distillation](dd-ranking_rethinking_the_evaluation_of_dataset_distillation.md)

</div>

<!-- RELATED:END -->
