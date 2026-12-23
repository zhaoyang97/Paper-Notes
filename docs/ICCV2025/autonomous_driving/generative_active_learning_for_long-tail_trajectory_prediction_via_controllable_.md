---
title: >-
  [论文解读] Generative Active Learning for Long-tail Trajectory Prediction via Controllable Diffusion Model
description: >-
  [ICCV 2025][自动驾驶][长尾轨迹预测] 提出 GALTraj，首个将生成式主动学习应用于轨迹预测的方法——在训练过程中动态识别模型失败的尾部样本，利用可控扩散模型生成保持尾部特征且符合交通规则的新样本，有效缓解长尾数据不平衡，在提升尾部性能的同时也改善整体准确性。 数据驱动的轨迹预测在大规模真实数据集上已取得显著…
tags:
  - "ICCV 2025"
  - "自动驾驶"
  - "长尾轨迹预测"
  - "生成式主动学习"
  - "可控扩散模型"
  - "交通模拟器"
  - "数据增强"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/ICCV2025/autonomous_driving/generative_active_learning_for_long-tail_trajectory_prediction_via_controllable_/)  
📖 在 [papernotes.org](https://papernotes.org/ICCV2025/autonomous_driving/generative_active_learning_for_long-tail_trajectory_prediction_via_controllable_/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Generative Active Learning for Long-tail Trajectory Prediction via Controllable Diffusion Model

**会议**: ICCV 2025  
**arXiv**: [2507.22615](https://arxiv.org/abs/2507.22615)  
**代码**: 无  
**领域**: 自动驾驶  
**关键词**: 长尾轨迹预测, 生成式主动学习, 可控扩散模型, 交通模拟器, 数据增强  
**网页版**: [https://papernotes.org/ICCV2025/autonomous_driving/generative_active_learning_for_long-tail_trajectory_prediction_via_controllable_/](https://papernotes.org/ICCV2025/autonomous_driving/generative_active_learning_for_long-tail_trajectory_prediction_via_controllable_/)  

## 一句话总结

提出 GALTraj，首个将生成式主动学习应用于轨迹预测的方法——在训练过程中动态识别模型失败的尾部样本，利用可控扩散模型生成保持尾部特征且符合交通规则的新样本，有效缓解长尾数据不平衡，在提升尾部性能的同时也改善整体准确性。

## 研究背景与动机

数据驱动的轨迹预测在大规模真实数据集上已取得显著进展，但长尾问题仍是关键瓶颈：

**尾部样本的致命短板**：罕见驾驶行为（U 型转弯、突然超车、紧急变道）在数据中极度不足，模型的表示偏向频繁出现的头部样本，导致在安全关键的尾部场景中预测失败。现有基准主要评估整体（头部为主）性能，掩盖了这一问题。

**现有方案的局限**：
   - **修改网络架构**（如 hypernetwork、专家混合）：增加模型复杂度和超参数，可能降低头部样本性能。
   - **聚类/Kalman 滤波器识别尾部**：聚类假设小群组=尾部但不一定对应高预测误差；Kalman 滤波器误差与目标模型的实际误差不一致。
   - **交通模拟器已用于场景多样化**，但从未被证明能有效改善长尾学习。

**数据增强的特殊挑战**：轨迹预测是多 agent 回归任务，不同于图像分类的类条件生成。交通场景中多个 agent 相互作用，简单生成随机场景无法解决长尾不平衡——需要保留尾部行为特征的同时引入场景多样性。

作者的核心洞察：现有模型的容量足以处理头部和尾部样本（通过实验验证），问题在于训练过程——不需要改架构，只需改训练数据。关键是设计一种"尾部感知"的生成策略，区分尾部/相关/头部三类 agent 并分别控制生成多样性。

## 方法详解

### 整体框架

GALTraj 是一个迭代训练框架：
1. 在原始数据上训练至总 epoch 的 2/3
2. 识别当前模型失败的尾部样本
3. 用尾部感知生成方法增强这些样本
4. 更新训练数据集，继续训练
5. 重复步骤 2-4

### 关键设计

1. **动态尾部样本挖掘 (Tail Sample Mining)**：

    - **核心思路**：直接使用当前预测模型的 minADE6 误差定义尾部样本。对每个 agent $n$ 在 epoch $e$ 计算 $\delta^{n,(e)} = \text{error}(\psi^{(e)}(\mathbf{x}^n), \mathbf{y}^n)$，若场景中最大误差超过阈值 $\tau$，则标记为尾部样本。
    - **$\mathcal{D}_{tr}^{tail,(e)} = \{S_j \in \mathcal{D}_{tr} \mid \max_{n \in S_j} \delta^{n,(e)} > \tau\}$**
    - **设计动机**：相比聚类或 Kalman 滤波器，这直接反映目标模型的实际弱点。误差已在损失计算中得到，无需额外推理——仅需阈值判断 + ID 记录，几乎零额外开销。

2. **尾部感知生成方法 (Tail-Aware Generation)**：

    - **三类 agent 分类**：
        - **尾部 agent**：预测误差高于阈值的 agent——保留其运动特征
        - **头部 agent**：预测误差低的 agent——引入更多运动多样性
        - **相关 agent**：与尾部 agent 交互强度高（注意力分数 > $\frac{1}{|\mathcal{N}_j|}$）的头部 agent——适度变化以避免不现实交互
    - **Real Guidance 控制多样性**：使用预训练扩散模型 LCSim，不从纯噪声开始反向采样，而是从加噪的 GT 轨迹的中间步骤 $K^*$ 开始。$K^* = \lambda_{type} \cdot K$，其中 $\lambda_{tail} = 0.25$（低噪声→高保真）、$\lambda_{rel} = 0.6$、$\lambda_{head} = 1.0$（高噪声→高多样性）。
    - **Gradient Guidance 约束交通规则**：对头部 agent 施加梯度引导，强制符合两条规则：(1) 不驶出道路边界 (no-off-road)；(2) 不与其他 agent 碰撞 (repeller)。公式：$p_\theta(y_{k-1} | y_k, \mathbf{x}) \approx \mathcal{N}(y_{k-1}; \mu + \Sigma^k \nabla_\mu \mathcal{C}(\mu), \Sigma^k)$。
    - **设计动机**：尾部 agent 保持原有的罕见行为模式不被"平滑掉"，头部 agent 的多样性从场景层面丰富尾部样本的表示，相关 agent 的适度变化防止不现实碰撞，梯度引导确保生成场景的物理合理性。

3. **训练循环与过拟合缓解**：

    - **随机时间窗偏移**：生成样本仅涵盖未来时段，将时间窗随机偏移 $\delta t$ 使部分生成的未来轨迹变为历史上下文 $\{p_t^n\}_{-T_h+\delta t : T_f+\delta t}^{1:N}$，多样化输入特征，减轻过拟合。
    - **采样权重衰减**：新生成数据权重为 1，历史数据权重按 $\alpha$ 衰减，设置最低采样权重保证头部覆盖。
    - **仅在原始数据上挖掘尾部**：排除生成样本，避免冗余检测。

### 损失函数 / 训练策略

- 使用 backbone 模型（QCNet / MTR）的标准损失函数，不做修改
- 使用预训练的 LCSim 扩散模型作为交通生成器
- 尾部样本挖掘仅需阈值操作，无额外推理开销
- 最大尾部样本比例不超过训练数据的 5%
- 每 epoch 的额外训练时间不超过 36%，且随收敛递减

## 实验关键数据

### 主实验

**QCNet backbone 在 WOMD 和 AV2 上的长尾 + 整体指标（Table 2）：**

| 方法 | Top1%↓ | VaR999↓ | FPR5↓ | minFDE6↓ | 数据集 |
|------|--------|---------|-------|---------|--------|
| Vanilla | 4.81 | 8.42 | 0.42 | 0.654 | WOMD |
| Resampling | 4.30 | 8.01 | 0.38 | 0.668 | WOMD |
| Contrastive | 4.12 | 6.71 | 0.31 | 0.613 | WOMD |
| **GALTraj** | **3.43** | **6.05** | **0.22** | **0.558** | **WOMD** |
| Vanilla | 4.47 | 7.22 | 0.35 | 0.545 | AV2 |
| **GALTraj** | **3.76** | **5.66** | **0.19** | **0.524** | **AV2** |

FPR5 从 0.42 降至 0.22（减半！），同时 minFDE6 也从 0.654 提升至 0.558。

**MTR backbone 在 WOMD 上（Table 3）：**

| 方法 | Top1%↓ | VaR999↓ | FPR5↓ | minFDE6↓ |
|------|--------|---------|-------|---------|
| Vanilla | 7.71 | 15.95 | 0.99 | 0.806 |
| Contrastive | 6.75 | 12.81 | 0.74 | 0.780 |
| **GALTraj** | **5.87** | **12.03** | **0.65** | **0.773** |

### 消融实验

**四个关键组件消融（Table 4，WOMD）：**

| 实验 | Real Guide | Grad Guide | 权重衰减 | 时间偏移 | FPR5↓ | VaR999↓ | minFDE6↓ |
|------|-----------|-----------|---------|---------|-------|---------|---------|
| 1 (Naive) | - | - | - | - | 0.38 | 7.91 | 0.612 |
| 2 | ✓ | ✓ | - | - | 0.28 | 6.49 | 0.604 |
| 3 (无Real) | - | ✓ | ✓ | ✓ | 0.34 | 7.56 | 0.586 |
| 4 (无Grad) | ✓ | - | ✓ | ✓ | 0.26 | 6.52 | 0.601 |
| 5 (完整) | ✓ | ✓ | ✓ | ✓ | **0.22** | **6.05** | **0.558** |

### 关键发现

- **模型容量验证**（Table 1）：在训练集上评估，GALTraj 将 Top1% 从 7.38 降至 2.29，证明架构本身有能力表达尾部样本，瓶颈在训练过程
- **Real guidance 是核心**（exp3 vs exp5）：去掉后 FPR5 从 0.22 恶化到 0.34——保留尾部行为特征至关重要
- **Gradient guidance 保护头部性能**（exp4 vs exp5）：去掉后长尾指标略降但 minFDE6 从 0.558 恶化到 0.601——不符合交通规则的数据会污染头部学习
- **Naive 增强效果有限**（exp1）：不加任何引导的简单拼接仅有边际改善，验证了尾部感知设计的必要性
- 部分 baseline（如 Resampling）的 minFDE6 反而比 Vanilla 更差（0.668 vs 0.654），因为过度关注尾部导致头部退化

## 亮点与洞察

- **"改数据不改架构"的哲学**：首次在轨迹预测中证明训练过程而非模型结构是性能瓶颈，具有深远意义
- **三类 agent 分类 + 差异化生成多样性**的设计精巧地平衡了尾部保真度和场景多样性
- **首次证明交通模拟器驱动的增强可以改善长尾学习**——之前模拟器仅用于场景多样化
- **不影响推理时间**：所有额外计算在离线训练阶段，推理时完全等同于原始 backbone
- 随机时间窗偏移技巧简单有效，将生成的未来轨迹部分用作历史输入，一举两得

## 局限与展望

- 依赖预训练扩散模型 (LCSim) 的质量——如果生成器本身对罕见行为的建模不好，效果会受限
- 阈值 $\tau$ 和 $\lambda$ 值需要经验调参
- 尾部样本的定义随训练动态变化，可能导致不同 epoch 间的不一致
- 额外训练时间虽可控但仍约 36%，可用更快的扩散采样方法缓解
- 未探索其他 agent 间的因果关系对尾部行为的影响

## 相关工作与启发

- 将主动学习框架引入回归任务（而非传统的分类任务）是重要扩展
- Real guidance（从加噪 GT 而非纯噪声开始反向采样）是 SDEdit 思想在交通模拟中的创新应用
- 与 FEND 等长尾轨迹预测方法互补：FEND 改架构，GALTraj 改数据，二者可组合
- 启发：生成式数据增强 + 主动学习的框架可推广到规划、感知等其他自动驾驶子任务的长尾问题

## 评分

- **新颖性**: ⭐⭐⭐⭐⭐ 首次将生成式主动学习引入轨迹预测长尾问题，三类 agent 差异化生成策略极具创意
- **实验充分度**: ⭐⭐⭐⭐⭐ 两个数据集、两个 backbone、多种 baseline、详尽消融、可视化充分
- **写作质量**: ⭐⭐⭐⭐ 结构清晰，motivation 论述有力，图表信息量大
- **价值**: ⭐⭐⭐⭐⭐ 不改架构、不影响推理效率地解决长尾问题，实用性极强，方法可迁移

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[ICCV 2025\] DONUT: A Decoder-Only Model for Trajectory Prediction](donut_a_decoder-only_model_for_trajectory_prediction.md)
- [\[ICCV 2025\] LangTraj: Diffusion Model and Dataset for Language-Conditioned Trajectory Simulation](langtraj_diffusion_model_and_dataset_for_language-conditioned_trajectory_simulat.md)
- [\[ECCV 2024\] Optimizing Diffusion Models for Joint Trajectory Prediction and Controllable Generation](../../ECCV2024/autonomous_driving/optimizing_diffusion_models_for_joint_trajectory_prediction_and_controllable_gen.md)
- [\[ICCV 2025\] Epona: Autoregressive Diffusion World Model for Autonomous Driving](epona_autoregressive_diffusion_world_model_for_autonomous_driving.md)
- [\[ICCV 2025\] Wavelet Policy: Lifting Scheme for Policy Learning in Long-Horizon Tasks](wavelet_policy_lifting_scheme_for_policy_learning_in_long-horizon_tasks.md)

</div>

<!-- RELATED:END -->
