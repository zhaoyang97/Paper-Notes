---
title: >-
  [论文解读] Stealthy in Semantics, Antagonistic in Space: Attacking Visible-Infrared Object Detectors via Object-Level Misalignment
description: >-
  [AAAI 2027（录用仅据作者自报）][语义分割][可见光-红外目标检测] CamoShift 将语义伪装补丁生成（SCM）、目标级红外空间解耦偏移（OSDM）与跨分支调和对抗损失（HarAdv）结合，主动破坏可见光-红外检测器的目标级空间对齐先验，在 DroneVehicle、M3FD、LLVIP 和 VEDAI 四个基准与三种检测器上全面刷新 Strict-ASR（COMO 上达 57.32%–65.84%），同时在 DroneVehicle 上将视觉隐蔽性 SSIM 提升至 0.9745。
tags:
  - "AAAI 2027（录用仅据作者自报）"
  - "语义分割"
  - "可见光-红外目标检测"
  - "物理对抗补丁"
  - "跨模态空间解耦"
  - "语义伪装"
  - "调和对抗损失"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/AAAI2027/segmentation/stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de/)  
📖 在 [papernotes.org](https://papernotes.org/AAAI2027/segmentation/stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Stealthy in Semantics, Antagonistic in Space: Attacking Visible-Infrared Object Detectors via Object-Level Misalignment

**会议**: AAAI 2027（录用仅据作者自报）  
**arXiv**: [2609.18133](https://arxiv.org/abs/2609.18133)  
**领域**: 语义分割  
**关键词**: 可见光-红外目标检测、物理对抗补丁、跨模态空间解耦、语义伪装、调和对抗损失  
**网页版**: [https://papernotes.org/AAAI2027/segmentation/stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de/](https://papernotes.org/AAAI2027/segmentation/stealthy_in_semantics_antagonistic_in_space_attacking_visible-infrared_object_de/)  

## 一句话总结

CamoShift 将语义伪装补丁生成（SCM）、目标级红外空间解耦偏移（OSDM）与跨分支调和对抗损失（HarAdv）结合，主动破坏可见光-红外检测器的目标级空间对齐先验，在 DroneVehicle、M3FD、LLVIP 和 VEDAI 四个基准与三种检测器上全面刷新 Strict-ASR（COMO 上达 57.32%–65.84%），同时在 DroneVehicle 上将视觉隐蔽性 SSIM 提升至 0.9745。

## 研究背景与动机

可见光-红外（RGB-IR）多模态目标检测结合了可见光的细粒度纹理与红外传感器的全天候热成像线索，被广泛应用于无人机监控与自动驾驶等复杂环境。然而，现有针对跨模态检测器的物理对抗补丁攻击（如 UNIPatch、TOUAP、CDUPatch）存在两个顽疾：其一，为了在红外分支诱发足够强的响应，往往被迫使用黑白高对比度色块，肉眼一眼即可识破，缺乏基本隐蔽性；其二，它们都默认 RGB 与 IR 图像在目标位置严格对齐，只在同一边界框内破坏外观特征。

当融合检测器（如 C2Former、COMO）仍能在同一空间位置把可见光和红外线索配对起来时，仅靠单区域外观扰动往往会被另一模态的残余信号补救，导致检测器在攻击后仍保留较高的 mAP50。作者注意到，现代跨模态检测器的对齐模块基本只把视差视为全局传感器标定误差，隐含了「目标级跨模态空间对应」这一强先验；一旦攻击者主动把单模态里的目标证据在空间上错位，融合模块就会被迫把真实目标特征与冲突的背景噪声强行聚合，从而从结构上瓦解融合机制。

**核心 idea：将贴合宿主纹理的语义伪装补丁与目标级尺度感知红外空间偏移结合，并用带 stop-gradient 的调和对抗损失动态平衡攻击强度与视觉隐蔽性，同时在语义层面隐身、在空间层面制造跨模态特征对抗。**

## 方法详解

### 整体框架

给定对齐的可见光-红外图像对 $(I^v, I^{ir})$ 及目标边界框 $b_o$，CamoShift 并行优化可学习的可见光补丁 $P^v$ 与红外偏移生成器 $G_\theta$。首先，语义伪装模块（SCM）结合参考自然纹理与宿主裁剪区域生成隐蔽可见光补丁，并通过 RGB-IR 适配器 $F_A$ 映射为物理可行的红外补丁贴回双模态图像；接着，目标级空间解耦模块（OSDM）依据目标尺度从特征金字塔对应层级预测有界位移，用 LaMa 修复原红外目标区域并以高斯软掩码将目标贴至偏移位置，制造目标级跨模态错位；最后，调和对抗损失（HarAdv）动态加权攻击分支与隐蔽/偏移代价分支，在 EOT 变换期望下联合优化。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["对齐的 RGB-IR 图像对 +<br/>目标框 b_o"] --> B["语义伪装模块 SCM<br/>风格/内容/颜色约束 + RGB-IR 适配器"]
    B --> C["目标级空间解耦模块 OSDM<br/>FPN 尺度感知偏移 + LaMa 修复重组"]
    C --> D["多模态检测器前向<br/>提取原始/偏移区置信度与融合特征"]
    D --> E["调和对抗损失 HarAdv<br/>stop-gradient 跨分支自适应平衡"]
    E -->|EOT 反向传播更新补丁与偏移网络| B
```

### 关键设计

**1. 语义伪装模块（SCM）：让补丁融入宿主表面同时维持跨模态红外响应**

传统跨模态补丁为制造热差异牺牲了视觉自然度，而纯 RGB 伪装攻击（如 AdvCam）在红外分支失效。SCM 从预训练 VGG 特征出发，联合约束三类外观损失：用 Gram 矩阵匹配自然参考纹理（如铁锈、干泥、迷彩）的风格损失 $\mathcal{L}_{\text{sty}}$、锚定宿主目标裁剪区域结构的内容损失 $\mathcal{L}_{\text{cnt}}$，以及对齐空间均值与方差的颜色一致性损失 $\mathcal{L}_{\text{col}}$，再叠加全变分平滑、SSIM 与 LPIPS 组成伪装代价 $\mathcal{L}_{\text{cost}}^{\text{SCM}}$。

同时，SCM 并非只做外观正则：可见光补丁经由从配对 RGB-IR 数据学习经验映射的适配器 $F_A$ 生成对应红外补丁 $P^{ir}=F_A(P^v)$，并在对齐贴片后的双模态图像对上直接最小化目标区域残余检测置信度 $\mathcal{L}_{\text{att}}^{\text{SCM}} = \frac{1}{|Q_o|}\sum_{k\in Q_o} s_k p_k(c_o)$，从而先建立起一个视觉隐蔽且跨模态有效的攻击基态。

**2. 目标级空间解耦模块（OSDM）：用尺度感知红外偏移触发跨模态特征对抗**

为打破融合网络对目标级空间对齐的依赖，OSDM 仅在红外分支移动目标证据，模拟运动场景中由曝光、帧率或读出差异引发的局部 RGB-IR 失配。模块先根据目标面积 $\sqrt{w_o h_o}$ 在步长 $s_l \in \{8, 16, 32\}$ 的 FPN 金字塔中分配对应层级 $l_{\text{sel}}$，提取 RoI 特征后由生成器 $G_\theta$ 预测有界位移 $\Delta d_o = \alpha s_{l_{\text{sel}}} \tanh(G_\theta(z_o))$（$\alpha=1.5$），保证图像平面位移视觉上很小，却足以在特征图上跨越感受野网格边界。

为避免直接平移留下空洞和生硬边缘，OSDM 先用 LaMa 修复网络擦除红外图中的原目标，再以高斯平滑掩码 $M_o^s$ 将目标柔和贴回偏移位置。随后其攻击分支联合优化三项：压制原始位置与偏移位置并集上的检测置信度 $\mathcal{L}_{\text{det}}^{\text{OSDM}}$、降低原始区域 RGB 与 IR 特征余弦相似度的解耦项 $\mathcal{L}_{\text{dis}}$，以及最小化两区域融合特征标准差的平坦化项 $\mathcal{L}_{\text{flat}} = \text{Std}(\Phi^{\text{fus}}_{R_o \cup R_o^\Delta})$；代价分支则以 $\mathcal{L}_{\text{cost}}^{\text{OSDM}} = \lambda_{\text{reg}} \|\Delta d_o\|_1 / s_{l_{\text{sel}}}$ 迫使模型寻找破坏融合先验所需的最小位移。

**3. 调和对抗损失（HarAdv）：用阻断梯度的跨分支权重动态平衡攻击与隐蔽**

直接对总攻击损失 $\mathcal{L}_{\text{att}} = \omega_s \mathcal{L}_{\text{att}}^{\text{SCM}} + \omega_o \mathcal{L}_{\text{att}}^{\text{OSDM}}$ 与总代价损失 $\mathcal{L}_{\text{cost}} = \rho_s \mathcal{L}_{\text{cost}}^{\text{SCM}} + \rho_o \mathcal{L}_{\text{cost}}^{\text{OSDM}}$ 做固定线性加权在训练中容易失衡。HarAdv 引入交叉自适应调和权重：

$$\beta_{\text{att}} = \exp\!\left(-\frac{\text{sg}(\mathcal{L}_{\text{cost}})}{T_{\text{cost}}}\right), \quad \beta_{\text{cost}} = \exp\!\left(-\frac{\text{sg}(\mathcal{L}_{\text{att}})}{T_{\text{att}}}\right), \quad \mathcal{L}_{\text{HarAdv}} = (1+\beta_{\text{att}})\mathcal{L}_{\text{att}} + \lambda_h(1+\beta_{\text{cost}})\mathcal{L}_{\text{cost}}$$

当攻击变强但伪装变差时，$\beta_{\text{att}}$ 自动衰减、优化重心转向视觉伪装；反之则偏向提升攻击强度。作者特别推导了 `stop-gradient`（$\text{sg}(\cdot)$）的必要性：若不阻断梯度，$\mathcal{L}_{\text{att}} \frac{\partial \beta_{\text{att}}}{\partial W}$ 会诱导优化器故意拉大 $\mathcal{L}_{\text{cost}}$ 来压低攻击权重，形成破坏伪装的病态捷径；阻断梯度后两分支仅通过标量权重交互而无梯度污染。

### 损失函数 / 训练策略

所有参数（可见光补丁 $P^v$ 与偏移生成器 $G_\theta$）在随机空间变换分布（EOT）下最小化 $\mathcal{L}_{\text{HarAdv}}$ 的期望，使用 PyTorch 与 Adam 优化器训练 50 个 epoch；推理时红外补丁由固定 RGB-IR 适配器从最终可见光补丁映射得到。为防止模型仅把检测框“搬家”到偏移位置，作者定义了更严格的 **Strict-ASR**：要求原始框 $b_o$ 与偏移框 $b_o^\Delta$ 两个位置上均无目标检出才算攻击成功（对无偏移基线退化为常规 ASR）。

## 实验关键数据

### 主实验

在 4 个可见光-红外数据集上（补丁在各数据集对应的 COMO 上优化，跨评估 YOLOv8、C2Former、COMO），对比 **Strict-ASR (%) ↑ / 攻击后 mAP50 (%) ↓**（表 1 节选核心基线）：

| 方法 | DroneVehicle (COMO) | M3FD (COMO) | LLVIP (COMO) | VEDAI (COMO) | DroneVehicle (YOLOv8) | DroneVehicle (C2Former) |
|------|---------------------|-------------|--------------|--------------|-----------------------|-------------------------|
| Clean (mAP50) | 88.14 | 85.78 | 92.80 | 86.27 | 84.09 | 91.03 |
| AdvCam† | 53.74 / 67.22 | 41.23 / 64.23 | 32.70 / 80.35 | 56.40 / 73.99 | 43.39 / 70.23 | 60.15 / 70.05 |
| HOTCOLD† | 62.70 / 54.01 | 29.79 / 76.00 | 35.38 / 78.54 | 38.39 / 78.23 | 47.21 / 61.54 | 59.37 / 58.78 |
| UNIPatch | 39.06 / 71.46 | 51.16 / 59.81 | 22.84 / 82.03 | 53.51 / 69.64 | 51.20 / 62.98 | 41.08 / 75.13 |
| TOUAP | 48.02 / 68.19 | 44.28 / 58.47 | 20.09 / 84.62 | 51.66 / 65.99 | 34.07 / 72.64 | 48.99 / 72.97 |
| CDUPatch | 54.54 / 42.53 | 44.40 / 60.59 | 24.29 / 82.24 | 49.76 / 64.22 | 51.64 / 60.52 | 56.60 / 68.90 |
| **CamoShift (ours)** | **64.23 / 21.81** | **65.84 / 28.71** | **57.32 / 25.62** | **62.50 / 33.45** | **78.44 / 20.26** | **86.96 / 19.40** |

### 消融实验

表 2 在 DroneVehicle + COMO 上逐模块消融 RGB-IR 适配器（IR-Ada）、语义伪装（Camo）、空间解耦（Spat/OSDM）与调和损失（HarAdv）：

| 配置 | Strict-ASR (%) ↑ | SSIM ↑ | 说明 |
|------|------------------|--------|------|
| 无新增模块（仅基础可见光贴片） | 32.3 | 0.972 | 红外分支未受干扰，攻击弱 |
| + IR-Ada | 53.1 | 0.892 | 跨模态攻击生效，但视觉隐蔽性明显劣化 |
| + IR-Ada + Camo | 44.2 | 0.937 | 伪装大幅回升 SSIM，但约束削弱了攻击强度 |
| + IR-Ada + Camo + Spat (OSDM) | 60.2 | 0.923 | 打破目标级对齐后 Strict-ASR 暴涨 16.0 个百分点 |
| **Full (+ HarAdv)** | **64.2** | **0.975** | 攻击强度与隐蔽性同时达到最高 |

### 关键发现

- **打破空间对齐是性能跃升的主因**：加入语义伪装后 Strict-ASR 一度从 53.1% 降至 44.2%，但引入 OSDM 后立即跳升至 60.2%，再叠加密切平衡的 HarAdv 进一步推至 64.2% 与 0.975 SSIM，说明攻击融合对应先验比单纯增强纹理扰动有效得多。
- **视觉隐蔽性同时超越单模态与跨模态基线**：表 3 在 DroneVehicle + COMO 上，CamoShift 取得 0.9745 SSIM 与 0.0648 LPIPS，明显优于 CDUPatch（0.9464 / 0.0920）和单模态伪装 AdvCam（0.9476 / 0.0938）；铁锈、干泥、城市迷彩与花卉四种风格间 Strict-ASR 稳定在 65.28%–66.21%。
- **跨检测器迁移与抗防御表现稳健**：在 DroneVehicle 上，由 YOLOv8 优化的补丁迁移到 C2Former 达 90.61% Strict-ASR、到 COMO 达 59.26%；面对对抗训练、特征去噪和输入净化三种防御，YOLOv8 上的 Strict-ASR 仍保持 52.1%、73.3% 和 74.5%（无防御为 78.4%）。

## 亮点与洞察

- **找准了跨模态融合检测器的结构性软肋**：与其在对齐框内和双模态特征硬碰硬，不如利用融合模块对目标级空间一致性的强假设，仅通过小幅度、尺度感知的红外偏移诱发跨模态特征冲突与注意力平坦化。
- **Strict-ASR 评估口径严谨，且 stop-gradient 推导切中要害**：同时要求原始框与偏移框均漏检，排除了“目标只是跟着热信号漂移但仍被检出”的伪成功；HarAdv 的梯度分析清楚指出了交叉动态加权不加 stop-gradient 时的作弊路径。
- **迁移思路**：类似「语义伪装 + 单模态特征空间解耦」思路可迁移到 RGB-LiDAR 或 RGB-Depth 多模态 3D 检测的鲁棒性审计，用于检验融合网络是否过度依赖局部刚性配准假设。

## 局限与展望

- **物理世界落地验证不足**：OSDM 依赖 LaMa 修复与软掩码平移在数字域构造失配红外图像（论文将其解释为运动场景下的曝光/帧率失配建模），且 $F_A$ 为经验响应适配器而非严格热物理仿真，正文未报告真实打印补丁与物理热源/相机实拍实验。
- **仅在对抗训练下有较明显回落**：在 DroneVehicle + YOLOv8 上，对抗训练将 Strict-ASR 从 78.4% 压低到 52.1%，未来可结合物理可实现的热移位装置（如可控发热/遮热贴片）与针对鲁棒检测器的联合优化继续探索。
- **代码尚未公开**：摘要称代码与模型将在 GitHub 发布，但正文未提供具体仓库链接，复现需等待官方开源及补充材料中的超参细节。

## 相关工作与启发

- **vs CDUPatch / UNIPatch / TOUAP**：这些跨模态物理补丁都在对齐目标框内优化高对比度纹理，攻击后 COMO 在 4 个数据集上仍保留 42.53%–84.62% mAP50；CamoShift 通过空间解耦把保留 mAP50 压低到 21.81%–33.45%，且 SSIM 更高。
- **vs AdvCam / NAP**：单模态伪装补丁在可见光域足够自然，但缺乏有效的红外协同与对齐破坏机制，面对多模态融合检测器（尤其 COMO）时另一模态可直接兜底。

## 评分

- 新颖性: ⭐⭐⭐⭐⭐ 首次在可见光-红外检测攻击中同时面向视觉伪装与目标级空间解耦，问题切入点与 HarAdv stop-gradient 分析都很漂亮。
- 实验充分度: ⭐⭐⭐⭐ 覆盖 4 数据集 × 3 检测器、11 个基线、消融、风格敏感性、跨模型迁移与 3 种防御，但缺少真实物理世界拍摄验证。
- 写作质量: ⭐⭐⭐⭐ 动机到模块分解与公式推导逻辑清晰、图表完整，唯一小遗憾是代码链接与部分训练超参未在正文给出。
- 价值: ⭐⭐⭐⭐ 揭示了多模态融合检测器过度依赖目标级空间对齐的共性脆弱点，对鲁棒融合防御设计有直接启发。
