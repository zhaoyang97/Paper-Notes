---
title: >-
  [论文解读] DeformMaster: An Interactive Physics-Neural World Model for Deformable Objects from Videos
description: >-
  [NeurIPS 2026][机器人][交互式世界模型] DeformMaster 将单目或多视角交互视频转化为在线可交互的物理-神经世界模型，通过神经残差补偿连续介质力学误差、分布式柔性执行器吸收接触噪声、混合本构专家刻画非均质材料，并利用物质粒子驱动高斯泼溅实现高质量 4D 动态外观渲染与长程交互推演。
tags:
  - "NeurIPS 2026"
  - "机器人"
  - "交互式世界模型"
  - "可变形物体动力学"
  - "物理神经网络"
  - "分布式柔性执行器"
  - "本构混合专家"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/robotics/deformmaster_an_interactive_physics_neural_world_model_for_deformable_objects_fr/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/robotics/deformmaster_an_interactive_physics_neural_world_model_for_deformable_objects_fr/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# DeformMaster: An Interactive Physics-Neural World Model for Deformable Objects from Videos

**会议**: NeurIPS 2026  
**arXiv**: [2605.09586](https://arxiv.org/abs/2605.09586)  
**领域**: 机器人  
**关键词**: 交互式世界模型, 可变形物体动力学, 物理神经网络, 分布式柔性执行器, 本构混合专家  
**网页版**: [https://papernotes.org/NeurIPS2026/robotics/deformmaster_an_interactive_physics_neural_world_model_for_deformable_objects_fr/](https://papernotes.org/NeurIPS2026/robotics/deformmaster_an_interactive_physics_neural_world_model_for_deformable_objects_fr/)  

## 一句话总结
DeformMaster 将单目或多视角交互视频转化为在线可交互的物理-神经世界模型，通过神经残差补偿连续介质力学误差、分布式柔性执行器吸收接触噪声、混合本构专家刻画非均质材料，并利用物质粒子驱动高斯泼溅实现高质量 4D 动态外观渲染与长程交互推演。

## 研究背景与动机
构建面向可变形物体的世界模型是具身智能与交互式场景生成的核心基石。智能体若要在真实物理环境中进行柔性操作与规划，不仅需要理解几何形状与外观纹理，更必须准确预测物体在外部动作交互下的物理演化轨迹。然而，线状（如绳索）、面状（如布料）和体状（如毛绒玩具）等可变形物体具有极高的自由度，其动力学行为由连续介质内的应变分布、复杂的非线性材料本构、自碰撞以及外部接触力共同决定，导致从稀疏、嘈杂的真实视觉观测中反演并前向推演物理状态极为困难。

现有的解决方案在面对长程在线交互时普遍存在严峻的物理与视觉瓶颈。一方面，纯物理数字孪生方法（如 PhysTwin、Spring-Gaus）通常依赖理想化的物理仿真基底（如弹簧-质点系统或固定本构的 MPM），在理想假设与真实视频中未建模的物理效应之间存在不可忽视的系统性误差（sim-to-real gap），且在从视频估计手部运动时若采用刚性点约束，会直接将跟踪噪声转化为剧烈的速度跳变，引发仿真发散。另一方面，基于生成扩散或纯神经网络的时序预测模型（如 4D 视频生成、纯图神经网络模拟器）虽然具备较强的视觉表现力，但缺乏显式动作条件下的动力学一致性，在长程外推与新动作交互推演中极易出现漂移与物理幻觉。

因此，真实场景下的可变形物体世界建模必须将结构化物理规律与神经表达有机结合。**核心 idea：将可微分物质点法（MPM）作为结构化物理骨干，辅以欧拉-拉格朗日混合架构的神经速度残差补偿建模偏差，利用分布式柔性执行器平滑噪声交互并传递体积形变，结合空间异质的本构混合专家表征非均匀材质，最终以物质粒子显式驱动 3D 高斯外观渲染，形成统一的交互式物理-神经世界模型。**

## 方法详解

### 整体框架
DeformMaster 建立在物理-神经动力学与基于物理接地的 4D 外观联合框架之上。系统输入为包含手部或执行器交互的 RGB(-D) 视频序列，通过基础模型级联流水线提取目标物体掩码、手部掩码与密集 3D 轨迹。系统将物体离散化为内部物质粒子与表面外观粒子，动力学推演在紧凑的物质粒子状态上完成，包括物理推进、残差修正、柔性驱动和本构专家混合四个核心步骤；随后通过轻量线性混合蒙皮（LBS）将预测位移增量传递至 3D 高斯泼溅（3DGS），实现在线交互状态下的高质量动态渲染。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["输入交互视频<br/>提取密集点云、3D 轨迹与交互手部锚点"] --> B["物理神经粒子网格动力学<br/>可微 MPM 推进宏观状态并生成候选解"]
    B --> C["神经速度残差网络<br/>PointNet 编码历史与网格修正解码"]
    C --> D["分布式柔性执行器<br/>弹簧阻尼吸收噪声并向接触面扩散动力"]
    D --> E["本构专家混合模型<br/>空间自适应混合 NH、Corotated、StVK"]
    E --> F["物理驱动 4D 高斯外观<br/>增量 LBS 驱动高斯泼溅渲染新视角图像"]
```

### 关键设计

**1. 物理神经粒子网格动力学：结合先验结构与残差修正解决物理模型与真实观测间的失配**

纯参数拟合的连续介质力学模拟器（MPM）虽然能保证宏观动力学的稳定性，但在摩擦、未建模微小阻尼、复杂内力接触等复杂现象上存在理论瓶颈；纯神经网络预测则极易漂移。DeformMaster 提出物理-神经粒子网格动力学（PNPGD），将时序动力学演化解耦为显式物理骨干与有界神经残差项。首先由可微分 MPM 根据当前材料参数推进一步，输出候选的粒子位置、速度、形变梯度和仿射动量：

$$\tilde{s}_{t+1} = \mathcal{P}_{\theta}^{\text{MPM}}(s_{t}, a_{t})$$

随后，神经残差模块接收后-MPM 状态、当前状态以及短程时序历史作为输入，通过 PointNet 提取局部拉格朗日粒子几何特征，再投射到欧拉背景网格节点上，利用傅里叶位置编码与带有 tanh 截断的坐标条件 MLP 解码出有界网格速度修正量，最后通过三次 B 样条核插值映射回每个粒子：

$$\Delta \mathbf{v}_{p} = \sum_{g \in \mathcal{N}_{p}} w_{p,g} \, \mathbf{u}_{g}, \quad \mathbf{u}_{g} = \alpha \cdot \tanh\big(D_{\phi}(\mathbf{f}_{p}, \gamma(\mathbf{x}_{g}))\big)$$

残差仅修正粒子的位置与速度（$\mathbf{v}_{p}^{t+1} = \tilde{\mathbf{v}}_{p}^{t+1} + \Delta \mathbf{v}_{p}$，$\mathbf{x}_{p}^{t+1} = \tilde{\mathbf{x}}_{p}^{t+1} + \Delta \mathbf{v}_{p} \Delta t$），而形变梯度 $\mathbf{F}_{p}$ 与仿射矩阵 $\mathbf{C}_{p}$ 则完整继承自 MPM，确保了物理守恒量的基本拓扑一致性，同时残差被严格限制在幅度 $\alpha$ 之内，防止自由漂移。

**2. 分布式柔性执行器：消除视觉跟踪噪声并驱动软连续介质的宏观大形变**

在单目或多视角视频中提取的手部轨迹存在高频噪声和遮挡误差。如果像传统物理拟合那样直接在物体表面粒子上施加硬性狄利克雷边界（Dirichlet boundary conditions），噪声就会直接转化为极大的速度冲击，导致刚度过大而在仿真初期立即引发数值发散（特别是对于体积软体）。此外，孤立的点接触载荷只能牵引单个粒子或极微小的局部网格，无法驱动大范围体积形变。分布式柔性执行器（DCA）引入了“柔性耦合”与“空间分布”双重机制，在手部锚点与粒子局部接触邻域 $\mathcal{N}(p)$ 之间建立广义弹簧阻尼系统：

$$\mathbf{a}_{p} = n_{p}^{-1/2} \sum_{c \in \mathcal{N}(p)} \Big[ k_{p} \big( (\mathbf{x}_{c} - \mathbf{x}_{p}) - \mathbf{o}_{p,c}^{0} \big) + k_{d} (\mathbf{v}_{c} - \mathbf{v}_{p}) \Big]$$

式中 $k_p, k_d$ 分别为柔度刚度与阻尼增益，$\mathbf{o}_{p,c}^{0}$ 为静止初始偏移，$n_p = |\mathcal{N}(p)|$。归一化因子 $n_{p}^{-1/2}$ 保证了多个执行器接触重叠时合力不会过度放大。这一设计既将跟踪噪声平滑为弹性恢复力，又将接触作用扩展为面域接触块，从而稳定地将宏观操作动力学传递进连续介质中。

**3. 本构专家混合模型：捕捉真实物体复杂空间异质性的弹性响应**

真实世界中的可变形物体往往具有多层结构或非均匀材质（如毛绒玩具的棉花填充物与外表布料差异、复合包装材料等），采用单一的各向同性超弹性本构模型（如单一 Neo-Hookean）无法同时兼顾拉伸、弯曲以及不可压缩性。DeformMaster 提出本构专家混合模型（MoCE），将第一类 Piola-Kirchhoff 应力张量表示为三种经典超弹性材料本构的自适应凸组合：

$$\mathbf{P}_{\text{mix}}(\mathbf{F}_{p}; E_{p}, \nu_{p}) = \sum_{k \in \{\text{NH}, \text{Cor}, \text{StVK}\}} w_{k,p} \, \mathbf{P}_{k}(\mathbf{F}_{p}; E_{p}, \nu_{p})$$

其中专家库涵盖 Neo-Hookean (NH)、固定旋转修正 (Corotated) 和 St. Venant-Kirchhoff (StVK)。为了保证空间分布的平滑性并避免过拟合，模型在初始几何表面通过最远点采样预设一系列持久化材质补丁，粒子根据逆距离权重插值邻近补丁的可学习 logits 并进行 Softmax 归一化生成连续的专家权重 $w_{k,p}$。这赋予了模型在统一物理框架下因地制宜学习局部刚度、可压缩性与大应变特性的能力。

**4. 物理接地 4D 外观与增量蒙皮驱动：实现免重构的高效动态渲染**

为了实现在线交互场景下的实时视线合成与动作外推，渲染端不能在每个新动作后重新微调动态外观模型。DeformMaster 采用第一帧初始化的 3D 高斯泼溅作为外观表征，并建立外观高斯与仿真物质粒子之间的双射桥梁。在推演过程中，高斯的位置与姿态并不基于初始静止帧进行全局重绑定（Re-skinning），而是采用逐帧增量线性混合蒙皮（LBS）：通过前一帧邻近粒子的预测速度与位移增量直接推进当前帧高斯空间分布。这种增量式蒙皮计算开销极低，严格锁定外观与深层物理状态的对应关系，并在 15 fps 以上的高帧率下实现交互式多视角渲染。

### 损失函数 / 训练策略
系统采用分阶段混合优化策略，整体目标函数结合动力学约束与光度损失：

$$\mathcal{L}_{\text{total}} = \lambda_{\text{track}} \mathcal{L}_{\text{track}} + \lambda_{\text{shape}} \mathcal{L}_{\text{shape}} + \lambda_{\text{len}} \mathcal{L}_{\text{len}} + \lambda_{\text{rgb}} \mathcal{L}_{\text{rgb}} + \lambda_{\text{reg}} \|\Delta \mathbf{v}\|^{2}$$

训练分为三阶段交替进行：
1. **阶段 1 与 2（动力学与 DCA 增益交替寻优）**：先固定默认执行器刚度阻尼增益，基于 3D 轨迹损失、倒角距离 Chamfer 损失与局部长度保持正则项优化 MPM 材质参数与神经残差权重；随后利用 CMA-ES（协方差矩阵自适应进化策略）在无梯度空间下对 $(k_p, k_d)$ 进行全局搜索，再带着最优增益重新回炉微调动力学网络与材料场。
2. **阶段 3（外观对齐与全系统 RGB 联合细化）**：首先在初始帧利用光度损失拟合第一帧 3D 高斯泼溅参数；随后冻结高斯外观特征，将其由预测轨迹蒙皮推演后投影至训练视角，引入遮罩掩码 $\ell_1$ 图像损失 $\mathcal{L}_{\text{rgb}}$。光度梯度反向流经增量 LBS，直接传递给底层物理粒子运动和神经残差网络，利用密集图像线索对动力学分支实施最终的几何与边界细化。

## 实验关键数据

### 主实验
论文在包含 20 个真实世界可变形物体序列的 PhysTwin 数据集上进行长程未来动力学外推与外观渲染评估，涵盖 3 个线状（绳索）、9 个面状（布料与包装）以及 8 个体状（软体玩具）场景。实验对比了基于物理的经典基线 PhysTwin、Spring-Gaus 以及基于图神经网络的 GS-Dynamics。

| 方法 | 未来动力学 IoU ↑ | 未来动力学 Chamfer ↓ | 未来动力学 Track ↓ | 未来外观 PSNR ↑ | 未来外观 SSIM ↑ | 未来外观 LPIPS ↓ |
|---|---|---|---|---|---|---|
| PhysTwin (Jiang et al., 2025) | 0.734 | 0.012 | **0.023** | 25.16 | 0.935 | 0.061 |
| Spring-Gaus (Zhong et al., 2024) | 0.464 | 0.062 | 0.094 | 22.49 | 0.924 | 0.113 |
| GS-Dynamics (Zhang et al., 2024b) | 0.498 | 0.041 | 0.070 | 22.54 | 0.924 | 0.097 |
| **DeformMaster (本文)** | **0.748** | **0.011** | 0.024 | **25.41** | **0.936** | **0.061** |

*注：Chamfer 与 Track 评估单位为真实坐标系空间距离；渲染指标均在未见过的测试帧上通过相同的第一帧高斯初始状态推演生成。*

为了进一步探究模型对不同物理拓扑结构的适应能力，下表列出了分大类的动力学预测结果：

| 物体类别 | 方法 | 掩码 IoU ↑ | Chamfer 距离 ↓ | 轨迹点误差 Track ↓ |
|---|---|---|---|---|
| **线状物体 (Linear, n=3)** | PhysTwin<br/>**DeformMaster (本文)** | 0.658<br/>**0.721** | 0.007<br/>**0.005** | 0.013<br/>**0.010** |
| **面状物体 (Planar, n=9)** | PhysTwin<br/>**DeformMaster (本文)** | 0.738<br/>**0.748** | **0.013**<br/>**0.013** | **0.028**<br/>0.032 |
| **体状物体 (Volumetric, n=8)** | PhysTwin<br/>**DeformMaster (本文)** | 0.748<br/>**0.756** | 0.013<br/>**0.012** | 0.021<br/>**0.020** |

### 消融实验
论文对核心模块进行了系统性消融，下表基于全测试集综合指标总结了各设计维度的数值表现（其中 Chamfer 与 Track 误差单位为 $10^{-2}$）：

| 消融配置 | 变体类型 | 掩码 IoU ↑ | Chamfer ($10^{-2}$) ↓ | Track ($10^{-2}$) ↓ | PSNR ↑ | 说明 |
|---|---|---|---|---|---|---|
| **完整模型 (Full Model)** | **Ours (完整 DeformMaster)** | **0.748** | **1.14** | **2.40** | **25.41** | 完整系统性能最优 |
| **残差架构 (PNPGD)** | MLP 残差<br/>GNN 残差<br/>无残差 (仅纯 MPM) | 0.735<br/>0.715<br/>0.656 | 1.27<br/>1.44<br/>2.12 | 2.59<br/>2.78<br/>3.94 | 25.16<br/>24.68<br/>23.90 | 缺乏空间网格支撑或纯物理均产生显著退化 |
| **执行器耦合 (DCA)** | 刚性接触 (Rigid)†<br/>单执行器点接触 (Single) | 0.713<br/>0.561 | 1.44<br/>3.08 | 3.25<br/>6.19 | 24.51<br/>22.32 | 刚性接触在体状物体中 100% 发散（仅 11/20 存活） |
| **本构混合 (MoCE)** | 单一 Neo-Hookean 专家 | 0.658 | 1.94 | 3.75 | 23.84 | 无法表达局部非均质材料应变分布 |
| **训练细化 (RGB 引导)** | 仅动力学损失 (w/o RGB) | 0.745 | 1.16 | 2.43 | 25.32 | 缺少光度梯度的深层几何反馈 |

*† Rigid 刚性接触指标仅统计了训练未发散的 11 个序列（所有 8 个体状物体及 1 个线状物体在初期即发散）。*

### 关键发现
- **残差与网格解耦至关重要**：纯 MPM 模拟的 Chamfer 误差比完整系统高出近一倍（2.12 vs. 1.14），表明真实物理形变中的非线性微观阻尼与未建模接触不能被简化解析定律完全涵盖；而粒子网格残差显著优于 MLP 和 GNN，说明连续介质在背景网格上的局部平滑结构是抑制时序误差发散的关键。
- **接触柔性与分布不可或缺**：刚性狄利克雷接触在全部 8 个软体体积物体上发生数值崩溃（NaN），而单点接触模型虽然保持收敛，但由于无法驱动大块体积形变，Track 误差直接激增 2.5 倍（6.19 vs. 2.40）。
- **空间异构本构显著提升保真度**：将本构专家混合降级为单一全局超弹性本构后，IoU 跌幅高达 0.09，证明不同物体部件（如玩偶躯干与四肢、复合包装材料）对泊松比与剪切模量的响应各异，必须采用空间自适应权重进行融合建模。
- **面状物体与薄壳局限**：在布料等单层平面物体上，DeformMaster 的 Track 误差（0.032）略逊于基于显式弹簧拓扑的 PhysTwin（0.028），说明背景欧拉网格对零厚度薄壳结构弯曲/拉伸各向异性的归纳偏置弱于显式弹簧拓扑网络。

## 亮点与洞察
- **物理与神经的边界收敛设计**：与很多用神经网络直接替代物理求解器或直接拟合加速度的端到端方案不同，DeformMaster 严格限定神经残差仅输出速度微扰 $\Delta \mathbf{v}_p$，而保持形变梯度 $\mathbf{F}_p$ 来源于物理仿真推进。这种“物理保骨架、神经修细节”的设计兼顾了长程稳定性与对复杂现实视频的适配能力。
- **接触模型的真实物理工程考量**：将不可靠的手部轨迹映射为带有阻尼衰减和受力面归一化的分布式柔性弹簧，从根本上解决了单目视频重建与微分仿真结合时最致命的数值崩溃痛点，为视频驱动的具身仿真交互提供了极佳范例。
- **逆向光度梯度对物理底座的反哺**：在阶段 3 中冻结 3D 高斯外观，利用图像渲染误差通过可微 LBS 逆流反向微调连续介质粒子的动力学分支，使视觉纹理边缘的细微位移能显式校准物理参数。

## 局限与展望
- **作者承认的局限**：首先，基于背景欧拉网格的 MPM 对于单层极薄的布料等薄壳结构建模精度相对有限，缺乏显式网格拓扑对微观褶皱与折痕的先验约束；其次，模型依赖视觉观测的手部轨迹作为动作输入，若输入视频中手部严重被遮挡或跟踪丢失，动作条件化的推演质量将显著恶化；最后，仿真精度高度依赖 MPM 的子步数划分，在交互式渲染（>15 fps）与高精度仿真之间存在计算开销的权衡。
- **审视发现的局限**：系统假设材料具有连续介质特征，对于严重撕裂、破碎或不可逆大塑性变形（除显式缩放杨氏模量产生断裂效果外）缺乏自适应网格细分与拓扑切断机制；此外，虽然手部通过 DCA 进行了平滑，但缺少复杂双手协作以及外部动态障碍物刚体碰撞的通用仲裁模块。
- **未来改进方向**：引入混合薄壳模拟单元以强化极薄布料表现；结合手部运动补全模型以应对强遮挡场景；扩展至流体-可变形固体的多相连续介质交互，推进机器人复杂操作规划。

## 相关工作与启发
- **vs PhysTwin (Jiang et al., 2025)**：PhysTwin 采用预设的弹簧-质点系统对刚度参数进行全局拟合，并绑定 3D 高斯；DeformMaster 则引入欧拉-拉格朗日粒子网格残差网络与混合本构专家，不仅在体状和线状物体上全面超越其预测精度，更克服了其固定弹簧拓扑无法模拟材料断裂与非均质响应的缺陷。
- **vs Spring-Gaus (Zhong et al., 2024)**：Spring-Gaus 直接将高斯椭球作为质点构建弹簧系统，在经历大变形剧烈扰动时极易发生高斯飞散和轨迹畸变；DeformMaster 将物理物质粒子与表面外观高斯分层解耦，保证了连续介质演化的内部拓扑稳健性。
- **vs GS-Dynamics (Zhang et al., 2024b)**：GS-Dynamics 采用纯图神经网络从数据中归纳动力学规律，缺乏显式守恒定律支撑，在长程外推时 Track 误差接近 DeformMaster 的 3 倍；DeformMaster 以微分 MPM 为先验骨架，数据效率与泛化能力明显更强。

## 评分
- 新颖性: ⭐⭐⭐⭐☆ 巧妙地将粒子网格神经残差、分布式柔性执行器和混合本构引入视频驱动的连续介质建模中。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 20 个真实跨类别序列，包含大量定性对比、定量未来预测消融以及在线交互系统部署。
- 写作质量: ⭐⭐⭐⭐⭐ 逻辑结构严谨，理论建模与工程实现叙述清晰，方法与问题痛点高度对齐。
- 价值: ⭐⭐⭐⭐⭐ 为具身智能中的柔性物体交互模拟、数据生成与模型预测控制（MPC）提供了重要的技术支撑。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] EmbodiedWorld-200K: Toward Embodied World Agents via Embodied-Planning Dataset and Interactive World Models](https://papernotes.org/NeurIPS2026/robotics/embodiedworld_200k_toward_embodied_world_agents_via_embodied_planning_datas/)
- [\[ECCV 2024\] Hierarchically Structured Neural Bones for Reconstructing Animatable Objects from Casual Videos](../../ECCV2024/robotics/hierarchically_structured_neural_bones_for_reconstructing_animatable_objects_fro.md)
- [\[ECCV 2026\] NeuIDO: Neural Intrinsic Dynamics Operator for Physics-Informed 4D World Models](https://papernotes.org/ECCV2026/robotics/neuido_neural_intrinsic_dynamics_operator_for_physics-informed_4d_world_models/)
- [\[CVPR 2026\] AssemblyBench: Physics-Aware Assembly of Complex Industrial Objects](https://papernotes.org/CVPR2026/robotics/assemblybench_physics-aware_assembly_of_complex_industrial_objects/)
- [\[NeurIPS 2026\] JODA: Composable Joint Dynamics for Articulated Objects](https://papernotes.org/NeurIPS2026/robotics/joda_composable_joint_dynamics_for_articulated_objects/)

</div>

<!-- RELATED:END -->
