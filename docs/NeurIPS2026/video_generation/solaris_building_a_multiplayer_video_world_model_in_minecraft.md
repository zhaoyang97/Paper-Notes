---
title: >-
  [论文解读] Solaris: Building a Multiplayer Video World Model in Minecraft
distinctions: [Spotlight]
description: >-
  [NeurIPS 2026][视频生成][视频世界模型] Solaris 在 Minecraft 中联合预测两名玩家的第一人称视频，使用 SolarisEngine 采集同步数据、通过交织自注意力交换视角信息，并用 Checkpointed Self Forcing 降低长程训练的显存开销。
tags:
  - "NeurIPS 2026"
  - "视频生成"
  - "视频世界模型"
  - "多智能体协同模拟"
  - "Transformer"
  - "自强训练"
  - "Minecraft"
---

[![在线阅读](https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E9%98%85%E8%AF%BB-papernotes.org-1f6feb?style=flat-square&logo=readthedocs&logoColor=white)](https://papernotes.org/NeurIPS2026/video_generation/solaris_building_a_multiplayer_video_world_model_in_minecraft/)  
📖 在 [papernotes.org](https://papernotes.org/NeurIPS2026/video_generation/solaris_building_a_multiplayer_video_world_model_in_minecraft/) 阅读本文：支持目录导航、公式/图表渲染与全站搜索。

# Solaris: Building a Multiplayer Video World Model in Minecraft

**会议**: NeurIPS 2026  
**arXiv**: [2602.22208](https://arxiv.org/abs/2602.22208)  
**代码**: [https://github.com/solaris-wm/solaris](https://github.com/solaris-wm/solaris)  
**领域**: 视频生成  
**关键词**: 视频世界模型, 多智能体协同模拟, 视频扩散 Transformer, 自强训练, Minecraft  
**网页版**: [https://papernotes.org/NeurIPS2026/video_generation/solaris_building_a_multiplayer_video_world_model_in_minecraft/](https://papernotes.org/NeurIPS2026/video_generation/solaris_building_a_multiplayer_video_world_model_in_minecraft/)  

## 一句话总结
Solaris 用同步双人数据、交织式自注意力和 Checkpointed Self Forcing 生成 Minecraft 双人动作条件视频，在五项评测中均取得比论文所测基线更低的 FID，但并非每项语义准确率都领先。

## 研究背景与动机
在单人视频世界模型中，放下一块方块只需画对玩家自己的视角；在双人环境里，另一位玩家若看向同一区域，也应能看到这块方块。这不仅考验单个视角的时间连贯性，还考验模型能否让两个视角反映同一个变化。此前的 Multiverse 已处理双人赛车，Solaris 则选用地形可变、存在遮挡和环境变化的 Minecraft 来检验这一能力。

难点首先在数据：Malmo 支持多人和图形，但主要提供低层动作；Mineflayer 便于编写高层行为，却不渲染第一人称视频。训练也有一个独立瓶颈：让短窗口学生在自己的长序列上接受长上下文教师的监督时，相邻滑窗重复保留了许多上下文激活。**核心 idea：采集同步视频与动作，用共享自注意力联通两路视角，再把长序列的自回归展开与带梯度的重计算分开。**

## 方法详解

### 整体框架
Solaris 接收两位玩家各自的起始画面和动作流，逐步联合生成两路未来第一人称视频。两路画面由冻结的 Matrix Game 2.0 3D VAE 编解码；模型在潜空间预测，不接收第三人称画面或显式世界地图。共享自注意力交换两路视觉信息，动作仍逐人编码。

训练先用单人 VPT 数据扩展动作控制，再用 SolarisEngine 的双人数据训练使用**多玩家交织自注意力**的 DiT。双向多人模型训练到中途时分出一个因果学生，原双向分支继续训练为教师；**Checkpointed Self Forcing** 用长上下文教师监督短窗口学生。推理只用蒸馏后的学生，不使用数据引擎或教师。

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 28, 'padding': 6, 'wrappingWidth': 400}}}%%
flowchart TD
    A["SolarisEngine<br/>同步双人视频与动作"] --> B["多玩家交织自注意力<br/>双向多人微调"]
    V["VPT 单人动作适配"] --> B
    B -->|中途分支| C["因果学生<br/>滑窗与 Diffusion Forcing"]
    B -->|继续训练| T["长上下文双向教师"]
    C --> D["Checkpointed Self Forcing<br/>无梯度展开与并行重算"]
    T -.->|训练监督| D
    D -->|仅部署学生| E["推理：起始画面与动作<br/>生成两路未来视频"]
```

### 关键设计

**1. SolarisEngine：把游戏控制和第一人称渲染分开**

Mineflayer 控制机器人组合导航、建造等技能，通过通信协作完成预设情节；每个控制机器人另配一个无界面的官方 Java 客户端作为相机。服务器插件把控制者的状态和动画同步给相机，GPU 渲染和 NVENC 录制 20 fps 视频，之后按时间戳对齐画面与低层动作。控制器、相机和服务器可作为独立容器并行采集；情节失败时整组结束并重开。

训练集包含 9,240 个情节，共 1,264 万帧（每人 632 万帧），覆盖建造、游戏战斗、移动和采矿。多人录制保留相对俯仰角与偏航角，不记录原始鼠标移动，也不包含打开或关闭物品栏的操作，因此不能把它等同于完整的 VPT 动作记录（图 3、附录 B.3）。

**2. 多玩家交织自注意力：在保留独立控制的同时交换视觉信息**

把玩家轴并入批次后，每位玩家独立经过动作模块和首帧条件交叉注意力。模型扩展并重新初始化键盘动作模块的输入，以容纳更广的 MineRL 动作空间。只有在共享自注意力中，两名玩家的视觉潜 token 才沿序列轴交织：每路独立使用三维旋转位置编码（3D RoPE），每层自注意力入口还加上可学习的玩家身份嵌入。这样，查询可以从另一视角取信息，而输入动作仍属于各自的玩家；模型学到的是跨视角关联，不是显式几何约束。

**3. Checkpointed Self Forcing：重算最后一次去噪，避免为重叠窗口保留重复激活**

学生用长度为 $L_s$ 的滑动窗口生成教师所需的 $L_t$ 步序列（$L_t>L_s$）。直接对滚动窗口保留计算图会重复保存同一历史在多个窗口中的表示，对应论文在其他尺寸固定时对这部分开销的 $O(L_t L_s)$ 估算。新方法先关闭梯度，按学生自己的预测展开序列，并在随机选定的噪声截断点保存每步的带噪状态和干净估计。

随后把两组缓存拼在一起，用一次带梯度的并行前向重算每步截断处的去噪输出。带噪目标可看同一时刻的带噪 token 和窗口内更早的干净历史，不能看未来或其他时刻的带噪目标；干净分支则保持滑窗因果注意力。历史画面仍来自学生，而非真实帧；梯度可经过重算得到的键值（KV）表示，但不会穿过第一次展开。论文给出的 $O(L_t)$ 是去除窗口重复后的显存量级分析，不是恒定显存，也不是任意注意力实现的总峰值上界。图 7E 在缩小的模型上实测峰值显存，并非对该量级的普遍证明。

### 损失函数 / 训练策略
前三阶段用条件流匹配拟合从数据潜变量 $\mathbf{x}$ 到高斯噪声 $\boldsymbol\epsilon$ 的速度 $\boldsymbol\epsilon-\mathbf{x}$。双向训练在各玩家和时刻共享噪声强度；因果训练使用 Diffusion Forcing，按玩家、按帧独立采样噪声强度，并用滑窗掩码禁止访问未来。

单人动作适配从 Matrix Game 2.0 权重开始，在 VPT 上训练 120K 步；双向多人分支在 60K 步分出学生，继续到 120K 步作为教师。学生再做 60K 步因果微调，窗口为 6 帧潜变量（对应 24 帧原始视频），也用作推理时滚动 KV 缓存的上限。最后用分布匹配蒸馏（DMD）监督学生重算出的整段视频；附录 C 给出的生成器和 critic 学习率分别为 $3\times10^{-6}$ 和 $3\times10^{-7}$。

## 实验关键数据

### 主实验
评测使用训练未见的情节类型。Movement 测平移和转向；Grounding 让一人转开再转回，Memory 则让两人都转开再转回；Building 判断观察者是否看见搭好的结构；Consistency 判断两人转向同侧或异侧后看到的场景是否相同。VLM 对指定时刻的画面作答，只有同一情节内所有答案都符合预设才计为正确（如 Memory 有 4 个判断，Consistency 用两路画面做 1 次联合判断）。表中准确率以百分比表示，± 为重复 3 次 VLM 评测估计的 1 个标准差，以百分点计，不是独立训练种子的波动。附录 D 显示 VLM 在真实游戏视频上也会出错。FID（Fréchet Inception Distance）衡量视觉分布差异，越低越好，不是视频级动作或几何正确率。Frame concat 是本文按 Multiverse 思路在通道维拼接的基线，并非直接测试原赛车模型。

| 评估任务 | 指标 | Solaris | Frame concat | Solaris w/o pretrain |
|---|---|---|---|---|
| Movement | VLM (%) ↑<br>FID ↓ | 68.2 ± 2.7<br>**38.5** | **77.1 ± 2.9**<br>68.9 | 69.3 ± 0.7<br>42.5 |
| Grounding | VLM (%) ↑<br>FID ↓ | **62.5 ± 0.0**<br>**38.0** | 53.1 ± 0.0<br>66.6 | 29.2 ± 1.5<br>49.9 |
| Memory | VLM (%) ↑<br>FID ↓ | **37.5 ± 2.6**<br>**55.1** | **37.5 ± 2.6**<br>74.4 | 18.8 ± 0.0<br>67.8 |
| Building | VLM (%) ↑<br>FID ↓ | **20.8 ± 1.5**<br>**83.6** | 0.0 ± 0.0<br>103.2 | 0.0 ± 0.0<br>86.6 |
| Consistency | VLM (%) ↑<br>FID ↓ | **71.4 ± 7.1**<br>**99.4** | 49.5 ± 5.3<br>129.4 | 49.5 ± 3.2<br>121.4 |

### 消融实验
表 3 分别比较因果学生的初始化（ODE 回归或因果微调）、提前进行少步 DMD 蒸馏（Pre-DMD）、以及是否对重算的 KV 表示反向传播（KV-BP）。表格列出 VLM 平均准确率（%）/ FID；不确定性口径同表 2。

| 初始化 | Pre-DMD | KV-BP | Movement | Grounding | Memory | Building | Consistency |
|---|---|---|---|---|---|---|---|
| ODE 回归 | 否 | 是 | 23.4 / 65.3 | 3.1 / 56.6 | 0.0 / 99.5 | 3.1 / 95.7 | 49.0 / 142.3 |
| 因果微调 | 是 | 是 | 21.4 / 49.1 | 3.1 / 40.4 | 0.0 / 55.7 | 8.3 / 90.5 | 55.2 / 160.1 |
| 因果微调 | 否 | 否 | **78.6** / 60.3 | **72.9** / 55.2 | **49.0** / 63.8 | 15.6 / 87.4 | 70.8 / 105.1 |
| 因果微调（完整方案） | 否 | 是 | 68.2 / **38.5** | 62.5 / **38.0** | 37.5 / **55.1** | **20.8** / **83.6** | **71.4** / **99.4** |

### 关键发现
- **画面质量和任务正确率不总是同步**：Solaris 在主实验的五项 FID 都更低，但 Movement 准确率低于通道拼接（68.2% 对 77.1%），Memory 则并列。Building 虽从两条基线的 0.0% 提升到 20.8%，仍只有约五分之一情节通过评测。
- **单人适配有帮助，但不是必要性证明**：去掉单人预训练的变体在 Grounding、Memory 等任务得分较低；图 9 的 224 帧示例还显示了角色复制等伪影。该图是定性对比，不是所有长序列的成功率。
- **KV 梯度在本设置中改善 FID，但有语义取舍**：仅打开 KV-BP，五项 FID 分别降低 21.8、17.2、8.7、3.8、5.7 个 FID 点；Movement、Grounding 和 Memory 的 VLM 准确率下降，Building 和 Consistency 的均值上升。Consistency 只高 0.6 个百分点，不能据此宣称显著改善。因果微调免去 ODE 回归和 Pre-DMD 是这组实验支持的选择，不是普遍结论。

## 亮点与洞察
- **数据层与模型层可独立扩展**：不用先训练策略就能指定双人情节，也不必为每位玩家复制一套 DiT；但共享注意力增加了序列长度，本文没有测量更多玩家的模型开销。
- **长教师并不要求长学生窗口**：教师在训练时监督较长的序列，推理时只用短窗口学生。这个设计解决的是训练中保留重复上下文的开销，不等于学生获得了持久世界记忆。

## 局限与展望
- **多人数据分布有缺口**：多人语料来自脚本机器人，导航动作偏向快速转头，也不覆盖物品栏界面操作和合成；单人适配阶段则使用了人类 VPT 数据。
- **没有显式持久世界状态**：视角长期分离后，两条轨迹可能漂移，重逢时的远处地形或先前修改不保证一致。本文只验证了双人，不能由采集框架的可扩展性推断三人及以上的生成效果。

## 相关工作与启发
- **vs Multiverse**: Multiverse 在固定赛道上用通道拼接处理双车视角；Solaris 用序列交织处理 Minecraft 双视角，并在本任务内与同类拼接设计对比。
- **vs Matrix Game 2.0 / Oasis**: 这两项工作以单玩家为主；Solaris 复用 Matrix Game 2.0 的骨干，再加入双人视觉信息交换。
- **vs CausVid / RELIC**: 本文实验支持用因果微调替代其所测 ODE 初始化；相比 RELIC 的多次滚动重算，Checkpointed Self Forcing 用掩码在一次并行前向中重算。

## 评分
- 新颖性: ⭐⭐⭐⭐⭐ 开拓了多人交互视频世界模型的新范式，软硬件解耦数据引擎与 Checkpointed Self Forcing 极具原创性。
- 实验充分度: ⭐⭐⭐⭐⭐ 涵盖 5 大任务维度的严谨 VLM 评测基准，消融实验详实充分，定性展示跨越 220+ 帧长程生成。
- 写作质量: ⭐⭐⭐⭐⭐ 架构逻辑严密清晰，系统图与核心算法掩码伪代码翔实完备。
- 价值: ⭐⭐⭐⭐⭐ 为多智能体具身模拟、协同 AI 评测与可交互神经游戏引擎树立了重要的开源里程碑。

<!-- RELATED:START -->

<div class="related-papers" markdown="1">

## 相关论文

- [\[NeurIPS 2026\] Persistent Planar Memory for Video World Models](persistent_planar_memory_for_video_world_models.md)
- [\[NeurIPS 2026\] PanoWorld: Geometry-Consistent Panoramic Video World Modeling](panoworld_geometry-consistent_panoramic_video_world_modeling.md)
- [\[CVPR 2026\] VerseCrafter: Dynamic Realistic Video World Model with 4D Geometric Control](../../CVPR2026/video_generation/versecrafter_dynamic_realistic_video_world_model_with_4d_geometric_control.md)
- [\[NeurIPS 2026\] FlockWorld: Toward Population-Scale Multi-Agent Video World Models through Artificial Life Simulation](https://papernotes.org/NeurIPS2026/video_generation/flockworld_toward_population_scale_multi_agent_video_world_models_through_/)
- [\[ECCV 2026\] SwiftWA: An Efficient Action-Centered World-Action Model](https://papernotes.org/ECCV2026/video_generation/swiftwa_an_efficient_action-centered_world-action_model/)

</div>

<!-- RELATED:END -->
