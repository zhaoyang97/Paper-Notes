---
title: >-
  CVPR2026 物理/科学计算论文汇总 · 16篇论文解读
description: >-
  16篇CVPR2026的物理/科学计算方向论文解读，涵盖扩散模型、时序预测、动态场景、点云等方向。覆盖该方向前沿研究进展与技术创新，每篇含一句话总结、核心思想、方法详解、实验结果与局限性分析，5分钟读懂一篇论文核心思想，助你快速跟进AI领域最新研究动态、学术前沿趋势与核心技术突破。
tags:
  - "CVPR2026"
  - "物理/科学计算"
  - "论文解读"
  - "论文笔记"
  - "扩散模型"
  - "时序预测"
  - "动态场景"
  - "点云"
item_list:
  - u: "gaussianfluent_gaussian_simulation_for_dynamic_scenes_with_mixed_materials/"
    t: "GaussianFluent: Gaussian Simulation for Dynamic Scenes with Mixed Materials"
  - u: "unipixie_unified_and_probabilistic_3d_physics_learning_via_flow_matching/"
    t: "UniPixie: Unified and Probabilistic 3D Physics Learning via Flow Matching"
  - u: "generative_diffusion_priors_for_3d_mapping_of_the_dark_universe/"
    t: "Generative Diffusion Priors for 3D Mapping of the Dark Universe"
  - u: "electromagnetic_inverse_scattering_from_a_single_transmitter/"
    t: "Electromagnetic Inverse Scattering from a Single Transmitter"
  - u: "learning_to_solve_pdes_on_neural_shape_representations/"
    t: "Learning to Solve PDEs on Neural Shape Representations"
  - u: "nestor_a_nested_moe-based_neural_operator_for_large-scale_pde_pre-training/"
    t: "NESTOR: A Nested MOE-based Neural Operator for Large-Scale PDE Pre-Training"
  - u: "freeform_reduced-order_deformable_simulation_from_particle-based_skinning_eigenm/"
    t: "FreeForm: Reduced-Order Deformable Simulation from Particle-Based Skinning Eigenmodes"
  - u: "aviasafe_a_physics-informed_data-driven_model_for_aviation_safety-critical_cloud/"
    t: "AviaSafe: A Physics-Informed Data-Driven Model for Aviation Safety-Critical Cloud Forecasts"
  - u: "continuous_exposure-time_modeling_for_realistic_atmospheric_turbulence_synthesis/"
    t: "Continuous Exposure-Time Modeling for Realistic Atmospheric Turbulence Synthesis"
  - u: "ghosts_in_the_point_clouds_de-glaring_lidar_in_the_transient_domain/"
    t: "Ghosts in the Point Clouds: De-glaring LiDAR in the Transient Domain"
  - u: "sigma_a_physics-based_benchmark_for_gas_chimney_understanding_in_seismic_images/"
    t: "SIGMA: A Physics-Based Benchmark for Gas Chimney Understanding in Seismic Images"
  - u: "computational_speckle_pattern_interferometry/"
    t: "Computational Speckle Pattern Interferometry"
  - u: "high-quality_and_efficient_turbulence_mitigation_with_events/"
    t: "EHETM: High-Quality and Efficient Turbulence Mitigation with Events"
  - u: "lens_component_deletion_based_on_differentiable_ray_tracing/"
    t: "Lens Component Deletion based on Differentiable Ray Tracing"
  - u: "phyoceancast_global_ocean_forecasting_with_physics-informed_diffusion/"
    t: "PhyOceanCast: Global Ocean Forecasting with Physics-Informed Diffusion"
  - u: "spatial-spectral_residuals_informed_diffusion_neural_operator_for_pan-sharpening/"
    t: "Spatial-Spectral Residuals Informed Diffusion Neural Operator for Pan-sharpening"
item_total: 16
---

<!-- 由 src/gen_blog_index.py 自动生成 -->
# ⚛️ 物理/科学计算

**📷 CVPR2026** · **16** 篇论文解读

📌 **同领域跨会议浏览：** [🔬 ICLR2027 (23)](../../ICLR2027/physics/index.md) · [🤖 AAAI2027 (4)](../../AAAI2027/physics/index.md) · [🧠 NeurIPS2026 (12)](../../NeurIPS2026/physics/index.md) · [🔬 ICLR2026 (85)](../../ICLR2026/physics/index.md) · [🧪 ICML2026 (38)](../../ICML2026/physics/index.md) · [🤖 AAAI2026 (19)](../../AAAI2026/physics/index.md)

🔥 **高频主题：** 扩散模型 ×3 · 时序预测 ×2

**[GaussianFluent: Gaussian Simulation for Dynamic Scenes with Mixed Materials](gaussianfluent_gaussian_simulation_for_dynamic_scenes_with_mixed_materials.md)**

:   GaussianFluent 给只建表面的 3DGS 补上"内部"——先用生成模型把物体内部填满带真实纹理的高斯，再把一套改稳、改并行的连续损伤材料点法（CD-MPM）接进高斯仿真，让 3DGS 第一次能以实时速度、在混合材质下真实地模拟脆性断裂、切割、子弹击穿等会暴露内部结构的剧烈动态。

**[UniPixie: Unified and Probabilistic 3D Physics Learning via Flow Matching](unipixie_unified_and_probabilistic_3d_physics_learning_via_flow_matching.md)**

:   UniPixie 把"从视觉推断物体物理属性"从确定性点估计改写成可控的概率分布建模——用一个共享 Perceiver-IO 编码器 + 条件流匹配解码器，从单张视觉输入沿"最软到最硬"连续谱生成物理参数，并首次用统一架构同时产出 MPM / LBS / Spring-Mass 三种求解器即插即用的参数，杨氏模量误差比最强确定性 baseline 降低 50% 以上。

**[Generative Diffusion Priors for 3D Mapping of the Dark Universe](generative_diffusion_priors_for_3d_mapping_of_the_dark_universe.md)**

:   本文把"从弱引力透镜观测重建暗物质三维分布"这一高度病态的宇宙学反问题，转化为扩散模型后验采样：先用 N-body 模拟构建 Conicus3D 光锥数据集、训练一个按红移条件化的 2D 扩散先验，再用改造过的 DAPS 算法把这个数据驱动先验和可微的弱透镜物理前向模型耦合起来，在模拟 JWST COSMOS-Web 巡天上把 3D/2D 重建相关性和功率谱保真度都显著推高于 Wiener 滤波与 Neural Ensemble 基线。

**[Electromagnetic Inverse Scattering from a Single Transmitter](electromagnetic_inverse_scattering_from_a_single_transmitter.md)**

:   本文把电磁逆散射问题（EISP）从"逐样本物理优化"改写成"端到端数据驱动回归"——用一个 MLP 直接把接收到的散射场和空间坐标映射成该点的相对介电常数，靠训练集学到的数据分布先验补偿稀疏测量的信息缺失，首次实现了仅用**单个发射机**的高质量重建，且推理比此前 SOTA 快 7 万倍。

**[Learning to Solve PDEs on Neural Shape Representations](learning_to_solve_pdes_on_neural_shape_representations.md)**

:   本文把经典 Closest Point Method（CPM）里最关键的"法向延拓"步骤用一个轻量、几何条件化的神经算子学出来，从而**直接在神经表面表示（SNS / SDF / 占据场 / 点云 / Gaussian Splatting）上求解表面 PDE**，无需抽 mesh、无需逐实例优化，且全程可微——只在单个示例形状（Spike）上训练一次就能泛化到未见形状、拓扑和输入函数，精度与 CPM 相当。

**[NESTOR: A Nested MOE-based Neural Operator for Large-Scale PDE Pre-Training](nestor_a_nested_moe-based_neural_operator_for_large-scale_pde_pre-training.md)**

:   提出嵌套式 MoE 神经算子 NESTOR，通过 image-level MoE 捕获不同 PDE 类型的全局特征 + token-level Sub-MoE 捕获物理场内局部相关性，在 12 个 PDE 数据集上实现大规模预训练并有效迁移到下游任务。

**[FreeForm: Reduced-Order Deformable Simulation from Particle-Based Skinning Eigenmodes](freeform_reduced-order_deformable_simulation_from_particle-based_skinning_eigenm.md)**

:   用再生核粒子法（RKPM）来参数化弹性体的蒙皮权重，再通过对弹性能量 Hessian 求广义特征值问题直接解出最优 skinning eigenmode，从而做无网格、降阶的弹性体仿真——相比用神经场逐物体优化的 Simplicits 训练快约 40×、精度还更接近 FEM 金标准。

**[AviaSafe: A Physics-Informed Data-Driven Model for Aviation Safety-Critical Cloud Forecasts](aviasafe_a_physics-informed_data-driven_model_for_aviation_safety-critical_cloud.md)**

:   AviaSafe 把"先用掩码定位云在哪、再回归云有多浓"的层级化思路和航空气象里验证多年的"结冰条件指数(IC)"嵌进一个 Swin Transformer 预报骨干里，第一次实现了全球、逐 6 小时、可分相态（冰/液/雨/雪）的云微物理量预报，在 93.7% 的变量-时效组合上优于 FuXi 基线，并在 7 天时效的关键背景变量上追平甚至超过业务级数值预报 ECMWF HRES。

**[Continuous Exposure-Time Modeling for Realistic Atmospheric Turbulence Synthesis](continuous_exposure-time_modeling_for_realistic_atmospheric_turbulence_synthesis.md)**

:   提出曝光时间依赖的调制传递函数（ET-MTF），将曝光时间建模为连续变量，构建了大规模合成湍流数据集 ET-Turb（5083视频、200万帧），显著提升湍流复原模型在真实数据上的泛化能力。

**[Ghosts in the Point Clouds: De-glaring LiDAR in the Transient Domain](ghosts_in_the_point_clouds_de-glaring_lidar_in_the_transient_domain.md)**

:   针对新一代固态单光子 LiDAR 因"相机化"产生的内部多径眩光（在点云里凭空冒出"幽灵"物体、又遮住真实物体），本文把眩光建模成一个**线性、与场景无关的眩光扩散函数(GSF)**，在点云形成之前、直接对每个像素的低层回波(echo)做处理：先用矩方法纠正光子堆积失真，再用 GSF 预测每个回波的眩光贡献，最后用一个二项分布置信度量判断该回波是真信号还是眩光——完全无需训练数据，可直接部署在未改装的商用传感器上。

**[SIGMA: A Physics-Based Benchmark for Gas Chimney Understanding in Seismic Images](sigma_a_physics-based_benchmark_for_gas_chimney_understanding_in_seismic_images.md)**

:   本文提出首个带真值标注的物理合成地震图像数据集 SIGMA——用波动方程正演+逆时偏移把含气烟囱的速度模型转成地震图像，同时给出像素级气烟囱掩码（用于检测）和"退化—干净"配对图（用于增强），并在两类任务上 benchmark 多个基线，揭示现有方法在该数据上集体吃力。

**[Computational Speckle Pattern Interferometry](computational_speckle_pattern_interferometry.md)**

:   把经典电子散斑干涉（ESPI）重写成"散斑外观向量 × 位移相量向量"的内积模型，用一次矩阵分解完成无需精密移相硬件的标定，再用 Horn-Schunck 风格的能量泛函从**单张**散斑图恢复每像素亚微米级位移，同时用相量幅值额外读出曝光期间的运动量。

**[EHETM: High-Quality and Efficient Turbulence Mitigation with Events](high-quality_and_efficient_turbulence_mitigation_with_events.md)**

:   提出EHETM，首次利用事件相机的微秒时间分辨率突破传统多帧湍流缓解(TM)方法的精度-效率瓶颈，发现两个关键物理现象——湍流诱导事件的极性交替与清晰梯度相关、动态物体形成时空相干"事件管"——设计极性加权梯度和事件管约束两个互补模块，数据开销降低77.3%、系统延迟降低89.5%，尤其在动态物体场景显著超越SOTA。

**[Lens Component Deletion based on Differentiable Ray Tracing](lens_component_deletion_based_on_differentiable_ray_tracing.md)**

:   针对微型光学镜头的小型化/降本需求，提出一条"自动删片"流水线：用一个贡献度指标自动挑出系统中最不重要的镜片，用一个删除损失把它逐渐压薄压平直至安全删除，再配合基于 Rayleigh-Sommerfeld 衍射理论的可微 PSF 估计，把简化后镜头与后处理复原网络联合优化，在删掉一片镜片后仍能保持与原系统相当的成像质量。

**[PhyOceanCast: Global Ocean Forecasting with Physics-Informed Diffusion](phyoceancast_global_ocean_forecasting_with_physics-informed_diffusion.md)**

:   PhyOceanCast 把全球海洋预报建模成一个**残差扩散**问题，用球面图注意力网络（SGAN-MOC）解决"高纬投影畸变 + 变量耦合"、用物理小波时序模块（PWTC）解决"多尺度动力学 + 守恒约束"，一次预报 145 个海洋变量、36 个深度层，30 天预报 RMSE 相对最优 baseline 降低约 13.7%。

**[Spatial-Spectral Residuals Informed Diffusion Neural Operator for Pan-sharpening](spatial-spectral_residuals_informed_diffusion_neural_operator_for_pan-sharpening.md)**

:   SRINO 把全色锐化的扩散去噪骨干从注意力换成 Galerkin 型神经算子（把生成过程搬到连续函数空间、显著省 FLOPs 和显存），再在每一步反向采样里直接把像素级的空间/光谱一致性残差当条件喂进去做闭环引导，在 WV3/GF2/QB 三个数据集上既超过现有 SOTA 又比注意力扩散省好几倍算力。
