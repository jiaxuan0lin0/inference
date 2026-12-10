# 真机设置清单：FR3 + Sharpa Wave（与训练一致）

由 `inference/tools/export_robot_settings.py` 从检查点生成，请勿手改；机器可读版本是同目录的 `robot_settings.yaml`（低层 IPC 读取，键名和单位与本文相同）。

- 检查点：`/home/scc/pb24261876/ws/functional_grasping_lstm_sapg_coupled_20261107/logs/coupled_20261107/aot_fr3_T5_nt/runs/aot/2026-12-01_15-45-44_aot/model_7000.pt`（stage adjustontable，schema 151）
- 训练版本：`13fe085ba`（检查点 provenance 的最后一条）。下文代码来源文件与训练版本相比：有差异：`manipulation/robots/fr3_sharpa_cfg.py`, `manipulation/robots/fr3_sharpa_geometry.py`
- 取值规则：检查点合同有记录的一律取合同（`contract:` 键路径）；合同没有的取训练版本代码或资产文本（`code:` 文件:行）；厂商值（`vendor:`）和部署要求（`deployment:`）另行注明。每个值的来源见第 5 节。

## 1. Sharpa Wave 手（22 个关节，SHARPA_JOINT_NAMES 顺序）

### 1.1 控制方式（所有关节相同）

- SDK 控制模式：MIT（15）；指令形式 `set_mit_control(q_target, qd_target=0, tau_ff)`，即 `set_mit_control(q*, qd* = 0, tau_ff)`。
- 力矩律（固件与仿真 IdealPDActuator 相同）：`tau = mit_kp (q* - q) + mit_kd (qd* - v) + tau_ff`，`qd*` 恒为 0；仿真中 `|tau|` 截在 E 以内。
- 节拍：策略 60 Hz，每步生成一次 (q*, tau_ff)；同一个包以 240 Hz 重发（零阶保持；仿真每个物理 tick 用同一条指令）。
- q* 每步最多变化 s = 0.025 rad（1.43°），低于固件自动插值阈值 5°。mit_kp / mit_kd 在初始化时设置一次，回合内不调用任何设置接口（设置调用会触发固件插值）。
- 耦合 AA 限位：关（训练用标量 soft 范围，限位表 `wave_v3.0.11_cmc_soft15_hard25_mcp_min_minus10_v2`）。
- PC 端（推理运行时已实现，IPC 不需要重复）：动作经有界映射和 EMA 后，q* 在上一步保持值上累加 s·a 并夹在指令范围内，tau_ff 在上一步保持值上累加 Kp·s·b 并夹在 ±E 内。

### 1.2 增益：训练值、固件默认值、厂商推荐范围

训练值是官方 MIT USD 的数值（N m/rad、N m s/rad），不是固件默认值；“推荐范围”是厂商手册给出的 Kp 范围，超出时厂商提示可能振荡。

| # | 关节 | mit_kp 训练 [N m/rad] | 固件默认 kp | 厂商推荐 kp | 在推荐范围内 | mit_kd 训练 [N m s/rad] | 固件默认 kd |
|---|---|---|---|---|---|---|---|
| 0 | thumb_CMC_FE | 13.562 | 20 | 10–40 | 是 | 0.38 | 0.5 |
| 1 | thumb_CMC_AA | 13.375 | 20 | 10–40 | 是 | 0.355 | 0.5 |
| 2 | thumb_MCP_FE | 23.49 | 8 | 2–20 | **否** | 0.389 | 0.2 |
| 3 | thumb_MCP_AA | 23.64 | 25 | 10–25 | 是 | 0.38 | 0.25 |
| 4 | thumb_IP | 1.623 | 4 | 2–8 | **否** | 0.0454 | 0.1 |
| 5 | index_MCP_FE | 4.017 | 5 | 2–20 | 是 | 0.157 | 0.2 |
| 6 | index_MCP_AA | 5.368 | 20 | 10–25 | **否** | 0.16 | 0.25 |
| 7 | index_PIP | 1.623 | 4 | 2–8 | **否** | 0.0454 | 0.1 |
| 8 | index_DIP | 0.62 | 1 | 0.2–1.2 | 是 | 0.012 | 0.01 |
| 9 | middle_MCP_FE | 4.017 | 5 | 2–20 | 是 | 0.157 | 0.2 |
| 10 | middle_MCP_AA | 5.368 | 20 | 10–25 | **否** | 0.16 | 0.25 |
| 11 | middle_PIP | 1.623 | 4 | 2–8 | **否** | 0.0454 | 0.1 |
| 12 | middle_DIP | 0.62 | 1 | 0.2–1.2 | 是 | 0.012 | 0.01 |
| 13 | ring_MCP_FE | 4.017 | 5 | 2–20 | 是 | 0.157 | 0.2 |
| 14 | ring_MCP_AA | 5.368 | 20 | 10–25 | **否** | 0.16 | 0.25 |
| 15 | ring_PIP | 1.623 | 4 | 2–8 | **否** | 0.0454 | 0.1 |
| 16 | ring_DIP | 0.62 | 1 | 0.2–1.2 | 是 | 0.012 | 0.01 |
| 17 | pinky_CMC | 1.75 | 2 | 1–2 | 是 | 0.0254 | 0.01 |
| 18 | pinky_MCP_FE | 4.017 | 5 | 2–20 | 是 | 0.157 | 0.2 |
| 19 | pinky_MCP_AA | 5.368 | 20 | 10–25 | **否** | 0.16 | 0.25 |
| 20 | pinky_PIP | 1.623 | 4 | 2–8 | **否** | 0.0454 | 0.1 |
| 21 | pinky_DIP | 0.62 | 1 | 0.2–1.2 | 是 | 0.012 | 0.01 |

### 1.3 范围、速度与力矩

指令范围（soft）是 q* 的夹取范围；硬限位（hard）是仿真里的机械限位。s = 指令速度 × 控制周期 0.0166667 s；E 是 tau_ff 的上限（也是仿真里 |PD + tau_ff| 的截断值）；Kp·s 是前馈每步的满幅增量。

| # | 关节 | 指令范围 soft [rad] | 硬限位 hard [rad] | 指令速度 [rad/s] | s [rad/步] | E [N m] | Kp·s [N m] |
|---|---|---|---|---|---|---|---|
| 0 | thumb_CMC_FE | [-0.0872665, 1.8326] | [-0.174533, 1.91986] | 1.5 | 0.025 | 3.3 | 0.33905 |
| 1 | thumb_CMC_AA | [-0.314159, 0.314159] | [-0.349066, 0.349066] | 1.5 | 0.025 | 3.3 | 0.334375 |
| 2 | thumb_MCP_FE | [-0.436332, 1.309] | [-0.523599, 1.39626] | 1.5 | 0.025 | 1.864 | 0.58725 |
| 3 | thumb_MCP_AA | [-0.314159, 0.314159] | [-0.349066, 0.349066] | 1.5 | 0.025 | 1.864 | 0.591 |
| 4 | thumb_IP | [0, 1.65806] | [0, 1.74533] | 1.5 | 0.025 | 0.638 | 0.040575 |
| 5 | index_MCP_FE | [-0.174533, 1.46608] | [-0.174533, 1.5708] | 1.5 | 0.025 | 1.864 | 0.100425 |
| 6 | index_MCP_AA | [-0.314159, 0.314159] | [-0.349066, 0.349066] | 1.5 | 0.025 | 1.864 | 0.1342 |
| 7 | index_PIP | [0, 1.65806] | [0, 1.74533] | 1.5 | 0.025 | 0.638 | 0.040575 |
| 8 | index_DIP | [0, 1.309] | [0, 1.39626] | 1.5 | 0.025 | 0.189369 | 0.0155 |
| 9 | middle_MCP_FE | [-0.174533, 1.46608] | [-0.174533, 1.5708] | 1.5 | 0.025 | 1.864 | 0.100425 |
| 10 | middle_MCP_AA | [-0.314159, 0.314159] | [-0.349066, 0.349066] | 1.5 | 0.025 | 1.864 | 0.1342 |
| 11 | middle_PIP | [0, 1.65806] | [0, 1.74533] | 1.5 | 0.025 | 0.638 | 0.040575 |
| 12 | middle_DIP | [0, 1.309] | [0, 1.39626] | 1.5 | 0.025 | 0.189369 | 0.0155 |
| 13 | ring_MCP_FE | [-0.174533, 1.46608] | [-0.174533, 1.5708] | 1.5 | 0.025 | 1.864 | 0.100425 |
| 14 | ring_MCP_AA | [-0.314159, 0.314159] | [-0.349066, 0.349066] | 1.5 | 0.025 | 1.864 | 0.1342 |
| 15 | ring_PIP | [0, 1.65806] | [0, 1.74533] | 1.5 | 0.025 | 0.638 | 0.040575 |
| 16 | ring_DIP | [0, 1.309] | [0, 1.39626] | 1.5 | 0.025 | 0.189369 | 0.0155 |
| 17 | pinky_CMC | [0, 0.261799] | [0, 0.436332] | 1.5 | 0.025 | 0.5285 | 0.04375 |
| 18 | pinky_MCP_FE | [-0.174533, 1.46608] | [-0.174533, 1.5708] | 1.5 | 0.025 | 1.864 | 0.100425 |
| 19 | pinky_MCP_AA | [-0.314159, 0.314159] | [-0.349066, 0.349066] | 1.5 | 0.025 | 1.864 | 0.1342 |
| 20 | pinky_PIP | [0, 1.65806] | [0, 1.74533] | 1.5 | 0.025 | 0.638 | 0.040575 |
| 21 | pinky_DIP | [0, 1.309] | [0, 1.39626] | 1.5 | 0.025 | 0.189369 | 0.0155 |

### 1.4 仅仿真（真机无法设置，仅供参考）

| # | 关节 | armature [kg m²] | jointFriction（USD 原值） | 关节速度上限 maxJointVelocity [rad/s] |
|---|---|---|---|---|
| 0 | thumb_CMC_FE | 0.006761 | 0.2 | 11.8408 |
| 1 | thumb_CMC_AA | 0.006761 | 0.5 | 11.8408 |
| 2 | thumb_MCP_FE | 0.00298 | 0.4 | 16.0769 |
| 3 | thumb_MCP_AA | 0.00265 | 0.4 | 16.0769 |
| 4 | thumb_IP | 0.0006 | 0.02 | 11.6187 |
| 5 | index_MCP_FE | 0.00265 | 0.1 | 16.0769 |
| 6 | index_MCP_AA | 0.00265 | 0.1 | 16.0769 |
| 7 | index_PIP | 0.0006 | 0.02 | 11.6183 |
| 8 | index_DIP | 0.000156 | 0.0098 | 14.6659 |
| 9 | middle_MCP_FE | 0.00265 | 0.1 | 16.0769 |
| 10 | middle_MCP_AA | 0.00265 | 0.1 | 16.0769 |
| 11 | middle_PIP | 0.0006 | 0.02 | 11.6183 |
| 12 | middle_DIP | 0.000156 | 0.0098 | 14.6659 |
| 13 | ring_MCP_FE | 0.00265 | 0.1 | 16.0769 |
| 14 | ring_MCP_AA | 0.00265 | 0.1 | 16.0769 |
| 15 | ring_PIP | 0.0006 | 0.02 | 11.6183 |
| 16 | ring_DIP | 0.000156 | 0.0098 | 14.6659 |
| 17 | pinky_CMC | 0.000271 | 0.03 | 35.0742 |
| 18 | pinky_MCP_FE | 0.00265 | 0.1 | 16.0769 |
| 19 | pinky_MCP_AA | 0.00265 | 0.1 | 16.0769 |
| 20 | pinky_PIP | 0.0006 | 0.02 | 11.6183 |
| 21 | pinky_DIP | 0.000156 | 0.0098 | 14.6659 |

- 被动关节阻尼：无（显式执行器，PhysX 驱动刚度和阻尼为 0；Kd 只出现在 MIT 力矩律里）。
- 增益随机化：hand_stiffness, hand_damping 每个环境、每个关节乘 U[0.8, 1.2]（启动时抽取；PC 端前馈增量用名义 Kp）。
- 接触摩擦随机化（对数均匀）：hand_pad [0.6, 2], hand_shell [0.6, 2], object [0.5, 2], table [0.5, 2]。
- 物体质量随机化：密度 [300, 2700] kg/m³，上限 0.5 kg。

## 2. FR3（7 个关节）

### 2.1 控制方式

- libfranka 调用：`robot.control(torque_callback, /*limit_rate=*/true, /*cutoff_frequency=*/franka::kMaxCutoffFrequency)`，1000 Hz 力矩回调。仿真里没有力矩低通（kMaxCutoffFrequency 关闭 libfranka 的低通）。limit_rate = true 只作安全网：指令力矩变化率由 IPC 保证（≤ 1000 N m/s，见下面的 IPC 要求），正常时它不起作用。
- 训练的阻抗律：`tau_d = clip(K (q_ramp - q) + D (qd_ramp - dq), -tau_max, tau_max); gravity by the robot`。K、D、tau_max 见 2.2。
- 重力补偿：仿真里是 PhysX 对整条关节链（含支架和手，按当前手指姿态）的重力补偿，作为关节力矩叠加；真机由机器人按自身模型加末端负载补偿，所以末端负载要按实物设置（Desk 或 `setLoad`）。真机末端负载（实物 V3 AxialNut 支架 `w01_pla_p4_v3_axialnut_bracket_l90_dorsal_standoff45_lateral-44p05_palm31p5` 含紧固件 0.3988 kg + 手 URDF 1.243 kg，手张开 home 姿态）：质量 1.642 kg，质心（flange/link8 系）[0.07439, -0.08397, 0.04323] m，绕质心惯量 [[0.00482, 0.00274, -0.000287], [0.00274, 0.00428, 0.000483], [-0.000287, 0.000483, 0.00813]] kg m²。策略训练时装的是 `w01_pla_p4_s2_notie_bracket_l90_dorsal_standoff45_lateral-44p05_palm31p5`（0.2551 kg，不含紧固件）：同一 S2 安装，link8 → C_MC 变换相同，只差支架的碰撞体和质量（用户 12-01：同一安装换支架不必重训）。
- 斜坡（IPC，1000 Hz）：每个 60 Hz 目标到达时，从当前斜坡位置线性走向它，用时 0.0166667 s，速率 = (目标 − 起点) / 0.0166667 s；该速率在起点和终点各按速度包络取更严的一侧，包络限住时斜坡停在目标之前。斜坡期间 `q_ramp` 为线性插值、`qd_ramp` 为斜坡速率；斜坡结束后保持终点，`qd_ramp = 0`，直到下一个目标到达。
- IPC 要求（不改训练）：`q_ramp` 按上面的线性斜坡；`qd_ramp` 在 1 kHz 下必须连续，它的每次变化（新的 60 Hz 段、斜坡先于下一个目标结束、包络截停、投影跳变）都按每关节速率 a_j 过渡，D_j · a_j = 0.9 × 1000 N m/s：a_j = [14.1, 10, 14.5, 11.7, 80.4, 50, 132.4] rad/s²（训练中执行速度的加速度上限 5 rad/s² 对应 D × 5 = [320, 450, 310, 385, 56, 90, 34] N m/s，都在限内）。每段的速度变化 ≤ 0.0833 rad/s，在 [5.9, 8.3, 5.7, 7.1, 1, 1.7, 0.6] ms 内过渡完；与训练斜坡的累计差 ∫Δqd dt ≤ [0.25, 0.35, 0.24, 0.3, 0.04, 0.07, 0.03] mrad（乘 K 为 [0.148, 0.347, 0.144, 0.297, 0.011, 0.031, 0.003] N m），可忽略。
- 段的起点按 60 Hz 时间表（包的 seq / 时间戳，固定偏移计入臂指令延迟），不按收包时刻，按时到达的包不留 1 kHz 间隙；迟到的包：保持终点，`qd_ramp` 以同一速率 a_j 降到 0（从 v_max 降到 0 需 [57, 80, 55, 68, 15, 24, 9] ms）。
- 速度包络（libfranka 0.15，系统镜像 5.9 以前的常数）：朝上限 `min(v_max, max(0, -offset + sqrt(max(0, gain (upper - q))))) - tolerance`，朝下限对称；tolerance = 0.001 rad/s。
- PC 端指令（推理运行时已实现，`fr3_joint_command_kernel`）：动作 x → 有界请求 `a = x / sqrt(1 + x^2)` → EMA（权重 0.5）→ 速度请求 = 请求 × v_max（动作尺度）→ 加速度限制 |v − v_prev| ≤ 5 rad/s² × 0.0166667 s = 0.0833333 rad/s → 保持目标 q* += v · dt → 投影到 `q_meas ± w`（anti-windup，w 见 2.2）→ 夹到关节限位内缩 0.1 rad → 执行速度 = (q*_k − q*_(k−1)) / dt，限在 ±v_max。IPC 只接收 60 Hz 的 q*_k。
- windup 界 w = windup 力矩 / K + v_max × (14 tick × 4.167 ms)（最大臂指令延迟 + 最大本体感知延迟）。

### 2.2 每关节参数

| # | 关节 | K [N m/rad] | D [N m s/rad] | tau_max [N m] | 关节限位 [rad] | 保持目标限位 [rad] | 速度上限 [rad/s] | v_max（动作尺度）[rad/s] | windup 力矩 [N m] | windup 界 w [rad] |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | fr3_joint1 | 600 | 64 | 87 | [-2.7437, 2.7437] | [-2.6437, 2.6437] | 2.62 | 0.8 | 20 | 0.08 |
| 2 | fr3_joint2 | 1000 | 90 | 87 | [-1.7837, 1.7837] | [-1.6837, 1.6837] | 2.62 | 0.8 | 20 | 0.0666667 |
| 3 | fr3_joint3 | 600 | 62 | 87 | [-2.9007, 2.9007] | [-2.8007, 2.8007] | 2.62 | 0.8 | 18 | 0.0766667 |
| 4 | fr3_joint4 | 1000 | 77 | 87 | [-3.0421, -0.1518] | [-2.9421, -0.2518] | 2.62 | 0.8 | 18 | 0.0646667 |
| 5 | fr3_joint5 | 250 | 11.2 | 12 | [-2.8065, 2.8065] | [-2.7065, 2.7065] | 5.26 | 1.2 | 6 | 0.094 |
| 6 | fr3_joint6 | 450 | 18 | 12 | [0.5445, 4.5169] | [0.6445, 4.4169] | 4.18 | 1.2 | 6 | 0.0833333 |
| 7 | fr3_joint7 | 112.5 | 6.8 | 12 | [-3.0159, 3.0159] | [-2.9159, 2.9159] | 5.26 | 1.2 | 6 | 0.123333 |

| # | 关节 | 包络 offset [rad/s] | 包络 gain [rad/s²] | 包络 upper [rad] | 包络 lower [rad] |
|---|---|---|---|---|---|
| 1 | fr3_joint1 | 0.3 | 12 | 2.7501 | -2.7501 |
| 2 | fr3_joint2 | 0.2 | 5.17 | 1.7918 | -1.7918 |
| 3 | fr3_joint3 | 0.2 | 7 | 2.9065 | -2.9065 |
| 4 | fr3_joint4 | 0.3 | 8 | -0.1458 | -3.0481 |
| 5 | fr3_joint5 | 0.35 | 34 | 2.8101 | -2.8101 |
| 6 | fr3_joint6 | 0.35 | 11 | 4.5205 | 0.54092 |
| 7 | fr3_joint7 | 0.35 | 34 | 3.0196 | -3.0196 |

### 2.3 仅仿真（真机无法设置，仅供参考）

| # | 关节 | armature [kg m²] | 名义摩擦 [N m] | 摩擦随机化 [N m] |
|---|---|---|---|---|
| 1 | fr3_joint1 | 0.195 | 0 | [0, 1.2] |
| 2 | fr3_joint2 | 0.195 | 0 | [0, 1.2] |
| 3 | fr3_joint3 | 0.195 | 0 | [0, 1.2] |
| 4 | fr3_joint4 | 0.195 | 0 | [0, 1.2] |
| 5 | fr3_joint5 | 0.074 | 0 | [0, 0.8] |
| 6 | fr3_joint6 | 0.074 | 0 | [0, 0.8] |
| 7 | fr3_joint7 | 0.074 | 0 | [0, 0.8] |

- 摩擦随机化是机器人自身摩擦补偿之后的残余库仑摩擦（静 = 动），每环境每关节独立均匀抽取；K、D 每环境每关节乘 U[0.8, 1.2]（启动时抽取；PC 端 windup 界用名义 K）。

### 2.4 起始姿态

- home：[0, -0.785398, 0, -2.35619, 0, 1.5708, 0.785398] rad；训练中 home 起始加每关节均匀噪声 ±[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3] rad。

## 3. 公共

### 3.1 节拍

- 物理 240 Hz（dt = 0.00416667 s），策略 60 Hz（每 4 个物理 tick 一步）。

### 3.2 延迟与感知随机化（每回合抽取；真机实测应落在这些范围内）

| 量 | 训练值 | 换算 |
|---|---|---|
| 手指令延迟 hand_action_delay_ticks | [0, 6] | 0–25 ms |
| 臂指令延迟 arm_action_delay_ticks | [0, 8] | 0–33.3 ms |
| 本体感知延迟 proprioception_delay_ticks（臂和手） | [0, 6] | 0–25 ms |
| 物体位姿延迟 object_pose_delay_ticks | [0, 36] | 0–150 ms |
| 物体位姿延迟抖动 object_pose_delay_jitter_ticks | 4 | 每帧 U1 − U2，U ~ U{0..4}，±16.7 ms |
| 物体位姿帧周期 object_frame_period_ticks | [8, 8] | 30 Hz |
| 物体位姿丢帧 object_frame_dropout | 0.025 | 每帧概率，丢帧时保持上一帧 |
| 固定偏差（相机外参）位置 / 旋转 | [0.003, 0.0261799] | 半径 3 mm，≤ 1.5° |
| 配准残差 位置 / 旋转 | [0.002, 0.0174533] | 半径 2 mm，≤ 1° |
| 每帧抖动 位置 std / 旋转 | [0.007, 0.0617067] | 7 mm，U[±3.54°]（各向同性轴） |
| 跟踪丢失 object_outage_rate_per_s | [0, 0] | 训练中关闭 |
| 手关节读数噪声 位置 / 速度 | [0.01, 0.1] | rad / rad/s（std）；臂关节读数无噪声 |
| 手指令发送端保持 hand_hold | [0.05, 3, [1, 6]] | 每步概率 / 关节数 / 持续步数 |
| 整条指令丢失 command_miss_probability | 0.01 | 手和臂同时，每步概率 |

### 3.3 关节顺序

- Sharpa（SDK 与策略同序）：right_thumb_CMC_FE, right_thumb_CMC_AA, right_thumb_MCP_FE, right_thumb_MCP_AA, right_thumb_IP, right_index_MCP_FE, right_index_MCP_AA, right_index_PIP, right_index_DIP, right_middle_MCP_FE, right_middle_MCP_AA, right_middle_PIP, right_middle_DIP, right_ring_MCP_FE, right_ring_MCP_AA, right_ring_PIP, right_ring_DIP, right_pinky_CMC, right_pinky_MCP_FE, right_pinky_MCP_AA, right_pinky_PIP, right_pinky_DIP
- FR3：fr3_joint1, fr3_joint2, fr3_joint3, fr3_joint4, fr3_joint5, fr3_joint6, fr3_joint7

### 3.4 基座、桌面与安装

- 世界系里 FR3 基座（link0）位于 [-0.5, 0, 0] m，姿态 xyzw [0, 0, 0, 1]；桌面高度 z = 0 m，与基座安装面齐平；训练中每回合基座相对桌面上下移动 ±0.01 m。
- 桌面范围（世界系）x [-0.25, 0.3] m、y [-0.35, 0.35] m（基座系 x [0.25, 0.8] m），厚度 0.3 m（仅仿真）；物体出界（世界系）x [-0.45, 0.5]、y [-0.55, 0.55] m。
- 手的安装（训练）：`w01_pla_p4_s2_notie_bracket_l90_dorsal_standoff45_lateral-44p05_palm31p5`；flange（link8）→ 掌心 C_MC 旋转 [[-0, -0.707107, 0.707107], [0, -0.707107, -0.707107], [1, 0, 0]]，平移 [0.0534219, -0.0534219, 0.045] m；支架 `assets/fr3_sharpa/fr3_w01_pla_p4_s2_notie_adapter.npz`，质量 0.255103 kg（不含紧固件）。真机装 V3 AxialNut 支架（同一变换，负载见 2.1）；推理运行时按变换核对，不按支架名。

### 3.5 抬升高度

- 目标高度 T = 基座高度 + H，H ~ U[0.25, 0.35] m（每回合固定）；抬升指令输入 (T − 物体高度) / 0.3 m，夹在 [-1, 2]。

## 4. 需上机核对（设置相同也可能不等价）

1. tau_ff 的单位：固件 torque_source 为 CURRENT，SDK 的 tau_ff 经 current_coeff 换成电流；E（[0.1894, 0.5285, 0.638, 1.864, 3.3] N m）与固件电流上限的对应关系未知；差动关节（拇指 CMC、拇指 MCP、四指 MCP 的 FE/AA）两台电机共用，真机力矩上限是耦合的，仿真是两个独立的 E。
2. 增益：训练值是 MIT USD 的拟合值，不是固件标称值；10/22 个关节超出厂商推荐 Kp 范围：thumb_MCP_FE 23.49（推荐 2–20）；thumb_IP 1.623（推荐 2–8）；index_MCP_AA 5.368（推荐 10–25）；index_PIP 1.623（推荐 2–8）；middle_MCP_AA 5.368（推荐 10–25）；middle_PIP 1.623（推荐 2–8）；ring_MCP_AA 5.368（推荐 10–25）；ring_PIP 1.623（推荐 2–8）；pinky_MCP_AA 5.368（推荐 10–25）；pinky_PIP 1.623（推荐 2–8）。需要用阶跃响应确认不振荡、跟踪与仿真一致。
3. 末端负载与摩擦：仿真重力补偿按完整模型（含当前手指姿态）精确计算；真机按设置的固定负载补偿。2.1 的负载取设计质量表的 V3 含紧固件值，手质量取 URDF；上机称重核对后设置实物负载。真机自身的关节摩擦补偿残差应在仿真随机化范围（2.3）内。
4. FR3 限位和速度包络用的是 libfranka 0.15、系统镜像 5.9 以前的常数；若实验室 FR3 升级到 5.9 及以上（libfranka ≥ 0.18），机器人自身的限位和包络会不同，需重新导出或保持旧版本。
5. 延迟与物体位姿误差需实测并落在 3.2 的范围内；训练中跟踪丢失关闭，真机长时间丢失跟踪属于分布外。

## 5. 来源

| 键 | 来源 |
|---|---|
| `sharpa.joint_names` | code:manipulation/sharpa_hand.py:10 |
| `sharpa.sdk_control_mode` | vendor: Sharpa firmware v3.0.11 right_hand_config mit_params, W01 manual 2.4.6 (main checkout logs/analysis/sharpa_gains_20261105/joint_config_table.txt, gain_comparison.json) |
| `sharpa.command` | code:manipulation/controllers/sharpa_mit.py:85 |
| `sharpa.policy_rate_hz` | 1 / contract:shared.control.control_dt_s |
| `sharpa.resend_rate_hz` | 1 / contract:shared.control.physics_dt_s (zero-order hold every tick) |
| `sharpa.mit_kp_nm_rad` | code:manipulation/robots/fr3_sharpa_cfg.py:91 (stiffness=None: the MIT USD's) <- code:assets/sharpa_wave/wave_01/sharpa_wave_float_base_urdf_usd/right_sharpa_wave_with_float_base/right_sharpa_wave_with_float_base_MITmode.usda:190 drive:angular:physics:stiffness [N m/deg] x 180/pi; per joint: the joint's own lines of the same layer |
| `sharpa.mit_kd_nm_s_rad` | code:manipulation/robots/fr3_sharpa_cfg.py:91 <- code:assets/sharpa_wave/wave_01/sharpa_wave_float_base_urdf_usd/right_sharpa_wave_with_float_base/right_sharpa_wave_with_float_base_MITmode.usda:189 drive:angular:physics:damping [N m s/deg] x 180/pi; per joint: the joint's own lines of the same layer |
| `sharpa.firmware_default_kp_nm_rad` | vendor: Sharpa firmware v3.0.11 right_hand_config mit_params, W01 manual 2.4.6 (main checkout logs/analysis/sharpa_gains_20261105/joint_config_table.txt, gain_comparison.json) |
| `sharpa.firmware_default_kd_nm_s_rad` | vendor: Sharpa firmware v3.0.11 right_hand_config mit_params, W01 manual 2.4.6 (main checkout logs/analysis/sharpa_gains_20261105/joint_config_table.txt, gain_comparison.json) |
| `sharpa.vendor_recommended_kp_nm_rad` | vendor: Sharpa firmware v3.0.11 right_hand_config mit_params, W01 manual 2.4.6 (main checkout logs/analysis/sharpa_gains_20261105/joint_config_table.txt, gain_comparison.json) |
| `sharpa.command_range_rad` | contract:shared.hand_actuation.stops.soft_limits_rad |
| `sharpa.hard_limits_rad` | contract:shared.hand_actuation.stops.hard_limits_rad |
| `sharpa.command_velocity_rad_s` | code:manipulation/tasks/functional_grasping/core/control/actions.py:65 |
| `sharpa.position_increment_rad` | command_velocity_rad_s x control_dt_s |
| `sharpa.effort_limit_nm` | contract:shared.hand_actuation.feedforward_scales.effort_nm |
| `sharpa.feedforward_increment_nm` | contract:shared.hand_actuation.feedforward_scales.increment_nm |
| `sharpa.coupled_aa_limits` | contract:shared.hand_actuation.stops.coupled_soft_limits (absent: off) |
| `sharpa.joint_limit_profile` | contract:shared.hand_actuation.stops.profile |
| `fr3.joint_names` | code:manipulation/robots/fr3_sharpa_geometry.py:31 |
| `fr3.libfranka_control` | deployment: libfranka 0.15 franka::Robot::control torque overload; the simulator has no torque low-pass; limit_rate only as a safety net (the user 12-08: the IPC keeps the torque rate) |
| `fr3.callback_rate_hz` | deployment: libfranka 0.15 franka::Robot::control torque overload; the simulator has no torque low-pass; limit_rate only as a safety net (the user 12-08: the IPC keeps the torque rate) |
| `fr3.torque_rate_limit_nm_s` | deployment: FCI interface limits (libfranka rate_limiting.h kMaxTorqueRate); none in the simulator |
| `fr3.impedance_law` | the real robot's form of contract:shared.base_actuation.drive.torque |
| `fr3.stiffness_nm_rad` | contract:shared.base_actuation.drive.stiffness_nm_rad |
| `fr3.damping_nm_s_rad` | contract:shared.base_actuation.drive.damping_nm_s_rad |
| `fr3.torque_limit_nm` | contract:shared.base_actuation.drive.effort_limit_nm |
| `fr3.gravity_compensation` | contract:shared.base_actuation.drive.joint_effort |
| `fr3.flange_load` | deployment: the V3 AxialNut adapter with its fasteners, the designer's mass ledger (main checkout logs/analysis/fr3_bracket_design_20261120/pla_interface_p4/alt_L2/flange_chain/two_piece_v3_cylinders/axial_nut_access/FR3_W01_PLA_P4_V3_AxialNut_mass.json, with_fasteners); contract:shared.base_actuation.robot.mount (rotation, translation_m); code:manipulation/robots/sharpa_kinematics.py:8 inertials at code:manipulation/sharpa_hand.py:41 via code:manipulation/tasks/functional_grasping/core/mdp/reference_patches.py:181 |
| `fr3.ramp.duration_s` | contract:shared.control.control_dt_s |
| `fr3.ramp.rule` | contract:shared.base_actuation.command.tick_target; code:manipulation/controllers/fr3_joint_delta.py:98 |
| `fr3.ramp.velocity_limit_rad_s` | contract:shared.base_actuation.command.velocity_limit_rad_s |
| `fr3.ramp.envelope_offset_rad_s` | contract:shared.base_actuation.command.velocity_envelope.offset_rad_s |
| `fr3.ramp.envelope_gain_rad_s2` | contract:shared.base_actuation.command.velocity_envelope.gain_rad_s2 |
| `fr3.ramp.envelope_upper_rad` | contract:shared.base_actuation.command.velocity_envelope.upper_rad |
| `fr3.ramp.envelope_lower_rad` | contract:shared.base_actuation.command.velocity_envelope.lower_rad |
| `fr3.ramp.envelope_tolerance_rad_s` | contract:shared.base_actuation.command.velocity_envelope.tolerance_rad_s |
| `fr3.ramp.velocity_target_rate_rad_s2` | deployment: the IPC's 1 kHz interpolation (the user 12-08; no training change): 0.9 x torque_rate_limit_nm_s / damping_nm_s_rad |
| `fr3.ramp.segment_start` | deployment: the IPC's 1 kHz interpolation (the user 12-08; no training change) |
| `fr3.pc_command.kernel` | code:manipulation/controllers/fr3_joint_delta.py:45 |
| `fr3.pc_command.bounded_request` | code:manipulation/controllers/fr3_joint_delta.py:45 |
| `fr3.pc_command.filter_weight` | contract:shared.command_filter.weight |
| `fr3.pc_command.max_joint_speed_rad_s` | contract:shared.base_actuation.command.max_joint_speed_rad_s |
| `fr3.pc_command.max_joint_acceleration_rad_s2` | contract:shared.base_actuation.command.max_joint_acceleration_rad_s2 |
| `fr3.pc_command.acceleration_step_rad_s` | max_joint_acceleration_rad_s2 x control_dt_s |
| `fr3.pc_command.windup_torque_nm` | contract:shared.base_actuation.command.windup_torque_nm |
| `fr3.pc_command.windup_delay_ticks` | contract:shared.sensor_model.arm_action_delay_ticks[1] + proprioception_delay_ticks[1] |
| `fr3.pc_command.windup_bound_rad` | windup_torque_nm / stiffness_nm_rad + max_joint_speed_rad_s x windup_delay_ticks x physics_dt_s; code:manipulation/tasks/functional_grasping/core/control/arm_actions.py:89 |
| `fr3.pc_command.joint_limit_margin_rad` | contract:shared.base_actuation.command.joint_limit_margin_rad |
| `fr3.pc_command.held_target_limits_rad` | joint_limits_rad +- joint_limit_margin_rad |
| `fr3.joint_limits_rad` | contract:shared.base_actuation.robot.joint_limits_rad |
| `fr3.velocity_limit_rad_s` | contract:shared.base_actuation.drive.velocity_limit_rad_s |
| `fr3.start.home_rad` | contract:shared.base_actuation.starts.home_rad |
| `fr3.start.home_noise_rad` | contract:shared.base_actuation.starts.home_noise_rad |
| `common.physics_rate_hz` | 1 / contract:shared.control.physics_dt_s |
| `common.policy_rate_hz` | 1 / contract:shared.control.control_dt_s |
| `common.decimation` | contract:shared.control.decimation |
| `common.physics_dt_s` | contract:shared.control.physics_dt_s |
| `common.sensing.hand_action_delay_ticks` | contract:shared.sensor_model.hand_action_delay_ticks |
| `common.sensing.arm_action_delay_ticks` | contract:shared.sensor_model.arm_action_delay_ticks |
| `common.sensing.proprioception_delay_ticks` | contract:shared.sensor_model.proprioception_delay_ticks |
| `common.sensing.object_pose_delay_ticks` | contract:shared.sensor_model.object_pose_delay_ticks |
| `common.sensing.object_pose_delay_jitter_ticks` | contract:shared.sensor_model.object_pose_delay_jitter_ticks |
| `common.sensing.object_frame_period_ticks` | contract:shared.sensor_model.object_frame_period_ticks |
| `common.sensing.object_frame_dropout` | contract:shared.sensor_model.object_frame_dropout |
| `common.sensing.object_fixed_bias_position_radius_m` | contract:shared.sensor_model.object_fixed_bias_position_radius_m |
| `common.sensing.object_fixed_bias_rotation_max_rad` | contract:shared.sensor_model.object_fixed_bias_rotation_max_rad |
| `common.sensing.object_fit_residual_position_radius_m` | contract:shared.sensor_model.object_fit_residual_position_radius_m |
| `common.sensing.object_fit_residual_rotation_max_rad` | contract:shared.sensor_model.object_fit_residual_rotation_max_rad |
| `common.sensing.object_jitter_position_std_m` | contract:shared.sensor_model.object_jitter_position_std_m |
| `common.sensing.object_jitter_rotation_max_rad` | contract:shared.sensor_model.object_jitter_rotation_max_rad |
| `common.sensing.object_outage_rate_per_s` | contract:shared.sensor_model.object_outage_rate_per_s |
| `common.sensing.object_pose_age_max_s` | contract:shared.sensor_model.object_pose_age_max_s |
| `common.sensing.hand_joint_position_noise_std_rad` | contract:shared.sensor_model.hand_joint_position_noise_std_rad |
| `common.sensing.hand_joint_velocity_noise_std_rad_s` | contract:shared.sensor_model.hand_joint_velocity_noise_std_rad_s |
| `common.sensing.hand_hold_probability` | contract:shared.sensor_model.hand_hold_probability |
| `common.sensing.hand_hold_joints` | contract:shared.sensor_model.hand_hold_joints |
| `common.sensing.hand_hold_steps` | contract:shared.sensor_model.hand_hold_steps |
| `common.sensing.command_miss_probability` | contract:shared.sensor_model.command_miss_probability |
| `common.geometry.base_position_m` | contract:shared.base_actuation.robot.base_position_m |
| `common.geometry.base_quaternion_xyzw` | code:manipulation/robots/fr3_sharpa_cfg.py:37 |
| `common.geometry.table_top_z_m` | contract:shared.table_rules.table_surface_height_m |
| `common.geometry.table_box_x_m` | contract:shared.base_actuation.cell.table_box_x_m |
| `common.geometry.table_box_y_m` | contract:shared.base_actuation.cell.table_box_y_m |
| `common.geometry.table_box_thickness_m` | contract:shared.base_actuation.cell.table_box_thickness_m |
| `common.geometry.table_height_shift_half_range_m` | contract:shared.base_actuation.cell.table_height_shift_m.uniform_half_range |
| `common.geometry.out_of_bounds_x_m` | contract:shared.base_actuation.cell.out_of_bounds_x_m |
| `common.geometry.out_of_bounds_y_m` | contract:shared.base_actuation.cell.out_of_bounds_y_m |
| `common.geometry.mount_name` | contract:shared.base_actuation.robot.mount.name |
| `common.geometry.mount_rotation_flange_to_palm` | contract:shared.base_actuation.robot.mount.rotation |
| `common.geometry.mount_translation_flange_to_palm_m` | contract:shared.base_actuation.robot.mount.translation_m |
| `common.geometry.adapter_file` | contract:shared.base_actuation.robot.mount.adapter.file |
| `common.geometry.adapter_mass_kg` | contract:shared.base_actuation.robot.mount.adapter.mass_kg |
| `common.lift.target_height_above_base_range_m` | contract:stage.lift.target_height_above_base_range_m |
| `common.lift.full_rise_m` | contract:stage.lift.command.full_rise_m |
| `common.lift.command_clamp` | contract:stage.lift.command.clamp |
| `sim_only.sharpa.armature_kg_m2` | code:assets/sharpa_wave/wave_01/sharpa_wave_float_base_urdf_usd/right_sharpa_wave_with_float_base/right_sharpa_wave_with_float_base_MITmode.usda:193 physxJoint:armature; per joint: the joint's own lines of the same layer |
| `sim_only.sharpa.joint_friction` | code:assets/sharpa_wave/wave_01/sharpa_wave_float_base_urdf_usd/right_sharpa_wave_with_float_base/right_sharpa_wave_with_float_base_MITmode.usda:194 physxJoint:jointFriction; per joint: the joint's own lines of the same layer |
| `sim_only.sharpa.joint_max_velocity_rad_s` | code:assets/sharpa_wave/wave_01/sharpa_wave_float_base_urdf_usd/right_sharpa_wave_with_float_base/right_sharpa_wave_with_float_base_MITmode.usda:195 physxJoint:maxJointVelocity [deg/s]; per joint: the joint's own lines of the same layer |
| `sim_only.sharpa.passive_joint_damping` | code:manipulation/robots/fr3_sharpa_cfg.py:91 |
| `sim_only.fr3.armature_kg_m2` | contract:shared.base_actuation.drive.armature_kg_m2 |
| `sim_only.fr3.friction_nominal_nm` | contract:shared.base_actuation.drive.friction_nm |
| `sim_only.fr3.friction_randomization_nm` | contract:shared.arm_friction.ranges_nm |
| `sim_only.pd_gain_scale_range` | contract:shared.pd_gains.scale_range |
| `sim_only.pd_gains_randomized` | contract:shared.pd_gains.gains |
| `sim_only.contact_friction_ranges` | contract:shared.friction.ranges |
| `sim_only.object_density_range_kg_m3` | contract:shared.object_mass.density_range_kg_m3 |
| `sim_only.object_max_mass_kg` | contract:shared.object_mass.max_object_mass_kg |
