# AdjustOnTable

在桌面上把物体和手调整到参考抓取（最终掌位姿、5 个指尖 pad 的位置与朝向、参考手指 S2），然后举起，在本回合抽到的高度保持 0.2 s。任务入口为 `Isaac-FunctionalGrasping-AdjustOnTable-v0`；默认目标 `sharpa_s011_contact` 使用 2026-10-27 实验 A 组的新接触参考。数据集关节角是实测 `hand_qpos_grasp_rad`，不是 squeeze 控制命令。

每个回合从自己的起点爬一条回合内行阶梯（`ladder.py`，方案 C，2026-11-25 起；方案 D，2026-11-26 起，见下一节）：没有跨回合的课程和晋级，也不从 Contact checkpoint 交接。只能从头训练（checkpoint schema 109）。

## 提升行累计保持（2026-12-11，`exp/lift-cumulative-hold-20261211`，schema 169；与下文冲突处以此为准）

用户 12-11 的决定（`logs/analysis/late_collapse_20261211/IMPL_BRIEF_lift_cumhold.md`）：

- 第 11、11.2、11.4、11.6、11.8、12 行依次进行，每行一个回合内计数 q（复位 / 续接时为 0，存在 `LadderState.c` 的该行列）。每个控制边界只给当前行记账：这一控制步的 4 个物理 tick 全部合格（`lift.LiftState.interval_hold`）时 q += 1 并付该行总额 / 12（第 11 ~ 11.8 行每次 1.25，第 12 行每次 100 / 12）；不合格付 0，q 保留。q = 12 过该行，第 12 行即成功并结束回合。
- 每 tick 的合格条件：提升行且运行中、手侧离桌（5 N 合计容差）、该行掌带与指垫带（第 12 行为最终带）、|z_obj − T| ≤ 该行高度容差，以及物体中心稳定：物体根部位置环（过去 48 tick 加当前，0.2 s）全部有限且与最旧样本的最大距离 ≤ 1 cm（替代原来的掌漂移）。无接触条件、无离桌条件、无放回否决。
- 删除放回（put-back）回到第 11 行的规则及其"任意回退"的高度追扣触发；高度追扣只剩 2.5 cm 回退。原放回检测器改为放下边沿（`lift.SET_DOWN_*`）：B10 之后物体在桌上且手对物体力 ≤ 0.1 N 连续 12 tick，每次连续放置只释放一次滑移参考，下一次观测重新取；不换行、不扣钱。
- critic：`lift_context` 9 列为 `lift_row_count_fraction`（当前普通提升行 q / 12）、`strict_row_count_fraction`（第 12 行 q / 12）、`object_drift_over_radius`（环最大距离 / 1 cm，截到 [0, 2]，环无效时为 0），删除 `put_back_fraction`；`ladder_context` 的 `deepest_count_progress` 在提升行读当前行的 q / 12。
- 日志：`LadderLift/` 下每个提升行的合格区间占比、每回合通过次数、带中断的通过占比，以及累计成功率和旧的连续判定（第 12 行连续 12 个合格区间）成功率；每目标 `lift_contiguous_success_rate`。

## 提升 v2 与手指掩码（2026-11-28，`exp/fr3-lift-v2-20261128`，schema 116；与下文冲突处以此为准）

用户对 `logs/analysis/flip_review_20261128/LIFT_SUPPORT.md` 第 0 节的决定（最终 lift 规则）：

- 目标：第一次 C 时用物体中心的真实高度存一个精确目标 T = z_obj(C) + dH，之后（包括放回后重拿 C）不再改；C 之前是临时的起点高度 + dH。actor 的 `lift_command` 是 (T − 自己带噪声的物体高度) / 30 cm，截到 [−1, 2]；critic 的 `lift_command_true` 用仿真高度。判定与高度 best-so-far 都用真实中心高度对同一个 T。
- dH ~ U(10, 30) cm（原 1–15 cm）；`LIFT_FULL_RISE_M` = 30 cm。
- 高度容差：第 11 / 11.2 / 11.4 / 11.6 / 11.8 / 12 行为 5.0 / 4.3 / 3.6 / 2.9 / 2.2 / 1.5 cm；没有逐行最小上升。
- 桌面支撑：六个提升行都允许物体另一端搭在桌上（去掉物体离桌 ≤ 0.1 N）；其余条件不变（物理持有、参考抓取见证、行内掌带、指垫 2 cm / 25°、窗口内掌漂移 ≤ 1 cm、手侧对桌 ≤ 5 N）。P 仍是离桌的诊断指标。
- 掉落：删除 (b) 掌系滑移 3 cm、(c) 失去参考手指受力两个结束条件和它们的 −5。保持被打断就重新计时。放回桌上（C 之后在提升行，物体桌面反力 > 0.1 N 且每个手部 body 对物体的力 ≤ 0.1 N，连续 50 ms，`lift.PUT_BACK_*`）在下一个控制边界回到第 11 行并撤销 C（要重新拿 C0 的 0.2 s）；T、高度记录、已付行（paid_mask、第 12 行的 S_best）保留，重做的行不再付钱。结束条件只剩越界、过载、15 s 超时。
- 高度引导：best-so-far 40 /m（`best_progress.HEIGHT_PROGRESS_RATE`），T 存下后从第 11 行起开放，只在物理持有时更新，不持有时冻结；没有"已举起"门。删除桌面卸载 H 和 C 之后的承重记录（续接池 codec v22 去掉 H 列）。
- 手指掩码（按行）：第 0 行和 ref 行只引导、只检查参考（接触）手指。每指账本对参考手指从第 0 行起付钱，非参考手指在第 0 / ref 行跟踪最好值不付钱、第 1 行起只付超过它的部分（掩码就是关着的门）。最差手指记录和关节 RMS / 最大值各拆成"参考手指"（只在第 0 / ref 行付）和"全部手指"（第 1 行起付）两个记录，切换时不跳变、不重复付。ref 行的"手已到参考"见证（第 8 行的掌门 + 指垫带）只看参考手指的指垫（`ladder.FINE_WITNESS_COLUMNS`，节点 kernel 里同一次 launch 算参考手指的指垫最大值，区间最大值 7 列）；第 1 行起的指垫门照旧看五个指垫。暴露权重不变。
- critic：`best_progress_gap` 82 列（多出参考手指记录的 gap / best / set 列和 5 位参考手指掩码），`lift_context` 10 列（去掉承重记录两列，加放回计时和 C 之后的掌系滑移），`ladder_context` 11 列（加 h_max / K：本回合到过的最高行，放回后保留）。
- 日志：每回合 `lift_put_backs`（12-11 随放回一起删除）；`ended_h` 是本回合到过的最高行。
- 起点表的连续举起检查只验证到 15 cm（`core/mdp/arm_starts.py` 的 `LIFT_CHECK_TOP_M`），重新生成起点时要改到 30 cm（这次没有重新生成）。

## Best-so-far 塑形（2026-11-27，`best_progress.py`；与下文势能描述冲突处以此为准）

用户 11-27 决定，把所有势能塑形（位姿列、手型列、hold 列、回忆 2Q、K、参考可达引导、高度势能、桌面卸载 3H）全部换成主流形式（SimToolReal / DexPBT / DextrAH-G）：对原始物理量做线性 best-so-far，每个量每回合一个最好值 B。越低越好时付 k·max(0, B − q) 并取 B ← min；越高越好时付 k·max(0, q − B) 并取 B ← max。回退不退款，失败不追扣，没有终端结算，奖励里没有 γ。每个控制步算一次，一个 Warp launch 处理全部 16 个量；K 的遍历另有 2 个 launch，B3 回忆的行距离另有 1 个 launch。

| 量 | 方向 | 门（按当前行） | k |
|---|---|---|---|
| 掌位置误差（所选掌度量的直线误差，不再取 max(e, Xc)） | 低 | 每行 | 18.75 /m |
| 掌旋转误差 | 低 | 每行 | 2 /rad |
| B3 普通回忆 Q0 = mean_F (0.5 + 0.5 L_f) l / (l + d_f)（2026-11-27，替换参考 pad 路程） | 高 | 只在第 0 行（目标有覆盖） | 2 |
| B3 方向感知回忆 Q = mean_F (0.5 + 0.25 L_f (1 + c_f)) l / (l + D_f) | 高 | 其余 recall 行（A ref/8.1–10.0，B ref–10），目标有覆盖 | 2 |
| 每根手指链从回合起点算的加权进展 P_f = w_f (D_f,0 − D_f)，w_f = 0.1 + 0.9 x_f x_p（arm 3，2026-11-27，`seated_exposure.py`：参考手按当前朝向竖直放到桌上后，手指 f 自己的碰撞点、掌 / 支架 / link7 的点在桌面以上的比例；每个控制步一次；替换均值 / 最大值两项） | 高 | 臂的手指行（B 1 起，A 8.2 起，B0 0 起） | 每指 3 /m |
| 最差手指记录 max_f D_f,0 − max_f (D_f,0 − P_f) | 高 | 同上 | 30 /m |
| 5 个 DP pad 角度：同样的每指进展与最差记录 | 高 | 同上 | 每指 0.24 /rad；1.2 /rad |
| 关节误差 RMS / 最大值 | 低 | 同上 | 0.05 / 0.05 /rad |
| 参考手深度 D | 低 | 整个在桌阶段（第一个提升行之前：B 0、ref、1–10；2026-11-27 起，要求仍只在 ref 行） | 60 /m |
| 接近方向超出锥的部分 max(0, 角度 − 100°)（2026-11-27） | 低 | 同 D（整个在桌阶段；闭门跟踪、不耦合都与 D 相同） | 5 /rad |
| 物体中心高度误差 \|z − T\| | 低 | 第 11 行起，且 C 已锁存（B 取 C 时的值，不付款） | 40 /m |
| 接触保持 G_A·(q_mem ? 1 : S2 连续段 / 0.2 s) | 高 | 每行 | 2 |
| K 的打分 h | 高 | 第 11 / 12 行，且目标有覆盖 | 4 |

- B3 回忆（用户 11-27；2a03b80b 的 `reference_recall` / `direction_reference_recall`）：d_f 是手指 f 的参考点到该连杆（DP 还包括软垫）接受面的最小距离，D_f 是同一行、同一 body、同一三角形的 sqrt(d² + l²(1 + n_r·h)/2)；L_f = `current_contact_signature`，c_f = `current_direction_score`（无载荷或无效分数取 0.5 分支）。第 0 行用普通回忆（“stage0不带方向保留，这是故意的设计”），其余 recall 行用方向感知回忆；两个量各自 best-so-far，权重 2，不耦合，闭门时 B 照常跟踪（方向量在第 0 行跟踪、之后只为超过它的部分付钱）。行距离由 `reference_guidance.ReferenceRecall` 一个带设备端掩码的 Warp launch 算（只算门现在或之后会打开的行、有覆盖的目标），逐手指归约折进 best-so-far 的 kernel。newton_pilot100x10_restmodes 的 5030 个目标全部有覆盖（≥ 2 个已验证手指），1000 个抓取的各静止模式接触完全相同。
- 臂 B0-wristmax（用户 11-27）：与 B0 相同，只是掌位置 best-so-far 量取 max(e_pos, Xc)（Xc = max_f (D_f − S_f)，手指链最大 rope 绕行超量）；掌的 ladder 门仍判 e_pos。
- 接近锥（用户 11-27；起因：Calculator 抬起 20 cm 就通过了 ref 行）：参考接近方向 = FR3 link8 的 +z，在掌坐标系里是 (1, 0, 0)（`fr3_sharpa_geometry.mount_transform()`）；加载时按参考掌位姿换到物体坐标系 a_obj（`reference_depth.ReferenceHandPoints.approach`），每个 tick 在节点 kernel 里用物体实时朝向算角度 arccos(−(R a_obj)_z)（0 = 竖直向下）。ref 行判的是 reach 误差：锥内（≤ 100°）为 D，锥外为 +inf，所以纯平移（抬升）不改变角度，永远过不了 ref 行。起点（h0 与起点已满足的行）不看锥，仍按 D = 0（用户 11-27：起点已经握住物体的，行不因锥改变）；锥只是回合内保持的条件。只改 `APPROACH_CONE_RAD` 一个常数就能移动或去掉锥（取 π 时要求与 approach_excess 都消失）。D 的 best-so-far 付款不变（抬升照样付 D，用户：付钱也无所谓）；approach_excess 只为减少 100° 以上的部分付钱，进锥之后不再付。

- 门关闭时 B 回到待定（NaN），门打开（包括重新打开）时取当时的值，不付款。除此之外换行不重置 B。
- 回合开始时 B = q(s_0)：每次 reset 后，在第一个控制步开始时（观测已刷新 target cache），把起点状态的值装入 B，不付款（`BestProgress.seed`，每步一次 launch）。H 等第一个完整窗口。池恢复则把恢复状态的值装入 B，不付款（`install`）。
- 耦合行（B 1–10，A 8.2–10.0）上，掌和手指各量的付款乘 0.1 + 0.9 q_mem，B 照常全额更新。
- 以下情况不付款：停摆（掉落或过载锁存）、失败那一步、非有限值、无效状态（掌和关节读 target_metrics_valid）、非有限力（hold）。
- 按臂的配置只在一处（`best_progress.ARMS`、`GATE_RULES`）。任务状态配置 `shaping_arm`（B / A / B0）必须与 `ladder_layout` 对应；B6 臂已取消。
- critic 新增 `best_progress_gap` 组（原值，48 列）：每个量的落后量（q − B 或 B − q）、B（待定时为 0）和"已设定"标记。actor 不读。
- 压桌不再从 H 扣分，只剩物体压桌软代价。每个目标的回合指标里有 `<term>_paid`。
- 删除：`potential_kernel.py`、`palm_way_excess.py`、`reach_guidance.py`，recall 2Q 的 kernel，lifecycle 的 credit，换行端点，手型列重组，lift 的高度势能，节点 kernel 与 rope 里的 tail-log 组合，hold 列的 follower（各行 rise/fall 时间）和行表里的 w_node / w_dir / w_joint（`potential.py`）。

## 手–物体安全（2026-11-27，`object_safety.py`）

- 手–物体过载不再按单个 body 判（原来 45 N 瞬时或 25 N × 5 tick 就结束）。唯一的兜底是：手与 FR3 臂/支架对物体的总接触力做 EMA（α 0.1，每个物理 tick），≥ 100 N 时锁存并结束（`hand_object_overload`）。非有限的手力样本也会锁存。
- 软代价 `hand_object_force_cost`：每个手 body（含拇指和手掌）用统一阈值 25 N，按 0.05 /s/N 计，对 body 求和，上限 3 /s。
- 诊断（只记日志，`SafetyDiag/*`）：旧单 body 规则"本会触发"的次数，以及手–桌过载的触发次数，分瞬时 / 持续两类，并给出触发 tick 的 argmax body 直方图。手–桌规则不变。

## 方案 D（2026-11-26，`logs/analysis/fr3_ladder_20261125/PLAN_D.md` 及其附录 B；与下面方案 C 的描述冲突处以此为准）

- 行：B = [0, ref, 1..9, 10, 11, 11.2, 11.4, 11.6, 11.8, 12]（K 18），A = [0, ref, 1..8, 8.1, 8.2..9.8, 10.0, 11, 11.2, 11.4, 11.6, 11.8, 12]（K 27）。接触行、参考可达行 ref、提升行 11 … 11.8 与第 12 行顺序；几何行和最终保持行在各自的嵌套段内并行计数，同一边界一次付清：最深完成行 7.5 + 7.5 m（B3 的端点 margin），同时通过的行各 15；提升行各 15（一次）；第 12 行共 100，按保持步数分摊（best-so-far）。2026-11-27 起没有离桌行 P（用户：第 11 行要求离桌 + 高度 + 0.2 s，P 冗余，其“任意高度离桌”的 15 撤销）。
- 手指行（B 1–9、A 8.2–9.8）和最终保持行带 S2 门；ref：整只参考手（含指尖 pad、参考关节角）连同支架和 link7 放在物体实时位姿上，D = 桌面以下深度，D = 0 保持 0.2 s，并且这 0.2 s 的每个 tick 参考接近方向都在 100° 锥内；引导 6 / (1 + D / 5 cm) 每行都开。
- 高度在物体中心：一个势能 6 q_w(d) 每行都开，C 之前单侧、C 时重锚到 z_obj(C) + dH、之后双侧；第 12 行判 |z_obj − T| ≤ 1 cm；actor 的举升指令是物体目标高度。C 之后 B3 的承重记录（权重 3），没有回桌代价。
- 提升阶段（用户 11-27，`ladder.py`、`lift.py`，B3 的空中保持）：C 在第 11 行决定（C0 的 0.2 s 后）。之后每个提升行要求物体中心距 T 不超过该行的高度容差（11：5.0 cm，11.2：4.2，11.4：3.4，11.6：2.6，11.8：1.8；第 12 行 1 cm），物体与手侧都离桌（手侧对桌合力 ≤ 5 N），掌带取 B3 的 airborne_hold_bands：final + (1 − α)(loose − final)，α = 0、0.2、…、0.8（loose 为 5 cm / 20°；pad 保持最终带），第 12 行为最终带；每行有自己的 0.2 s 窗口（进入该行时窗口重新计数），严格按顺序确认。提升行各付 15（一次），第 12 行共 100：每个新达到的连续保持步付 100 / 12（best-so-far，断开后已付不收回，重新开始的窗口只付超过最好记录的部分）。高度 best-so-far（40 / m）与桌面卸载 H 从第 11 行起、C 锁存后开放；没有稠密高度项。脚本化的奖励地形测试（`test_reward_landscape.py`）验证：高于带的任何高度每步都不比带内多付，单调上升到 T + 15 cm 时超出带后累计不再增加，0.2 s 带内保持多于同时长的任何带上轨迹。
- 提升阶段的掉落终止（用户 11-27，`lift_drop.py`，`object_dropped`，-5）：只在目标行为第 11 行或之后且 C 已锁存时生效（之前桌上调整中的抬起、放下、重新抓取不受影响）；首个生效 tick 记录物体在掌坐标系下的位置；掉落为以下任一：物体桌面反力 > 0.5 × 重量持续 50 ms；物体在掌坐标系下偏离超过 3 cm；没有任何已验证参考手指接触持续 50 ms。
- FR3 臂的关节 PD 与桌面力代价（用户 12-01，`exp/fr3-implicit-pd-20261201`；取代 11-27 的显式力矩阻抗和桌面夹紧 `exp/fr3-table-clamp-20261127`）：臂是 PhysX 的隐式关节驱动（同 SimToolReal），K = (600, 1000, 600, 1000, 250, 450, 112.5) N·m/rad，D = (64, 90, 62, 77, 11.2, 18, 6.8) N·m·s/rad，驱动力限在力矩上限内；控制器每个物理步只写位置目标（斜坡位置）、速度目标（斜坡速率，斜坡结束后为 0）和关节力矩（PhysX 重力补偿），一个 Warp kernel（`manipulation/controllers/fr3_joint_delta.py`、`core/control/arm_actions.py`）；没有力带、力矩预算、力矩速率限制和桌面夹紧。增益随机化（×U[0.8, 1.2]）写入 PhysX 驱动。桌面力代价（`table_force_cost.py`、`table_force_excess_cost`）：每个物理步取被监视物体（手的各 body、臂 / 支架各 body）实测桌面力中最大者超过 20 N 的部分，控制步内取平均，按 0.075 / (N·s) 计价；手 / 臂对桌的软代价关闭；逐 body 过载终止仍换成总桌面力 EMA（α 0.1）≥ 100 N 的兜底；手–物体兜底与软代价不变。
- 手侧触桌（用户 11-26）：任何行的保持、锁存和窗口都不再判手侧（手 + 臂 + 支架）对桌合力 ≤ 5 N——第 0 行到第 12 行、C0 的成功保持、固定最终保持、P、搬运、第 11 / 12 行窗口、承重记录的承载比例、保持列的 G_A（只剩物体压桌 ≤ 重量 + 余量）。（2026-11-27 起手–桌软代价关闭、过载终止换成总桌面力 EMA ≥ 100 N 的兜底，见“FR3 臂的关节 PD 与桌面力代价”；提升行与第 12 行要求物体和手侧都离桌。）物体压桌软代价（每秒最多 3）不变。下面方案 C 各条里“手侧离桌 / 手离桌”的要求作废。

训练默认 TargetSet（`scripts/functional_grasping/adjustontable/train_8gpu.sbatch`，2026-11-25 起）：`newton_pilot100x10_restmodes`（digest b3b6140214ef；每个 pilot 抓取在每个允许的静止模式上：100 个物体槽（每个物体一个槽，TargetSet schema 4 起静止姿态属于目标）、503 个物体–模式对、5,030 个目标，目标 id = 原 id × 32 + 模式 + 1）。参考接触表与 patch 表是它自己的、按新 id 排列；手指节点的绕行网格沿用 1,000 个抓取的表，按 `TargetSet.grasp_ids`（静止模式目标 → 原抓取）读取；采样器和续接池直接按新 id 记账。此前为 `newton_pilot100x10_v3mass`。

物体到环境的分配（用户 11-25，`core/scene/clone_strategy.py`，只在建场景时）：多卡时按物体分片——一个物体的所有静止模式槽在同一个 rank，各 rank 的物体数尽量相等（100 个物体：4 卡各 25 个，8 卡 12 或 13 个；`core/targets/object_sharding.partition_objects`）；rank 内每个槽的环境数是精确配额（槽权重 w_c = 1 / (本地物体数 × 该物体的本地模式数)，每个槽取份额的下取整或上取整，余数按最大余数分配；环境数不少于物体数时，所有槽下取整都为 0 的物体先各分到一个余数，放在它余数最大的槽上，所以每个物体至少有一个环境——2026-11-26，Codex r13：newton_table_collision 的 100 个物体 385 个槽在 1 × 128 时原来有 49 个物体没有环境；普通最大余数已经覆盖每个物体时配额不变），环境按黄金比点 frac((i + 0.5) φ) 的秩交错（φ 为黄金比共轭），确定、各进程相同，SAPG 块和平滑 lane 等连续区间都接近比例；SAPG leader 的训练 lane 不少于本地物体数时，每个物体至少占一条 leader lane（交换两条 lane 的槽，配额不变；2026-11-26，Codex r11：8 卡 × 64 环境时原来有物体不在 leader 里，它的目标从不被采样器计数）。leader lane 由 `env.sapg_blocks`（agent 的 SAPG 块数，无 SAPG 为 1）和 `env.smoothness_lanes`（`agent.hand_command_smoothness.lanes`）决定，`train.py` 在建场景前从 agent 配置写入这两项（`clone_strategy.bind_leader_layout`；2026-11-26，Codex r13：原来从 `policy_block` 观测组推断块数，关掉 SAPG 的 agent 与场景预留的 leader 不一致），runner 构造时在每个 rank 上按环境配置核对。分片和每个 rank 权重的 sha256 记在 checkpoint 契约 `object_cloning` 里（`object_balanced_exact_quotas_every_object_first_golden_ratio_order_leader_lane_per_object_v4`）。

TargetSet schema 4 起静止姿态属于目标：`newton_pilot100x10_restmodes` 只有 100 个物体槽（每个物体一个槽），所以 rank 内各本地物体的槽权重相等（w_c = 1 / 本地物体数）；每次 reset 在本物体的（抓取, 模式）行里抽目标，模式随回合变化。

## 回合内行阶梯（方案 C，2026-11-25）

设计：`logs/analysis/fr3_ladder_20261125/PLAN_C_v2.md`（第 1–8、10 节有约束力；附录 R2 优先于正文）。两个实验臂由 task state 配置选择：`ladder_layout`（`"B"` 13 行，手指部分从第 1 档起；`"A"` 22 行，手指部分从 8.2 起）和 `palm_points`（`"wrist"` 腕的距离；`"six"` 六点 m6，`palm_points.py`）。

### 行

代码里用行号 k = 1..K，行名（0、1、8.1、9.6、10.0、11、12）只出现在日志和合同里。每行存显式的参与标志（`palm_gate`、`pad_gate`、`contact`、`node`、`shape`、`coupled`、`recall`、`kept`、`completion_contact`、`contact_required`、`lift_active`、`lift_strict`）和有限数值（掌位置 / 旋转、pad 路程 / 角度、回忆长度 l、regime level）；某量不判定时标志为 0，数值写参考带（s = 0：0.20 m / π），合同按内容记录整张表（`stage.ladder.layout`）。

- 带：band(s) = final·(max(ref, final)/final)^(1 − s/10)，float32；掌参考 0.20 m / π、最终 2 cm / 10°；pad 路程最终 2 cm；pad 角度参考 π、最终 25°：147.75 / 121.3 / 99.6 / 81.7 / 67.1 / 55.1 / 45.2 / 37.1 / 30.5 / 25.0°（s = 1..10）。
- B：第 0 档（参考 S2 保持，无位姿），第 1–9 档（掌和 pad 都是第 j 档；手指部分、记忆耦合、回忆都开），第 10 档（最终保持），第 11、12 档。
- A：第 0 档，第 1–8 档（只判掌），8.1（第 8 档的掌带 + 参考 S2），8.2–9.8（掌取 s = 8 + 0.2 j，pad 取第 j 档，j = 1..9；手指部分、耦合、回忆都开），10.0（最终保持），第 11、12 档。
- 保持行（接触行、几何行）：12 个完整控制区间（0.2 s）。区间合格 = 每个 tick 目标度量有效且无过载（方案 D 起不判手侧触桌），并且按标志：区间内掌 / pad 误差最大值在限值内（NaN 只让判定它的行失败），接触行每个 tick 都有参考 S2。
- 最终保持行：旧成功锁存（最终带、参考手指持有、手离桌，48 个物理 tick）。第 11 行：C 之后的空中保持窗口，任意高度；第 12 行：同一窗口且 link8 在 H_abs ± 1 cm，确认即成功、结束回合。

### 状态与事件

- 每个环境：h ∈ 0..K（已确认的行数，当前行 b = min(h + 1, K)）、当前行计数 c、起点行 h0、两个 int64 位掩码（confirmed = 前 h 行、paid）、paid_count。按行决定的张量（容差、门槛与引导标志、l、接触标志、`lift.active` / `strict`）在换行时绑定（`task_state.bind_row`）。
- 控制区间由真实的物理 `_tick` 累计（`LadderState.accumulate`；融合路径在 `tick_kernel._tick_fixed_final_hold`，不增加 launch）：四个误差和深度 D 的逐 tick 最大值（NaN 传播）、有效且无过载、每个 / 某个 tick 的参考 S2。
- 事件每个控制步一次，在 `success` 终止项里（排在 time_out、过载、出界之后）：
  - 失败步：h、c、掩码冻结，照写 Δpaid = 0、结束快照，并开启新区间。
  - 严格顺序：只有当前行计数；c 满 12 时确认该行（paid 位），完成第 12 个区间的那个区间不算下一行。
  - 最终保持行：本步开始时就在该行，且旧锁存成立。第 11 / 12 行：本步开始时的窗口，逐行确认（用户 11-25："一步步晋级"）：进入第 12 行时 strict_run 清零（window_run、掌的环形缓冲和 C 保留），第 12 行要在第 11 行确认之后自己的 0.2 s 窗口。
- 实现：每个控制步两次 Warp launch（`ladder_kernel.py`，含尝试统计、漏斗、快照、换行绑定、时钟、手型两部分重组和记忆耦合日志；切行环境的势能端点）；torch 版本 `ladder.advance_reference` 是参考，两种 layout 上逐位比较。没有 GPU→CPU 同步。

### 支付与起点

- 每个新 paid 位付 15（`rewards.ladder_milestone` 读 `step_delta_paid`），每回合每行一次，任何结束都保留；超时那一步若确认照付，并照扣 −5。A 最多 330，B 最多 195；每个边界最多付一行。
- 原生起点（悬停、近起点）：top = 起始状态正运动学满足的最高行（几何行的前缀，接触行——第 0 档、A 的 8.1——不挡前缀、只在后面的几何行也满足时随之通过；只看几何、只判启用的误差，无效为 0）。用户 11-25 定稿，只有一种规则：在复位时（第一个观测之前）h = h0 = top，top 及以下所有行即算通过（不付、不保持），当前行 top + 1 立即绑定，第一个观测和第一个控制区间就是当前行的（设计复核 11-25 (a1)）；top = 0 从第 0 档开始（例：A 的起点满足到第 7 档则跳过第 0 档、到 8.1 练接触；满足到 9.0 而不满足 9.2 则直接以 9.2 为目标）。事件里没有起点块循环。
- 池恢复：h = h0 = 该帧的 `donor_h`（donor 已过的行保持已过、不再付），c = 0，高度命令沿用 donor 的；最终保持行的 donor 恢复到第 11 行（C0 / C 从物理重新开始）。原生起点每回合抽一次高度（U(1, 15) cm）。

### 时钟与切行

- 成功保持计数在进入最终保持行和第 11 行时清零；全回合最好记录保留。旧 success_hold_record 在接触行只在有参考 S2 时累积（`episode_completion_contact` = completion_contact 或 contact）。
- 切行那一步不做塑形结算（2026-11-27 起；best-so-far 的门在同一步的奖励阶段读新行）。

### 回合结束

15 s；在第 12 行成功、超时、过载或出界时结束。出界（`out_of_bounds.py`，用户 11-27）：物体中心低于桌面 2 cm，或离开桌面外扩 0.20 m 的框（x −0.45 … 0.50，y −0.55 … 0.55；桌子本身尺寸不变；此前是桌面本身），扣 −5；拿在手里靠近或越过桌边不再结束回合。每次出界按原因计数（物理异常、0.2 s 内手接触过的掉落、从桌上掉落、框外被拿着、框外自由），计数器在 GPU 上，每次更新读一次（`Metrics/out_of_bounds/*` 和控制台一行）。超时项在每个到达时限的步都扣 −5。没有掉落终止。

### critic

- `ladder_context`（原值，不归一化，7 列，两臂相同；用户 11-25 定稿）：h / K、当前行保持进度 min(c / 12, 1)，以及目标行 b = min(h + 1, K) 的 B3 式进度 encode(1 + (tol_b − e) / width_b)：掌位置（所选掌度量）、掌旋转、pad 门标志、pad 路程、pad 角度（无 pad 门的行——第 0 档在内——pad 两列为 0，B3 course_hand_progress 的门语义）；误差非有限的列读 0。宽度（`ladder.LadderTable.progress_width`，设计复核 11-25 (a2)）：前一行的限值减本行的；第 0 档用 s = 0 点（0.20 m / π）到第 1 档的步长（4.11 cm / 45.18°）；第 0 档以后的接触行（A 的 8.1，判第 8 档的掌带）用前一行（8.0）的宽度（0.821 cm / 5.97°）；第 11、12 行宽度为 0，B3 的零宽规则读常数 1（最终带由 final_band_* 列给出）。验收口径：同一臂、同一输入 ⇒ 同一组仍可付的行；第 11 / 12 行的稳定窗口读掌的历史，所以保留最终保持时钟和 lift 窗口的 critic 输入。actor 不读。
- `contact_stage_context`：成功保持进度（1 列）；`contact_memory_context` 4 列；`best_progress_gap` 48 列（见上）；`lift_context` 不变。

### 目标采样、balanced tail、续接池

- 采样器的 r_{t,k} 为 T × K，按 `ended_h` 统计（含不付钱的行）；balanced tail 的分子 = 原生悬停 leader 回合中 ended_paid > 0 且未失败。
- 池候选只认 Δpaid > 0 的帧（且 h ≤ 最终保持行），行字段存该帧的 `donor_h`；恢复在绑行、forward、刷新之后把恢复状态的值装入 best-so-far 的 B（H 用 donor 最近一个完整窗口），不付款（`best_progress.BestProgress.install`）。

### 版本与日志

- 多卡（2026-11-26，rank 本地化，`rank_local.py`）：每个 rank 的目标采样器、续接池和参考表只含本 rank 物体的目标，rank 之间不交换任何目标的数据；启动时一次 all_gather（各 rank 构建完自己的部分后核对 plan：分片、行标签、池的阶梯、日志格式、保存间隔、advantage scale 初值；某 rank 构建失败也带着失败进入这次集体通信），每次 PPO 更新一次 all_reduce（读一次；采样器更新、续接池合并、rollout 的 NaN 标志和池的精确捕获标志都折进这一个字），每次日志一次 gather_object（各 rank 先在保护下 pickle；每目标的表按合同 `training.rank_local.max_local_targets` 补齐，episode groups 只发有回合的格子；采样器和池的部分一次搬到主机），每个保存点一次 all_gather 加一次 broadcast（rank 0 发布 model 文件的结果）；checkpoint 由 model 文件和 `rank_shards/` 下每个保存点各自命名的 shard `it<N>_<token>.rank<r>of<W>.shard.pt` 与行文件 `continuation_pool_rows_it<N>_<token>.rank<r>.pt` 组成（不落在 `--resume` 解析的 `model_*.pt` 名字里），每个 rank 在下一个 model 文件发布成功后才删除上一个保存点的行文件；恢复要求相同的 W、分片和补齐长度，较旧的 checkpoint 仅在目录里有更新的 model 文件时才以空池恢复，最新 checkpoint 缺行文件则拒绝。checkpoint schema 102（现为 109，见上）。
- 计时指标：2026-11-26 起取各 rank 的最大值，之前只记 rank 0 的（`continuation_pool_time/*`；`Perf/collection_time`、`Perf/learning_time` 和 `update_time/*` 一直取最大值）。
- checkpoint schema 111（111：ref 行的接近锥和 approach_excess 引导，2026-11-27；110：桌面夹紧、无 P 的提升阶段（提升行 11 … 11.8、第 12 行 100 分摊、提升阶段掉落终止），2026-11-27；109：best-so-far 塑形、手–物体兜底，2026-11-27；108：起点规则甲；107：手型位置部分与掌绕行超量改用手指链的 rope 值（含珠子侵入深度），2026-11-26；106：桌边起点线（exp/fr3-tablenear-s2-20261126：v6 臂起点表、它的 reset、按抓取记账的采样器；在那条线上编号 105）+ 方案 D 的 105，2026-11-26；105：rank 本地化 102 + 方案 D 103 / 104；99：方案 C；与 rope 线的 97、rope-lift 的 98、100 错开；101：静止姿态属于目标、精确配额的克隆、起点类型规则乙）；FR3 起点在合同 `stage.start` 里用一条描述（`kind` 和 `wrap_selection`：每次 reset 先抽起点类型，再在物体的近起点可用行或全部行里抽行，再抽臂起点格）；臂起点表须是 v5（每个目标只存它的静止模式里的姿态，加载时逐行核对），抓取高度表须由加载的臂起点表和静止姿态库导出（sha256 核对），两者的 sha256 都记在共享合同的 `arm.starts` 里；合同的 `stage.ladder` 记录 layout（行序、每行标志与数值）、计数策略和掌度量，宽度相同的错臂 checkpoint 也被拒绝。
- TensorBoard（`ladder.LadderEpisodeLog`，标签数只随 layout 变）：`Ladder/row_{k}_{名}/{reached_rate, paid_rate, first_paid_s}`、起点行 / 已确认 / 已付行数 / 最终成功 / 停在第 0 档的份额、每种起点来源的统计、两臂共用的 `Ladder/milestone/{contact_entry, final_hold, lift, final}_rate`；`LadderFunnel/{来源}/*`（零里程碑漏斗：出现过参考 S2、最长全 S2 连续段、过第 0 档、未过第 0 档但几何已过第 1 档、超时 / 失败、过第 0 档后的最终成功）；`LadderHold/row_*/*`（当前保持行的尝试：断开率与断开原因——触桌 / 无效 / 缺接触 / 几何）；`LadderHold/paid_{1,2}_rows_share`；`LadderMemory/*`（耦合行上 q 的获得 / 失去次数、对应的 0.9 G 跳变、同步的付款行数）；`ReferenceGuidance/*`；两项只记日志的诊断 `LadderDiag/{臂}/{来源}/*`（用户 11-25，b1 / b3）：首个付款行是手指行（节点部分开启：A 的 8.2 起，B 的第 1 档起）的回合份额，以及其中在那次付款的边界之前（含付款区间）接触记忆曾经获得资格（物理 S2 连续 48 个物理 tick = 0.2 s）的份额；安全超时（超时且无失败）结束在耦合行（结束事件之后绑定的行）的回合份额，以及其中最后一个 tick 有物理 S2 但记忆的 S2 连续段不足 48 tick 的份额、最后一个 tick 没有 S2 的份额。每个目标的回合指标：`ladder_start_h0`、`ladder_highest_row`、`ladder_paid_rows`、`ladder_final_success`、`ladder_start_source`、`ladder_ended_at_zero`、`wrist_position_error_m`。

## 现行配方的其余部分

### 位姿与手型

- 位姿参考尺度 0.2 m / π；最终要求掌位置 2 cm、旋转 10°（2026-11-25 起；用户在举起修正线 R2 之后决定：物体位姿感知的随机化——每回合偏置 ≤ 5 mm / 2–3°、约 1 cm / 5° 抖动——占掉 1 cm / 5° 掌带的 50–60 %，门槛按仿真真值判；“手掌位置和旋转没问题”，pad 带不变）。位姿势能的尺度不变（ε = 1 cm / 5°），所以 shaping 在门槛之内继续付钱。位姿与手型势能在最终容差内继续上升（`potential.tail_log_potential`）：误差 e < ε 时为 1 + (1 − (e/ε)²) / (2 ln(S/ε))，ε 处值与斜率连续，零误差处最大；成功门槛不要求进入容差内部。
- 手型用 14 个手指节点在物体坐标系下的误差（`hand_nodes.py`；节点定义 `assets/sharpa_hand_nodes/hand_nodes_usd.json`：拇指 PP、DP，其余四指 PP、MP、DP；DP 即 5 个指尖 pad）。节点 k 的自由路程 W_k = |x_k − c_k| + E_k(x_k)（E_k 为逐（目标、节点）绕行超量网格），θ_k 为连杆朝向与参考抓取朝向的旋转角。门槛、参考深度 D 和 critic 的手指列（`ladder_context` 的 pad 进度、`final_band_hand_progress`）读 W_k / θ_k。
- 两个节点集合（各一个常量）：方向 shaping 用 5 个指尖 pad，门槛用 5 个指尖 pad。位置 shaping 读 5 条手指链（全部 14 个节点）。
- 手型位置部分用手指链的 rope 值（`hand_rope.py`，用户 11-26：从一开始就用 rope，免得前期被误导；rope v3（11-29）数据 `rope_chain_value_v3.npz`，格式 `rope_chain_value/v3`）：每条链是该手指的根关节（PP 连杆原点；拇指为 MC 连杆原点）、它的节点和固定在 DP 连杆上的刚性指尖球 TIP（长指 5 点，拇指 4 点，补齐到 5 点并屏蔽）。每点 s_k = |x_k − x_ref,k|，v_k = s_k + depth_k + κ e_k，depth_k = max(0, r_k − sd(x_k))（`object_sdf.py`：D1 路程表用的同一个物体 SDF，学习势能包的 1.5 mm 网格，裁到 sd < 8 mm 的盒子外扩一格，盒内值不变；每个 rank 只载本 rank 的物体），e_k = 0.05 relu(raw_k) m 为网络学到的逐节点绕行超量；D_f = 链上各有效点 v_k 之和（`hand_rope_normalisation`，本线默认 `sum`，可选 `mean` / `max`），κ = `hand_rope_detour_weight`（默认 1）。Xc = max_f (D_f − 同样聚合的 s_k)（含侵入深度）。
- （2026-11-27 前）手型势能 H = w_node·(1 p(mean D) + 2 p(max D) + 0.5 p(Xc)) + w_dir·(0.3 mean q(θ) + 0.3 min q(θ)) + w_joint 关节项，耦合行乘 (0.1 + 0.9 q)；现由 best-so-far 的手指各量代替（见上）。节点 kernel 和 rope 每 tick 只输出 W_k、θ_k、D_f、Xc 和深度。
- 掌位置绕行超量 max(e_pos, Xc) 已删除（用户 11-27）：掌只用直线误差。六点臂的 e_pos 是 m6。
- 门槛：pad_gate 打开的行，手型条件是 5 个指尖 pad 的最大路程 ≤ 该行 pad 路程带、最大角度 ≤ 该行 pad 角度带；palm_gate 打开的行判掌。

### 接触

- 门槛中的 S2 是参考手指持有（`core/task_state/tracker.reference_possession_of`）：目标已验证的参考接触手指中至少两根受力，只看手指身份；参考手指少于两根的目标与未知目标用物理 S2。默认 `possession_semantics` = `reference_side_realized_practice_final_gates_v1`：第 11 行起的参考持有与方向条件要两根侧向实现的参考手指；接触行的参考 S2 用身份见证。奖励（接触保持的记忆）和 lifecycle 的建立 / 保持用物理 S2。
- 接触保持：best-so-far 的 G_A·(q_mem ? 1 : S2 连续段 / 0.2 s)，每行，每回合最多 2（2026-11-27 前为 hold 列势能，各行的 follower 时间）。G_A = 物体对桌力 ≤ 重量 + 允许量。critic 另读 `contact_memory_context`。
- 桌面卸载 H（2026-11-28 删除）。
- 参考回忆（2026-11-27 起）回到 B3 的公式（见上表），l = 1 cm，不再用参考 pad 路程 min(W_f, 1 cm)。第 11、12 行的 B3 K（side_aware_v1，l = 2 cm，不在 C 锁定）保留为打分 h，由 best-so-far 付其新纪录。物体允许桌面支撑，也允许松开后重抓；手桌允许力 5 N。

### 举起

- 高度：H_abs = z_grasp + dH，z_grasp 为参考抓取竖直抬到臂件离开桌面的 link8 高度（`arm_grasp_heights`），dH ~ U(1, 15) cm 每个原生回合抽一次。actor 读 `lift_command`（H_abs、z_ee、剩余上升量），从回合第一步起就有。
- C0（第 11 行）：准备带（2026-11-25 起就是最终带本身：掌 2 cm / 10°、pad 2 cm / 25°，C0 / P 里没有 1.5 倍；此前为最终带 × 1.5：掌 15 mm / 7.5°、pad 3 cm / 37.5°）上的原认证条件 + 方向条件（被加载的已验证参考手指 ≥ 2 根，每根方向分 c_f ≥ 0）+ 同侧规则 R（只在 C 之前），连续 0.2 s；C 在控制边界发布并锁存。P（C 之后 50 ms 离桌验证）只作诊断指标，没有行、不付款。
- 高度：best-so-far 的物体中心高度误差 |z − T|，第 11 行起且 C 锁存后（见上）；2026-11-27 前为每行的 6 q_w(d) 势能。
- 50 ms 的窗口（离桌锁存、承重比例、H 的平均、P）按物理时间定义为 12 个物理 tick，与控制频率无关。

### 训练

- 控制 60 Hz（物理 240 Hz，decimation 4）；PPO γ 与所有势能折扣为 0.998（每控制步，`core/constants.py`）。超时是真实结束（`is_finite_horizon = True`）。
- SAPG（`core/rl/sapg.py`）：4 个 block，leader 为最后一个；目标采样与 balanced tail 读 leader 块的训练 lane。每张卡的平滑 lane（`core/rl/smoothness_lanes.py`）只用于手型均值高通平滑损失，不进入 PPO、SAPG 块、采样器和续接池。没有确定性评估 lane。
- 条件优势尺度头（`advantage_scale.py`）读 critic 最后一层线性层的输入。
- 续接池恢复时的 LSTM 记忆（`continuation_pool/burn_in.py`）：帧存预热窗口起点的 actor / critic h/c 与窗口内的原始观测，恢复后用当前网络做一次 packed LSTM 重放；池的行由每个 rank 按保存点写在 `rank_shards/continuation_pool_rows_it<N>_<token>.rank<r>.pt`（只留最新已发布的一份；2026-11-26 前是唯一的 `continuation_pool_rows.pt`）。池的 float32 状态不含目标 id，恢复按行的 int64 目标。

### 场景与起点

- 桌子是所有轴都锁死的动态刚体（`core/scene/scene_cfg._oak_cuboid(locked=True)`），避免 PhysX GPU 在 shape pair 超过 16 个时把动态—kinematic 接触冲量重复报告；检查脚本 `tests/functional_grasping/adjustontable/check_object_table_force.py`（GPU）。
- FR3 基座在桌子坐标系 (−0.50, 0, 0)（`fr3_sharpa_cfg.FR3_BASE_POSITION_M`，2026-11-25 起比原来远 10 cm）；起始表与抓取高度表按放置校验，过期即拒绝。
- 起点：A 组 mixed starts——先独立采样物体静止姿态，再查对应 arm cell 的近起点（张开到抓取手型之间的插值帧）；没有条目时悬停起步。悬停起点每次 reset 抽 4 个掌位姿（环境 x ∈ [−0.25, 0.15] m、y ∈ [−0.25, 0.25] m、桌面上方 0.15–0.40 m，掌朝向在竖直 30° 锥内倾斜再绕竖直轴转 U(±60°)），取第一个 IK 可解的，都不可解时退回 home + 噪声（`core/mdp/arm_reset.hover_palm_targets`）。检查脚本 `check_fr3_starts.py`（GPU）。

## 验证

单元测试位于 `tests/functional_grasping/adjustontable/`（阶梯：`test_ladder.py`、`test_ladder_event.py`、`test_ladder_start.py`、`test_pool_ladder.py`；回忆与 K：`test_reference_guidance.py`；六点：`test_palm_points.py`），配置 / 指标键 golden 位于 `tests/functional_grasping/golden/`。

计算节点上的小规模回放检查（64 个环境）：

```bash
python scripts/functional_grasping/adjustontable/validate_checkpoint.py \
  --checkpoint /path/to/adjustontable/model.pt \
  --targets 113 --num-envs 64 --device cuda:0 --viz none --report /path/to/playback_report
```

它执行几个控制步的回放，检查奖励有限、每个回合的阶梯状态在范围内且当前行的张量等于行表、0.2 s 保持和回放绑定的分类。这是接入检查，不是收敛或成功率评估。

## 历史

2026-11-25 之前的课程制度（第 0 阶段 Contact 入口与 `--init-from` 交接、跨回合晋级与 endpoint margin、next-tick bonus、C 的 7.5 + 7.5 m_C、第 11 / 12 阶段的分开晋级、aot_fr3_s8 的 schema-70 续接脚本等）随阶梯一起删除。各节原文（含用户原话与设计依据）见提交 a6e3c335 的本文件。方案 B 的 12 档阶梯（每档一个保持计数、几何赠送档、40 / 32 / 25° 的 pad 角度表、第 8 档起的方向项、档 9–10 的记忆、档 9–12 的 H）见 09e274ab 的本文件。旧 checkpoint 和冻结树按其原始代码复现。
