# Functional Grasping

四个阶段共享手模型、动作、TargetSet和 PPO 基础实现，分别拥有自己的状态、奖励、重置和模型合同。导入包不会注册环境；训练入口显式调用 `registry.register_gym_tasks()`。

| 阶段 | Gym task ID | 职责与输入 |
| --- | --- | --- |
| PoseSearch | `Isaac-FunctionalGrasping-PoseSearch-v0` | 在固定物体和参考手型附近搜索认证姿态；读取TargetSet和 search start table，输出 pose pool 与策略。 |
| Contact | `Isaac-FunctionalGrasping-ContactSapg-v0` | SAPG leader-follower 块训练，从桌面 wrap starts 获得目标接触；读取物体TargetSet、settled pose bank 与 wrap start table。 |
| AdjustOnTable | `Isaac-FunctionalGrasping-AdjustOnTable-v0` | Contact 建立接触之后的桌面调整；沿用 A 组新目标手型、11 阶段课程、连续 0.2 秒成功条件。 |
| Grasp | `Isaac-FunctionalGrasping-Grasp-v0` | 从开手开始抓取、抬升并达到最终目标，按目标收紧容差；从头训练（无初始化来源）。 |

各阶段只有一个训练配方。工具环境由对应阶段的 `tools` 模块直接构造，不另注册训练任务。`core/` 提供可复用实现，`stages/` 保存阶段行为，`registry.py` 声明入口和允许的转移。

Grasp 与 AdjustOnTable 的 actor 参考进度均使用固定 0.2 m / 180° 基准。Grasp 仍在完成预抬升后启用该输入；其课程容差继续使用原有回合参考，actor 输入基准与课程基准分别定义。输入语义记录在 checkpoint 合同中。

## 数据和目标

命令从仓库根目录运行。目标采用原生 TargetSet，位于 data/target_sets/<name>-<digest>/：

| 名称 | 目标 | 用途 |
| --- | --- | --- |
| dex_cube | 1–4 | 原四目标 Grasp 的显式复现 |
| sharpa_s011_contact | 16 个目标 | Contact、AdjustOnTable、Grasp 的新接触参考姿势 |
| sharpa_s011_contact_search | 13 个目标 | 同一批新参考的 PoseSearch 子集，配套重新校准的 start table |
| sharpa_s011 / sharpa_s011_search | 16 / 13 个目标 | 旧参考姿势，只用于显式历史复现 |

--target-set 接受名称或目录；--targets 111,112 保留给定顺序。
配置中的同义字段为 env.target_set 和 env.targets。目标内容、对象注册、22 关节顺序和派生输入都由摘要绑定；
环境变量不参与目标选择。历史 Search 的完整16目标来源另保存在 sharpa_s011_search_source，配方使用13目标子集。

```bash
python scripts/functional_grasping/train.py --list-targets
python scripts/functional_grasping/train.py --task Isaac-FunctionalGrasping-ContactSapg-v0 \
  --target-set sharpa_s011_contact \
  --list-targets
```

未知目标、重复目标和非法标签会在启动前拒绝。Contact 和 PoseSearch 使用带物体几何注册的 TargetSet，且必须有匹配的 set-local 派生输入。

后续新数据工作默认使用 `/home/scc/pb24261876/ws/datasets/sharpa_functional_grasp`（2026-10-27 合并包）。`hand_qpos_pregrasp_rad` 是原始手型，`hand_qpos_grasp_rad` 是 squeeze 后实测手型，均按 `joint_names` 对齐。新包不与筛选后分片按行拼接；静态接触手型不构成持物成功证明。历史 TargetSet、起始姿态和冻结实验保留各自原始数据。当前默认 TargetSet 已独立导入本轮实验 A 组的新参考：数据目标使用 `hand_qpos_grasp_rad`，方块沿用 A 组接触修正后的掌位姿和手型；旧集合数组不改写。PoseSearch 仍选原先 13 个标签，但参考来自新集合，并已重新校准起始 preload。Contact/AdjustOnTable 的 wrap starts 按 A 组原配方复用，未声称已针对新参考重新认证全部 wrap 行。

## 离线目标和派生缓存

scripts/functional_grasping/target_set.py 提供 inspect、import-manifest、subset 和 derive。
import-manifest 是显式的一次性历史数据导入器，运行环境只加载原生 TargetSet。
subset 记录父集合摘要，保持所选对象和目标内容；derive 按实际对象/目标输入和生成参数复用缓存。
完整命令说明见 target_set.py --help 与 target_set.py derive --help。

派生 bundle 装配在集合的 derived/ 下，文件带原生 kind/content/target-set header。
子集 wrap starts 通过 --settled-pose-bank 绑定已装配的子集姿态库。完整历史表保留原始字节；
子集复用父集合的数值条目并更新实际依赖摘要。asset_locations.json 记录资产根位置；移动根目录不改变目标摘要。

## 小规模训练

激活根目录 README 指定的环境，在计算节点用 64–128 个环境开始。下面使用配套目标 113：

```bash
python scripts/functional_grasping/train.py \
  --task Isaac-FunctionalGrasping-ContactSapg-v0 \
  --target-set sharpa_s011_contact \
  --targets 113 --num_envs 64 --max_iterations 2 --device cuda:0 --viz none \
  --experiment_name contact_smoke agent.save_interval=1

python scripts/functional_grasping/train.py \
  --task Isaac-FunctionalGrasping-PoseSearch-v0 \
  --target-set sharpa_s011_contact_search \
  --targets 113 --num_envs 64 --max_iterations 2 --device cuda:0 --viz none \
  --experiment_name pose_search_smoke agent.save_interval=1
```

## 模型保存、恢复和转移

当前模型文件使用 schema 26（critic 的 rl_games 价值归一化，2026-11-18），记录阶段、共享合同、阶段合同和状态；PPO 优化器保存 `actor`、`critic`、`std` 三个参数组（`std` 为 actor 的状态无关探索 std 向量，固定学习率 `agent.algorithm.std_learning_rate`）。更早的 schema 在加载前被拒绝，错误信息列出各自的 tag 或提交（schema 4–25 见 `core/checkpoint/schema.py`）。所有阶段的 critic 都使用 rl_games 的价值归一化（`core/rl/value_normalization.py`，没有开关）：critic 网络回归截断到 ±5 的归一化回报 clamp((R − mean) / sqrt(var + 1e-5), −5, 5)（普通 MSE，不做 value clipping）；在损失之外（rollout 的 values、GAE 与超时的 bootstrap）其输出 v 表示 sqrt(var + 1e-5)·clamp(v, −5, 5) + mean 个奖励单位。统计量为 float64 的 mean / var / count（初值 0 / 1 / 1），每次 PPO 更新前先并入该 rollout 的 values、再并入 returns，多卡时先 all-reduce 批次的计数、和与平方和，各卡得到逐位相同的结果；统计量变化时不保持输出（不做 PopArt 改写）。统计量是 critic state dict 的一部分，同阶段恢复和 Contact → AdjustOnTable 初始化都随 critic 权重保留。每次更新记录 `Loss/value_normalization/mean`、`std`（即 sqrt(var + 1e-5)），以及目标与 rollout 输出在 −5 / +5 处被截断的比例（`target_clip_fraction`、`target_clip_low_fraction`、`target_clip_high_fraction`、`output_clip_low_fraction`、`output_clip_high_fraction`）；`Loss/value` 因此是归一化单位下的值。schema 1 模型只在 tag `checkpoint-schema-v1` 加载；schema 2 模型（含借用、静态 leader std、leader std 下限、单策略 Contact 等已移除结构的记录，包括 HR）只在 tag `checkpoint-schema-v2` 加载；schema 3 模型（成功门槛为物理 S2、AdjustOnTable 最终旋转 10° 且容差内无势能，包括 cleanmain）只在 tag `checkpoint-schema-v3` 加载。同阶段恢复检查目标内容、观测布局、动作和控制配置：

```bash
python scripts/functional_grasping/train.py \
  --task Isaac-FunctionalGrasping-Grasp-v0 --target-set dex_cube --targets 1,2,3,4 \
  --resume --checkpoint /absolute/path/to/grasp/model_100.pt \
  --experiment_name grasp_resume --max_iterations 2 --num_envs 64 --device cuda:0 --viz none
```

没有跨阶段初始化：每个阶段从头训练，或用 `--resume --checkpoint` 从自己的 checkpoint 继续（2026-11-25 起；此前 Contact → AdjustOnTable 走 `--init-from`）。

AdjustOnTable 的每个回合从自己的起点爬 12 档的回合内阶梯，从头训练（2026-11-25 起，见 [stages/adjustontable/README.md](stages/adjustontable/README.md)）。独立的 Contact 阶段仍然保留，可单独训练。

AdjustOnTable 保留 A 组原有引导：早期接触 follower、第 10 阶段双指接近预览、第 11 阶段最终位姿/手型与 S2 接触连续保持 0.2 秒。15 秒仅为 episode 超时，不要求到第 15 秒仍成功；不增加 force-closure 成功门槛。详细配方见 [stages/adjustontable/README.md](stages/adjustontable/README.md)。

允许的同阶段修改由各 runner 的 `RESUME_AMENDMENTS` 列出，使用 `--resume --amend NAME=VALUE`。`--continue-run` 仅在 checkpoint 属于同名实验目录时接续该日志。旧模型格式不在加载接口中。

回放使用单 GPU 和 `--play --checkpoint /absolute/path/to/model.pt`，提供匹配的阶段和目标选择。Grasp 可显式指定 `--course-level`（[0, 1]）；AdjustOnTable 没有课程等级，回放的每个回合像训练一样从起点爬阶梯，train.py 拒绝该参数。改变执行的探针还需 `--actuation-probe`。

## 多卡、工具和测试

`--device cuda:0,cuda:1` 选择可见 GPU，`--num_envs` 为每卡环境数。共享启动脚本的位置参数是：同阶段 Grasp checkpoint、实验名、追加 PPO 更新数、每卡环境数（默认 16384）。脚本带有 `--continue-run`，实验名必须与 checkpoint 所属的实验目录匹配。

四个阶段的多物体训练默认按目标数量平衡分配物体，各卡仅生成和编码自己负责的物体，PointNet++ 使用同步 BatchNorm；物体数少于卡数时沿用每卡复制全部物体的布局。目标标签、课程和采样统计仍使用全局编号，评估环境按最大分片分配，保持各卡 PPO 样本数相同。分片布局记录在 checkpoint 的 `training.object_sharding` 中；恢复未启用分片的历史多卡 checkpoint 时，显式传入 `env.shard_objects_across_ranks=false` 保持原布局。

各阶段共用 GPU episode 统计累积和 rollout 结束时的批量日志写入，避免每次 reset 按目标复制到 CPU。物体最低点按所属几何计算；仅 PoseSearch 的固定物体启用姿态缓存，动态物体继续随当前姿态更新。力闭合求解和训练结束后的 pose pool 采集属于 PoseSearch，其他阶段不新增这些计算或认证要求。

- `scripts/functional_grasping/grasp/train_4gpu.sbatch`：4 GPU、48 CPU、240G。
- `scripts/functional_grasping/grasp/train_8gpu.sbatch`：8 GPU、128 CPU、480G，使用 `qos_stu_large_8gpu_long`。

- `scripts/functional_grasping/adjustontable/train_8gpu.sbatch`：同样 8 GPU、128 CPU、480G，显式选择 `fresh`（从头）或 `resume`（AdjustOnTable）。

Grasp 启动脚本默认新 16 目标；历史复现可显式传 `FG_TARGET_SET=dex_cube FG_TARGETS=1,2,3,4`。

脚本需要单独提交；测试不提交训练。PoseSearch、Contact、Grasp、AdjustOnTable 工具分别位于 `scripts/functional_grasping/` 下的同名子目录，用 `--help` 查看各自参数。

共享及阶段测试位于 `tests/functional_grasping/`。`golden/` 保存独立参考记录转换出的 manager 顺序和指标键，不能用当前实现重新生成期望值来掩盖差异。

## 增加阶段

新增阶段应提供自己的环境配置、状态、重置、奖励、runner 和模型合同；共享逻辑放在 `core/`，阶段之间通过公开合同与显式转移函数连接。在阶段 `__init__.py` 声明 `StageSpec` 并加入 registry，保持导入无注册副作用。增加阶段的独立行为测试和共享注册、顺序、指标测试；参考记录须从独立基准取得，新增转移也需要真实保存、初始化与拒绝条件验证。
