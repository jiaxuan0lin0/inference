# 策略 PC ↔ 底层机器人 PC：ZeroMQ

取代 ROS 2 的 `policy_node`：同样的 `InferenceRuntime`、同样的节拍（240 Hz 控制循环，60 Hz 策略步，手部指令 240 Hz
零阶保持，推理在独立线程），只是传输换成 ZeroMQ + msgpack。感知侧不变（ROS 2 + Isaac ROS FoundationPose），物体位姿由
`ros_pose_bridge` 转发进来。

```
 底层 PC (FR3 libfranka + Sharpa SDK)            策略 PC (policy_server, bind 全部端口)          感知 PC (ROS 2)
   PUB arm_state / hand_state  ──────────────►  SUB :5555  ◄──────────────  ros_pose_bridge  PUB object_pose
   SUB arm_target      ◄─────── 60 Hz ───────   PUB :5556
   SUB hand_command    ◄─────── 240 Hz ──────   PUB :5557
                                                PUB :5558  diagnostics (policy_step, episode)
   操作员 run_grasp (REQ) ────────────────────►  REP :5559  run_grasp / cancel / status
```

协议细节（字段、单位、关节顺序、时钟）见 [`protocol.py`](protocol.py) 顶部说明。

## 文件

| 文件 | 作用 |
|---|---|
| `protocol.py` | 端口、topic、消息字段、编解码与校验 |
| `policy_server.py` | 策略服务端（策略 PC 上跑） |
| `robot_client.py` | `RobotLink`：底层 PC 的参考实现；`FakeRobot`：模拟底层，用于联调 |
| `ros_pose_bridge.py` | ROS 2 `/perception/object_pose` → ZMQ `object_pose`（感知 PC 上跑） |
| `run_grasp.py` | 操作员客户端：`status` / `pick` / `cancel` |
| `stand_in.py` | `HoldRuntime`：不跑策略，保持起始姿态（`--hold`，真机通信联调用） |
| `config.yaml` | 端口和策略配置 |

## 运行

```bash
source .venv/bin/activate

# 策略 PC
python -m inference.zmq_io.policy_server --config inference/zmq_io/config.yaml
python -m inference.zmq_io.policy_server --hold          # 联调：不跑策略，指令 = 回合开始时的姿态

# 没有真机时：模拟底层
python -m inference.zmq_io.robot_client --fake --policy-host 127.0.0.1

# 感知 PC（ROS 2 环境）
python -m inference.zmq_io.ros_pose_bridge --policy-host <策略 PC IP>

# 操作员
python -m inference.zmq_io.run_grasp --host <策略 PC IP> status
python -m inference.zmq_io.run_grasp --host <策略 PC IP> pick --targets DIR/targets.npz --label 3 --lift-height-m 0.30
python -m inference.zmq_io.run_grasp --host <策略 PC IP> cancel
```

测试：`python -m pytest tests/inference/zmq`（7 项，本机回环 + 模拟底层）。

## 底层 PC 要做的

1. 以 ≥240 Hz（kHz 也行）发布 `arm_state`、`hand_state`：`stamp`（Unix 时间）、`q`、`dq`，关节顺序见 protocol.py。
2. 收 `arm_target`（60 Hz）：在一个控制周期（1/60 s）内线性插值到 `q_target`，关节 PD + 重力补偿跟踪
   （增益和负载见 `inference/ROBOT_SETTINGS.md`）。
3. 收 `hand_command`（240 Hz）：每收到一条就立即 `set_mit_control(q, qd=0, tau_ff)`，不插值、不平滑、不限速——
   同一条指令每 60 Hz 步换一次、其间以 240 Hz 重发，固件两包之间保持（零阶保持），与训练一致。
   控制模式和 MIT 增益只在初始化时设一次；任何设置调用都会触发固件的自动插值（时间常数约 39 ms），所以设置完成后
   先以 240 Hz 发送当前姿态的保持指令（`q` = 当前读数，`tau_ff` = 0）至少 0.2 s 再开始第一个回合；回合中、回合之间
   都不再调用任何设置接口。
4. 回合结束、超时或断线：保持最后的目标。急停是安全兜底。
5. 与策略 PC 时钟同步（PTP / chrony）：物体位姿的 age 是策略 PC 时钟减相机采集时间戳。

Python 的底层进程可以直接用 `RobotLink`；C++ 用 cppzmq + msgpack-c，按 protocol.py 的字段收发。

## 与 ROS 版的差别

- 输入超时：回合中 arm / hand state 超过 `input_timeout_s`（默认 0.1 s，按策略 PC 的接收时刻算，不受两机时钟偏差影响）
  没到，回合提前结束（`stale_input`）。
- 物体位姿过期（`--require-hardware`）：策略步读到的位姿超过 `object_age_training_max_s`（217 ms = 训练的 150 ms
  延迟范围 + 两个相机帧周期）时，这一步不跑策略，原样重发上一条指令（`policy_step` 里 `held: true`，结果里
  `held_steps`）；手臂目标和手部前馈保持不变，位姿回到范围内后从这条指令继续。
- 推理线程出错只结束当前回合（结果里带 `error`），服务端继续运行。
- `run_grasp` 的回复在物体编码完成、回合真正开始时才发（网格有问题会直接在回复里报错）。

## 实测（RTX 4070 Laptop，模拟底层与服务端同进程，3 s 回合，真实策略）

| 设备 | 推理 中位 / p99 | 跳步 | 首个回合开始前 |
|---|---|---|---|
| CPU（默认） | 11.1 / 13.8 ms | 0 / 179 | 4.5 s（物体编码 3 s） |
| CUDA | 14.9 / 31.3 ms | 10 / 178 | 24 s（warp 编译 + CUDA 预热） |

以上是旧版（策略步在 PyTorch 里）。2026-12-22 起策略步在 C++ 核心里、单个 CPU 线程上跑，不再有 `device` 选项。集群 CPU 上量到：
策略步中位 9.1 → 1.6 ms，物体编码 1.16 → 0.43 s；笔记本上还没量。
