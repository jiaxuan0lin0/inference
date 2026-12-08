# 真机推理部署包（aot_fr3_T5_nt model_7800，SAPG block 1）

English: [README.md](README.md)

从 `jiaxuan0lin0/functional_grasping` 提取：上游分支 `feat/real-inference-t5nt-20261208`（提交 `f4b5c53d3`）
加部署改动（同仓库分支 `deploy/wsl-zmq-perception`，提交 `52ee553`）。
**目录结构与原仓库一致**，所有 import 不需修改；仓库根目录需在 `PYTHONPATH` 上（`.venv/bin/activate` 自动设置）。

```bash
git clone --recursive git@github.com:jiaxuan0lin0/inference.git   # 或 clone 后 git submodule update --init
cd inference && bash env/setup_env.sh && source .venv/bin/activate && python env/check_env.py --runtime
```

## 内容

| 目录 | 说明 |
|---|---|
| `inference/runtime/` | ROS 无关的推理运行时（`InferenceRuntime`：读检查点、构造观测、出 FR3 关节目标 + Sharpa MIT 指令） |
| `inference/perception/` | 分割（SAM3）、网格对齐、多相机位姿融合 |
| `inference/grasp_target/` | 新物体上线后的抓取目标生成（Dexonomy + IsaacLab，离线/上位机） |
| `inference/zmq_io/` | **策略 PC ↔ 底层 PC 的 ZeroMQ 链路**（取代 ROS 2 `policy_node`；见其 README）|
| `inference/ros2/src/` | ROS 2 包：`bringup`、`inference_msgs`、`l515_camera`、`perception_nodes`、`policy_node` |
| `inference/tools/` | 与 IsaacLab 对拍、导出 `ROBOT_SETTINGS.md` 的工具（需要 Isaac Sim） |
| `inference/ROBOT_SETTINGS.md`, `robot_settings.yaml` | 低层 IPC 需要对齐的增益、限位、节拍等（从检查点导出，勿手改） |
| `manipulation/` | 运行时复用的训练代码（仅 `.py` 和小 JSON；**已去掉 `data/` 下 2.2 GB 的训练缓存**） |
| `assets/` | URDF / 碰撞凸包 / 关键点 / 限位表；`sharpa_wave` 是 git 子模块（sharpa-urdf-usd-xml @ `6eea427`） |
| `scripts/` | `build_point_token_table.py`（运行时按需 import）、`setup/install_pointnet2.py` |
| `tests/inference/` | 推理部分的测试 |
| `env/` | 推理环境（不装 Isaac Sim）、感知环境（WSL：L515 + FoundationPose-TensorRT）的安装与检查 |

未包含：训练脚本、`tactile/`、`third_party/`、`docs/`、训练数据缓存。

## 环境

**独立环境（不装 Isaac Sim）：见 [`env/README.md`](env/README.md)，`bash env/setup_env.sh` 一键建好，`python env/check_env.py` 检查。**
以下是原仓库的完整训练环境说明，仅供参考。

策略节点运行在**训练代码的 Python 环境**里（`policy_node` 用 PATH 上第一个 `python3`）：
torch、tensordict、warp-lang、rsl-rl-lib、`isaaclab`（用到 `isaaclab.utils.math`）、`isaaclab_rl`，见 `requirements*.txt`
（IsaacLab 固定提交 `2e44ddb2e19536579140496023b5ccb060bc4152`，先应用 `patches/isaaclab-coverage.patch`）。
PointNet++ CUDA 扩展可选（`set_abstraction.py` 有纯 torch 回退）：`python scripts/setup/install_pointnet2.py`。

**感知（WSL，无 ROS）：见 [`env/PERCEPTION.md`](env/PERCEPTION.md)**：L515 + FoundationPose-TensorRT + 卡尔曼融合 → ZMQ，含实测效率。
原仓库的感知方案（ROS 2 + Isaac ROS FoundationPose 4.x）仍保留在 `inference/ros2/`；SAM3 权重另需；
抓取目标生成需 Dexonomy 环境、CoACD、ACVD（见 `inference/grasp_target/README.md`）。

## 模型文件

策略检查点和冻结形状编码器都从私有 HF 仓库按固定 revision 自动下载（`env/README.md`）；形状表不需要。

## 配置

`inference/ros2/src/bringup/config/inference.yaml` 中标 `# set` 的项需按现场填写：相机序列号与外参标定文件、
FoundationPose 模型/engine 路径、SAM3 权重目录、物体识别/重建服务类、抓取目标生成的各环境路径。
低层 PC 的话题与关节名在 `robot:` 段。

## 运行（ZeroMQ，策略 PC 不需要 ROS 2）

```bash
source .venv/bin/activate
python -m inference.zmq_io.policy_server                       # 策略 PC
python -m inference.perception.fp_live --l515 --mesh OBJ.obj --calibration CAM.yaml --policy-host <IP>  # 感知（.venv-fp）
python -m inference.zmq_io.run_grasp --host <IP> pick --targets DIR/targets.npz --label 3
```

底层 PC 的接口和职责：`inference/zmq_io/README.md`。原 ROS 2 方式（`ros2 launch bringup ...`）仍保留在 `inference/ros2/`。
