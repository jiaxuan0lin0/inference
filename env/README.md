# 推理环境（不装 Isaac Sim）

推理运行时复用训练代码，会 import `isaaclab`、`isaaclab_physx`、`isaaclab_rl`、`rsl_rl`、`warp`。
训练所用的 Isaac Lab 提交（`2e44ddb2`，3.x）的包是懒加载的，运行时路径上用到的模块只是配置类、数学函数和
manager 基类，不 import `omni` / `carb` / `isaacsim`。所以这里只把这三个 Isaac Lab 源码包 `--no-deps` 装进 venv，
加上它们在 import 时需要的少量依赖（`pxr` 用 pip 的 `usd-core`），**不装 Isaac Sim**（省下几十 GB 和 Kit）。

目标平台：Ubuntu 24.04 + ROS 2 Jazzy（系统 Python 3.12，与训练环境一致），NVIDIA GPU + 驱动支持 CUDA 12.8。

## 安装

```bash
# 0. 一次性：uv（或 sudo apt install python3.12-venv，脚本会自动退回 python -m venv）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 1. 建环境（.venv，约 6 GB，主要是 torch cu128）
cd functional_grasping   # 仓库根目录
bash env/setup_env.sh
#   WITH_POINTNET2=1 bash env/setup_env.sh   # 可选：PointNet++ CUDA 算子（运行时有纯 torch 回退）

# 2. 站点配置（可选）：HF token、缓存目录
cp env/site.env.example env/site.env && vi env/site.env

# 3. 检查
source .venv/bin/activate
python env/check_env.py               # 包、import、资产、形状编码器
python env/check_env.py --runtime     # 再从部署的检查点实际构建 InferenceRuntime（需要 HF 权限或 --checkpoint）
```

`source .venv/bin/activate` 会把仓库根目录加到 `PYTHONPATH`，并加载 `env/site.env`。

## 模型文件（自动从 Hugging Face 下载）

都在私有仓库 `GayunLam/functional-grasping-checkpoints`，按固定提交下载到 HF 缓存（`~/.cache/huggingface`），机器人 PC
上 `hf auth login` 一次即可：

| 文件 | revision | 用途 |
|---|---|---|
| `aot_fr3_T5_nt/model_7800.pt`（180 MB） | `d2cc6c81` | 策略检查点（`config.yaml` / `inference.yaml`） |
| `shape_encoder/frozen_shape_encoder_v2_local.pt`（1.58 GB） | `10a162a4` | 冻结形状编码器：新物体（SAM3D 网格）现场编码成 `object_shape` 输入（配置 `shape_encoder_*`） |

形状表不需要。要用本地文件：配置里设 `checkpoint_path` / `shape_encoder_path`。

## 和 ROS 2 一起用（可选）

策略 PC ↔ 底层 PC 用 ZeroMQ（`inference/zmq_io/README.md`），策略 PC 上**不需要 ROS 2**。下面只在要跑原来的 ROS 2
`policy_node`，或在感知 PC 上跑 `ros_pose_bridge` 时才需要。

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate          # 在 ROS 之后：venv 的 numpy / torch 优先
cd inference/ros2 && colcon build --symlink-install && source install/setup.bash
python ../../env/check_env.py                    # rclpy / inference_msgs 两项此时应为 PASS
ros2 launch bringup policy.launch.py config:=...
```

venv 用 `--system-site-packages` 建，ROS 的 Python 依赖（yaml、lark、catkin_pkg…）在系统 dist-packages 里可见；
`policy_node` 用 PATH 上第一个 `python3`，即激活后的 venv。

感知侧（各自独立安装，不在这个 venv 里也可以）：`pyrealsense2`（l515_camera）、Isaac ROS FoundationPose 4.x、
SAM3（`perception/segmentation.py`）；抓取目标生成的 Dexonomy / IsaacLab 环境见 `inference/grasp_target/README.md`。

## 与原代码的关系

训练和推理运行时的代码都没有改动；新增的是 `env/`、`inference/zmq_io/`、`inference/perception/fp_live.py`、
`tests/inference/zmq/` 和 `README.md`（原仓库里是 `DEPLOY.md`）。
