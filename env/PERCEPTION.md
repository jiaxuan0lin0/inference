# 感知环境（WSL，无 ROS）：L515 + FoundationPose (TensorRT) + 卡尔曼融合 → ZeroMQ

链路：`inference/perception/fp_live.py`
L515（pyrealsense2）→ FoundationPose 注册 / 跟踪（[seawee1/FoundationPose-TensorRT](https://github.com/seawee1/FoundationPose-TensorRT)
@60da93f，Isaac ROS 同款 ONNX 转 FP16 engine）→ 外参换到 FR3 基座系 → `PoseFusion`（SE(3) 卡尔曼）→ ZMQ `object_pose`
→ `policy_server`（`inference/zmq_io/protocol.py`）。

## 一次性准备

Windows（管理员 PowerShell）：
```powershell
# L515 转接进 WSL（重启 / 插拔 / wsl --shutdown 后重新 attach）
usbipd bind --busid 2-14
usbipd attach --wsl --busid 2-14
# Windows 时钟对准 NTP（WSL 跟随 Windows；原来快 7.4 s）
w32tm /config /manualpeerlist:"ntp.aliyun.com,0x8 time.windows.com,0x8" /syncfromflags:manual /reliable:yes /update
w32tm /resync /force
```
WSL：
```bash
sudo apt-get update && sudo apt-get install -y libusb-1.0-0-dev libudev-dev libssl-dev pkg-config
sudo curl -fsSL https://raw.githubusercontent.com/IntelRealSense/librealsense/v2.54.2/config/99-realsense-libusb.rules \
     -o /etc/udev/rules.d/99-realsense-libusb.rules && sudo udevadm control --reload-rules && sudo udevadm trigger
sudo systemctl disable --now systemd-timesyncd   # 与 WSL 自带的对时互相拉扯：时钟每 5 s 跳 ±7 s、tick 卡在 +10 %
```

## 安装（无 sudo）

2026-12-22 起 `.venv-fp` 从 Python 3.10 换成 3.11（Warp 1.20、MuJoCo 4.2 的要求）。已有旧环境时先删掉 `.venv-fp` 和
`third_party/librealsense/build`，再跑下面两条；已下载的依赖和建好的 engine 会保留。

```bash
bash env/setup_fp_env.sh   # .venv-fp（Python 3.11, torch 2.5 cu124, Warp 1.20, MuJoCo 4.2, nvdiffrast, pytorch3d, TensorRT 10.9）+ FP16 engines
bash env/setup_l515.sh     # librealsense 2.54.2（最后支持 L515 的版本，RSUSB 后端）+ pyrealsense2 进 .venv-fp
```
约 12 GB 下载（CUDA 12.4 / cuDNN 9.8 / TensorRT 10.9 装在 `third_party/FoundationPose-TensorRT/deps`），编译 + 建 engine 约 30 min。
- 8 GB 显存：FP32 的 refiner 在 batch 252 建不出来，FP32 scorer 慢 3.2x，所以用 FP16。scorer 要对一次注册的全部 252 个
  假设一起打分，保持 batch 252；refiner 逐假设，显存不够时 `REFINER_BATCH=126`。
- 编译 pytorch3d 时并行数按内存限制（约 2 GB / 进程），否则 cc1plus 被 OOM 杀掉。

## 运行

```bash
source .venv-fp/bin/activate
# 回放（FoundationPose 的 YCBInEOAT 格式），不发布
python -m inference.perception.fp_live --replay data/fp_demo/mustard0 --mesh data/fp_demo/mustard0/mesh/textured_simple.obj --no-publish
# L515：第一帧上框选物体做注册掩码；位姿发到 policy_server
python -m inference.perception.fp_live --l515 --mesh OBJECT.obj --calibration camera_0.yaml --policy-host 127.0.0.1
```
先量一次相机（约 20 s，相机不能被别的程序占用），再决定彩色用 30 还是 60 fps：
```bash
python -m inference.perception.l515_latency      # 每种帧率：两个传感器各自的到达延迟、配成一对的延迟、去畸变后的延迟
python -m inference.perception.fp_viewer --l515-color-fps 60 ...      # fp_live、book_twin 同名参数
```
每 2 s 打印：处理 / 丢弃帧率、跟踪耗时、卡尔曼耗时、发布时位姿年龄（发布时刻 − 采集时刻）。

**BLAS / OpenMP 必须单线程**（`fp_live` 和 `.venv-fp/bin/activate` 已设置）：多线程 OpenBLAS 的空转线程会让跟踪从 17 ms 变成 36 ms。

## 一帧的路径（2026-12-22 起）

1. 两个传感器各自回调（`fp_live.FramePairs`），不经过 librealsense 的 pipeline 和同步器：深度一到，配上时间差不超过
   半个深度周期的彩色帧就放行；没来得及用的深度帧直接丢掉，只留最新一对。
2. 采集线程里一遍 C++（`inference/core/camera.cpp`，多线程）完成彩色去畸变和深度对齐。深度是沿**彩色相机**光轴量的，和
   `T_base_camera` 同一坐标系；librealsense 的 `align` 保留深度镜头自己的读数，两镜头沿光轴有几毫米的差。
3. 跟踪线程：机器人遮挡和图像运动同时算，再 refine（`refiner.py`：渲染、裁剪、点图合成一个 Warp kernel）。
4. 位姿一被接受就发布，然后才更新参考帧、画图；窗口在主线程，画得慢不影响跟踪。

处理一帧短于 33 ms 时每帧都处理，没有排队；超过时会隔帧，多出约半帧到一帧的延迟。

核在两帧之间会降频，单线程的耗时会翻倍以上，所以笔记本运行时用性能模式（Windows 电源计划“最佳性能”）。

## 实测（旧版代码，RTX 4070 Laptop 8 GB，WSL2，2026-12-08）

| 项 | 结果 |
|---|---|
| L515（usbipd，USB 3）彩色 960×540 + 深度 640×480 | 30 Hz，418 帧丢 1；采集→主机 34–49 ms（中位）；深度对齐 2.6 ms |
| 注册（252 假设，5 次 refine） | 约 1.9–2.0 s（首次调用含 JIT / 预热 7–9 s；GPU 发热时偶尔 3–6 s） |
| 跟踪，1 次 refine | 16–24 ms，约 40+ Hz 能力；与 3 次 refine 相比 0.2 mm / 0.26°（中位），p95 2.2 mm / 1.0° |
| 跟踪，2 / 3 次 refine | 38 / 50 ms，跟不上 30 Hz |
| 卡尔曼融合（`PoseFusion.add`） | 0.9–1.0 ms |
| `fp_live` 回放 30 Hz，含卡尔曼 | 处理 29–30 Hz，发布时年龄（自读帧起）中位 19–25 ms，p95 23–28 ms |
| 同时跑 `policy_server`（CPU，60 Hz，15 s 回合） | 感知同上；策略 900 步 0 跳步，推理中位 10.3 ms / p99 14.4 ms（与单独运行相同） |

物体位姿总延迟估计 ≈ 相机 30–50 ms + 跟踪与融合 20–25 ms ≈ 55–75 ms，训练容许 150 ms。
单步 refiner（batch 1）纯 GPU 只要 1.1 ms：跟踪耗时主要是 Python 前后处理的 kernel 启动开销。

新版代码只在集群上量过（RTX 5090，同时有训练在跑；没有相机，也没有 TensorRT），笔记本上要重新量：

| 项 | 旧 → 新 |
|---|---|
| 深度对齐 + 去畸变，30 Hz 节奏，4 线程 | 约 11 → 5 ms |
| 一步跟踪里 refine 以外的部分 | 14.4 → 6.4 ms |
| refine 1 / 2 / 3 次（PyTorch FP16 网络） | 31.7 / 70.3 / 107.6 → 3.6 / 7.1 / 8.4 ms |
