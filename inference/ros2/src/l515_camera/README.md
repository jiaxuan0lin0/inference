# l515_camera

One Intel RealSense L515 per node (`camera_node`). It publishes, in the node's namespace (`/camera_<id>` in the
bringup launch files):

| Topic | Type | Content |
|---|---|---|
| `color/image` | `sensor_msgs/Image` rgb8 | rectified color |
| `aligned_depth/image` | `sensor_msgs/Image` 32FC1 | depth [m] along the color camera's axis, at the rectified color's pixels, 0 = no return |
| `color/camera_info` | `sensor_msgs/CameraInfo` | pinhole K, zero distortion |

All three share the capture stamp and `frame_id` (the color optical frame). This is the input format of Isaac ROS
FoundationPose and of `inference.perception`. The node also publishes the static TF `base_frame` -> `frame_id` from the
calibration file. `camera_node.py` documents how the images are rectified and how the capture time is mapped to ROS
time: librealsense's global time, which the node requires.

Parameters: `serial`, `frame_id`, `base_frame`, `calibration_file`, `color_width` / `color_height` (default 960x540),
`depth_width` / `depth_height` (default 640x480), `fps` (30).

Calibration file:

```yaml
# The color optical frame (OpenCV axes: x right, y down, z forward) in the FR3 base frame, row-major [m].
T_base_camera:
  - [1.0, 0.0, 0.0, 0.0]
  - [0.0, 1.0, 0.0, 0.0]
  - [0.0, 0.0, 1.0, 0.0]
  - [0.0, 0.0, 0.0, 1.0]
```

## librealsense with L515 support on Ubuntu 24.04

Intel dropped the L515 in librealsense 2.55.1. The last release validated with it is 2.50.0; 2.54.2 still supports it
but is unvalidated. ROS 2 Jazzy's `ros-jazzy-librealsense2` and the pip `pyrealsense2` wheels are newer, so the Python
bindings are built from source. Do not install `ros-jazzy-librealsense2` or `ros-jazzy-realsense2-camera` on the same
machine, because they would shadow this build. The steps below were not run on this repository's machines, since there
is no L515 here. They give the pieces that differ from Intel's generic instructions.

1. Dependencies:

   ```bash
   sudo apt-get install -y git cmake build-essential libssl-dev libusb-1.0-0-dev libudev-dev pkg-config \
       libgtk-3-dev libglfw3-dev libgl1-mesa-dev libglu1-mesa-dev python3-dev
   ```

2. Source, tag 2.54.2 first. If 2.54.2 misbehaves with the L515s, use 2.50.0 and its firmware.

   ```bash
   git clone https://github.com/IntelRealSense/librealsense.git && cd librealsense
   git checkout v2.54.2
   ```

   - Python 3.12 needs pybind11 2.11 or newer. 2.50.0 bundles an older pybind11. Set `GIT_TAG` in
     `CMake/external_pybind11.cmake` to `v2.11.1` (or newer) before configuring.
   - GCC 13, the 24.04 default, rejects some older sources for missing `<cstdint>` includes. If the build stops on
     `uint8_t` / `uint32_t` not declared, add `-DCMAKE_CXX_FLAGS="-include cstdint"`.

3. Configure with the RSUSB (libusb) backend. The kernel patches do not support 24.04's 6.8 kernel. RSUSB still
   delivers the frame metadata and hardware timestamps that global time (the stamps) relies on:

   ```bash
   mkdir build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release -DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS=ON \
       -DPYTHON_EXECUTABLE=/usr/bin/python3 -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF \
       -DCMAKE_INSTALL_PREFIX=/opt/librealsense-2.54.2
   make -j"$(nproc)" && sudo make install
   ```

4. udev rules, from the source tree:

   ```bash
   sudo cp config/99-realsense-libusb.rules /etc/udev/rules.d/
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```

5. Environment, for every shell that runs the node (ROS Jazzy's system Python 3.12):

   ```bash
   export LD_LIBRARY_PATH=/opt/librealsense-2.54.2/lib:$LD_LIBRARY_PATH
   export PYTHONPATH=$(dirname "$(find /opt/librealsense-2.54.2 -name 'pyrealsense2*.so' | head -1)"):$PYTHONPATH
   ```

6. Check that both cameras appear and that the color frames are stamped in global time:

   ```bash
   python3 -c "
   import pyrealsense2 as rs
   print([(d.get_info(rs.camera_info.name), d.get_info(rs.camera_info.serial_number),
           d.get_info(rs.camera_info.firmware_version)) for d in rs.context().devices])
   p = rs.pipeline(); c = rs.config(); c.enable_stream(rs.stream.color, 960, 540, rs.format.rgb8, 30); p.start(c)
   print(p.wait_for_frames().get_color_frame().get_frame_timestamp_domain()); p.stop()"
   ```

   The domain must be `timestamp_domain.global_time`.

Notes:

- Keep the camera firmware that matches the librealsense release; do not let a newer tool update it.
- Give each L515 its own USB 3 port, on separate controllers if possible.
- Two L515s whose laser fields overlap can disturb each other's depth. Check the depth of each camera with both
  running before calibrating.
