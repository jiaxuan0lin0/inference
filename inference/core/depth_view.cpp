// The tracker's depth-image checks: points seen from the camera on a coarse grid, and the depth without the robot.
#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" {

// The nearest depth of the camera-frame points (x, y, z rows) in each cell of `stride` pixels (inf: none).
void fg_nearest_depth(const double* points, long count, const double* K, int stride, int height, int width, double* nearest) {
  std::fill(nearest, nearest + static_cast<long>(height) * width, INFINITY);
  for (long i = 0; i < count; ++i) {
    const double x = points[3 * i], y = points[3 * i + 1], z = points[3 * i + 2];
    if (!(z > 0.1)) continue;
    const double u = std::nearbyint((x * K[0] + y * K[1] + z * K[2]) / z / stride);
    const double v = std::nearbyint((x * K[3] + y * K[4] + z * K[5]) / z / stride);
    if (!(u >= 0 && v >= 0 && u < width && v < height)) continue;
    double& cell = nearest[static_cast<long>(v) * width + static_cast<long>(u)];
    cell = std::min(cell, z);
  }
}

// `out` = the depth image with the pixels within [low, high] of the robot's depth in their cell set to zero.
void fg_without_robot(const float* depth, int height, int width, const double* robot, int stride, float low, float high,
                      float* out) {
  std::memcpy(out, depth, sizeof(float) * height * width);
  const int columns = (width + stride - 1) / stride;
  for (int v = 0; v < height; ++v) {
    const double* cells = robot + static_cast<long>(v / stride) * columns;
    float* row = out + static_cast<long>(v) * width;
    for (int c = 0; c < columns; ++c) {
      if (std::isinf(cells[c])) continue;
      const float surface = static_cast<float>(cells[c]);
      for (int u = c * stride; u < std::min((c + 1) * stride, width); ++u)
        if (row[u] - surface >= low && row[u] - surface <= high) row[u] = 0.f;
    }
  }
}

}  // extern "C"
