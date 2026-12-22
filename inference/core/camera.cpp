// One camera frame in one pass: the color image undistorted, the depth image drawn into it.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace {

// Threads that sleep between frames; the caller works along.
class Pool {
 public:
  explicit Pool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { work(); });
  }
  ~Pool() {
    { std::lock_guard lock(mutex_); stopping_ = true; }
    wake_.notify_all();
    for (auto& worker : workers_) worker.join();
  }
  void run(int count, const std::function<void(int)>& task) {
    { std::lock_guard lock(mutex_); task_ = &task; count_ = count; next_ = 0; active_ = static_cast<int>(workers_.size()); ++round_; }
    wake_.notify_all();
    for (int i; (i = next_++) < count;) task(i);
    std::unique_lock lock(mutex_);
    done_.wait(lock, [this] { return active_ == 0; });
  }

 private:
  void work() {
    for (long seen = 0;;) {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, [&] { return stopping_ || round_ != seen; });
      if (stopping_) return;
      seen = round_;
      lock.unlock();
      for (int i; (i = next_++) < count_;) (*task_)(i);
      lock.lock();
      if (--active_ == 0) done_.notify_one();
    }
  }
  std::vector<std::thread> workers_;
  std::mutex mutex_;
  std::condition_variable wake_, done_;
  const std::function<void(int)>* task_ = nullptr;
  std::atomic<int> next_{0};
  int count_ = 0, active_ = 0;
  long round_ = 0;
  bool stopping_ = false;
};

struct Rectifier {
  explicit Rectifier(int threads) : pool(threads) {}
  int depth_width, depth_height, width, height;
  float ray0[3], ray_x[3], ray_y[3], t[3];  // a depth pixel's ray in the color frame: ray0 + x ray_x + y ray_y
  float fx, fy, cx, cy, scale;
  std::vector<float> map_x, map_y;
  std::vector<int> source;        // per undistorted pixel the first of its four raw pixels (byte), -1 at the border
  std::vector<uint16_t> weights;  // their weights, in 1 / 16384
  std::vector<int16_t> corners;   // per depth row: the columns' first u, first v, last u, last v
  std::vector<float> depth;       // per depth pixel the depth along the color camera's axis
  std::vector<int> first, last;   // the undistorted rows each depth row reaches
  Pool pool;
};

constexpr int BANDS = 12;

// The rows [first, last) of the undistorted color: bilinear, black outside the image.
void undistort(const Rectifier& r, const uint8_t* __restrict raw, uint8_t* __restrict out, int first, int last) {
  const int width = r.width, height = r.height, stride = 3 * width;
  for (long i = static_cast<long>(first) * width; i < static_cast<long>(last) * width; ++i) {
    const uint16_t* w = &r.weights[4 * i];
    if (r.source[i] >= 0) {
      const uint8_t* p = raw + r.source[i];
      for (int k = 0; k < 3; ++k)
        out[3 * i + k] = static_cast<uint8_t>((p[k] * w[0] + p[k + 3] * w[1] + p[k + stride] * w[2] + p[k + stride + 3] * w[3] + 8192) >> 14);
      continue;
    }
    const int x = static_cast<int>(std::floor(r.map_x[i])), y = static_cast<int>(std::floor(r.map_y[i]));
    const auto at = [&](int u, int v, int k) {
      return u >= 0 && v >= 0 && u < width && v < height ? raw[static_cast<long>(v) * stride + 3 * u + k] : 0;
    };
    for (int k = 0; k < 3; ++k)
      out[3 * i + k] = static_cast<uint8_t>((at(x, y, k) * w[0] + at(x + 1, y, k) * w[1] + at(x, y + 1, k) * w[2]
                                             + at(x + 1, y + 1, k) * w[3] + 8192) >> 14);
  }
}

// The rectangle of undistorted pixels that the corners of each depth pixel in the rows [first, last) cover.
void project_depth(Rectifier& r, const uint16_t* __restrict raw, int first, int last) {
  const int columns = r.depth_width;
  for (int row = first; row < last; ++row) {
    const uint16_t* __restrict values = raw + static_cast<long>(row) * columns;
    int16_t* __restrict ua = &r.corners[4 * static_cast<long>(row) * columns];
    int16_t *__restrict va = ua + columns, *__restrict ub = va + columns, *__restrict vb = ub + columns;
    float* __restrict depth = &r.depth[static_cast<long>(row) * columns];
    float a[3], b[3], c[3];
    for (int k = 0; k < 3; ++k) {
      c[k] = r.ray0[k] + row * r.ray_y[k];
      a[k] = c[k] - .5f * (r.ray_x[k] + r.ray_y[k]);
      b[k] = c[k] + .5f * (r.ray_x[k] + r.ray_y[k]);
    }
    const float dx = r.ray_x[0], dy = r.ray_x[1], dz = r.ray_x[2], tx = r.t[0], ty = r.t[1], tz = r.t[2];
    const float fx = r.fx, fy = r.fy, cx = r.cx + .5f, cy = r.cy + .5f, scale = r.scale;
    const float width = static_cast<float>(r.width), height = static_cast<float>(r.height);
    int lowest = r.height, highest = -1;
    // Arithmetic only, so that the compiler vectorizes it: a pixel that is not seen gets an empty rectangle.
    const float right = width - 1.f, low = height - 1.f;
    for (int x = 0; x < columns; ++x) {
      const float z = values[x] * scale, along = static_cast<float>(x);
      const float za = 1.f / ((a[2] + along * dz) * z + tz), zb = 1.f / ((b[2] + along * dz) * z + tz);
      const float u0 = fx * ((a[0] + along * dx) * z + tx) * za + cx, v0 = fy * ((a[1] + along * dy) * z + ty) * za + cy;
      const float u1 = fx * ((b[0] + along * dx) * z + tx) * zb + cx, v1 = fy * ((b[1] + along * dy) * z + ty) * zb + cy;
      const int seen = (values[x] != 0) & (u0 > -1.f) & (v0 > -1.f) & (u1 < width + 1.f) & (v1 < height + 1.f);
      const float ul = u0 > 0.f ? u0 : 0.f, vl = v0 > 0.f ? v0 : 0.f, uh = u1 < right ? u1 : right, vh = v1 < low ? v1 : low;
      const float keep = static_cast<float>(seen);
      ua[x] = static_cast<int16_t>(static_cast<int>(ul * keep + (1.f - keep)));
      va[x] = static_cast<int16_t>(static_cast<int>(vl * keep + (1.f - keep)));
      ub[x] = static_cast<int16_t>(static_cast<int>(uh * keep));
      vb[x] = static_cast<int16_t>(static_cast<int>(vh * keep));
      depth[x] = (c[2] + along * dz) * z + tz;
    }
    for (int x = 0; x < columns; ++x) {
      if (va[x] > vb[x]) continue;
      lowest = std::min<int>(lowest, va[x]);
      highest = std::max<int>(highest, vb[x]);
    }
    r.first[row] = lowest; r.last[row] = highest;
  }
}

// The undistorted rows [first, last) of the depth: the nearest surface of the rectangles that cover a pixel.
void draw_depth(const Rectifier& r, float* out, int first, int last) {
  const int width = r.width, columns = r.depth_width;
  std::fill(out + static_cast<long>(first) * width, out + static_cast<long>(last) * width, 1e9f);
  for (int row = 0; row < r.depth_height; ++row) {
    if (r.last[row] < first || r.first[row] >= last) continue;
    const int16_t* ua = &r.corners[4 * static_cast<long>(row) * columns];
    const int16_t *va = ua + columns, *ub = va + columns, *vb = ub + columns;
    const float* depth = &r.depth[static_cast<long>(row) * columns];
    for (int x = 0; x < columns; ++x)
      for (int v = std::max<int>(va[x], first); v <= std::min<int>(vb[x], last - 1); ++v) {
        float* cells = out + static_cast<long>(v) * width;
        for (int u = ua[x]; u <= ub[x]; ++u) cells[u] = std::min(cells[u], depth[x]);
      }
  }
  for (long i = static_cast<long>(first) * width; i < static_cast<long>(last) * width; ++i) out[i] = out[i] > 1e8f ? 0.f : out[i];
}

}  // namespace

extern "C" {

// geometry: the depth camera's fx, fy, cx, cy, the depth -> color rotation (rows) and translation [m], the color
// camera's fx, fy, cx, cy, and the depth unit [m]. The maps give each undistorted pixel's place in the raw color image.
void* fg_rectifier_create(const int* sizes, const float* g, const float* map_x, const float* map_y, int threads) {
  auto* r = new Rectifier(std::max(threads, 1));
  r->depth_width = sizes[0]; r->depth_height = sizes[1]; r->width = sizes[2]; r->height = sizes[3];
  for (int k = 0; k < 3; ++k) {
    const float* row = g + 4 + 3 * k;
    r->ray_x[k] = row[0] / g[0];
    r->ray_y[k] = row[1] / g[1];
    r->ray0[k] = row[2] - row[0] * g[2] / g[0] - row[1] * g[3] / g[1];
    r->t[k] = g[13 + k];
  }
  r->fx = g[16]; r->fy = g[17]; r->cx = g[18]; r->cy = g[19]; r->scale = g[20];
  const long size = static_cast<long>(r->width) * r->height;
  r->map_x.assign(map_x, map_x + size); r->map_y.assign(map_y, map_y + size);
  r->source.resize(size); r->weights.resize(4 * size);
  for (long i = 0; i < size; ++i) {
    const int x = static_cast<int>(std::floor(map_x[i])), y = static_cast<int>(std::floor(map_y[i]));
    const int wx = static_cast<int>(std::lround((map_x[i] - x) * 128.f)), wy = static_cast<int>(std::lround((map_y[i] - y) * 128.f));
    r->source[i] = x >= 0 && y >= 0 && x + 1 < r->width && y + 1 < r->height ? 3 * (y * r->width + x) : -1;
    const int w[4] = {(128 - wx) * (128 - wy), wx * (128 - wy), (128 - wx) * wy, wx * wy};
    std::copy(w, w + 4, &r->weights[4 * i]);
  }
  const long cells = static_cast<long>(r->depth_width) * r->depth_height;
  r->corners.resize(4 * cells); r->depth.resize(cells); r->first.resize(r->depth_height); r->last.resize(r->depth_height);
  return r;
}

void fg_rectifier_destroy(void* handle) { delete static_cast<Rectifier*>(handle); }

void fg_rectify(void* handle, const uint8_t* color, const uint16_t* depth, uint8_t* color_out, float* depth_out) {
  auto& r = *static_cast<Rectifier*>(handle);
  r.pool.run(2 * BANDS, [&](int i) {
    const int band = i % BANDS;
    if (i < BANDS) project_depth(r, depth, band * r.depth_height / BANDS, (band + 1) * r.depth_height / BANDS);
    else undistort(r, color, color_out, band * r.height / BANDS, (band + 1) * r.height / BANDS);
  });
  r.pool.run(BANDS, [&](int i) { draw_depth(r, depth_out, i * r.height / BANDS, (i + 1) * r.height / BANDS); });
}

}  // extern "C"
