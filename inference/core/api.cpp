// The C interface inference/core/__init__.py binds.
#include "core.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>

using namespace fg;

namespace {

struct Handle {
  Policy policy{};
  std::map<std::string, std::pair<Array*, long>> arrays;  // name -> (array, its length)
  std::string message;
};

void register_arrays(Handle& h) {
  Policy& p = h.policy;
  const long chain = KEYPOINTS * MAX_CHAIN;
#define A(name, size) h.arrays[#name] = {&p.name, size}
  A(arm_parent_position, 21); A(arm_parent_rotation, 28); A(arm_child_inverse, 4); A(flange_position, 3);
  A(mount_position, 3); A(mount_rotation, 4); A(arm_limits, 14); A(arm_velocity_limits, ARM); A(arm_max_speed, ARM);
  A(arm_windup, ARM); A(arm_acceleration_step, 1); A(arm_margin, 1); A(step_dt, 1);
  A(hand_hard_limits, 2 * HAND); A(hand_soft_limits, 2 * HAND); A(hand_velocity_limits, HAND);
  A(position_increment, HAND); A(feedforward_increment, HAND); A(feedforward_bound, HAND);
  A(goal_smoothing, 2); A(target_position_scale, 1);
  A(keypoint_steps, KEYPOINTS); A(keypoint_offset, 3 * KEYPOINTS); A(chain_translation, 3 * chain);
  A(chain_rotation, 4 * chain); A(chain_axis, 3 * chain); A(chain_joint, chain);
  A(column_mean, COLUMNS); A(column_scale, COLUMNS); A(block_embedding, -1);
  A(token_weight, TOKEN_FEATURES * TOKEN_HIDDEN); A(token_level, LEVELS * TOKEN_HIDDEN);
  A(embed_weight, TOKEN_HIDDEN * WIDTH); A(embed_bias, WIDTH); A(token_norm_weight, WIDTH); A(token_norm_bias, WIDTH);
  A(key_weight, KEYPOINTS * HEADS * WIDTH); A(key_bias, KEYPOINTS * HEADS);
  A(value_weight, WIDTH * WIDTH); A(value_bias, WIDTH); A(mix_weight, WIDTH * WIDTH); A(mix_bias, WIDTH);
  A(mix_norm_weight, WIDTH); A(mix_norm_bias, WIDTH);
  A(project_weight, ATTENTION * KEYPOINTS * WIDTH); A(project_bias, ATTENTION);
  A(cloud_x, CLOUD); A(cloud_y, CLOUD); A(cloud_z, CLOUD); A(normals, 3 * CLOUD); A(shape, SHAPE);
#undef A
}

}  // namespace

extern "C" {

void* fg_create() {
  auto* h = new Handle;
  register_arrays(*h);
  return h;
}

void fg_destroy(void* handle) { delete static_cast<Handle*>(handle); }

const char* fg_message(void* handle) { return static_cast<Handle*>(handle)->message.c_str(); }

int fg_set(void* handle, const char* name, const float* data, long count) {
  auto& h = *static_cast<Handle*>(handle);
  const auto found = h.arrays.find(name);
  if (found == h.arrays.end() || (found->second.second >= 0 && found->second.second != count)) {
    h.message = std::string("unknown array or wrong length: ") + name + " (" + std::to_string(count) + ")";
    return 1;
  }
  found->second.first->assign(data, data + count);
  return 0;
}

int fg_add_layer(void* handle, const char* net, const float* weight, const float* bias, int rows, int cols) {
  auto& h = *static_cast<Handle*>(handle);
  Layer layer{rows, cols, Array(weight, weight + static_cast<size_t>(rows) * cols), Array(bias, bias + rows)};
  const std::string name = net;
  if (name == "lstm") h.policy.lstm = std::move(layer);
  else if (name == "mlp") h.policy.mlp.push_back(std::move(layer));
  else if (name == "split") h.policy.split_net.push_back(std::move(layer));
  else { h.message = "unknown network: " + name; return 1; }
  return 0;
}

// Checks that every array (the object's aside) and layer is set and fits, and sizes the working memory.
int fg_finalize(void* handle) {
  auto& h = *static_cast<Handle*>(handle);
  Policy& p = h.policy;
  for (const auto& [name, entry] : h.arrays)
    if (entry.first->empty() && name.rfind("cloud_", 0) != 0 && name != "normals" && name != "shape") {
      h.message = "unset array: " + name;
      return 1;
    }
  const int n = p.lstm.rows / 4, head = n + static_cast<int>(p.block_embedding.size());
  const auto chained = [&](const std::vector<Layer>& layers, int width, int output) {
    int largest = 0;
    for (const auto& layer : layers) {
      if (layer.cols != width) return -1;
      largest = std::max(largest, width = layer.rows);
    }
    return width == output ? largest : -1;
  };
  const int a = chained(p.mlp, head, LATENTS), b = chained(p.split_net, head + 2 * HAND, HAND);
  if (n < 1 || p.lstm.cols != INPUTS + n || a < 0 || b < 0) {
    h.message = "the layers' widths do not fit together";
    return 1;
  }
  p.hidden.assign(n, 0.f); p.cell.assign(n, 0.f); p.gates.assign(4 * n, 0.f); p.lstm_input.assign(INPUTS + n, 0.f);
  p.head_input.assign(head + 2 * HAND, 0.f);
  p.scratch_a.assign(std::max(a, b), 0.f); p.scratch_b.assign(std::max(a, b), 0.f);
  return 0;
}

// An episode's start: the goal (palm position, quaternion xyzw, hand joints, lift height), the held targets at the
// measured joints, no feed-forward, the memory zero.
void fg_reset(void* handle, const float* goal, const float* arm_q, const float* hand_q) {
  Policy& p = static_cast<Handle*>(handle)->policy;
  std::memcpy(p.goal, goal, sizeof(p.goal));
  std::memcpy(p.arm_held, arm_q, sizeof(p.arm_held));
  std::memcpy(p.hand_target, hand_q, sizeof(p.hand_target));
  std::fill(std::begin(p.arm_velocity), std::end(p.arm_velocity), 0.f);
  std::fill(std::begin(p.hand_feedforward), std::end(p.hand_feedforward), 0.f);
  std::fill(p.hidden.begin(), p.hidden.end(), 0.f);
  std::fill(p.cell.begin(), p.cell.end(), 0.f);
}

// One control step: reading = arm q, dq, hand q, dq, object pose (xyz, xyzw); out = arm target, hand target, feed-forward.
void fg_step(void* handle, const float* reading, float* out) {
  Policy& p = static_cast<Handle*>(handle)->policy;
  using clock = std::chrono::steady_clock;
  auto last = clock::now();
  const auto lap = [&](int stage) {
    const auto now = clock::now();
    p.stage_us[stage] = std::chrono::duration<float, std::micro>(now - last).count();
    last = now;
  };
  std::memcpy(p.arm_q, reading, sizeof(p.arm_q));
  std::memcpy(p.arm_dq, reading + ARM, sizeof(p.arm_dq));
  std::memcpy(p.hand_q, reading + 2 * ARM, sizeof(p.hand_q));
  std::memcpy(p.hand_dq, reading + 2 * ARM + HAND, sizeof(p.hand_dq));
  std::memcpy(p.object_pose, reading + 2 * (ARM + HAND), sizeof(p.object_pose));
  observe(p); lap(0);
  attention(p); lap(1);
  network(p); lap(2);
  split_requests(p);
  command(p); lap(3);
  std::memcpy(out, p.arm_held, sizeof(p.arm_held));
  std::memcpy(out + ARM, p.hand_target, sizeof(p.hand_target));
  std::memcpy(out + ARM + HAND, p.hand_feedforward, sizeof(p.hand_feedforward));
}

// A live float array of the policy's state or last step, by name (length in `count`; null for an unknown name).
float* fg_view(void* handle, const char* name, long* count) {
  Policy& p = static_cast<Handle*>(handle)->policy;
  const std::string key = name;
#define VIEW(member) if (key == #member) { *count = sizeof(p.member) / sizeof(float); return reinterpret_cast<float*>(p.member); }
  VIEW(arm_held) VIEW(arm_velocity) VIEW(hand_target) VIEW(hand_feedforward) VIEW(palm) VIEW(columns) VIEW(inputs)
  VIEW(split) VIEW(latent) VIEW(load) VIEW(action) VIEW(stage_us)
#undef VIEW
  if (key == "hidden") { *count = static_cast<long>(p.hidden.size()); return p.hidden.data(); }
  if (key == "cell") { *count = static_cast<long>(p.cell.size()); return p.cell.data(); }
  return nullptr;
}

}  // extern "C"
