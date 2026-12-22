// Kinematics, the actor's observation columns, the hand-object neighbour search and the PC side's command update.
// Compiled without fast-math and without contraction: the float32 arithmetic follows the policy's definitions.
#include "core.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fg {
namespace {

struct V3 { float x, y, z; };
struct Q { float x, y, z, w; };

inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float norm(V3 a) { return std::sqrt(dot(a, a)); }
inline Q operator*(Q a, Q b) {
  return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
          a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
inline Q conjugate(Q q) { return {-q.x, -q.y, -q.z, q.w}; }
inline V3 rotate(Q q, V3 v) {
  const V3 u{q.x, q.y, q.z};
  const V3 t = cross(u, v) * 2.0f;
  return v + t * q.w + cross(u, t);
}
inline Q axis_angle(V3 axis, float angle) {
  const float s = std::sin(0.5f * angle);
  return {axis.x * s, axis.y * s, axis.z * s, std::cos(0.5f * angle)};
}
inline V3 v3(const float* p) { return {p[0], p[1], p[2]}; }
inline Q quat(const float* p) { return {p[0], p[1], p[2], p[3]}; }
inline float clamp(float v, float lo, float hi) { return std::min(std::max(v, lo), hi); }
inline void put(float*& out, V3 v) { *out++ = v.x; *out++ = v.y; *out++ = v.z; }
inline void put_clamped(float*& out, V3 v, float scale) {
  *out++ = clamp(v.x / scale, -1.f, 1.f); *out++ = clamp(v.y / scale, -1.f, 1.f); *out++ = clamp(v.z / scale, -1.f, 1.f);
}

// The rotation matrix's first two columns.
void put_rotation6(float*& out, Q q) {
  const float s = 2.0f / (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  *out++ = 1.f - s * (q.y * q.y + q.z * q.z); *out++ = s * (q.x * q.y + q.z * q.w); *out++ = s * (q.x * q.z - q.y * q.w);
  *out++ = s * (q.x * q.y - q.z * q.w); *out++ = 1.f - s * (q.x * q.x + q.z * q.z); *out++ = s * (q.y * q.z + q.x * q.w);
}

// The pose (p, q) of frame 2 in frame 1.
void relative(V3 p1, Q q1, V3 p2, Q q2, V3& p, Q& q) {
  const Q inverse = conjugate(q1);
  p = rotate(inverse, p2 - p1);
  q = inverse * q2;
}

V3 rotation_vector(Q q) {
  if (q.w < 0.f) q = {-q.x, -q.y, -q.z, -q.w};
  const V3 u{q.x, q.y, q.z};
  const float half = std::atan2(norm(u), q.w), angle = 2.f * half;
  const float ratio = std::fabs(angle) > 1e-6f ? std::sin(half) / angle : 0.5f - angle * angle / 48.f;
  return {u.x / ratio, u.y / ratio, u.z / ratio};
}

inline float unit_range(float q, const float* limits) {
  const float range = std::max(limits[1] - limits[0], 1e-6f);
  return clamp(2.f * (q - limits[0]) / range - 1.f, -1.f, 1.f);
}

inline float asinh_scale(float value, float fine, float reference) {
  return std::asinh(value / fine) / static_cast<float>(std::asinh(static_cast<double>(reference) / fine));
}

// The NEIGHBOURS nearest of the cloud's first `count` points, ordered by (squared distance, index).
void nearest(const Policy& s, V3 x, int count, int* ids) {
  alignas(64) float distance[CLOUD];
  const float *px = s.cloud_x.data(), *py = s.cloud_y.data(), *pz = s.cloud_z.data();
  for (int i = 0; i < count; ++i) {
    const float dx = px[i] - x.x, dy = py[i] - x.y, dz = pz[i] - x.z;
    distance[i] = dx * dx + dy * dy + dz * dz;
  }
  float best[NEIGHBOURS];
  std::fill(best, best + NEIGHBOURS, INFINITY);
  std::fill(ids, ids + NEIGHBOURS, 0);
  constexpr int BLOCK = 32;
  for (int start = 0; start < count; start += BLOCK) {
    float low = INFINITY;
    for (int i = start; i < start + BLOCK; ++i) low = low < distance[i] ? low : distance[i];
    if (!(low < best[NEIGHBOURS - 1])) continue;
    for (int i = start; i < start + BLOCK; ++i) {
      if (!(distance[i] < best[NEIGHBOURS - 1])) continue;
      int j = NEIGHBOURS - 1;
      for (; j > 0 && distance[i] < best[j - 1]; --j) { best[j] = best[j - 1]; ids[j] = ids[j - 1]; }
      best[j] = distance[i]; ids[j] = i;
    }
  }
}

}  // namespace

// The palm pose and twist in the arm's base frame from the measured arm joints.
static void palm_reading(Policy& s) {
  Q rot{0.f, 0.f, 0.f, 1.f};
  V3 pos{0.f, 0.f, 0.f}, axes[ARM], origins[ARM];
  const Q child = quat(s.arm_child_inverse.data());
  for (int i = 0; i < ARM; ++i) {
    pos = pos + rotate(rot, v3(&s.arm_parent_position[3 * i]));
    rot = rot * quat(&s.arm_parent_rotation[4 * i]);
    axes[i] = rotate(rot, {1.f, 0.f, 0.f});
    origins[i] = pos;
    rot = rot * axis_angle({1.f, 0.f, 0.f}, s.arm_q[i]) * child;
  }
  pos = pos + rotate(rot, v3(s.flange_position.data()));
  pos = pos + rotate(rot, v3(s.mount_position.data()));
  rot = rot * quat(s.mount_rotation.data());
  V3 linear{0.f, 0.f, 0.f}, angular{0.f, 0.f, 0.f};
  for (int i = 0; i < ARM; ++i) {
    angular = angular + axes[i] * s.arm_dq[i];
    linear = linear + cross(axes[i], pos - origins[i]) * s.arm_dq[i];
  }
  const float values[13] = {pos.x, pos.y, pos.z, rot.x, rot.y, rot.z, rot.w,
                            linear.x, linear.y, linear.z, angular.x, angular.y, angular.z};
  std::memcpy(s.palm, values, sizeof(values));
}

// The point tokens (KEYPOINTS, TOKENS, TOKEN_FEATURES) of the hand's keypoints on the perceived object.
static void point_tokens(Policy& s) {
  const V3 palm_p = v3(s.palm), object_p = v3(s.object_pose);
  const Q palm_q = quat(s.palm + 3), object_q = quat(s.object_pose + 3);
  const Q object_inverse = conjugate(object_q), palm_from_object = conjugate(palm_q) * object_q;
  constexpr float GAIN = 20.f, CAP = 0.25f, KNEE = 0.04f;
  for (int k = 0; k < KEYPOINTS; ++k) {
    V3 p = palm_p;
    Q q = palm_q;
    const int steps = static_cast<int>(s.keypoint_steps[k]);
    for (int j = 0; j < steps; ++j) {
      const int row = k * MAX_CHAIN + j;
      p = p + rotate(q, v3(&s.chain_translation[3 * row]));
      q = q * quat(&s.chain_rotation[4 * row]);
      const int joint = static_cast<int>(s.chain_joint[row]);
      if (joint >= 0) q = q * axis_angle(v3(&s.chain_axis[3 * row]), s.hand_q[joint]);
    }
    const V3 x = rotate(object_inverse, p + rotate(q, v3(&s.keypoint_offset[3 * k])) - object_p);
    int* ids = s.neighbours + k * TOKENS;
    nearest(s, x, CLOUD, ids);
    nearest(s, x, 256, ids + NEIGHBOURS);
    nearest(s, x, 32, ids + 2 * NEIGHBOURS);
    float* token = s.tokens + k * TOKENS * TOKEN_FEATURES;
    for (int t = 0; t < TOKENS; ++t, token += TOKEN_FEATURES) {
      const int i = ids[t];
      const V3 delta{s.cloud_x[i] - x.x, s.cloud_y[i] - x.y, s.cloud_z[i] - x.z};
      const V3 r = rotate(palm_from_object, delta), n = rotate(palm_from_object, v3(&s.normals[3 * i]));
      const float plane = -dot(r, n), capped = std::min(std::fabs(plane), CAP);
      const float code = (1.f + KNEE / CAP) * capped / (capped + KNEE);
      token[0] = r.x * GAIN; token[1] = r.y * GAIN; token[2] = r.z * GAIN;
      token[3] = n.x; token[4] = n.y; token[5] = n.z;
      token[6] = norm(delta) * GAIN; token[7] = plane < 0.f ? -code : code;
    }
  }
}

// The actor's normalized columns before normalization, in its input order, and the split state.
void observe(Policy& s) {
  palm_reading(s);
  float* out = s.columns;
  const V3 palm_p = v3(s.palm), object_p = v3(s.object_pose);
  const Q palm_q = quat(s.palm + 3), object_q = quat(s.object_pose + 3);
  // Proprioception.
  put_clamped(out, palm_p, 1.f);
  put_rotation6(out, palm_q);
  put_clamped(out, v3(s.palm + 7), 3.f);
  put_clamped(out, v3(s.palm + 10), 2.5f);
  for (int j = 0; j < ARM; ++j) *out++ = unit_range(s.arm_q[j], &s.arm_limits[2 * j]);
  for (int j = 0; j < ARM; ++j) *out++ = clamp(s.arm_dq[j] / s.arm_velocity_limits[j], -1.f, 1.f);
  for (int j = 0; j < ARM; ++j)
    *out++ = clamp((s.arm_held[j] - s.arm_q[j]) / (s.arm_limits[2 * j + 1] - s.arm_limits[2 * j]), -1.f, 1.f);
  for (int j = 0; j < ARM; ++j) *out++ = s.arm_velocity[j] / s.arm_max_speed[j];
  for (int j = 0; j < HAND; ++j) *out++ = unit_range(s.hand_q[j], &s.hand_hard_limits[2 * j]);
  for (int j = 0; j < HAND; ++j) *out++ = clamp(s.hand_dq[j] / s.hand_velocity_limits[j], -1.f, 1.f);
  for (int j = 0; j < HAND; ++j)
    *out++ = clamp((s.hand_target[j] - s.hand_q[j]) / (s.hand_hard_limits[2 * j + 1] - s.hand_hard_limits[2 * j]), -1.f, 1.f);
  // The object in the palm and in the base.
  V3 p; Q q;
  relative(palm_p, palm_q, object_p, object_q, p, q);
  put_clamped(out, p, 1.f);
  put_rotation6(out, q);
  put_clamped(out, object_p, 1.f);
  put_rotation6(out, object_q);
  // The goal error: the final palm pose in the measured palm frame, and the grasp hand.
  const V3 goal_p = v3(s.goal);
  const Q goal_q = quat(s.goal + 3);
  V3 palm_po; Q palm_qo;
  relative(object_p, object_q, palm_p, palm_q, palm_po, palm_qo);
  relative(palm_po, palm_qo, goal_p, goal_q, p, q);
  const V3 rotation = rotation_vector(q);
  const float smooth_p = s.goal_smoothing[0], smooth_r = s.goal_smoothing[1];
  const float scale_p = std::sqrt(dot(p, p) + smooth_p * smooth_p);
  put(out, {p.x / scale_p, p.y / scale_p, p.z / scale_p});
  const float angle = norm(rotation), safe = std::max(angle, 1e-12f), sine = std::sin(angle);
  const float half = std::sin(0.5f * angle), versine = 2.f * (half * half);
  const float x = rotation.x / safe, y = rotation.y / safe, z = rotation.z / safe;
  const float scale_r = std::sqrt(dot(rotation, rotation) + smooth_r * smooth_r);
  const float six[6] = {versine * (x * x - 1.f), sine * z + versine * y * x, versine * z * x - sine * y,
                        versine * x * y - sine * z, versine * (y * y - 1.f), sine * x + versine * z * y};
  for (float value : six) *out++ = value / scale_r;
  const float* goal_hand = s.goal + 7;
  for (int j = 0; j < HAND; ++j)
    *out++ = clamp((goal_hand[j] - s.hand_q[j]) / std::max(s.hand_soft_limits[2 * j + 1] - s.hand_soft_limits[2 * j], 1e-6f), -1.f, 1.f);
  // The target condition (its object index is no actor input) and the goal error's magnitude.
  put_clamped(out, goal_p, s.target_position_scale[0]);
  put_rotation6(out, goal_q);
  for (int j = 0; j < HAND; ++j) *out++ = unit_range(goal_hand[j], &s.hand_hard_limits[2 * j]);
  *out++ = asinh_scale(norm(p), 0.05f, 0.1f);
  *out++ = asinh_scale(angle, static_cast<float>(M_PI / 18.0), static_cast<float>(M_PI));
  // The held feed-forward, the lift command and the object's shape row.
  for (int j = 0; j < HAND; ++j) *out++ = s.hand_feedforward[j] / s.feedforward_bound[j];
  *out++ = clamp((s.goal[GOAL - 1] - s.object_pose[2]) / 0.30f, -1.f, 2.f);
  std::memcpy(out, s.shape.data(), SHAPE * sizeof(float));
  point_tokens(s);
  for (int j = 0; j < HAND; ++j) {
    const float lo = s.hand_soft_limits[2 * j], hi = s.hand_soft_limits[2 * j + 1];
    const float near = clamp(s.hand_q[j], lo, hi), step = s.position_increment[j], increment = s.feedforward_increment[j];
    s.split[0][j] = (s.hand_target[j] - near) / step;
    s.split[1][j] = s.hand_feedforward[j] / increment;
    s.split[2][j] = (lo - near) / step;
    s.split[3][j] = (hi - near) / step;
    s.split[4][j] = s.feedforward_bound[j] / increment;
    s.split[5][j] = near;
  }
}

// The net drive's joint-target and feed-forward requests under the load estimate (the policy's split rule B).
void split_requests(Policy& s) {
  for (int j = 0; j < HAND; ++j) {
    const float p = s.split[0][j], f = s.split[1][j], f_max = s.split[4][j], load = s.load[j];
    const float d = clamp(s.latent[ARM + j], -1.f, 1.f);
    const float q_lo = std::min(std::max(s.split[2][j] - p, -1.f), 0.f), q_hi = std::max(std::min(s.split[3][j] - p, 1.f), 0.f);
    const float band = load * f_max;
    const float f_lo = std::min(std::max(std::max(-f_max, std::min(-band, f)) - f, -1.f), 0.f);
    const float f_hi = std::max(std::min(std::min(f_max, std::max(band, f)) - f, 1.f), 0.f);
    const float v = clamp(d, q_lo + f_lo, q_hi + f_hi);
    const float retire = v * f < 0.f ? std::copysign(std::min(std::fabs(v), std::fabs(f)), v) : 0.f;
    float y = clamp(retire + load * (v - retire), std::max(std::max(f_lo, v - q_hi), std::min(v, 0.f)),
                    std::min(std::min(f_hi, v - q_lo), std::max(v, 0.f)));
    float x = v - y;
    const float offset = p + x;
    float h = load * (load * (offset + f + y) - (f + y));
    h = clamp(h, std::max(std::max(x - q_hi, f_lo - y), std::max(std::min(p, 0.f), std::min(offset, 0.f))),
              std::min(std::min(x - q_lo, f_hi - y), std::min(std::max(p, 0.f), std::max(offset, 0.f))));
    x = x - h;
    y = y + h;
    s.action[ARM + j] = clamp(x + (d - v), -1.f, 1.f);
    s.action[ARM + HAND + j] = clamp(y, -1.f, 1.f);
  }
  std::memcpy(s.action, s.latent, ARM * sizeof(float));
}

// One control step of the held commands.
void command(Policy& s) {
  const float dt = s.step_dt[0], bound = s.arm_acceleration_step[0];
  for (int j = 0; j < ARM; ++j) {
    const float request = clamp(s.action[j], -1.f, 1.f), origin = s.arm_held[j], previous = s.arm_velocity[j];
    const float speed = clamp(request * s.arm_max_speed[j], previous - bound, previous + bound);
    float target = clamp(origin + speed * dt, s.arm_q[j] - s.arm_windup[j], s.arm_q[j] + s.arm_windup[j]);
    target = clamp(target, s.arm_limits[2 * j] + s.arm_margin[0], s.arm_limits[2 * j + 1] - s.arm_margin[0]);
    s.arm_held[j] = target;
    s.arm_velocity[j] = clamp((target - origin) / dt, -s.arm_max_speed[j], s.arm_max_speed[j]);
  }
  for (int j = 0; j < HAND; ++j) {
    const float lo = s.hand_soft_limits[2 * j], hi = s.hand_soft_limits[2 * j + 1];
    const float u_q = clamp(s.action[ARM + j], -1.f, 1.f), u_f = clamp(s.action[ARM + HAND + j], -1.f, 1.f);
    s.hand_target[j] = clamp(clamp(s.hand_target[j], lo, hi) + s.position_increment[j] * u_q, lo, hi);
    s.hand_feedforward[j] = clamp(s.hand_feedforward[j] + s.feedforward_increment[j] * u_f, -s.feedforward_bound[j],
                                  s.feedforward_bound[j]);
  }
}

}  // namespace fg
