// One lane of the trained policy: readings in, held commands out. All arrays are float32, row-major.
#pragma once
#include <string>
#include <vector>

namespace fg {

constexpr int ARM = 7, HAND = 22, GOAL = 3 + 4 + HAND + 1, SHAPE = 30;
constexpr int KEYPOINTS = 18, LEVELS = 3, NEIGHBOURS = 8, TOKENS = LEVELS * NEIGHBOURS, TOKEN_FEATURES = 8, MAX_CHAIN = 8;
constexpr int CLOUD = 2048, COLUMNS = 244, ATTENTION = 126, INPUTS = COLUMNS + ATTENTION;
constexpr int TOKEN_HIDDEN = 32, WIDTH = 64, HEADS = 4, LATENTS = ARM + HAND, ACTIONS = ARM + 2 * HAND;

struct Layer {
  int rows = 0, cols = 0;
  std::vector<float> weight, bias;
};

using Array = std::vector<float>;

struct Policy {
  // The robot and the control law (inference/runtime/checkpoint.py sets every array by its name).
  Array arm_parent_position, arm_parent_rotation, arm_child_inverse, flange_position, mount_position, mount_rotation;
  Array arm_limits, arm_velocity_limits, arm_max_speed, arm_windup, arm_acceleration_step, arm_margin, step_dt;
  Array hand_hard_limits, hand_soft_limits, hand_velocity_limits, position_increment, feedforward_increment, feedforward_bound;
  Array goal_smoothing, target_position_scale;
  Array keypoint_steps, keypoint_offset, chain_translation, chain_rotation, chain_axis, chain_joint;
  // The network.
  Array column_mean, column_scale, block_embedding;
  Array token_weight, token_level, embed_weight, embed_bias, token_norm_weight, token_norm_bias, key_weight, key_bias;
  Array value_weight, value_bias, mix_weight, mix_bias, mix_norm_weight, mix_norm_bias, project_weight, project_bias;
  Layer lstm;
  std::vector<Layer> mlp, split_net;
  // The object: its metric cloud (fine to coarse prefixes), the points' normals and the shape row.
  Array cloud_x, cloud_y, cloud_z, normals, shape;

  // The step's inputs (one contiguous reading), the episode's goal and the held commands.
  float arm_q[ARM], arm_dq[ARM], hand_q[HAND], hand_dq[HAND], object_pose[7];
  float goal[GOAL];
  float arm_held[ARM], arm_velocity[ARM], hand_target[HAND], hand_feedforward[HAND];
  Array hidden, cell;
  // The step's intermediate values.
  float palm[13], columns[COLUMNS], inputs[INPUTS], split[6][HAND], latent[LATENTS], load[HAND], action[ACTIONS];
  int neighbours[KEYPOINTS * TOKENS];
  float tokens[KEYPOINTS * TOKENS * TOKEN_FEATURES];
  Array gates, lstm_input, head_input, scratch_a, scratch_b;
  float stage_us[4];  // observations, attention, recurrent network and heads, commands
};

void observe(Policy& s);          // geometry.cpp
void split_requests(Policy& s);
void command(Policy& s);
void attention(Policy& s);        // network.cpp
void network(Policy& s);

}  // namespace fg
