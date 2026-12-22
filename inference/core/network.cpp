// The actor network: hand-object attention, normalization, LSTM, the action head and the load head.
#include "core.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace fg {
namespace {

// y = W x + b, four rows at a time.
void multiply(const Layer& layer, const float* __restrict x, float* __restrict y) {
  const int rows = layer.rows, cols = layer.cols;
  const float* weight = layer.weight.data();
  int r = 0;
  for (; r + 4 <= rows; r += 4) {
    const float* __restrict a = weight + static_cast<size_t>(r) * cols;
    const float *__restrict b = a + cols, *__restrict c = b + cols, *__restrict d = c + cols;
    float sa = 0.f, sb = 0.f, sc = 0.f, sd = 0.f;
    for (int j = 0; j < cols; ++j) { sa += a[j] * x[j]; sb += b[j] * x[j]; sc += c[j] * x[j]; sd += d[j] * x[j]; }
    y[r] = sa + layer.bias[r]; y[r + 1] = sb + layer.bias[r + 1];
    y[r + 2] = sc + layer.bias[r + 2]; y[r + 3] = sd + layer.bias[r + 3];
  }
  for (; r < rows; ++r) {
    const float* __restrict a = weight + static_cast<size_t>(r) * cols;
    float sum = 0.f;
    for (int j = 0; j < cols; ++j) sum += a[j] * x[j];
    y[r] = sum + layer.bias[r];
  }
}

void elu(float* x, int n) {
  for (int i = 0; i < n; ++i) x[i] = x[i] > 0.f ? x[i] : std::exp(x[i]) - 1.f;
}

void layer_norm(float* x, const float* weight, const float* bias) {
  float mean = 0.f, variance = 0.f;
  for (int i = 0; i < WIDTH; ++i) mean += x[i];
  mean /= WIDTH;
  for (int i = 0; i < WIDTH; ++i) variance += (x[i] - mean) * (x[i] - mean);
  const float gain = 1.f / std::sqrt(variance / WIDTH + 1e-5f);
  for (int i = 0; i < WIDTH; ++i) x[i] = (x[i] - mean) * gain * weight[i] + bias[i];
}

const float* run(const std::vector<Layer>& layers, Policy& s, const float* input) {
  Array *from = &s.scratch_a, *to = &s.scratch_b;
  for (size_t k = 0; k < layers.size(); ++k) {
    multiply(layers[k], input, to->data());
    if (k + 1 < layers.size()) elu(to->data(), layers[k].rows);
    input = to->data();
    std::swap(from, to);
  }
  return input;
}

}  // namespace

// Weights stored input-major (token_weight, embed_weight, value_weight, mix_weight): the inner loops run over outputs.
void attention(Policy& s) {
  alignas(64) float embedded[TOKENS][WIDTH], mixed[KEYPOINTS][WIDTH];
  for (int k = 0; k < KEYPOINTS; ++k) {
    float logits[HEADS][TOKENS];
    const float* key = &s.key_weight[static_cast<size_t>(k) * HEADS * WIDTH];
    for (int t = 0; t < TOKENS; ++t) {
      alignas(64) float hidden[TOKEN_HIDDEN];
      std::memcpy(hidden, &s.token_level[(t / NEIGHBOURS) * TOKEN_HIDDEN], sizeof(hidden));
      const float* token = s.tokens + (k * TOKENS + t) * TOKEN_FEATURES;
      for (int f = 0; f < TOKEN_FEATURES; ++f)
        for (int c = 0; c < TOKEN_HIDDEN; ++c) hidden[c] += token[f] * s.token_weight[f * TOKEN_HIDDEN + c];
      elu(hidden, TOKEN_HIDDEN);
      float* e = embedded[t];
      std::memcpy(e, s.embed_bias.data(), WIDTH * sizeof(float));
      for (int h = 0; h < TOKEN_HIDDEN; ++h)
        for (int c = 0; c < WIDTH; ++c) e[c] += hidden[h] * s.embed_weight[h * WIDTH + c];
      layer_norm(e, s.token_norm_weight.data(), s.token_norm_bias.data());
      for (int h = 0; h < HEADS; ++h) {
        float sum = s.key_bias[k * HEADS + h];
        for (int c = 0; c < WIDTH; ++c) sum += e[c] * key[h * WIDTH + c];
        logits[h][t] = sum * 0.25f;  // 1 / sqrt(WIDTH / HEADS)
      }
    }
    alignas(64) float value[WIDTH];
    std::memcpy(value, s.value_bias.data(), sizeof(value));
    constexpr int DIM = WIDTH / HEADS;
    for (int h = 0; h < HEADS; ++h) {
      float top = logits[h][0], total = 0.f, share[TOKENS];
      for (int t = 1; t < TOKENS; ++t) top = std::max(top, logits[h][t]);
      for (int t = 0; t < TOKENS; ++t) { share[t] = std::exp(logits[h][t] - top); total += share[t]; }
      alignas(64) float pooled[WIDTH] = {};
      for (int t = 0; t < TOKENS; ++t)
        for (int c = 0; c < WIDTH; ++c) pooled[c] += share[t] / total * embedded[t][c];
      for (int c = 0; c < WIDTH; ++c)
        for (int d = 0; d < DIM; ++d) value[h * DIM + d] += pooled[c] * s.value_weight[c * WIDTH + h * DIM + d];
    }
    std::memcpy(mixed[k], s.mix_bias.data(), sizeof(mixed[k]));
    for (int i = 0; i < WIDTH; ++i)
      for (int c = 0; c < WIDTH; ++c) mixed[k][c] += value[i] * s.mix_weight[i * WIDTH + c];
    layer_norm(mixed[k], s.mix_norm_weight.data(), s.mix_norm_bias.data());
  }
  const float* flat = &mixed[0][0];
  for (int o = 0; o < ATTENTION; ++o) {
    const float* weight = &s.project_weight[static_cast<size_t>(o) * KEYPOINTS * WIDTH];
    float sum = s.project_bias[o];
    for (int i = 0; i < KEYPOINTS * WIDTH; ++i) sum += weight[i] * flat[i];
    s.inputs[COLUMNS + o] = sum;
  }
}

void network(Policy& s) {
  for (int i = 0; i < COLUMNS; ++i) s.inputs[i] = (s.columns[i] - s.column_mean[i]) * s.column_scale[i];
  const int n = static_cast<int>(s.hidden.size());
  std::memcpy(s.lstm_input.data(), s.inputs, sizeof(s.inputs));
  std::memcpy(s.lstm_input.data() + INPUTS, s.hidden.data(), n * sizeof(float));
  multiply(s.lstm, s.lstm_input.data(), s.gates.data());
  const float *__restrict in = s.gates.data(), *__restrict forget = in + n, *__restrict fresh = forget + n, *__restrict out = fresh + n;
  float *__restrict h = s.hidden.data(), *__restrict c = s.cell.data();
  for (int i = 0; i < n; ++i) {
    c[i] = c[i] / (1.f + std::exp(-forget[i])) + std::tanh(fresh[i]) / (1.f + std::exp(-in[i]));
    h[i] = std::tanh(c[i]) / (1.f + std::exp(-out[i]));
  }
  // The heads read the memory's output and the block's embedding; the load head also the PD offset and feed-forward.
  std::memcpy(s.head_input.data(), h, n * sizeof(float));
  std::memcpy(s.head_input.data() + n, s.block_embedding.data(), s.block_embedding.size() * sizeof(float));
  std::memcpy(s.latent, run(s.mlp, s, s.head_input.data()), sizeof(s.latent));
  float* extra = s.head_input.data() + n + s.block_embedding.size();
  for (int k = 0; k < 2; ++k)
    for (int j = 0; j < HAND; ++j) {
      const float x = s.split[k][j] / 6.f;
      extra[k * HAND + j] = x / std::sqrt(1.f + x * x);
    }
  const float* logit = run(s.split_net, s, s.head_input.data());
  for (int j = 0; j < HAND; ++j) s.load[j] = 1.f / (1.f + std::exp(-logit[j]));
}

}  // namespace fg
