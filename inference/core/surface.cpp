// The object's surface samples: farthest-point order and the nearest triangle's normal.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

struct V { float x, y, z; };
inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// Squared distance of p to the triangle a, b, c (the closest feature's regions).
float triangle_distance(V p, V a, V b, V c) {
  const V ab = b - a, ac = c - a, ap = p - a;
  const float d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0.f && d2 <= 0.f) return dot(ap, ap);
  const V bp = p - b;
  const float d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0.f && d4 <= d3) return dot(bp, bp);
  const auto to = [&](V q) { const V r = p - q; return dot(r, r); };
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) return to(a + ab * (d1 / (d1 - d3)));
  const V cp = p - c;
  const float d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0.f && d5 <= d6) return dot(cp, cp);
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) return to(a + ac * (d2 / (d2 - d6)));
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f) return to(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
  const float scale = 1.f / (va + vb + vc);
  return to(a + ab * (vb * scale) + ac * (vc * scale));
}

}  // namespace

extern "C" {

// `count` of the `size` points (x, y, z rows) in farthest-point order from the point `start`.
void fg_farthest(const float* points, long size, long count, long start, long* order) {
  std::vector<float> x(size), y(size), z(size), distance(size, INFINITY);
  for (long i = 0; i < size; ++i) { x[i] = points[3 * i]; y[i] = points[3 * i + 1]; z[i] = points[3 * i + 2]; }
  long current = start;
  for (long k = 0; k < count; ++k) {
    order[k] = current;
    const float cx = x[current], cy = y[current], cz = z[current];
    float largest = -1.f;
    for (long i = 0; i < size; ++i) {
      const float dx = x[i] - cx, dy = y[i] - cy, dz = z[i] - cz, d = dx * dx + dy * dy + dz * dz;
      distance[i] = d < distance[i] ? d : distance[i];
      largest = largest > distance[i] ? largest : distance[i];
    }
    current = std::find(distance.begin(), distance.end(), largest) - distance.begin();
  }
}

// Per point the unit normal of its nearest triangle (outward for an outward-wound mesh).
void fg_surface_normals(const float* points, long count, const float* vertices, const int* faces, long triangles,
                        float* normals) {
  std::vector<float> low[3], high[3];
  for (int a = 0; a < 3; ++a) { low[a].resize(triangles); high[a].resize(triangles); }
  const auto vertex = [&](int i) { return V{vertices[3 * i], vertices[3 * i + 1], vertices[3 * i + 2]}; };
  for (long t = 0; t < triangles; ++t)
    for (int a = 0; a < 3; ++a) {
      const float u = vertices[3 * faces[3 * t] + a], v = vertices[3 * faces[3 * t + 1] + a], w = vertices[3 * faces[3 * t + 2] + a];
      low[a][t] = std::min({u, v, w}); high[a][t] = std::max({u, v, w});
    }
  std::vector<float> bound(triangles);
  for (long i = 0; i < count; ++i) {
    const V p{points[3 * i], points[3 * i + 1], points[3 * i + 2]};
    // The squared distance to each triangle's box, a lower bound of the triangle's.
    for (long t = 0; t < triangles; ++t) {
      const float dx = std::max(std::max(low[0][t] - p.x, p.x - high[0][t]), 0.f);
      const float dy = std::max(std::max(low[1][t] - p.y, p.y - high[1][t]), 0.f);
      const float dz = std::max(std::max(low[2][t] - p.z, p.z - high[2][t]), 0.f);
      bound[t] = dx * dx + dy * dy + dz * dz;
    }
    float best = INFINITY;
    long nearest = 0;
    for (long t = 0; t < triangles; ++t) {
      if (!(bound[t] < best)) continue;
      const float d = triangle_distance(p, vertex(faces[3 * t]), vertex(faces[3 * t + 1]), vertex(faces[3 * t + 2]));
      if (d < best) { best = d; nearest = t; }
    }
    const V a = vertex(faces[3 * nearest]);
    const V n = cross(vertex(faces[3 * nearest + 1]) - a, vertex(faces[3 * nearest + 2]) - a);
    const float length = std::sqrt(dot(n, n));
    normals[3 * i] = n.x / length; normals[3 * i + 1] = n.y / length; normals[3 * i + 2] = n.z / length;
  }
}

}  // extern "C"
