#pragma once
#include "nucleo_norm.cuh"
#include <map>

namespace nucbf {
namespace fp {
__global__ void transposeK(const float* x, float* out, int rows, int cols, bool restore) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= rows * cols)
    return;
  int r = j / cols, c = j % cols;
  if (restore && r >= 384) {
    int p = r - 384;
    if (p >= 64)
      r = 384 + layout(p - 2);
    else if (p == 31 || p == 63)
      r = 384 + 384 + (p == 31 ? 30 : 62);
    else
      r = 384 + layout(p - int(p > 31));
  }
  out[c * rows + r] = x[j];
}
__global__ void concatK(const float* a, const float* b, float* dst, int m, int u, int v) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < m * (u + v)) {
    int r = j / (u + v), c = j % (u + v);
    dst[j] = c < u ? a[r * u + c] : b[r * v + c - u];
  }
}
inline Real concat(Real a, Real b, int m) {
  check(a.size() % m == 0 && b.size() % m == 0, "concat");
  Real out(a.size() + b.size());
  concatK<<<grid(out.size()), 256>>>(a.data(), b.data(), out.data(), m, a.size() / m, b.size() / m);
  ck(cudaGetLastError());
  return out;
}
__global__ void addK(float* x, const float* y, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    x[j] += y[j];
}
inline void add(Real x, Real y) {
  check(x.size() == y.size(), "addition");
  addK<<<grid(x.size()), 256>>>(x.data(), y.data(), x.size());
  ck(cudaGetLastError());
}
__global__ void gateK(float* a, const float* b, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    a[j] = (a[j] / (1.f + expf(-a[j]))) * b[j];
}
__global__ void noiseK(const float* t, const float* w, const float* b, float* out, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count) {
    int k = j % 256;
    float x = logf(t[j / 256] / 16.f) / 4.f;
    out[j] = cosf(6.283185307179586f * (__fmul_rn(x, w[k]) + b[k]));
  }
}
__global__ void baseK(const float* base, const float* delta, float* out, int n, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    out[j] = base[j % (n * 384)] + delta[j / (n * 384) * 384 + j % 384];
}
__global__ void relK(const int* res, const int* tok, const int* chain, const int* entity, const int* sym,
                     float* rel, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= n * n)
    return;
  int a = j / n, b = j % n;
  bool same = chain[a] == chain[b], e = entity[a] == entity[b];
  int i = same ? min(64, max(0, res[a] - res[b] + 32)) : 65;
  int k = same && res[a] == res[b] ? min(64, max(0, tok[a] - tok[b] + 32)) : 65;
  int l = e ? min(4, max(0, sym[a] - sym[b] + 2)) : 5;
  rel[j * 139 + i] = 1.f;
  rel[j * 139 + 66 + k] = 1.f;
  rel[j * 139 + 132] = e ? 1.f : 0.f;
  rel[j * 139 + 133 + l] = 1.f;
}

struct Net {
  Model& weights;
  cublasHandle_t h;
  int n;
  std::map<string, Real> cache;
  const string D = "diffusion.conditioning.";
  Real transposed(const string& key, int k, int d, bool restore = false) {
    auto it = cache.find(key);
    if (it != cache.end()) {
      check(it->second.size() == size_t(k) * d, "shape " + key);
      return it->second;
    }
    Real src = weights.f(key, size_t(k) * d), out(src.size());
    check(!restore || k == 833, "restore " + key);
    transposeK<<<grid(src.size()), 256>>>(src.data(), out.data(), k, d, restore);
    ck(cudaGetLastError());
    cache[key] = out;
    return out;
  }
  Real project(Real x, Real w, int width) {
    check(x.size() % width == 0 && w.size() % width == 0, "projection");
    int m = x.size() / width, d = w.size() / width;
    Real y(size_t(m) * d);
    const float one = 1.f, zero = 0.f;
    cb(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, d, m, width, &one, w.data(), CUDA_R_32F, width, x.data(),
                    CUDA_R_32F, width, &zero, y.data(), CUDA_R_32F, d, CUBLAS_COMPUTE_32F_FAST_TF32,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return y;
  }
  Real linear(Real x, int k, int d, const string& key) {
    return project(x, transposed(key, k, d, k == 833), k);
  }
  Real transition(Real x, int width, const string& key) {
    int wide = 2 * width;
    auto v = norm(weights, x, width, key + "ffwLayerNormScale", key + "ffwLayerNormOffset");
    auto w = transposed(key + "ffwTransition1", width, 2 * wide);
    int rows = x.size() / width;
    int chunks = rows < 3200 ? 1 : std::max(8, (rows + 1999999) / 2000000);
    int per = (rows + chunks - 1) / chunks;
    Real y(x.size());
    for (int r = 0; r < rows; r += per) {
      int length = std::min(per, rows - r) * width;
      auto f = v.sub(r * width, length);
      auto a = project(f, w.sub(0, width * wide), width);
      auto b = project(f, w.sub(width * wide, width * wide), width);
      gateK<<<grid(a.size()), 256>>>(a.data(), b.data(), a.size());
      ck(cudaGetLastError());
      auto out = linear(a, wide, width, key + "ffwTransition2");
      ck(cudaMemcpyAsync(y.data() + r * width, out.data(), length * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    return y;
  }
  Real residual(Real x, int width, bool pair) {
    for (int i = 0; i < 2; ++i) {
      auto y = transition(x, width,
                          D + (pair ? "pairTransitions." : "singleTransitions.") + std::to_string(i) + ".");
      add(x, y);
    }
    return x;
  }
  Real pair(Model& batch, Real trunk) {
    const int m = n * n;
    auto ids = [&](const string& k) { return batch.i("batch.features." + k, n); };
    auto a = ids("residueIndex"), b = ids("tokenIndex"), c = ids("asymId"), d = ids("entityId"),
         e = ids("symId");
    Real rel(m * 139);
    ck(cudaMemsetAsync(rel.data(), 0, rel.size() * sizeof(float)));
    relK<<<grid(m), 256>>>(a.data(), b.data(), c.data(), d.data(), e.data(), rel.data(), n);
    ck(cudaGetLastError());
    auto p = linear(rel, 139, 128, D + "relpeProjection");
    auto x = concat(trunk, p, m);
    auto z = linear(norm(weights, x, 256, D + "pairCondInitialNormScale"), 256, 128,
                    D + "pairCondInitialProjection");
    z = residual(z, 128, true);
    return z;
  }
  Real base(Real trunk, Real inputs) {
    auto x = concat(trunk, inputs, n);
    auto key = D + "singleCondInitialNormScale";
    auto gain = transposed(key, 833, 1, true);
    auto g = gain.data();
    Real scaled(n * 833);
    normK<float, 1><<<(n + 3) / 4, 128>>>(x.data(), g, nullptr, scaled.data(), n, 833, 32, 1.e-5f);
    ck(cudaGetLastError());
    auto s = linear(scaled, 833, 384, D + "singleCondInitialProjection");
    return s;
  }
  Real single(Real base, Real sigma) {
    int m = sigma.size();
    auto w = weights.f(D + "fourierWeight", 256), b = weights.f(D + "fourierBias", 256);
    Real noise(m * 256);
    noiseK<<<m, 256>>>(sigma.data(), w.data(), b.data(), noise.data(), noise.size());
    ck(cudaGetLastError());
    auto x = norm(weights, noise, 256, D + "noiseEmbeddingInitialNormScale");
    auto delta = linear(x, 256, 384, D + "noiseEmbeddingInitialProjection");
    Real s(m * n * 384);
    baseK<<<grid(s.size()), 256>>>(base.data(), delta.data(), s.data(), n, s.size());
    ck(cudaGetLastError());
    s = residual(s, 384, false);
    return s;
  }
};
} // namespace fp
} // namespace nucbf
