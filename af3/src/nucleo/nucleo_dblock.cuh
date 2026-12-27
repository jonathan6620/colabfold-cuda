#pragma once
#include "nucleo_denoise.cuh"
#include "nucleo_pointwise.cuh"
namespace nucbf {
namespace fp {
// One token projection emits Q, K, V and the gate in adjacent row segments.
// Preserve the separate bias and scale roundings used by biasK and formatK.
__global__ void wideQKVGK(const float* x, const float* bias, float* a, float* b, float* v, float* gate,
                          int n, float scale, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= count)
    return;
  int row = j / 768, c = j % 768, src = row * 3072 + c;
  int dst = ((row / n * 16 + c / 48) * n + row % n) * 48 + c % 48;
  a[dst] = __fmul_rn(__fadd_rn(x[src], bias[c]), scale);
  b[dst] = x[src + 768];
  v[dst] = x[src + 1536];
  gate[j] = 1.f / (1.f + expf(-x[src + 2304]));
}
__global__ void wideGateK(const float* x, float* y, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count) {
    int src = (j / 1536) * 3072 + j % 1536;
    float a = x[src];
    y[j] = (a / (1.f + expf(-a))) * x[src + 1536];
  }
}
__global__ void biasK(float* x, const float* b, int d, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    x[j] += b[j % d];
}
__global__ void sigmoidF32K(float* g, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    g[j] = 1.f / (1.f + expf(-g[j]));
}
__global__ void gatedResidualK(float* x, const float* y, const float* gate, int period, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count) {
    // Retain the zero shift, including its effect on signed zero.
    float update = __fadd_rn(__fmul_rn(y[j], gate[j % period]), 0.f);
    x[j] = __fadd_rn(x[j], update);
  }
}
__global__ void formatK(const float* x, float* dst, int m, int h, int d, int q, int stride, int pitch,
                        int left, bool query, float divisor, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= count)
    return;
  int i = j / d, slot = i / stride, head = (slot / pitch) % h, sample = slot / (h * pitch);
  int row = slot % pitch * q + i % stride - left;
  float y = (row >= 0 && row < m) ? x[((sample * m + row) * h + head) * d + j % d] : 0.f;
  dst[j] = query ? __fmul_rn(y, divisor) : y;
}
__global__ void unpackK(const float* x, float* dst, const float* g, int m, int h, int d, int q, int steps,
                        int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= count)
    return;
  int i = j / d, head = i % h, sample = i / (m * h), row = (i / h) % m;
  int slot = (sample * h + head) * steps * q + row;
  dst[j] = x[slot * d + j % d] * g[j];
}
template <int W>
__global__ void softmaxK(float* logits, const float* bias, int m, int h, int q, int k, int steps, bool local,
                         int rows) {
  int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (r >= rows)
    return;
  int head = (r / (steps * q)) % h, idx = r % (steps * q);
  if (idx >= m) // No bias for padded queries or the gap between heads.
    return;
  float v[W];
  float hi = -CUDART_INF_F;
#pragma unroll
  for (int u = 0; u < W; ++u) {
    int col = lane + 32 * u;
    float y = -CUDART_INF_F;
    if (col < k) {
      int key = idx / q * q + col - (k - q) / 2;
      if (!local || (key >= 0 && key < m)) {
        int b = local ? (idx * k + col) * h + head : (head * m + idx) * m + col;
        y = logits[r * k + col] + bias[b];
      }
    }
    hi = fmaxf(hi, y);
    v[u] = y;
  }
  for (int offset = 16; offset; offset /= 2)
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, offset));
  float sum = 0.f;
#pragma unroll
  for (int u = 0; u < W; ++u) {
    v[u] = expf(v[u] - hi);
    sum += v[u];
  }
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_xor_sync(0xffffffff, sum, offset);
#pragma unroll
  for (int u = 0; u < W; ++u) {
    int col = lane + u * 32;
    if (col < k)
      logits[r * k + col] = __fdiv_rn(v[u], sum);
  }
}

inline Real affine(Net& t, Real x, int k, int d, const string& key, const string& bias) {
  Real y = t.linear(x, k, d, key), b = t.weights.f(bias, d);
  biasK<<<grid(y.size()), 256>>>(y.data(), b.data(), d, y.size());
  ck(cudaGetLastError());
  return y;
}
inline Real sigmoid(Real g) {
  sigmoidF32K<<<grid(g.size()), 256>>>(g.data(), g.size());
  ck(cudaGetLastError());
  return g;
}
inline void gatedResidual(Real x, Real y, Real g) {
  check(g.size() && x.size() == y.size() && x.size() % g.size() == 0, "gated residual");
  gatedResidualK<<<grid(x.size()), 256>>>(x.data(), y.data(), g.data(), g.size(), x.size());
  ck(cudaGetLastError());
}

// An atom block reuses these parameters for a batch. A token block can
// reuse one slice of a prefetched group of noise levels, and has no key modulation.
struct Modulation {
  Real scale, shift;
};
struct BlockCondition {
  Modulation query, key, transition;
  Real attentionGate, transitionGate;
};

using AtomCondition = BlockCondition;

struct Block {
  Net& t;
  bool local;
  bool wide = false;
  int m, samples, channels, c, h, d, q, k, steps;
  string key;
  Block(Net& net, bool atom, int rows, int batch, string prefix)
      : t(net), local(atom), m(rows), samples(batch), channels(atom ? 128 : 768), c(atom ? 128 : 384),
        h(atom ? 4 : 16), d(channels / h), q(atom ? 32 : m), k(atom ? 128 : m), steps((m + q - 1) / q),
        key(prefix) {}
  Real qkvgWeights() {
    check(!local && channels == 768 && h == 16 && samples == 5 && q == m && steps == 1,
          "wide token layout");
    const string joined = key + "packedQKVG";
    auto it = t.cache.find(joined);
    if (it != t.cache.end())
      return it->second;
    constexpr int size = 768 * 768;
    Real w(4 * size);
    int offset = 0;
    for (const char* name : {"qProjection", "kProjection", "vProjection", "gatingQuery"}) {
      auto src = t.weights.f(key + name, size);
      transposeK<<<grid(size), 256>>>(src.data(), w.data() + offset, 768, 768, false);
      ck(cudaGetLastError());
      offset += size;
    }
    t.cache.emplace(joined, w);
    return w;
  }
  Modulation modulation(Real s, const string& name) {
    auto b = norm(t.weights, s, c, key + name + "SingleCondLayerNormScale");
    auto g =
        affine(t, b, c, channels, key + name + "SingleCondScaleWeights", key + name + "SingleCondScaleBias");
    auto y = t.linear(b, c, channels, key + name + "SingleCondBias");
    return {sigmoid(g), y};
  }
  Real residualGate(Real s, const string& name) {
    return sigmoid(affine(t, s, c, channels, key + name + "AdaptiveZeroCondWeights",
                          key + name + "AdaptiveZeroCondBias"));
  }
  AtomCondition prepareAtom(Real s) {
    check(local && s.size() == size_t(m) * c, "fixed atom conditioning shape");
    return {modulation(s, "q"), modulation(s, "k"), modulation(s, "ffw"),
            residualGate(s, ""), residualGate(s, "ffw")};
  }
  Real adaptive(Real x, Real s, const string& name, const Modulation* cached) {
    const auto& u = cached ? *cached : modulation(s, name);
    size_t period = u.scale.size();
    check(period && u.shift.size() == period && period % channels == 0 && x.size() % period == 0,
          "adaptive norm");
    // Both block widths (128 and 768) use 32 lanes and four floats per lane.
    int rows = x.size() / channels;
    Real a(x.size());
    normK<float, 4, true><<<(rows + 3) / 4, 128>>>(
        x.data(), nullptr, nullptr, a.data(), rows, channels, 32, 1.e-5f,
        u.scale.data(), u.shift.data(), period / channels);
    ck(cudaGetLastError());
    return a;
  }
  Real attention(Real query, Real keys, Real values, Real gate, Real bias) {
    // Consecutive atom windows overlap by 96 rows. Store each head once
    // with 48 zeros on each side, then advance K and V by 32 rows per
    // query block. Three unused query blocks between heads maintain a
    // constant batch stride. Skip the last gap and avoid padding short jobs.
    bool reuse = local && steps >= 64;
    int gap = reuse ? (k - q) / q : 0, pitch = steps + gap;
    int z = samples * h * pitch - gap, kvStride = reuse ? q : k;
    size_t len = size_t(samples) * m * channels;
    check(bias.size() == size_t(steps) * q * k * h && query.size() == len * (wide ? 4 : 1),
          "attention shape");
    auto pack = [&](Real x, bool isQ) {
      int stride = isQ ? q : kvStride;
      Real out((size_t(z - 1) * stride + (isQ ? q : k)) * d);
      formatK<<<grid(out.size()), 256>>>(x.data(), out.data(), m, h, d, q, stride, pitch,
                                         isQ ? 0 : (k - q) / 2, isQ, float(1. / std::sqrt(double(d))),
                                         out.size());
      ck(cudaGetLastError());
      return out;
    };
    Real a, b, v;
    if (wide) {
      a = Real(len);
      b = Real(len);
      v = Real(len);
      gate = Real(len);
      auto qb = t.weights.f(key + "qBias", 768);
      wideQKVGK<<<grid(len), 256>>>(query.data(), qb.data(), a.data(), b.data(), v.data(), gate.data(),
                                    m, float(1. / std::sqrt(double(d))), len);
      ck(cudaGetLastError());
    } else {
      a = pack(query, true);
      b = pack(keys, false);
      v = pack(values, false);
    }
    Real scores(size_t(z) * q * k);
    const float one = 1, zero = 0;
    cb(cublasGemmStridedBatchedEx(t.h, CUBLAS_OP_T, CUBLAS_OP_N, k, q, d, &one, b.data(), CUDA_R_32F, d,
                                  kvStride * d, a.data(), CUDA_R_32F, d, q * d, &zero, scores.data(),
                                  CUDA_R_32F, k, q * k, z, CUBLAS_COMPUTE_32F_FAST_TF32,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    int gridRows = (z * q + 3) / 4;
    if (local)
      softmaxK<4><<<gridRows, 128>>>(scores.data(), bias.data(), m, h, q, k, pitch, local, z * q);
    else
      softmaxK<16><<<gridRows, 128>>>(scores.data(), bias.data(), m, h, q, k, steps, local, z * q);
    ck(cudaGetLastError());
    cb(cublasGemmStridedBatchedEx(t.h, CUBLAS_OP_N, CUBLAS_OP_N, d, q, k, &one, v.data(), CUDA_R_32F, d,
                                  kvStride * d, scores.data(), CUDA_R_32F, k, q * k, &zero, a.data(),
                                  CUDA_R_32F, d, q * d, z, CUBLAS_COMPUTE_32F_FAST_TF32,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    Real out(len);
    unpackK<<<grid(out.size()), 256>>>(a.data(), out.data(), gate.data(), m, h, d, q, pitch, out.size());
    ck(cudaGetLastError());
    return out;
  }

  void step(Real x, Real s, Real bias, const BlockCondition* cached = nullptr) {
    if (cached)
      check(local == bool(cached->key.scale.size()), "conditioning type");
    auto qn = adaptive(x, s, local ? "q" : "", cached ? &cached->query : nullptr);
    // The key normalization still reads the normalized query, separately for every draw.
    auto kn = local ? adaptive(qn, s, "k", cached ? &cached->key : nullptr) : qn;
    Real ctx;
    if (wide) {
      auto joined = t.project(qn, qkvgWeights(), channels);
      ctx = attention(joined, {}, {}, {}, bias);
    } else {
      auto u = affine(t, qn, channels, channels, key + "qProjection", key + "qBias");
      auto v = t.linear(kn, channels, channels, key + "kProjection");
      auto w = t.linear(kn, channels, channels, key + "vProjection");
      auto g = t.linear(qn, channels, channels, key + "gatingQuery");
      sigmoid(g);
      ctx = attention(u, v, w, g, bias);
    }
    auto o = t.linear(ctx, channels, channels, key + "Transition2");
    gatedResidual(x, o, cached ? cached->attentionGate : residualGate(s, ""));
    auto z = adaptive(x, s, "ffw", cached ? &cached->transition : nullptr);
    int d2 = channels * 2;
    auto weight = t.transposed(key + "ffwTransition1", channels, 2 * d2);
    Real l;
    if (wide) {
      auto joined = t.project(z, weight, channels);
      l = Real(z.size() * 2);
      wideGateK<<<grid(l.size()), 256>>>(joined.data(), l.data(), l.size());
    } else {
      l = t.project(z, weight.sub(0, channels * d2), channels);
      auto r = t.project(z, weight.sub(channels * d2, channels * d2), channels);
      gateK<<<grid(l.size()), 256>>>(l.data(), r.data(), l.size());
    }
    ck(cudaGetLastError());
    auto b = t.linear(l, d2, channels, key + "ffwTransition2");
    gatedResidual(x, b, cached ? cached->transitionGate : residualGate(s, "ffw"));
  }
};

inline Real atomBias(Net& t, Real p, const string& prefix, int block) {
  string tag = std::to_string(block);
  auto root = "exact." + string(prefix.find("encoder") != string::npos ? "encoder" : "decoder") + ".";
  auto y = norm(t.weights, p, 16, root + "scale." + tag);
  auto weight = t.weights.f(root + "projection." + tag, 64);
  Real wt(64);
  transposeK<<<1, 64>>>(weight.data(), wt.data(), 16, 4, false);
  ck(cudaGetLastError());
  auto b = t.project(y, wt, 16);
  return b;
}
inline Real tokenBias(Net& t, const Pointwise& z, int block) {
  auto p = "diffusion.transformer.superBlocks." + std::to_string(block / 4) + ".";
  auto w = t.transposed(p + "pairLogitsProjection", 128, 64);
  return z.project(t.h, w.sub((block % 4) * 16 * 128, 16 * 128));
}

} // namespace fp
} // namespace nucbf
