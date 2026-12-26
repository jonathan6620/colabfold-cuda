#pragma once
#include "nucleo_norm.cuh"
#include <math_constants.h>

namespace nucbf {

// For RNA-only released inputs, compact indices follow the featurizer's
// tokenAtomsToQueries map, with at most 24 atom slots per token.
__global__ void offsetK(const int* index, const float* pos, const int* uid, const int* key, const float* mask,
                        float* out, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= count)
    return;
  int i = j / 3 / 128, l = (i / 32) * 128 + (j / 3) % 128;
  int u = index[i], v = index[key[l]];
  out[j] = mask[l] && uid[u] == uid[v] ? pos[3 * u + j % 3] - pos[3 * v + j % 3] : 0.f;
}
__global__ void gatherPosK(const int* index, const float* pos, float* out, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    out[j] = pos[3 * index[j / 3] + j % 3];
}
__global__ void positionWeightK(const float* src, float* wt, int d) {
  int j = threadIdx.x;
  if (j < d * 3)
    wt[j] = src[(j % 3) * d + j / 3];
}
inline Real projectPos(Trunk& t, Real pos, Real w, int d) {
  check(pos.size() % 3 == 0 && w.size() == size_t(d) * 3 && d * 3 <= 512, "position layout");
  Real wt(d * 3), y((pos.size() / 3) * d);
  positionWeightK<<<1, 512>>>(w.data(), wt.data(), d);
  ck(cudaGetLastError());
  const float one = 1, zero = 0;
  cb(cublasGemmEx(t.h, CUBLAS_OP_T, CUBLAS_OP_N, d, pos.size() / 3, 3, &one, wt.data(), CUDA_R_32F, 3,
                  pos.data(), CUDA_R_32F, 3, &zero, y.data(), CUDA_R_32F, d, CUBLAS_COMPUTE_32F_FAST_TF32,
                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return y;
}
__global__ void featureInputK(const int* index, const int* elem, const int* names, const float* mask, B* x,
                              int count) {
  int u = blockIdx.x * 256 + threadIdx.x;
  if (u >= count)
    return;
  int row = index[u / 385], k = u % 385;
  if (!k)
    x[u] = B(mask[row]);
  else if (k < 129)
    x[u] = B(float(elem[row] == k - 1));
  else
    x[u] = B(float(names[row * 4 + (k - 129) / 64] == (k - 129) % 64));
}
__global__ void featureWeightsK(const float* we, const float* wn, const float* wm, B* w) {
  int u = blockIdx.x * 256 + threadIdx.x;
  if (u >= 128 * 385)
    return;
  int d = u / 385, k = u % 385;
  w[u] = B(!k ? wm[d] : k < 129 ? we[(k - 1) * 128 + d] : wn[(k - 129) * 128 + d]);
}
__global__ void atomicK(const int* indices, const float* mask, const float* charge, const float* wc, int a,
                        const float* p, const B* f, B* q, float* condition) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= a * 128)
    return;
  int src = indices[j / 128];
  B ch = B(float(B(asinhf(charge[src]))) * float(B(wc[j % 128])));
  q[j] = ch;
  condition[j] = (p[j] + float(ch) + float(f[j])) * mask[src];
}
__global__ void adalnK(float* data, const B* g, const B* b, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n)
    data[j] = __fadd_rn(__fmul_rn(data[j], float(logistic(g[j]))), float(b[j]));
}
__global__ void localPairK(const int* idx, const float* pos, const int* uid, const int* key,
                           const float* kmask, const float* w1, const float* w2, const B* row, const B* col,
                           float* out, int a) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= a * 128 * 16)
    return;
  const int h = j % 16, i = j / (128 * 16), l = (i / 32) * 128 + (j / 16) % 128;
  const int k = key[l], u = idx[i], v = idx[k];
  if (!kmask[l]) {
    out[j] = 0;
    return;
  }
  float p = 0;
  if (uid[u] == uid[v]) {
    float x = pos[3 * u] - pos[3 * v], y = pos[3 * u + 1] - pos[3 * v + 1],
          z = pos[3 * u + 2] - pos[3 * v + 2];
    float r = __fadd_rn(__fadd_rn(__fmul_rn(x, x), __fmul_rn(y, y)), __fmul_rn(z, z));
    float inv = 1.f / (1.f + r);
    p = out[j];
    p += float(B(float(B(inv)) * float(B(w1[h]))));
    p += float(B(w2[h]));
  }
  out[j] = p + float(row[i * 16 + h]) + float(col[k * 16 + h]);
}
__global__ void resK(float* dest, const B* term, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n)
    dest[j] += float(term[j]);
}
inline void residual(Real x, Tensor delta) {
  check(x.size() == delta.size(), "mixed residual shape");
  resK<<<grid(x.size()), 256>>>(x.data(), delta.data(), x.size());
  ck(cudaGetLastError());
}

// Per-query softmax over the 128-key window. The reference scales Q before
// promoting Q,K to float. Probabilities are rounded back to BF16 before V.
__global__ void localAttK(const B* q, const B* k, const B* v, const int* key, const float* valid,
                          const B* bias, B* result, int atoms) {
  int i = blockIdx.x / 4, h = blockIdx.x % 4;
  int l = threadIdx.x, id = (i / 32) * 128 + l;
  int j = key[id];
  float dot = 0;
#pragma unroll
  for (int d = 0; d < 32; ++d) {
    float a = float(B(float(q[i * 128 + h * 32 + d]) * 0.1767766952966369f));
    dot += a * float(k[j * 128 + h * 32 + d]);
  }
  dot = valid[id] ? dot + float(bias[(i * 128 + l) * 4 + h]) : -CUDART_INF_F;
  // 4 values per lane like PyTorch's warp softmax.
  __shared__ float scores[128];
  scores[l] = dot;
  __syncthreads();
  if (l >= 32)
    return;
  float local = -CUDART_INF_F;
#pragma unroll
  for (int t = 0; t < 4; ++t)
    local = fmaxf(local, scores[l + 32 * t]);
  for (int s = 16; s; s >>= 1)
    local = fmaxf(local, __shfl_xor_sync(0xffffffff, local, s));
  float sum = 0, w[4];
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    w[t] = __expf(scores[l + t * 32] - local);
    sum += w[t];
  }
  for (int s = 16; s; s >>= 1)
    sum += __shfl_xor_sync(0xffffffff, sum, s);
#pragma unroll
  for (int t = 0; t < 4; t++)
    scores[l + t * 32] = float(B(__fdividef(w[t], sum)));
  __syncwarp();
  float out = 0;
  for (int t = 0; t < 128; ++t)
    out += scores[t] * float(v[key[(i / 32) * 128 + t] * 128 + h * 32 + l]);
  result[i * 128 + h * 32 + l] = B(out);
}

__global__ void aggregateK(const B* src, const int* q, const float* mask, float* feat, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= n * 384)
    return;
  int i = j / 384, c = j % 384;
  float sum = 0;
  int count = 0;
  for (int l = i * 24; l < (i + 1) * 24; ++l) {
    if (mask[l] != 0) {
      sum += float(src[q[l] * 384 + c]);
      count++;
    }
  }
  // The release rounds the ordered sum before the division.
  B avg = B(float(B(sum)) / float(max(1, count)));
  feat[i * 447 + 63 + c] = float(avg);
}

struct Atoms {
  Trunk& t;
  Model& m;
  int a, dense, padded;
  const string F = "targetFeat.reference.", E = "targetFeat.encoder.";
  Indices index, key;
  Real valid;
  Atoms(Trunk& tr, int atoms) : t(tr), m(tr.model), a(atoms), dense(t.n * 24), padded(32 * ((a + 31) / 32)) {
    check(a > 0 && a <= dense, "atom dimensions");
    index = m.i("batch.tokenAtomsToQueries.indices", padded);
    key = m.i("batch.queriesToKeys.indices", padded * 4);
    valid = m.f("batch.queriesToKeys.mask", padded * 4);
  }
  Real condition() {
    auto pos = m.f("batch.refPos", dense * 3), mask = m.f("batch.refMask", dense);
    auto ch = m.f("batch.refCharge", dense);
    auto elem = m.i("batch.refElement", dense), names = m.i("batch.refAtomNameChars", dense * 4);
    auto wp = m.f(F + "embedRefPos", 384), we = m.f(F + "embedRefElement", 128 * 128);
    auto wn = m.f(F + "embedRefAtomName", 256 * 128), wm = m.f(F + "embedRefMask", 128);
    auto wc = m.f(F + "embedRefCharge", 128);
    Real c(a * 128), input(a * 3);
    gatherPosK<<<grid(input.size()), 256>>>(index.data(), pos.data(), input.data(), input.size());
    auto r = projectPos(t, input, wp, 128);
    Tensor f(a * 128), q(a * 128);
    // Keep the 385-wide release GEMM. The size of its inner reduction
    // and the location of the nonzeros can change the rounded output.
    Tensor x(a * 385), weight(128 * 385);
    featureInputK<<<grid(x.size()), 256>>>(index.data(), elem.data(), names.data(), mask.data(), x.data(),
                                           x.size());
    featureWeightsK<<<grid(weight.size()), 256>>>(we.data(), wn.data(), wm.data(), weight.data());
    ck(cudaGetLastError());
    const float one = 1.f, zero = 0.f;
    cb(cublasGemmEx(t.h, CUBLAS_OP_T, CUBLAS_OP_N, 128, a, 385, &one, weight.data(), CUDA_R_16BF, 385,
                    x.data(), CUDA_R_16BF, 385, &zero, f.data(), CUDA_R_16BF, 128, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    atomicK<<<grid(c.size()), 256>>>(index.data(), mask.data(), ch.data(), wc.data(), a, r.data(), f.data(),
                                     q.data(), c.data());
    ck(cudaGetLastError());
    return c;
  }
  Real localPair(Real c) {
    auto pos = m.f("batch.refPos", dense * 3);
    auto uid = m.i("batch.refSpaceUid", dense);
    auto w0 = m.f(E + "embedPairOffsets", 48), w1 = m.f(E + "embedPairDistances", 16);
    auto w2 = m.f(E + "embedPairOffsetsValid", 16);
    auto x = relu(convert<B>(c));
    auto row = t.linear(x, 128, 16, E + "singleToPairCondRow");
    auto col = t.linear(x, 128, 16, E + "singleToPairCondCol");
    Real offsets(size_t(a) * 128 * 3);
    offsetK<<<grid(offsets.size()), 256>>>(index.data(), pos.data(), uid.data(), key.data(), valid.data(),
                                           offsets.data(), offsets.size());
    auto pair = projectPos(t, offsets, w0, 16);
    localPairK<<<grid(pair.size()), 256>>>(index.data(), pos.data(), uid.data(), key.data(), valid.data(),
                                           w1.data(), w2.data(), row.data(), col.data(), pair.data(), a);
    ck(cudaGetLastError());
    auto b = convert<B>(pair);
    for (int j = 1; j <= 3; ++j)
      b = t.linear(relu(b), 16, 16, E + "pairMlp" + std::to_string(j));
    residual(pair, b);
    return pair;
  }
  Real adaptive(Real x, Real c, const string& prefix) {
    auto a0 = norm(m, x, 128), s = norm(m, c, 128, prefix + "SingleCondLayerNormScale");
    auto b = convert<B>(s);
    auto gate = affine(t, b, 128, 128, prefix + "SingleCondScaleWeights", prefix + "SingleCondScaleBias");
    auto bias = t.linear(b, 128, 128, prefix + "SingleCondBias");
    adalnK<<<grid(a0.size()), 256>>>(a0.data(), gate.data(), bias.data(), a0.size());
    ck(cudaGetLastError());
    return a0;
  }
  void run(Real input) {
    auto c = condition(), pair = localPair(c);
    auto cond = convert<B>(c);
    Real x(c.size());
    ck(cudaMemcpyAsync(x.data(), c.data(), x.size() * sizeof(float), cudaMemcpyDeviceToDevice));
    for (int b = 0; b < 3; ++b) {
      const string u = std::to_string(b), P = E + "blocks." + u + ".";
      auto qn = adaptive(x, c, P + "q");
      auto kn = adaptive(qn, c, P + "k");
      auto qb = convert<B>(qn), kb = convert<B>(kn);
      auto q = affine(t, qb, 128, 128, P + "qProjection", P + "qBias");
      auto k = t.linear(kb, 128, 128, P + "kProjection");
      auto v = t.linear(kb, 128, 128, P + "vProjection");
      auto g = t.linear(qb, 128, 128, P + "gatingQuery");
      sigmoid(g);
      auto pn = norm(m, pair, 16, E + "pairInputLayerNormScales." + u);
      auto bias = t.linear(convert<B>(pn), 16, 4, E + "pairLogitsProjections." + u);
      Tensor ctx(a * 128);
      localAttK<<<a * 4, 128>>>(q.data(), k.data(), v.data(), key.data(), valid.data(), bias.data(),
                                ctx.data(), a);
      ck(cudaGetLastError());
      auto o = t.linear(multiply(ctx, g), 128, 128, P + "Transition2");
      auto last = affine(t, cond, 128, 128, P + "AdaptiveZeroCondWeights", P + "AdaptiveZeroCondBias");
      multiply(o, sigmoid(last));
      residual(x, o);
      auto act = adaptive(x, c, P + "ffw");
      auto ff = t.linear(convert<B>(act), 128, 512, P + "ffwTransition1");
      auto sw = transition(ff, 256);
      auto pr = t.linear(sw, 256, 128, P + "ffwTransition2");
      auto gt = affine(t, cond, 128, 128, P + "ffwAdaptiveZeroCondWeights", P + "ffwAdaptiveZeroCondBias");
      residual(x, multiply(pr, sigmoid(gt)));
    }
    auto src = relu(t.linear(convert<B>(x), 128, 384, E + "projectAtomFeaturesForAggr"));
    auto inv = m.i("batch.queriesToTokenAtoms.indices", dense);
    auto mask = m.f("batch.queriesToTokenAtoms.mask", dense);
    aggregateK<<<grid(t.n * 384), 256>>>(src.data(), inv.data(), mask.data(), input.data(), t.n);
    ck(cudaGetLastError());
  }
};
} // namespace nucbf
