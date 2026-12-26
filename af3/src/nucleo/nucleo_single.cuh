#pragma once
#include "nucleo_msa.cuh"
namespace nucbf {

template <class T> __global__ void splitHeadsK(const B* input, T* output, int n, float scale) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= n * 384)
    return;
  int h = (j / 24) % 16, d = j % 24, i = j / 384;
  output[(h * n + i) * 24 + d] = T(float(B(float(input[j]) * scale)));
}
template <class T> inline Array<T> splitHeads(Tensor input, int n, float scale = 1.f) {
  Array<T> output(input.size());
  splitHeadsK<<<grid(input.size()), 256>>>(input.data(), output.data(), n, scale);
  ck(cudaGetLastError());
  return output;
}
__global__ void mergeHeadsK(const B* input, B* output, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= n * 384)
    return;
  int h = (j / 24) % 16, d = j % 24, i = j / 384;
  output[j] = input[(h * n + i) * 24 + d];
}
__global__ void probsK(const float* logits, const B* bias, B* w, int n) {
  int i = blockIdx.x, h = i / n, j = threadIdx.x;
  float p[16];
  float hi = -CUDART_INF_F;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    int c = k * 32 + j;
    p[k] = c < n ? logits[i * n + c] + float(bias[((i % n) * n + c) * 16 + h]) : -CUDART_INF_F;
    hi = fmaxf(hi, p[k]);
  }
  for (int s = 16; s; s >>= 1)
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, s));
  float total = 0.f;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    p[k] = expf(p[k] - hi);
    total += p[k];
  }
  for (int s = 16; s; s >>= 1)
    total += __shfl_xor_sync(0xffffffff, total, s);
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    int c = k * 32 + j;
    if (c < n)
      w[i * n + c] = B(__fdiv_rn(p[k], total));
  }
}
inline Tensor attentionOne(Trunk& t, Tensor s, Tensor z, const string& p) {
  int n = t.n;
  const string a = p + ".singleAttention.", b = p + ".singlePairLogits";
  auto x = norm(t.model, s, 384, a + "layerNormScale", a + "layerNormOffset");
  auto y = norm(t.model, z, 128, b + "NormScale", b + "NormOffset");
  auto bias = t.linear(y, 128, 16, b + "Projection");
  auto qb = affine(t, x, 384, 384, a + "qProjection", a + "qBias");
  auto q = splitHeads<float>(qb, n, 0.2041241452319315f);
  auto k = splitHeads<float>(t.linear(x, 384, 384, a + "kProjection"), n);
  auto v = splitHeads<B>(t.linear(x, 384, 384, a + "vProjection"), n);
  auto g = sigmoid(t.linear(x, 384, 384, a + "gatingQuery"));
  Real logits(bias.size());
  Tensor w(bias.size()), out(v.size()), merged(v.size());
  const float one = 1.f, zero = 0.f;
  cb(cublasGemmStridedBatchedEx(t.h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, 24, &one, k.data(), CUDA_R_32F, 24,
                                n * 24, q.data(), CUDA_R_32F, 24, n * 24, &zero, logits.data(), CUDA_R_32F, n,
                                n * n, 16, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  probsK<<<n * 16, 32>>>(logits.data(), bias.data(), w.data(), n);
  ck(cudaGetLastError());
  cb(cublasGemmStridedBatchedEx(t.h, CUBLAS_OP_N, CUBLAS_OP_N, 24, n, n, &one, v.data(), CUDA_R_16BF, 24,
                                n * 24, w.data(), CUDA_R_16BF, n, n * n, &zero, out.data(), CUDA_R_16BF, 24,
                                n * 24, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  mergeHeadsK<<<grid(out.size()), 256>>>(out.data(), merged.data(), n);
  ck(cudaGetLastError());
  multiply(merged, g);
  return t.linear(merged, 384, 384, a + "outputProjection");
}

inline Tensor singleTransition(Trunk& t, Tensor s, const string& p) {
  // Two distinct 1536-wide GEMMs, as in the original implementation. A
  // fused 3072-wide launch can use a different accumulation order.
  auto n = norm(t.model, s, 384, p + "inputLayerNormScale", p + "inputLayerNormOffset");
  auto src = t.model.f(p + "transition1", size_t(384) * 3072);
  Tensor w(src.size());
  weightK<<<grid(src.size()), 256>>>(src.data(), w.data(), 384, 3072, 384);
  ck(cudaGetLastError());
  Tensor wide(t.n * 3072);
  const float one = 1, zero = 0;
  for (int j = 0; j < 2; ++j) {
    cb(cublasGemmEx(t.h, CUBLAS_OP_T, CUBLAS_OP_N, 1536, t.n, 384, &one, w.data() + size_t(j) * 1536 * 384,
                    CUDA_R_16BF, 384, n.data(), CUDA_R_16BF, 384, &zero, wide.data() + j * 1536, CUDA_R_16BF,
                    3072, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
  auto act = transition(wide, 1536);
  auto ff = t.linear(act, 1536, 384, p + "transition2");
  return ff;
}

inline void pairformer(Trunk& t, Trunk::State& state, int block) {
  auto p = "trunk.pairformerBlocks." + std::to_string(block);
  auto& s = state.s;
  state.z = pairBlock(t, state.z, p);
  auto ctx = attentionOne(t, s, state.z, p);
  add(s, ctx);
  auto ff = singleTransition(t, s, p + ".singleTransition.");
  add(s, ff);
}

inline Trunk::State recycle(Trunk& t, const Trunk::State& init, const Trunk::State& prev) {
  const string z = t.E + "prevEmbedding", s = t.E + "prevSingleEmbedding";
  Tensor dz, ds;
  if (prev.z.size()) {
    auto p = norm(t.model, prev.z, 128, z + "NormScale", z + "NormOffset");
    dz = t.linear(p, 128, 128, z);
    ds = t.linear(norm(t.model, prev.s, 384, s + "NormScale", s + "NormOffset"), 384, 384, s);
  } else {
    dz = t.firstRecycle(t.n * t.n, 128, "prevEmbedding");
    ds = t.firstRecycle(t.n, 384, "prevSingleEmbedding");
  }
  add(dz, init.z);
  add(ds, init.s);
  return {ds, dz};
}

inline void pass(Trunk& t, Trunk::State& state, const Trunk::State& init, Real input, const Sample& sample) {
  state = recycle(t, init, state);
  templates(t, input, state.z);
  state.z = runMsa(t, input, state.z, sample);
  for (int j = 0; j < 48; ++j) {
    pairformer(t, state, j);
  }
}
} // namespace nucbf
