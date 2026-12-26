#pragma once
#include "nucleo_stack.cuh"
#include <cublasLt.h>
namespace nucbf {

struct Sample {
  int rows;
  Indices codes;
  Real deletion;
};

__global__ void msaInputK(const int* ids, const float* del, const B* weights, B* dst, int count) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count)
    return;
  int j = i / 64, c = i % 64;
  int code = ids[j];
  float d = del[j];
  float x = code >= 0 && code < 32 ? float(weights[code * 64 + c]) : 0.f;
  float a = float(B(atanf(d / 3.f) * 0.6366197723675814f));
  x += float(B(fminf(1.f, fmaxf(0.f, d)))) * float(weights[32 * 64 + c]);
  x += a * float(weights[33 * 64 + c]);
  dst[i] = B(x);
}
__global__ void combineMsaK(B* dst, const B* src, int count, int rowSize) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    dst[j] = B(float(dst[j]) + float(src[j % rowSize]));
}
inline Tensor initialMsa(Trunk& t, Real input, const Sample& sample) {
  check(sample.rows > 0 && sample.rows <= 5120 && sample.codes.size() == size_t(sample.rows) * t.n &&
            sample.deletion.size() == sample.codes.size(),
        "invalid MSA dimensions");
  Tensor m(sample.codes.size() * 64);
  auto w = convert<B>(t.model.f(t.E + "msaActivations", 34 * 64));
  msaInputK<<<grid(m.size()), 256>>>(sample.codes.data(), sample.deletion.data(), w.data(), m.data(),
                                     m.size());
  ck(cudaGetLastError());
  auto s = t.linear(t.restoreInput(input), 449, 64, t.E + "extraMsaTargetFeat", true);
  combineMsaK<<<grid(m.size()), 256>>>(m.data(), s.data(), m.size(), s.size());
  ck(cudaGetLastError());
  return m;
}

__global__ void outerOrderK(const B* in, B* dst, int count, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= count)
    return;
  const int d = j % 32, c = (j / 32) % 32, k = (j / 1024) % n, i = (j / 1024) / n;
  dst[j] = in[((i * 32 + c) * n + k) * 32 + d];
}

// Match the release's bias epilogue. A separate FP32 bias addition
// changes the reduction and BF16 rounding on some MSA shapes.
inline Tensor withBias(Trunk& t, Tensor x, const string& p) {
  const int k = 1024, d = 128, m = x.size() / k;
  auto src = t.model.f(p + "outputW", k * d);
  auto b = convert<B>(t.model.f(p + "outputB", d));
  Tensor w(k * d), out(size_t(m) * d);
  weightK<<<grid(w.size()), 256>>>(src.data(), w.data(), k, d, k);
  ck(cudaGetLastError());
  cublasLtHandle_t h;
  cublasLtMatmulDesc_t desc;
  cublasLtMatmulPreference_t pref;
  cublasLtMatrixLayout_t a, input, y;
  cb(cublasLtCreate(&h));
  cb(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t op = CUBLAS_OP_T;
  cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
  B* bias = b.data();
  cb(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
  cb(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
  cb(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  cb(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, d, k));
  cb(cublasLtMatrixLayoutCreate(&input, CUDA_R_16BF, k, m, k));
  cb(cublasLtMatrixLayoutCreate(&y, CUDA_R_16BF, d, m, d));
  cb(cublasLtMatmulPreferenceCreate(&pref));
  size_t bytes = 1024 * 1024;
  Array<unsigned char> space(bytes);
  cb(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes,
                                          sizeof(bytes)));
  cublasLtMatmulHeuristicResult_t choice{};
  int count = 0;
  cb(cublasLtMatmulAlgoGetHeuristic(h, desc, a, input, y, y, pref, 1, &choice, &count));
  check(count == 1, "no BF16 projection");
  const float one = 1, zero = 0;
  cb(cublasLtMatmul(h, desc, &one, w.data(), a, x.data(), input, &zero, out.data(), y, out.data(), y,
                    &choice.algo, space.data(), bytes, cudaStreamPerThread));
  cb(cublasLtMatmulPreferenceDestroy(pref));
  cb(cublasLtMatrixLayoutDestroy(a));
  cb(cublasLtMatrixLayoutDestroy(input));
  cb(cublasLtMatrixLayoutDestroy(y));
  cb(cublasLtMatmulDescDestroy(desc));
  cb(cublasLtDestroy(h));
  return out;
}

inline void outerMean(Trunk& t, Tensor m, Tensor z, const string& key) {
  const string p = key + ".outerProductMean.";
  const int n = t.n, s = m.size() / (64 * n);
  auto ln = norm(t.model, m, 64, p + "layerNormInputScale", p + "layerNormInputOffset");
  auto left = t.linear(ln, 64, 32, p + "leftProjection"), right = t.linear(ln, 64, 32, p + "rightProjection");
  ln = {};
  Tensor delta(z.size());
  const float one = 1.f, zero = 0.f;
  const float denom = float(B(float(B(float(s))) + 1e-3f));
  for (int i = 0; i < n; i += 64) {
    int k = std::min(64, n - i);
    Tensor product(size_t(k) * n * 1024), ordered(product.size());
    cb(cublasGemmEx(t.h, CUBLAS_OP_N, CUBLAS_OP_T, n * 32, k * 32, s, &one, right.data(), CUDA_R_16BF, n * 32,
                    left.data() + i * 32, CUDA_R_16BF, n * 32, &zero, product.data(), CUDA_R_16BF, n * 32,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    outerOrderK<<<grid(product.size()), 256>>>(product.data(), ordered.data(), product.size(), n);
    ck(cudaGetLastError());
    auto proj = withBias(t, ordered, p);
    divide(proj, denom);
    ck(cudaMemcpyAsync(delta.data() + size_t(i) * n * 128, proj.data(), proj.size() * sizeof(B),
                       cudaMemcpyDeviceToDevice));
  }
  add(z, delta);
}

// The softmax is over the second token axis. PyTorch uses a spatial
// reduction for [token,token,head] and promotes the scores to float.
__global__ void msaSoftmaxK(const B* logits, B* w, int n) {
  int h = blockIdx.x % 8, i = blockIdx.x / 8, j = threadIdx.x;
  __shared__ float scratch[128];
  float hi = -CUDART_INF_F;
  for (int k = j; k < n; k += 128)
    hi = fmaxf(hi, float(logits[(i * n + k) * 8 + h]));
  scratch[j] = hi;
  __syncthreads();
  for (int s = 64; s; s >>= 1) {
    if (j < s)
      scratch[j] = fmaxf(scratch[j], scratch[j + s]);
    __syncthreads();
  }
  hi = scratch[0];
  __syncthreads();
  float sum = 0.f;
  for (int k = j; k < n; k += 128)
    sum += expf(float(logits[(i * n + k) * 8 + h]) - hi);
  scratch[j] = sum;
  __syncthreads();
  for (int s = 64; s; s >>= 1) {
    if (j < s)
      scratch[j] += scratch[j + s];
    __syncthreads();
  }
  sum = scratch[0];
  for (int k = j; k < n; k += 128)
    w[(h * n + i) * n + k] = B(expf(float(logits[(i * n + k) * 8 + h]) - hi) / sum);
}
__global__ void packVKernel(const B* v, B* out, int s, int n, bool pack) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= s * n * 64)
    return;
  const int b = j / 64 / n, i = (j / 64) % n, h = (j / 8) % 8, d = j % 8;
  int offset = ((h * n + i) * s + b) * 8 + d;
  if (pack)
    out[offset] = v[j];
  else
    out[j] = v[offset];
}
inline Tensor weighted(Trunk& t, Tensor x, Tensor w, const string& p) {
  const int n = t.n, s = x.size() / (64 * n);
  auto ln = norm(t.model, x, 64, p + "actNormScale", p + "actNormOffset");
  auto v = t.linear(ln, 64, 64, p + "vProjection");
  auto g = sigmoid(t.linear(ln, 64, 64, p + "gatingQuery"));
  ln = {};
  Tensor vp(v.size());
  packVKernel<<<grid(v.size()), 256>>>(v.data(), vp.data(), s, n, true);
  ck(cudaGetLastError());
  const float one = 1, zero = 0;
  cb(cublasGemmStridedBatchedEx(t.h, CUBLAS_OP_N, CUBLAS_OP_N, s * 8, n, n, &one, vp.data(), CUDA_R_16BF,
                                s * 8, s * 8 * n, w.data(), CUDA_R_16BF, n, n * n, &zero, v.data(),
                                CUDA_R_16BF, s * 8, s * 8 * n, 8, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  packVKernel<<<grid(v.size()), 256>>>(v.data(), vp.data(), s, n, false);
  ck(cudaGetLastError());
  return t.linear(multiply(vp, g), 64, 64, p + "outputProjection");
}
inline void msaRows(Trunk& t, Tensor m, Tensor z, const string& key) {
  int n = t.n, rows = m.size() / (n * 64);
  const string p = key + ".msaAttention1.";
  auto normz = norm(t.model, z, 128, p + "pairNormScale", p + "pairNormOffset");
  auto b = t.linear(normz, 128, 8, p + "pairLogits");
  Tensor w(b.size());
  msaSoftmaxK<<<n * 8, 128>>>(b.data(), w.data(), n);
  ck(cudaGetLastError());
  for (int i = 0; i < rows; i += 2048) {
    int count = std::min(rows - i, 2048);
    auto slice = m.sub(size_t(i) * n * 64, size_t(count) * n * 64);
    auto update = weighted(t, slice, w, p);
    add(slice, update);
    add(slice, feedForward(t, slice, key + ".msaTransition.", 64));
  }
}
inline Tensor runMsa(Trunk& t, Real input, Tensor z, const Sample& sample) {
  auto m = initialMsa(t, input, sample);
  for (int j = 0; j < 4; ++j) {
    const string p = "trunk.msaBlocks." + std::to_string(j);
    outerMean(t, m, z, p);
    if (j != 3)
      msaRows(t, m, z, p);
    z = pairBlock(t, z, p);
  }
  return z;
}
} // namespace nucbf
