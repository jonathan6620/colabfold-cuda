#pragma once
#include "nucleo_norm.cuh"
#include "nucleo_cdist.cuh"

#include <cuda.h>
namespace nucbf {
inline void checkDriver(CUresult rc) {
  if (rc != CUDA_SUCCESS) {
    const char* msg = nullptr;
    cuGetErrorString(rc, &msg);
    throw std::runtime_error(msg ? msg : "normalization operator");
  }
}
struct NormKernel {
  CUmodule module;
  CUfunction fn;
  int shared;
  explicit NormKernel(int layout) : shared(layout == 0 ? 16896 : 33280) {
    string path = string(NORM_PATH) + "/norm" + std::to_string(layout) + ".cubin";
    checkDriver(cuModuleLoad(&module, path.c_str()));
    checkDriver(cuModuleGetFunction(&fn, module, "layer_norm_transpose_forward_kernel"));
  }
  void run(Tensor x, Real g, Real b, Tensor y, int m) {
    Real mean(m), inv(m);
    void* scratch = nullptr;
    void* args[] = {&x.ptr, &g.ptr, &b.ptr, &y.ptr, &mean.ptr, &inv.ptr, &m, &scratch};
    checkDriver(
        cuLaunchKernel(fn, (m + 63) / 64, 1, 1, 256, 1, 1, shared, CU_STREAM_PER_THREAD, args, nullptr));
  }
};

__global__ void templateK(const B* row, const B* col, const B* z, const float* dist, const float* bins,
                          const B* wd, const B* raw, B* pair, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= n * n * 128)
    return;
  int c = j % 128, ij = j / 128, bucket = int(bins[ij]);
  B t = B(float(row[ij / n * 128 + c]) + float(col[ij % n * 128 + c]));
  t = B(float(t) + float(z[j]));
  B b = bucket > 0 && bucket <= 39 ? wd[(bucket - 1) * 128 + c] : B(0.f);
  B d = B(float(raw[c]) * float(B(dist[ij])));
  pair[j] = B(float(B(float(t) + float(b))) + float(d));
}

inline Tensor templateInput(Trunk& t, Real input, Tensor z, int slot) {
  const string w = "trunk.rnaTemplate.";
  const string k = "batch.rnaTemplate." + std::to_string(slot) + ".";
  int n = t.n;
  Tensor x = t.restoreInput(input);
  Tensor row = t.linear(x, 449, 128, w + "sRow", true);
  Tensor col = t.linear(x, 449, 128, w + "sCol", true);
  auto coords = t.model.f(k + "coords", n * 3), mask = t.model.f(k + "mask", n);
  Real rows(n * 10), dist(n * n), bins(n * n);
  cublasMath_t original;
  cb(cublasGetMathMode(t.h, &original));
  cb(cublasSetMathMode(t.h, CUBLAS_TF32_TENSOR_OP_MATH));
  cb(nucleo::templateGeometry(t.h, cudaStreamPerThread, coords.data(), mask.data(), n, 39, rows.data(),
                              dist.data(), bins.data()));
  ck(cudaGetLastError());
  cb(cublasSetMathMode(t.h, original));
  Tensor wd = convert<B>(t.model.f(w + "linearD", 39 * 128));
  Tensor raw = convert<B>(t.model.f(w + "linearDRaw", 128));
  Tensor y(z.size());
  templateK<<<grid(y.size()), 256>>>(row.data(), col.data(), z.data(), dist.data(), bins.data(), wd.data(),
                                     raw.data(), y.data(), n);
  ck(cudaGetLastError());
  return y;
}

inline Tensor mulNorm(Trunk& t, Tensor x, const string& p, bool transpose) {
  int rows = t.n * t.n;
  auto w = t.model.f(p + "Scale", 128), b = t.model.f(p + "Offset", 128);
  Tensor y(x.size());
  static NormKernel normal(0), other(3);
  (transpose ? other : normal).run(x, w, b, y, rows);
  ck(cudaGetLastError());
  return y;
}

__global__ void gateK(const float* g, const float* val, B* dest, int rows, int d, bool transposed,
                      bool invert) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= rows * d)
    return;
  float factor = __fdividef(1.f, 1.f + __expf(-g[j]));
  // The converted projection and gate interleave A and B channel by channel.
  int c = j % d;
  dest[transposed ? (((c % 2) ^ int(invert)) * (d / 2) + c / 2) * rows + (j / d) : j] = B(factor * val[j]);
}
inline Real accum(Trunk& t, Tensor x, const string& name, int d) {
  auto w = t.model.f(name, 128 * d);
  Tensor wt(w.size());
  weightK<<<grid(w.size()), 256>>>(w.data(), wt.data(), 128, d, 128);
  ck(cudaGetLastError());
  Real y(size_t(t.n) * t.n * d);
  const float one = 1, zero = 0;
  cb(cublasGemmEx(t.h, CUBLAS_OP_T, CUBLAS_OP_N, d, t.n * t.n, 128, &one, wt.data(), CUDA_R_16BF, 128,
                  x.data(), CUDA_R_16BF, 128, &zero, y.data(), CUDA_R_32F, d, CUBLAS_COMPUTE_32F,
                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  return y;
}
inline Tensor gated(Trunk& t, Tensor x, Tensor y, const string& p, bool first, bool invert = false) {
  int d = first ? 256 : 128;
  Real g = accum(t, x, p + (first ? "gate" : "gatingLinear"), d);
  Real v = accum(t, y, p + (first ? "projection" : "outputProjection"), d);
  Tensor out(g.size());
  gateK<<<grid(out.size()), 256>>>(g.data(), v.data(), out.data(), t.n * t.n, d, first, invert);
  ck(cudaGetLastError());
  return out;
}
inline void triangle(Trunk& t, Tensor z, const string& prefix, bool out) {
  const string p = prefix + (out ? ".triangleMultiplicationOutgoing." : ".triangleMultiplicationIncoming.");
  int n = t.n;
  int stride = n * n;
  check(z.size() == size_t(stride) * 128, "triangle width");
  Tensor x = mulNorm(t, z, p + "leftNormInput", false);
  // The incoming weights in the converted checkpoint store B before A.
  Tensor ab = gated(t, x, x, p, true, !out);
  Tensor mid(z.size());
  const float one = 1.f, zero = 0.f;
  // Row-major A @ B.T or A.T @ B. The two contiguous halves contain A, B.
  cb(cublasGemmStridedBatchedEx(t.h, out ? CUBLAS_OP_T : CUBLAS_OP_N, out ? CUBLAS_OP_N : CUBLAS_OP_T, n, n,
                                n, &one, ab.data() + z.size(), CUDA_R_16BF, n, stride, ab.data(), CUDA_R_16BF,
                                n, stride, &zero, mid.data(), CUDA_R_16BF, n, stride, 128, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  Tensor y = mulNorm(t, mid, p + "centerNorm", true);
  auto delta = gated(t, x, y, p, false);
  add(z, delta);
}
} // namespace nucbf
