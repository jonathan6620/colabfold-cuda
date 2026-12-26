// BF16 Nucleo trunk arithmetic. Plain CUDA / cuBLAS, no framework headers.
// The input provider supplies converted, row-major float weights and int32 indices.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nucbf {
using B = __nv_bfloat16;
using std::string;

inline void check(bool ok, const string& context) {
  if (!ok)
    throw std::runtime_error(context);
}
inline void ck(cudaError_t s) {
  if (s != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(s));
}
inline void cb(cublasStatus_t s) {
  if (s != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS status " + std::to_string(int(s)));
}
inline int grid(size_t n) {
  return int((n + 255) / 256);
}

template <typename T> struct Array {
  std::shared_ptr<T> store;
  T* ptr = nullptr;
  size_t n = 0;
  Array() = default;
  explicit Array(size_t count) : n(count) {
    check(n > 0 && n <= (1ull << 30), "bad allocation size");
    ck(cudaMallocAsync(&ptr, sizeof(T) * n, cudaStreamPerThread));
    store = std::shared_ptr<T>(ptr, [](T* p) { cudaFreeAsync(p, cudaStreamPerThread); });
  }
  Array(T* p, size_t count) : ptr(p), n(count) { check(ptr && n, "empty view"); }
  T* data() const { return ptr; }
  size_t size() const { return n; }
  Array sub(size_t start, size_t count) const {
    check(start <= n && count <= n - start, "invalid subview");
    Array out(ptr + start, count);
    out.store = store;
    return out;
  }
};
using Tensor = Array<B>;
using Real = Array<float>;
using Indices = Array<int>;

struct Model {
  virtual Real f(const string& name, size_t n) = 0;
  virtual Indices i(const string& name, size_t n) = 0;
  virtual bool has(const string& name) = 0;
  virtual ~Model() = default;
};

template <class A, class D> __global__ void convertK(const A* x, D* y, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n)
    y[j] = D(float(x[j]));
}
template <class D, class A> Array<D> convert(Array<A> x) {
  Array<D> y(x.size());
  convertK<<<grid(x.size()), 256>>>(x.data(), y.data(), x.size());
  ck(cudaGetLastError());
  return y;
}
__global__ void addK(B* dst, const B* src, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n)
    dst[j] = B(float(dst[j]) + float(src[j]));
}
inline void add(Tensor dst, Tensor src) {
  check(dst.size() == src.size(), "residual shape");
  addK<<<grid(dst.size()), 256>>>(dst.data(), src.data(), dst.size());
  ck(cudaGetLastError());
}
__device__ inline int layout(int c) {
  if (c >= 63)
    return c - 63;
  if (c == 62)
    return 448;
  int j = c % 31;
  int rest = j <= 20 ? j : j == 21 ? 31 : j <= 25 ? j - 1 : j <= 29 ? j : 25;
  return 384 + 32 * (c / 31) + rest;
}
// Restore the released linear's row order. The unused DNA channels are zero.
__global__ void restoreK(const float* src, B* dst, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n * 447)
    dst[(j / 447) * 449 + layout(j % 447)] = B(src[j]);
}
// Convert [in,out] to the released [out,in] layout.
__global__ void weightK(const float* src, B* dst, int in, int out, int full) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < in * out)
    dst[(j % out) * full + (full == in ? j / out : layout(j / out))] = B(src[j]);
}
__global__ void outerK(const B* left, const B* right, const B* pos, const float* bond, const B* ww,
                       const int* res, const int* tok, const int* chain, const int* entity, const int* sym,
                       B* dst, int n) {
  int u = blockIdx.x * 256 + threadIdx.x;
  if (u >= n * n * 128)
    return;
  const int c = u % 128, i = u / 128 / n, j = (u / 128) % n;
  const bool a = chain[i] == chain[j], e = entity[i] == entity[j];
  const int b0 = a ? min(64, max(0, res[i] - res[j] + 32)) : 65;
  const int b1 = 66 + (a && res[i] == res[j] ? min(64, max(0, tok[i] - tok[j] + 32)) : 65);
  const int b3 = 133 + (e ? min(4, max(0, sym[i] - sym[j] + 2)) : 5);
  const B rpe = B(float(pos[b0 * 128 + c]) + float(pos[b1 * 128 + c]) +
                  (e ? float(pos[132 * 128 + c]) : 0.f) + float(pos[b3 * 128 + c]));
  B value = B(float(left[i * 128 + c]) + float(right[j * 128 + c]));
  value = B(float(value) + float(rpe));
  if (bond)
    value = B(float(value) + float(B(float(B(bond[u / 128])) * float(ww[c]))));
  dst[u] = value;
}
__global__ void fillRowsK(const float* offset, B* out, int n, int d) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n)
    out[j] = B(offset[j % d]);
}

struct Trunk {
  Model& model;
  cublasHandle_t h;
  int n;
  const string E = "trunk.embedder.";
  explicit Trunk(Model& m, cublasHandle_t handle, int tokens) : model(m), h(handle), n(tokens) {
    check(n >= 1 && n <= 512, "token count outside validated footprint");
  }
  Tensor linear(Tensor x, int k, int d, const string& name, bool restore = false, bool outMajor = false) {
    const int in = restore ? 447 : k;
    check(x.size() % k == 0 && (!restore || k == 449), "linear input " + name);
    const int m = int(x.size() / k);
    Real src = model.f(name, size_t(in) * d);
    Tensor w(size_t(d) * k), y(size_t(m) * d);
    if (restore)
      ck(cudaMemsetAsync(w.data(), 0, w.size() * sizeof(B)));
    if (outMajor) {
      check(!restore, "mixed projection layout");
      convertK<<<grid(src.size()), 256>>>(src.data(), w.data(), src.size());
    } else
      weightK<<<grid(src.size()), 256>>>(src.data(), w.data(), in, d, k);
    ck(cudaGetLastError());
    const float one = 1, zero = 0;
    cb(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, d, m, k, &one, w.data(), CUDA_R_16BF, k, x.data(),
                    CUDA_R_16BF, k, &zero, y.data(), CUDA_R_16BF, d, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return y;
  }
  Tensor firstRecycle(int rows, int d, const string& name) {
    // LN(zeros) == offset. Use the original GEMM shape even for pass zero.
    Real beta = model.f(E + name + "NormOffset", d);
    Tensor b(size_t(rows) * d);
    fillRowsK<<<grid(b.size()), 256>>>(beta.data(), b.data(), b.size(), d);
    ck(cudaGetLastError());
    return linear(b, d, d, E + name);
  }
  Tensor restoreInput(Real input) {
    check(input.size() == size_t(n) * 447, "RNA input shape");
    Tensor x(size_t(n) * 449);
    ck(cudaMemsetAsync(x.data(), 0, x.size() * sizeof(B)));
    restoreK<<<grid(input.size()), 256>>>(input.data(), x.data(), n);
    ck(cudaGetLastError());
    return x;
  }
  struct State {
    Tensor s, z;
  };
  State initial(Real input) {
    Tensor x = restoreInput(input);
    Tensor s = linear(x, 449, 384, E + "singleActivations", true);
    Tensor left = linear(s, 384, 128, E + "leftSingle");
    Tensor right = linear(s, 384, 128, E + "rightSingle");
    Tensor pos = convert<B>(model.f(E + "positionActivations", 139 * 128));
    Tensor w = convert<B>(model.f(E + "bondEmbedding", 128));
    Real bonds;
    if (model.has("batch.bondMatrix"))
      bonds = model.f("batch.bondMatrix", n * n);
    auto ids = [&](const string& k) { return model.i("batch.features." + k, n); };
    auto res = ids("residueIndex"), tok = ids("tokenIndex"), chain = ids("asymId"), entity = ids("entityId"),
         sym = ids("symId");
    Tensor z(size_t(n) * n * 128);
    outerK<<<grid(z.size()), 256>>>(left.data(), right.data(), pos.data(), bonds.data(), w.data(), res.data(),
                                    tok.data(), chain.data(), entity.data(), sym.data(), z.data(), n);
    ck(cudaGetLastError());
    return {s, z};
  }
};
} // namespace nucbf
