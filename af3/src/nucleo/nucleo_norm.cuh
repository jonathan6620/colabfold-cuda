#pragma once
#include "nucleo_bf.cuh"

namespace nucbf {
// The release normalizer uses 16-byte vectors and a Welford reduction across
// a power of two subwarp. The order matters, including for the 16-channel bias.
template <class T, int V = 16 / sizeof(T), bool Adaptive = false>
__global__ void normK(const T* x, const float* gain, const float* offset, T* dest, int rows, int width,
                      int lanes, float eps, const float* scale = nullptr, const float* shift = nullptr,
                      int periodRows = 0) {
  int row = (blockIdx.x * 128 + threadIdx.x) / lanes, lane = threadIdx.x % lanes;
  float mean = 0, sum = 0, count = 0;
  if (row < rows)
    for (int j = lane * V; j < width; j += lanes * V) {
#pragma unroll
      for (int v = 0; v < V; ++v) {
        float a = float(x[row * width + j + v]), delta = a - mean;
        count += 1;
        mean += __fdividef(delta, count);
        sum += delta * (a - mean);
      }
    }
  for (int mask = lanes / 2; mask; mask >>= 1) {
    float r = __shfl_xor_sync(0xffffffff, mean, mask);
    float s = __shfl_xor_sync(0xffffffff, sum, mask);
    float c = __shfl_xor_sync(0xffffffff, count, mask);
    if (c > 0) {
      float delta = r - mean, prop = __fdividef(c, count + c);
      mean += delta * prop;
      sum += s + delta * delta * count * prop;
      count += c;
    }
  }
  if (row >= rows)
    return;
  float inv = rsqrtf(fmaxf(__fdividef(sum, count), 0.f) + eps);
  int base = 0;
  if constexpr (Adaptive)
    base = (row % periodRows) * width;
  for (int j = lane * V; j < width; j += lanes * V) {
#pragma unroll
    for (int v = 0; v < V; ++v) {
      int col = j + v, p = row * width + col;
      float val = (float(x[p]) - mean) * inv;
      if (gain) {
        // Only the fused layer norm extension is compiled with FTZ.
        float w = float(T(gain[col])), b = offset ? float(T(offset[col])) : 0.f;
        asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(val) : "f"(val), "f"(w), "f"(b));
      }
      if constexpr (Adaptive) {
        // Preserve the two FP32 roundings of the separate modulation kernel.
        val = __fadd_rn(__fmul_rn(val, scale[base + col]), shift[base + col]);
      }
      dest[p] = T(val);
    }
  }
}
template <class T>
inline Array<T> norm(Model& model, Array<T> x, int width, const string& gain = "", const string& offset = "",
                     float eps = 1e-5f) {
  check(width > 0 && ((width * sizeof(T)) % 16 == 0 || width == 833) && x.size() % width == 0, "norm width");
  int rows = x.size() / width, lanes = 1;
  while (lanes < 32 && lanes * 16 < width * int(sizeof(T)))
    lanes *= 2;
  Real g, b;
  if (!gain.empty())
    g = model.f(gain, width);
  if (!offset.empty())
    b = model.f(offset, width);
  Array<T> dst(x.size());
  if (width == 833)
    normK<T, 1><<<(rows + 3) / 4, 128>>>(x.data(), g.data(), b.data(), dst.data(), rows, width, 32, eps);
  else
    normK<<<(rows * lanes + 127) / 128, 128>>>(x.data(), g.data(), b.data(), dst.data(), rows, width, lanes,
                                               eps);
  ck(cudaGetLastError());
  return dst;
}

__global__ void plusBiasK(const float* accum, const float* bias, B* dest, int n, int d) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n)
    dest[j] = B(accum[j] + float(B(bias[j % d])));
}
inline Tensor affine(Trunk& t, Tensor in, int k, int d, const string& key, const string& bias) {
  check(in.size() % k == 0, "affine width");
  const int m = in.size() / k;
  auto src = t.model.f(key, k * d), offset = t.model.f(bias, d);
  Tensor w(k * d), dst(size_t(m) * d);
  weightK<<<grid(src.size()), 256>>>(src.data(), w.data(), k, d, k);
  ck(cudaGetLastError());
  Real accum(dst.size());
  float one = 1, zero = 0;
  cb(cublasGemmEx(t.h, CUBLAS_OP_T, CUBLAS_OP_N, d, m, k, &one, w.data(), CUDA_R_16BF, k, in.data(),
                  CUDA_R_16BF, k, &zero, accum.data(), CUDA_R_32F, d, CUBLAS_COMPUTE_32F,
                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  plusBiasK<<<grid(dst.size()), 256>>>(accum.data(), offset.data(), dst.data(), dst.size(), d);
  ck(cudaGetLastError());
  return dst;
}
template <class T> __global__ void reluK(T* dst, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n)
    dst[j] = T(fmaxf(float(dst[j]), 0.f));
}
template <class T> inline Array<T> relu(Array<T> x) {
  reluK<<<grid(x.size()), 256>>>(x.data(), x.size());
  ck(cudaGetLastError());
  return x;
}
__device__ inline B logistic(B b) {
  return B(1.f / (1.f + expf(-float(b))));
}
__global__ void sigmoidK(B* x, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n)
    x[j] = logistic(x[j]);
}
inline Tensor sigmoid(Tensor x) {
  sigmoidK<<<grid(x.size()), 256>>>(x.data(), x.size());
  ck(cudaGetLastError());
  return x;
}
__global__ void mulK(B* x, const B* y, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n)
    x[j] = B(float(x[j]) * float(y[j]));
}
inline Tensor multiply(Tensor dst, Tensor y) {
  check(dst.size() == y.size(), "multiply width");
  mulK<<<grid(dst.size()), 256>>>(dst.data(), y.data(), dst.size());
  ck(cudaGetLastError());
  return dst;
}

__global__ void transitionK(const B* src, B* activated, int n, int d) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < n) {
    int k = (j / d) * 2 * d + j % d;
    B u = src[k], v = src[k + d];
    B f = B(float(u) / (1.f + expf(-float(u))));
    activated[j] = B(float(f) * float(v));
  }
}
inline Tensor transition(Tensor x, int d) {
  check(x.size() % (2 * d) == 0, "transition width");
  Tensor y(x.size() / 2);
  transitionK<<<grid(y.size()), 256>>>(x.data(), y.data(), y.size(), d);
  ck(cudaGetLastError());
  return y;
}
} // namespace nucbf
