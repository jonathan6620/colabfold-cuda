#pragma once
#include "nucleo_bf.cuh"

namespace nucbf {
namespace fp {

// The release uses a pointwise convolution on NCHW input. Its matrix layout and
// split-K reductions change with spatial size. These choices reproduce the
// observed orders on SM 8.9 (cuBLAS 12.9.2 vs. cuDNN 9.10.2 with TF32 enabled).
// They are empirical, not portable guarantees. Retest on other library versions.
__global__ void channelFirstK(const float* x, float* out, int rows, int channels) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < rows * channels)
    out[(j % channels) * rows + j / channels] = x[j];
}

// A one-position convolution uses GEMV, with 16 partial sums of 8 products.
__global__ void singlePositionK(const float* x, const float* w, float* out) {
  int h = threadIdx.x;
  float partial[16] = {};
  for (int k = 0; k < 128; ++k)
    partial[k / 8] = __fmaf_rn(x[k], w[h * 128 + k], partial[k / 8]);
  for (int m = 8; m; m /= 2)
    for (int i = 0; i < m; ++i)
      partial[i] += partial[i + m];
  out[h] = partial[0];
}

struct Pointwise {
  int rows;
  Real x;
  bool nchw, transpose;

  // Prepare once for all 24 blocks. The short, vector-aligned convolution
  // without split-K is reproduced by padding the GEMM to a full tile grid.
  explicit Pointwise(Real z, int n) : rows(n * n), x(z) {
    check(n >= 1 && n <= 512 && z.size() == size_t(rows) * 128, "pointwise input");
    bool pad = rows % 4 == 0 && rows % 64 != 0 && rows >= 3 * 64 && rows < 7 * 64;
    nchw = !pad && rows < 8192 && rows % 64 >= 32;
    transpose = rows >= 83 * 1024 && rows % 64 < 32;
    if (pad) {
      x = Real(1024 * 128);
      ck(cudaMemcpyAsync(x.data(), z.data(), z.size() * sizeof(float), cudaMemcpyDeviceToDevice,
                         cudaStreamPerThread));
      ck(cudaMemsetAsync(x.data() + z.size(), 0, (x.size() - z.size()) * sizeof(float), cudaStreamPerThread));
    } else if (nchw) {
      x = Real(z.size());
      channelFirstK<<<grid(x.size()), 256>>>(z.data(), x.data(), rows, 128);
      ck(cudaGetLastError());
    }
  }

  Real project(cublasHandle_t h, Real w) const {
    check(w.size() == 16 * 128, "pointwise weights");
    Real out(rows * 16);
    if (rows == 1) {
      singlePositionK<<<1, 16>>>(x.data(), w.data(), out.data());
      ck(cudaGetLastError());
      return out;
    }
    const float one = 1, zero = 0;
    int m = int(x.size() / 128);
    Real y = (transpose || m != rows) ? Real(m * 16) : out;
    cb(cublasGemmEx(h, nchw ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N, transpose ? 16 : m, transpose ? m : 16,
                    128, &one, transpose ? w.data() : x.data(), CUDA_R_32F, nchw ? m : 128,
                    transpose ? x.data() : w.data(), CUDA_R_32F, 128, &zero, y.data(), CUDA_R_32F,
                    transpose ? 16 : m, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    if (transpose) {
      channelFirstK<<<grid(y.size()), 256>>>(y.data(), out.data(), rows, 16);
      ck(cudaGetLastError());
    } else if (m != rows) {
      ck(cudaMemcpy2DAsync(out.data(), rows * sizeof(float), y.data(), m * sizeof(float),
                           rows * sizeof(float), 16, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    }
    return out;
  }
};

} // namespace fp
} // namespace nucbf
