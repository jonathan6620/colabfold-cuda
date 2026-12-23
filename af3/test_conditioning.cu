// Verify the accumulation order assumed by CondTile, without a checkpoint.
// Compile as for test_split_attention.cu. Exercise both output widths, the bias
// row, the short-input zero extension and all enabled token counts.
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CHECK(call) do { int error = int(call); if (error) { \
  fprintf(stderr, "%s failed on line %d (%d)\n", #call, __LINE__, error); exit(1); \
} } while (0)

constexpr int K = 392, Pad = 416, Rows = 4 * 160, Width = 24 * 4 * 768;

__global__ void fill(half* x, int count, unsigned seed, bool bias) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    unsigned r = i + seed;
    r ^= r >> 16; r *= 0x7feb352d; r ^= r >> 15; r *= 0x846ca68b; r ^= r >> 16;
    float v = (int(r & 0xffffff) - 8388608) * 0x1.p-24f;
    if (bias && i % K >= 384) v = (i % K == 384) ? 1.f : 0.f;
    x[i] = __float2half(v);
  }
}

__global__ void compare(const half* a, const half* b, int count, int* different) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    if (__half_as_ushort(a[i]) != __half_as_ushort(b[i])) { atomicExch(different, 1); return; }
  }
}

int main() {
  cudaDeviceProp dev{};
  CHECK(cudaGetDeviceProperties(&dev, 0));
  cublasHandle_t h;
  CHECK(cublasCreate(&h));
  int version;
  CHECK(cublasGetVersion(h, &version));
  if (dev.major != 8 || dev.minor != 9 || dev.multiProcessorCount != 20 || version != 120902) {
    fprintf(stderr, "test-conditioning needs 20-SM Ada with cuBLAS 120902\n");
    CHECK(cublasDestroy(h));
    return 77;
  }
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CHECK(cublasSetStream(h, stream));
  void* workspace;
  CHECK(cudaMalloc(&workspace, 64 << 20));
  CHECK(cublasSetWorkspace(h, workspace, 64 << 20));
  half *input, *padded, *weight, *ref, *got;
  int* different;
  CHECK(cudaMalloc(&different, sizeof(int)));
  CHECK(cudaMalloc(&input, Rows * K * sizeof(half)));
  CHECK(cudaMalloc(&padded, Rows * Pad * sizeof(half)));
  CHECK(cudaMalloc(&weight, Pad * Width * sizeof(half)));
  CHECK(cudaMalloc(&ref, Rows * Width * sizeof(half)));
  CHECK(cudaMalloc(&got, Rows * Width * sizeof(half)));
  CHECK(cudaMemsetAsync(padded, 0, Rows * Pad * sizeof(half), stream));
  int checks = 0;
  for (int cols : {Width, Width / 2}) for (int trial = 0; trial < 4; ++trial) {
    fill<<<256, 256, 0, stream>>>(weight, K * cols, 2371 + trial, false);
    fill<<<256, 256, 0, stream>>>(input, Rows * K, 991 + trial, true);
    CHECK(cudaGetLastError());
    CHECK(cudaMemsetAsync(weight + K * cols, 0, (Pad - K) * cols * sizeof(half), stream));
    CHECK(cudaMemcpy2DAsync(padded, Pad * sizeof(half), input, K * sizeof(half), K * sizeof(half),
                            Rows, cudaMemcpyDeviceToDevice, stream));
    auto project = [&](half* x, int rows, int k, half* y) {
      const float one = 1.f, zero = 0.f;
      CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, k, &one,
                         weight, CUDA_R_16F, cols, x, CUDA_R_16F, k, &zero, y, CUDA_R_16F, cols,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    for (int n = 32; n <= 160; ++n) {
      for (int i = 0; i < 4; ++i) project(input + i * n * K, n, K, ref + i * n * cols);
      project(n <= 64 ? padded : input, 4 * n, n <= 64 ? Pad : K, got);
      CHECK(cudaMemsetAsync(different, 0, sizeof(int), stream));
      compare<<<256, 256, 0, stream>>>(ref, got, 4 * n * cols, different);
      CHECK(cudaGetLastError());
      int bad;
      CHECK(cudaMemcpyAsync(&bad, different, sizeof(int), cudaMemcpyDeviceToHost, stream));
      CHECK(cudaStreamSynchronize(stream));
      if (bad) { fprintf(stderr, "conditioning differs at n=%d cols=%d trial=%d\n", n, cols, trial); return 1; }
      ++checks;
    }
  }
  printf("%d exact comparisons of four conditioning steps\n", checks);
  CHECK(cublasDestroy(h));
  CHECK(cudaFree(workspace)); CHECK(cudaFree(different));
  for (auto p : {input, padded, weight, ref, got}) CHECK(cudaFree(p));
  CHECK(cudaStreamDestroy(stream));
  return 0;
}
