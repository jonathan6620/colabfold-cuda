// The 48-wide, single-row diffusion attention on 20-SM Ada.
// nvcc -O2 -std=c++17 -arch=sm_89 --default-stream per-thread --use_fast_math
//   af3/test_split_attention.cu -lcublas -lcublasLt -ldl -o test-split
#include "src/flash.cuh"
#include <algorithm>
#include <random>

template<class T> static T* upload(const std::vector<T>& host) {
  T* p;
  CK(cudaMalloc(&p, host.size() * sizeof(T)));
  CK(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

int main() {
  constexpr int N = 192, H = 16, D = 48, W = D * H, sets = 8;
  if (ccOf() != 89) { fprintf(stderr, "test-split needs Ada\n"); return 77; }
  std::mt19937 gen(7471);
  auto randomHalf = [&](size_t count) {
    std::vector<half> x(count);
    for (auto& i : x) i = __float2half(std::uniform_real_distribution<float>(-2, 2)(gen));
    return upload(x);
  };
  half* q = randomHalf(sets * N * 4 * W);
  half* b = randomHalf(sets * N * N * H);
  std::vector<float> mask(N * N, 1.f), bias(W);
  for (int i = 5; i < N * N; i += 11) mask[i] = 0;
  for (auto& i : bias) i = std::uniform_real_distribution<float>(-1, 1)(gen);
  float *m = upload(mask), *qb = upload(bias);
  half* out;
  CK(cudaMalloc(&out, N * W * sizeof(half)));
  cudaEvent_t start, stop;
  CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
  const float scale = 1.f / sqrtf(float(D));
  // Exercise both launchers directly. A different kernel for another head width,
  // or another number of samples, does not use this split.
  for (int n = 1; n <= N; ++n) {
    const int stride = (n + 7) / 8 * 8;
    for (int mode = 0; mode < 8; ++mode) {
      auto call = [&](bool one, int j) {
        const half *qkvg = q + j * N * 4 * W, *pair = b + j * N * N * H;
        const float *mk = mode & 2 ? m : nullptr, *add = mode & 1 ? qb : nullptr;
        const bool tr = (mode & 4) != 0;
        if (one) flashSplitHalfAt<D, 4, true>(qkvg, pair, stride, mk, out, n, H, n / 2, 1, tr, scale, add);
        else flashSplitHalfAt<D, 4>(qkvg, pair, stride, mk, out, n, H, n / 2, 1, tr, scale, add);
      };
      std::vector<half> ref(n * W), got(n * W);
      for (int arm = 0; arm < 2; ++arm) {
        CK(cudaMemsetAsync(out, arm ? 0xff : 0, n * W * sizeof(half), STREAM));
        call(arm != 0, (n + mode) % sets);
        CK(cudaStreamSynchronize(STREAM));
        CK(cudaMemcpy(arm ? got.data() : ref.data(), out, n * W * sizeof(half), cudaMemcpyDeviceToHost));
      }
      if (memcmp(ref.data(), got.data(), n * W * sizeof(half))) {
        fprintf(stderr, "split attention differs at n=%d mode=%d\n", n, mode);
        return 1;
      }
      if (mode != 1 || (n % 32 && n != 59 && n != 129 && n != 165)) continue;
      std::vector<float> us[2];
      for (int r = 0; r < 10; ++r) for (int k = 0; k < 2; ++k) {
        int arm = (k + r) % 2;
        call(arm, 0);
        CK(cudaEventRecord(start, STREAM));
        for (int j = 0; j < 128; ++j) call(arm, j % sets);
        CK(cudaEventRecord(stop, STREAM));
        CK(cudaEventSynchronize(stop));
        float ms;
        CK(cudaEventElapsedTime(&ms, start, stop));
        us[arm].push_back(ms * 1000 / 128);
      }
      for (auto& a : us) std::sort(a.begin(), a.end());
      printf("%d tokens, two stages %.2f us, one %.2f us\n", n, (us[0][4] + us[0][5]) * .5, (us[1][4] + us[1][5]) * .5);
    }
  }
  int oldBlocks, newBlocks;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&oldBlocks, flashSplitHalf<D, 4, false>, 128, 8 * fsStage<D>()));
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&newBlocks, flashSplitHalf<D, 4, false, true>, 128, 4 * fsStage<D, true>()));
  printf("%d exact comparisons, %d -> %d resident blocks per SM\n", N * 8, oldBlocks, newBlocks);
  CK(cudaEventDestroy(start)); CK(cudaEventDestroy(stop));
  CK(cudaFree(out)); CK(cudaFree(q)); CK(cudaFree(b)); CK(cudaFree(qb)); CK(cudaFree(m));
  return 0;
}
