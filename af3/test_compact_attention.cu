// Byte-compare the packed and original 48-wide grid attention, including
// padding, last tiles, large single inputs and layouts for five samples.
// Compile as for test_split_attention.cu.
#include "src/flash.cuh"
#include <random>

int main() {
  if (!flashAda20()) { fprintf(stderr, "test-compact needs 20-SM Ada\n"); return 77; }
  constexpr int N = 384, H = 16, W = 48 * H;
  std::mt19937 gen(2951);
  auto allocate = [&](size_t count) {
    std::vector<half> values(count);
    for (auto& v : values) v = __float2half(std::uniform_real_distribution<float>(-2, 2)(gen));
    half* p;
    CK(cudaMalloc(&p, count * sizeof(half)));
    CK(cudaMemcpy(p, values.data(), count * sizeof(half), cudaMemcpyHostToDevice));
    return p;
  };
  half *q = allocate(5 * N * 4 * W), *b = allocate(N * N * H), *out = allocate(5 * N * W);
  std::vector<float> bias(W);
  for (auto& v : bias) v = std::uniform_real_distribution<float>(-1, 1)(gen);
  float* qb;
  CK(cudaMalloc(&qb, W * sizeof(float)));
  CK(cudaMemcpy(qb, bias.data(), W * sizeof(float), cudaMemcpyHostToDevice));
  int tests = 0;
  const float scale = 1.f / sqrtf(48.f);
  for (int samples : {1, 5}) for (int n = samples == 1 ? 193 : 32; n <= N; ++n) {
    size_t count = (size_t)n * samples * W, bytes = count * sizeof(half);
    int stride = (n + 7) / 8 * 8;
    std::vector<half> ref(count), got(count);
    for (int mode = 0; mode < 2; ++mode) {
      const float* add = mode ? qb : nullptr;
      CK(cudaMemsetAsync(out, 0, bytes, STREAM));
      flashGridHalfRun<48, 4, 48>(q, b, stride, nullptr, out, n, H, 0, samples, false, scale, add);
      CK(cudaStreamSynchronize(STREAM));
      CK(cudaMemcpy(ref.data(), out, bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemsetAsync(out, 0xff, bytes, STREAM));
      flashGridHalfLaunch<48>(q, b, stride, nullptr, out, n, H, 0, samples, false, scale, add);
      CK(cudaStreamSynchronize(STREAM));
      CK(cudaMemcpy(got.data(), out, bytes, cudaMemcpyDeviceToHost));
      if (memcmp(ref.data(), got.data(), bytes)) {
        fprintf(stderr, "compact attention differs at n=%d, samples=%d, bias=%d\n", n, samples, mode);
        return 1;
      }
      ++tests;
    }
  }
  int oldBlocks, newBlocks;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&oldBlocks,
      flashGridHalf<48, 4, false, 48>, 128, 2 * faStage<48, 4, 48>()));
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&newBlocks,
      flashGridHalf<48, 4, false, 48, false, 3, false, true>, 128, 2 * COMPACT48_STAGE));
  printf("%d exact comparisons, %d -> %d resident blocks per SM\n", tests, oldBlocks, newBlocks);
  CK(cudaFree(q)); CK(cudaFree(b)); CK(cudaFree(out)); CK(cudaFree(qb));
  return 0;
}
