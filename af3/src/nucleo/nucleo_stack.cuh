#pragma once
#include "nucleo_pair.cuh"
#include "run_fmha.h"
namespace nucbf {

__global__ void permuteQKVK(const B* x, B* y, int n, int count, bool pack) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= count)
    return;
  const int c = j % 32, h = (j / 32) % 4, s = (j / 128) % n, b = (j / 128) / n;
  const int l = ((b * 4 + h) * n + s) * 32 + c;
  if (pack)
    y[l] = x[j];
  else
    y[j] = x[l];
}
inline Tensor permuteQKV(Tensor x, int n, bool pack = true) {
  Tensor y(x.size());
  permuteQKVK<<<grid(x.size()), 256>>>(x.data(), y.data(), n, x.size(), pack);
  ck(cudaGetLastError());
  return y;
}
__global__ void attnBiasK(const B* x, float* y, int elements) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < elements)
    y[(j % 4) * (elements / 4) + j / 4] = float(x[j]);
}
__global__ void swapPairK(const B* x, B* y, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= n * n * 128)
    return;
  y[((j / 128) % n * n + (j / 128) / n) * 128 + j % 128] = x[j];
}
inline Tensor swapPair(Tensor x, int n) {
  check(x.size() == size_t(n) * n * 128, "pair transpose");
  Tensor y(x.size());
  swapPairK<<<grid(y.size()), 256>>>(x.data(), y.data(), n);
  ck(cudaGetLastError());
  return y;
}
inline Tensor triAttention(Trunk& t, Tensor x, const string& p) {
  const int n = t.n;
  auto input = norm(t.model, x, 128, p + "actNormScale", p + "actNormOffset");
  auto bias = t.linear(input, 128, 4, p + "pairBiasProjection");
  Real packed(bias.size());
  attnBiasK<<<grid(bias.size()), 256>>>(bias.data(), packed.data(), bias.size());
  ck(cudaGetLastError());
  // All tokens in this RNA path are present. There is no padded sequence.
  Array<bool> mask(n * n);
  ck(cudaMemsetAsync(mask.data(), 1, mask.size() * sizeof(bool)));
  Tensor context(input.size());
  for (int i = 0; i < n; i += 64) {
    const int groups = std::min(64, n - i);
    auto part = input.sub(size_t(i) * n * 128, size_t(groups) * n * 128);
    auto q0 = t.linear(part, 128, 128, p + "qProjection", false, true);
    auto g = t.linear(part, 128, 128, p + "gatingQuery", false, true);
    auto q = permuteQKV(q0, n);
    auto k = permuteQKV(t.linear(part, 128, 128, p + "kProjection", false, true), n);
    auto v = permuteQKV(t.linear(part, 128, 128, p + "vProjection"), n);
    Tensor out(q.size());
    Real lse(size_t(groups) * 4 * (n + 128)), mx(lse.size());
    cudnn_fmha::run_fmha<B>(q.data(), k.data(), v.data(), out.data(), mask.data(), packed.data(), lse.data(),
                            mx.data(), 1, groups, 4, n, n, 32, 0.1767766952966369f, false,
                            cudaStreamPerThread);
    ck(cudaGetLastError());
    auto y = multiply(permuteQKV(out, n, false), sigmoid(g));
    auto projected = t.linear(y, 128, 128, p + "outputProjection");
    ck(cudaMemcpyAsync(context.data() + size_t(i) * n * 128, projected.data(), projected.size() * sizeof(B),
                       cudaMemcpyDeviceToDevice));
  }
  return context;
}

inline Tensor feedForward(Trunk& t, Tensor z, const string& p, int d, int factor = 4) {
  auto x = norm(t.model, z, d, p + "inputLayerNormScale", p + "inputLayerNormOffset");
  int wide = d * factor;
  Tensor output(z.size());
  int count = z.size() / d;
  int chunks = count < 3200 ? 1 : std::max(8, (count + 1999999) / 2000000);
  int per = (count + chunks - 1) / chunks;
  for (int r = 0; r < count; r += per) {
    int rows = std::min(count - r, per);
    auto h = t.linear(x.sub(size_t(r) * d, size_t(rows) * d), d, 2 * wide, p + "transition1");
    auto y = t.linear(transition(h, wide), wide, d, p + "transition2");
    ck(cudaMemcpyAsync(output.data() + size_t(r) * d, y.data(), y.size() * sizeof(B),
                       cudaMemcpyDeviceToDevice));
  }
  return output;
}

inline Tensor pairBlock(Trunk& t, Tensor z, const string& p) {
  triangle(t, z, p, true);
  triangle(t, z, p, false);
  auto start = triAttention(t, z, p + ".pairAttention1.");
  add(z, start);
  z = swapPair(z, t.n);
  auto end = triAttention(t, z, p + ".pairAttention2.");
  add(z, end);
  z = swapPair(z, t.n);
  auto ff = feedForward(t, z, p + ".pairTransition.", 128);
  add(z, ff);
  return z;
}

__global__ void divideK(B* values, int count, float divisor) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < count)
    values[i] = B(float(values[i]) / divisor);
}
inline void divide(Tensor x, float by) {
  check(by > 0, "invalid divisor");
  divideK<<<grid(x.size()), 256>>>(x.data(), x.size(), by);
  ck(cudaGetLastError());
}
inline void templates(Trunk& t, Real input, Tensor z) {
  int slots = 0;
  while (t.model.has("batch.rnaTemplate." + std::to_string(slots) + ".coords"))
    ++slots;
  // The standard post-CASP export has no RNA template stack.
  if (!slots && !t.model.has("trunk.rnaTemplate.sRow")) return;
  check(slots > 0 && slots <= 8, "expected RNA template slots");
  const string p = "trunk.rnaTemplate.";
  Tensor sum(z.size());
  ck(cudaMemsetAsync(sum.data(), 0, sum.size() * sizeof(B)));
  for (int i = 0; i < slots; ++i) {
    auto pair = templateInput(t, input, z, i);
    for (int j = 0; j < 2; ++j)
      pair = pairBlock(t, pair, p + "blocks." + std::to_string(j));
    auto ln = norm(t.model, pair, 128, p + "outputLayerNormScale", p + "outputLayerNormOffset");
    add(sum, ln);
  }
  divide(sum, float(slots));
  auto delta = t.linear(sum, 128, 128, p + "outputLinear");
  add(z, delta);
}
} // namespace nucbf
