// Exercise conditioning and wide TF32 projections without supplying RNA or a checkpoint.
#include "src/nucleo/nucleo_atom.cuh"
#include "src/nucleo/nucleo_step.cuh"
#include <cstdio>
#include <tuple>

using namespace nucbf;
namespace {
__global__ void fill(float* x, int count, unsigned seed, float offset, float scale) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= count)
    return;
  unsigned bits = j + seed * 0x9e3779b9u;
  bits = (bits ^ (bits >> 16)) * 0x7feb352du;
  bits = (bits ^ (bits >> 15)) * 0x846ca68bu;
  bits ^= bits >> 16;
  x[j] = offset + (float(bits >> 8) / 8388608.f - 1.f) * scale;
}

Real make(size_t count, unsigned seed, float offset = 0.f, float scale = 1.f) {
  Real x(count);
  fill<<<grid(count), 256>>>(x.data(), count, seed, offset, scale);
  ck(cudaGetLastError());
  return x;
}

struct Fixture : Model {
  std::map<string, Real> data;
  Real f(const string& key, size_t count) override {
    if (!data.count(key)) {
      bool norm = key.find("NormScale") != string::npos;
      data[key] = make(count, data.size()+73, norm ? 1.f : 0.f, 0.04f);
    }
    check(data[key].size() == count, "inconsistent weights");
    return data[key];
  }
  Indices i(const string& k, size_t count) override {
    check(k == "batch.tokenAtomsToQueries.indices", "unexpected indices");
    return Indices(count);
  }
  bool has(const string&) override { return false; }
};

__global__ void mismatch(const float* a, const float* b, int count, int stride, int* result) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && (!isfinite(a[i]) || __float_as_uint(a[i]) != __float_as_uint(b[i % stride])))
    atomicExch(result, 1);
}

void same(Real a, Real b, const string& where) {
  check(a.size() % b.size() == 0, "incompatible check size");
  Indices bad(1);
  ck(cudaMemsetAsync(bad.data(), 0, sizeof(int)));
  mismatch<<<grid(a.size()), 256>>>(a.data(), b.data(), a.size(), b.size(), bad.data());
  ck(cudaGetLastError());
  int flag = 0;
  ck(cudaMemcpy(&flag, bad.data(), sizeof(flag), cudaMemcpyDeviceToHost));
  check(!flag, where);
}

// A complete window uses five different positive levels. Compare the selected
// slice to one actual, unmodified five-copy projection at each step.
int checkWindows(cublasHandle_t h) {
  Fixture weights;
  fp::Net t{weights, h, 0, {}};
  const float values[] = {128.f, 16.f, 4.25f, 0.25f, 0.01f};
  Real levels(5);
  ck(cudaMemcpy(levels.data(), values, sizeof(values), cudaMemcpyHostToDevice));
  int count = 0;
  for (int n = 321; n <= 512; ++n) {
    t.n = n;
    fp::Embed embed(t, weights, weights, n);
    fp::Step step(t, embed, 5);
    auto base = make(n * 384, 301 + n);
    step.prefetch(t.single(base, levels));
    auto bias = make(size_t(n) * n * 16, n);
    for (int j = 0; j < 5; ++j) {
      auto single = t.single(base, make(5, 0, values[j], 0.f));
      const string label = std::to_string(n) + "/" + std::to_string(j);
      auto repeated = step.selectLevel(j);
      same(single, repeated, "single embedding " + label);
      const int i = (n * 5 + j) % 24;
      fp::Block b(t, false, n, 5, step.tokenKey(i));
      auto x = make(5 * n * 768, 1 + n + j), y = make(x.size(), 1 + n + j);
      auto prepared = step.window.slice(i, n);
      b.step(x, single.sub(0, size_t(n)*384), bias);
      b.wide = true;
      b.step(y, repeated.sub(0, size_t(n)*384), bias, &prepared);
      same(x, y, "token block " + label);
      ++count;
    }
  }
  bool rejected = false;
  try {
    fp::Block b(t, false, 400, 4, "bad");
    b.qkvgWeights();
  } catch (const std::runtime_error& e) {
    rejected = string(e.what()).find("wide token layout") != string::npos;
  }
  check(rejected, "unvalidated batch accepted");
  printf("Short batch rejected\n");
  return count;
}
} // namespace

int main() try {
  cublasHandle_t h = nullptr;
  cb(cublasCreate(&h));
  cb(cublasSetStream(h, cudaStreamPerThread));
  const int windows = checkWindows(h);
  printf("Wide window matches %d\n", windows);
  check(windows == 960, "incomplete token coverage");
  cb(cublasDestroy(h));
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr,"test failed: %s\n",e.what());
  return 1;
}
