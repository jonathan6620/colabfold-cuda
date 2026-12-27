#ifdef NUCLEO_BF16
#include "nucleo_precision.cuh"
#include "nucleo_atom.cuh"
#include "nucleo_single.cuh"
#include "nucleo_step.cuh"

namespace nucleo_precision {
using namespace nucbf;
struct Native : Model {
  Source api;
  explicit Native(Source input) : api(input) {}
  Real f(const string& k, size_t n) override {
    auto p = static_cast<const float*>(api.get(k.c_str(), n, false));
    check(p != nullptr, "incompatible RNA input " + k);
    return Real(const_cast<float*>(p), n);
  }
  Indices i(const string& k, size_t n) override {
    auto p = static_cast<const int*>(api.get(k.c_str(), n, true));
    check(p != nullptr, "incompatible integer input " + k);
    return Indices(const_cast<int*>(p), n);
  }
  bool has(const string& k) override { return api.has(k.c_str()); }
};
struct Handle {
  cublasHandle_t h = nullptr;
  Handle() {
    cb(cublasCreate(&h));
    cb(cublasSetStream(h, cudaStreamPerThread));
  }
  ~Handle() { cublasDestroy(h); }
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
};
struct Run {
  Native model;
  Handle context;
  Trunk trunk;
  Real target;
  Trunk::State init, state;
  int step = 0;
  Run(Source input, int n, int atoms, float* targetFeat)
      : model(input), trunk(model, context.h, n), target(targetFeat, size_t(n) * 447) {
    Atoms(trunk, atoms).run(target);
    init = trunk.initial(target);
  }
};
Run* start(Source input, int n, int atoms, float* target) try {
  int dev = 0, major = 0, minor = 0;
  ck(cudaGetDevice(&dev));
  ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  ck(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  // The compiled normalization kernels and device must agree. Older
  // manual builds used only the SM 8.9 backend.
#ifndef NUCLEO_BF16_CC
#define NUCLEO_BF16_CC 89
#endif
  static_assert(NUCLEO_BF16_CC == 89 || NUCLEO_BF16_CC == 120, "unsupported Nucleo BF16 target");
  check(major * 10 + minor == NUCLEO_BF16_CC,
        "Nucleo BF16 normalization target differs from the current GPU");
  return new Run(input, n, atoms, target);
} catch (const std::exception& e) {
  fail(e);
}
void update(Run* r, int index, int rows, const int* codes, const float* del, float* single, float* pair) try {
  check(r && index == r->step + 1 && codes && del && single && pair, "recycle state");
  size_t count = size_t(r->trunk.n) * rows;
  Sample sample{rows, Indices(const_cast<int*>(codes), count), Real(const_cast<float*>(del), count)};
  pass(r->trunk, r->state, r->init, r->target, sample);
  auto cast = [](Tensor x, float* out) {
    convertK<<<grid(x.size()), 256>>>(x.data(), out, x.size());
    ck(cudaGetLastError());
  };
  cast(r->state.s, single);
  cast(r->state.z, pair);
  r->step = index;
} catch (const std::exception& e) {
  fail(e);
}
void finish(Run* r) {
  delete r;
}

// Dense model buffers have 24 atom slots per residue. Noise and the ordered
// reductions in the release use only occupied slots, in compact atom order.
__global__ void readCoordinatesK(const float* src, const int* slots, float* compact, int count, int dense,
                                 int total) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= total)
    return;
  int i = j / 3;
  compact[j] = src[(i / count * dense + slots[i % count]) * 3 + j % 3];
}
__global__ void writeCoordinatesK(const float* compact, const int* slots, float* dst, int count, int dense,
                                  int total) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= total)
    return;
  int i = j / 3;
  dst[(i / count * dense + slots[i % count]) * 3 + j % 3] = compact[j];
}
__global__ void noiseLevelK(const float* level, float* levels, int ns) {
  if (threadIdx.x < ns)
    levels[threadIdx.x] = level[0];
}
__global__ void restoreRealK(const float* src, float* dst, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    dst[(j / 447) * 449 + layout(j % 447)] = src[j];
}
bool validMode(const char* mode) {
  return mode && (string(mode) == "window" || string(mode) == "wide");
}
struct Diffusion {
  Native model;
  Handle context;
  fp::Net net;
  fp::Embed embed;
  fp::Step step;
  int n, atoms, ns;
  Real base, condition, output, noisy, levels;
  bool wantWindow, wantWide;
  Real scheduled;
  size_t cursor = 0;
  void setLevels(const float* values, size_t count) {
    if (!wantWindow)
      return;
    constexpr size_t width = fp::TokenWindow::width;
    size_t freeBytes = 0, totalBytes = 0;
    ck(cudaMemGetInfo(&freeBytes, &totalBytes));
    // 24 blocks x six float projections x five steps, plus single().
    const size_t need = width * n * (24 * 6 * 768 + 384) * sizeof(float);
    if (!step.shareTokenCondition || NUCLEO_BF16_CC != 120 || count < width ||
        freeBytes < need + (size_t(4) << 30)) {
      fprintf(stderr, "nucleo1: conditioning window unavailable, using one level\n");
      return;
    }
    check(values && !scheduled.size() && !cursor, "noise schedule");
    scheduled = Real(count);
    ck(cudaMemcpyAsync(scheduled.data(), values, count * sizeof(float), cudaMemcpyHostToDevice,
                       cudaStreamPerThread));
    fprintf(stderr, "nucleo1: conditioning window %zu levels, %zu steps, %zu bytes\n",
            width, count, need);
    step.wide = wantWide;
    if (step.wide)
      fprintf(stderr, "nucleo1: wide token projections 3072\n");
  }
  Real conditioning() {
    constexpr size_t width = fp::TokenWindow::width;
    if (scheduled.size()) {
      check(cursor < scheduled.size(), "noise step");
      size_t pos = cursor++;
      size_t slot = pos % width;
      if (pos - slot + width <= scheduled.size()) {
        if (!slot)
          step.prefetch(net.single(base, scheduled.sub(pos, width)));
        return step.selectLevel(int(slot));
      }
    }
    step.window.index = -1;
    return net.single(base, levels);
  }
  Diffusion(Source input, int tokens, int a, int count, const float* single, const float* trunkPair,
            const float* target, const char* mode)
      : model(input), net{model, context.h, tokens, {}}, embed(net, model, model, a), step(net, embed, count),
        n(tokens), atoms(a), ns(count), wantWindow(validMode(mode)), wantWide(mode && string(mode) == "wide") {
    check(n >= 1 && n <= 512 && ns >= 1 && ns <= 5 && single && trunkPair && target, "diffusion layout");
    Real tf(n * 449);
    ck(cudaMemsetAsync(tf.data(), 0, tf.size() * sizeof(float)));
    restoreRealK<<<grid(n * 447), 256>>>(target, tf.data(), n * 447);
    ck(cudaGetLastError());
    Real s0(const_cast<float*>(single), n * 384);
    Real z0(const_cast<float*>(trunkPair), n * n * 128);
    base = net.base(s0, tf);
    condition = embed.atom(s0);
    {
      auto p = net.pair(model, z0);
      step.prepare(norm(model, p, 128), step.pair(p, condition));
    }
    step.prepareAtoms(condition);
    output = Real(ns * n * 24 * 3);
    ck(cudaMemsetAsync(output.data(), 0, output.size() * sizeof(float)));
    noisy = Real(ns * atoms * 3);
    levels = Real(ns);
  }
  const float* run(const float* positions, const float* level) {
    check(positions && level, "sampling buffers");
    readCoordinatesK<<<grid(noisy.size()), 256>>>(positions, embed.idx.data(), noisy.data(), atoms, n * 24,
                                                  noisy.size());
    noiseLevelK<<<1, 32>>>(level, levels.data(), ns);
    ck(cudaGetLastError());
    auto s = conditioning();
    auto coords = step.predict(noisy, levels, condition, s);
    writeCoordinatesK<<<grid(coords.size()), 256>>>(coords.data(), embed.idx.data(), output.data(), atoms,
                                                    n * 24, coords.size());
    ck(cudaGetLastError());
    return output.data();
  }
};
Diffusion* begin(Source src, int n, int atoms, int samples, const float* single, const float* pair,
                 const float* target, const char* mode) try {
  return new Diffusion(src, n, atoms, samples, single, pair, target, mode);
} catch (const std::exception& e) {
  fail(e);
}
void schedule(Diffusion* f, const float* levels, size_t count) try {
  f->setLevels(levels, count);
} catch (const std::exception& e) {
  fail(e);
}
const float* denoise(Diffusion* f, const float* positions, const float* level) try {
  return f->run(positions, level);
} catch (const std::exception& e) {
  fail(e);
}
void close(Diffusion* f) {
  delete f;
}

__global__ void confidenceK(const float* dist, const float* codes, float* z, const float* l, const float* r,
                            const float* w, const float* raw, int n) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= n * n * 128)
    return;
  int i = j / 128, c = j % 128, b = int(codes[i]);
  // Confidence has an open final bin up to 1e6. The template bins stop at 52.
  if (dist[i] > 50.75f && dist[i] < 1.e6f)
    b = 39;
  float y = z[j] + (l[(i % n) * 128 + c] + r[(i / n) * 128 + c]);
  if (b > 0)
    y += w[(b - 1) * 128 + c];
  z[j] = __fadd_rn(y, __fmul_rn(dist[i], raw[c]));
}
void confidence(const float* beta, float* pair, const float* left, const float* right, const float* bins,
                const float* distance, int n) try {
  check(beta && pair && left && right && bins && distance, "confidence inputs");
  Handle handle;
  Real mask(n), rows(n * 10), dist(n * n), codes(n * n);
  std::vector<float> ones(n, 1.f);
  ck(cudaMemcpy(mask.data(), ones.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  cb(cublasSetMathMode(handle.h, CUBLAS_TF32_TENSOR_OP_MATH));
  cb(nucleo::templateGeometry(handle.h, cudaStreamPerThread, beta, mask.data(), n, 39, rows.data(),
                              dist.data(), codes.data()));
  confidenceK<<<grid(n * n * 128), 256>>>(dist.data(), codes.data(), pair, left, right, bins, distance, n);
  ck(cudaGetLastError());
} catch (const std::exception& e) {
  fail(e);
}
} // namespace nucleo_precision
#endif
