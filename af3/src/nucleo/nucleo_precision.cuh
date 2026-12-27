// Pure CUDA path for released RNA-only Nucleo. The build is opt-in.
#pragma once
#ifdef NUCLEO_BF16
#include <cstddef>
#include <exception>
#include <cuda_runtime.h>

namespace nucleo_precision {
[[noreturn]] void fail(const std::exception& e);
struct Source {
  bool (*has)(const char*);
  const void* (*get)(const char*, size_t, bool);
};
struct Run;
Run* start(Source, int tokens, int atoms, float* target);
void update(Run*, int pass, int rows, const int* residues, const float* deletions, float* single,
            float* pair);
void finish(Run*);
struct Diffusion;
bool validMode(const char* mode);
void schedule(Diffusion*, const float* levels, size_t count);
Diffusion* begin(Source, int tokens, int atoms, int samples, const float* single, const float* pair,
                 const float* target, const char* mode);
const float* denoise(Diffusion*, const float* positions, const float* level);
void close(Diffusion*);

void confidence(const float* beta, float* pair, const float* left, const float* right, const float* bins,
                const float* distance, int tokens);
inline thread_local bool useCdist = false;
} // namespace nucleo_precision
#endif
