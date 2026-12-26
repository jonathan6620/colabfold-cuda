#pragma once
#include "nucleo_denoise.cuh"
namespace nucbf {
namespace fp {
__global__ void featureK(const int* idx, const int* elements, const int* names, const float* mask,
                         const float* charge, float* feat, float* ch, int a) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= a * 385)
    return;
  int i = j / 385, k = j % 385, l = idx[i];
  if (k == 0) {
    feat[j] = mask[l];
    ch[i] = asinhf(charge[l]);
  } else if (k < 129)
    feat[j] = int(elements[l] == k - 1);
  else
    feat[j] = int(names[4 * l + (k - 129) / 64] == (k - 129) % 64);
}
__global__ void featureWeightK(const float* wm, const float* we, const float* wn, float* wt) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= 385 * 128)
    return;
  int i = j / 385, k = j % 385;
  wt[j] = k == 0 ? wm[i] : k < 129 ? we[(k - 1) * 128 + i] : wn[(k - 129) * 128 + i];
}
__global__ void featureCombineK(float* y, const float* charge, const float* feat, const float* mask,
                                const int* idx, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    y[j] = ((y[j] + charge[j]) + feat[j]) * mask[idx[j / 128]];
}
__global__ void conditionAddK(float* c, const int* index, const float* s, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j < count)
    c[j] += s[(index[j / 128] / 24) * 128 + j % 128];
}
__global__ void offsetPositionK(const int* idx, const float* pos, float* offsets, float* inv, int a,
                                int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= count)
    return;
  int u = j / 128, v = (u / 32) * 32 + (j % 128) - 48;
  float r[3];
  for (int k = 0; k < 3; ++k) {
    r[k] = (u < a ? pos[3 * idx[u] + k] : 0.f) - (v >= 0 && v < a ? pos[3 * idx[v] + k] : 0.f);
    offsets[3 * j + k] = r[k];
  }
  float x = __fmul_rn(r[0], r[0]), y = __fmul_rn(r[1], r[1]), z = __fmul_rn(r[2], r[2]);
  inv[j] = 1.f / (1.f + ((x + z) + y));
}
__global__ void pairCombineK(float* out, const float* inv, const float* valid, const float* z,
                             const int* index, const int* uid, int n, int a, int count) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= count)
    return;
  int c = j % 16, u = j / (128 * 16), v = (u / 32) * 32 + j / 16 % 128 - 48;
  int i = u < a ? index[u] : -1, k = (v >= 0 && v < a) ? index[v] : -1;
  int l = i >= 0 ? uid[i] : 0, r = k >= 0 ? uid[k] : 0;
  int p = i >= 0 ? i / 24 : 0, q = k >= 0 ? k / 24 : 0;
  float x = (i >= 0 && k >= 0) ? out[j] : 0.f;
  x = l == r ? (x + inv[j]) + valid[c] : 0.f;
  out[j] = x + z[(p * n + q) * 16 + c];
}

struct Embed {
  Net& net;
  Model& batch;
  Model& ref;
  int a, dense, pad, n;
  Indices idx;
  const string F = "atomReference.", E = "diffusion.encoder.";
  Embed(Net& h, Model& m, Model& r, int count)
      : net(h), batch(m), ref(r), a(count), dense(h.n * 24), pad((a + 31) / 32 * 32), n(h.n),
        idx(m.i("batch.tokenAtomsToQueries.indices", pad)) {
    check(a > 0 && a <= dense, "diffusion atoms");
  }
  Real atom(Real s) {
    auto pos = batch.f("batch.refPos", dense * 3), mask = batch.f("batch.refMask", dense);
    auto ch = batch.f("batch.refCharge", dense);
    auto elem = batch.i("batch.refElement", dense), names = batch.i("batch.refAtomNameChars", dense * 4);
    auto wp = ref.f(F + "embedRefPos", 384), we = ref.f(F + "embedRefElement", 128 * 128);
    auto wn = ref.f(F + "embedRefAtomName", 256 * 128), wm = ref.f(F + "embedRefMask", 128);
    auto wc = ref.f(F + "embedRefCharge", 128);
    Real input(a * 3), charge(a), feat(a * 385), wt(385 * 128), wpos(3 * 128);
    gatherPosK<<<grid(input.size()), 256>>>(idx.data(), pos.data(), input.data(), input.size());
    featureK<<<grid(feat.size()), 256>>>(idx.data(), elem.data(), names.data(), mask.data(), ch.data(),
                                         feat.data(), charge.data(), a);
    featureWeightK<<<grid(wt.size()), 256>>>(wm.data(), we.data(), wn.data(), wt.data());
    positionWeightK<<<1, 512>>>(wp.data(), wpos.data(), 128);
    ck(cudaGetLastError());
    auto c = net.project(input, wpos, 3), q = net.project(charge, wc, 1), f = net.project(feat, wt, 385);
    featureCombineK<<<grid(c.size()), 256>>>(c.data(), q.data(), f.data(), mask.data(), idx.data(), c.size());
    ck(cudaGetLastError());
    auto sc = net.linear(norm(net.weights, s, 384, E + "lnormTrunkSingleCondScale"), 384, 128,
                         E + "embedTrunkSingleCond");
    conditionAddK<<<grid(c.size()), 256>>>(c.data(), idx.data(), sc.data(), c.size());
    ck(cudaGetLastError());
    return c;
  }
  Real pair(Real z) {
    auto pos = batch.f("batch.refPos", dense * 3);
    auto uid = batch.i("batch.refSpaceUid", dense);
    auto w = net.weights.f(E + "embedPairOffsetsValid", 16);
    Real offsets(pad * 128 * 3), inv(pad * 128);
    offsetPositionK<<<grid(inv.size()), 256>>>(idx.data(), pos.data(), offsets.data(), inv.data(), a,
                                               inv.size());
    ck(cudaGetLastError());
    auto p = net.linear(offsets, 3, 16, E + "embedPairOffsets");
    auto u = net.linear(inv, 1, 16, E + "embedPairDistances");
    auto zp = net.linear(norm(net.weights, z, 128, E + "lnormTrunkPairCondScale"), 128, 16,
                         E + "embedTrunkPairCond");
    pairCombineK<<<grid(p.size()), 256>>>(p.data(), u.data(), w.data(), zp.data(), idx.data(), uid.data(), n,
                                          a, p.size());
    ck(cudaGetLastError());
    return p;
  }
};
} // namespace fp
} // namespace nucbf
