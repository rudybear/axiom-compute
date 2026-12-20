// E0-CUDA: Q4_K / Q6_K matrix-vector prototypes, y = W x, on real GGUF tensors.
// Measurement harness only; not engine code.
//
// Build: nvcc -O3 -std=c++17 -Xcompiler -fopenmp mv.cu -o mv            (rule 2's session: add -arch=sm_121 -lcuda)
// Run:   ./mv MODEL.gguf tensors.txt REFDIR [--variants GLOB] [--classes TYPE:M:K,...]
//             [--reps N] [--warm N] [--out FILE.jsonl] [--token PICKS.txt] [--launch]
//             [--sync once|each|each-block]
//             [--cubin FILE --entry NAME --cubin-geom LR:TPB]     one class: an externally compiled kernel in mv's own host loop
//             [--cubin-manifest FILE [--launch-log FILE]]         pass C: the launches of a manifest, in its order
//             [--check-only]                                      the oracle check of every tensor, no time taken
//
// M2 stage C (DESIGN.md, rule 2 and the M2 contract) added `--sync`, `--warm`, `--cubin*`, `--launch-log`, `--check-only` and the
// `sync` / `pass_ms` fields of the result lines. NO KERNEL CHANGED: the device code below is byte-for-byte the code of commit
// d68695e (sha256 b7d2566c... of the whole file there), and rule2_session.sh compares the SASS hashes of the q4_v32 / q6_v14
// instances of the binary it times with the hashes recorded from the build of that file (tools/sass_hash.py).
//   --sync each        (default) the loop of E0-CUDA and CU3: events around a pass, cudaEventSynchronize(end) after every pass
//                      (the host spins; this is the structure the earlier results used);
//   --sync once        GPU events around each of `reps` timed passes queued back to back, ONE host synchronisation after all
//                      of them (the pinned harness's `--sync once`; the quantity rule 2 judges). Warm-up passes queued, one sync;
//   --sync each-block  as `each`, but the host waits on an extra cudaEventBlockingSync event recorded after the pass's end
//                      event (it sleeps), as the harness's `--sync each-pass` does (rule 2's cross-check, deciding nothing).
//
// Timing unit: one "pass" = one kernel launch per tensor of a class, over ALL tensors of
// the class, back to back, between two cudaEvents. GB/s = class bytes / pass time.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fnmatch.h>
#include <functional>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

typedef unsigned int u32;
typedef unsigned long long u64;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA ERR %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define CU(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = 0; cuGetErrorName(r_, &s_); fprintf(stderr, "CU ERR %s line %d\n", s_ ? s_ : "?", __LINE__); exit(1); } } while (0)
#define FI __device__ __forceinline__
// Ablation builds only (-DABL=n, binary mv_ablN): 1 = code words replaced by a constant,
// 2 = Q4_K header words / Q6_K scales and d replaced by constants, 3 = x replaced by a
// constant, 4 = all three (no weight or x loads at all). Such kernels fail the oracle by
// construction; only their time is of interest.
#ifndef BUILD
#define BUILD "default"
#endif
#ifndef ABL
#define ABL 0
#endif

// ------------------------------------------------------------------ device helpers
FI float h2f(u32 h) { return __half2float(__ushort_as_half((unsigned short)h)); }

struct XF {  // x as f32
  static const bool f16 = false;
  static FI void ld4(const void* x, int i, float& a, float& b, float& c, float& d) {
    if (ABL == 3 || ABL == 4) { a = 0.5f; b = -0.25f; c = 0.125f; d = 1.0f; return; }
    float4 v = ((const float4*)x)[i >> 2]; a = v.x; b = v.y; c = v.z; d = v.w;
  }
};
struct XH {  // x as f16
  static const bool f16 = true;
  static FI void ld4(const void* x, int i, float& a, float& b, float& c, float& d) {
    if (ABL == 3 || ABL == 4) { a = 0.5f; b = -0.25f; c = 0.125f; d = 1.0f; return; }
    uint2 v = ((const uint2*)x)[i >> 2];
    a = h2f(v.x & 0xffff); b = h2f(v.x >> 16); c = h2f(v.y & 0xffff); d = h2f(v.y >> 16);
  }
};

// Reduce the per-lane partial sums of one row (LR lanes) and write y[row].
// RED 0: warp shuffle (plus shared memory across warps when LR > 32). RED 1: shared-memory tree only.
template <int LR, int R, int RED>
FI void reduce_write(float acc, int lane, int tid, float* smem, float* y, int row, bool live) {
  if (RED == 0) {
    const int n = LR < 32 ? LR : 32;
    for (int o = n / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (LR <= 32) {
      if (lane == 0 && live) y[row] = acc;
    } else {
      if ((tid & 31) == 0) smem[tid >> 5] = acc;
      __syncthreads();
      if (lane == 0) {
        float s = 0;
        for (int k = 0; k < LR / 32; k++) s += smem[(tid >> 5) + k];
        if (live) y[row] = s;
      }
      if (R > 1) __syncthreads();
    }
  } else {
    smem[tid] = acc;
    __syncthreads();
    for (int o = LR / 2; o > 0; o >>= 1) {
      if (lane < o) smem[tid] += smem[tid + o];
      __syncthreads();
    }
    if (lane == 0 && live) y[row] = smem[tid];
  }
}

// ------------------------------------------------------------------ Q4_K
// Block: 144 bytes = 36 words. word 0 = d (f16) | dmin (f16) << 16; words 1..3 = 12 scale
// bytes; words 4..35 = 128 bytes of 4-bit codes. Sub-block pair j (0..3) uses code bytes
// 32j..32j+31: low nibbles are weights 64j+l, high nibbles are weights 64j+32+l.
//
// One "lane unit" u handles C consecutive code words (4C bytes, 8C weights).
// FACT 0: per-weight dequantization, w = d*sc*q - dmin*m, acc += w*x
// FACT 1: factored, d*sc*sum(q x) - dmin*m*sum(x), one scale multiply per sub-block part
// FACT 2: as 1, with sum(x) per 32-wide sub-block taken from a pre-pass (xs)
// LD 0: scalar u32 loads. LD 1: one 8-byte (C=2) or 16-byte (C=4) load.
template <int C, int FACT, int LD, class X>
FI float q4_lane(const u32* blk, u32 h0, u32 h1, u32 h2, u32 h3, const void* x, const float* xs, int xb, int u,
                 const u32* pre = nullptr) {
  const int p = 4 * C * u, j = p >> 5, lp = p & 31, s0 = 2 * j;
  const u64 lo = (u64)h1 | ((u64)h2 << 32);
  u32 sc0, sc1, m0, m1;
  if (j < 2) {
    sc0 = (u32)(lo >> (8 * s0)) & 63;        sc1 = (u32)(lo >> (8 * s0 + 8)) & 63;
    m0 = (u32)(lo >> (8 * s0 + 32)) & 63;    m1 = (u32)(lo >> (8 * s0 + 40)) & 63;
  } else {
    u32 a0 = (h3 >> (8 * (s0 - 4))) & 0xFF, a1 = (h3 >> (8 * (s0 - 3))) & 0xFF;
    u32 c0 = (u32)(lo >> (8 * (s0 - 4))) & 0xFF, c1 = (u32)(lo >> (8 * (s0 - 3))) & 0xFF;
    u32 e0 = (u32)(lo >> (8 * s0)) & 0xFF, e1 = (u32)(lo >> (8 * s0 + 8)) & 0xFF;
    sc0 = (a0 & 0xF) | ((c0 >> 6) << 4);     sc1 = (a1 & 0xF) | ((c1 >> 6) << 4);
    m0 = (a0 >> 4) | ((e0 >> 6) << 4);       m1 = (a1 >> 4) | ((e1 >> 6) << 4);
  }
  const float d = h2f(h0 & 0xffff), dmin = h2f(h0 >> 16);
  const float f0 = d * (float)sc0, f1 = d * (float)sc1, g0 = dmin * (float)m0, g1 = dmin * (float)m1;
  u32 wq[C];
  if (pre) {  // code words already loaded by the caller
    for (int k = 0; k < C; k++) wq[k] = pre[k];
  } else if (ABL == 1 || ABL == 4) {
    for (int k = 0; k < C; k++) wq[k] = 0x5a3c9617u + (u32)(u + k);
  } else if (LD == 1 && C == 2) {
    u64 v = ((const u64*)blk)[2 + u]; wq[0] = (u32)v; wq[1] = (u32)(v >> 32);
  } else if (LD == 1 && C == 4) {
    uint4 v = ((const uint4*)blk)[1 + u]; wq[0] = v.x; wq[1] = v.y; wq[2] = v.z; wq[3] = v.w;
  } else {
    for (int k = 0; k < C; k++) wq[k] = blk[4 + C * u + k];
  }
  const int xi = xb + 64 * j + lp;
  float acc = 0, sq0 = 0, sq1 = 0, sx0 = 0, sx1 = 0;
  for (int k = 0; k < C; k++) {
    const u32 w = wq[k];
    float a[4], b[4];
    X::ld4(x, xi + 4 * k, a[0], a[1], a[2], a[3]);
    X::ld4(x, xi + 32 + 4 * k, b[0], b[1], b[2], b[3]);
    for (int i = 0; i < 4; i++) {
      const float ql = (float)((w >> (8 * i)) & 0xF), qh = (float)((w >> (8 * i + 4)) & 0xF);
      if (FACT == 0) {
        acc += (f0 * ql - g0) * a[i];
        acc += (f1 * qh - g1) * b[i];
      } else {
        sq0 += ql * a[i]; sq1 += qh * b[i];
        if (FACT == 1) { sx0 += a[i]; sx1 += b[i]; }
      }
    }
  }
  if (FACT == 1) acc = f0 * sq0 - g0 * sx0 + f1 * sq1 - g1 * sx1;
  if (FACT == 2) {
    acc = f0 * sq0 + f1 * sq1;
    if (lp == 0) { const int si = (xb >> 5) + s0; acc -= g0 * xs[si] + g1 * xs[si + 1]; }
  }
  return acc;
}

// Team kernel: LR lanes work on one row at a time (LR < 32: several rows per warp in
// parallel; LR > 32: several warps per row). Each team does R rows one after another.
// HDR 0: every lane loads the 4 header words of its block. HDR 1: the first lane of each
// block loads them and the others get them by warp shuffle.
template <int C, int LR, int R, int FACT, int HDR, int LD, int RED, class X>
__global__ void q4_team(const u32* __restrict__ w, const void* __restrict__ x, const float* __restrict__ xs,
                        float* __restrict__ y, int M, int K) {
  __shared__ float smem[RED == 1 ? 1024 : 32];
  const int LPB = 32 / C;
  const int tid = threadIdx.x;
  const int team = (blockIdx.x * blockDim.x + tid) / LR, lane = tid % LR;
  const int bpr = K >> 8, bstep = LR / LPB;
  const int b0 = lane / LPB, u = lane % LPB;
  for (int i = 0; i < R; i++) {
    int row = team * R + i;
    const bool live = row < M;
    if (!live) row = M - 1;
    const u32* rp = w + (size_t)row * (size_t)(bpr * 36);
    float acc = 0;
    for (int b = b0; b < bpr; b += bstep) {
      const u32* blk = rp + b * 36;
      u32 h0, h1, h2, h3;
      if (ABL == 2 || ABL == 4) {
        h0 = 0x3c003c00u; h1 = 0x11223344u + (u32)b; h2 = 0x55667788u; h3 = 0x99aabbccu;
      } else if (HDR == 0) {
        if (LD == 1) { uint4 h = ((const uint4*)blk)[0]; h0 = h.x; h1 = h.y; h2 = h.z; h3 = h.w; }
        else { h0 = blk[0]; h1 = blk[1]; h2 = blk[2]; h3 = blk[3]; }
      } else {
        h0 = h1 = h2 = h3 = 0;
        if (u == 0) {
          if (LD == 1) { uint4 h = ((const uint4*)blk)[0]; h0 = h.x; h1 = h.y; h2 = h.z; h3 = h.w; }
          else { h0 = blk[0]; h1 = blk[1]; h2 = blk[2]; h3 = blk[3]; }
        }
        const int src = (tid & 31) & ~(LPB - 1);
        h0 = __shfl_sync(0xffffffffu, h0, src); h1 = __shfl_sync(0xffffffffu, h1, src);
        h2 = __shfl_sync(0xffffffffu, h2, src); h3 = __shfl_sync(0xffffffffu, h3, src);
      }
      acc += q4_lane<C, FACT, LD, X>(blk, h0, h1, h2, h3, x, xs, b << 8, u);
    }
    reduce_write<LR, R, RED>(acc, lane, tid, smem, y, row, live);
  }
}

// "v9": one load instruction per warp per step. Lanes 0..26 load 27 consecutive 16-byte
// vectors = 3 whole blocks (lane 9g = header of block g, lanes 9g+1..9g+8 = its code
// vectors); the header reaches the code lanes by warp shuffle. Lanes 27..31 are idle, and
// so are the three header lanes after the load. LR/32 warps per row.
template <int LR, int R, class X>
__global__ void q4_v9(const u32* __restrict__ w, const void* __restrict__ x, float* __restrict__ y, int M, int K) {
  __shared__ float smem[32];
  const int tid = threadIdx.x, wl = tid & 31;
  const int team = (blockIdx.x * blockDim.x + tid) / LR, lane = tid % LR;
  const int bpr = K >> 8, W = LR / 32, wi = lane >> 5;
  const int g = wl / 9, j = wl % 9;
  for (int i = 0; i < R; i++) {
    int row = team * R + i;
    const bool live = row < M;
    if (!live) row = M - 1;
    const uint4* rp = (const uint4*)(w + (size_t)row * (size_t)(bpr * 36));
    float acc = 0;
    for (int ch = wi; 3 * ch < bpr; ch += W) {
      const int b = 3 * ch + g;
      const bool act = wl < 27 && b < bpr;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (act) v = rp[9 * b + j];
      const u32 h0 = __shfl_sync(0xffffffffu, v.x, 9 * g), h1 = __shfl_sync(0xffffffffu, v.y, 9 * g);
      const u32 h2 = __shfl_sync(0xffffffffu, v.z, 9 * g), h3 = __shfl_sync(0xffffffffu, v.w, 9 * g);
      if (act && j > 0) {
        const u32 pre[4] = {v.x, v.y, v.z, v.w};
        acc += q4_lane<4, 1, 0, X>(nullptr, h0, h1, h2, h3, x, nullptr, b << 8, j - 1, pre);
      }
    }
    reduce_write<LR, R, 0>(acc, lane, tid, smem, y, row, live);
  }
}

// "v32": as v9 but all 32 lanes load: warp c of a row loads row vectors [32c, 32c+32), so
// blocks straddle warps. The header of the first (straddling) block is fetched by lane 0
// with a second, single-lane load; the other headers come from the warp's own lanes.
template <int LR, int R, class X>
__global__ void q4_v32(const u32* __restrict__ w, const void* __restrict__ x, float* __restrict__ y, int M, int K) {
  __shared__ float smem[32];
  const int tid = threadIdx.x, wl = tid & 31;
  const int team = (blockIdx.x * blockDim.x + tid) / LR, lane = tid % LR;
  const int bpr = K >> 8, nv = bpr * 9, W = LR / 32, wi = lane >> 5;
  const u32 FULL = 0xffffffffu;
  for (int i = 0; i < R; i++) {
    int row = team * R + i;
    const bool live = row < M;
    if (!live) row = M - 1;
    const uint4* rp = (const uint4*)(w + (size_t)row * (size_t)(bpr * 36));
    float acc = 0;
    for (int ch = wi; 32 * ch < nv; ch += W) {
      const int v0 = 32 * ch, vi = v0 + wl;
      const bool act = vi < nv;
      const int b = vi / 9, j = vi - 9 * b, fb = v0 / 9;
      const bool strad = 9 * fb != v0;
      uint4 v = make_uint4(0, 0, 0, 0), e = make_uint4(0, 0, 0, 0);
      if (act) v = rp[vi];
      if (wl == 0 && strad) e = rp[9 * fb];
      const bool first = strad && b == fb;
      const int src = first ? 0 : ((9 * b - v0) & 31);
      const u32 e0 = __shfl_sync(FULL, e.x, 0), e1 = __shfl_sync(FULL, e.y, 0), e2 = __shfl_sync(FULL, e.z, 0), e3 = __shfl_sync(FULL, e.w, 0);
      const u32 g0 = __shfl_sync(FULL, v.x, src), g1 = __shfl_sync(FULL, v.y, src), g2 = __shfl_sync(FULL, v.z, src), g3 = __shfl_sync(FULL, v.w, src);
      if (act && j > 0) {
        const u32 pre[4] = {v.x, v.y, v.z, v.w};
        acc += q4_lane<4, 1, 0, X>(nullptr, first ? e0 : g0, first ? e1 : g1, first ? e2 : g2, first ? e3 : g3, x, nullptr, b << 8, j - 1, pre);
      }
    }
    reduce_write<LR, R, 0>(acc, lane, tid, smem, y, row, live);
  }
}

// One thread per row, walking the whole row alone.
template <int C, int FACT, class X>
__global__ void q4_thread(const u32* __restrict__ w, const void* __restrict__ x, const float* __restrict__ xs,
                          float* __restrict__ y, int M, int K) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int bpr = K >> 8;
  const u32* rp = w + (size_t)row * (size_t)(bpr * 36);
  float acc = 0;
  for (int b = 0; b < bpr; b++) {
    const u32* blk = rp + b * 36;
    const u32 h0 = blk[0], h1 = blk[1], h2 = blk[2], h3 = blk[3];
    for (int u = 0; u < 32 / C; u++) acc += q4_lane<C, FACT, 0, X>(blk, h0, h1, h2, h3, x, xs, b << 8, u);
  }
  y[row] = acc;
}

// ------------------------------------------------------------------ Q6_K
// Block: 210 bytes: ql[128] (low 4 bits), qh[64] (high 2 bits), scales[16] (int8), d (f16).
// Half n (0,1) of a block covers 128 weights; for l in 0..31 of a half:
//   w[l]    = d*sc[is+0]*((ql[l]&15    | (qh[l]>>0&3)<<4) - 32)
//   w[l+32] = d*sc[is+2]*((ql[l+32]&15 | (qh[l]>>2&3)<<4) - 32)
//   w[l+64] = d*sc[is+4]*((ql[l]>>4    | (qh[l]>>4&3)<<4) - 32)
//   w[l+96] = d*sc[is+6]*((ql[l+32]>>4 | (qh[l]>>6&3)<<4) - 32),   is = l/16
// Blocks are 210 bytes, so every second block starts 2 bytes off a u32 boundary.
// UA: how a 4-byte value at an even byte offset is read.
//   0: aligned u32 load; for odd blocks a second u32 load and a shift (branch on parity)
//   1: two u16 loads
//   2: always two u32 loads, shift by 0 or 16 (no branch)
//   3: memcpy from the byte address (whatever the compiler makes of it)
template <int UA>
FI u32 rdw(const u32* rp, int off) {
  if (UA == 0) {
    const int i = off >> 2; u32 v = rp[i];
    if (off & 2) v = (v >> 16) | (rp[i + 1] << 16);
    return v;
  } else if (UA == 1) {
    const unsigned short* p = (const unsigned short*)rp; const int i = off >> 1;
    return (u32)p[i] | ((u32)p[i + 1] << 16);
  } else if (UA == 2) {
    const int i = off >> 2; const u64 t = ((u64)rp[i + 1] << 32) | rp[i];
    return (u32)(t >> ((off & 2) * 8));
  } else {
    u32 v; memcpy(&v, (const char*)rp + off, 4); return v;
  }
}

// One lane unit u (0..16/C-1) of a block handles C consecutive words of qh (4C values of l)
// with the two matching runs of ql: 16C weights.
template <int C, int FACT, int UA, class X>
FI float q6_lane(const u32* rp, int boff, const void* x, int xb, int u) {
  const int UPH = 8 / C;
  const int n = u / UPH, l0 = 4 * C * (u % UPH), is = l0 >> 4;
  const bool nohdr = ABL == 2 || ABL == 4, nocode = ABL == 1 || ABL == 4;
  const u64 s8 = nohdr ? 0x1122334455667788ull + (u64)boff
                       : (u64)rdw<UA>(rp, boff + 192 + 8 * n) | ((u64)rdw<UA>(rp, boff + 196 + 8 * n) << 32);
  const float d = nohdr ? 1.0f : h2f(((const unsigned short*)rp)[(boff + 208) >> 1]);
  const float c1 = (float)(signed char)(s8 >> (8 * is)), c2 = (float)(signed char)(s8 >> (8 * is + 16));
  const float c3 = (float)(signed char)(s8 >> (8 * is + 32)), c4 = (float)(signed char)(s8 >> (8 * is + 48));
  const float f1 = d * c1, f2 = d * c2, f3 = d * c3, f4 = d * c4;
  const int xi = xb + 128 * n + l0;
  float acc = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
  for (int k = 0; k < C; k++) {
    const u32 A = nocode ? 0x5a3c9617u + (u32)(u + k) : rdw<UA>(rp, boff + 64 * n + l0 + 4 * k);
    const u32 B = nocode ? 0x12345678u + (u32)(u + k) : rdw<UA>(rp, boff + 64 * n + 32 + l0 + 4 * k);
    const u32 H = nocode ? 0x9abcdef0u + (u32)(u + k) : rdw<UA>(rp, boff + 128 + 32 * n + l0 + 4 * k);
    float xa[4], xb_[4], xc[4], xd[4];
    X::ld4(x, xi + 4 * k, xa[0], xa[1], xa[2], xa[3]);
    X::ld4(x, xi + 32 + 4 * k, xb_[0], xb_[1], xb_[2], xb_[3]);
    X::ld4(x, xi + 64 + 4 * k, xc[0], xc[1], xc[2], xc[3]);
    X::ld4(x, xi + 96 + 4 * k, xd[0], xd[1], xd[2], xd[3]);
    for (int i = 0; i < 4; i++) {
      const u32 a = (A >> (8 * i)) & 0xFF, b = (B >> (8 * i)) & 0xFF, h = (H >> (8 * i)) & 0xFF;
      const float q1 = (float)((int)((a & 0xF) | ((h & 3) << 4)) - 32);
      const float q2 = (float)((int)((b & 0xF) | (((h >> 2) & 3) << 4)) - 32);
      const float q3 = (float)((int)((a >> 4) | (((h >> 4) & 3) << 4)) - 32);
      const float q4 = (float)((int)((b >> 4) | ((h >> 6) << 4)) - 32);
      if (FACT == 0) {
        acc += (f1 * q1) * xa[i]; acc += (f2 * q2) * xb_[i]; acc += (f3 * q3) * xc[i]; acc += (f4 * q4) * xd[i];
      } else {
        s1 += q1 * xa[i]; s2 += q2 * xb_[i]; s3 += q3 * xc[i]; s4 += q4 * xd[i];
      }
    }
  }
  if (FACT != 0) acc = f1 * s1 + f2 * s2 + f3 * s3 + f4 * s4;
  return acc;
}

// BS: block stride in bytes (210 = the GGUF bytes unchanged; 212 = repacked, comparison only).
template <int C, int LR, int R, int FACT, int UA, int RED, class X>
__global__ void q6_team(const u32* __restrict__ w, const void* __restrict__ x, float* __restrict__ y, int M, int K, int BS) {
  __shared__ float smem[RED == 1 ? 1024 : 32];
  const int LPB = 16 / C;
  const int tid = threadIdx.x;
  const int team = (blockIdx.x * blockDim.x + tid) / LR, lane = tid % LR;
  const int bpr = K >> 8, bstep = LR / LPB;
  const int b0 = lane / LPB, u = lane % LPB;
  for (int i = 0; i < R; i++) {
    int row = team * R + i;
    const bool live = row < M;
    if (!live) row = M - 1;
    const u32* rp = w + (size_t)row * (size_t)(bpr * BS / 4);
    float acc = 0;
    for (int b = b0; b < bpr; b += bstep) acc += q6_lane<C, FACT, UA, X>(rp, b * BS, x, b << 8, u);
    reduce_write<LR, R, RED>(acc, lane, tid, smem, y, row, live);
  }
}

// "v27": one load instruction per warp per step, one block per warp. Lanes 0..26 load 27
// consecutive aligned u64 covering the 210 bytes of the block (which starts 0, 2, 4 or 6
// bytes into the first one); each lane realigns with its neighbour's word (shuffle), so lane
// i then holds block bytes [8i, 8i+8). Lanes 0..15 own the 16 u64 of ql (16 weights each)
// and get their qh word, their half's scales and d by shuffle from lanes 16..26.
template <int LR, int R, class X>
__global__ void q6_v27(const u32* __restrict__ w, const void* __restrict__ x, float* __restrict__ y, int M, int K) {
  __shared__ float smem[32];
  const int tid = threadIdx.x, wl = tid & 31;
  const int team = (blockIdx.x * blockDim.x + tid) / LR, lane = tid % LR;
  const int bpr = K >> 8, W = LR / 32, wi = lane >> 5;
  const int n = (wl >> 3) & 1, r = wl & 7, rq = r & 3;
  const bool isB = r >= 4;
  for (int i = 0; i < R; i++) {
    int row = team * R + i;
    const bool live = row < M;
    if (!live) row = M - 1;
    const char* rb = (const char*)w + (size_t)row * (size_t)(bpr * 210);
    float acc = 0;
    for (int b = wi; b < bpr; b += W) {
      const int boff = b * 210, s = boff & 7;
      const u64* p = (const u64*)(rb + (boff - s));
      u64 cur = 0;
      if (wl < 27) cur = p[wl];
      const u64 nxt = __shfl_down_sync(0xffffffffu, cur, 1);
      const u64 wd = s ? (cur >> (8 * s)) | (nxt << (64 - 8 * s)) : cur;
      const u64 qh = __shfl_sync(0xffffffffu, wd, 16 + 4 * n + rq);
      const u64 sc = __shfl_sync(0xffffffffu, wd, 24 + n);
      const u32 dd = __shfl_sync(0xffffffffu, (u32)wd, 26) & 0xffff;
      if (wl < 16) {
        const int so = (rq >> 1) + (isB ? 2 : 0), hs = isB ? 2 : 0;
        const float d = h2f(dd);
        const float fl = d * (float)(signed char)(sc >> (8 * so)), fh = d * (float)(signed char)(sc >> (8 * (so + 4)));
        const int xi = (b << 8) + 128 * n + 8 * rq + (isB ? 32 : 0);
        float sl = 0, sh = 0;
        for (int k = 0; k < 2; k++) {
          const u32 a = (u32)(wd >> (32 * k)), h = (u32)(qh >> (32 * k));
          float xa[4], xc[4];
          X::ld4(x, xi + 4 * k, xa[0], xa[1], xa[2], xa[3]);
          X::ld4(x, xi + 64 + 4 * k, xc[0], xc[1], xc[2], xc[3]);
          for (int e = 0; e < 4; e++) {
            const u32 ab = (a >> (8 * e)) & 0xFF, hb = (h >> (8 * e)) & 0xFF;
            sl += (float)((int)((ab & 0xF) | (((hb >> hs) & 3) << 4)) - 32) * xa[e];
            sh += (float)((int)((ab >> 4) | (((hb >> (hs + 4)) & 3) << 4)) - 32) * xc[e];
          }
        }
        acc += fl * sl + fh * sh;
      }
    }
    reduce_write<LR, R, 0>(acc, lane, tid, smem, y, row, live);
  }
}

// "v14": as v27 with 16-byte loads and two blocks per warp. In each half-warp, lanes 0..13
// load 14 consecutive aligned 16-byte vectors covering one 210-byte block (which starts an
// even number of bytes, 0..14, into the first); lanes realign with their neighbour's vector,
// then lanes 0..15 of the half-warp each take one u64 of ql plus the matching qh word, the
// scales of their half-block and d, all by shuffle.
FI void shr128(u64 lo, u64 hi, u64 nlo, u64 nhi, int s, u64& rlo, u64& rhi) {  // bytes [s, s+16) of the 32
  if (s == 0) { rlo = lo; rhi = hi; }
  else if (s < 8) { const int sh = 8 * s; rlo = (lo >> sh) | (hi << (64 - sh)); rhi = (hi >> sh) | (nlo << (64 - sh)); }
  else if (s == 8) { rlo = hi; rhi = nlo; }
  else { const int sh = 8 * (s - 8); rlo = (hi >> sh) | (nlo << (64 - sh)); rhi = (nlo >> sh) | (nhi << (64 - sh)); }
}
template <int LR, int R, class X>
__global__ void q6_v14(const u32* __restrict__ w, const void* __restrict__ x, float* __restrict__ y, int M, int K) {
  __shared__ float smem[32];
  const int tid = threadIdx.x, wl = tid & 31, hb = wl & 16, hl = wl & 15;
  const int team = (blockIdx.x * blockDim.x + tid) / LR, lane = tid % LR;
  const int bpr = K >> 8, W = LR / 32, wi = lane >> 5;
  const int n = hl >> 3, rq = hl & 3;
  const bool isB = (hl & 7) >= 4;
  const int q = 4 * n + rq;
  const u32 FULL = 0xffffffffu;
  for (int i = 0; i < R; i++) {
    int row = team * R + i;
    const bool live = row < M;
    if (!live) row = M - 1;
    const char* rb = (const char*)w + (size_t)row * (size_t)(bpr * 210);
    float acc = 0;
    for (int ch = wi; 2 * ch < bpr; ch += W) {
      const int b = 2 * ch + (hb >> 4);
      const bool act = b < bpr;
      const int boff = b * 210, s = boff & 15;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (act && hl < 14) v = ((const uint4*)(rb + (boff - s)))[hl];
      const u64 lo = (u64)v.x | ((u64)v.y << 32), hi = (u64)v.z | ((u64)v.w << 32);
      const u64 nlo = __shfl_down_sync(FULL, lo, 1), nhi = __shfl_down_sync(FULL, hi, 1);
      u64 rlo, rhi;
      shr128(lo, hi, nlo, nhi, s, rlo, rhi);  // this lane: block bytes [16 hl, 16 hl + 16)
      const u64 a0 = __shfl_sync(FULL, rlo, hb + (hl >> 1)), a1 = __shfl_sync(FULL, rhi, hb + (hl >> 1));
      const u64 h0 = __shfl_sync(FULL, rlo, hb + 8 + (q >> 1)), h1 = __shfl_sync(FULL, rhi, hb + 8 + (q >> 1));
      const u64 s0 = __shfl_sync(FULL, rlo, hb + 12), s1 = __shfl_sync(FULL, rhi, hb + 12);
      const u32 dd = __shfl_sync(FULL, (u32)rlo, hb + 13) & 0xffff;
      if (act) {
        const u64 wd = (hl & 1) ? a1 : a0, qh = (q & 1) ? h1 : h0, sc = n ? s1 : s0;
        const int so = (rq >> 1) + (isB ? 2 : 0), hs = isB ? 2 : 0;
        const float d = h2f(dd);
        const float fl = d * (float)(signed char)(sc >> (8 * so)), fh = d * (float)(signed char)(sc >> (8 * (so + 4)));
        const int xi = (b << 8) + 128 * n + 8 * rq + (isB ? 32 : 0);
        float sl = 0, sh = 0;
        for (int k = 0; k < 2; k++) {
          const u32 a = (u32)(wd >> (32 * k)), h = (u32)(qh >> (32 * k));
          float xa[4], xc[4];
          X::ld4(x, xi + 4 * k, xa[0], xa[1], xa[2], xa[3]);
          X::ld4(x, xi + 64 + 4 * k, xc[0], xc[1], xc[2], xc[3]);
          for (int e = 0; e < 4; e++) {
            const u32 ab = (a >> (8 * e)) & 0xFF, hbb = (h >> (8 * e)) & 0xFF;
            sl += (float)((int)((ab & 0xF) | (((hbb >> hs) & 3) << 4)) - 32) * xa[e];
            sh += (float)((int)((ab >> 4) | (((hbb >> (hs + 4)) & 3) << 4)) - 32) * xc[e];
          }
        }
        acc += fl * sl + fh * sh;
      }
    }
    reduce_write<LR, R, 0>(acc, lane, tid, smem, y, row, live);
  }
}

template <int C, int FACT, int UA, class X>
__global__ void q6_thread(const u32* __restrict__ w, const void* __restrict__ x, float* __restrict__ y, int M, int K, int BS) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M) return;
  const int bpr = K >> 8;
  const u32* rp = w + (size_t)row * (size_t)(bpr * BS / 4);
  float acc = 0;
  for (int b = 0; b < bpr; b++)
    for (int u = 0; u < 16 / C; u++) acc += q6_lane<C, FACT, UA, X>(rp, b * BS, x, b << 8, u);
  y[row] = acc;
}

// ------------------------------------------------------------------ small kernels
__global__ void xsum32(const float* __restrict__ x, float* __restrict__ xs, int K) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= K / 32) return;
  float s = 0;
  for (int k = 0; k < 32; k++) s += x[32 * i + k];
  xs[i] = s;
}
__global__ void inc(const u32* __restrict__ a, u32* __restrict__ b, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = a[i] + 1;
}
// Streaming-read baselines on the same buffers (sum kept alive by a compare).
__global__ void rd_thread(const u32* __restrict__ p, size_t nwords, int run, u32* out) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t b = t * (size_t)run;
  u32 s = 0;
  for (int i = 0; i < run; i++) if (b + i < nwords) s += p[b + i];
  if (s == 0x12345678u) out[0] = s;
}
__global__ void rd_warp(const u32* __restrict__ p, size_t nwords, int run, u32* out) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t b = (t >> 5) * (size_t)run * 32 + (t & 31);
  u32 s = 0;
  for (int i = 0; i < run; i++) if (b + (size_t)i * 32 < nwords) s += p[b + (size_t)i * 32];
  if (s == 0x12345678u) out[0] = s;
}
__global__ void rd_warp16(const uint4* __restrict__ p, size_t nvec, int run, u32* out) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t b = (t >> 5) * (size_t)run * 32 + (t & 31);
  u32 s = 0;
  for (int i = 0; i < run; i++) if (b + (size_t)i * 32 < nvec) { uint4 v = p[b + (size_t)i * 32]; s += v.x + v.y + v.z + v.w; }
  if (s == 0x12345678u) out[0] = s;
}

// ------------------------------------------------------------------ host
struct Tn {
  std::string name; int q; int M, K; size_t off, bytes;
  u32* dev = nullptr;   // GGUF bytes unchanged
  u32* dev212 = nullptr; // Q6_K repacked to 212-byte blocks (comparison only)
  std::vector<double> yref, yref_h;  // f64 oracle with x (f32) and with x rounded to f16
};
struct Ctx {
  std::map<int, float*> x; std::map<int, void*> xh; std::map<int, float*> xs;
  float* y; u32* out;
};
struct Variant {
  std::string name; int q;  // 4, 6, or 0 = streaming read (any class)
  bool f16; bool repack;
  std::function<void(const Tn&, Ctx&)> launch;
};
static std::vector<Variant> V;

static std::string fmt(const char* f, ...) {
  char buf[256]; va_list ap; va_start(ap, f); vsnprintf(buf, sizeof buf, f, ap); va_end(ap); return buf;
}
static int nblocks(long threads, int bd) { return (int)((threads + bd - 1) / bd); }

template <int C, int LR, int R, int FACT, int HDR, int LD, int RED, class X>
void reg_q4(int BD) {
  static_assert(LR % (32 / C) == 0, "LR must be a multiple of the lanes per block");
  static_assert(HDR == 0 || LR >= 32 || LR % (32 / C) == 0, "");
  if (BD % LR != 0 || BD % 32 != 0) { fprintf(stderr, "bad BD\n"); exit(1); }
  Variant v;
  v.name = fmt("q4_c%d_lr%d_r%d_f%d_h%d_ld%d_red%d_%s_bd%d", C, LR, R, FACT, HDR, LD, RED, X::f16 ? "x16" : "x32", BD);
  v.q = 4; v.f16 = X::f16; v.repack = false;
  v.launch = [BD](const Tn& t, Ctx& c) {
    if (FACT == 2) xsum32<<<nblocks(t.K / 32, 128), 128>>>(c.x[t.K], c.xs[t.K], t.K);
    const long teams = (t.M + R - 1) / R;
    q4_team<C, LR, R, FACT, HDR, LD, RED, X><<<nblocks(teams * LR, BD), BD>>>(
        t.dev, X::f16 ? c.xh[t.K] : (void*)c.x[t.K], c.xs[t.K], c.y, t.M, t.K);
  };
  V.push_back(v);
}
template <int C, int FACT, class X>
void reg_q4t(int BD) {
  Variant v;
  v.name = fmt("q4_thread_c%d_f%d_%s_bd%d", C, FACT, X::f16 ? "x16" : "x32", BD);
  v.q = 4; v.f16 = X::f16; v.repack = false;
  v.launch = [BD](const Tn& t, Ctx& c) {
    q4_thread<C, FACT, X><<<nblocks(t.M, BD), BD>>>(t.dev, X::f16 ? c.xh[t.K] : (void*)c.x[t.K], c.xs[t.K], c.y, t.M, t.K);
  };
  V.push_back(v);
}
template <int C, int LR, int R, int FACT, int UA, int RED, class X>
void reg_q6(int BD, int BS = 210) {
  static_assert(LR % (16 / C) == 0, "LR must be a multiple of the lanes per block");
  if (BD % LR != 0 || BD % 32 != 0) { fprintf(stderr, "bad BD\n"); exit(1); }
  Variant v;
  v.name = fmt("q6_c%d_lr%d_r%d_f%d_ua%d_red%d_%s_bd%d%s", C, LR, R, FACT, UA, RED, X::f16 ? "x16" : "x32", BD, BS == 212 ? "_pad212" : "");
  v.q = 6; v.f16 = X::f16; v.repack = BS == 212;
  v.launch = [BD, BS](const Tn& t, Ctx& c) {
    const long teams = (t.M + R - 1) / R;
    q6_team<C, LR, R, FACT, UA, RED, X><<<nblocks(teams * LR, BD), BD>>>(
        BS == 212 ? t.dev212 : t.dev, X::f16 ? c.xh[t.K] : (void*)c.x[t.K], c.y, t.M, t.K, BS);
  };
  V.push_back(v);
}
template <int C, int FACT, int UA, class X>
void reg_q6t(int BD) {
  Variant v;
  v.name = fmt("q6_thread_c%d_f%d_ua%d_%s_bd%d", C, FACT, UA, X::f16 ? "x16" : "x32", BD);
  v.q = 6; v.f16 = X::f16; v.repack = false;
  v.launch = [BD](const Tn& t, Ctx& c) {
    q6_thread<C, FACT, UA, X><<<nblocks(t.M, BD), BD>>>(t.dev, X::f16 ? c.xh[t.K] : (void*)c.x[t.K], c.y, t.M, t.K, 210);
  };
  V.push_back(v);
}
template <int LR, int R, class X>
void reg_q4v9(int BD) {
  if (BD % LR != 0 || LR % 32 != 0) { fprintf(stderr, "bad BD\n"); exit(1); }
  Variant v;
  v.name = fmt("q4_v9_lr%d_r%d_%s_bd%d", LR, R, X::f16 ? "x16" : "x32", BD);
  v.q = 4; v.f16 = X::f16; v.repack = false;
  v.launch = [BD](const Tn& t, Ctx& c) {
    const long teams = (t.M + R - 1) / R;
    q4_v9<LR, R, X><<<nblocks(teams * LR, BD), BD>>>(t.dev, X::f16 ? c.xh[t.K] : (void*)c.x[t.K], c.y, t.M, t.K);
  };
  V.push_back(v);
}
template <int LR, int R, class X>
void reg_q4v32(int BD) {
  if (BD % LR != 0 || LR % 32 != 0) { fprintf(stderr, "bad BD\n"); exit(1); }
  Variant v;
  v.name = fmt("q4_v32_lr%d_r%d_%s_bd%d", LR, R, X::f16 ? "x16" : "x32", BD);
  v.q = 4; v.f16 = X::f16; v.repack = false;
  v.launch = [BD](const Tn& t, Ctx& c) {
    const long teams = (t.M + R - 1) / R;
    q4_v32<LR, R, X><<<nblocks(teams * LR, BD), BD>>>(t.dev, X::f16 ? c.xh[t.K] : (void*)c.x[t.K], c.y, t.M, t.K);
  };
  V.push_back(v);
}
template <int LR, int R, class X>
void reg_q6v27(int BD) {
  if (BD % LR != 0 || LR % 32 != 0) { fprintf(stderr, "bad BD\n"); exit(1); }
  Variant v;
  v.name = fmt("q6_v27_lr%d_r%d_%s_bd%d", LR, R, X::f16 ? "x16" : "x32", BD);
  v.q = 6; v.f16 = X::f16; v.repack = false;
  v.launch = [BD](const Tn& t, Ctx& c) {
    const long teams = (t.M + R - 1) / R;
    q6_v27<LR, R, X><<<nblocks(teams * LR, BD), BD>>>(t.dev, X::f16 ? c.xh[t.K] : (void*)c.x[t.K], c.y, t.M, t.K);
  };
  V.push_back(v);
}
template <int LR, int R, class X>
void reg_q6v14(int BD) {
  if (BD % LR != 0 || LR % 32 != 0) { fprintf(stderr, "bad BD\n"); exit(1); }
  Variant v;
  v.name = fmt("q6_v14_lr%d_r%d_%s_bd%d", LR, R, X::f16 ? "x16" : "x32", BD);
  v.q = 6; v.f16 = X::f16; v.repack = false;
  v.launch = [BD](const Tn& t, Ctx& c) {
    const long teams = (t.M + R - 1) / R;
    q6_v14<LR, R, X><<<nblocks(teams * LR, BD), BD>>>(t.dev, X::f16 ? c.xh[t.K] : (void*)c.x[t.K], c.y, t.M, t.K);
  };
  V.push_back(v);
}
static void reg_read(int kind, int run, int BD) {
  Variant v;
  v.name = fmt("read_%s_run%d_bd%d", kind == 0 ? "thread" : kind == 1 ? "warp" : "warp16", run, BD);
  v.q = 0; v.f16 = false; v.repack = false;
  v.launch = [kind, run, BD](const Tn& t, Ctx& c) {
    const size_t nw = t.bytes / 4;
    if (kind == 0) rd_thread<<<nblocks((nw + run - 1) / run, BD), BD>>>(t.dev, nw, run, c.out);
    else if (kind == 1) rd_warp<<<nblocks(((nw + 32L * run - 1) / (32L * run)) * 32, BD), BD>>>(t.dev, nw, run, c.out);
    else rd_warp16<<<nblocks(((nw / 4 + 32L * run - 1) / (32L * run)) * 32, BD), BD>>>((const uint4*)t.dev, nw / 4, run, c.out);
  };
  V.push_back(v);
}

static void register_variants() {
#include "variants.inc"
}

// ---- M2 stage C: externally compiled kernels (cubins of the pinned harness) launched in mv's own host loop
// The ABI of the harness's kernels (`axk_<name>(unsigned m, unsigned k, const unsigned* w, const float* x, float* y)`), launched with
// ceil(M / TPB) blocks of LR * TPB threads, no dynamic shared memory, on the legacy default stream (the stream of every mv launch).
static double now_ms_() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<std::string>* g_log = nullptr;   // when set, every launch of a cubin variant appends "tensor entry grid block"
static std::map<std::string, CUmodule> g_modules;
static Variant make_cubin_variant(const std::string& label, const std::string& path, const std::string& entry, int q, int lr, int tpb) {
  CK(cudaFree(0));  // the runtime's primary context is current from here on
  CUmodule mod;
  auto it = g_modules.find(path);
  if (it == g_modules.end()) {
    FILE* fp = fopen(path.c_str(), "rb"); if (!fp) { perror(("cubin " + path).c_str()); exit(1); }
    std::vector<char> img; char b[65536]; size_t n;
    while ((n = fread(b, 1, sizeof b, fp)) > 0) img.insert(img.end(), b, b + n);
    fclose(fp);
    CU(cuModuleLoadData(&mod, img.data()));
    g_modules[path] = mod;
  } else mod = it->second;
  CUfunction fn; CU(cuModuleGetFunction(&fn, mod, entry.c_str()));
  const int BD = lr * tpb;
  Variant v; v.name = label; v.q = q; v.f16 = false; v.repack = false;
  v.launch = [fn, tpb, BD, entry](const Tn& t, Ctx& c) {
    unsigned m = (unsigned)t.M, k = (unsigned)t.K; const void* w = t.dev; const void* x = c.x[t.K]; void* y = c.y;
    void* args[] = {&m, &k, &w, &x, &y};
    const unsigned grid = (unsigned)((t.M + tpb - 1) / tpb);
    if (g_log) g_log->push_back(t.name + " " + entry + " " + std::to_string(grid) + " " + std::to_string(BD));
    CU(cuLaunchKernel(fn, grid, 1, 1, BD, 1, 1, 0, 0, args, nullptr));
  };
  return v;
}

// One timing of `reps` passes (a pass = the callable `pass`: every launch of the item, back to back) after `warm` warm-up passes.
// Returns the per-pass event times in ms; `wall` (optional, `each` only) the host wall time of a pass.
static std::vector<double> time_passes(const std::string& sync, int warm, int reps, const std::function<void()>& pass,
                                       cudaEvent_t ea, cudaEvent_t eb, std::vector<double>* wall) {
  std::vector<double> ms;
  if (sync == "once") {
    // the pinned harness's structure (axc_runtime_cuda::bench): warm-up passes queued then one wait; timed passes queued back to
    // back, each between its own pair of events; one wait after all of them
    std::vector<cudaEvent_t> evs(2 * reps);
    for (auto& e : evs) CK(cudaEventCreate(&e));
    for (int r = 0; r < warm; r++) pass();
    CK(cudaDeviceSynchronize());
    for (int r = 0; r < reps; r++) { CK(cudaEventRecord(evs[2 * r])); pass(); CK(cudaEventRecord(evs[2 * r + 1])); }
    CK(cudaEventSynchronize(evs[2 * reps - 1]));
    for (int r = 0; r < reps; r++) { float m; CK(cudaEventElapsedTime(&m, evs[2 * r], evs[2 * r + 1])); ms.push_back(m); if (wall) wall->push_back(0); }
    for (auto& e : evs) CK(cudaEventDestroy(e));
    return ms;
  }
  cudaEvent_t es = nullptr;
  if (sync == "each-block") CK(cudaEventCreateWithFlags(&es, cudaEventBlockingSync | cudaEventDisableTiming));
  for (int r = 0; r < warm + reps; r++) {
    const double w0 = now_ms_();
    CK(cudaEventRecord(ea));
    pass();
    CK(cudaEventRecord(eb));
    if (es) { CK(cudaEventRecord(es)); CK(cudaEventSynchronize(es)); }   // the host sleeps here (a blocking-sync event), as the harness does
    CK(cudaEventSynchronize(eb));
    const double w1 = now_ms_();
    float m; CK(cudaEventElapsedTime(&m, ea, eb));
    if (r >= warm) { ms.push_back(m); if (wall) wall->push_back(w1 - w0); }
  }
  if (es) CK(cudaEventDestroy(es));
  return ms;
}
static std::string pass_list(const std::vector<double>& ms) { std::string s; for (double x : ms) s += (s.empty() ? "" : ",") + fmt("%.6f", x); return s; }

// ---- host-side dequantization for the oracle (f32 weights exactly as ggml computes them)
static float half_to_float(unsigned short h) {
  const u32 s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
  float v;
  if (e == 0) v = ldexpf((float)m, -24);
  else if (e == 31) v = m ? NAN : INFINITY;
  else v = ldexpf((float)(m | 1024), (int)e - 25);
  return s ? -v : v;
}
static void deq_q4k(const unsigned char* b, float* y) {
  unsigned short hd, hm; memcpy(&hd, b, 2); memcpy(&hm, b + 2, 2);
  const float d = half_to_float(hd), mn = half_to_float(hm);
  const unsigned char* sc = b + 4; const unsigned char* q = b + 16;
  int is = 0;
  for (int j = 0; j < 256; j += 64) {
    for (int h = 0; h < 2; h++, is++) {
      unsigned char s, m;
      if (is < 4) { s = sc[is] & 63; m = sc[is + 4] & 63; }
      else { s = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4); m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4); }
      const float d1 = d * s, m1 = mn * m;
      for (int l = 0; l < 32; l++) y[j + 32 * h + l] = d1 * (h ? (q[l] >> 4) : (q[l] & 0xF)) - m1;
    }
    q += 32;
  }
}
static void deq_q6k(const unsigned char* b, float* y) {
  const unsigned char* ql = b; const unsigned char* qh = b + 128; const signed char* sc = (const signed char*)b + 192;
  unsigned short hd; memcpy(&hd, b + 208, 2);
  const float d = half_to_float(hd);
  for (int n = 0; n < 256; n += 128) {
    for (int l = 0; l < 32; l++) {
      const int is = l / 16;
      const signed char q1 = (signed char)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
      const signed char q2 = (signed char)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
      const signed char q3 = (signed char)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
      const signed char q4 = (signed char)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
      y[n + l] = d * sc[is + 0] * q1; y[n + l + 32] = d * sc[is + 2] * q2;
      y[n + l + 64] = d * sc[is + 4] * q3; y[n + l + 96] = d * sc[is + 6] * q4;
    }
    ql += 64; qh += 32; sc += 8;
  }
}

static std::vector<float> read_f32(const std::string& path, size_t n) {
  std::vector<float> v(n); FILE* f = fopen(path.c_str(), "rb");
  if (!f || fread(v.data(), 4, n, f) != n) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  fclose(f); return v;
}
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: mv MODEL tensors.txt REFDIR [options]\n"); return 1; }
  const std::string model = argv[1], tlist = argv[2], refdir = argv[3];
  std::string vglob = "*", classes = "", outpath = "", tokenpicks = "", vlist = "";
  std::string sync = "each", cubin = "", entry = "", cubin_geom = "", manifest = "", launch_log = "";
  int reps = 12, warm = 3; bool do_launch = false, list = false, check_only = false;
  for (int i = 4; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--variants") vglob = argv[++i];
    else if (a == "--classes") classes = argv[++i];
    else if (a == "--vlist") vlist = argv[++i];
    else if (a == "--reps") reps = atoi(argv[++i]);
    else if (a == "--out") outpath = argv[++i];
    else if (a == "--token") tokenpicks = argv[++i];
    else if (a == "--launch") do_launch = true;
    else if (a == "--warm") warm = atoi(argv[++i]);
    else if (a == "--sync") sync = argv[++i];
    else if (a == "--cubin") cubin = argv[++i];
    else if (a == "--entry") entry = argv[++i];
    else if (a == "--cubin-geom") cubin_geom = argv[++i];
    else if (a == "--cubin-manifest") manifest = argv[++i];
    else if (a == "--launch-log") launch_log = argv[++i];
    else if (a == "--check-only") check_only = true;
    else if (a == "--list") list = true;
    else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
  }
  if (sync != "each" && sync != "once" && sync != "each-block") { fprintf(stderr, "bad --sync %s (once | each | each-block)\n", sync.c_str()); return 1; }
  if (reps < 1 || warm < 0) { fprintf(stderr, "bad --reps / --warm\n"); return 1; }
  if (!cubin.empty() != !entry.empty() || (!cubin.empty() && cubin_geom.empty())) { fprintf(stderr, "--cubin needs --entry and --cubin-geom LR:TPB\n"); return 1; }
  if (!cubin.empty() && !manifest.empty()) { fprintf(stderr, "--cubin and --cubin-manifest are exclusive\n"); return 1; }
  if (!manifest.empty() && (!tokenpicks.empty() || do_launch)) { fprintf(stderr, "--cubin-manifest replaces --token\n"); return 1; }
  register_variants();
  if (!cubin.empty()) {   // one class, one externally compiled kernel: the only variant
    const int lr = atoi(cubin_geom.c_str()), tpb = cubin_geom.find(':') == std::string::npos ? 0 : atoi(cubin_geom.c_str() + cubin_geom.find(':') + 1);
    if (lr <= 0 || tpb <= 0) { fprintf(stderr, "bad --cubin-geom %s\n", cubin_geom.c_str()); return 1; }
    const int q = entry.find("q4k") != std::string::npos ? 4 : entry.find("q6k") != std::string::npos ? 6 : 0;
    if (!q) { fprintf(stderr, "cannot tell Q4_K from Q6_K in the entry name %s\n", entry.c_str()); return 1; }
    V.clear(); V.push_back(make_cubin_variant("cubin:" + entry, cubin, entry, q, lr, tpb)); vglob = "cubin:*";
  }
  if (list) { for (auto& v : V) printf("%s\n", v.name.c_str()); return 0; }
  if (!vlist.empty()) {  // keep only the variants named in the file (one per line), in table order
    std::map<std::string, int> want; char nm[256];
    FILE* f = fopen(vlist.c_str(), "r"); if (!f) { perror("vlist"); return 1; }
    while (fscanf(f, "%255s", nm) == 1) want[nm] = 1;
    fclose(f);
    std::vector<Variant> U; for (auto& v : V) if (want.count(v.name)) U.push_back(v);
    if (U.size() != want.size()) { fprintf(stderr, "vlist: %zu names, %zu found\n", want.size(), U.size()); return 1; }
    V.swap(U);
  }
  FILE* out = outpath.empty() ? stdout : fopen(outpath.c_str(), "a");

  // tensors: name type K M offset bytes (per-token 2-D Q4_K / Q6_K only), file order
  std::vector<Tn> T;
  {
    FILE* f = fopen(tlist.c_str(), "r"); if (!f) { perror("tensors"); return 1; }
    char name[256], type[32]; int K, M; size_t off, bytes;
    while (fscanf(f, "%255s %31s %d %d %zu %zu", name, type, &K, &M, &off, &bytes) == 6) {
      Tn t; t.name = name; t.q = strcmp(type, "Q4_K") == 0 ? 4 : 6; t.M = M; t.K = K; t.off = off; t.bytes = bytes;
      if (bytes != (size_t)M * (K / 256) * (t.q == 4 ? 144 : 210)) { fprintf(stderr, "size mismatch %s\n", name); return 1; }
      T.push_back(t);
    }
    fclose(f);
  }
  auto in_classes = [&](const Tn& t) {
    if (classes.empty()) return true;
    return (("," + classes + ",").find("," + fmt("Q%d_K:%d:%d", t.q, t.M, t.K) + ",") != std::string::npos);
  };
  { std::vector<Tn> U; for (auto& t : T) if (in_classes(t)) U.push_back(t); T.swap(U); }

  // x: the same vectors the Vulkan experiment used (ref.py: uniform [-1,1), seed 1234+K)
  Ctx c;
  std::map<int, std::vector<float>> xhost, xhost_h;
  for (int K : {4096, 12288}) {
    xhost[K] = read_f32(refdir + "/x_" + std::to_string(K) + ".bin", K);
    std::vector<_Float16> h(K); xhost_h[K].resize(K);
    for (int i = 0; i < K; i++) { h[i] = (_Float16)xhost[K][i]; xhost_h[K][i] = (float)h[i]; }
    float* xd; void* xhd; float* xsd;
    CK(cudaMalloc(&xd, K * 4)); CK(cudaMemcpy(xd, xhost[K].data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&xhd, K * 2)); CK(cudaMemcpy(xhd, h.data(), K * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&xsd, K / 32 * 4));
    c.x[K] = xd; c.xh[K] = xhd; c.xs[K] = xsd;
  }
  CK(cudaMalloc(&c.y, 151936 * 4)); CK(cudaMalloc(&c.out, 64));

  bool need212 = false;
  for (auto& v : V) if (v.repack && fnmatch(vglob.c_str(), v.name.c_str(), 0) == 0) need212 = true;

  // load tensors, compute the f64 oracle on the host from the dequantized f32 weights
  const int fd = open(model.c_str(), O_RDONLY); if (fd < 0) { perror("model"); return 1; }
  size_t total = 0; double t0 = now_ms();
  std::vector<unsigned char> buf;
  for (auto& t : T) {
    buf.resize(t.bytes);
    size_t got = 0;
    while (got < t.bytes) { ssize_t r = pread(fd, buf.data() + got, t.bytes - got, t.off + got); if (r <= 0) { perror("pread"); return 1; } got += r; }
    CK(cudaMalloc(&t.dev, t.bytes + 256));
    CK(cudaMemset((char*)t.dev + t.bytes, 0, 256));
    CK(cudaMemcpy(t.dev, buf.data(), t.bytes, cudaMemcpyHostToDevice));
    const int bs = t.q == 4 ? 144 : 210, bpr = t.K / 256;
    if (t.q == 6 && need212) {
      std::vector<unsigned char> p((size_t)t.M * bpr * 212 + 256, 0);
      for (size_t b = 0; b < (size_t)t.M * bpr; b++) memcpy(&p[b * 212], &buf[b * 210], 210);
      CK(cudaMalloc(&t.dev212, p.size())); CK(cudaMemcpy(t.dev212, p.data(), p.size(), cudaMemcpyHostToDevice));
    }
    t.yref.resize(t.M); t.yref_h.resize(t.M);
    const float* x = xhost[t.K].data(); const float* xh = xhost_h[t.K].data();
#pragma omp parallel for schedule(dynamic, 16)
    for (int r = 0; r < t.M; r++) {
      float w[256]; double s = 0, sh = 0;
      for (int b = 0; b < bpr; b++) {
        const unsigned char* p = buf.data() + ((size_t)r * bpr + b) * bs;
        if (t.q == 4) deq_q4k(p, w); else deq_q6k(p, w);
        for (int k = 0; k < 256; k++) { s += (double)w[k] * (double)x[256 * b + k]; sh += (double)w[k] * (double)xh[256 * b + k]; }
      }
      t.yref[r] = s; t.yref_h[r] = sh;
    }
    total += t.bytes;
  }
  close(fd);
  fprintf(stderr, "loaded %zu tensors, %zu bytes, oracle done in %.1f s\n", T.size(), total, (now_ms() - t0) / 1e3);

  // classes in order of first appearance
  std::vector<std::vector<int>> cls; std::map<std::string, int> cidx;
  for (int i = 0; i < (int)T.size(); i++) {
    std::string k = fmt("Q%d_K:%d:%d", T[i].q, T[i].M, T[i].K);
    if (!cidx.count(k)) { cidx[k] = cls.size(); cls.push_back({}); }
    cls[cidx[k]].push_back(i);
  }
  // cross-check the oracle of the first tensor of each class against gguf-py (ref.py)
  for (auto& g : cls) {
    const Tn& t = T[g[0]];
    std::string p = refdir + fmt("/yref_Q%d_K_%dx%d.bin", t.q, t.M, t.K);
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(out, "{\"exp\":\"oracle_check\",\"tensor\":\"%s\",\"status\":\"no gguf-py reference file\"}\n", t.name.c_str()); continue; }
    std::vector<double> r(t.M); if (fread(r.data(), 8, t.M, f) != (size_t)t.M) { fprintf(stderr, "short ref\n"); return 1; } fclose(f);
    double num = 0, den = 0; for (int i = 0; i < t.M; i++) { num += (r[i] - t.yref[i]) * (r[i] - t.yref[i]); den += r[i] * r[i]; }
    fprintf(out, "{\"exp\":\"oracle_check\",\"tensor\":\"%s\",\"type\":\"Q%d_K\",\"M\":%d,\"K\":%d,\"rel_diff_vs_gguf_py\":%.3e}\n", t.name.c_str(), t.q, t.M, t.K, sqrt(num / den));
  }
  fflush(out);

  cudaEvent_t ea, eb; CK(cudaEventCreate(&ea)); CK(cudaEventCreate(&eb));
  std::vector<float> yh(151936);
  auto check = [&](const Variant& v, const Tn& t, double& err, double& err_h) {
    CK(cudaMemset(c.y, 0xFF, t.M * 4));  // NaN: an unwritten row fails the oracle
    v.launch(t, c);
    CK(cudaMemcpy(yh.data(), c.y, t.M * 4, cudaMemcpyDeviceToHost));
    double n1 = 0, d1 = 0, n2 = 0, d2 = 0;
    for (int i = 0; i < t.M; i++) {
      n1 += (yh[i] - t.yref[i]) * (yh[i] - t.yref[i]); d1 += t.yref[i] * t.yref[i];
      n2 += (yh[i] - t.yref_h[i]) * (yh[i] - t.yref_h[i]); d2 += t.yref_h[i] * t.yref_h[i];
    }
    err = sqrt(n1 / d1); err_h = sqrt(n2 / d2);
    if (!(err == err)) err = 1e30;
    if (!(err_h == err_h)) err_h = 1e30;
  };

  if (tokenpicks.empty() && !do_launch && manifest.empty()) {
    for (auto& v : V) {
      if (fnmatch(vglob.c_str(), v.name.c_str(), 0) != 0) continue;
      for (auto& g : cls) {
        const Tn& t0_ = T[g[0]];
        if (v.q != 0 && v.q != t0_.q) continue;
        size_t bytes = 0; for (int i : g) bytes += T[i].bytes;
        double emax = 0, emax_h = 0;
        if (v.q != 0) for (int i : g) { double e, eh; check(v, T[i], e, eh); emax = std::max(emax, e); emax_h = std::max(emax_h, eh); }
        // The oracle gates the timing (M2 stage C: a kernel that fails it is never timed). The legacy mode only reports it.
        const bool gate_oracle = sync != "each" || !cubin.empty();
        if (gate_oracle && v.q != 0 && !((v.f16 ? emax_h : emax) <= 1e-5)) { fprintf(stderr, "%s: normwise error %.3e above 1e-5 (or NaN); not timed\n", v.name.c_str(), v.f16 ? emax_h : emax); return 1; }
        if (check_only) { fprintf(out, "{\"exp\":\"check_only\",\"variant\":\"%s\",\"type\":\"Q%d_K\",\"M\":%d,\"K\":%d,\"tensors\":%zu,\"err_max\":%.3e}\n", v.name.c_str(), t0_.q, t0_.M, t0_.K, g.size(), emax); fflush(out); continue; }
        std::vector<double> ms = time_passes(sync, warm, reps, [&]() { for (int i : g) v.launch(T[i], c); }, ea, eb, nullptr);
        CK(cudaGetLastError());
        const double m = med(ms), b = *std::min_element(ms.begin(), ms.end()), w = *std::max_element(ms.begin(), ms.end());
        // f16-x variants are judged against the oracle fed the same rounded x; err_vs_f32x is reported too
        const double judged = v.f16 ? emax_h : emax;
        fprintf(out, "{\"build\":\"" BUILD "\",\"abl\":" "%d" ",\"exp\":\"%s\",\"variant\":\"%s\",\"type\":\"Q%d_K\",\"M\":%d,\"K\":%d,\"tensors\":%zu,\"bytes\":%zu,"
                     "\"layout\":\"%s\",\"x\":\"%s\",\"err_max\":%.3e,\"err_max_vs_f16x_oracle\":%.3e,\"accurate_1e-5\":%s,"
                     "\"samples\":%d,\"ms_median\":%.5f,\"ms_best\":%.5f,\"ms_worst\":%.5f,\"gbps_median\":%.2f,\"gbps_best\":%.2f,\"gbps_worst\":%.2f,"
                     "\"sync\":\"%s\",\"warm\":%d,\"pass_ms\":[%s]}\n",
                ABL, v.q == 0 ? "read" : "matvec", v.name.c_str(), t0_.q, t0_.M, t0_.K, g.size(), bytes,
                v.repack ? "pad212" : "gguf", v.f16 ? "f16" : "f32", emax, emax_h,
                v.q == 0 ? "null" : (judged <= 1e-5 ? "true" : "false"),
                (int)ms.size(), m, b, w, bytes / 1e6 / m, bytes / 1e6 / b, bytes / 1e6 / w, sync.c_str(), warm, pass_list(ms).c_str());
        fflush(out);
      }
    }
  }

  if (!tokenpicks.empty() || !manifest.empty()) {
    // One whole token's worth of weights: every tensor once, in file order, each with the variant picked for its class (--token), or
    // (M2 stage C, pass C) the launches of a manifest of the pinned harness's pass, in the manifest's order: one line per launch,
    // `tensor-name cubin-path entry LR TPB`. Timed by cudaEvents and by the host clock (first launch to the end of the wait).
    std::vector<std::pair<Tn*, const Variant*>> L;
    std::vector<Variant> mv_variants;   // owned here for the manifest: pointers into it stay valid (reserved)
    std::string what = tokenpicks;
    if (!tokenpicks.empty()) {
      std::map<std::string, const Variant*> pick;
      FILE* f = fopen(tokenpicks.c_str(), "r"); if (!f) { perror("picks"); return 1; }
      char k[64], vn[128];
      while (fscanf(f, "%63s %127s", k, vn) == 2) {
        for (auto& v : V) if (v.name == vn) pick[k] = &v;
        if (!pick.count(k)) { fprintf(stderr, "unknown variant %s\n", vn); return 1; }
      }
      fclose(f);
      for (auto& t : T) {
        std::string key = fmt("Q%d_K:%d:%d", t.q, t.M, t.K);
        if (!pick.count(key)) { fprintf(stderr, "no pick for %s\n", key.c_str()); return 1; }
        L.push_back({&t, pick[key]});
      }
    } else {
      what = manifest;
      std::map<std::string, Tn*> byname; for (auto& t : T) byname[t.name] = &t;
      FILE* f = fopen(manifest.c_str(), "r"); if (!f) { perror("manifest"); return 1; }
      struct Line { std::string tensor, path, entry; int lr, tpb; };
      std::vector<Line> lines; char a[256], b2[1024], e[256]; int lr, tpb;
      while (fscanf(f, "%255s %1023s %255s %d %d", a, b2, e, &lr, &tpb) == 5) lines.push_back({a, b2, e, lr, tpb});
      fclose(f);
      mv_variants.reserve(lines.size());
      for (auto& l : lines) {
        if (!byname.count(l.tensor)) { fprintf(stderr, "manifest: tensor %s is not in the tensor list\n", l.tensor.c_str()); return 1; }
        Tn* t = byname[l.tensor];
        mv_variants.push_back(make_cubin_variant("cubin:" + l.entry, l.path, l.entry, t->q, l.lr, l.tpb));
        L.push_back({t, &mv_variants.back()});
      }
      // the manifest is the harness's pass C: every tensor of the list once, in file order
      if (L.size() != T.size()) { fprintf(stderr, "manifest: %zu launches, the tensor list has %zu tensors\n", L.size(), T.size()); return 1; }
      for (size_t i = 0; i < L.size(); i++) if (L[i].first != &T[i]) { fprintf(stderr, "manifest: launch %zu is %s, the file order has %s\n", i, L[i].first->name.c_str(), T[i].name.c_str()); return 1; }
    }
    size_t bytes = 0; double emax = 0;
    for (auto& l : L) {
      bytes += l.first->bytes;
      if (l.second->q == 0) continue;  // streaming read: nothing to check
      double e, eh; check(*l.second, *l.first, e, eh); emax = std::max(emax, l.second->f16 ? eh : e);
    }
    if (sync != "each" || !manifest.empty()) {
      if (!(emax <= 1e-5)) { fprintf(stderr, "token pass: normwise error %.3e above 1e-5 (or NaN); not timed\n", emax); return 1; }
    }
    // the launch log: the sequence of the first pass that runs (with --check-only: one untimed pass), as launched
    std::vector<std::string> log; bool logged = false;
    auto pass = [&]() {
      if (!launch_log.empty() && !logged) g_log = &log;
      for (auto& l : L) l.second->launch(*l.first, c);
      if (g_log) { g_log = nullptr; logged = true; }
    };
    auto write_log = [&]() -> bool {
      if (launch_log.empty()) return true;
      FILE* lf = fopen(launch_log.c_str(), "w"); if (!lf) { perror("launch log"); return false; }
      for (size_t i = 0; i < log.size(); i++) fprintf(lf, "%zu %s\n", i, log[i].c_str());
      fclose(lf); return true;
    };
    if (check_only) {
      pass(); CK(cudaDeviceSynchronize()); CK(cudaGetLastError());
      if (!write_log()) return 1;
      fprintf(out, "{\"exp\":\"check_only\",\"picks\":\"%s\",\"tensors\":%zu,\"err_max\":%.3e,\"launches_logged\":%zu}\n", what.c_str(), T.size(), emax, log.size()); fflush(out); return 0;
    }
    std::vector<double> wall;
    std::vector<double> ms = time_passes(sync, warm, reps, pass, ea, eb, &wall);
    if (!write_log()) return 1;
    const double m = med(ms), b = *std::min_element(ms.begin(), ms.end()), wm = med(wall), wb = *std::min_element(wall.begin(), wall.end());
    fprintf(out, "{\"exp\":\"token_pass\",\"picks\":\"%s\",\"tensors\":%zu,\"bytes\":%zu,\"err_max\":%.3e,\"samples\":%d,"
                 "\"event_ms_median\":%.4f,\"event_ms_best\":%.4f,\"event_ms_worst\":%.4f,\"wall_ms_median\":%.4f,\"wall_ms_best\":%.4f,"
                 "\"gbps_median\":%.2f,\"gbps_best\":%.2f,\"sync\":\"%s\",\"warm\":%d,\"pass_ms\":[%s]}\n",
            what.c_str(), T.size(), bytes, emax, (int)ms.size(), m, b, *std::max_element(ms.begin(), ms.end()), wm, wb, bytes / 1e6 / m, bytes / 1e6 / b,
            sync.c_str(), warm, pass_list(ms).c_str());
    fflush(out);
  }

  if (do_launch) {
    // Cost of a small kernel launch: b[i] = a[i] + 1 over 4096 elements, chained through two
    // buffers (each launch reads what the previous one wrote), N launches then one sync.
    u32 *a, *b2; CK(cudaMalloc(&a, 4096 * 4)); CK(cudaMalloc(&b2, 4096 * 4));
    for (int n : {327, 580, 5800}) {
      std::vector<double> ms, wall, rec; bool ok = true;
      for (int r = 0; r < warm + reps; r++) {
        CK(cudaMemset(a, 0, 4096 * 4)); CK(cudaDeviceSynchronize());
        const double w0 = now_ms();
        CK(cudaEventRecord(ea));
        for (int i = 0; i < n; i++) { if (i & 1) inc<<<64, 64>>>(b2, a, 4096); else inc<<<64, 64>>>(a, b2, 4096); }
        const double wr = now_ms();
        CK(cudaEventRecord(eb)); CK(cudaEventSynchronize(eb));
        const double w1 = now_ms();
        float m; CK(cudaEventElapsedTime(&m, ea, eb));
        u32 res[2]; CK(cudaMemcpy(res, (n & 1) ? b2 : a, 8, cudaMemcpyDeviceToHost));
        if (res[0] != (u32)n || res[1] != (u32)n) ok = false;
        if (r >= warm) { ms.push_back(m); wall.push_back(w1 - w0); rec.push_back(wr - w0); }
      }
      fprintf(out, "{\"exp\":\"launch\",\"launches\":%d,\"chain_value_ok\":%s,\"samples\":%d,\"event_us_per_launch_median\":%.3f,\"event_us_per_launch_best\":%.3f,"
                   "\"wall_us_per_launch_median\":%.3f,\"wall_us_per_launch_best\":%.3f,\"host_enqueue_us_per_launch_median\":%.3f,\"event_ms_median\":%.4f,\"wall_ms_median\":%.4f}\n",
              n, ok ? "true" : "false", (int)ms.size(), med(ms) * 1e3 / n, *std::min_element(ms.begin(), ms.end()) * 1e3 / n,
              med(wall) * 1e3 / n, *std::min_element(wall.begin(), wall.end()) * 1e3 / n, med(rec) * 1e3 / n, med(ms), med(wall));
      fflush(out);
    }
  }
  return 0;
}
