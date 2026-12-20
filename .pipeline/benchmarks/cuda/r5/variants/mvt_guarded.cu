// R5 spike: mv.cu q4_v32<256, 1, XF> (lines 27-507 of mv.cu, via mv_dev.cu) as a device function behind
// the .axc kernel ABI, built by NVRTC with the runtime's options. Exploratory.
#include <cuda_fp16.h>
typedef unsigned int u32;
typedef unsigned long long u64;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA ERR %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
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
    sc0 = (u32)(((8 * s0) < 64 ? lo >> (8 * s0) : 0)) & 63;        sc1 = (u32)(((8 * s0 + 8) < 64 ? lo >> (8 * s0 + 8) : 0)) & 63;
    m0 = (u32)(((8 * s0 + 32) < 64 ? lo >> (8 * s0 + 32) : 0)) & 63;    m1 = (u32)(((8 * s0 + 40) < 64 ? lo >> (8 * s0 + 40) : 0)) & 63;
  } else {
    u32 a0 = (((8 * (s0 - 4)) < 32 ? h3 >> (8 * (s0 - 4)) : 0)) & 0xFF, a1 = (((8 * (s0 - 3)) < 32 ? h3 >> (8 * (s0 - 3)) : 0)) & 0xFF;
    u32 c0 = (u32)(((8 * (s0 - 4)) < 64 ? lo >> (8 * (s0 - 4)) : 0)) & 0xFF, c1 = (u32)(((8 * (s0 - 3)) < 64 ? lo >> (8 * (s0 - 3)) : 0)) & 0xFF;
    u32 e0 = (u32)(((8 * s0) < 64 ? lo >> (8 * s0) : 0)) & 0xFF, e1 = (u32)(((8 * s0 + 8) < 64 ? lo >> (8 * s0 + 8) : 0)) & 0xFF;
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
FI void q4_v32_body(const u32* __restrict__ w, const void* __restrict__ x, float* __restrict__ y, int M, int K) {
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

extern "C" __global__ void mvt_q4_v32_256(unsigned m, unsigned k, const u32* __restrict__ w, const float* __restrict__ x, float* __restrict__ y) {
  q4_v32_body<256, 1, XF>(w, x, y, (int)m, (int)k);
}
