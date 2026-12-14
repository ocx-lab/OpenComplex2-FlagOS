#include "kernel_operator.h"
using namespace AscendC;
// AIV-only geometry + local objective + independent first derivative.
// Packed layout: coordinates[A,3,L], masks[A,L], targets/weights[I,4,L].
// One task owns (i, tile(j,atom)); no atomics. p/r/w remain in UB.
class Geometry {
    TPipe *pipe;
    TBuf<TPosition::VECCALC> storage;
    GlobalTensor<float> cg, tg, cmg, rmg, yg, sg, wg, rg, og, lg, dcg, dtg;
    LocalTensor<float> u;
    uint32_t A, B, L, T, I, K, NT, n, base, i, tile;
    float eps, power, repel, repdist;
    bool grad;
    int eIn, eOut, eDone, eScalar, eReuse, eScalarOut;
    __aicore__ inline LocalTensor<float> v(uint32_t s) { return u[s * T]; }
    __aicore__ inline void sync() { PipeBarrier<PIPE_V>(); }
    __aicore__ inline void read(LocalTensor<float> d, GlobalTensor<float> g, uint64_t at,
                                uint32_t count) {
        SetFlag<HardEvent::V_MTE2>(eReuse);
        WaitFlag<HardEvent::V_MTE2>(eReuse);
        DataCopyPad(d, g[at], DataCopyExtParams{1, count * 4, 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(eIn);
        WaitFlag<HardEvent::MTE2_V>(eIn);
    }
    __aicore__ inline void write(GlobalTensor<float> g, uint64_t at, LocalTensor<float> s,
                                 uint32_t count) {
        SetFlag<HardEvent::V_MTE3>(eOut);
        WaitFlag<HardEvent::V_MTE3>(eOut);
        DataCopyPad(g[at], s, DataCopyExtParams{1, count * 4, 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(eDone);
        WaitFlag<HardEvent::MTE3_V>(eDone);
    }
    // Group adjacent SoA planes in one DMA/event pair. GM strides are bytes;
    // padded UB strides are 32-byte blocks (DataCopyPad rounds each row up).
    __aicore__ inline void read_planes(LocalTensor<float> dst, GlobalTensor<float> src, uint64_t at,
                                       uint16_t planes) {
        SetFlag<HardEvent::V_MTE2>(eReuse);
        WaitFlag<HardEvent::V_MTE2>(eReuse);
        DataCopyPad(dst, src[at],
                    DataCopyExtParams{planes, n * 4, (L - n) * 4, (T - (n + 7) / 8 * 8) / 8, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
        SetFlag<HardEvent::MTE2_V>(eIn);
        WaitFlag<HardEvent::MTE2_V>(eIn);
    }
    __aicore__ inline void write_planes(GlobalTensor<float> dst, uint64_t at,
                                        LocalTensor<float> src, uint16_t planes) {
        SetFlag<HardEvent::V_MTE3>(eOut);
        WaitFlag<HardEvent::V_MTE3>(eOut);
        DataCopyPad(dst[at], src,
                    DataCopyExtParams{planes, n * 4, (T - (n + 7) / 8 * 8) / 8, (L - n) * 4, 0});
        SetFlag<HardEvent::MTE3_V>(eDone);
        WaitFlag<HardEvent::MTE3_V>(eDone);
    }
    __aicore__ inline float scalar(LocalTensor<float> x) {
        SetFlag<HardEvent::V_S>(eScalar);
        WaitFlag<HardEvent::V_S>(eScalar);
        return x.GetValue(0);
    }
    __aicore__ inline float sum(LocalTensor<float> x) {
        ReduceSum(v(S + 31), x, v(S + 32), n);
        return scalar(v(S + 31));
    }
    uint32_t S; // scratch after 5*K cached p/r/w vectors
    __aicore__ inline void norm(LocalTensor<float> dst, LocalTensor<float> x, LocalTensor<float> y,
                                LocalTensor<float> z) {
        auto s = v(S + 15);
        auto tmp = v(S + 16);
        auto a = v(S + 17);
        auto b = v(S + 18);
        Abs(s, x, n);
        Abs(tmp, y, n);
        sync();
        Max(s, s, tmp, n);
        Abs(tmp, z, n);
        sync();
        Max(s, s, tmp, n);
        sync();
        // scale==0 -> 1. Avoid clamp_min: tiny finite coordinates must be preserved.
        auto cmp = v(S + 33).ReinterpretCast<uint8_t>();
        CompareScalar(cmp, s, 0.f, CMPMODE::GT, T);
        sync();
        Select(tmp, cmp, s, 1.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
        sync();
        Div(a, x, tmp, n);
        Div(b, y, tmp, n);
        sync();
        Mul(a, a, a, n);
        Mul(b, b, b, n);
        sync();
        Add(a, a, b, n);
        Div(b, z, tmp, n);
        sync();
        Mul(b, b, b, n);
        sync();
        Add(a, a, b, n);
        sync();
        Sqrt(a, a, n);
        sync();
        Mul(dst, a, s, n);
        sync();
    }
    __aicore__ inline void valid_select(LocalTensor<float> out, LocalTensor<float> src,
                                        float alternate) {
        auto cmp = v(S + 33).ReinterpretCast<uint8_t>();
        CompareScalar(cmp, v(S + 4), 0.f, CMPMODE::GT, T);
        sync();
        Select(out, cmp, src, alternate, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
        sync();
    }
    __aicore__ inline void finite(LocalTensor<float> x) {
        auto ab = v(S + 19);
        auto cmp = v(S + 34).ReinterpretCast<uint8_t>();
        Abs(ab, x, n);
        sync();
        CompareScalar(cmp, ab, 3.402823466e38f, CMPMODE::LE, T);
        sync();
        Select(ab, cmp, v(S + 20), 1.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
        sync();
        Max(v(S + 21), v(S + 21), ab, n);
        sync();
    }

  public:
    __aicore__ inline void Run(TPipe *p, GM_ADDR c, GM_ADDR tr, GM_ADDR cm, GM_ADDR rm, GM_ADDR y,
                               GM_ADDR scale, GM_ADDR weight, GM_ADDR repelThreshold, GM_ADDR out,
                               GM_ADDR loss, GM_ADDR dc, GM_ADDR dt, uint32_t rows, uint32_t aa,
                               uint32_t bb, uint32_t length, uint32_t tileLength, float ep,
                               float pw, float rep, float rd, bool gr) {
        pipe = p;
        A = aa;
        B = bb;
        I = rows;
        L = length;
        T = tileLength;
        K = A * B;
        NT = (L + T - 1) / T;
        S = 5 * K;
        eps = ep;
        power = pw;
        repel = rep;
        repdist = rd;
        grad = gr;
        cg.SetGlobalBuffer((__gm__ float *)c);
        tg.SetGlobalBuffer((__gm__ float *)tr);
        cmg.SetGlobalBuffer((__gm__ float *)cm);
        rmg.SetGlobalBuffer((__gm__ float *)rm);
        yg.SetGlobalBuffer((__gm__ float *)y);
        sg.SetGlobalBuffer((__gm__ float *)scale);
        wg.SetGlobalBuffer((__gm__ float *)weight);
        rg.SetGlobalBuffer((__gm__ float *)repelThreshold);
        og.SetGlobalBuffer((__gm__ float *)out);
        lg.SetGlobalBuffer((__gm__ float *)loss);
        dcg.SetGlobalBuffer((__gm__ float *)dc);
        dtg.SetGlobalBuffer((__gm__ float *)dt);
        // Last 2 vectors: transform[B,12], row masks[B], and scalar dtransform[B,12].
        pipe->InitBuffer(storage, (S + 39) * T * 4);
        u = storage.Get<float>();
        eIn = pipe->AllocEventID<HardEvent::MTE2_V>();
        eOut = pipe->AllocEventID<HardEvent::V_MTE3>();
        eDone = pipe->AllocEventID<HardEvent::MTE3_V>();
        eScalar = pipe->AllocEventID<HardEvent::V_S>();
        eReuse = pipe->AllocEventID<HardEvent::V_MTE2>();
        eScalarOut = pipe->AllocEventID<HardEvent::S_MTE3>();
        for (uint64_t task = GetBlockIdx(); task < (uint64_t)I * NT; task += GetBlockNum()) {
            i = task / NT;
            tile = task % NT;
            base = tile * T;
            n = L - base < T ? L - base : T;
            read(v(S + 35), tg, (uint64_t)i * B * 12, B * 12);
            read(v(S + 36), rmg, i * B, B);
            Duplicate(v(S + 20), 0.f, T);
            Duplicate(v(S + 21), 0.f, T);
            Duplicate(v(S + 3), 3.402823466e38f, T);
            sync();
            // Affine transformation, stable radius, and minimum valid radial scale.
            for (uint32_t a = 0; a < A; a++) {
                read_planes(v(S), cg, (uint64_t)a * 3 * L + base, 3);
                read(v(S + 4), cmg, (uint64_t)a * L + base, n);
                for (uint32_t b = 0; b < B; b++) {
                    auto tm = v(S + 35);
                    auto rm = v(S + 36);
                    float mask = rm.GetValue(b);
                    Muls(v(S + 4), v(S + 4), mask, n);
                    sync();
                    uint32_t k = a * B + b;
                    Adds(v(4 * K + k), v(S + 4), 0.f, n);
                    sync();
                    for (uint32_t d = 0; d < 3; d++) {
                        auto dst = v(k * 3 + d);
                        Muls(dst, v(S), tm.GetValue(b * 12 + d * 4), n);
                        Muls(v(S + 5), v(S + 1), tm.GetValue(b * 12 + d * 4 + 1), n);
                        sync();
                        Add(dst, dst, v(S + 5), n);
                        Muls(v(S + 5), v(S + 2), tm.GetValue(b * 12 + d * 4 + 2), n);
                        sync();
                        Add(dst, dst, v(S + 5), n);
                        sync();
                        Adds(dst, dst, tm.GetValue(b * 12 + d * 4 + 3), n);
                        sync();
                        valid_select(dst, dst, 0.f);
                        finite(dst);
                    }
                    norm(v(3 * K + k), v(k * 3), v(k * 3 + 1), v(k * 3 + 2));
                    Adds(v(S + 5), v(3 * K + k), eps, n);
                    sync();
                    valid_select(v(S + 5), v(S + 5), 3.402823466e38f);
                    Min(v(S + 3), v(S + 3), v(S + 5), n);
                    sync();
                    // Reload col mask because row masks can be zero or non-unit.
                    if (b + 1 < B)
                        read(v(S + 4), cmg, (uint64_t)a * L + base, n);
                }
            }
            auto cmp = v(S + 33).ReinterpretCast<uint8_t>();
            if (K == 1) {
                finite(v(4 * K));
                // One active copy has probability one for every finite power. Keep the
                // same p/r and clamped projection/adjoint; no inverse-weight mixture or
                // second norm is needed. Masked geometry was already selected to zero.
                for (uint32_t d = 0; d < 3; d++)
                    Adds(v(S + 6 + d), v(d), 0.f, n);
                Adds(v(S + 9), v(3 * K), 0.f, n);
                Adds(v(S + 11), v(3 * K), 0.f, n);
                Duplicate(v(S + 10), 1.f, T);
                Duplicate(v(4 * K), 1.f, T);
                sync();
                valid_select(v(4 * K), v(4 * K), 0.f);
                for (uint32_t d = 0; d < 4; d++)
                    finite(v(S + 6 + d));
            } else {
                for (uint32_t d = 0; d < 5; d++)
                    Duplicate(v(S + 6 + d), 0.f, T);
                sync();
                for (uint32_t a = 0; a < A; a++)
                    for (uint32_t b = 0; b < B; b++) {
                        uint32_t k = a * B + b;
                        Adds(v(S + 4), v(4 * K + k), 0.f, n);
                        Adds(v(S + 5), v(3 * K + k), eps, n);
                        sync();
                        Div(v(4 * K + k), v(S + 3), v(S + 5), n);
                        sync();
                        valid_select(v(4 * K + k), v(4 * K + k), 1.f);
                        if (power == 0.f)
                            Duplicate(v(4 * K + k), 1.f, n);
                        else if (power == 2.f)
                            Mul(v(4 * K + k), v(4 * K + k), v(4 * K + k), n);
                        else if (power != 1.f) {
                            Ln(v(4 * K + k), v(4 * K + k), n);
                            sync();
                            Muls(v(4 * K + k), v(4 * K + k), power, n);
                            sync();
                            Exp(v(4 * K + k), v(4 * K + k), n);
                        }
                        sync();
                        Mul(v(4 * K + k), v(4 * K + k), v(S + 4), n);
                        sync();
                        Add(v(S + 10), v(S + 10), v(4 * K + k), n);
                        for (uint32_t d = 0; d < 4; d++) {
                            Mul(v(S + 5), v(4 * K + k), v(d < 3 ? k * 3 + d : 3 * K + k), n);
                            sync();
                            Add(v(S + 6 + d), v(S + 6 + d), v(S + 5), n);
                            sync();
                        }
                    }
                CompareScalar(cmp, v(S + 10), 0.f, CMPMODE::GT, T);
                sync();
                Select(v(S + 10), cmp, v(S + 10), 1.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
                sync();
                for (uint32_t d = 0; d < 4; d++) {
                    Div(v(S + 6 + d), v(S + 6 + d), v(S + 10), n);
                    sync();
                    finite(v(S + 6 + d));
                }
                norm(v(S + 11), v(S + 6), v(S + 7), v(S + 8));
            }
            Maxs(v(S + 12), v(S + 11), 1e-8f, n);
            sync();
            for (uint32_t d = 0; d < 3; d++) {
                Div(v(S + 22 + d), v(S + 6 + d), v(S + 12), n);
                sync();
                Mul(v(S + 25 + d), v(S + 22 + d), v(S + 9), n);
                sync();
                finite(v(S + 25 + d));
            }
            Adds(v(S + 28), v(S + 9), 0.f, n);
            sync();
            write_planes(og, (uint64_t)i * 4 * L + base, v(S + 25), 4);
            // Objective and upstream derivative. Static weights already include normalizer.
            Duplicate(v(S + 38), 0.f, T);
            sync();
            read(v(S + 13), sg, (uint64_t)i * L + base, n);
            read_planes(v(S), yg, (uint64_t)i * 4 * L + base, 4);
            read_planes(v(S + 15), wg, (uint64_t)i * 4 * L + base, 4);
            for (uint32_t d = 0; d < 4; d++) {
                Adds(v(S + 14), v(S + d), 0.f, n);
                Adds(v(S + 4), v(S + 15 + d), 0.f, n);
                sync();
                Div(v(S + 5), v(d < 3 ? S + 25 + d : S + 9), v(S + 13), n);
                sync();
                Sub(v(S + 5), v(S + 5), v(S + 14), n);
                sync();
                // Match where(weight!=0, residual, 0), including masked NaN targets.
                CompareScalar(cmp, v(S + 4), 0.f, CMPMODE::NE, T);
                sync();
                Select(v(S + 5), cmp, v(S + 5), 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
                sync();
                Mul(v(S + 14), v(S + 5), v(S + 4), n);
                sync();
                Mul(v(S + 4), v(S + 14), v(S + 5), n);
                sync();
                Add(v(S + 38), v(S + 38), v(S + 4), n);
                Div(v(S + 14), v(S + 14), v(S + 13), n);
                sync();
                Muls(v(S + 25 + d), v(S + 14), 2.f, n);
                sync();
            }
            if (repel != 0.f) {
                read(v(S + 14), rg, (uint64_t)i * L + base, n);
                Compare(cmp, v(S + 9), v(S + 14), CMPMODE::LT, T);
                sync();
                Muls(v(S + 5), v(S + 9), -1.f, n);
                sync();
                Adds(v(S + 5), v(S + 5), repdist, n);
                sync();
                Muls(v(S + 5), v(S + 5), repel, n);
                sync();
                Select(v(S + 5), cmp, v(S + 5), 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
                sync();
                Add(v(S + 38), v(S + 38), v(S + 5), n);
                sync();
                Duplicate(v(S + 5), -repel, T);
                sync();
                Select(v(S + 5), cmp, v(S + 5), 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
                sync();
                Add(v(S + 28), v(S + 28), v(S + 5), n);
                sync();
            }
            float lossValue = sum(v(S + 38));
            float badValue = sum(v(S + 21));
            v(S + 37).SetValue(0, lossValue);
            v(S + 37).SetValue(1, badValue);
            SetFlag<HardEvent::S_MTE3>(eScalarOut);
            WaitFlag<HardEvent::S_MTE3>(eScalarOut);
            write(lg, task * 2, v(S + 37), 2);
            if (!grad)
                continue;
            // Projection adjoint.
            Duplicate(v(S + 13), 0.f, T);
            sync();
            for (uint32_t d = 0; d < 3; d++) {
                Mul(v(S + 5), v(S + 25 + d), v(S + 22 + d), n);
                sync();
                Add(v(S + 13), v(S + 13), v(S + 5), n);
                sync();
            }
            CompareScalar(cmp, v(S + 11), 1e-8f, CMPMODE::GE, T);
            sync();
            Select(v(S + 14), cmp, v(S + 13), 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
            Div(v(S + 11), v(S + 9), v(S + 12), n);
            sync();
            for (uint32_t d = 0; d < 3; d++) {
                Mul(v(S + 5), v(S + 22 + d), v(S + 14), n);
                sync();
                Sub(v(S + 25 + d), v(S + 25 + d), v(S + 5), n);
                sync();
                Mul(v(S + 25 + d), v(S + 25 + d), v(S + 11), n);
                sync();
            }
            Add(v(S + 29), v(S + 28), v(S + 13), n);
            sync();
            Duplicate(v(S + 37), 0.f, T);
            sync();
            for (uint32_t a = 0; a < A; a++) {
                read_planes(v(S), cg, (uint64_t)a * 3 * L + base, 3);
                for (uint32_t d = 0; d < 3; d++)
                    Duplicate(v(S + 22 + d), 0.f, T);
                sync();
                for (uint32_t b = 0; b < B; b++) {
                    uint32_t k = a * B + b;
                    Div(v(4 * K + k), v(4 * K + k), v(S + 10), n);
                    sync();
                    Duplicate(v(S + 14), 0.f, T);
                    sync();
                    for (uint32_t d = 0; d < 3; d++) {
                        Sub(v(S + 5), v(k * 3 + d), v(S + 6 + d), n);
                        sync();
                        Mul(v(S + 5), v(S + 5), v(S + 25 + d), n);
                        sync();
                        Add(v(S + 14), v(S + 14), v(S + 5), n);
                        sync();
                    }
                    Sub(v(S + 5), v(3 * K + k), v(S + 9), n);
                    sync();
                    Mul(v(S + 5), v(S + 5), v(S + 29), n);
                    sync();
                    Add(v(S + 14), v(S + 14), v(S + 5), n);
                    Adds(v(S + 5), v(3 * K + k), eps, n);
                    sync();
                    Div(v(S + 14), v(S + 14), v(S + 5), n);
                    sync();
                    Muls(v(S + 14), v(S + 14), -power, n);
                    sync();
                    Add(v(S + 14), v(S + 14), v(S + 29), n);
                    sync();
                    CompareScalar(cmp, v(3 * K + k), 0.f, CMPMODE::GT, T);
                    sync();
                    Select(v(S + 12), cmp, v(3 * K + k), 1.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
                    sync();
                    // Preserve unit=p/r before multiplying radial: radial/r can underflow.
                    for (uint32_t d = 0; d < 3; d++) {
                        Div(v(S + 30), v(k * 3 + d), v(S + 12), n);
                        sync();
                        Mul(v(S + 30), v(S + 30), v(S + 14), n);
                        sync();
                        Add(v(S + 30), v(S + 30), v(S + 25 + d), n);
                        sync();
                        Mul(v(S + 30), v(S + 30), v(4 * K + k), n);
                        sync();
                        for (uint32_t x = 0; x < 3; x++) {
                            Muls(v(S + 5), v(S + 30), v(S + 35).GetValue(b * 12 + d * 4 + x), n);
                            sync();
                            Add(v(S + 22 + x), v(S + 22 + x), v(S + 5), n);
                            sync();
                        }
                        // Four disjoint, 32-byte-aligned scalar reduction outputs; wait once.
                        for (uint32_t x = 0; x < 4; x++) {
                            if (x < 3) {
                                Mul(v(S + 5), v(S + 30), v(S + x), n);
                                sync();
                                ReduceSum(v(S + 31)[x * 8], v(S + 5), v(S + 32), n);
                            } else
                                ReduceSum(v(S + 31)[x * 8], v(S + 30), v(S + 32), n);
                            sync();
                        }
                        SetFlag<HardEvent::V_S>(eScalar);
                        WaitFlag<HardEvent::V_S>(eScalar);
                        for (uint32_t x = 0; x < 4; x++) {
                            float z = v(S + 31).GetValue(x * 8);
                            uint32_t at = b * 12 + d * 4 + x;
                            if (A == 1)
                                v(S + 37).SetValue(at, z);
                            else
                                v(S + 37).SetValue(at, v(S + 37).GetValue(at) + z);
                        }
                    }
                }
                write_planes(dcg, ((uint64_t)i * A + a) * 3 * L + base, v(S + 22), 3);
            }
            SetFlag<HardEvent::S_MTE3>(eScalarOut);
            WaitFlag<HardEvent::S_MTE3>(eScalarOut);
            write(dtg, task * B * 12, v(S + 37), B * 12);
        }
        pipe->ReleaseEventID<HardEvent::MTE2_V>(eIn);
        pipe->ReleaseEventID<HardEvent::V_MTE3>(eOut);
        pipe->ReleaseEventID<HardEvent::MTE3_V>(eDone);
        pipe->ReleaseEventID<HardEvent::V_S>(eScalar);
        pipe->ReleaseEventID<HardEvent::V_MTE2>(eReuse);
        pipe->ReleaseEventID<HardEvent::S_MTE3>(eScalarOut);
    }
};
extern "C" __global__ __aicore__ void oc_geometry(GM_ADDR c, GM_ADDR tr, GM_ADDR cm, GM_ADDR rm,
                                                  GM_ADDR y, GM_ADDR s, GM_ADDR w, GM_ADDR r,
                                                  GM_ADDR o, GM_ADDR l, GM_ADDR dc, GM_ADDR dt,
                                                  uint32_t i, uint32_t a, uint32_t b, uint32_t n,
                                                  uint32_t tile, float eps, float power,
                                                  float repel, float repdist, bool grad) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe p;
    Geometry op;
    op.Run(&p, c, tr, cm, rm, y, s, w, r, o, l, dc, dt, i, a, b, n, tile, eps, power, repel,
           repdist, grad);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_geometry(uint32_t blocks, void *stream, uint8_t *c, uint8_t *tr, uint8_t *cm,
                                uint8_t *rm, uint8_t *y, uint8_t *s, uint8_t *w, uint8_t *r,
                                uint8_t *o, uint8_t *l, uint8_t *dc, uint8_t *dt, uint32_t i,
                                uint32_t a, uint32_t b, uint32_t n, uint32_t tile, float eps,
                                float power, float repel, float repdist, bool grad) {
    oc_geometry<<<blocks, nullptr, stream>>>(c, tr, cm, rm, y, s, w, r, o, l, dc, dt, i, a, b, n,
                                             tile, eps, power, repel, repdist, grad);
}
#endif
