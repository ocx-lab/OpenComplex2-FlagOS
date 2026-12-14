#pragma once
#define ASCENDC_CUBE_ONLY
#include "adv_api/activation/softmax.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
using namespace AscendC;
#if !defined(SPLIT_CORE_VEC)
#if OC_SPLIT_ACCUMULATOR
#include "split_cube.h"
#else
#include "long_cube.h"
#endif
#endif
// GM softmax state stores one scalar per row for max/sum; expand to SDK R-by-8 stats in UB.
// K32-blocked source layout keeps BSNGD ND2NZ row strides below UINT16_MAX.
// Copy helpers also keep all GM/UB transfers on DataCopyPad.
template <typename U>
__aicore__ inline void BlockedLoad(LocalTensor<U> dst, GlobalTensor<U> src, uint32_t n) {
    DataCopyExtParams cp{1, n * static_cast<uint32_t>(sizeof(U)), 0, 0, 0};
    DataCopyPadExtParams<U> pd{false, 0, 0, 0};
    DataCopyPad(dst, src, cp, pd);
}
template <typename U>
__aicore__ inline void BlockedStore(GlobalTensor<U> dst, LocalTensor<U> src, uint32_t n) {
    DataCopyExtParams cp{1, n * static_cast<uint32_t>(sizeof(U)), 0, 0, 0};
    DataCopyPad(dst, src, cp);
}
constexpr auto streamBsCfg =
    GetNormalConfig(true, false, false, BatchMode::BATCH_LESS_THAN_L1, true, IterateOrder::UNDEF,
                    ScheduleType::INNER_PRODUCT, true, false, BatchOutMode::MULTI_BATCH);
constexpr auto streamBatchCfg =
    GetNormalConfig(false, false, false, BatchMode::BATCH_LESS_THAN_L1, true, IterateOrder::UNDEF,
                    ScheduleType::INNER_PRODUCT, true, false, BatchOutMode::MULTI_BATCH);

#if !defined(SPLIT_CORE_VEC)
template <typename T> class StreamCube {
    NativeCubeG4<T> mm;
    GlobalTensor<T> q, qt, ki, kjt, vi, vjt, p;
    GlobalTensor<float> s1, o1;
    __gm__ uint8_t *scratchBase;
    uint32_t I, K, J;
    static constexpr uint32_t D = 64, TI = 32, TK = 32, TJ = 256, NB = 4;
    static constexpr uint64_t S = TI * TK * TJ, Rows = TI * TK,
                              Stride = 6 * S + 4 * Rows * D + 64 * Rows;
    __aicore__ inline void Bind(uint32_t bank) {
        auto base = scratchBase + ((uint64_t)GetBlockIdx() * 2 + bank) * Stride;
        s1.SetGlobalBuffer((__gm__ float *)base, S);
        p.SetGlobalBuffer((__gm__ T *)(base + 4 * S), S);
        o1.SetGlobalBuffer((__gm__ float *)(base + 6 * S), Rows * D);
    }
    __aicore__ inline void Locate(uint32_t token, uint32_t owned, uint32_t &ib, uint32_t &kb,
                                  uint32_t &jb) {
        uint32_t id = GetBlockIdx() + (token % owned) * GetBlockNum();
        ib = (id / (K / TK)) * TI;
        kb = (id % (K / TK)) * TK;
        jb = (token / owned) * TJ;
    }
    __aicore__ inline void Batch(GlobalTensor<T> a, uint64_t ao, uint32_t as, uint32_t ar,
                                 GlobalTensor<T> b, uint64_t bo, uint32_t bs, uint32_t br,
                                 GlobalTensor<float> c, uint32_t cs, uint32_t cr, uint32_t n,
                                 uint32_t k, bool trans, bool atomic) {
        mm.SetShape(n, k);
        mm.Preload(a, b, ao, bo, as, ar, bs, br, NB, trans);
        for (uint32_t x = 0; x < 32; x += NB) {
            if (x + NB < 32)
                mm.Preload(a, b, ao + (uint64_t)(x + NB) * as, bo + (uint64_t)(x + NB) * bs, as, ar,
                           bs, br, NB, trans);
            mm.Consume(c, (uint64_t)x * cs, cs, cr, NB, trans, atomic);
        }
    }
    __aicore__ inline void PreloadPackedK(uint32_t x, uint32_t ib, uint32_t kb, uint32_t jb,
                                          bool score) {
        uint64_t bo = (uint64_t)(kb + x) * J * D + (uint64_t)jb * (score ? 16 : D);
        if (score)
            mm.Preload(qt, kjt, ((uint64_t)((kb + x) / NB) * I + ib) * NB * D, bo, D, NB * D, J * D,
                       J, NB, true);
        else
            mm.Preload(p, vjt, (uint64_t)x * TJ, bo, TJ, TK * TJ, J * D, J, NB, false);
    }
    __aicore__ inline void PackedK(uint32_t ib, uint32_t kb, uint32_t jb, bool score) {
        mm.SetShape(score ? TJ : D, score ? D : TJ);
        PreloadPackedK(0, ib, kb, jb, score);
        for (uint32_t x = 0; x < TK; x += NB) {
            if (x + NB < TK)
                PreloadPackedK(x + NB, ib, kb, jb, score);
            if (score)
                mm.Consume(s1, (uint64_t)x * TJ, TJ, TK * TJ, NB, true, false);
            else
                mm.Consume(o1, (uint64_t)x * D, D, TK * D, NB, false, false);
        }
    }
    __aicore__ inline void Score(uint32_t token, uint32_t owned) {
        uint32_t ib, kb, jb;
        Locate(token, owned, ib, kb, jb);
        Bind(token & 1);
        PackedK(ib, kb, jb, true);
        Batch(q, ((uint64_t)ib * K + kb) * D, K * D, D, ki,
              (uint64_t)ib * J * D + (uint64_t)jb * 16, J * D, J, s1, TK * TJ, TJ, TJ, D, true,
              true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(token & 1);
    }
    __aicore__ inline void Out(uint32_t token, uint32_t owned) {
        uint32_t ib, kb, jb;
        Locate(token, owned, ib, kb, jb);
        Bind(token & 1);
        PackedK(ib, kb, jb, false);
        Batch(p, 0, TK * TJ, TJ, vi, (uint64_t)ib * J * D + (uint64_t)jb * D, J * D, J, o1, TK * D,
              D, D, TJ, false, true);
        CrossCoreSetFlag<0x2, PIPE_FIX>(4 + (token & 1));
    }

  public:
    __aicore__ inline void Run(GM_ADDR qa, GM_ADDR qta, GM_ADDR kia, GM_ADDR kjta, GM_ADDR via,
                               GM_ADDR vjta, GM_ADDR scratch, GM_ADDR ws, GM_ADDR tiling,
                               uint32_t i, uint32_t k, uint32_t j, uint32_t d, uint32_t ti,
                               uint32_t tk, uint32_t tj, uint32_t nb, TPipe *pipe) {
        I = i;
        K = k;
        J = j;
        scratchBase = (__gm__ uint8_t *)scratch;
        mm.Init(pipe);
        q.SetGlobalBuffer((__gm__ T *)qa);
        qt.SetGlobalBuffer((__gm__ T *)qta);
        ki.SetGlobalBuffer((__gm__ T *)kia);
        kjt.SetGlobalBuffer((__gm__ T *)kjta);
        vi.SetGlobalBuffer((__gm__ T *)via);
        vjt.SetGlobalBuffer((__gm__ T *)vjta);
        uint32_t nt = (I / TI) * (K / TK), owned = (nt - 1 - GetBlockIdx()) / GetBlockNum() + 1,
                 total = owned * (J / TJ);
        Score(0, owned);
        for (uint32_t token = 0; token < total; token++) {
            if (token + 1 < total)
                Score(token + 1, owned);
            CrossCoreWaitFlag<0x2>(2 + (token & 1));
            PipeBarrier<PIPE_ALL>();
            Out(token, owned);
            PipeBarrier<PIPE_ALL>();
        }
        mm.Finish();
        CrossCoreWaitFlag<0x2>(6);
    }
};
#endif

template <typename T> class StreamVector {
    static constexpr uint32_t R = 16;
    TPipe *pipe;
    static constexpr uint32_t PACKET_FLOATS = R * 256 + 256 / 4 + 2 * R * 8;
    TQue<QuePosition::VECIN, 2> packetQ;
    TBuf<TPosition::VECCALC> af, bf, cf, hf, mf, mh, bits, sw, mj, lj, om, ol, nm, nl, wa, wb,
        gatherIdx;
    SoftMaxTiling soft;
    GlobalTensor<float> s1, o1, wag, wbg, acc, state, maximum, sums;
    GlobalTensor<T> p, y;
    GlobalTensor<int8_t> mask;
    uint32_t I, K, J, Norm, SaveStats;
    float scale;
    static constexpr uint32_t D = 64, TI = 32, TK = 32, TJ = 256;
    __gm__ uint8_t *scratchBase;
    __aicore__ inline void BeforeLoad() {
        auto e = pipe->FetchEventID(HardEvent::V_MTE2);
        SetFlag<HardEvent::V_MTE2>(e);
        WaitFlag<HardEvent::V_MTE2>(e);
    }
    __aicore__ inline void Loaded() {
        auto e = pipe->FetchEventID(HardEvent::MTE2_V);
        SetFlag<HardEvent::MTE2_V>(e);
        WaitFlag<HardEvent::MTE2_V>(e);
    }
    __aicore__ inline void StoreReady() {
        auto e = pipe->FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(e);
        WaitFlag<HardEvent::V_MTE3>(e);
    }
    __aicore__ inline void Stored() {
        auto e = pipe->FetchEventID(HardEvent::MTE3_V);
        SetFlag<HardEvent::MTE3_V>(e);
        WaitFlag<HardEvent::MTE3_V>(e);
        auto d = pipe->FetchEventID(HardEvent::MTE3_MTE2);
        SetFlag<HardEvent::MTE3_MTE2>(d);
        WaitFlag<HardEvent::MTE3_MTE2>(d);
    }
    __aicore__ inline void LoadState(LocalTensor<float> dst, uint64_t off) {
        uint64_t row = off / 16, plane = (off % 16) / 8;
        DataCopyExtParams cp{1, R * 4, 0, 0, 0};
        DataCopyPadExtParams<float> pd{false, 0, 0, 0};
        DataCopyPad(dst, state[plane * (uint64_t)I * K + row], cp, pd);
    }
    __aicore__ inline void SaveState(uint64_t off, LocalTensor<float> src) {
        uint64_t row = off / 16, plane = (off % 16) / 8;
        auto compact = mf.Get<float>()[plane * R];
        Gather(compact, src, gatherIdx.Get<uint32_t>(), 0, R);
        StoreReady();
        BlockedStore(state[plane * (uint64_t)I * K + row], compact, R);
    }
    __aicore__ inline void BroadcastMul(LocalTensor<float> dst, LocalTensor<float> src,
                                        LocalTensor<float> weight) {
        BinaryRepeatParams rp{1, 1, 0, static_cast<uint8_t>(D / 8), static_cast<uint8_t>(D / 8), 1};
        for (uint32_t d = 0; d < D; d += 64)
            Mul(dst[d], src[d], weight, static_cast<uint64_t>(D - d >= 64 ? 64 : D - d), R, rp);
    }

    __aicore__ inline void Bind(uint32_t bank) {
        uint64_t S = (uint64_t)TI * TK * TJ, rows = (uint64_t)TI * TK,
                 stride = 6 * S + 4 * rows * D + 64 * rows;
        auto base = scratchBase + ((uint64_t)(GetBlockIdx() / GetTaskRation()) * 2 + bank) * stride;
        s1.SetGlobalBuffer((__gm__ float *)base, S);
        p.SetGlobalBuffer((__gm__ T *)(base + 4 * S), S);
        o1.SetGlobalBuffer((__gm__ float *)(base + 6 * S), rows * D);
        wag.SetGlobalBuffer((__gm__ float *)(base + 6 * S + 4 * rows * D), rows * 8);
        wbg.SetGlobalBuffer((__gm__ float *)(base + 6 * S + 4 * rows * D + 32 * rows), rows * 8);
    }
    __aicore__ inline void Locate(uint32_t token, uint32_t owned, uint32_t &ib, uint32_t &kb,
                                  uint32_t &jb) {
        uint32_t id = GetBlockIdx() / GetTaskRation() + (token % owned) * GetBlockNum();
        ib = (id / (K / TK)) * TI;
        kb = (id % (K / TK)) * TK;
        jb = (token / owned) * TJ;
    }
    __aicore__ inline void Preload(uint32_t ib, uint32_t kb, uint32_t jb, uint32_t x, uint32_t z) {
        auto packet = packetQ.AllocTensor<float>();
        auto ap = packet;
        DataCopyExtParams contiguous{1, R * TJ * 4, 0, 0, 0};
        DataCopyPadExtParams<float> fp{false, 0, 0, 0};
        DataCopyPad(ap, s1[((uint64_t)x * TK + z) * TJ], contiguous, fp);
        DataCopyExtParams mc{1, TJ, 0, 0, 0};
        DataCopyPadExtParams<int8_t> mp{false, 0, 0, 0};
        DataCopyPad(packet[R * TJ].ReinterpretCast<int8_t>(), mask[(uint64_t)(ib + x) * J + jb], mc,
                    mp);
        if (jb) {
            uint64_t gr = (uint64_t)(ib + x) * K + kb + z;
            LoadState(packet[R * TJ + TJ / 4], gr * 16);
            LoadState(packet[R * TJ + TJ / 4 + R * 8], gr * 16 + 8);
        }
        packetQ.EnQue(packet);
    }
    __aicore__ inline void Soft(uint32_t token, uint32_t owned) {
        uint32_t ib, kb, jb;
        Locate(token, owned, ib, kb, jb);
        Bind(token & 1);
        CrossCoreWaitFlag<0x2>(token & 1);
        auto a = af.Get<float>(), b = bf.Get<float>(), c = cf.Get<float>();
        auto h = hf.Get<T>();
        auto ml = mf.Get<int8_t>();
        auto mhalf = mh.Get<half>();
        auto mbits = bits.Get<uint8_t>();
        auto maxj = mj.Get<float>(), sumj = lj.Get<float>(), oldm = om.Get<float>(),
             oldl = ol.Get<float>(), newm = nm.Get<float>(), newl = nl.Get<float>(),
             alpha = wa.Get<float>(), beta = wb.Get<float>();

        uint32_t first = GetSubBlockIdx() * (TI / 2), end = first + TI / 2;
        Preload(ib, kb, jb, first, 0);
        for (uint32_t u = first * (TK / R); u < end * (TK / R); u++) {
            uint32_t x = u / (TK / R), z = (u % (TK / R)) * R;
            if (u + 1 < end * (TK / R))
                Preload(ib, kb, jb, (u + 1) / (TK / R), ((u + 1) % (TK / R)) * R);
            auto packet = packetQ.DeQue<float>();
            a = packet;
            ml = packet[R * TJ].ReinterpretCast<int8_t>();
            oldm = om.Get<float>();
            oldl = ol.Get<float>();
            if (jb) {
                Brcb(oldm, packet[R * TJ + TJ / 4], R / 8, {1, 8});
                Brcb(oldl, packet[R * TJ + TJ / 4 + R * 8], R / 8, {1, 8});
                PipeBarrier<PIPE_V>();
            }
            Cast(mhalf, ml, RoundMode::CAST_NONE, TJ);
            PipeBarrier<PIPE_V>();
            UnaryRepeatParams br{1, 1, static_cast<uint8_t>(TJ / 16), 0};
            for (uint32_t t = 0; t < TJ; t += 128)
                Muls(mhalf[t], mhalf[t], static_cast<half>(1),
                     static_cast<uint64_t>(TJ - t >= 128 ? 128 : TJ - t), R, br);
            PipeBarrier<PIPE_V>();
            CompareScalar(mbits, mhalf, static_cast<half>(0), CMPMODE::EQ, R * TJ);
            PipeBarrier<PIPE_V>();
            {
                uint64_t row = (uint64_t)x * TK + z, globalrow = (uint64_t)(ib + x) * K + kb + z;
                Muls(a, a, scale, R * TJ);
                PipeBarrier<PIPE_V>();
                Select(a, mbits, a, -3.4028234663852886e38f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                       R * TJ);
                PipeBarrier<PIPE_V>();
                uint32_t scoreShape[2] = {R, TJ}, statShape[2] = {R, 8};
                a.SetShapeInfo(ShapeInfo(2, scoreShape, DataFormat::ND));
                c.SetShapeInfo(ShapeInfo(2, scoreShape, DataFormat::ND));
                newl.SetShapeInfo(ShapeInfo(2, statShape, DataFormat::ND));
                newm.SetShapeInfo(ShapeInfo(2, statShape, DataFormat::ND));
                oldl.SetShapeInfo(ShapeInfo(2, statShape, DataFormat::ND));
                oldm.SetShapeInfo(ShapeInfo(2, statShape, DataFormat::ND));
                alpha.SetShapeInfo(ShapeInfo(2, statShape, DataFormat::ND));
                // FlashAttention recurrence: store unnormalized exp(score-new_m).
                // Reweight the FP32 accumulator by exp(old_m-new_m), divide only once.
                if (!jb) {
                    auto ft =
                        SoftMaxFlashV2TilingFuncImpl(R, TJ, sizeof(float), sizeof(float),
                                                     sw.Get<uint8_t>().GetSize() / 4, false, true);
                    SoftmaxFlashV2<float, false, false, true, false, SOFTMAX_DEFAULT_CFG>(
                        c, newl, newm, a, alpha, oldl, oldm, sw.Get<uint8_t>(), ft, {R, TJ, R, TJ});
                } else {
                    auto ft =
                        SoftMaxFlashV2TilingFuncImpl(R, TJ, sizeof(float), sizeof(float),
                                                     sw.Get<uint8_t>().GetSize() / 4, true, true);
                    SoftmaxFlashV2<float, true, false, true, false, SOFTMAX_DEFAULT_CFG>(
                        c, newl, newm, a, alpha, oldl, oldm, sw.Get<uint8_t>(), ft, {R, TJ, R, TJ});
                }
                PipeBarrier<PIPE_V>();
                if (jb + TJ == J && Norm != J) {
                    CompareScalar(mbits, newm, -3.4028234663852886e38f, CMPMODE::NE, R * 8);
                    PipeBarrier<PIPE_V>();
                    Select(newl, mbits, newl, static_cast<float>(static_cast<int32_t>(Norm)),
                           SELMODE::VSEL_TENSOR_SCALAR_MODE, R * 8);
                    PipeBarrier<PIPE_V>();
                }
                Cast(h, c, RoundMode::CAST_ROUND, R * TJ);
                PipeBarrier<PIPE_V>();
                StoreReady();
                BlockedStore(p[row * TJ], h, R * TJ);

                SaveState(globalrow * 16, newm);
                SaveState(globalrow * 16 + 8, newl);
                if (SaveStats && jb + TJ == J) {
                    BlockedStore(maximum[globalrow], mf.Get<float>(), R);
                    BlockedStore(sums[globalrow], mf.Get<float>()[R], R);
                }
                BlockedStore(wag[row * 8], alpha, R * 8);
                BlockedStore(wbg[row * 8], newl, R * 8);
                Stored();
            }
            packetQ.FreeTensor(packet);
        }

        CrossCoreSetFlag<0x2, PIPE_MTE3>(2 + (token & 1));
    }
    __aicore__ inline void Merge(uint32_t token, uint32_t owned) {
        uint32_t ib, kb, jb;
        Locate(token, owned, ib, kb, jb);
        Bind(token & 1);
        CrossCoreWaitFlag<0x2>(4 + (token & 1));
        auto a = af.Get<float>(), b = bf.Get<float>(), c = cf.Get<float>();
        auto h = hf.Get<T>();
        auto ml = mf.Get<int8_t>();
        auto mhalf = mh.Get<half>();
        auto mbits = bits.Get<uint8_t>();
        auto maxj = mj.Get<float>(), sumj = lj.Get<float>(), oldm = om.Get<float>(),
             oldl = ol.Get<float>(), newm = nm.Get<float>(), newl = nl.Get<float>(),
             alpha = wa.Get<float>(), beta = wb.Get<float>();

        for (uint32_t x = GetSubBlockIdx() * (TI / 2); x < (GetSubBlockIdx() + 1) * (TI / 2); x++)
            for (uint32_t z = 0; z < TK; z += R) {
                uint64_t row = (uint64_t)x * TK + z, globalrow = (uint64_t)(ib + x) * K + kb + z;
                BeforeLoad();
                DataCopyExtParams cp{1, R * D * 4, 0, 0, 0};
                DataCopyPadExtParams<float> pd{false, 0, 0, 0};
                DataCopyPad(a, o1[row * D], cp, pd);
                BlockedLoad(beta, wbg[row * 8], R * 8);
                if (jb) {
                    BlockedLoad(c, acc[globalrow * D], R * D);
                    BlockedLoad(alpha, wag[row * 8], R * 8);
                }
                Loaded();
                if (jb) {
                    BroadcastMul(c, c, alpha);
                    PipeBarrier<PIPE_V>();
                    Add(a, a, c, R * D);
                    PipeBarrier<PIPE_V>();
                }
                if (jb + TJ == J) {
                    BinaryRepeatParams rp{
                        1, 1, 0, static_cast<uint8_t>(D / 8), static_cast<uint8_t>(D / 8), 1};
                    Div(a, a, beta, static_cast<uint64_t>(D), R, rp);
                    PipeBarrier<PIPE_V>();
                    Cast(h, a, RoundMode::CAST_ROUND, R * D);
                    StoreReady();
                    BlockedStore(y[globalrow * D], h, R * D);
                } else {
                    StoreReady();
                    BlockedStore(acc[globalrow * D], a, R * D);
                }
                Stored();
            }
    }

  public:
    __aicore__ inline void Run(GM_ADDR ma, GM_ADDR ya, GM_ADDR aa, GM_ADDR st, GM_ADDR scratch,
                               GM_ADDR softTile, GM_ADDR maxOut, GM_ADDR sumOut, uint32_t i,
                               uint32_t k, uint32_t j, uint32_t d, uint32_t ti, uint32_t tk,
                               uint32_t tj, float scaling, uint32_t norm, uint32_t saveStats,
                               TPipe *pp) {
        pipe = pp;
        I = i;
        K = k;
        J = j;
        scale = scaling;
        Norm = norm;
        SaveStats = saveStats;
        scratchBase = (__gm__ uint8_t *)scratch;
        auto src = (__gm__ uint32_t *)softTile;
        auto dst = (uint32_t *)&soft;
        for (uint32_t x = 0; x < sizeof(SoftMaxTiling) / 4; x++)
            dst[x] = src[x];
        uint32_t count = R * (TJ > D ? TJ : D);
        pipe->InitBuffer(packetQ, 2, PACKET_FLOATS * 4);
        pipe->InitBuffer(af, R * D * 4);
        pipe->InitBuffer(bf, R * D * 4);
        pipe->InitBuffer(cf, count * 4);
        pipe->InitBuffer(hf, count * 2);
        pipe->InitBuffer(mf, TJ * 2);
        pipe->InitBuffer(mh, R * TJ * 2);
        pipe->InitBuffer(bits, ((R * TJ + 255) / 256) * 32);
        pipe->InitBuffer(sw, 8 * R * TJ + 4096);
        pipe->InitBuffer(mj, R * 32);
        pipe->InitBuffer(lj, R * 32);
        pipe->InitBuffer(om, R * 64);
        pipe->InitBuffer(ol, R * 64);
        pipe->InitBuffer(nm, R * 32);
        pipe->InitBuffer(nl, R * 32);
        pipe->InitBuffer(wa, R * 32);
        pipe->InitBuffer(wb, R * 32);
        pipe->InitBuffer(gatherIdx, R * 4);
        auto indices = gatherIdx.Get<uint32_t>();
        for (uint32_t r = 0; r < R; r++)
            indices.SetValue(r, r * 8 * sizeof(float));
        PipeBarrier<PIPE_ALL>();
        maximum.SetGlobalBuffer((__gm__ float *)maxOut, (uint64_t)I * K);
        sums.SetGlobalBuffer((__gm__ float *)sumOut, (uint64_t)I * K);
        mask.SetGlobalBuffer((__gm__ int8_t *)ma, (uint64_t)I * J);
        y.SetGlobalBuffer((__gm__ T *)ya, (uint64_t)I * K * D);
        acc.SetGlobalBuffer((__gm__ float *)aa, (uint64_t)I * K * D);
        state.SetGlobalBuffer((__gm__ float *)st, (uint64_t)I * K * 2);

        uint32_t nt = (I / TI) * (K / TK), core = GetBlockIdx() / GetTaskRation(),
                 owned = (nt - 1 - core) / GetBlockNum() + 1, total = owned * (J / TJ);
        Soft(0, owned);
        for (uint32_t token = 0; token < total; token++) {
            if (token + 1 < total)
                Soft(token + 1, owned);
            Merge(token, owned);
        }
        CrossCoreSetFlag<0x2, PIPE_MTE3>(6);
    }
};

template <typename T>
__aicore__ inline void StreamRun(GM_ADDR q, GM_ADDR qt, GM_ADDR ki, GM_ADDR kjt, GM_ADDR vi,
                                 GM_ADDR vjt, GM_ADDR mask, GM_ADDR y, GM_ADDR acc, GM_ADDR state,
                                 GM_ADDR scratch, GM_ADDR ws, GM_ADDR tiles, GM_ADDR soft,
                                 GM_ADDR maxOut, GM_ADDR sumOut, uint32_t I, uint32_t K, uint32_t J,
                                 uint32_t D, uint32_t TI, uint32_t TK, uint32_t TJ, uint32_t NB,
                                 float scale, uint32_t norm, uint32_t saveStats) {
    TPipe pipe;
#if !defined(SPLIT_CORE_VEC)
    if ASCEND_IS_AIC {
        StreamCube<T> op;
        op.Run(q, qt, ki, kjt, vi, vjt, scratch, ws, tiles, I, K, J, D, TI, TK, TJ, NB, &pipe);
    }
#endif
    if ASCEND_IS_AIV {
        StreamVector<T> op;
        op.Run(mask, y, acc, state, scratch, soft, maxOut, sumOut, I, K, J, D, TI, TK, TJ, scale,
               norm, saveStats, &pipe);
    }
}
extern "C" __global__ __aicore__ void
OC_LONG_KERNEL(GM_ADDR q, GM_ADDR qt, GM_ADDR ki, GM_ADDR kjt, GM_ADDR vi, GM_ADDR vjt,
               GM_ADDR mask, GM_ADDR y, GM_ADDR acc, GM_ADDR state, GM_ADDR scratch, GM_ADDR ws,
               GM_ADDR tiles, GM_ADDR soft, GM_ADDR maxOut, GM_ADDR sumOut, uint32_t I, uint32_t K,
               uint32_t J, uint32_t D, uint32_t TI, uint32_t TK, uint32_t TJ, uint32_t dtype,
               uint32_t NB, float scale, uint32_t norm, uint32_t saveStats) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (dtype == 0)
        StreamRun<half>(q, qt, ki, kjt, vi, vjt, mask, y, acc, state, scratch, ws, tiles, soft,
                        maxOut, sumOut, I, K, J, D, TI, TK, TJ, NB, scale, norm, saveStats);
    else
        StreamRun<bfloat16_t>(q, qt, ki, kjt, vi, vjt, mask, y, acc, state, scratch, ws, tiles,
                              soft, maxOut, sumOut, I, K, J, D, TI, TK, TJ, NB, scale, norm,
                              saveStats);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_pivotal_stream(uint32_t blocks, void *stream, uint8_t *q, uint8_t *qt,
                                    uint8_t *ki, uint8_t *kjt, uint8_t *vi, uint8_t *vjt,
                                    uint8_t *mask, uint8_t *y, uint8_t *acc, uint8_t *state,
                                    uint8_t *scratch, uint8_t *ws, uint8_t *tiles, uint8_t *soft,
                                    uint8_t *maxOut, uint8_t *sumOut, uint32_t I, uint32_t K,
                                    uint32_t J, uint32_t D, uint32_t TI, uint32_t TK, uint32_t TJ,
                                    uint32_t dtype, uint32_t NB, float scale, uint32_t norm,
                                    uint32_t saveStats) {
    OC_LONG_KERNEL<<<blocks, nullptr, stream>>>(q, qt, ki, kjt, vi, vjt, mask, y, acc, state,
                                                scratch, ws, tiles, soft, maxOut, sumOut, I, K, J,
                                                D, TI, TK, TJ, dtype, NB, scale, norm, saveStats);
}
#endif
