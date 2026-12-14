#define ASCENDC_CUBE_ONLY
#include "adv_api/activation/softmax.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
using namespace AscendC;
#if !defined(SPLIT_CORE_VEC)
#include "short_cube.h"
#endif
// Share the tile grid across two heads to reduce short-shape tail imbalance.
// Each group keeps separate head accumulator/state; private score banks stay per core.
// Keep NORMAL batch scheduling, specialize only the known one-Mmad shapes.
__aicore__ constexpr MatmulConfig PivotalStaticShape(MatmulConfig cfg, uint32_t m, uint32_t n,
                                                   uint32_t k) {
    cfg.basicM = m;
    cfg.basicN = n;
    cfg.basicK = k;
    cfg.singleCoreM = m;
    cfg.singleCoreN = n;
    cfg.singleCoreK = k;
    cfg.stepM = 1;
    cfg.stepN = 1;
    return cfg;
}
constexpr auto streamBsCfg = PivotalStaticShape(GetNormalConfig(true), 32, 128, 64);
constexpr auto streamBatchCfg = PivotalStaticShape(
    GetNormalConfig(false, false, false, BatchMode::BATCH_LESS_THAN_L1, true, IterateOrder::UNDEF,
                    ScheduleType::INNER_PRODUCT, true, false, BatchOutMode::MULTI_BATCH),
    32, 128, 64);
constexpr auto streamValueCfg = PivotalStaticShape(
    GetNormalConfig(false, false, false, BatchMode::BATCH_LESS_THAN_L1, true, IterateOrder::UNDEF,
                    ScheduleType::INNER_PRODUCT, true, false, BatchOutMode::MULTI_BATCH),
    32, 64, 128);

constexpr auto streamBsValueCfg = PivotalStaticShape(GetNormalConfig(true), 32, 64, 128);

#if !defined(SPLIT_CORE_VEC)
template <typename T> class StreamCube {
    NativeCubeShortG8<T> mm;
    GlobalTensor<T> q, qt, ki, kjt, vi, vjt, p;
    GlobalTensor<float> s1, o1;
    __gm__ uint8_t *scratchBase;
    uint32_t I, K, J, H, head, Ivalid, Kvalid, Jvalid;
    static constexpr uint32_t D = 64, TI = 32, TK = 32, TJ = 128, NB = 8;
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
        uint32_t perHead = (I / TI) * (K / TK),
                 id = GetBlockIdx() + (token % owned) * GetBlockNum();
        head = id / perHead;
        id %= perHead;
        ib = (id / (K / TK)) * TI;
        kb = (id % (K / TK)) * TK;
        jb = (token / owned) * TJ;
    }
    __aicore__ inline void Batch(GlobalTensor<T> a, uint64_t ao, uint32_t as, uint32_t ar,
                                 GlobalTensor<T> b, uint64_t bo, uint32_t bs, uint32_t br,
                                 GlobalTensor<float> c, uint32_t cs, uint32_t cr, uint32_t n,
                                 uint32_t k, bool trans, bool atomic, uint32_t batches) {
        uint32_t first = batches < NB ? batches : NB;
        mm.SetShape(n, k);
        mm.Preload(a, b, ao, bo, as, ar, bs, br, first, trans);
        for (uint32_t x = 0; x < batches; x += NB) {
            uint32_t count = batches - x < NB ? batches - x : NB;
            if (x + NB < batches) {
                uint32_t next = batches - x - NB < NB ? batches - x - NB : NB;
                mm.Preload(a, b, ao + (uint64_t)(x + NB) * as, bo + (uint64_t)(x + NB) * bs, as, ar,
                           bs, br, next, trans);
            }
            mm.Consume(c, (uint64_t)x * cs, cs, cr, count, trans, atomic);
        }
    }
    __aicore__ inline void Score(uint32_t token, uint32_t owned) {
        uint32_t ib, kb, jb;
        Locate(token, owned, ib, kb, jb);
        Bind(token & 1);
        uint32_t ni = Ivalid - ib < TI ? Ivalid - ib : TI, nk = Kvalid - kb < TK ? Kvalid - kb : TK;
        uint32_t pivot = Jvalid - jb < TJ ? Jvalid - jb : TJ;
        pivot = (pivot + 15) / 16 * 16;
        Batch(q, ((uint64_t)head * I * K + (uint64_t)ib * K + kb) * D, D, K * D, kjt,
              ((uint64_t)head * J * K + (uint64_t)jb * K + kb) * D, D, K * D, s1, TJ, TK * TJ,
              pivot, D, true, false, nk);
        Batch(q, ((uint64_t)head * I * K + (uint64_t)ib * K + kb) * D, K * D, D, ki,
              ((uint64_t)head * I * J + (uint64_t)ib * J + jb) * D, J * D, D, s1, TK * TJ, TJ,
              pivot, D, true, true, ni);
        CrossCoreSetFlag<0x2, PIPE_FIX>(token & 1);
    }
    __aicore__ inline void Out(uint32_t token, uint32_t owned) {
        uint32_t ib, kb, jb;
        Locate(token, owned, ib, kb, jb);
        Bind(token & 1);
        uint32_t ni = Ivalid - ib < TI ? Ivalid - ib : TI, nk = Kvalid - kb < TK ? Kvalid - kb : TK;
        uint32_t pivot = Jvalid - jb < TJ ? Jvalid - jb : TJ;
        pivot = (pivot + 15) / 16 * 16;
        Batch(p, 0, TJ, TK * TJ, vjt, ((uint64_t)head * J * K + (uint64_t)jb * K + kb) * D, D,
              K * D, o1, D, TK * D, D, pivot, false, false, nk);
        Batch(p, 0, TK * TJ, TJ, vi, ((uint64_t)head * I * J + (uint64_t)ib * J + jb) * D, J * D, D,
              o1, TK * D, D, D, pivot, false, true, ni);
        CrossCoreSetFlag<0x2, PIPE_FIX>(4 + (token & 1));
    }

  public:
    __aicore__ inline void Run(GM_ADDR qa, GM_ADDR qta, GM_ADDR kia, GM_ADDR kjta, GM_ADDR via,
                               GM_ADDR vjta, GM_ADDR scratch, GM_ADDR ws, GM_ADDR tiling,
                               uint32_t i, uint32_t k, uint32_t j, uint32_t d, uint32_t ti,
                               uint32_t tk, uint32_t tj, uint32_t nb, uint32_t heads, uint32_t iv,
                               uint32_t kv, uint32_t jv, TPipe *pipe) {
        I = i;
        K = k;
        J = j;
        H = heads;
        Ivalid = iv;
        Kvalid = kv;
        Jvalid = jv;
        scratchBase = (__gm__ uint8_t *)scratch;
        mm.Init(pipe);
        q.SetGlobalBuffer((__gm__ T *)qa);
        qt.SetGlobalBuffer((__gm__ T *)qta);
        ki.SetGlobalBuffer((__gm__ T *)kia);
        kjt.SetGlobalBuffer((__gm__ T *)kjta);
        vi.SetGlobalBuffer((__gm__ T *)via);
        vjt.SetGlobalBuffer((__gm__ T *)vjta);
        uint32_t nt = H * (I / TI) * (K / TK), owned = (nt - 1 - GetBlockIdx()) / GetBlockNum() + 1,
                 total = owned * (J / TJ);
        Score(0, owned);
        for (uint32_t token = 0; token < total; token++) {
            if (token + 1 < total)
                Score(token + 1, owned);
            CrossCoreWaitFlag<0x2>(2 + (token & 1));
            Out(token, owned);
        }
        mm.Finish();
        CrossCoreWaitFlag<0x2>(6);
    }
};
#endif

template <typename T> class StreamVector {
    static constexpr uint32_t R = 32;
    TPipe *pipe;
    static constexpr uint32_t PACKET_FLOATS = R * 128 + 128 / 4 + 2 * R * 8;
    TQue<QuePosition::VECIN, 2> packetQ;
    TBuf<TPosition::VECCALC> af, bf, cf, hf, mf, mh, bits, sw, mj, lj, om, ol, nm, nl, wa, wb,
        gatherIdx;
    SoftMaxTiling soft;
    GlobalTensor<float> s1, o1, wag, wbg, acc, state, maximum, sums;
    GlobalTensor<T> p, y;
    GlobalTensor<int8_t> mask;
    uint32_t I, K, J, H, head, headsPerBatch, Norm;
    float scale;
    static constexpr uint32_t D = 64, TI = 32, TK = 32, TJ = 128;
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
        DataCopyPad(dst, state[plane * (uint64_t)H * I * K + row], cp, pd);
    }
    __aicore__ inline void SaveState(uint64_t off, LocalTensor<float> src) {
        uint64_t row = off / 16, plane = (off % 16) / 8;
        (void)src;
        DataCopyExtParams cp{1, R * 4, 0, 0, 0};
        DataCopyPad(state[plane * (uint64_t)H * I * K + row], mf.Get<float>()[plane * R], cp);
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
        uint32_t perHead = (I / TI) * (K / TK),
                 id = GetBlockIdx() / GetTaskRation() + (token % owned) * GetBlockNum();
        head = id / perHead;
        id %= perHead;
        ib = (id / (K / TK)) * TI;
        kb = (id % (K / TK)) * TK;
        jb = (token / owned) * TJ;
    }
    __aicore__ inline void Preload(uint32_t ib, uint32_t kb, uint32_t jb, uint32_t x) {
        auto packet = packetQ.AllocTensor<float>();
        auto ap = packet;
        DataCopyExtParams contiguous{1, R * TJ * 4, 0, 0, 0};
        DataCopyPadExtParams<float> fp{false, 0, 0, 0};
        DataCopyPad(ap, s1[(uint64_t)x * TK * TJ], contiguous, fp);
        DataCopyExtParams mc{1, TJ, 0, 0, 0};
        DataCopyPadExtParams<int8_t> mp{false, 0, 0, 0};
        DataCopyPad(packet[R * TJ].ReinterpretCast<int8_t>(),
                    mask[(uint64_t)(head / headsPerBatch) * I * J + (uint64_t)(ib + x) * J + jb],
                    mc, mp);
        if (jb) {
            uint64_t gr = (uint64_t)head * I * K + (uint64_t)(ib + x) * K + kb;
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
        Preload(ib, kb, jb, first);
        for (uint32_t x = first; x < end; x++) {
            // Two queue slots let MTE2 prepare x+1 while Vector consumes x.
            if (x + 1 < end)
                Preload(ib, kb, jb, x + 1);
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
            for (uint32_t z = 0; z < TK; z += R) {
                uint64_t row = (uint64_t)x * TK + z,
                         globalrow = (uint64_t)head * I * K + (uint64_t)(ib + x) * K + kb + z;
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
                // Preserve finite-mask dense semantics for virtual zero alignment pivots.
                // P is still unnormalized; changing only final l preserves its numerator.
                if (jb + TJ == J && Norm != J) {
                    CompareScalar(mbits, newm, -3.4028234663852886e38f, CMPMODE::NE, R * 8);
                    PipeBarrier<PIPE_V>();
                    Select(newl, mbits, newl, static_cast<float>(static_cast<int32_t>(Norm)),
                           SELMODE::VSEL_TENSOR_SCALAR_MODE, R * 8);
                    PipeBarrier<PIPE_V>();
                }
                Cast(h, c, RoundMode::CAST_ROUND, R * TJ);
                PipeBarrier<PIPE_V>();
                Gather(mf.Get<float>(), newm, gatherIdx.Get<uint32_t>(), 0, R);
                Gather(mf.Get<float>()[R], newl, gatherIdx.Get<uint32_t>(), 0, R);
                StoreReady();
                DataCopy(p[row * TJ], h, R * TJ);
                if (jb + TJ == J) {
                    DataCopyExtParams cp{1, R * sizeof(float), 0, 0, 0};
                    DataCopyPad(maximum[globalrow], mf.Get<float>(), cp);
                    DataCopyPad(sums[globalrow], mf.Get<float>()[R], cp);
                }
                SaveState(globalrow * 16, newm);
                SaveState(globalrow * 16 + 8, newl);
                DataCopy(wag[row * 8], alpha, R * 8);
                DataCopy(wbg[row * 8], newl, R * 8);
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
                uint64_t row = (uint64_t)x * TK + z,
                         globalrow = (uint64_t)head * I * K + (uint64_t)(ib + x) * K + kb + z;
                BeforeLoad();
                DataCopy(a, o1[row * D], R * D);
                DataCopy(beta, wbg[row * 8], R * 8);
                if (jb) {
                    DataCopy(c, acc[globalrow * D], R * D);
                    DataCopy(alpha, wag[row * 8], R * 8);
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
                    DataCopy(y[globalrow * D], h, R * D);
                } else {
                    StoreReady();
                    DataCopy(acc[globalrow * D], a, R * D);
                }
                Stored();
            }
    }

  public:
    __aicore__ inline void Run(GM_ADDR ma, GM_ADDR ya, GM_ADDR aa, GM_ADDR st, GM_ADDR scratch,
                               GM_ADDR softTile, GM_ADDR maxOut, GM_ADDR sumOut, uint32_t i,
                               uint32_t k, uint32_t j, uint32_t d, uint32_t ti, uint32_t tk,
                               uint32_t tj, uint32_t heads, uint32_t hpb, float scaling,
                               uint32_t norm, TPipe *pp) {
        pipe = pp;
        I = i;
        K = k;
        J = j;
        H = heads;
        headsPerBatch = hpb;
        scale = scaling;
        Norm = norm;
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
        mask.SetGlobalBuffer((__gm__ int8_t *)ma, (uint64_t)(H / headsPerBatch) * I * J);
        maximum.SetGlobalBuffer((__gm__ float *)maxOut, (uint64_t)H * I * K);
        sums.SetGlobalBuffer((__gm__ float *)sumOut, (uint64_t)H * I * K);
        y.SetGlobalBuffer((__gm__ T *)ya, (uint64_t)H * I * K * D);
        acc.SetGlobalBuffer((__gm__ float *)aa, (uint64_t)H * I * K * D);
        state.SetGlobalBuffer((__gm__ float *)st, (uint64_t)H * I * K * 2);

        uint32_t nt = H * (I / TI) * (K / TK), core = GetBlockIdx() / GetTaskRation(),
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
__aicore__ inline void
StreamRun(GM_ADDR q, GM_ADDR qt, GM_ADDR ki, GM_ADDR kjt, GM_ADDR vi, GM_ADDR vjt, GM_ADDR mask,
          GM_ADDR y, GM_ADDR acc, GM_ADDR state, GM_ADDR scratch, GM_ADDR ws, GM_ADDR tiles,
          GM_ADDR soft, GM_ADDR maxOut, GM_ADDR sumOut, uint32_t I, uint32_t K, uint32_t J,
          uint32_t D, uint32_t TI, uint32_t TK, uint32_t TJ, uint32_t NB, uint32_t H, uint32_t hpb,
          float scale, uint32_t norm, uint32_t iv, uint32_t kv, uint32_t jv) {
    TPipe pipe;
#if !defined(SPLIT_CORE_VEC)
    if ASCEND_IS_AIC {
        StreamCube<T> op;
        op.Run(q, qt, ki, kjt, vi, vjt, scratch, ws, tiles, I, K, J, D, TI, TK, TJ, NB, H, iv, kv,
               jv, &pipe);
    }
#endif
    if ASCEND_IS_AIV {
        StreamVector<T> op;
        op.Run(mask, y, acc, state, scratch, soft, maxOut, sumOut, I, K, J, D, TI, TK, TJ, H, hpb,
               scale, norm, &pipe);
    }
}
extern "C" __global__ __aicore__ void
pivotal_packed_ragged_stream(GM_ADDR q, GM_ADDR qt, GM_ADDR ki, GM_ADDR kjt, GM_ADDR vi, GM_ADDR vjt,
                           GM_ADDR mask, GM_ADDR y, GM_ADDR acc, GM_ADDR state, GM_ADDR scratch,
                           GM_ADDR ws, GM_ADDR tiles, GM_ADDR soft, GM_ADDR maxOut, GM_ADDR sumOut,
                           uint32_t I, uint32_t K, uint32_t J, uint32_t D, uint32_t TI, uint32_t TK,
                           uint32_t TJ, uint32_t dtype, uint32_t NB, uint32_t H, uint32_t hpb,
                           float scale, uint32_t norm, uint32_t iv, uint32_t kv, uint32_t jv) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (dtype == 0)
        StreamRun<half>(q, qt, ki, kjt, vi, vjt, mask, y, acc, state, scratch, ws, tiles, soft,
                        maxOut, sumOut, I, K, J, D, TI, TK, TJ, NB, H, hpb, scale, norm, iv, kv,
                        jv);
    else
        StreamRun<bfloat16_t>(q, qt, ki, kjt, vi, vjt, mask, y, acc, state, scratch, ws, tiles,
                              soft, maxOut, sumOut, I, K, J, D, TI, TK, TJ, NB, H, hpb, scale, norm,
                              iv, kv, jv);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_pivotal_stream_heads(uint32_t blocks, void *stream, uint8_t *q, uint8_t *qt,
                                          uint8_t *ki, uint8_t *kjt, uint8_t *vi, uint8_t *vjt,
                                          uint8_t *mask, uint8_t *y, uint8_t *acc, uint8_t *state,
                                          uint8_t *scratch, uint8_t *ws, uint8_t *tiles,
                                          uint8_t *soft, uint8_t *maxOut, uint8_t *sumOut,
                                          uint32_t I, uint32_t K, uint32_t J, uint32_t D,
                                          uint32_t TI, uint32_t TK, uint32_t TJ, uint32_t dtype,
                                          uint32_t NB, uint32_t H, uint32_t hpb, float scale,
                                          uint32_t norm, uint32_t iv, uint32_t kv, uint32_t jv) {
    pivotal_packed_ragged_stream<<<blocks, nullptr, stream>>>(
        q, qt, ki, kjt, vi, vjt, mask, y, acc, state, scratch, ws, tiles, soft, maxOut, sumOut, I,
        K, J, D, TI, TK, TJ, dtype, NB, H, hpb, scale, norm, iv, kv, jv);
}
#endif
