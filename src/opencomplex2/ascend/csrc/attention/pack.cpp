#include "kernel_operator.h"
using namespace AscendC;
class GuardPack {
    static constexpr uint32_t H = 16, D = 64, ROWS = 128, T = 8192;
    TBuf<TPosition::VECCALC> input, values, zero, accum, bits, tmp, result, metadata;
    TPipe *pipe;
    int32_t ready[2], reuse[2];
    bool pending[2] = {false, false};
    template <HardEvent E> __aicore__ inline void Sync() {
        auto id = pipe->FetchEventID(E);
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }
    template <typename U>
    __aicore__ inline void Check(LocalTensor<U> src, uint32_t n, float bound) {
        auto f = values.Get<float>();
        uint32_t rounded = (n + 63) / 64 * 64;
        if (n < T) {
            Duplicate(f, 0.0f, rounded);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (sizeof(U) == 4)
            Adds(f, src, 0.0f, n);
        else
            Cast(f, src, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Abs(f, f, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits.Get<uint8_t>(), f, bound, CMPMODE::LE, rounded);
        PipeBarrier<PIPE_V>();
        Select(f, bits.Get<uint8_t>(), zero.Get<float>(), 1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
               rounded);
        PipeBarrier<PIPE_V>();
        Max(accum.Get<float>(), accum.Get<float>(), f, rounded);
        PipeBarrier<PIPE_V>();
    }
    template <typename U> __aicore__ inline void Scan(uint64_t addr, uint64_t n) {
        GlobalTensor<U> src;
        src.SetGlobalBuffer((__gm__ U *)addr, n);
        for (uint64_t off = (uint64_t)GetBlockIdx() * T; off < n;
             off += (uint64_t)GetBlockNum() * T) {
            uint32_t count = n - off < T ? static_cast<uint32_t>(n - off) : T;
            auto ub = input.Get<U>();
            DataCopyPad(ub, src[off],
                        DataCopyExtParams{1, static_cast<uint32_t>(count * sizeof(U)), 0, 0, 0},
                        DataCopyPadExtParams<U>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_V>();
            Check(ub, count, 3.4028234663852886e38f);
            Sync<HardEvent::V_MTE2>(); // next scan cannot overwrite an in-flight Cast source
        }
    }

  public:
    __aicore__ inline void Run(TPipe *p, GM_ADDR descriptors, GM_ADDR flag, uint64_t records) {
        pipe = p;
        pipe->InitBuffer(input, 2 * T * sizeof(bfloat16_t));
        pipe->InitBuffer(values, T * 4);
        pipe->InitBuffer(zero, T * 4);
        pipe->InitBuffer(accum, T * 4);
        pipe->InitBuffer(bits, T / 8);
        pipe->InitBuffer(tmp, 512);
        pipe->InitBuffer(result, 32);
        pipe->InitBuffer(metadata, 512);
        Duplicate(zero.Get<float>(), 0.0f, T);
        Duplicate(accum.Get<float>(), 0.0f, T);
        PipeBarrier<PIPE_V>();
        for (uint32_t b = 0; b < 2; b++) {
            ready[b] = pipe->AllocEventID<HardEvent::MTE2_V>();
            reuse[b] = pipe->AllocEventID<HardEvent::MTE3_MTE2>();
        }
        GlobalTensor<uint64_t> desc;
        desc.SetGlobalBuffer((__gm__ uint64_t *)descriptors, records * 8);
        uint32_t bank = 0;
        for (uint64_t base = 0; base < records; base += 8) {
            uint32_t count = records - base < 8 ? static_cast<uint32_t>(records - base) : 8;
            Sync<HardEvent::S_MTE2>();
            auto md = metadata.Get<uint64_t>();
            DataCopyPad(md, desc[base * 8], DataCopyExtParams{1, count * 64, 0, 0, 0},
                        DataCopyPadExtParams<uint64_t>{false, 0, 0, 0});
            Sync<HardEvent::MTE2_S>();
            for (uint32_t rec = 0; rec < count; rec++) {
                uint64_t srcaddr = md.GetValue(rec * 8), dstaddr = md.GetValue(rec * 8 + 1),
                         rows = md.GetValue(rec * 8 + 2), mode = md.GetValue(rec * 8 + 3),
                         bounded = md.GetValue(rec * 8 + 4);
                if (mode) {
                    for (uint32_t b = 0; b < 2; b++)
                        if (pending[b]) {
                            WaitFlag<HardEvent::MTE3_MTE2>(reuse[b]);
                            pending[b] = false;
                        }
                    if (mode == 1)
                        Scan<bfloat16_t>(srcaddr, rows);
                    else
                        Scan<float>(srcaddr, rows);
                    continue;
                }
                uint64_t tiles = (rows + ROWS - 1) / ROWS;
                GlobalTensor<bfloat16_t> src, dst;
                src.SetGlobalBuffer((__gm__ bfloat16_t *)srcaddr, rows * H * D);
                dst.SetGlobalBuffer((__gm__ bfloat16_t *)dstaddr, rows * H * D);
                for (uint64_t task = GetBlockIdx(); task < H * tiles; task += GetBlockNum()) {
                    uint64_t tile = task % tiles, h = task / tiles, start = tile * ROWS;
                    uint32_t nr = rows - start < ROWS ? static_cast<uint32_t>(rows - start) : ROWS;
                    if (pending[bank]) {
                        WaitFlag<HardEvent::MTE3_MTE2>(reuse[bank]);
                        pending[bank] = false;
                    }
                    auto ub = input.Get<bfloat16_t>()[bank * T];
                    DataCopyPad(
                        ub, src[(start * H + h) * D],
                        DataCopyExtParams{static_cast<uint16_t>(nr), D * 2, (H - 1) * D * 2, 0, 0},
                        DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                    SetFlag<HardEvent::MTE2_V>(ready[bank]);
                    WaitFlag<HardEvent::MTE2_V>(ready[bank]);
                    Check(ub, nr * D, bounded ? 16.0f : 3.4028234663852886e38f);
                    Sync<HardEvent::V_MTE3>();
                    DataCopyPad(dst[(h * rows + start) * D], ub,
                                DataCopyExtParams{1, nr * D * 2, 0, 0, 0});
                    SetFlag<HardEvent::MTE3_MTE2>(reuse[bank]);
                    pending[bank] = true;
                    bank ^= 1;
                }
            }
        }
        for (uint32_t b = 0; b < 2; b++)
            if (pending[b]) {
                WaitFlag<HardEvent::MTE3_MTE2>(reuse[b]);
                pending[b] = false;
            }
        auto out = result.Get<float>();
        Duplicate(out, 0.0f, 8);
        PipeBarrier<PIPE_V>();
        ReduceMax(out, accum.Get<float>(), tmp.Get<float>(), T);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_MTE3>();
        GlobalTensor<float> flags;
        flags.SetGlobalBuffer((__gm__ float *)flag, GetBlockNum() * 8);
        DataCopyPad(flags[GetBlockIdx() * 8], out, DataCopyExtParams{1, 32, 0, 0, 0});
        Sync<HardEvent::MTE3_S>();
        for (uint32_t b = 0; b < 2; b++) {
            pipe->ReleaseEventID<HardEvent::MTE2_V>(ready[b]);
            pipe->ReleaseEventID<HardEvent::MTE3_MTE2>(reuse[b]);
        }
    }
};
extern "C" __global__ __aicore__ void pivotal_varlen_pack_guard(GM_ADDR descriptors, GM_ADDR flag,
                                                              uint64_t records) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GuardPack op;
    op.Run(&pipe, descriptors, flag, records);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_varlen_pack_guard(uint32_t blocks, void *stream, uint8_t *descriptors,
                                         uint8_t *flag, uint64_t records) {
    pivotal_varlen_pack_guard<<<blocks, nullptr, stream>>>(descriptors, flag, records);
}
#endif
