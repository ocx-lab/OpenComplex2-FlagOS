#include "kernel_operator.h"
using namespace AscendC;
class DomainGuard {
    static constexpr uint32_t TILE = 8192;
    TPipe p;
    TQue<TPosition::VECIN, 2> iq;
    TBuf<TPosition::VECCALC> values, accum, zero, bits, tmp, output;
    GlobalTensor<uint64_t> meta;
    GlobalTensor<float> out;
    uint32_t tensors;
    template <typename T> __aicore__ inline void Scan(uint64_t addr, uint64_t length, float limit) {
        GlobalTensor<T> src;
        src.SetGlobalBuffer((__gm__ T *)addr, length);
        for (uint64_t off = (uint64_t)GetBlockIdx() * TILE; off < length;
             off += (uint64_t)GetBlockNum() * TILE) {
            uint32_t n = length - off < TILE ? length - off : TILE;
            auto in = iq.AllocTensor<T>();
            DataCopyPad(in, src[off],
                        DataCopyExtParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0},
                        DataCopyPadExtParams<T>{false, 0, 0, 0});
            iq.EnQue(in);
            in = iq.DeQue<T>();
            auto f = values.Get<float>();
            uint32_t rounded = (n + 63) / 64 * 64;
            if (n < TILE) {
                Duplicate(f, 0.0f, rounded);
                PipeBarrier<PIPE_V>();
            }
            if constexpr (sizeof(T) == 4)
                Adds(f, in, 0.0f, n);
            else
                Cast(f, in, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Abs(f, f, n);
            PipeBarrier<PIPE_V>();
            CompareScalar(bits.Get<uint8_t>(), f, limit, CMPMODE::LE, rounded);
            PipeBarrier<PIPE_V>();
            Select(f, bits.Get<uint8_t>(), zero.Get<float>(), 1.0f,
                   SELMODE::VSEL_TENSOR_SCALAR_MODE, rounded);
            PipeBarrier<PIPE_V>();
            Max(accum.Get<float>(), accum.Get<float>(), f, rounded);
            PipeBarrier<PIPE_V>();
            iq.FreeTensor(in);
        }
    }

  public:
    __aicore__ inline void Run(GM_ADDR md, GM_ADDR oo, uint32_t count) {
        tensors = count;
        meta.SetGlobalBuffer((__gm__ uint64_t *)md, count * 4);
        out.SetGlobalBuffer((__gm__ float *)oo, GetBlockNum() * 8);
        p.InitBuffer(iq, 2, TILE * 4);
        p.InitBuffer(values, TILE * 4);
        p.InitBuffer(accum, TILE * 4);
        p.InitBuffer(zero, TILE * 4);
        p.InitBuffer(bits, TILE / 8);
        p.InitBuffer(tmp, 512);
        p.InitBuffer(output, 32);
        Duplicate(accum.Get<float>(), 0.0f, TILE);
        Duplicate(zero.Get<float>(), 0.0f, TILE);
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 0; t < tensors; t++) {
            uint64_t addr = meta.GetValue(4 * t), n = meta.GetValue(4 * t + 1),
                     dt = meta.GetValue(4 * t + 2);
            float bound = meta.GetValue(4 * t + 3) ? 16.0f : 3.4028234663852886e38f;
            if (dt == 0)
                Scan<bfloat16_t>(addr, n, bound);
            else if (dt == 1)
                Scan<half>(addr, n, bound);
            else
                Scan<float>(addr, n, bound);
        }
        auto o = output.Get<float>();
        Duplicate(o, 0.0f, 8);
        PipeBarrier<PIPE_V>();
        ReduceMax(o, accum.Get<float>(), tmp.Get<float>(), TILE);
        PipeBarrier<PIPE_V>();
        auto id = p.FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::V_MTE3>(id);
        WaitFlag<HardEvent::V_MTE3>(id);
        DataCopy(out[GetBlockIdx() * 8], o, 8);
    }
};
extern "C" __global__ __aicore__ void pivotal_domain_guard(GM_ADDR meta, GM_ADDR out,
                                                         uint32_t tensors) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    DomainGuard op;
    op.Run(meta, out, tensors);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_domain_guard(uint32_t blocks, void *stream, uint8_t *meta, uint8_t *out,
                                    uint32_t tensors) {
    pivotal_domain_guard<<<blocks, nullptr, stream>>>(meta, out, tensors);
}
#endif
