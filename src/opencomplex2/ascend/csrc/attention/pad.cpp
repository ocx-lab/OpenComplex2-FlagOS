#include "kernel_operator.h"
using namespace AscendC;

// DMA only: BF16/FP16 are copied as 16-bit payloads. No half arithmetic on data.
class SamplePad {
    TPipe *pipe;
    TBuf<TPosition::VECCALC> buffer;
    GlobalTensor<int64_t> descriptor;
    uint32_t bytes;
    template <HardEvent E> __aicore__ inline void Sync() {
        auto id = pipe->FetchEventID(E);
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }
    template <typename T> __aicore__ inline void Copy(GM_ADDR src, GM_ADDR dst, uint32_t entry) {
        uint32_t off = entry * 8;
        uint32_t H = descriptor.GetValue(off), A = descriptor.GetValue(off + 1),
                 B = descriptor.GetValue(off + 2);
        uint32_t AP = descriptor.GetValue(off + 3), BP = descriptor.GetValue(off + 4),
                 step = descriptor.GetValue(off + 5);
        uint32_t nr = descriptor.GetValue(off + 6), nc = descriptor.GetValue(off + 7),
                 units = bytes / sizeof(T);
        uint64_t tasks = (uint64_t)H * nr * nc;
        GlobalTensor<T> input, output;
        input.SetGlobalBuffer((__gm__ T *)src);
        output.SetGlobalBuffer((__gm__ T *)dst);
        auto local = buffer.Get<T>();
        for (uint64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            uint32_t head = task / (nr * nc), rem = task % (nr * nc), row = (rem / nc) * step,
                     col = (rem % nc) * units;
            uint32_t rows = AP - row < step ? AP - row : step,
                     cols = BP - col < units ? BP - col : units;
            uint32_t validRows = row < A ? (A - row < rows ? A - row : rows) : 0,
                     validCols = col < B ? (B - col < cols ? B - col : cols) : 0;
            bool full = validRows == rows && validCols == cols;
            if (!full) {
                if constexpr (sizeof(T) == 1)
                    Duplicate(buffer.Get<int16_t>(), static_cast<int16_t>(257), rows * cols / 2);
                else
                    Duplicate(local, static_cast<T>(0), rows * cols);
                PipeBarrier<PIPE_V>();
            }
            if (validRows && validCols) {
                if (!full)
                    Sync<HardEvent::V_MTE2>();
                uint32_t copied = validCols * sizeof(T), rounded = (copied + 31) / 32 * 32;
                DataCopyExtParams in{static_cast<uint16_t>(validRows), copied,
                                     static_cast<uint32_t>((B - validCols) * sizeof(T)),
                                     static_cast<uint32_t>((cols * sizeof(T) - rounded) / 32), 0};
                DataCopyPadExtParams<T> padding{
                    true, 0, static_cast<uint8_t>((rounded - copied) / sizeof(T)),
                    static_cast<T>(sizeof(T) == 1 ? 1 : 0)};
                DataCopyPad(local, input[((uint64_t)head * A + row) * B + col], in, padding);
                Sync<HardEvent::MTE2_MTE3>();
            } else
                Sync<HardEvent::V_MTE3>();
            DataCopyExtParams out{1, static_cast<uint32_t>(rows * cols * sizeof(T)), 0, 0, 0};
            DataCopyPad(output[((uint64_t)head * AP + row) * BP + col], local, out);
            Sync<HardEvent::MTE3_V>();
            Sync<HardEvent::MTE3_MTE2>(); // Full-copy next tile has no intervening Vector op.
        }
    }

  public:
    __aicore__ inline void Init(TPipe *p, GM_ADDR meta, uint32_t tileBytes) {
        pipe = p;
        bytes = tileBytes;
        pipe->InitBuffer(buffer, bytes);
        descriptor.SetGlobalBuffer((__gm__ int64_t *)meta, 48);
    }
    __aicore__ inline void Run(GM_ADDR q, GM_ADDR ki, GM_ADDR vi, GM_ADDR kj, GM_ADDR vj,
                               GM_ADDR mask, GM_ADDR oq, GM_ADDR oki, GM_ADDR ovi, GM_ADDR okj,
                               GM_ADDR ovj, GM_ADDR omask) {
        Copy<half>(q, oq, 0);
        Copy<half>(ki, oki, 1);
        Copy<half>(vi, ovi, 2);
        Copy<half>(kj, okj, 3);
        Copy<half>(vj, ovj, 4);
        Copy<int8_t>(mask, omask, 5);
    }
};
extern "C" __global__ __aicore__ void pivotal_pad_sample(GM_ADDR q, GM_ADDR ki, GM_ADDR vi,
                                                       GM_ADDR kj, GM_ADDR vj, GM_ADDR mask,
                                                       GM_ADDR oq, GM_ADDR oki, GM_ADDR ovi,
                                                       GM_ADDR okj, GM_ADDR ovj, GM_ADDR omask,
                                                       GM_ADDR meta, uint32_t tileBytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SamplePad op;
    op.Init(&pipe, meta, tileBytes);
    op.Run(q, ki, vi, kj, vj, mask, oq, oki, ovi, okj, ovj, omask);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_pivotal_pad_sample(uint32_t blocks, void *stream, uint8_t *q, uint8_t *ki,
                                        uint8_t *vi, uint8_t *kj, uint8_t *vj, uint8_t *mask,
                                        uint8_t *oq, uint8_t *oki, uint8_t *ovi, uint8_t *okj,
                                        uint8_t *ovj, uint8_t *omask, uint8_t *meta,
                                        uint32_t tileBytes) {
    pivotal_pad_sample<<<blocks, nullptr, stream>>>(q, ki, vi, kj, vj, mask, oq, oki, ovi, okj, ovj,
                                                  omask, meta, tileBytes);
}
#endif
