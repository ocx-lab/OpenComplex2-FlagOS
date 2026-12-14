#pragma once
// Installed arch2201 limits: L1 384KiB, L0A32KiB, L0B64KiB, L0C128KiB.
template <typename T> class NativeCubeG4 {
    TQue<TPosition::A1, 2> aq;
    TQue<TPosition::B1, 2> bq;
    TQue<TPosition::A2, 2> a2q;
    TQue<TPosition::B2, 2> b2q;
    TBuf<TPosition::CO1> cb;
    LocalTensor<float> c0;
    static constexpr uint32_t M = 32, G = 4;
    uint32_t N, K;
    TPipe *owner;
    int32_t fixId;
    bool fixPending;
    template <HardEvent E> __aicore__ inline void Sync() {
        auto id = owner->FetchEventID(E);
        SetFlag<E>(id);
        WaitFlag<E>(id);
    }
    __aicore__ inline void CopyNZ(LocalTensor<T> dst, GlobalTensor<T> src, uint64_t offset,
                                  uint32_t rows, uint32_t cols, uint32_t batchStride,
                                  uint32_t rowStride, uint32_t count) {
        if (count == 1 || batchStride <= 65535) {
            Nd2NzParams p{static_cast<uint16_t>(count),
                          static_cast<uint16_t>(rows),
                          static_cast<uint16_t>(cols),
                          static_cast<uint16_t>(count == 1 ? 0 : batchStride),
                          static_cast<uint16_t>(rowStride),
                          static_cast<uint16_t>(rows),
                          1,
                          static_cast<uint16_t>(rows * cols)};
            DataCopy(dst, src[offset], p);
        } else
            for (uint32_t b = 0; b < count; b++) {
                Nd2NzParams p{1,
                              static_cast<uint16_t>(rows),
                              static_cast<uint16_t>(cols),
                              0,
                              static_cast<uint16_t>(rowStride),
                              static_cast<uint16_t>(rows),
                              1,
                              0};
                DataCopy(dst[b * rows * cols], src[offset + (uint64_t)b * batchStride], p);
            }
    }
    __aicore__ inline void PrefetchL0(LocalTensor<T> a1, LocalTensor<T> b1, uint32_t batch,
                                      bool trans) {
        auto a2 = a2q.template AllocTensor<T>(), b2 = b2q.template AllocTensor<T>();
        for (uint32_t m = 0; m < M / 16; m++) {
            LoadData2DParams p;
            p.startIndex = m;
            p.repeatTimes = K / 16;
            p.srcStride = M / 16;
            p.dstGap = 0;
            p.ifTranspose = false;
            LoadData(a2[m * 16 * K], a1[batch * M * K], p);
        }
        if (trans) {
            LoadData2DParams p;
            p.startIndex = 0;
            p.repeatTimes = N * K / 256;
            p.srcStride = 1;
            p.dstGap = 0;
            p.ifTranspose = false;
            LoadData(b2, b1[batch * N * K], p);
        } else {
            LoadData2DParams p;
            p.startIndex = 0;
            p.repeatTimes = N * K / 256;
            p.srcStride = 1;
            p.dstGap = 0;
            p.ifTranspose = true;
            LoadData(b2, b1[batch * N * K], p);
        }
        a2q.EnQue(a2);
        b2q.EnQue(b2);
    }
    __aicore__ inline void DrainFix() {
        if (fixPending) {
            WaitFlag<HardEvent::FIX_S>(fixId);
            fixPending = false;
            SetAtomicNone();
        }
    }

  public:
    __aicore__ inline void Finish() { DrainFix(); }
    __aicore__ inline void Init(TPipe *pipe) {
        N = 256;
        K = 64;
        owner = pipe;
        fixPending = false;
        SetAtomicNone();
        pipe->InitBuffer(aq, 2, G * M * 256 * sizeof(T));
        pipe->InitBuffer(bq, 2, G * 64 * 256 * sizeof(T));
        pipe->InitBuffer(a2q, 2, M * 256 * sizeof(T));
        pipe->InitBuffer(b2q, 2, 64 * 256 * sizeof(T));
        pipe->InitBuffer(cb, G * M * 256 * sizeof(float));
        c0 = cb.Get<float>();
    }
    __aicore__ inline void SetShape(uint32_t n, uint32_t k) {
        N = n;
        K = k;
    }
    __aicore__ inline void Preload(GlobalTensor<T> a, GlobalTensor<T> b, uint64_t ao, uint64_t bo,
                                   uint32_t as, uint32_t ar, uint32_t bs, uint32_t br,
                                   uint32_t count, bool trans) {
        auto a1 = aq.template AllocTensor<T>(), b1 = bq.template AllocTensor<T>();
        CopyNZ(a1, a, ao, M, K, as, ar, count);
        // B is already in precisely the NZ layout consumed by PrefetchL0.
        // br is global J here; A operands retain their original ND2NZ path.
        if (trans)
            for (uint32_t x = 0; x < count; x++) {
                DataCopyParams cp{static_cast<uint16_t>(K / 16),
                                  static_cast<uint16_t>(N * 16 * sizeof(T) / 32),
                                  static_cast<uint16_t>((br - N) * 16 * sizeof(T) / 32), 0};
                DataCopy(b1[x * N * K], b[bo + (uint64_t)x * bs], cp);
            }
        else {
            DataCopyParams cp{static_cast<uint16_t>(count),
                              static_cast<uint16_t>(N * K * sizeof(T) / 32),
                              static_cast<uint16_t>((bs - N * K) * sizeof(T) / 32), 0};
            DataCopy(b1, b[bo], cp);
        }
        aq.EnQue(a1);
        bq.EnQue(b1);
    }
    __aicore__ inline void Consume(GlobalTensor<float> c, uint64_t co, uint32_t cs, uint32_t cr,
                                   uint32_t count, bool trans, bool atomic) {
        auto a1 = aq.template DeQue<T>(), b1 = bq.template DeQue<T>();
        PrefetchL0(a1, b1, 0, trans);
        for (uint32_t x = 0; x < count; x++) {
            if (x + 1 < count)
                PrefetchL0(a1, b1, x + 1, trans);
            auto a2 = a2q.template DeQue<T>(), b2 = b2q.template DeQue<T>();
            if (x == 0)
                DrainFix(); // C0 cannot be overwritten until the preceding Fixpipe finishes.
            MmadParams p;
            p.m = M;
            p.n = N;
            p.k = K;
            p.cmatrixInitVal = true;
            p.cmatrixSource = false;
            p.unitFlag = 0;
            Mmad(c0[x * M * N], a2, b2, p);
            a2q.FreeTensor(a2);
            b2q.FreeTensor(b2);
        }
        aq.FreeTensor(a1);
        bq.FreeTensor(b1);
        // Scalar acknowledgments fence current C0 while unrelated next-L1 DMA remains asynchronous.
        Sync<HardEvent::M_S>();
        FixpipeParamsV220 p;
        p.nSize = N;
        p.mSize = M;
        p.srcStride = M;
        p.dstStride = cr;
        p.ndNum = count;
        p.srcNdStride = M * N * sizeof(float) / 1024;
        p.dstNdStride = cs;
        p.unitFlag = 0;
        if (atomic)
            SetAtomicAdd<float>();
        else
            SetAtomicNone();
        Fixpipe<float, float, CFG_ROW_MAJOR>(c[co], c0, p);
        fixId = owner->FetchEventID(HardEvent::FIX_S);
        SetFlag<HardEvent::FIX_S>(fixId);
        fixPending = true;
    }
};
