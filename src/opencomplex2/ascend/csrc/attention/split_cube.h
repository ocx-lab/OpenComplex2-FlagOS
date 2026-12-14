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
    int32_t fixId[2];
    bool pending[2], atomicMode;
    uint32_t nextBank;
    static constexpr uint32_t Capacity = 2 * M * 256;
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
    __aicore__ inline void DrainBank(uint32_t bank) {
        if (pending[bank]) {
            WaitFlag<HardEvent::FIX_S>(fixId[bank]);
            pending[bank] = false;
        }
    }
    __aicore__ inline void DrainAll() {
        DrainBank(0);
        DrainBank(1);
    }

  public:
    __aicore__ inline void Finish() {
        DrainAll();
        SetAtomicNone();
        owner->ReleaseEventID<HardEvent::FIX_S>(fixId[0]);
        owner->ReleaseEventID<HardEvent::FIX_S>(fixId[1]);
    }
    __aicore__ inline void Init(TPipe *pipe) {
        N = 256;
        K = 64;
        owner = pipe;
        nextBank = 0;
        atomicMode = false;
        pending[0] = pending[1] = false;
        fixId[0] = owner->AllocEventID<HardEvent::FIX_S>();
        fixId[1] = owner->AllocEventID<HardEvent::FIX_S>();
        SetAtomicNone();
        pipe->InitBuffer(aq, 2, G * M * 256 * sizeof(T));
        pipe->InitBuffer(bq, 2, G * 64 * 256 * sizeof(T));
        pipe->InitBuffer(a2q, 2, M * 256 * sizeof(T));
        pipe->InitBuffer(b2q, 2, 64 * 256 * sizeof(T));
        pipe->InitBuffer(cb, 2 * Capacity * sizeof(float));
        c0 = cb.Get<float>();
    }
    __aicore__ inline void SetShape(uint32_t n, uint32_t k) {
        if (n != N || k != K)
            DrainAll();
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
        if (atomicMode != atomic) {
            DrainAll();
            if (atomic)
                SetAtomicAdd<float>();
            else
                SetAtomicNone();
            atomicMode = atomic;
        }
        auto a1 = aq.template DeQue<T>(), b1 = bq.template DeQue<T>();
        PrefetchL0(a1, b1, 0, trans);
        uint32_t bank = 0, start = 0;
        for (uint32_t x = 0; x < count; x++) {
            if (x + 1 < count)
                PrefetchL0(a1, b1, x + 1, trans);
            auto a2 = a2q.template DeQue<T>(), b2 = b2q.template DeQue<T>();
            if (x % 2 == 0) {
                bank = nextBank;
                nextBank ^= 1;
                start = x;
                DrainBank(bank);
            }
            MmadParams p;
            p.m = M;
            p.n = N;
            p.k = K;
            p.cmatrixInitVal = true;
            p.cmatrixSource = false;
            p.unitFlag = 0;
            Mmad(c0[bank * Capacity + (x - start) * M * N], a2, b2, p);
            a2q.FreeTensor(a2);
            b2q.FreeTensor(b2);
            if (x % 2 == 1 || x + 1 == count) {
                Sync<HardEvent::M_S>();
                FixpipeParamsV220 fp;
                fp.nSize = N;
                fp.mSize = M;
                fp.srcStride = M;
                fp.dstStride = cr;
                fp.ndNum = x - start + 1;
                fp.srcNdStride = M * N * sizeof(float) / 1024;
                fp.dstNdStride = cs;
                fp.unitFlag = 0;
                Fixpipe<float, float, CFG_ROW_MAJOR>(c[co + (uint64_t)start * cs],
                                                     c0[bank * Capacity], fp);
                SetFlag<HardEvent::FIX_S>(fixId[bank]);
                pending[bank] = true;
            }
        }
        aq.FreeTensor(a1);
        bq.FreeTensor(b1);
    }
};
