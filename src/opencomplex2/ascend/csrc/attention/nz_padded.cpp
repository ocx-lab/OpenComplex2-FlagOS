#include "kernel_operator.h"
using namespace AscendC;
// Direct natural H16D64 -> selected long kernel's six GM layouts.
// Zero-filled internal tile padding; every source-backed IEEE16 bit retained.
template <uint32_t G> class PrepareNZ {
    static constexpr uint32_t H = 16, D = 64, R = 64, C = G * D, N = R * C;
    TQue<TPosition::VECIN, 1> inq;
    TQue<TPosition::VECOUT, 1> outq;
    GlobalTensor<uint16_t> src, dst, alternate;
    uint32_t I, K, J, SI, SK, SJ, family, first;
    int32_t zeroEvent;

  public:
    __aicore__ inline void Run(TPipe *pipe, GM_ADDR s, GM_ADDR o, GM_ADDR a, uint32_t i, uint32_t k,
                               uint32_t j, uint32_t pi, uint32_t pk, uint32_t pj, uint32_t f,
                               uint32_t h) {
        SI = i;
        SK = k;
        SJ = j;
        I = pi;
        K = pk;
        J = pj;
        family = f;
        first = h;
        src.SetGlobalBuffer((__gm__ uint16_t *)s);
        dst.SetGlobalBuffer((__gm__ uint16_t *)o);
        if (family == 0)
            alternate.SetGlobalBuffer((__gm__ uint16_t *)a);
        pipe->InitBuffer(inq, 2, N * 2);
        pipe->InitBuffer(outq, 2, N * 2);
        zeroEvent = pipe->AllocEventID<HardEvent::V_MTE2>();
        uint32_t outer = family >= 3 ? K : I, inner = family == 0 ? K : J,
                 nrTiles = (inner + R - 1) / R;
        uint64_t tasks = (uint64_t)outer * nrTiles;
        for (uint64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            uint32_t r = task / nrTiles, col = (task % nrTiles) * R,
                     n = inner - col < R ? inner - col : R;
            uint32_t sourceOuter = family >= 3 ? SK : SI, sourceInner = family == 0 ? SK : SJ;
            uint32_t valid = (r >= sourceOuter || col >= sourceInner)
                                 ? 0
                                 : (sourceInner - col < n ? sourceInner - col : n);
            uint64_t sourceRow =
                family >= 3 ? (uint64_t)col * SK + r : (uint64_t)r * sourceInner + col;
            uint32_t step = family >= 3 ? SK * H * D : H * D;
            auto u = inq.AllocTensor<uint16_t>();
            if (valid < n) {
                auto z = u.ReinterpretCast<half>();
                Duplicate(z, static_cast<half>(0.0f), N);
                SetFlag<HardEvent::V_MTE2>(zeroEvent);
                WaitFlag<HardEvent::V_MTE2>(zeroEvent);
            }
            if (valid)
                DataCopyPad(
                    u, src[sourceRow * H * D + first * D],
                    DataCopyExtParams{static_cast<uint16_t>(valid), C * 2, step * 2 - C * 2, 0, 0},
                    DataCopyPadExtParams<uint16_t>{false, 0, 0, 0});
            inq.EnQue(u);
            u = inq.DeQue<uint16_t>();
            auto v = outq.AllocTensor<uint16_t>();
            if (family == 0) {
                for (uint32_t g = 0; g < G; ++g)
                    Copy(v[g * R * D], u[g * D], D, n,
                         CopyRepeatParams{1, 1, D * 2 / 32, C * 2 / 32});
            } else if (family == 1 || family == 3) {
                for (uint32_t g = 0; g < G; ++g)
                    for (uint32_t db = 0; db < 4; ++db)
                        Copy(v[(g * 4 + db) * R * 16], u[g * D + db * 16], 16, n,
                             CopyRepeatParams{1, 1, 1, C * 2 / 32});
            } else {
                // Values' NZ order is [J16block,D16block,J16,D16].
                for (uint32_t g = 0; g < G; ++g)
                    for (uint32_t jb = 0; jb < n / 16; ++jb)
                        for (uint32_t db = 0; db < 4; ++db)
                            Copy(v[((g * (R / 16) + jb) * 4 + db) * 256],
                                 u[jb * 16 * C + g * D + db * 16], 16, 16,
                                 CopyRepeatParams{1, 1, 1, C * 2 / 32});
            }
            outq.EnQue(v);
            inq.FreeTensor(u);
            v = outq.DeQue<uint16_t>();
            if (family == 0) {
                for (uint32_t g = 0; g < G; ++g) {
                    DataCopyPad(dst[((uint64_t)g * I * K + (uint64_t)r * K + col) * D],
                                v[g * R * D], DataCopyExtParams{1, n * D * 2, 0, 0, 0});
                    DataCopyPad(
                        alternate[((uint64_t)g * I * K + (uint64_t)(col / 4) * I * 4 + r * 4) * D],
                        v[g * R * D],
                        DataCopyExtParams{static_cast<uint16_t>(n / 4), 4 * D * 2, 0,
                                          (I - 1) * 4 * D * 2, 0});
                }
            } else if (family == 1 || family == 3) {
                for (uint32_t g = 0; g < G; ++g)
                    for (uint32_t db = 0; db < 4; ++db) {
                        uint64_t offset = ((uint64_t)g * outer * J + (uint64_t)r * J) * D +
                                          (uint64_t)db * J * 16 + (uint64_t)col * 16;
                        DataCopyPad(dst[offset], v[(g * 4 + db) * R * 16],
                                    DataCopyExtParams{1, n * 16 * 2, 0, 0, 0});
                    }
            } else {
                for (uint32_t g = 0; g < G; ++g) {
                    uint64_t offset =
                        ((uint64_t)g * outer * J + (uint64_t)r * J + (uint64_t)col) * D;
                    DataCopyPad(dst[offset], v[g * R * D],
                                DataCopyExtParams{1, n * D * 2, 0, 0, 0});
                }
            }
            outq.FreeTensor(v);
        }
        pipe->ReleaseEventID<HardEvent::V_MTE2>(zeroEvent);
    }
};
extern "C" __global__ __aicore__ void pivotal_natural_nz_padded(GM_ADDR s, GM_ADDR o, GM_ADDR a,
                                                              uint32_t i, uint32_t k, uint32_t j,
                                                              uint32_t pi, uint32_t pk, uint32_t pj,
                                                              uint32_t f, uint32_t h, uint32_t g) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe p;
    if (g == 4) {
        PrepareNZ<4> op;
        op.Run(&p, s, o, a, i, k, j, pi, pk, pj, f, h);
    } else if (g == 2) {
        PrepareNZ<2> op;
        op.Run(&p, s, o, a, i, k, j, pi, pk, pj, f, h);
    } else {
        PrepareNZ<1> op;
        op.Run(&p, s, o, a, i, k, j, pi, pk, pj, f, h);
    }
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void launch_natural_nz_padded(uint32_t blocks, void *stream, uint8_t *s, uint8_t *o,
                                         uint8_t *a, uint32_t i, uint32_t k, uint32_t j,
                                         uint32_t pi, uint32_t pk, uint32_t pj, uint32_t f,
                                         uint32_t h, uint32_t g) {
    pivotal_natural_nz_padded<<<blocks, nullptr, stream>>>(s, o, a, i, k, j, pi, pk, pj, f, h, g);
}
#endif
