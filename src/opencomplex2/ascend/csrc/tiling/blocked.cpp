#include "tiling/matmul/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>
#include <cstring>
extern "C" int pivotal_dual_score_tiling_tile(void *out, uint32_t I, uint32_t K, uint32_t J,
                                            uint32_t dtype, uint32_t batch, uint32_t tileJ) {
    using namespace matmul_tiling;
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    auto type = dtype == 0 ? DataType::DT_FLOAT16 : DataType::DT_BF16;
    for (uint32_t layout = 0; layout < 2; layout++) {
        MatmulApiTiling t(*platform);
        t.SetAType(TPosition::GM, CubeFormat::ND, type, false);
        t.SetBType(TPosition::GM, CubeFormat::ND, type, true);
        t.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
        t.SetShape(32, tileJ, 64);
        t.SetOrgShape(32, tileJ, 64);
        t.SetBias(false);
        t.SetBufferSpace(-1, -1, -1);
        if (layout == 0) {
            t.SetALayout(1, I, 1, 32, 64);
            t.SetBLayout(1, J, 1, 32, 64);
            t.SetCLayout(1, 32, 1, 32, tileJ);
        } else
            t.SetBatchInfoForNormal(batch, batch, 32, tileJ, 64);
        t.SetBatchNum(batch);
        AscendC::tiling::TCubeTiling tile;
        auto ret = t.GetTiling(tile);
        if (ret < 0)
            return ret;
        std::memcpy((uint8_t *)out + layout * sizeof(tile), &tile, sizeof(tile));
    }
    return 0;
}
extern "C" int pivotal_dual_score_tiling_batch(void *out, uint32_t I, uint32_t K, uint32_t J,
                                             uint32_t dtype, uint32_t batch) {
    return pivotal_dual_score_tiling_tile(out, I, K, J, dtype, batch, 256);
}
extern "C" int pivotal_dual_score_tiling(void *out, uint32_t I, uint32_t K, uint32_t J,
                                       uint32_t dtype) {
    return pivotal_dual_score_tiling_batch(out, I, K, J, dtype, 8);
}

#include "tiling/matmul/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>
#include <cstring>
extern "C" int pivotal_dual_value_tiling(void *out, uint32_t K, uint32_t J, uint32_t dtype,
                                       uint32_t batch) {
    using namespace matmul_tiling;
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    auto type = dtype == 0 ? DataType::DT_FLOAT16 : DataType::DT_BF16;
    for (uint32_t layout = 0; layout < 2; layout++) {
        MatmulApiTiling t(*platform);
        t.SetAType(TPosition::GM, CubeFormat::ND, type, false);
        t.SetBType(TPosition::GM, CubeFormat::ND, type, false);
        t.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
        t.SetShape(32, 64, 256);
        t.SetOrgShape(32, 64, 256);
        t.SetBias(false);
        t.SetBufferSpace(-1, -1, -1);
        if (layout == 0) {
            t.SetALayout(1, 32, 1, 32, 256);
            t.SetBLayout(1, J, 1, 32, 64);
            t.SetCLayout(1, 32, 1, 32, 64);
        } else
            t.SetBatchInfoForNormal(batch, batch, 32, 64, 256);
        t.SetBatchNum(batch);
        AscendC::tiling::TCubeTiling tile;
        auto ret = t.GetTiling(tile);
        if (ret < 0)
            return ret;
        std::memcpy((uint8_t *)out + layout * sizeof(tile), &tile, sizeof(tile));
    }
    return 0;
}
