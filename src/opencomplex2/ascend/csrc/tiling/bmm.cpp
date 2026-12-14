#include "tiling/matmul/matmul_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include <cstdint>
#include <cstring>
extern "C" uint64_t pivotal_bmm_tiling_bytes() { return sizeof(AscendC::tiling::TCubeTiling); }
extern "C" uint32_t pivotal_cube_cores() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAic();
}
extern "C" uint64_t pivotal_system_workspace_bytes() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetLibApiWorkSpaceSize();
}
extern "C" int pivotal_make_bmm_tiling(void *out, uint32_t M, uint32_t N, uint32_t K, uint32_t dtype,
                                     uint32_t trans) {
    auto platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    matmul_tiling::MatmulApiTiling tiler(*platform);
    using namespace matmul_tiling;
    auto type = dtype == 0 ? DataType::DT_FLOAT16 : DataType::DT_BF16;
    tiler.SetAType(TPosition::GM, CubeFormat::ND, type);
    tiler.SetBType(TPosition::GM, CubeFormat::ND, type, trans != 0);
    tiler.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_FLOAT);
    tiler.SetShape(M, N, K);
    tiler.SetOrgShape(M, N, K);
    tiler.SetBias(false);
    tiler.SetBufferSpace(-1, -1, -1);
    AscendC::tiling::TCubeTiling data;
    auto ret = tiler.GetTiling(data);
    if (ret < 0)
        return static_cast<int>(ret);
    std::memcpy(out, &data, sizeof(data));
    return 0;
}
