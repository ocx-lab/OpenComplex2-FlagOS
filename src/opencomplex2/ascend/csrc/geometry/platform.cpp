#include "tiling/platform/platform_ascendc.h"
#include <cstdint>
extern "C" uint32_t oc_vector_cores() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
}
extern "C" uint64_t oc_ub_bytes() {
    uint64_t n = 0;
    platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreMemSize(
        platform_ascendc::CoreMemType::UB, n);
    return n;
}
