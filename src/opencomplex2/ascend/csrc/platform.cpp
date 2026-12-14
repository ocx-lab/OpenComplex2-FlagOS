#include "tiling/platform/platform_ascendc.h"
#include <cstdint>

extern "C" uint32_t pivotal_vector_cores() {
    return platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreNumAiv();
}
extern "C" uint64_t pivotal_ub_bytes() {
    uint64_t size = 0;
    platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreMemSize(
        platform_ascendc::CoreMemType::UB, size);
    return size;
}
extern "C" uint32_t pad_vector_cores() { return pivotal_vector_cores(); }
extern "C" uint32_t pack_vector_cores() { return pivotal_vector_cores(); }
extern "C" uint64_t pad_ub_bytes() { return pivotal_ub_bytes(); }
extern "C" uint64_t pack_ub_bytes() { return pivotal_ub_bytes(); }
