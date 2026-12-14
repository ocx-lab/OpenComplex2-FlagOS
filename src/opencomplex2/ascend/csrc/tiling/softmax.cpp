#include "tiling/softmax/softmax_tiling.h"
#include <cstdint>
#include <cstring>
extern "C" uint32_t pivotal_softmax_tiling(uint32_t rows, uint32_t cols, uint32_t workspace,
                                         void *out, uint32_t cap) {
    AscendC::tiling::SoftMaxTiling t;
    ge::Shape shape({static_cast<int64_t>(rows), static_cast<int64_t>(cols)});
    auto minimum = AscendC::GetSoftMaxMinTmpSize(shape, 4, false);
    if (workspace < minimum || cap < sizeof(t))
        return 0;
    AscendC::SoftMaxTilingFunc(shape, 4, workspace, t);
    std::memcpy(out, &t, sizeof(t));
    return sizeof(t);
}
