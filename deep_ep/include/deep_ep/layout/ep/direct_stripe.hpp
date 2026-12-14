#pragma once
#include <deep_ep/common/compiled.hpp>

namespace deep_ep::ep16_direct {
// 保留普通 LL 的逻辑槽位；转置后按 1:4 分两块独立物理内存，避免稀疏 q 总落到同一路。
struct Slot {
    uint32_t rail;
    uint64_t index;
};
constexpr bool one_port(uint32_t src, uint32_t dst, uint32_t rail, bool striped)
{
    return striped && src != dst && src / 4U == dst / 4U && rail == 0U;
}
constexpr __aicore__ __forceinline__ uint64_t slots_per_bank(uint64_t total, uint32_t rail)
{
    const auto first = (total + 4U) / 5U;
    return rail == 0U ? first : total - first;
}
constexpr __aicore__ __forceinline__ Slot locate(uint32_t position, uint32_t capacity, uint32_t experts, uint32_t bank)
{
    const uint64_t n = uint64_t(position % capacity) * experts + position / capacity;
    const uint32_t lane = uint32_t(n % 5U), rail = uint32_t(lane != 0U);
    const uint64_t local = rail == 0U ? n / 5U : n / 5U * 4U + lane - 1U;
    return {rail, bank * slots_per_bank(uint64_t(capacity) * experts, rail) + local};
}
}  // namespace deep_ep::ep16_direct
