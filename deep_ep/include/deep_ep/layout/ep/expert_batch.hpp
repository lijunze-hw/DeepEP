#pragma once
#include <deep_ep/layout/ep/direct_stripe.hpp>

namespace deep_ep::ep16_direct {
// Keep every (source, destination-local-expert) region on one rail. The
// receiver still uses its original logical position; only its physical map changes.
constexpr __aicore__ __forceinline__ uint64_t expert_slots(uint32_t capacity, uint32_t experts, uint32_t rail)
{
    return slots_per_bank(experts, rail) * capacity;
}
constexpr __aicore__ __forceinline__ Slot locate_expert(uint32_t position, uint32_t capacity,
                                                       uint32_t experts, uint32_t bank)
{
    const uint32_t region = position / capacity, lane = region % 5U, rail = uint32_t(lane != 0U);
    const uint64_t local = rail ? uint64_t(region / 5U) * 4U + lane - 1U : region / 5U;
    return {rail, bank * expert_slots(capacity, experts, rail) + local * capacity + position % capacity};
}

// Stable counting sort, shared verbatim by the device and CPU route replay.
// Negative / masked expert IDs are ignored. Valid top-k rows contain no duplicate
// expert, so every expert's count is <= B <= M. Output stores original token*K+k.
template <class Routes, class Prefix, class Cursor, class Ordered>
__aicore__ inline void group_routes(Routes routes, uint32_t total, uint32_t experts,
                                   Prefix prefix, Cursor cursor, Ordered ordered)
{
    for (uint32_t e = 0; e <= experts; ++e) prefix[e] = 0U;
    for (uint32_t i = 0; i < total; ++i) {
        const uint32_t e = uint32_t(routes[i]);
        if (e < experts) ++prefix[e + 1U];
    }
    for (uint32_t e = 0; e < experts; ++e) {
        prefix[e + 1U] += prefix[e];
        cursor[e] = prefix[e];
    }
    for (uint32_t i = 0; i < total; ++i) {
        const uint32_t e = uint32_t(routes[i]);
        if (e < experts) ordered[cursor[e]++] = i;
    }
}
}  // namespace deep_ep::ep16_direct
