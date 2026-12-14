// CPU route replay; this does not execute an Ascend kernel.
// Routing branches correspond to DeepEP 58dffc7 dispatch.hpp and dispatch_ep16.hpp.
// Packet geometry, dedup threshold, XOR2 routing and stripe mapping use real headers.
#include <deep_ep/layout/ep/token.hpp>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>
#include <deep_ep/layout/ep/direct_stripe.hpp>
#include <array>
#include <cassert>
#include <iostream>
#include <vector>

struct Event {
    int parent;
    unsigned origin, token, src, dst, bytes, mesh, mask, kind;
};

int main() {
    unsigned b, m;
    if (!(std::cin >> b >> m) || b == 0 || b > m || m > 256) return 2;
    constexpr unsigned e = 384, k = 8, w = 16, h = 3584;
    using G = deep_ep::Ep16Layout<h, 64, e, k, deep_ep::Ep16InputMode::Fp8>;
    const auto ll = deep_ep::DispatchServerDedupDataLayout(
        m, h, k, e, deep_ep::EpServerDedupInputMode::PrequantizedFp8Packs);
    const bool dedup = deep_ep::EpServerDedupEnabled(m, w, false);
    std::array<std::vector<Event>, 4> modes;
    for (unsigned src = 0; src < w; ++src) {
        std::array<unsigned, e> ordinals{};
        for (unsigned t = 0; t < b; ++t) {
            std::array<unsigned, k> ids{}, dsts{}, qs{};
            std::array<unsigned, w> card_masks{};
            std::array<std::vector<unsigned>, 4> groups;
            for (unsigned j = 0; j < k; ++j) {
                if (!(std::cin >> ids[j]) || ids[j] >= e) return 3;
                for (unsigned p = 0; p < j; ++p) if (ids[p] == ids[j]) return 4;
                qs[j] = ordinals[ids[j]]++;
                assert(qs[j] < b);
                dsts[j] = ids[j] / (e / w);
                card_masks[dsts[j]] |= 1U << j;
                groups[dsts[j] / 4].push_back(j);
            }
            auto emit = [&](unsigned mode, int parent, unsigned from, unsigned to,
                            unsigned bytes, unsigned mesh, unsigned mask, unsigned kind) {
                const int id = static_cast<int>(modes[mode].size());
                modes[mode].push_back({parent, src, t, from, to, bytes, mesh, mask, kind});
                return id;
            };
            // LL: own-group expert writes; external-group first expert forwards members.
            for (unsigned g = 0; g < 4; ++g) {
                const auto& slots = groups[g];
                if (slots.empty()) continue;
                if (!dedup || g == src / 4 || slots.size() == 1) {
                    for (unsigned j : slots) emit(0, -1, src, dsts[j], ll.tokenStride, 0, 1U << j, 0);
                } else {
                    const unsigned first = slots.front();
                    const int parent = emit(0, -1, src, dsts[first], ll.tokenStride, 0, 1U << first, 0);
                    for (unsigned j : slots) if (j != first)
                        emit(0, parent, dsts[first], dsts[j], ll.tokenStride, 0, 1U << j, 2);
                }
            }
            // Current Group4 deduplicates destination cards, preserving all expert identities.
            bool mirror = false;
            for (unsigned dst = 0; dst < w; ++dst)
                mirror |= card_masks[dst] && G::Wire::is_two_hop(src, dst);
            const int parent = mirror ? emit(1, -1, src, src ^ 2U, G::kLocalSlotBytes, 0, 0, 1) : -1;
            for (unsigned dst = 0; dst < w; ++dst) if (card_masks[dst]) {
                const bool two = G::Wire::is_two_hop(src, dst);
                emit(1, two ? parent : -1, two ? src ^ 2U : src, dst,
                     G::kLocalSlotBytes, 0, card_masks[dst], two ? 2 : 0);
            }
            for (unsigned j = 0; j < k; ++j) {
                const auto offset = deep_ep::DispatchServerDedupDispatchOffset(
                    ll, src, dsts[j], ids[j] % (e / w), qs[j], w, e / w, m);
                const auto slot = deep_ep::ep16_direct::locate(
                    (offset - ll.dispatchOffset) / ll.tokenStride, m, e, 0);
                emit(2, -1, src, dsts[j], ll.tokenStride, 0, 1U << j, 0);
                emit(3, -1, src, dsts[j], ll.tokenStride,
                     deep_ep::ep16_direct::one_port(src, dsts[j], slot.rail, true), 1U << j, 0);
            }
        }
    }
    std::cout << "mode,id,parent,origin,token,src,dst,bytes,mesh,mask,kind\n";
    const char* names[] = {"ll", "group4", "clos", "mesh-clos"};
    for (unsigned mode = 0; mode < 4; ++mode) for (unsigned id = 0; id < modes[mode].size(); ++id) {
        const auto& p = modes[mode][id];
        std::cout << names[mode] << ',' << id << ',' << p.parent << ',' << p.origin << ',' << p.token
                  << ',' << p.src << ',' << p.dst << ',' << p.bytes << ',' << p.mesh << ','
                  << p.mask << ',' << p.kind << '\n';
    }
}
