// CPU replay of the expert layout, stable sort and chunk ownership. Not an NPU kernel.
#include <deep_ep/layout/ep/expert_batch.hpp>
#include <deep_ep/layout/ep/token.hpp>
#include <algorithm>
#include <iostream>
#include <vector>

int main() {
    unsigned b, m;
    constexpr unsigned e = 384, k = 8, w = 16, h = 3584, lanes = 8, cores = 28;
    if (!(std::cin >> b >> m) || !b || b > m || m > 256) return 2;
    const auto data = deep_ep::DispatchServerDedupDataLayout(
        m, h, k, e, deep_ep::EpServerDedupInputMode::PrequantizedFp8Packs);
    std::cout << "batch,src,dst,expert,core,chunk,q,rows,bytes,rail,index,members\n";
    for (unsigned src = 0; src < w; ++src) {
        std::vector<int> routes(b*k);
        std::vector<unsigned> prefix(e+1), cursor(e), ordered(b*k);
        for (unsigned i = 0; i < b*k; ++i) {
            if (!(std::cin >> routes[i]) || routes[i] < 0 || unsigned(routes[i]) >= e) return 3;
            for (unsigned j = i / k * k; j < i; ++j) if (routes[j] == routes[i]) return 4;
        }
        deep_ep::ep16_direct::group_routes(routes.data(), b*k, e, prefix.data(), cursor.data(), ordered.data());
        for (unsigned batch : {1, 8}) {
            unsigned task = 0;
            for (unsigned expert = 0; expert < e; ++expert) {
                const unsigned count = prefix[expert+1]-prefix[expert], dst = expert / (e/w);
                if (count > m) return 5;
                const unsigned region = ((src+dst)%w)*(e/w)+expert%(e/w);
                for (unsigned first = 0; first < count; first += lanes, ++task) {
                    const unsigned size = std::min(lanes, count-first);
                    for (unsigned lane = 0; lane < size; lane += batch) {
                        const unsigned rows = std::min(batch, size-lane), q = first+lane;
                        const auto slot = deep_ep::ep16_direct::locate_expert(region*m+q, m, e, 0);
                        std::cout << batch << ',' << src << ',' << dst << ',' << expert << ',' << task%cores
                                  << ',' << task << ',' << q << ',' << rows << ',' << rows*data.tokenStride
                                  << ',' << slot.rail << ',' << slot.index << ',';
                        for (unsigned r = 0; r < rows; ++r) {
                            if (r) std::cout << ':';
                            std::cout << ordered[prefix[expert]+q+r];
                        }
                        std::cout << '\n';
                    }
                }
            }
        }
    }
}
