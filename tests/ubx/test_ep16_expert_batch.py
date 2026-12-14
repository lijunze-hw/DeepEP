"""CPU protocol checks; these do not execute or validate Ascend numerical kernels."""
import shutil
import subprocess
from pathlib import Path


def test_expert_slots_sort_tail_and_banks(tmp_path):
    root = Path(__file__).resolve().parents[2]
    source = tmp_path / "batch.cpp"
    source.write_text(r'''
#include <deep_ep/layout/ep/expert_batch.hpp>
#include <cassert>
#include <vector>
#include <random>
#include <algorithm>
using namespace deep_ep::ep16_direct;
int main() {
    std::mt19937 rng(41);
    for (unsigned m : {1, 7, 31, 32, 33, 64, 256}) for (unsigned e : {16, 384, 1024}) {
        // Logical regions encode source and local expert. Test every q and bank.
        std::vector<bool> seen[2];
        for (unsigned rail = 0; rail < 2; ++rail) seen[rail].resize(2 * expert_slots(m, e, rail));
        for (unsigned bank = 0; bank < 2; ++bank) for (unsigned region = 0; region < e; ++region) {
            auto first = locate_expert(region * m, m, e, bank);
            for (unsigned q = 0; q < m; ++q) {
                auto s = locate_expert(region * m + q, m, e, bank);
                assert(s.rail == first.rail && s.index == first.index + q);
                assert(s.index < seen[s.rail].size() && !seen[s.rail][s.index]);
                seen[s.rail][s.index] = true;
            }
        }
        for (const auto& rail : seen) for (bool value : rail) assert(value);
        for (unsigned b : {1U, m}) {
            constexpr unsigned k = 8;
            std::vector<int> routes(b*k, -1), choices(e);
            for (unsigned i = 0; i < e; ++i) choices[i] = i;
            for (unsigned t = 0; t < b; ++t) {
                std::shuffle(choices.begin(), choices.end(), rng);
                for (unsigned j = 0; j < k; ++j) routes[t*k+j] = (rng()%5 ? choices[j] : -1);
            }
            std::vector<unsigned> prefix(e+1), cursor(e), order(b*k);
            group_routes(routes.data(), b*k, e, prefix.data(), cursor.data(), order.data());
            for (unsigned lanes : {1, 2, 3, 4, 8}) for (unsigned batch : {1, 2, 4, 8}) {
                std::vector<unsigned> delivered(b*k);
                unsigned task = 0;
                for (unsigned expert = 0; expert < e; ++expert) {
                    unsigned count = prefix[expert+1]-prefix[expert];
                    assert(count <= b);
                    for (unsigned q = 0; q < count; ++q) {
                        unsigned i = order[prefix[expert]+q], expected_q = 0;
                        for (unsigned p = 0; p < i; ++p) expected_q += routes[p] == int(expert);
                        assert(routes[i] == int(expert) && q == expected_q);
                    }
                    for (unsigned first = 0; first < count; first += lanes, ++task) {
                        unsigned size = std::min(lanes, count-first), owner = task % 28;
                        assert(owner < b*k); // early no-work gate must not drop a chunk
                        for (unsigned lane = 0; lane < size; lane += std::min(lanes, batch)) {
                            unsigned rows = std::min(std::min(lanes, batch), size-lane);
                            for (unsigned r = 0; r < rows; ++r) ++delivered[order[prefix[expert]+first+lane+r]];
                        }
                    }
                }
                for (unsigned i = 0; i < b*k; ++i) assert(delivered[i] == unsigned(routes[i] >= 0));
            }
        }
    }
}
''')
    binary = tmp_path / "batch"
    subprocess.run([shutil.which("c++") or "c++", "-std=c++17", "-O1", "-fsanitize=address,undefined",
                    "-I", str(root / "deep_ep/include"), str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_actual_ub_map_has_eight_lanes_for_replay_shapes(tmp_path):
    # Compile the exact production map, with only the unused RDMA workspace
    # dependency stubbed. This proves allocation sizes, not device compilation.
    root = Path(__file__).resolve().parents[2]
    code = (root / "deep_ep/include/deep_ep/impls/ep/dispatch.hpp").read_text()
    begin = code.index("template <uint32_t kNumRanks, uint32_t kNumMaxTokensPerRank, uint32_t kNumHiddenElems")
    end = code.index("struct DispatchContext", begin)
    src = tmp_path / "ub.cpp"
    src.write_text('''
#define DEEPEP_EP16_EXPERT_BATCH 8
#define EP_STATIC_ASSERT static_assert
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/ep/workspace.hpp>
namespace deep_ep { namespace comm { struct DispatchRdmaBatch { static constexpr int kWorkspaceBytes=1; }; }
''' + code[begin:end] + '''
template <unsigned M, bool FP8> void check() {
    using Map = DispatchUBLayoutWithBuffer<16, M, 3584, 8, 384, 56, 192*1024, 4, FP8, false, false>;
    static_assert(Map::kSenderLanes == 8);
    static_assert(sizeof(Map) <= 192*1024);
}
}
int main() {
    deep_ep::check<32,true>(); deep_ep::check<64,true>(); deep_ep::check<128,true>();
    deep_ep::check<32,false>(); deep_ep::check<64,false>(); deep_ep::check<128,false>();
}
''')
    binary = tmp_path / "ub"
    subprocess.run([shutil.which("c++") or "c++", "-std=c++17", "-I", str(root / "deep_ep/include"),
                    str(src), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
