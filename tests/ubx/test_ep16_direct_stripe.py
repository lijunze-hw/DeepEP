"""直接用真实 LL 地址公式验证：所有源卡、目标专家、q 和两代 bank 都不可别名。"""

import shutil
import subprocess
import json
import runpy
from pathlib import Path

import pytest


def test_first_use_peer_map_failure_is_collective(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("torch")
    from deep_ep import _machine, _runtime
    from deep_ep.utils import ep16_direct

    calls = []

    def exchange(_, packet, stage):
        error, value = packet
        if stage.endswith("/topology"):
            return [(None, [*value[:3], rank, 100 + rank]) for rank in range(16)]
        if stage.endswith("/map"):
            return [(None, None)] * 15 + [("unsupported link", None)]
        return [(error, value)] * 16

    class Arena:
        def __init__(self, *args):
            pass

        def export_to(self, pids):
            assert pids == list(range(100, 116))
            return [11, 22]

        def connect(self, handles, rank, striped):
            assert rank == 0 and striped and len(handles) == 16
            raise RuntimeError("unsupported link")

        def release_peers(self):
            calls.append("unmap")

    monkeypatch.setattr(ep16_direct, "gather", exchange)
    monkeypatch.setattr(_machine, "physical_device", lambda: 0)
    monkeypatch.setattr(_runtime, "_host_boot_id", lambda: "host")
    runtime = SimpleNamespace(direct_arena=None, rank=0, device=0, ep16_direct="mesh-clos")
    with pytest.raises(RuntimeError, match="unsupported link"):
        ep16_direct.prepare(
            runtime,
            SimpleNamespace(Ep16DirectArena=Arena, ep16_direct_pid=lambda: 100),
            (64, 3584, 8, 384, "float8_e4m3fn"),
            4096,
        )
    assert calls == ["unmap"] and runtime.direct_arena is None


def test_wire_slots(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++17 compiler")
    root = Path(__file__).resolve().parents[2]
    src = tmp_path / "slots.cpp"
    src.write_text(r"""
#include <cassert>
#include <vector>
#include <deep_ep/layout/ep/direct_stripe.hpp>
#include <deep_ep/layout/ep/token.hpp>
using namespace deep_ep;
int main() {
    for (unsigned src = 0; src < 16; ++src) {
        unsigned mesh = 0, clos = 0;
        for (unsigned dst = 0; dst < 16; ++dst) for (unsigned rail : {0, 1}) {
            assert(!ep16_direct::one_port(src, dst, rail, false));
            if (src == dst) continue;
            if (ep16_direct::one_port(src, dst, rail, true)) {
                assert((src >> 2) == (dst >> 2) && rail == 0);
                ++mesh;
            } else ++clos;
        }
        assert(mesh == 3 && clos == 27);
    }
    for (unsigned m : {1, 31, 32, 33, 64, 256}) for (unsigned e : {16, 384, 1024}) {
        const auto data = DispatchServerDedupDataLayout(m, 3584, 8, e, EpServerDedupInputMode::PrequantizedFp8Packs);
        const auto slots = uint64_t(m) * e;
        for (unsigned dst = 0; dst < 16; ++dst) {
            std::vector<bool> seen[2];
            for (unsigned rail = 0; rail < 2; ++rail) seen[rail].resize(2 * ep16_direct::slots_per_bank(slots, rail));
            for (unsigned src = 0; src < 16; ++src) for (unsigned exp = 0; exp < e / 16; ++exp)
                for (unsigned q = 0; q < m; ++q) {
                    auto offset = DispatchServerDedupDispatchOffset(data, src, dst, exp, q, 16, e / 16, m);
                    unsigned position = (offset - data.dispatchOffset) / data.tokenStride;
                    for (unsigned bank = 0; bank < 2; ++bank) {
                        auto s = ep16_direct::locate(position, m, e, bank);
                        assert(s.rail < 2 && s.index < seen[s.rail].size() && !seen[s.rail][s.index]);
                        seen[s.rail][s.index] = true;
                    }
                }
            for (auto& rail : seen) for (bool used : rail) assert(used);
        }
    }
}
""")
    binary = tmp_path / "slots"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I", str(root / "deep_ep/include"), str(src), "-o", str(binary)], check=True
    )
    subprocess.run([str(binary)], check=True)


def test_summary_requires_matched_routes_and_combine_gate(tmp_path):
    root = Path(__file__).resolve().parents[2]
    summarize = runpy.run_path(str(root / "scripts/summarize_ep16_direct_ab.py"))["summarize"]
    for b, m in ((32, 32), (32, 64), (64, 64)):
        for route in ("bench-random", "hotspot"):
            for mode in ("ll", "group4", "clos", "mesh-clos"):
                for check in (True, False):
                    name = f"b{b}-m{m}-{route}-{mode}" + ("-check" if check else "")
                    file = tmp_path / name / "case_00000" / route / "result.json"
                    file.parent.mkdir(parents=True)
                    obj = {
                        "correctness": "passed",
                        "config": {"B": b, "M": m},
                        "route": route,
                        "tested_operations": ["dispatch", "combine"] if check else ["dispatch"],
                        "comparison": {
                            "transport": "rdma" if mode == "group4" else "mte",
                            "ep16_direct": mode if mode in ("clos", "mesh-clos") else "off",
                            "world_size": 16,
                            "route_sha256": route,
                            "seed": 0,
                            "source_revision": "test",
                        },
                        "dispatch": {"iteration_max_rank_p50_us": 10, "iteration_max_rank_p95_us": 12},
                    }
                    file.write_text(json.dumps(obj))
    assert len(summarize(tmp_path)) == 24
    obj["comparison"]["route_sha256"] += "-different"
    file.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="different inputs"):
        summarize(tmp_path)
    check_file = tmp_path / "b32-m32-bench-random-ll-check/case_00000/bench-random/result.json"
    check = json.loads(check_file.read_text())
    check["tested_operations"] = ["dispatch"]
    check_file.write_text(json.dumps(check))
    with pytest.raises(ValueError, match="gate mismatch"):
        summarize(tmp_path)
