"""汇总同路由、已通过精度检查的四种 EP16 Dispatch 配置。"""

import argparse
import json
from pathlib import Path


def summarize(root):
    rows = []
    for b, m in ((32, 32), (32, 64), (64, 64)):
        for route in ("bench-random", "hotspot"):
            signature = None
            for mode in ("ll", "group4", "clos", "mesh-clos"):
                name = f"b{b}-m{m}-{route}-{mode}"
                leaf = Path("case_00000") / route / "result.json"
                for check in (True, False):
                    path = root / (name + ("-check" if check else "")) / leaf
                    result = json.loads(path.read_text())
                    meta = result["comparison"]
                    expected = ("rdma" if mode == "group4" else "mte", mode if mode in {"clos", "mesh-clos"} else "off")
                    if (
                        result["correctness"] != "passed"
                        or meta["world_size"] != 16
                        or (meta["transport"], meta["ep16_direct"]) != expected
                        or (result["config"]["B"], result["config"]["M"], result["route"]) != (b, m, route)
                        or (check and "combine" not in result["tested_operations"])
                        or not meta["route_sha256"]
                    ):
                        raise ValueError(f"{path}: mode, topology, route or accuracy gate mismatch")
                    key = (meta["route_sha256"], result["config"], meta["seed"], meta["source_revision"])
                    if signature is not None and key != signature:
                        raise ValueError(f"{path}: cannot compare different inputs or builds")
                    signature = key
                    if not check:
                        metrics = result["dispatch"]
                        rows.append(
                            (
                                b,
                                m,
                                route,
                                mode,
                                metrics["iteration_max_rank_p50_us"],
                                metrics["iteration_max_rank_p95_us"],
                            )
                        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    rows = summarize(parser.parse_args().directory)
    print("B\tM\troute\tmode\tP50_us\tP95_us")
    for b, m, route, mode, p50, p95 in rows:
        print(f"{b}\t{m}\t{route}\t{mode}\t{p50:.3f}\t{p95:.3f}")
