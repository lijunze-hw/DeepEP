"""Accept only matched expert-batch A/B runs with a Dispatch+Combine accuracy gate."""
import argparse
import json
from pathlib import Path


def summarize(root):
    rows = []
    for b, m in ((32, 32), (32, 64), (64, 64)):
        for route in ("bench-random", "hotspot", "normal"):
            signature = None
            for order in ("ab", "ba"):
                timing = {}
                for batch in (0, 1, 8, "group4"):
                    name = f"b{b}-m{m}-{route}-{order}-batch{batch}"
                    for check in (True, False):
                        path = root / (name + ("-check" if check else "")) / "case_00000" / route / "result.json"
                        obj = json.loads(path.read_text())
                        meta = obj["comparison"]
                        expected = ("rdma", "off", 0) if batch == "group4" else ("mte", "clos", batch)
                        if (obj["correctness"] != "passed" or meta["world_size"] != 16
                            or (meta["transport"], meta["ep16_direct"], meta["ep16_expert_batch"]) != expected
                            or (obj["config"]["B"], obj["config"]["M"], obj["route"]) != (b, m, route)
                            or (check and not {"dispatch", "combine"}.issubset(obj["tested_operations"]))
                            or not meta["route_sha256"]):
                            raise ValueError(f"{path}: accuracy or mode mismatch")
                        key = (meta["route_sha256"], obj["config"], meta["seed"], meta["source_revision"])
                        if signature is not None and key != signature:
                            raise ValueError(f"{path}: different inputs or builds")
                        signature = key
                        if not check:
                            timing[batch] = obj["dispatch"]
                a, z = (timing[v]["iteration_max_rank_p50_us"] for v in (1, 8))
                rows.append((b, m, route, order, a, z, (a-z)/a*100,
                             timing[1]["iteration_max_rank_p95_us"], timing[8]["iteration_max_rank_p95_us"],
                             timing[0]["iteration_max_rank_p50_us"], timing["group4"]["iteration_max_rank_p50_us"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    rows = summarize(parser.parse_args().directory)
    print("B\tM\troute\torder\tA_P50_us\tB_P50_us\treduction_percent\tA_P95_us\tB_P95_us\told_direct_P50_us\tgroup4_P50_us")
    for row in rows:
        print("\t".join(map(str, row)))
