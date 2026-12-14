"""Replay moe-comm-bench routes through real headers; estimate conditional batching benefit.

All timings are CPU model outputs, not NPU measurements. Packet issue cost and
extra preparation cost are free sensitivity parameters, never fitted claims.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import runpy
import shutil
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

from network import network_plan, simulate

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compile_cpp(name, output):
    target = output / name
    result = subprocess.run([shutil.which("c++") or "c++", "-std=c++17", "-O2", "-I",
                             str(ROOT / "deep_ep/include"), str(HERE / (name+".cpp")), "-o", str(target)],
                            capture_output=True, text=True)
    (output / (name+".compile.log")).write_text(result.stdout+result.stderr)
    result.check_returncode()
    return target


def replay(binary, routes, capacity):
    content = f"{len(routes[0])} {capacity}\n" + "\n".join(" ".join(map(str, row)) for rank in routes for row in rank)
    result = subprocess.run([str(binary)], input=content, capture_output=True, text=True, check=True)
    return list(csv.DictReader(io.StringIO(result.stdout))), result.stdout


def verify(events, routes):
    expected = Counter((src, i, expert) for src, rank in enumerate(routes)
                       for i, expert in enumerate(x for row in rank for x in row))
    identities = {}
    for batch in (1, 8):
        actual, physical, counts = Counter(), set(), Counter()
        rows = [r for r in events if r["batch"] == batch]
        # Replay emits expert order with stable ascending q inside each source.
        ownership = {}
        for row in rows:
            src, expert, q = row["src"], row["expert"], row["q"]
            assert row["dst"] == expert//24 and row["rows"] <= batch
            assert row["bytes"] == row["rows"]*4096
            assert row["core"] == row["chunk"]%28
            assert counts[src, expert] == q
            members = list(map(int, row["members"].split(":")))
            assert len(members) == row["rows"]
            for offset, member in enumerate(members):
                assert routes[src][member//8][member%8] == expert
                actual[src, member, expert] += 1
                key = (row["dst"], row["rail"], row["index"]+offset)
                assert key not in physical
                physical.add(key)
                ownership[src, member, expert] = (row["core"], row["chunk"], q+offset, key)
            counts[src, expert] += row["rows"]
        assert actual == expected
        identities[batch] = ownership
    assert identities[1] == identities[8], "A/B must preserve core, q and physical address"


def verify_reference(events, routes):
    expected = Counter((s, t, k, expert//24) for s, rank in enumerate(routes)
                       for t, row in enumerate(rank) for k, expert in enumerate(row))
    actual = Counter()
    for i, row in enumerate(events):
        assert row["id"] == i
        s, t, parent = row["origin"], row["token"], row["parent"]
        if parent >= 0:
            assert parent < i
            p = events[parent]
            assert (p["dst"], p["origin"], p["token"]) == (row["src"], s, t)
        else:
            assert row["src"] == s
        for k in range(8):
            if row["mask"] & (1 << k):
                actual[s, t, k, row["dst"]] += 1
    assert actual == expected


def costs(floor, issue_a, issue_b, issue_ns, extra_us, overlap):
    a, b = issue_a*issue_ns/1000, issue_b*issue_ns/1000
    if overlap:
        return max(floor, a), max(floor, b)+extra_us
    return floor+a, floor+b+extra_us


def cross_group(events):
    crossings = [r for r in events if r["src"]//4 != r["dst"]//4]
    return dict(cross_group_writes=len(crossings), cross_group_bytes=sum(r["bytes"] for r in crossings))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = compile_cpp("batch_events", output)
    reference = compile_cpp("reference_events", output)
    sys.path.insert(0, str(args.bench / "src"))
    from moe_comm_bench.routing import make_expert_ids
    import torch
    torch.set_num_threads(1)
    generate = runpy.run_path(str(ROOT / "tests/elastic/test_ep_low_latency.py"))["make_routes"]
    with args.matrix.open(encoding="utf-8-sig") as f:
        pairs = {(int(r["src"]), int(r["dst"])): float(r["bandwidth_GBps"]) for r in csv.DictReader(f)
                 if r["direction"] == "uni" and int(r["size_bytes"]) == 33554432 and int(r["iterations"]) == 200}
    assert len(pairs) == 240
    mesh = statistics.median(v for (s, d), v in pairs.items() if s//4 == d//4)
    clos = statistics.median(v for (s, d), v in pairs.items() if s//4 != d//4)
    summary, sensitivity, references, provenance = [], [], [], []
    for b, m in ((32, 32), (32, 64), (64, 64), (128, 128)):
        for route in ("random", "hotspot", "inc", "normal"):
            name = f"{route}-b{b}-m{m}"
            routes = (make_expert_ids(b, 16, 384, 8, mode=route).tolist() if route in ("random", "inc")
                      else generate(16, b, 8, 384, 0, route))
            if route == "random":
                assert routes == generate(16, b, 8, 384, 0, "bench-random")
            route_path = output / (name+".routes.json")
            route_path.write_text(json.dumps(routes, separators=(",", ":")))
            raw, csv_text = replay(binary, routes, m)
            events = [{k: v if k == "members" else int(v) for k, v in r.items()} for r in raw]
            verify(events, routes)
            with gzip.open(output / (name+".events.csv.gz"), "wt") as f:
                f.write(csv_text)
            rows = {}
            for batch in (1, 8):
                ev = [dict(r, parent=-1, mesh=0, kind=0) for r in events if r["batch"] == batch]
                res, caps, loads, floor, _ = network_plan(ev, "clos", "clos", mesh, clos)
                rank_writes = Counter(r["src"] for r in ev) # includes local MTE3 writes
                core_writes = Counter((r["src"], r["core"]) for r in ev)
                rows[batch] = dict(case=name, B=b, M=m, route=route, batch=batch, writes=len(ev),
                    max_rank_writes=max(rank_writes.values()), max_core_writes=max(core_writes.values()),
                    cross_bytes=sum(r["bytes"] for r in ev if r["src"] != r["dst"]),
                    **cross_group(ev),
                    network_floor_us=floor, network_only_sim_us=simulate(ev, res, caps),
                    delivery="passed", route_sha256=digest(route_path))
                summary.append(rows[batch])
            a, z = rows[1], rows[8]
            assert a["cross_bytes"] == z["cross_bytes"]
            assert a["cross_group_bytes"] == z["cross_group_bytes"]
            assert abs(a["network_floor_us"]-z["network_floor_us"]) < 1e-10
            for scope in ("rank", "core"):
                for overlap in (False, True):
                    for ns in (0, 5, 10, 20, 50, 100, 200):
                        for extra in (0, .25, .5, 1, 2):
                            ta, tb = costs(a["network_floor_us"], a[f"max_{scope}_writes"],
                                           z[f"max_{scope}_writes"], ns, extra, overlap)
                            sensitivity.append(dict(case=name, issue_scope=scope, perfect_overlap=overlap,
                                issue_ns=ns, extra_B_preparation_us=extra, A_model_us=ta, B_model_us=tb,
                                reduction_percent=(ta-tb)/ta*100))
            raw_ref, ref_text = replay(reference, routes, m)
            with gzip.open(output / (name+".reference.csv.gz"), "wt") as f:
                f.write(ref_text)
            for mode in ("ll", "group4", "clos"):
                ev = [{k:int(v) for k,v in r.items() if k != "mode"} for r in raw_ref if r["mode"] == mode]
                verify_reference(ev, routes)
                for mapping in (("mesh", "clos") if mode != "clos" else ("clos",)):
                    res, caps, _, floor, _ = network_plan(ev, mode, mapping, mesh, clos)
                    references.append(dict(case=name, mode="old-direct" if mode == "clos" else mode,
                        intragroup=mapping, writes=len(ev), cross_bytes=sum(r["bytes"] for r in ev if r["src"] != r["dst"]),
                        **cross_group(ev),
                        network_floor_us=floor, network_only_sim_us=simulate(ev, res, caps)))
            provenance.append(dict(case=name, route_sha256=digest(route_path), logical_deliveries=16*b*8))
            print(name, "PASS", a["writes"], "->", z["writes"], flush=True)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "sensitivity.csv", sensitivity)
    write_csv(output / "reference.csv", references)
    paths = [*HERE.glob("*.cpp"), *HERE.glob("*.py"), args.matrix,
             args.bench / "src/moe_comm_bench/routing.py", ROOT / "deep_ep/include/deep_ep/layout/ep/expert_batch.hpp",
             ROOT / "deep_ep/include/deep_ep/impls/ep/dispatch.hpp", ROOT / "tests/elastic/test_ep_low_latency.py"]
    metadata = dict(mesh_GBs=mesh, clos_GBs=clos, python=sys.version, torch=torch.__version__,
        A="expert layout, sorted routes, 8-lane chunks, 1 row/write", B="same, up to 8 rows/write",
        topology="one host EP16, direct cross-quad multi-port; no relay in A/B",
        network="max-min fluid FIFO; all roots ready at zero; shared per-rank Clos TX/RX; self cost zero",
        calibration="32MiB URMA P2P one-way matrix, not measured small-packet MTE bandwidth",
        sensitivity="max endpoint/core write count * assumed issue ns; serialized or perfectly overlapped with network floor; add hypothetical B-only preparation delay",
        exclusions=["actual count/sort", "HBM", "gather/pack/unpack", "device core scheduling", "polling/fences", "Combine"],
        hashes={str(p.resolve()):digest(p) for p in paths}, routes=provenance)
    (output / "provenance.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {len(summary)} A/B rows; {len(sensitivity)} cost scenarios; {len(references)} references")


if __name__ == "__main__":
    main()
