from collections import Counter, defaultdict, deque
import heapq

def resources(event, mode, mapping, mesh_gbs, clos_gbs, injection_gbs=None):
    s, d = event["src"], event["dst"]
    if s == d:
        return {}
    is_mesh = bool(event["mesh"]) if mode == "mesh-clos" else (
        mode in ("ll", "group4") and mapping == "mesh" and s // 4 == d // 4)
    # GB/s -> bytes/us. One Clos TX/RX budget per NPU, not per destination.
    if is_mesh:
        result = {f"mesh:{s}>{d}": mesh_gbs * 1000}
    else:
        result = {f"clos-tx:{s}": clos_gbs * 1000, f"clos-rx:{d}": clos_gbs * 1000}
    if injection_gbs is not None:
        result[f"inject-tx:{s}"] = injection_gbs * 1000
        result[f"inject-rx:{d}"] = injection_gbs * 1000
    return result


def network_plan(events, mode, mapping, mesh_gbs, clos_gbs, injection_gbs=None):
    packet_resources = []
    caps, loads = {}, Counter()
    chain = []
    for event in events:
        res = resources(event, mode, mapping, mesh_gbs, clos_gbs, injection_gbs)
        packet_resources.append(tuple(res))
        caps.update(res)
        for name in res:
            loads[name] += event["bytes"]
        own = max((event["bytes"] / rate for rate in res.values()), default=0.0)
        chain.append(own + (chain[event["parent"]] if event["parent"] >= 0 else 0.0))
    services = {name: amount / caps[name] for name, amount in loads.items()}
    bottleneck = max(services, key=services.get, default="none")
    floor = max(max(services.values(), default=0), max(chain, default=0))
    return packet_resources, caps, loads, floor, bottleneck


def fair_rates(active_resources, capacities):
    """Max-min fair rates among active directed rail flows, in bytes/us."""
    remaining = dict(capacities)
    pending = set(range(len(active_resources)))
    rates = [0.0] * len(active_resources)
    while pending:
        users = defaultdict(list)
        for i in pending:
            for r in active_resources[i]:
                users[r].append(i)
        tight, rate = min(((r, max(0.0, remaining[r]) / len(ids)) for r, ids in users.items()),
                          key=lambda v: (v[1], v[0]))
        fixed = set(users[tight])
        for i in fixed:
            rates[i] = rate
            for r in active_resources[i]:
                remaining[r] -= rate
        pending -= fixed
    assert all(rate > 0 for rate in rates)
    return rates


def simulate(events, packet_resources, capacities, relay_delay_us=0.0):
    """Packet store-and-forward, FIFO per (src,dst,rail), no NPU core model.

    Self writes cost zero here. All children wait for parent completion; local
    HBM, group setup, polling, fences, metadata and receiver expansion excluded.
    """
    children = [[] for _ in events]
    queues, flow_resources = {}, {}
    remaining, completion = {}, [None] * len(events)
    ready = []
    for i, p in enumerate(events):
        if p["parent"] >= 0:
            children[p["parent"]].append(i)
        else:
            heapq.heappush(ready, (0.0, i))
    now, completed = 0.0, 0

    def finish(i):
        nonlocal completed
        completion[i] = now
        completed += 1
        for child in children[i]:
            heapq.heappush(ready, (now + relay_delay_us, child))

    while completed < len(events):
        while ready and ready[0][0] <= now + 1e-10:
            _, i = heapq.heappop(ready)
            p, res = events[i], packet_resources[i]
            if not res:
                finish(i)
                continue
            flow = (p["src"], p["dst"], res)
            q = queues.setdefault(flow, deque())
            if not q:
                remaining[flow] = float(p["bytes"])
            q.append(i)
            flow_resources[flow] = res
        active = sorted((flow for flow in queues if queues[flow]), key=str)
        if not active:
            assert ready, "unresolved dependency cycle"
            now = ready[0][0]
            continue
        rates = fair_rates([flow_resources[flow] for flow in active], capacities)
        dt = min(remaining[flow] / rate for flow, rate in zip(active, rates))
        if ready:
            dt = min(dt, max(0.0, ready[0][0] - now))
        now += dt
        done = []
        for flow, rate in zip(active, rates):
            remaining[flow] -= rate * dt
            if remaining[flow] <= 1e-6:
                done.append(flow)
        for flow in done:
            i = queues[flow].popleft()
            finish(i)
            if queues[flow]:
                remaining[flow] = float(events[queues[flow][0]]["bytes"])
    for i, p in enumerate(events):
        if p["parent"] >= 0:
            assert completion[i] + 1e-8 >= completion[p["parent"]] + relay_delay_us
    return now
