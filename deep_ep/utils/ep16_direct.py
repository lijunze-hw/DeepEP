"""单机 EP16 直发实验。仅在首次 Dispatch 时交换映射，计时循环不再访问 Host 控制组。"""

from .._store import StoreGroup


def gather(runtime, value, stage):
    if isinstance(runtime.group, StoreGroup):
        return runtime.group.all_gather(value, stage)
    import torch.distributed as dist

    peers = [None] * runtime.world_size
    dist.all_gather_object(peers, value, group=runtime.group)
    return peers


def phase(runtime, stage, action):
    # 先交换本地错误，确保其余 rank 不会在建表失败后进入设备端轮询。
    try:
        packet = (None, action())
    except Exception as exc:
        packet = (f"{type(exc).__name__}: {exc}", None)
    packets = gather(runtime, packet, stage)
    errors = [(rank, error) for rank, (error, _) in enumerate(packets) if error]
    if errors:
        raise RuntimeError(f"{stage}: {errors}")
    return [value for _, value in packets]


def prepare(runtime, native, shape, stride):
    import torch
    from .._machine import physical_device
    from .._runtime import _host_boot_id

    batch = getattr(runtime, "ep16_expert_batch", 0)
    shape = (*shape, batch)
    if runtime.direct_arena is not None:
        if runtime.direct_shape != shape:
            raise ValueError("EP16 direct needs a fresh Buffer for a different M/H/K/E or dtype")
        return runtime.direct_peers

    capacity, _, _, experts, _, _ = shape
    info = phase(
        runtime,
        "ep16-direct/topology",
        lambda: [list(shape), stride, _host_boot_id(), physical_device(), native.ep16_direct_pid()],
    )
    if not info[0][2] or any(entry[:3] != info[0][:3] for entry in info):
        raise ValueError("EP16 direct requires one host and identical packet layouts")
    if [entry[3] for entry in info] != list(range(16)) or len({entry[4] for entry in info}) != 16:
        raise ValueError("EP16 direct requires one process per physical NPU, ordered 0..15")

    arena = None
    table = None

    def allocate():
        nonlocal arena
        arena = native.Ep16DirectArena(capacity, experts, stride, bool(batch))
        return arena.export_to([entry[4] for entry in info])

    def connect():
        nonlocal table
        addresses = arena.connect(handles, runtime.rank, runtime.ep16_direct == "mesh-clos")
        table = torch.tensor(addresses, dtype=torch.int64, device=f"npu:{runtime.device}")
        torch.npu.current_stream(runtime.device).synchronize()

    try:
        handles = phase(runtime, "ep16-direct/export", allocate)
        phase(runtime, "ep16-direct/map", connect)
    except Exception:
        phase(runtime, "ep16-direct/undo-import", lambda: arena.release_peers() if arena is not None else None)
        raise
    runtime.direct_shape, runtime.direct_arena, runtime.direct_peers = shape, arena, table
    return table
