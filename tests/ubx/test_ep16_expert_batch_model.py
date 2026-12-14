"""Guard model units, cost assumptions and the scientific A/B comparison."""
import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[2] / "experiments/ep16_expert_batch"
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("expert_batch_simulation", HERE / "simulate.py")
model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model)


def test_no_packet_cost_means_no_bandwidth_gain():
    assert model.costs(10, 512, 64, 0, 0, False) == (10, 10)
    assert model.costs(10, 512, 64, 0, .5, False) == (10, 10.5)


def test_issue_scope_overlap_and_break_even():
    a, b = model.costs(10, 512, 296, 10, .5, False)
    assert a == pytest.approx(15.12) and b == pytest.approx(13.46)
    assert model.costs(10, 512, 296, 10, .5, True) == (10, 10.5)
    # 28 independent cores: smaller issue reduction can be erased by packing.
    a, b = model.costs(10, 31, 11, 10, .5, False)
    assert b > a


def test_burst_and_single_writes_share_endpoint_capacity():
    net = model.network_plan
    singles = [dict(src=0,dst=4,bytes=4096,parent=-1,mesh=0) for _ in range(8)]
    burst = [dict(src=0,dst=4,bytes=32768,parent=-1,mesh=0)]
    a = net(singles,"clos","clos",50,200)
    b = net(burst,"clos","clos",50,200)
    assert a[2:4] == b[2:4]
    assert model.simulate(singles,a[0],a[1]) == pytest.approx(model.simulate(burst,b[0],b[1]))
