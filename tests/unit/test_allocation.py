"""Small policy and budget checks without GPU execution."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from jointkv.benchmark.extension import ExtensionGrid, ablation_policy, migration_bandwidth
from jointkv.policy import Configuration, EWMAPrefetch, JointKVPolicy, migration_seconds


def measurement(c, latency, peak=1):
    return dict(
        configuration=asdict(c),
        tpot_ms=latency,
        peak_delta_mib=peak,
        status="ok",
        model="m",
        context=8192,
        batch=1,
        split="calibration",
    )


def test_grid_preserves_focus_and_placement_controls():
    cfg = SimpleNamespace(
        num_hidden_layers=48,
        hidden_size=5120,
        num_attention_heads=40,
        num_key_value_heads=8,
        intermediate_size=13824,
    )
    grid = ExtensionGrid.for_request(cfg, 8192, 1, 8)
    assert grid.focus == 512
    assert grid.count(512, 1) == 10
    assert grid.count(512, 2) == 9
    assert Configuration(10 / 48, 1, "front") in grid.candidates()
    assert ExtensionGrid.for_request(cfg, 4096, 2, 8).focus == 1024


def test_lookup_uses_largest_peak_and_median_and_first_tie():
    c1, c2 = Configuration(0, 1), Configuration(0, 2)
    rows = [measurement(c1, t) for t in [2, 2, 100]] + [measurement(c2, 2)]
    args = ("m", 8192, 1, 512 * 2**20, 48, 32 * 2**20)
    assert JointKVPolicy(rows).select(*args) == c1
    rows[0]["peak_delta_mib"] = 513
    assert JointKVPolicy(rows).select(*args) == c2


@pytest.mark.parametrize("mode,index", [("RDP", 0), ("D", 1), ("RD", 2), ("R", 3)])
def test_ablations(mode, index):
    configs = [
        Configuration(0.5, 2, "back"),
        Configuration(0, 1, "front"),
        Configuration(0.5, 1),
        Configuration(0.5, 0),
    ]
    policy = ablation_policy([measurement(c, i) for i, c in enumerate(configs)], mode)
    assert policy.select("m", 8192, 1, 4096 * 2**20, 48, 32 * 2**20) == configs[index]


def test_migration_counts_both_directions():
    bandwidth = migration_bandwidth([dict(h2d=100, d2h=200, migration_ms=300)])
    assert (
        migration_seconds(
            Configuration(0.5, 1, "front"), Configuration(0.5, 1, "back"), 4, 100, bandwidth
        )
        == 0.4
    )


def test_prefetch_limits():
    ewma = EWMAPrefetch()
    assert ewma.distance(100, 1) == 0
    ewma.observe(10, 1)
    assert ewma.distance(100, 1) == 4
    assert ewma.distance(20, 10) == 2
    ewma.observe(0, 1)
    assert ewma.copy_ms == 8
