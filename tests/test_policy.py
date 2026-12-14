from dataclasses import asdict

import pytest

from jointkv.policy import Configuration, JointKVPolicy, placements


@pytest.mark.parametrize("n", [28, 32, 48])
@pytest.mark.parametrize("strategy", ["front", "back", "uniform", "grouped"])
def test_placement(n, strategy):
    for r in range(n + 1):
        p = placements(n, r, strategy)
        assert len(p) == len(set(p)) == r
        assert all(0 <= x < n for x in p)


def test_lookup_does_not_use_test_or_overbudget():
    rows = [
        dict(
            status="ok",
            split="calibration",
            model="m",
            context=10,
            batch=1,
            tpot_ms=10,
            configuration=dict(ratio=0.0, distance=0, placement="front"),
        ),
        dict(
            status="ok",
            split="test",
            model="m",
            context=10,
            batch=1,
            tpot_ms=0.1,
            configuration=dict(ratio=0.5, distance=0, placement="front"),
        ),
    ]
    p = JointKVPolicy(rows)
    assert p.select("m", 10, 1, 300, 10, 100).ratio == 0
    with pytest.raises(ValueError):
        p.select("m", 10, 1, 299, 10, 100)
    with pytest.raises(ValueError):
        p.select("other", 10, 1, 300, 10, 100)


def test_migration_units():
    a = Configuration(0, 0, "front")
    b = Configuration(0.5, 0, "front")
    rows = [
        dict(
            status="ok",
            split="calibration",
            model="m",
            context=10,
            batch=1,
            tpot_ms=t,
            configuration=asdict(c),
        )
        for c, t in [(a, 10), (b, 9)]
    ]
    assert (
        JointKVPolicy(rows)
        .select("m", 10, 1, 2000, 10, 100, current=a, horizon=1, bandwidth_bytes_s=100)
        .ratio
        == 0
    )
