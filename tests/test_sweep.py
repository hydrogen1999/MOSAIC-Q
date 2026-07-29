from mosaic_q.eval.sweep import aggregate, sweep

TINY = {
    "families": ["complete"],
    "sizes": [10],
    "topologies": [{"hardware": "pegasus", "m": 5}],
    "seeds": [0],
}

def test_sweep_is_deterministic() -> None:
    rows_a, failures_a = sweep(**TINY)
    rows_b, failures_b = sweep(**TINY)
    assert rows_a == rows_b
    assert failures_a == failures_b == []

def test_sweep_records_chain_structure() -> None:
    rows, _ = sweep(**TINY)
    assert rows
    for row in rows:
        assert row["max_chain_len"] >= 1
        assert row["chain_strength"] > 0  # Ocean's uniform_torque_compensation

def test_mosaic_q_survives_gauge_at_sweep_scale() -> None:
    rows, _ = sweep(**TINY)
    gauge = {r["method"]: r["edge_f1"] for r in rows if r["regime"] == "gauge"}
    assert gauge["adaptive"] >= 0.9  # |J| is gauge-invariant

def test_aggregate_shapes() -> None:
    rows, _ = sweep(**TINY)
    summary = aggregate(rows)
    assert summary
    for entry in summary:
        assert entry["n_seeds"] == 1
        assert entry["ci95"] == 0.0  # single seed -> no spread
        assert 0.0 <= entry["mean_f1"] <= 1.0
