from sklearn.metrics import adjusted_rand_score

from experiments.inversion2_neural.dataset import build_instance

def test_imageseg_entity_partition_roundtrips():
    from experiments.image_seg.generator import image_seg_qubo
    bqm, dm, _ = image_seg_qubo(3, 2, seed=0)
    expected = [dm.bit_to_px_case[v][0] for v in sorted(bqm.variables)]           # true pixel of each bit
    inst = build_instance("imageseg", seed=0, dims=3, k=2)
    assert inst["n_nodes"] == len(expected)
    assert adjusted_rand_score(expected, inst["entity"]) == 1.0
    assert set(inst["entity"].tolist()) == set(range(inst["n_entities"]))
    assert inst["ancilla"].sum() == 0                                             # image-seg: no ancilla

def test_portfolio_entity_and_ancilla_roundtrip():
    from experiments.portfolio.generator import dwave_portfolio
    bqm, dm, _ = dwave_portfolio(6, seed=0)
    qs = sorted(bqm.variables)
    expected = [dm.share_bits[v][0] if v in dm.share_bits else dm.n_stocks for v in qs]
    n_slack = sum(1 for v in qs if v not in dm.share_bits)
    inst = build_instance("portfolio", seed=0, n=6)
    assert adjusted_rand_score(expected, inst["entity"]) == 1.0
    assert inst["ancilla"].sum() == n_slack
    assert n_slack >= 1                                                           # portfolio has slack bits

def test_graph_arrays_wellformed():
    inst = build_instance("portfolio", seed=1, n=8)
    assert inst["node_feat"].shape == (inst["n_nodes"], 2)
    assert inst["edges"].shape[1] == 2 and inst["edge_feat"].shape[1] == 3
    assert inst["edge_feat"].shape[0] == inst["edges"].shape[0]
    assert int(inst["edges"].max()) < inst["n_nodes"]                            # edges reference valid nodes

def test_size_generalization_shapes_vary():
    small = build_instance("portfolio", seed=0, n=6)
    large = build_instance("portfolio", seed=0, n=12)
    assert large["n_nodes"] > small["n_nodes"]                                    # larger instance -> more bits
    assert small["node_feat"].shape[1] == large["node_feat"].shape[1] == 2       # size-invariant feature dim
