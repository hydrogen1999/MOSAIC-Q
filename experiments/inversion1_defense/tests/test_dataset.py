import numpy as np

from experiments.inversion1_defense.dataset import collate, instance_from_arrays, split_names

def _tiny(n_nodes, edges, seed=0):
    rng = np.random.default_rng(seed)
    nf = rng.random((n_nodes, 2)).astype(np.float32)
    ef = rng.random((len(edges), 6)).astype(np.float32)
    el = rng.integers(0, 2, len(edges))
    ci = rng.integers(0, max(1, n_nodes // 2), n_nodes)
    return instance_from_arrays(nf, np.array(edges), ef, el, ci)

def test_collate_offsets_disjoint_union():
    a = _tiny(3, [[0, 1], [1, 2]])
    b = _tiny(4, [[0, 1], [2, 3], [1, 3]])
    batch = collate([a, b])
    assert batch["n_nodes"] == 7 and batch["n_graphs"] == 2
    # graph b's edges must be offset by graph a's node count (3)
    assert batch["edges"][2:].min() >= 3
    assert list(batch["edge_graph"]) == [0, 0, 1, 1, 1]
    assert batch["edge_feat"].shape == (5, 6)

def test_incidence_covers_both_directions():
    a = _tiny(3, [[0, 1], [1, 2]])
    assert a["inc_center"].shape[0] == 2 * a["edges"].shape[0]   # each edge -> 2 directed entries

def test_triangle_incidence_and_collate_offset():
    a = _tiny(3, [[0, 1], [1, 2], [0, 2]])       # triangle {0,1,2}: each of 3 edges has 1 common neighbour
    assert a["tri_host"].shape[0] == 3
    batch = collate([a, _tiny(3, [[0, 1], [1, 2], [0, 2]])])
    assert batch["tri_host"].shape[0] == 6
    assert batch["tri_e1"][3:].min() >= 3        # 2nd graph's triangle edge-ids offset by graph a's 3 edges

def _fake_manifest():
    rows = []
    for app in ("maxcut", "portfolio"):
        for sk in ("s1", "s2"):
            for seed in range(3):
                eid = f"{app}|{sk}|seed{seed}"
                for dfn in ("none", "D1_noise", "D2_intrachain_asym"):
                    rows.append({"name": f"{eid}_{dfn}", "embed_id": eid, "app": app, "size_key": sk,
                                 "defense": dfn, "seed": seed, "n_chains": 10 if sk == "s2" else 5,
                                 "effective": 0.8})
    return rows

def test_split_keeps_embeddings_disjoint_and_whole():
    m = _fake_manifest()
    sp = split_names(m, mode="embedding", seed=1)
    name2embed = {r["name"]: r["embed_id"] for r in m}
    embed2split = {}
    for split, names in sp.items():
        for nm in names:
            e = name2embed[nm]
            assert embed2split.setdefault(e, split) == split      # no embed_id straddles two splits
    # every instance placed exactly once
    assert sum(len(v) for v in sp.values()) == len(m)

def test_leave_app_out_puts_whole_app_in_test():
    m = _fake_manifest()
    sp = split_names(m, mode="leave_app_out", holdout_app="portfolio", seed=0)
    name2app = {r["name"]: r["app"] for r in m}
    assert all(name2app[nm] == "portfolio" for nm in sp["test"])
    assert all(name2app[nm] != "portfolio" for nm in sp["train"] + sp["val"])
