import numpy as np

from experiments.inversion2_neural.dataset import generate, labels_from
from experiments.inversion2_neural.eval import grouping_ari
from experiments.inversion2_neural.features import pair_features
from experiments.inversion2_neural.pair_model import precompute
from experiments.inversion2_neural.tree_decoder import (group_via_tree, load_tree, pair_proba, save_tree,
                                                        train_tree)

APPS = (("imageseg", dict(dims=3, k=2)), ("portfolio", dict(n=8)))

def _train_clean():
    feats, labs = [], []
    for app, kw in APPS:
        for seed in range(4):
            bqm, dm = generate(app, seed, **kw)
            f, l, _ = precompute(bqm, labels_from(app, bqm, dm)[0])
            feats.append(f); labs.append(l)
    return train_tree(feats, labs, seed=0)

def test_tree_groups_clean():
    bundle = _train_clean()
    for app, kw in APPS:
        for seed in (4, 5):                                      # held-out seeds
            bqm, dm = generate(app, seed, **kw)
            true, _ = labels_from(app, bqm, dm)
            assert grouping_ari(group_via_tree(bundle, bqm), true) >= 0.9

def test_tree_save_load_roundtrip(tmp_path):
    bundle = _train_clean()
    p = str(tmp_path / "t.joblib")
    save_tree(bundle, p)
    loaded = load_tree(p)
    bqm, _ = generate("portfolio", 7, n=8)
    _, feats = pair_features(bqm)
    assert np.allclose(pair_proba(bundle, feats), pair_proba(loaded, feats))
    assert loaded["feature_names"] == bundle["feature_names"]
