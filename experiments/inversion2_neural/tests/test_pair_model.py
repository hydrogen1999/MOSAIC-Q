from experiments.inversion2_neural.dataset import generate, labels_from
from experiments.inversion2_neural.eval import grouping_ari
from experiments.inversion2_neural.pair_model import group_via_pairs, precompute, train_pair_decoder

def _load(specs):
    out = []
    for app, params, seed in specs:
        bqm, dm = generate(app, seed, **params)
        ent, _ = labels_from(app, bqm, dm)
        feats, lab, _ = precompute(bqm, ent)
        out.append((app, bqm, ent, feats, lab))
    return out

def test_pairwise_decoder_size_generalizes():
    train_specs = ([("portfolio", {"n": n}, s) for n in (6, 8) for s in range(4)]
                   + [("imageseg", {"dims": 3, "k": 2}, s) for s in range(4)])
    test_specs = [("portfolio", {"n": 16}, 0), ("portfolio", {"n": 20}, 1),   # strictly larger than train
                  ("imageseg", {"dims": 5, "k": 2}, 0)]
    train, test = _load(train_specs), _load(test_specs)
    model, _ = train_pair_decoder([x[3] for x in train], [x[4] for x in train], epochs=400)
    for app, bqm, ent, _, _ in test:
        ari = grouping_ari(group_via_pairs(model, bqm, len(ent), 0.5), ent)
        assert ari >= 0.9, (app, len(ent), ari)                              # generalizes to larger sizes
