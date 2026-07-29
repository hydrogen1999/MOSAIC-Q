from experiments.inversion2_neural.baselines import structural_grouping
from experiments.inversion2_neural.dataset import generate, labels_from
from experiments.inversion2_neural.eval import grouping_ari

def test_v1_imageseg_exact_on_clean():
    for seed in range(3):
        bqm, dm = generate("imageseg", seed, dims=3, k=2)
        true, _ = labels_from("imageseg", bqm, dm)
        assert grouping_ari(structural_grouping("imageseg", bqm), true) == 1.0

def test_v1_portfolio_exact_on_clean():
    for n in (6, 8):
        for seed in range(3):
            bqm, dm = generate("portfolio", seed, n=n)
            true, _ = labels_from("portfolio", bqm, dm)
            assert grouping_ari(structural_grouping("portfolio", bqm), true) == 1.0
