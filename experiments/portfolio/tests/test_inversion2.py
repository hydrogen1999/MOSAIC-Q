import numpy as np

from experiments.portfolio.decode import recover_sigma, rel_err_upto_scale
from experiments.portfolio.generator import dwave_portfolio
from experiments.portfolio.inversion2 import infer_decode_map, map_accuracy

def test_map_inferred_exactly_without_oracle():
    for n in (6, 8, 12):
        for seed in range(3):
            bqm, dm, gt = dwave_portfolio(n, seed=seed)
            dm_hat, diag = infer_decode_map(bqm, gt.price)
            acc = map_accuracy(dm_hat, dm)
            assert acc == 1.0, f"n={n} s{seed}: map acc {acc:.3f}, diag {diag}"

def test_sigma_recovered_without_oracle():
    for n in (6, 8, 12):
        for seed in range(3):
            bqm, dm, gt = dwave_portfolio(n, seed=seed)
            dm_hat, _ = infer_decode_map(bqm, gt.price)
            sig_hat, _ = recover_sigma(bqm, dm_hat, gt.price, alpha=gt.alpha)
            rel = rel_err_upto_scale(sig_hat, gt.sigma)
            assert rel < 1e-6, f"n={n} s{seed}: Sigma rel-err {rel:.2e} without the oracle map"

def test_clustering_separates_slack():

    for seed in range(3):
        bqm, dm, gt = dwave_portfolio(8, seed=seed)
        _, diag = infer_decode_map(bqm, gt.price)
        assert diag["slack_cluster_size"] == len(dm.slack_bits)
        assert diag["slack_score"] < 1e-3  # true slack rows vanish after gamma rank-1 removal
