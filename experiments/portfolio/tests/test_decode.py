import numpy as np

from experiments.portfolio.decode import (
    recover_gamma, recover_sigma, rel_err_upto_scale, sigma_from_weights,
)
from experiments.portfolio.generator import dwave_portfolio

def _true_weights(dm, gt):
    return {**{v: gt.price[s] * pv for v, (s, pv) in dm.share_bits.items()},
            **{v: pv for v, pv in dm.slack_bits.items()}}

def test_gamma_recovered_from_slack():
    bqm, dm, gt = dwave_portfolio(6, seed=0)
    if len(dm.slack_bits) < 2:  # need >=2 slack bits for a slack-slack coupling
        return
    assert abs(recover_gamma(bqm, dm) - gt.gamma) <= 1e-6 * (1 + gt.gamma)

def test_sigma_exact_with_map_and_alpha():

    for seed in range(3):
        bqm, dm, gt = dwave_portfolio(6, seed=seed)
        sigma_hat, _ = recover_sigma(bqm, dm, gt.price, alpha=gt.alpha)
        mask = np.isfinite(sigma_hat)
        rel = np.linalg.norm(sigma_hat[mask] - gt.sigma[mask]) / np.linalg.norm(gt.sigma[mask])
        assert rel < 1e-6, f"seed{seed}: Sigma rel-err {rel}"

def test_sigma_upto_scale_without_alpha():

    bqm, dm, gt = dwave_portfolio(6, seed=1)
    sigma_hat, _ = recover_sigma(bqm, dm, gt.price, alpha=1.0)  # alpha unknown -> up to scale
    assert rel_err_upto_scale(sigma_hat, gt.sigma) < 1e-6

def test_penalty_burial_amplifies_weight_error():

    bqm, dm, gt = dwave_portfolio(8, seed=0)
    burial = gt.gamma / (gt.alpha * float(np.abs(gt.sigma * np.outer(gt.price, gt.price)).max()))
    assert burial > 100.0, f"expected heavy penalty burial, got {burial}"

    w_true = _true_weights(dm, gt)
    sig_true, _ = sigma_from_weights(bqm, dm, gt.alpha, w_true)
    assert rel_err_upto_scale(sig_true, gt.sigma) < 1e-6  # exact with the true weights

    rng = np.random.default_rng(0)
    w_pert = {k: v * (1.0 + 0.02 * float(rng.standard_normal())) for k, v in w_true.items()}
    sig_pert, _ = sigma_from_weights(bqm, dm, gt.alpha, w_pert)
    assert rel_err_upto_scale(sig_pert, gt.sigma) > 0.3  # 2% weight error -> catastrophic
