import math

import numpy as np

from experiments.portfolio.generator import analytic_objective, dwave_portfolio

def _sample(x, slack_count, dm):

    s = {}
    for var, (stock, pv) in dm.share_bits.items():
        b = pv.bit_length() - 1  # pv == 2**b
        s[var] = 1 if ((int(x[stock]) >> b) & 1) else -1
    for var, pv in dm.slack_bits.items():
        b = round(math.log2(pv / dm.slack_granularity))
        s[var] = 1 if ((int(slack_count) >> b) & 1) else -1
    return s

def test_shapes_and_decode_map_total():
    bqm, dm, gt = dwave_portfolio(6, seed=0)
    assert bqm.vartype.name == "SPIN"
    assert dm.n_stocks == 6
    # every logical variable is accounted for as either a share bit or a slack bit
    assert set(bqm.variables) == set(dm.share_bits) | set(dm.slack_bits)
    assert gt.sigma.shape == (6, 6)

def test_energy_roundtrip_exact():

    for seed in range(3):
        bqm, dm, gt = dwave_portfolio(6, seed=seed)
        kz = len(dm.slack_bits)
        rng = np.random.default_rng(1000 + seed)
        for _ in range(150):
            x = np.array([int(rng.integers(0, int(gt.max_shares[s]) + 1)) for s in range(gt.sigma.shape[0])])
            c = int(rng.integers(0, 2 ** kz))
            e_bqm = bqm.energy(_sample(x, c, dm))
            e_ana = analytic_objective(x, c, gt, dm)
            assert abs(e_bqm - e_ana) <= 1e-6 * (1 + abs(e_ana)), f"seed{seed} x={x} c={c}: {e_bqm} vs {e_ana}"

def test_wrong_placevalue_breaks_roundtrip():

    bqm, dm, gt = dwave_portfolio(6, seed=0)
    # corrupt: swap one share bit's place-value
    bad = dict(dm.share_bits)
    v = next(iter(bad))
    stock, pv = bad[v]
    bad[v] = (stock, pv * 2)
    dm_bad = type(dm)(bad, dm.slack_bits, dm.slack_granularity, dm.n_stocks)
    x = np.array([1] * gt.sigma.shape[0])
    e_bqm = bqm.energy(_sample(x, 0, dm_bad))
    e_ana = analytic_objective(x, 0, gt, dm_bad)
    assert abs(e_bqm - e_ana) > 1e-6  # the corruption is detectable
