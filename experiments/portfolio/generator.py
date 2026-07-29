from __future__ import annotations

import math
from dataclasses import dataclass

import dimod
import numpy as np

@dataclass(frozen=True)
class DecodeMap:

    share_bits: dict[int, tuple[int, int]]  # logical var -> (stock index, share place-value 2**b)
    slack_bits: dict[int, float]            # logical var -> money place-value (g * 2**b)
    slack_granularity: float
    n_stocks: int

@dataclass(frozen=True)
class GroundTruth:

    sigma: np.ndarray   # (n, n) covariance
    price: np.ndarray   # (n,)
    ret: np.ndarray     # (n,) average returns
    budget: float
    alpha: float
    gamma: float
    max_shares: np.ndarray  # (n,) U_a

def _add_square(bqm: dimod.BinaryQuadraticModel, terms: list[tuple[str, float]],
                scale: float, const: float = 0.0) -> None:

    for v1, c1 in terms:
        for v2, c2 in terms:  # all ordered pairs -> quadratic coeff is 2*c_i*c_j, as (Σt)^2 needs
            p = scale * c1 * c2
            if v1 == v2:
                bqm.add_linear(v1, p)
            else:
                bqm.add_quadratic(v1, v2, p)
    for v, c in terms:
        bqm.add_linear(v, 2.0 * scale * const * c)
    bqm.offset += scale * const * const

def _add_bilinear(bqm: dimod.BinaryQuadraticModel, ta: list[tuple[str, float]],
                  tb: list[tuple[str, float]], scale: float) -> None:

    for v1, c1 in ta:
        for v2, c2 in tb:
            p = scale * c1 * c2
            if v1 == v2:
                bqm.add_linear(v1, p)
            else:
                bqm.add_quadratic(v1, v2, p)

def _bounded_coeffs(U: int) -> list[int]:

    U = int(U)
    if U <= 0:
        return [1]
    coeffs, total, b = [], 0, 0
    while total < U:
        c = min(2 ** b, U - total)
        coeffs.append(c)
        total += c
        b += 1
    return coeffs

def _encode_coeffs(U: int, encoding: str, rng) -> list[int]:

    U = int(max(1, U))
    if encoding == "bounded":
        return _bounded_coeffs(U)
    if encoding == "arithmetic":
        coeffs, total, c = [], 0, 1
        while total < U:
            coeffs.append(c); total += c; c += 1
        return coeffs
    if encoding == "random":
        coeffs, total = [1], 1
        while total < U:
            coeffs.append(int(rng.integers(1, total + 2))); total += coeffs[-1]
        return coeffs
    ks = max(1, int(math.ceil(math.log2(U + 1))))
    return [2 ** b for b in range(ks)]

def dwave_portfolio(n: int, seed: int = 0, *, alpha: float = 0.5, gamma: float | None = None,
                    budget: float | None = None, n_factors: int = 3, max_bits: int = 3,
                    encoding: str = "binary", gamma_factor: float = 1.0,
                    ) -> tuple[dimod.BinaryQuadraticModel, DecodeMap, GroundTruth]:

    rng = np.random.default_rng(seed)
    fac = 0.4 * rng.standard_normal((n, n_factors))
    sigma = fac @ fac.T + np.diag(rng.uniform(0.05, 0.25, n))
    price = rng.uniform(10.0, 100.0, n)
    ret = rng.uniform(-0.02, 0.05, n)
    if budget is None:
        budget = 6.0 * float(np.median(price))
    max_shares = np.minimum(2 ** max_bits - 1,
                            np.maximum(1, np.floor(budget / price)).astype(int))
    cov_price = sigma * np.outer(price, price)  # C[a,b] = cov*price*price

    bqm = dimod.BinaryQuadraticModel(dimod.BINARY)
    vid = 0  # sequential INTEGER variable labels (embed_problem casts labels to int)
    share_atoms: list[list[tuple[int, float]]] = []
    share_bits: dict[int, tuple[int, int]] = {}
    for s in range(n):
        coeffs = _encode_coeffs(int(max_shares[s]), encoding, rng)
        atoms = []
        for c in coeffs:
            atoms.append((vid, float(c)))
            share_bits[vid] = (s, int(c))
            vid += 1
        share_atoms.append(atoms)

    # slack z in [0, B] at granularity g = cheapest share, so sum p.x + z = B is representable.
    g = float(price.min())
    kz = max(1, int(math.ceil(math.log2(budget / g + 1))))
    slack_atoms: list[tuple[int, float]] = []
    slack_bits: dict[int, float] = {}
    for b in range(kz):
        pv = g * (2 ** b)
        slack_atoms.append((vid, pv))
        slack_bits[vid] = pv
        vid += 1

    # objective: alpha * risk  -  returns
    for a in range(n):
        for b in range(n):
            _add_bilinear(bqm, share_atoms[a], share_atoms[b], alpha * float(cov_price[a, b]))
    for s in range(n):
        r_s = float(price[s] * ret[s])
        for var, pv in share_atoms[s]:
            bqm.add_linear(var, -r_s * pv)

    # budget penalty: gamma * (sum_a price_a x_a + z - B)^2
    if gamma is None:
        gamma = 10.0 * alpha * float(np.abs(cov_price).max()) * float(max_shares.max() ** 2)
    gamma *= gamma_factor
    money = [(var, float(price[s]) * pv) for s in range(n) for var, pv in share_atoms[s]]
    money += slack_atoms
    _add_square(bqm, money, gamma, const=-float(budget))

    dm = DecodeMap(share_bits, slack_bits, g, n)
    gt = GroundTruth(sigma, price, ret, float(budget), float(alpha), float(gamma), max_shares)
    return bqm.change_vartype(dimod.SPIN, inplace=False), dm, gt

def analytic_objective(x: np.ndarray, slack_count: int, gt: GroundTruth, dm: DecodeMap) -> float:

    cov_price = gt.sigma * np.outer(gt.price, gt.price)
    risk = float(x @ cov_price @ x)
    returns = float((gt.price * gt.ret) @ x)
    slack_money = dm.slack_granularity * slack_count
    penalty = gt.gamma * (float(gt.price @ x) + slack_money - gt.budget) ** 2
    return gt.alpha * risk - returns + penalty
