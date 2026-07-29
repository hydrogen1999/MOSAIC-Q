from __future__ import annotations

import argparse
from typing import Any, cast

import dimod
import numpy as np

from mosaic_q.attack import ChainInferConfig, deaggregate, infer_chains
from mosaic_q.attack.dequadratize import dequadratize, infer_ancillas, infer_penalty
from mosaic_q.embedding import embed_problem, physical_gauge
from mosaic_q.hardware import apply_scaling, inject_ice, scale_factor
from mosaic_q.metrics import match_chains
from mosaic_q.quadratize import quadratize, random_hubo

def hubo_pipeline(
    n: int = 12,
    n_terms: int = 6,
    order: int = 3,
    strength: float = 5.0,
    m: int = 6,
    method: str = "spike",
    gauge: bool = False,
    auto_scale: bool = False,
    ice_sigma: float = 0.0,
    tol: float = 1e-6,
    seed: int = 0,
) -> dict[str, Any]:

    poly = random_hubo(n=n, n_terms=n_terms, order=order, seed=seed)
    qubo, key = quadratize(poly, strength=strength)
    # Ocean names ancillas '4*5', literally spelling the product. A submission carries qubit
    # indices, not names, so the client relabels to integers — which also denies the attack a
    # channel it must not use.
    relabel = {v: i for i, v in enumerate(sorted(qubo.variables, key=str))}
    qubo = cast(Any, qubo).relabel_variables(relabel, inplace=False)
    key_ancillas = {relabel[a]: tuple(relabel[x] for x in pair) for a, pair in key.ancillas.items()}
    key_poly = {frozenset(relabel[v] for v in t): w for t, w in key.poly.items()}

    ising = qubo.change_vartype(dimod.SPIN, inplace=False)
    ei, gt = embed_problem(ising, "pegasus", m, None, seed)

    # the physical ladder the QPU really applies
    if gauge:
        ei, _flipped = physical_gauge(ei, seed)
    if auto_scale:
        ei = apply_scaling(ei, scale_factor(ei))
    if ice_sigma > 0:
        ei = inject_ice(ei, ice_sigma, seed)

    # ---------------- keyless attack ----------------
    chains = infer_chains(ei, ChainInferConfig(method=method))
    rec_h, rec_J = deaggregate(ei, chains)
    recovered_ising = dimod.BinaryQuadraticModel.from_ising(dict(rec_h), dict(rec_J))
    # the hardware's vartype is public, so converting back costs the adversary nothing
    recovered_qubo = recovered_ising.change_vartype(dimod.BINARY, inplace=False)

    lam = infer_penalty(recovered_qubo)
    ancillas = infer_ancillas(recovered_qubo, tol=tol)
    rec_terms = dequadratize(recovered_qubo, ancillas, lam) if lam else {}

    # ---------------- scoring (uses the key; the attack never did) ----------------
    matched = match_chains(chains, gt)
    to_logical = {i: matched[i] for i in range(len(chains))}
    true_anc = set(key_ancillas)
    got_anc = {to_logical.get(a, a) for a in ancillas}
    anc_recall = len(got_anc & true_anc) / len(true_anc) if true_anc else float("nan")

    named: dict[frozenset[Any], float] = {}
    for term, w in rec_terms.items():
        mapped = frozenset(to_logical.get(v, v) for v in term)
        named[mapped] = w
    hi = {t: w for t, w in named.items() if len(t) >= order}
    true_hi = set(key_poly)
    recall = len(set(hi) & true_hi) / len(true_hi) if true_hi else float("nan")
    precision = len(set(hi) & true_hi) / len(hi) if hi else 0.0
    errs = [
        abs(hi[t] - key_poly[t]) / abs(key_poly[t])
        for t in set(hi) & true_hi
        if abs(key_poly[t]) > 1e-9
    ]
    # lambda is only recoverable UP TO THE GLOBAL SCALE, and that is the point: the motif
    # (-2L, -2L, +L, +3L) is scale-INVARIANT, so auto_scale rescales lambda along with
    # everything else. Comparing the inferred lambda to the client's original `strength` asks
    # whether a scale-invariant quantity kept an absolute value it was never entitled to, and
    # reports 0% even where ancilla recall is 0.800. The metric was wrong, not the attack.
    # A metric that cannot be right is deleted rather than patched into looking right; what is
    # meaningful here is whether the ancillas and terms come back, which the rest measures.
    return {
        "anc_recall": anc_recall,
        "term_precision": precision,
        "term_recall": recall,
        "max_coef_err": max(errs) if errs else float("nan"),
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic_q.eval.hubo_pipeline")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--terms", type=int, default=6)
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--m", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args(argv)

    print("A HUBO client, attacked from the PHYSICAL Ising alone (our stated threat model).")
    print("Ladder applied cumulatively, as the real submission path applies it.")
    print()
    header = f"{'ladder':<34}{'anc R':>8}{'term P':>8}{'term R':>8}{'coef err':>11}"
    print(header)
    print("-" * len(header))
    ladders: list[tuple[str, dict[str, Any]]] = [
        ("embed only", {}),
        ("+ auto_scale", {"auto_scale": True}),
        ("+ gauge", {"gauge": True, "auto_scale": True}),
        ("+ ICE 0.02 (tol 1e-6)", {"gauge": True, "auto_scale": True, "ice_sigma": 0.02}),
        (
            "+ ICE 0.02 (tol matched 5e-2)",
            {"gauge": True, "auto_scale": True, "ice_sigma": 0.02, "tol": 5e-2},
        ),
    ]
    for label, kwargs in ladders:
        rows = []
        for s in range(args.seeds):
            try:
                rows.append(
                    hubo_pipeline(
                        n=args.n, n_terms=args.terms, order=args.order, m=args.m, seed=s, **kwargs
                    )
                )
            except Exception as e:  # noqa: BLE001 - a failed rung is a result, not a crash
                rows.append(
                    {
                        "anc_recall": 0.0,
                        "term_precision": 0.0,
                        "term_recall": 0.0,
                        "max_coef_err": float("nan"),
                        "err": f"{type(e).__name__}",
                    }
                )
        print(
            f"{label:<34}"
            f"{np.nanmean([r['anc_recall'] for r in rows]):>8.3f}"
            f"{np.nanmean([r['term_precision'] for r in rows]):>8.3f}"
            f"{np.nanmean([r['term_recall'] for r in rows]):>8.3f}"
            f"{np.nanmean([r['max_coef_err'] for r in rows]):>11.2e}"
        )
    print()
    print("gauge flips coupler signs, and the reduction motif IS a sign pattern (-2L, -2L, +L).")
    print("ICE perturbs the exact values the motif match reads. Both are predicted to hurt.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
