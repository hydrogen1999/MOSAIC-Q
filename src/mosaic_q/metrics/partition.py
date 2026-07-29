from __future__ import annotations

from typing import Any

from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

Chain = frozenset[int]

def as_labels(chains: list[Chain], qubits: list[int]) -> list[int]:

    lookup: dict[int, int] = {}
    for index, chain in enumerate(chains):
        for qubit in chain:
            lookup[qubit] = index
    return [lookup.get(q, -1 - j) for j, q in enumerate(qubits)]

def singleton_baseline(qubits: list[int]) -> list[Chain]:

    return [frozenset({q}) for q in qubits]

def partition_scores(
    recovered: list[Chain], truth: list[Chain], qubits: list[int]
) -> dict[str, Any]:

    true_labels = as_labels(truth, qubits)
    got = set(recovered)
    tset = set(truth)

    recall = len(tset & got) / len(tset) if tset else float("nan")
    precision = len(tset & got) / len(got) if got else 0.0
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) else 0.0

    # what a strategy containing no attack already scores, on the same instance
    nothing = singleton_baseline(qubits)
    floor_recall = len(tset & set(nothing)) / len(tset) if tset else float("nan")

    singletons = sum(1 for c in truth if len(c) == 1)
    multi = [c for c in truth if len(c) > 1]
    return {
        "ari": round(float(adjusted_rand_score(true_labels, as_labels(recovered, qubits))), 4),
        "ami": round(
            float(adjusted_mutual_info_score(true_labels, as_labels(recovered, qubits))), 4
        ),
        "chain_precision": round(precision, 4),
        "chain_recall": round(recall, 4),
        "chain_f1": round(f1, 4),
        # the do-nothing floor for recall, which is why recall alone is banned
        "recall_floor": round(floor_recall, 4),
        "singleton_fraction": round(singletons / len(truth), 4) if truth else float("nan"),
        # recall restricted to chains the floor cannot reach: it is 0 there by construction
        "multi_only_recall": (
            round(len(set(multi) & got) / len(multi), 4) if multi else float("nan")
        ),
        "n_true": len(truth),
        "n_recovered": len(got),
    }
