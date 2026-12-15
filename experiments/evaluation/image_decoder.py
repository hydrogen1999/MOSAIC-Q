"""Structural comparator for the public, ungauged one-hot grid formulation."""

import networkx as nx
import numpy as np
from experiments.strict_inference.core import canonical_groups


def structural_pixel_groups(bqm):
    # In this formulation positive couplings enforce within-pixel one-hot labels.
    # Strong negative residual chain edges can join fragments of one logical bit.
    # Neither rule uses original indices, private dimensions, or a decode map.
    positive = [float(w) for w in bqm.quadratic.values() if w > 0]
    tier = float(np.median(positive)) if positive else float("inf")
    graph = nx.Graph()
    graph.add_nodes_from(bqm.variables)
    for (u, v), w in bqm.quadratic.items():
        if w > 0 or w < -tier * (1 + 1e-6):
            graph.add_edge(u, v)
    groups = {v: i for i, c in enumerate(nx.connected_components(graph)) for v in c}
    return canonical_groups(groups)


def unary_signatures(bqm, groups):
    """Recovered cost summaries under the known clean grid formulation.

    The formula assumes one logical bit per contracted variable. Chain errors or
    defenses may violate it; these are predictions, not client pixel intensities.
    """
    positive = [float(w) for w in bqm.quadratic.values() if w > 0]
    gamma = 2 * float(np.median(positive)) if positive else 0.0
    signatures = {}
    for variable, group in groups.items():
        value = (
            2 * float(bqm.get_linear(variable))
            - 2 * sum(float(w) for w in bqm.adj[variable].values())
            + gamma
        )
        signatures.setdefault(str(group), []).append(value)
    return {
        "estimated_onehot_penalty": gamma,
        "sorted_unary_costs": {k: sorted(v) for k, v in signatures.items()},
        "scope": "Formula assumes the clean known grid encoding; not RGB reconstruction.",
    }
