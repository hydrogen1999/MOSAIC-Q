"""Client solution quality measured against the unchanged original objective."""

from functools import lru_cache
import json
import dimod
import numpy as np
from .common import serialize_bqm, deserialize_bqm


def validate_parameters(properties, parameters):
    for key, range_key in [
        ("num_reads", "num_reads_range"),
        ("annealing_time", "annealing_time_range"),
    ]:
        if range_key not in properties:
            raise ValueError(f"Missing solver property: {range_key}")
        low, high = properties[range_key]
        if not low <= parameters[key] <= high:
            raise ValueError(f"{key} outside solver range")
    if int(parameters["num_reads"]) != parameters["num_reads"]:
        raise ValueError("num_reads must be an integer")


@lru_cache(maxsize=64)
def exact_bounds(serialized):
    b = deserialize_bqm(json.loads(serialized))
    if len(b.variables) > 20:
        return None
    energies = dimod.ExactSolver().sample(b).record.energy
    return {
        "minimum": float(energies.min()),
        "maximum": float(energies.max()),
        "n_states": int(len(energies)),
        "certificate": "complete logical-state enumeration",
    }


def evaluate_samples(sampleset, embedding, logical, family=None):
    if sampleset.vartype != dimod.SPIN:
        raise ValueError("Expected physical SPIN samples")
    if set(embedding) != set(logical.variables):
        raise ValueError("Incomplete client embedding")
    if any(not qs for qs in embedding.values()):
        raise ValueError("Empty chain")
    index = {int(v): i for i, v in enumerate(sampleset.variables)}
    if any(q not in index for qs in embedding.values() for q in qs):
        raise ValueError("Physical sample misses a chain qubit")
    samples = np.asarray(sampleset.record.sample)
    weights = np.asarray(sampleset.record.num_occurrences, dtype=np.int64)
    if len(samples) == 0 or (weights <= 0).any():
        raise ValueError("Empty/invalid sample weights")
    if not np.isin(samples, [-1, 1]).all():
        raise ValueError("Non-spin sample")
    variables = sorted(logical.variables)
    decoded = []
    breaks = []
    for v in variables:
        values = samples[:, [index[q] for q in embedding[v]]]
        decoded.append(np.where(values.sum(axis=1) >= 0, 1, -1))
        breaks.append((values != values[:, 0:1]).any(axis=1))
    decoded = np.stack(decoded, axis=1)
    broken = np.stack(breaks, axis=1)
    energies = logical.energies((decoded, variables))
    total = int(weights.sum())
    intact = ~broken.any(axis=1)
    intact_n = int(weights[intact].sum())
    mean = lambda x: float(np.average(x, weights=weights))
    result = {
        "num_reads": total,
        "unique_physical_records": len(samples),
        "mean_chain_break_fraction": mean(broken.mean(axis=1)),
        "any_chain_break_fraction": mean(broken.any(axis=1)),
        "per_chain_break_fraction": {str(v): mean(broken[:, i]) for i, v in enumerate(variables)},
        "best_original_energy": float(energies.min()),
        "mean_original_energy": mean(energies),
        "intact_read_fraction": intact_n / total,
        "intact_best_original_energy": float(energies[intact].min()) if intact_n else None,
        "intact_mean_original_energy": float(np.average(energies[intact], weights=weights[intact]))
        if intact_n
        else None,
        "decoded_variables": list(map(int, variables)),
        "decoded_samples": decoded.tolist(),
        "decoded_original_energies": energies.tolist(),
        "num_occurrences": weights.tolist(),
        "decoder": "majority vote; ties +1; all samples retained",
        "energy_boundary": "original logical SPIN objective, including offset",
    }
    reference = exact_bounds(json.dumps(serialize_bqm(logical), sort_keys=True))
    result["exact_reference"] = reference
    if reference:
        emin, emax = reference["minimum"], reference["maximum"]
        optimal = np.isclose(energies, emin, rtol=1e-9, atol=1e-8)
        regret = (energies - emin) / (emax - emin) if emax > emin else np.zeros_like(energies)
        result.update(
            optimal_read_fraction=mean(optimal),
            best_normalized_regret=float(regret.min()),
            mean_normalized_regret=mean(regret),
            intact_optimal_read_fraction=float(np.average(optimal[intact], weights=weights[intact]))
            if intact_n
            else None,
        )
    if family == "mis":
        vi = {v: i for i, v in enumerate(variables)}
        x = (decoded + 1) // 2
        violations = np.zeros(len(samples), int)
        for u, v in logical.quadratic:
            violations += x[:, vi[u]] * x[:, vi[v]]
        feasible = violations == 0
        result["feasible_read_fraction"] = mean(feasible)
        result["best_feasible_original_energy"] = (
            float(energies[feasible].min()) if feasible.any() else None
        )
    return result
