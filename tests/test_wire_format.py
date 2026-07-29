import networkx as nx
import numpy as np

from mosaic_q.embedding import embed_problem
from mosaic_q.embedding.embed import canonical_edge, target_graph
from mosaic_q.problems import mis_ising

def refute(present: set, ei, target):

    used = ei.qubits()
    refuted = set()
    for a, b in ei.J:
        common = (set(target.neighbors(a)) & set(target.neighbors(b))) & used
        for p in common:
            if (canonical_edge((a, p)) in present) != (canonical_edge((b, p)) in present):
                refuted.add(canonical_edge((a, b)))
                break
    return refuted

def score(present, ei, gt, target):
    q2l = gt.qubit_to_logical()
    ce = {e for e in ei.J if q2l.get(e[0]) is not None and q2l[e[0]] == q2l.get(e[1])}
    pe = set(ei.J) - ce
    r = refute(present, ei, target)
    return len(r & ce), len(r & pe) / len(pe) if pe else float("nan")

print("Does the support channel survive the wire format? (MIS, 3 seeds, pegasus m=6)")
print(f"{'E_phys definition':<42}{'FALSE ACC':>11}{'prob refuted':>14}")
print("-" * 67)
for label, mode in (
    ("A. raw dict membership (current code)", "dict"),
    ("B. nonzero support of DENSE wire vector", "nonzero"),
    ("C. B + client epsilon-pads all couplers (eps=1e-3)", "padded"),
    ("D. C, adversary thresholds at 1e-2", "threshold"),
):
    facc, ref = [], []
    for s in range(3):
        ei, gt = embed_problem(
            mis_ising(nx.gnp_random_graph(20, 0.3, seed=s)), "pegasus", 6, None, s
        )
        target = target_graph("pegasus", 6)
        used = ei.qubits()
        # the wire vector: EVERY active-active hardware coupler, zeros filled where no edge
        active_couplers = {
            canonical_edge((a, b)) for a in used for b in target.neighbors(a) if b in used
        }
        if mode == "dict":
            present = set(ei.J)
        elif mode == "nonzero":
            # densify to the wire vector, then take nonzero support
            wire = dict.fromkeys(active_couplers, 0.0)
            wire.update(ei.J)
            present = {e for e, w in wire.items() if abs(w) > 0}
        elif mode == "padded":
            wire = {e: 1e-3 for e in active_couplers}  # client pads everything
            wire.update(ei.J)  # real couplers overwrite the pad
            present = {e for e, w in wire.items() if abs(w) > 0}  # now EVERYTHING is nonzero
        elif mode == "threshold":
            wire = {e: 1e-3 for e in active_couplers}
            wire.update(ei.J)
            present = {e for e, w in wire.items() if abs(w) > 1e-2}  # adversary thresholds
        fa, rf = score(present, ei, gt, target)
        facc.append(fa)
        ref.append(rf)
    print(f"{label:<42}{np.mean(facc):>11.1f}{np.mean(ref):>13.1%}")

print()
print("A collapse => codex right about the CODE. B recover => theorem survives over nonzero")
print("support. C collapse but D recover => the epsilon-pad 'defence' is separable (not free).")

def test_support_survives_wire_format_and_pad_defence_fails() -> None:

    ei, gt = embed_problem(mis_ising(nx.gnp_random_graph(20, 0.3, seed=0)), "pegasus", 6, None, 0)
    target = target_graph("pegasus", 6)
    used = ei.qubits()
    active = {canonical_edge((a, b)) for a in used for b in target.neighbors(a) if b in used}

    sparse = set(ei.J)
    wire = dict.fromkeys(active, 0.0)
    wire.update(ei.J)
    nonzero = {e for e, w in wire.items() if abs(w) > 0}
    assert nonzero == sparse, "nonzero support of the dense wire vector must equal the true edges"

    padded = {e: 1e-3 for e in active}
    padded.update(ei.J)
    thresholded = {e for e, w in padded.items() if abs(w) > 1e-2}
    assert thresholded == sparse, "the epsilon-pad is separable: a threshold recovers the support"

    fa_wire, ref_wire = score(nonzero, ei, gt, target)
    assert fa_wire == 0, "soundness holds over nonzero support"
    assert ref_wire > 0.4, "power holds over nonzero support"
