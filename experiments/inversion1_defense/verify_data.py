from __future__ import annotations

import glob
import json
import os
import statistics
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), sys.argv[1] if len(sys.argv) > 1 else "data_v2")

def main() -> None:
    npz = sorted(glob.glob(os.path.join(OUT, "*.npz")))
    viol_edges = viol_files = 0
    n_edges, pos_rates, n_nodes = [], [], []
    for fp in npz:
        d = np.load(fp)
        lab, ref = d["edge_label"], d["edge_feat"][:, 3]
        bad = int(np.sum((lab == 1) & (ref == 1)))
        if bad:
            viol_files += 1
            viol_edges += bad
        n_edges.append(len(lab))
        pos_rates.append(float(lab.mean()))
        n_nodes.append(int(d["node_feat"].shape[0]))
    print(f"(1) refutation soundness: {len(npz)} instances checked; "
          f"{viol_edges} bad edges in {viol_files} files (label=1 AND refuted=1)")
    print(f"    -> {'SOUND (hard-mask safe)' if viol_edges == 0 else 'UNSOUND -- DO NOT HARD-MASK'}")
    if npz:
        print(f"(2) sanity: nodes[{min(n_nodes)},{max(n_nodes)}] edges[{min(n_edges)},{max(n_edges)}] "
              f"pos-rate[{min(pos_rates):.3f},{max(pos_rates):.3f}] median={statistics.median(pos_rates):.3f}")

    mfp = os.path.join(OUT, "manifest.json")
    if os.path.exists(mfp):
        rows = json.load(open(mfp))
        agg: dict[tuple, list] = {}
        for r in rows:
            agg.setdefault((r["app"], r["defense"]), []).append(r["effective"])
        print(f"(3) baseline parity ({len(rows)} rows, "
              f"{len({r['embed_id'] for r in rows})} embeddings):")
        for (app, dfn), vs in sorted(agg.items()):
            print(f"    {app:12s} {dfn:20s} {statistics.mean(vs):.3f}  (n={len(vs)})")

if __name__ == "__main__":
    main()
