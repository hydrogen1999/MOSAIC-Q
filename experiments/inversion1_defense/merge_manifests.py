from __future__ import annotations

import glob
import json
import os
import statistics
import sys

def main() -> None:
    out = os.path.join(os.path.dirname(__file__), sys.argv[1] if len(sys.argv) > 1 else "data_v2")
    rows = []
    for fp in sorted(glob.glob(os.path.join(out, "manifest_shard*.json"))):
        rows.extend(json.load(open(fp)))
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(rows, f)

    embeds = {r["embed_id"] for r in rows}
    print(f"merged {len(rows)} instances across {len(embeds)} embeddings -> {out}/manifest.json")
    agg: dict[tuple, list] = {}
    for r in rows:
        agg.setdefault((r["app"], r["defense"]), []).append(r["effective"])
    print("\nmean effective baseline ARI per (app, defense):")
    for (app, d), vs in sorted(agg.items()):
        print(f"  {app:12s} {d:20s} {statistics.mean(vs):.3f}  (n={len(vs)})")

if __name__ == "__main__":
    main()
