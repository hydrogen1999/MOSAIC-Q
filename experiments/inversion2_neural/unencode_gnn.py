from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_mutual_info_score, f1_score

from mosaic_q.embedding.embed import embed_problem
from experiments.inversion1_defense.harness import defended_ei
from experiments.inversion2_neural.dataset import _graph_arrays, labels_from
from experiments.inversion2_neural.model import NodeGroupGNN, _mlp, group_from_embeddings, pair_loss
from experiments.inversion2_neural.pipeline import CHIP, HERE, M, inv1_chains, load_v3, recovered_bqm
from experiments.portfolio.generator import dwave_portfolio

N_PV = 8  # place-value exponent classes b = 0..7 (share/slack place-value = 2**b)
DEFENSES = ("none", "D1_noise", "D2_intrachain_asym", "D3_varied_strength",
            "D4_weightpreserving", "D5_h_redistribute", "Dtopo_decoy_phys")

# ------------------------------------------------------------------ features + labels

def _pow2(x: float, y: float) -> float:

    if x <= 1e-12 or y <= 1e-12:
        return 0.0
    lr = float(np.log2(x / y))
    return float(np.exp(-4.0 * abs(lr - round(lr))))

def unencode_labels(bqm, dm):

    qs = sorted(bqm.variables)
    ent, slack = labels_from("portfolio", bqm, dm)          # entity (remapped stock/slack), slack flag
    g = dm.slack_granularity
    pv = np.zeros(len(qs), dtype=np.int64)
    for i, v in enumerate(qs):
        if v in dm.share_bits:
            pv[i] = int(round(float(np.log2(dm.share_bits[v][1]))))
        elif v in dm.slack_bits:
            pv[i] = int(round(float(np.log2(dm.slack_bits[v] / g))))
    return ent, slack.astype(np.float32), np.clip(pv, 0, N_PV - 1)

def unencode_instance(bqm, dm):

    qs, nf, (edges, ef) = _graph_arrays(bqm)
    ent, slack, pv = unencode_labels(bqm, dm)
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    ef = np.asarray(ef, dtype=np.float32).reshape(-1, 3)
    habs = np.array([abs(float(bqm.get_linear(v))) for v in qs])
    if len(edges):
        hp = np.array([[_pow2(habs[a], habs[b])] for a, b in edges], dtype=np.float32)
        ef4 = np.concatenate([ef, hp], axis=1)
    else:
        ef4 = np.zeros((0, 4), dtype=np.float32)
    return {"node_feat": np.asarray(nf, dtype=np.float32), "edges": edges, "edge_feat": ef4,
            "entity": ent, "slack": slack, "pv": pv, "n_nodes": len(qs)}

def collate_un(insts: list[dict]) -> dict:
    nf, ei, ef, ent, slack, pv, batch = [], [], [], [], [], [], []
    off = 0
    for gi, it in enumerate(insts):
        n = it["n_nodes"]
        nf.append(torch.as_tensor(it["node_feat"], dtype=torch.float32))
        e = torch.as_tensor(it["edges"], dtype=torch.long).reshape(-1, 2)
        if e.numel():
            ei.append(torch.cat([e, e.flip(1)], 0) + off)
            fe = torch.as_tensor(it["edge_feat"], dtype=torch.float32).reshape(-1, 4)
            ef.append(torch.cat([fe, fe], 0))
        ent.append(torch.as_tensor(it["entity"], dtype=torch.long))
        slack.append(torch.as_tensor(it["slack"], dtype=torch.float32))
        pv.append(torch.as_tensor(it["pv"], dtype=torch.long))
        batch.append(torch.full((n,), gi, dtype=torch.long))
        off += n
    return {"node_feat": torch.cat(nf), "entity": torch.cat(ent), "slack": torch.cat(slack),
            "pv": torch.cat(pv), "batch": torch.cat(batch), "n_nodes": off,
            "edge_index": torch.cat(ei) if ei else torch.zeros(0, 2, dtype=torch.long),
            "edge_feat": torch.cat(ef) if ef else torch.zeros(0, 4)}

# ------------------------------------------------------------------ model

class PortfolioUnencodeGNN(NodeGroupGNN):

    def __init__(self, d: int = 64, n_blocks: int = 3, n_node_feat: int = 2, n_edge_feat: int = 4,
                 n_pv: int = N_PV):
        super().__init__(n_node_feat=n_node_feat, n_edge_feat=n_edge_feat, d=d, n_blocks=n_blocks)
        self.pv = _mlp(d + n_node_feat, d, n_pv)                 # place-value head sees |h| directly

    def forward_all(self, batch):
        z = self.node_enc(batch["node_feat"])
        e = self.edge_enc(batch["edge_feat"]) if batch["edge_feat"].numel() else batch["edge_feat"]
        for blk in self.blocks:
            z = blk(z, batch["edge_index"], e)
        emb = F.normalize(self.proj(z), dim=-1)
        return emb, self.anc(z).squeeze(-1), self.pv(torch.cat([z, batch["node_feat"]], dim=-1))

# ------------------------------------------------------------------ data / train / score

def gen_instances(v3, thr, sizes, seeds, defenses, strength):

    insts = []
    for defense in defenses:
        s = 0.0 if defense == "none" else strength
        for n in sizes:
            for seed in seeds:
                bqm, dm, _gt = dwave_portfolio(n, seed=seed)
                ei, g = embed_problem(bqm, CHIP, M, None, seed)
                ei_d, _ = defended_ei(ei, g, defense, s, seed)
                chains, _ari, _c = inv1_chains(v3, thr, ei_d, g)
                brec = recovered_bqm(ei_d, chains, g)
                if brec.num_variables >= 2:
                    insts.append(unencode_instance(brec, dm))
    return insts

def train_unencode(insts, *, epochs=300, lr=2e-3, batch_size=8, seed=0, device="cpu"):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PortfolioUnencodeGNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    last = {}
    for _ in range(epochs):
        order = rng.permutation(len(insts))
        for i in range(0, len(order), batch_size):
            b = collate_un([insts[j] for j in order[i:i + batch_size]])
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
            opt.zero_grad()
            emb, slack_logit, pv_logits = model.forward_all(b)
            l_grp = pair_loss(emb, b["entity"], b["batch"])
            sw = ((1 - b["slack"]).sum() / b["slack"].sum().clamp(min=1)).detach()   # slack is a minority
            l_slk = F.binary_cross_entropy_with_logits(slack_logit, b["slack"], pos_weight=sw)
            l_pv = F.cross_entropy(pv_logits, b["pv"])
            (l_grp + l_slk + l_pv).backward()
            opt.step()
            last = {"grp": l_grp.item(), "slk": l_slk.item(), "pv": l_pv.item()}
    return model, last

def score_instance(model, it, device="cpu") -> dict:

    b = collate_un([it])
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
    model.eval()
    with torch.no_grad():
        emb, slack_logit, pv_logits = model.forward_all(b)
    ent, slack, pv = it["entity"], it["slack"].astype(int), it["pv"]
    grp = group_from_embeddings(emb.cpu())
    slack_pred = (torch.sigmoid(slack_logit).cpu().numpy() > 0.5).astype(int)
    pv_pred = pv_logits.argmax(-1).cpu().numpy()
    share = slack == 0
    return {"grp_ari": float(adjusted_mutual_info_score(ent, grp)),
            "slack_f1": float(f1_score(slack, slack_pred, zero_division=0)),
            "pv_acc_share": float((pv_pred[share] == pv[share]).mean()) if share.any() else float("nan")}

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-sizes", default="6,8,10")
    ap.add_argument("--eval-sizes", default="12")
    ap.add_argument("--train-seeds", type=int, default=10)
    ap.add_argument("--eval-seeds", type=int, default=5)
    ap.add_argument("--strength", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/unencode/gnn_portfolio.json")
    ap.add_argument("--ckpt", default="runs/unencode/unencode_gnn_portfolio.pt")
    args = ap.parse_args()

    tr_sizes = [int(x) for x in args.train_sizes.split(",")]
    ev_sizes = [int(x) for x in args.eval_sizes.split(",")]
    v3, thr = load_v3()

    print("generating defense-aware training instances...", flush=True)
    tr = gen_instances(v3, thr, tr_sizes, range(args.train_seeds), DEFENSES, args.strength)
    print(f"  {len(tr)} training instances; training on {args.device}...", flush=True)
    model, last = train_unencode(tr, epochs=args.epochs, seed=0, device=args.device)
    print(f"  final losses: {last}", flush=True)

    rows = []
    for defense in DEFENSES:
        s = 0.0 if defense == "none" else args.strength
        ev = gen_instances(v3, thr, ev_sizes, range(args.eval_seeds), (defense,), args.strength)
        m = [score_instance(model, it, device=args.device) for it in ev]
        row = {"defense": defense, "s": s, "app": "portfolio", "n_eval": len(m),
               **{k: round(float(np.nanmean([x[k] for x in m])), 3) for k in ("grp_ari", "pv_acc_share", "slack_f1")}}
        rows.append(row)
        print(f"  {defense:20s} grp_ari={row['grp_ari']:.3f}  pv_acc_share={row['pv_acc_share']:.3f}  "
              f"slack_f1={row['slack_f1']:.3f}", flush=True)

    out = os.path.join(HERE, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rows, open(out, "w"), indent=1)
    ckpt = os.path.join(HERE, args.ckpt)
    torch.save({"state_dict": model.state_dict(), "n_pv": N_PV}, ckpt)
    print(f"wrote {out}\nsaved {ckpt}", flush=True)

if __name__ == "__main__":
    main()
