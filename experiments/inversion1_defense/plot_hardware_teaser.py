r"""Teaser (professor items #2, #7): the paper's pipeline in one figure, and WHY it exists.

SUPERSEDED for fig:teaser by the image-seg drawio pipeline: source figures/diagrams/hardware_teaser.drawio
(built by build_drawio.py), rendered to figures/hardware_teaser.pdf. Re-running THIS script overwrites that
same PDF with the abstract-graph version; keep it only as the graph-only variant.

Left: a dense logical problem. Middle: because the hardware graph is sparse---most variable pairs have no
direct coupler---the client must minor-embed, expanding each logical variable into a connected CHAIN of physical
qubits (coloured; faint grey is the Pegasus patch). Right: the honest-but-curious provider inverts that
compilation KEYLESS, recovering the private problem (chain-ARI 1.00). The sparse chip forces the chains; the
chains are what the attacker reads back. Local render (classical embedding, 0 QPU); plot_utils (fonttype=42).
"""

from __future__ import annotations

import os


import dwave_networkx as dnx  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from minorminer.busclique import find_clique_embedding  # noqa: E402

from scripts import plot_utils  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    n = 7
    logical = nx.complete_graph(n)
    target = dnx.pegasus_graph(3)
    emb = find_clique_embedding(n, target)  # each variable -> a chain (sparse chip forces it)
    palette = (plot_utils.OKABE_ITO * 3)[:n]
    qcolor = {q: palette[li] for li, ch in enumerate(emb.values()) for q in ch}
    used = set(qcolor)
    posL = nx.circular_layout(logical)
    posP = dnx.pegasus_layout(target)

    width = plot_utils.use_venue("neurips", "double")
    fig, (axL, axM, axR) = plt.subplots(
        1, 3, figsize=(width, width * 0.40), gridspec_kw={"wspace": 0.32}
    )

    def draw_logical(ax, title):
        nx.draw_networkx_edges(logical, posL, ax=ax, edge_color="0.6", width=1.0)
        nx.draw_networkx_nodes(
            logical,
            posL,
            ax=ax,
            node_color=palette,
            node_size=250,
            edgecolors="black",
            linewidths=0.7,
        )
        nx.draw_networkx_labels(logical, posL, ax=ax, font_size=8, font_color="white")
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    draw_logical(axL, "Private logical problem\n(dense)")

    # middle: sparse chip forces chains
    nx.draw_networkx_edges(target, posP, ax=axM, edge_color="0.9", width=0.4)
    nx.draw_networkx_nodes(
        target, posP, ax=axM, nodelist=sorted(set(target) - used), node_color="0.8", node_size=12
    )
    for li, ch in enumerate(emb.values()):
        nx.draw_networkx_edges(target.subgraph(ch), posP, ax=axM, edge_color=palette[li], width=3.0)
    nx.draw_networkx_nodes(
        target,
        posP,
        ax=axM,
        nodelist=sorted(used),
        node_color=[qcolor[q] for q in sorted(used)],
        node_size=75,
        edgecolors="black",
        linewidths=0.5,
    )
    xs = [posP[q][0] for q in used]
    ys = [posP[q][1] for q in used]
    mx = (max(xs) - min(xs)) * 0.30 + 0.02
    my = (max(ys) - min(ys)) * 0.30 + 0.02
    axM.set_xlim(min(xs) - mx, max(xs) + mx)
    axM.set_ylim(min(ys) - my, max(ys) + my)
    axM.set_title("Submitted physical Ising\n(sparse chip $\\Rightarrow$ chains)", fontsize=9.5)
    axM.axis("off")

    draw_logical(axR, "Keyless recovery\n(no embedding map)")
    axR.text(
        0.5,
        -0.06,
        r"chain-ARI $=1.00$",
        transform=axR.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color=palette[2],
        fontweight="bold",
    )

    fig.canvas.draw()
    for a, b, lab in [
        (axL, axM, "minor-embed $\\phi$\n(hardware is sparse)"),
        (axM, axR, "invert, keyless\n(provider)"),
    ]:
        p1, p2 = a.get_position(), b.get_position()
        y = (p1.y0 + p1.y1) / 2
        fig.add_artist(
            FancyArrowPatch(
                (p1.x1 + 0.005, y),
                (p2.x0 - 0.005, y),
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=14,
                color="0.35",
                lw=1.5,
            )
        )
        fig.text(
            (p1.x1 + p2.x0) / 2, y + 0.03, lab, ha="center", va="bottom", fontsize=7.5, color="0.35"
        )

    out = plot_utils.save(fig, os.path.join(HERE, "..", "..", "figures", "hardware_teaser"))
    print("wrote", [str(p) for p in out])


if __name__ == "__main__":
    main()
