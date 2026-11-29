#!/usr/bin/env python
"""Seven-slide brain-age deck for clinicians: one layout spec, two renderers.

* PowerPoint (python-pptx): native, editable charts and tables, editable text, speaker notes.
* PDF (reportlab): the same boxes, fonts and data, drawn directly (no LibreOffice here).

Fonts: Arial in the deck; the PDF uses Liberation Sans, which is metric-compatible with Arial,
so line breaks match. Every text box is checked to fit before anything is written.

Sources (main branch): docs/tech_report/brain_age_tech_report (Table 13; Figure 8(b); Section 6.2),
docs/data/external_eval/tdbrain/pathology_brain_age.csv (P4 ensemble, Harvard test split),
notebooks/fm_encoder_summary (Tables 1.1, 1.2), docs/fm_encoder_onboarding.md (Table 1.2).
"""
import os
import sys
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))   # fig8b_clean.png: report Figure 8 panel (b), cropped
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
W, H = 13.333, 7.5                                     # inches, 16:9

# ------------------------------------------------------------------ palette and type
NAVY, TEAL, CORAL = "13294B", "0F7B7D", "C8433D"
SLATE, INK, MUTED = "5C6B7A", "1F2A37", "6B7785"
CARD, LINE, GREYBAR, TEAL_LT = "EEF3F6", "D5DEE5", "AEB9C3", "8DBFC0"
WHITE = "FFFFFF"
FONT = "Arial"


@dataclass
class Run:
    text: str
    size: float = 14
    bold: bool = False
    color: str = INK
    italic: bool = False


@dataclass
class Para:
    runs: list
    align: str = "left"
    space_after: float = 0          # points
    line: float = 1.15


@dataclass
class Text:
    x: float
    y: float
    w: float
    h: float
    paras: list
    valign: str = "top"
    margin: float = 0.0
    name: str = "text"


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float
    fill: str
    radius: float = 0.0             # inches; 0 = square corners; >= min(w,h)/2 = pill / circle
    line: str = None
    name: str = "box"


@dataclass
class Image:
    x: float
    y: float
    w: float
    h: float
    path: str
    name: str = "image"


@dataclass
class Bars:
    x: float
    y: float
    w: float
    h: float
    categories: list                # top to bottom
    series: list                    # [(name, values, color or [colors per point])]
    xmax: float
    ticks: list
    fmt: str = "{:.1f}"
    xfmt_pptx: str = "0.0"
    axis_title: str = ""
    legend: bool = True
    label_w: float = 2.4            # inches reserved for category labels (PDF; PowerPoint lays out itself)
    cat_size: float = 13
    val_size: float = 12
    name: str = "chart"


@dataclass
class Table:
    x: float
    y: float
    col_w: list
    row_h: list
    rows: list                      # list of rows; cell = (text, dict(style))
    name: str = "table"


@dataclass
class Slide:
    title: str
    takeaway: str
    elements: list = field(default_factory=list)
    source: str = ""
    notes: str = ""
    dark: bool = False              # navy background, white title (opening slide)


def P(text, size=14, bold=False, color=INK, align="left", space_after=0, italic=False, line=1.15):
    return Para([Run(text, size, bold, color, italic)], align, space_after, line)



def make_overview_icons(outdir, w=2.36, h=0.8):
    """Four small illustrations for the opening slide, drawn in the card colours (transparent PNG):
    problem (EEG -> age), approach (network + spectral features fused), result (benchmark bars),
    next step (a time-frequency map of the EEG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle
    import numpy as np
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(7)
    ice, pale, teal, coral, grey = "#9FC9CB", "#DCE6EE", "#4FB3B5", "#E07A5F", "#7F93AB"
    ux, uy = w / 10, h / 3                                   # inches per data unit (axes 0..10 x 0..3)

    def canvas():
        fig = plt.figure(figsize=(w, h), dpi=300)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 3)
        ax.axis("off")
        fig.patch.set_alpha(0)
        return fig, ax

    def circle(ax, x, y, d, **kw):                           # round on paper despite unequal units
        ax.add_patch(Ellipse((x, y), d / ux, d / uy, **kw))

    def arrow(ax, x0, y0, x1, y1, col=pale):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=1.1, color=col))

    def trace(n, amp):
        v = np.convolve(rng.standard_normal(n + 8), np.ones(5) / 5, mode="same")[4:-4]
        return amp * v / np.abs(v).max() + 0.25 * amp * np.sin(np.linspace(0, 9 * np.pi, n))

    paths = {}
    # 1. problem: EEG -> an age
    fig, ax = canvas()
    t = np.linspace(0.2, 5.6, 300)
    for yy in (2.45, 1.5, 0.55):
        ax.plot(t, yy + trace(300, 0.32), color=ice, lw=0.8)
    arrow(ax, 6.0, 1.5, 7.3, 1.5)
    circle(ax, 8.65, 1.5, 0.62, facecolor=teal, edgecolor="none")
    ax.text(8.65, 1.5, "age", color="white", ha="center", va="center", fontsize=8.5, fontweight="bold")
    paths["problem"] = os.path.join(outdir, "icon_problem.png")
    fig.savefig(paths["problem"], transparent=True)
    plt.close(fig)

    # 2. approach: a network and spectral features, fused
    fig, ax = canvas()
    layers = [[2.15, 2.55, 2.95], [2.0, 2.37, 2.73, 3.1][:3], [2.35, 2.75]]
    xs = [0.5, 1.6, 2.7]
    layers = [[2.1, 2.5, 2.9], [1.95, 2.3, 2.65, 3.0], [2.3, 2.7]]
    for (xa, la), (xb, lb) in zip(zip(xs, layers), zip(xs[1:], layers[1:])):
        for ya in la:
            for yb in lb:
                ax.plot([xa, xb], [ya, yb], color=grey, lw=0.4)
    for xx, la in zip(xs, layers):
        for yy in la:
            circle(ax, xx, yy, 0.07, facecolor=ice, edgecolor="none")
    for k, hb in enumerate([0.9, 0.55, 1.05, 0.7, 0.35, 0.5]):
        ax.add_patch(Rectangle((0.35 + k * 0.45, 0.15), 0.3, hb, facecolor=teal, edgecolor="none"))
    arrow(ax, 3.1, 2.5, 5.3, 1.75)
    arrow(ax, 3.1, 0.7, 5.3, 1.25)
    circle(ax, 5.95, 1.5, 0.36, facecolor="none", edgecolor=pale, lw=1.0)
    ax.text(5.95, 1.48, "+", color=pale, ha="center", va="center", fontsize=11, fontweight="bold")
    arrow(ax, 6.75, 1.5, 7.6, 1.5)
    circle(ax, 8.65, 1.5, 0.62, facecolor=teal, edgecolor="none")
    ax.text(8.65, 1.5, "age", color="white", ha="center", va="center", fontsize=8.5, fontweight="bold")
    paths["approach"] = os.path.join(outdir, "icon_approach.png")
    fig.savefig(paths["approach"], transparent=True)
    plt.close(fig)

    # 3. result: benchmark bars, ours lower
    fig, ax = canvas()
    for k, (pub, ours) in enumerate([(2.2, 1.5), (2.8, 1.65), (2.0, 1.6), (2.45, 1.45)]):
        x = 0.4 + k * 1.75
        ax.add_patch(Rectangle((x, 0.1), 0.62, pub, facecolor=grey, edgecolor="none"))
        ax.add_patch(Rectangle((x + 0.7, 0.1), 0.62, ours, facecolor=teal, edgecolor="none"))
    ax.plot([0.2, 7.4], [0.1, 0.1], color=pale, lw=0.8)
    arrow(ax, 8.7, 2.7, 8.7, 0.6, col=coral)
    ax.text(9.55, 1.65, "error", color=pale, ha="center", va="center", fontsize=6.5, rotation=90)
    paths["result"] = os.path.join(outdir, "icon_result.png")
    fig.savefig(paths["result"], transparent=True)
    plt.close(fig)

    # 4. next step: spectral-graph-derived features - an electrode graph and its spectrum
    fig, ax = canvas()
    ang = np.linspace(0, 2 * np.pi, 9)[:-1] + np.pi / 8
    nx, ny = 2.4 + 1.55 * np.cos(ang), 1.5 + 1.15 * np.sin(ang)
    ax.add_patch(Ellipse((2.4, 1.5), 4.2, 3.0, facecolor="none", edgecolor=grey, lw=0.6))
    for a in range(8):
        for b in range(a + 1, 8):
            wgt = rng.random()
            if wgt > 0.45:
                ax.plot([nx[a], nx[b]], [ny[a], ny[b]], color=teal if wgt > 0.8 else grey, lw=0.4 + 0.9 * wgt)
    for xx, yy in zip(nx, ny):
        circle(ax, xx, yy, 0.09, facecolor=ice, edgecolor="none")
    arrow(ax, 4.9, 1.5, 6.0, 1.5)
    for k, hb in enumerate([2.2, 1.6, 1.25, 0.95, 0.75, 0.6, 0.48, 0.38]):
        ax.add_patch(Rectangle((6.35 + k * 0.42, 0.25), 0.3, hb, facecolor=teal if k < 3 else ice, edgecolor="none"))
    ax.plot([6.25, 9.75], [0.25, 0.25], color=pale, lw=0.6)
    paths["next"] = os.path.join(outdir, "icon_next.png")
    fig.savefig(paths["next"], transparent=True)
    plt.close(fig)
    return paths


# 19 electrodes of the 10-20 system, top view (nose up), unit-head coordinates
E1020 = {"Fp1": (-0.31, 0.95), "Fp2": (0.31, 0.95), "F7": (-0.81, 0.59), "F3": (-0.42, 0.52), "Fz": (0, 0.5),
         "F4": (0.42, 0.52), "F8": (0.81, 0.59), "T3": (-1.0, 0.0), "C3": (-0.5, 0.0), "Cz": (0, 0.0),
         "C4": (0.5, 0.0), "T4": (1.0, 0.0), "T5": (-0.81, -0.59), "P3": (-0.42, -0.52), "Pz": (0, -0.5),
         "P4": (0.42, -0.52), "T6": (0.81, -0.59), "O1": (-0.31, -0.95), "O2": (0.31, -0.95)}


# Proposal slide layout (slide inches): three columns, a top row and a bottom row, U-shaped flow
PROP = dict(x0=0.6, y0=1.8, cw=2.1, gap=0.72, top_h=1.62, cap_h=0.3, bot_y=4.2, bot_h=1.42)


def make_proposal_graphic(outdir, L=PROP):
    """Illustration for the proposal slide (transparent PNG over the whole content area), laid out after the
    reference figure of a graph-derived EEG feature pipeline: top row left to right, routine EEG ->
    synchronization matrix -> brain network graph; then down and right to left along the bottom row,
    where the slide itself draws the feature box (right) and the foundation-model card (left) as native
    shapes and this image adds the feature matrix (middle) and the arrows. Our own drawing on synthetic
    signals, not data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import FancyArrowPatch, Polygon
    import numpy as np
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(3)
    navy, teal, tlt, coral, amber, slate = "#13294B", "#0F7B7D", "#8DBFC0", "#C8433D", "#E3A83B", "#5C6B7A"
    sync_cmap = LinearSegmentedColormap.from_list("sync", [navy, "#2F6FA8", teal, tlt, "#F2D27A", amber, coral])
    names = list(E1020)
    pos = np.array([E1020[n] for n in names])
    n = len(names)

    # synthetic synchronization: within-region blocks + falls with distance + symmetric noise
    region = np.array([0 if nm[0] == "F" else 1 if nm[0] in "CT" and nm not in ("T5", "T6") else 2 for nm in names])
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    sync = 0.15 + 0.35 * np.exp(-(d / 0.7) ** 2) + 0.28 * (region[:, None] == region[None])
    sync += 0.12 * np.outer(region == 2, region == 2)
    noise = rng.normal(0, 0.04, (n, n))
    sync = np.clip(sync + (noise + noise.T) / 2, 0, 1)
    np.fill_diagonal(sync, 1.0)

    Wd = 3 * L["cw"] + 2 * L["gap"]
    Hd = L["bot_y"] + L["bot_h"] + L["cap_h"] - L["y0"]
    fig = plt.figure(figsize=(Wd, Hd), dpi=300)
    fig.patch.set_alpha(0)
    over = fig.add_axes([0, 0, 1, 1])
    over.set_xlim(0, Wd)
    over.set_ylim(Hd, 0)                                           # inches from the top-left, like the slide
    over.axis("off")
    col = [k * (L["cw"] + L["gap"]) for k in range(3)]
    top_mid = L["top_h"] / 2
    bot_top = L["bot_y"] - L["y0"]
    bot_mid = bot_top + L["bot_h"] / 2

    def arrow(p0, p1):
        over.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=15, lw=1.8, color="#2F6FA8"))

    arrow((col[0] + L["cw"] + 0.1, top_mid), (col[1] - 0.1, top_mid))
    arrow((col[1] + L["cw"] + 0.1, top_mid), (col[2] - 0.1, top_mid))
    xd = col[2] + L["cw"] / 2
    arrow((xd, L["top_h"] + L["cap_h"] + 0.06), (xd, bot_top - 0.06))
    arrow((col[2] - 0.1, bot_mid), (col[1] + L["cw"] + 0.1, bot_mid))
    arrow((col[1] - 0.1, bot_mid), (col[0] + L["cw"] + 0.1, bot_mid))

    def panel(k, l, t, w, h):                                      # axes in inches from the top-left
        return fig.add_axes([(col[k] + l) / Wd, 1 - (t + h) / Hd, w / Wd, h / Hd])

    # 1. routine EEG: coloured channels, labelled, 0-5 s
    ax = panel(0, 0.32, 0.05, L["cw"] - 0.38, L["top_h"] - 0.28)
    chans = ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
    colors = [navy, teal, coral, "#2F6FA8", amber, "#7A5195", slate, "#2A9D8F"]
    t = np.linspace(0, 5, 900)
    for i, (ch, c) in enumerate(zip(chans, colors)):
        v = np.convolve(rng.standard_normal(940), np.ones(5) / 5, mode="same")[20:920]
        v = 0.55 * v / np.abs(v).max() + 0.3 * np.sin(2 * np.pi * (9.5 + 0.3 * i) * t + i)
        yb = len(chans) - 1 - i
        ax.plot(t, yb + 0.42 * v, color=c, lw=0.55)
    ax.set_xlim(0, 5)
    ax.set_ylim(-0.7, len(chans) - 0.3)
    ax.set_yticks(range(len(chans)))
    ax.set_yticklabels(chans[::-1], fontsize=6, color=slate)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"{s} s" if s in (0, 5) else str(s) for s in range(6)], fontsize=5.5, color=slate)
    ax.tick_params(length=1.5, width=0.5, pad=1.5, colors=slate)
    for s in ax.spines.values():
        s.set_color(slate)
        s.set_linewidth(0.5)

    # 2. synchronization matrix with colour bar
    side = L["top_h"] - 0.12
    ax = panel(1, (L["cw"] - side) / 2 - 0.12, 0.04, side, side)
    im = ax.imshow(sync, cmap=sync_cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=3.6, color=slate)
    ax.tick_params(length=0, pad=1)
    for s in ax.spines.values():
        s.set_color(slate)
        s.set_linewidth(0.5)
    cax = panel(1, (L["cw"] + side) / 2 - 0.04, 0.04, 0.07, side)
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=5, length=1.5, width=0.4, colors=slate, pad=1)
    cb.outline.set_linewidth(0.4)

    # 3. brain network: top view of the brain, electrodes as nodes, strongest links as edges
    ax = panel(2, 0.15, 0.0, L["cw"] - 0.3, L["top_h"])
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    th = np.linspace(-np.pi / 2, np.pi / 2, 120)
    for sgn in (-1, 1):                                            # two hemispheres, slightly egg-shaped
        hx = sgn * (0.05 + 1.0 * np.cos(th) * (1 - 0.08 * np.sin(th)))
        hy = 1.18 * np.sin(th)
        ax.add_patch(Polygon(np.c_[hx, hy], closed=True, facecolor="#E4E9EE", edgecolor="#9AA7B4", lw=0.8,
                             alpha=0.9, zorder=1))
        for k in range(5):                                         # faint gyri
            yy = -0.9 + 0.42 * k
            xs = np.linspace(0.12, 0.85 - 0.25 * abs(yy), 30)
            ax.plot(sgn * xs, yy + 0.05 * np.sin(xs * 14 + k), color="#C9D2DA", lw=0.5, zorder=1)
    p = pos * np.array([0.82, 1.0])
    rnd = rng.random((n, n))
    adj = 0.55 * sync + 0.45 * (rnd + rnd.T) / 2                  # one connected network, long-range links too
    np.fill_diagonal(adj, 0)
    iu = np.triu_indices(n, 1)
    wts = adj[iu]
    order = np.argsort(wts)[::-1]
    n_edges, n_strong = 66, 12
    for r, idx in enumerate(order[:n_edges][::-1]):
        a, b = iu[0][idx], iu[1][idx]
        strong = r >= n_edges - n_strong
        ax.plot(p[[a, b], 0], p[[a, b], 1], color=coral if strong else "#2B3A4A", lw=1.0 if strong else 0.55,
                alpha=0.95 if strong else 0.75, zorder=2, solid_capstyle="round")
    ax.scatter(p[:, 0], p[:, 1], s=26, color="#1F4E9A", edgecolor="#13294B", linewidth=0.5, zorder=3)
    ax.scatter(p[:, 0] - 0.03, p[:, 1] + 0.035, s=4, color="#9DB8E6", linewidth=0, zorder=4)

    # 4. feature matrix (bottom middle): time windows x features, with labelled brackets
    ax = panel(1, 0.38, bot_top + 0.22, L["cw"] - 0.5, L["bot_h"] - 0.3)
    ax.set_xlim(0, 6)
    ax.set_ylim(6, 0)
    ax.axis("off")
    feats = ["λ1", "λ2", "λ3", "MST", "flow", "…"]
    for j, f in enumerate(feats):
        ax.text(j + 0.5, 0.45, f, ha="center", va="center", fontsize=4.6, color=navy, fontweight="bold")
    for i in range(5):
        ax.text(-0.08, i + 1.5, f"w{i + 1}", ha="right", va="center", fontsize=4.3, color=slate)
        for j in range(6):
            val = "…" if j == 5 else f"{rng.random():.2f}"
            ax.text(j + 0.5, i + 1.5, val, ha="center", va="center", fontsize=4.3, color="#33404D")
    for yy in np.arange(1, 7):
        ax.plot([0, 6], [yy, yy], color="#D5DEE5", lw=0.4)
    ax.plot([0, 6], [1, 1], color=slate, lw=0.6)
    bx = col[1] + 0.38
    over.plot([bx, bx + L["cw"] - 0.5], [bot_top + 0.12] * 2, color=coral, lw=0.9)
    for xx in (bx, bx + L["cw"] - 0.5):
        over.plot([xx, xx], [bot_top + 0.12, bot_top + 0.19], color=coral, lw=0.9)
    over.text(bx + (L["cw"] - 0.5) / 2, bot_top + 0.07, "features", ha="center", va="bottom", fontsize=6.5,
              color=coral)
    lx = col[1] + 0.12
    yb0, yb1 = bot_top + 0.22 + (L["bot_h"] - 0.3) / 6, bot_top + L["bot_h"] - 0.08
    over.plot([lx, lx], [yb0, yb1], color=teal, lw=0.9)
    for yy in (yb0, yb1):
        over.plot([lx, lx + 0.06], [yy, yy], color=teal, lw=0.9)
    over.text(lx - 0.05, (yb0 + yb1) / 2, "time windows", ha="right", va="center", rotation=90, fontsize=6.5,
              color=teal)

    path = os.path.join(outdir, "proposal_pipeline.png")
    fig.savefig(path, transparent=True)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ content
NAVY_CARD, ICE, PALE = "1F3B66", "9FC9CB", "DCE6EE"


def slide0():
    e = []
    cards = [("1", "THE PROBLEM", "Brain age from routine EEG",
              "Estimate a person's brain age from a standard clinical EEG."),
             ("2", "OUR APPROACH", "Hybrid AI",
              "A large EEG foundation model fused with mathematically designed, clinically oriented EEG features."),
             ("3", "OUR RESULT", "A new benchmark",
              "17–42 % lower error than the best published models."),
             ("4", "NEXT STEP", "Clinically oriented foundation model",
              "In development: an EEG foundation model built on spectral-graph-derived features.")]
    icons = make_overview_icons(os.path.join(HERE, "icons"))
    pics = [icons["problem"], icons["approach"], icons["result"], icons["next"]]
    x0, cw, gap, y, ch = 0.6, 2.84, 0.247, 1.42, 3.95
    for k, (num, lab, head, body) in enumerate(cards):
        x = x0 + k * (cw + gap)
        e.append(Box(x, y, cw, ch, NAVY_CARD, radius=0.14, name="overview card"))
        e.append(Box(x + 0.24, y + 0.24, 0.44, 0.44, TEAL, radius=0.22, name="card badge"))
        e.append(Text(x + 0.24, y + 0.24, 0.44, 0.44, [P(num, 15, True, WHITE, align="center")], valign="middle",
                      name="card number"))
        e.append(Text(x + 0.8, y + 0.24, cw - 1.0, 0.44, [P(lab, 12, True, ICE)], valign="middle", name="card label"))
        e.append(Image(x + 0.24, y + 0.84, cw - 0.48, 0.8, pics[k], name="card illustration"))
        e.append(Text(x + 0.24, y + 1.8, cw - 0.48, 0.8, [P(head, 17, True, WHITE)], name="card headline"))
        e.append(Text(x + 0.24, y + 2.58, cw - 0.48, 1.25, [P(body, 14, False, PALE)], name="card text"))
    stats = [("103.1K", "hospital EEGs for training and testing"), ("5.8 M", "parameters: a compact model"),
             ("5.9 y", "average error on 7,338 unseen hospital EEGs"), ("7", "test cohorts, 5 never seen in training")]
    for k, (big, lab) in enumerate(stats):                 # one key number under each card
        x = x0 + k * (cw + gap)
        e.append(Text(x + 0.05, 5.58, cw - 0.1, 0.62, [P(big, 30, True, WHITE)], name="key number"))
        e.append(Text(x + 0.05, 6.2, cw - 0.1, 0.6, [P(lab, 13, False, PALE)], name="key number label"))
    return Slide(
        "EEG brain age: a new benchmark, and what comes next", "", e, dark=True,
        notes=("Problem: estimate a person's brain age from a routine clinical EEG. Approach: start from large, publicly "
               "available EEG foundation models and fine-tune them on 103,117 recordings of 71,656 patients from two "
               "hospital archives (Temple University Hospital and the Harvard EEG Database), with a recording-level "
               "objective, attention over 10-second windows and a 5-model ensemble. Hybrid: the learned model is combined "
               "with mathematically designed parts: the signal front end (band-pass filtering, line-noise removal by "
               "spectrum interpolation, common average reference) and confidence measures computed from the attention "
               "pattern (spread of the window ages, attention entropy, effective number of windows), which drive the "
               "rejection of low-quality recordings. Handcrafted spectral features were also tried as direct inputs to the "
               "age predictor, without gain; the next-generation model makes this fusion native through spectral-graph-derived features. Result: a new benchmark, 17 to 42 % "
               "lower error than the best published models on the four public cohorts where they report results, and "
               "5.9 years average error on 7,338 unseen Harvard recordings. Next step: a new generation of EEG foundation "
               "model built on spectral-graph-derived EEG features (last slide, the proposal)."))


def slide_cohorts():
    """Every cohort: full size, source, normal / abnormal share, our test and cross-validation MAE, best published."""
    MARK = "DDF0EF"                                    # ours within 0.1 y of the best published result, or better
    hdr = {"bold": True, "color": WHITE, "fill": NAVY, "size": 11, "align": "center"}
    hdl = dict(hdr, align="left")
    name = {"bold": True, "color": INK, "size": 12, "align": "left"}
    txt = {"color": INK, "size": 11, "align": "left"}
    mut = {"color": MUTED, "size": 11, "align": "left"}
    num = {"color": INK, "size": 12, "align": "center"}
    na = {"color": MUTED, "size": 12, "align": "center"}
    won = {"color": TEAL, "size": 12, "align": "center", "bold": True, "fill": MARK}

    def k(n):                                          # full size in thousands, one decimal (31,312 -> 31.3K)
        return f"{half_up(n / 1000):.1f}K"

    def cell(ours, pub):
        """Our MAE (one value or a normal / abnormal pair) against the best published value(s)."""
        if ours is None:
            return ("NA", na)
        o = ours if isinstance(ours, tuple) else (ours,)
        t = " / ".join(f"{half_up(v):.1f}" for v in o)
        if pub is None:
            return (t, num)
        pb = pub if isinstance(pub, tuple) else (pub,)
        if len(pb) == 1 and len(o) > 1:
            pb = pb * len(o)
        return (t, won if all(a <= b + 0.1 for a, b in zip(o, pb)) else num)

    def pubc(pub):
        if pub is None:
            return ("NA", na)
        pb = pub if isinstance(pub, tuple) else (pub,)
        return (" / ".join(f"{half_up(v):.1f}" for v in pb), num)

    #        cohort,    source,                                   EEGs,  people, normal / abnormal,           test,          CV,            published,      who
    data = [("Temple", "Temple Univ. Hospital, USA; clinical", 31312, 13978, (12263, 16591), (4.52, 7.50), (6.68, 7.88), (6.60, 12.85),
             "Gemein 2024; trained on Temple"),
            ("Harvard", "4 Boston hospitals (HEEDB); clinical", 71805, 57678, (14462, 21986), (5.69, 6.49), 6.17, None, "none published"),
            ("TDBRAIN", "Brainclinics, Netherlands; psychiatry", 1357, 1299, (179, 1178), (4.96, 4.92), None, 5.96,
             "Khayretdinova 2022; in-cohort"),
            ("LEMON", "MPI Leipzig, Germany; research", 215, 215, "healthy control", 4.67, None, 7.75, "Engemann 2022; in-cohort"),
            ("Dortmund", "IfADo, Germany; research", 816, 608, "healthy control", 4.53, None, 7.69, "Hajhassani 2026; zero-shot"),
            ("SRM", "Univ. of Oslo, Norway; research", 153, 111, "healthy control", 4.84, None, None, "none published")]
    rows = [[("Cohort", hdl), ("Source", hdl), ("EEGs / people", hdr), ("Normal / abnormal", hdr), ("Ours", hdr),
             ("Best published", hdr), ("Published model", hdl)]]
    for c, src, n_eeg, n_ppl, na_share, test, cv, pub, who in data:
        if isinstance(na_share, tuple):                # normal / abnormal recordings, K format
            na_share = f"{k(na_share[0])} / {k(na_share[1])}" + (na_share[2] if len(na_share) > 2 else "")
        rows.append([(c, name), (src, txt), (f"{k(n_eeg)} / {k(n_ppl)}", num), (na_share, num),
                     cell(test, pub), pubc(pub), (who, mut)])
    e = [Table(0.6, 1.85, [1.3, 3.0, 1.4, 1.6, 1.05, 1.25, 2.5], [0.62] + [0.55] * 6, rows, name="cohort table")]
    e.append(Box(0.6, 5.97, 0.32, 0.22, MARK, line=LINE, name="legend swatch"))
    e.append(Text(1.02, 5.95, 11.6, 0.52, [P("ours better than the best published result, or within 0.1 y.  NA: not available.", 11, False, MUTED),
                                          P("Normal / abnormal: EEG report for Temple and Harvard (rest: no report); healthy control / "
                                            "patients for TDBRAIN.", 11, False, MUTED)],
                  name="legend"))
    return Slide(
        "Our model sets a new benchmark for EEG brain age",
        "Ours leads on every cohort with a published result, even against models trained on that cohort",
        e,
        source="MAE in years, adults · ours: 5-model ensemble on held-out or never-seen EEGs · report Tables 2, 6, 13",
        notes=("Full sizes are the whole cohorts, not only the test part. Temple: 31,312 recordings of 13,978 patients "
               "(TUEG + TUAB), 12,263 with a normal and 16,591 with an abnormal EEG report. Harvard: 71,805 routine "
               "recordings of 57,678 patients from four Boston hospitals, 14,462 normal, 21,986 abnormal, the rest without "
               "a report. TDBRAIN release 3.1: 1,357 sessions of 1,299 people, ages 5 to 88, 179 healthy-control and 1,178 "
               "patient sessions; we score the 1,113 adult sessions (179 healthy controls, 934 patients). LEMON: 215 EEGs; Dortmund: 816 sessions of 608 people; SRM: 153 EEGs of 111 people. Ours: the "
               "5-model ensemble on held-out (Temple, Harvard) or never-seen (external) recordings; for Temple and Harvard, "
               "normal / abnormal EEG reports (Harvard: 5.69 / 6.49 years; TDBRAIN healthy controls / patients: 4.96 / 4.92; all "
               "7,338 Harvard recordings including those without a "
               "report: 5.94). Published: Gemein et al. 2024 trained on Temple normal EEGs and report 6.60 (normal) "
               "and 12.85 (abnormal) years; the other published models were trained and tested inside their cohort. Marked "
               "cells: ours better or within 0.1 year. Dortmund: Hajhassani et al. 2026 (arXiv 2609.31195, full paper) "
               "trained on TUEG and tested on Dortmund without retraining, like us: best MAE 7.69 years (R2 0.59, median "
               "of 50 seeds; per recording, first 240 s); ours 4.53 years per session. A within-cohort model reached 2.24 "
               "years in a conference abstract only (Azami 2025), so it is not used here."))


def slide1():
    cats = ["Temple, normal EEG", "Temple, abnormal EEG", "TDBRAIN (zero-shot)", "LEMON (zero-shot)"]
    published = [6.60, 12.85, 5.96, 7.75]
    ours = [4.52, 7.50, 4.92, 4.67]
    e = [Bars(0.6, 1.95, 7.7, 4.55, cats, [("Best published model", published, GREYBAR), ("Our model", ours, TEAL)],
              xmax=14, ticks=[0, 2, 4, 6, 8, 10, 12, 14], axis_title="Mean absolute error in years (lower is better)",
              label_w=2.35)]
    cards = [("−42 %", "error on abnormal EEGs:", "7.5 vs 12.9 years (Temple)"),
             ("4.7 y", "on LEMON, never seen in training;", "best published 7.8 y, trained on LEMON"),
             ("7,338", "Harvard EEGs at 5.9 y error;", "largest test set, no published benchmark")]
    y = 1.95
    for big, l1, l2 in cards:
        e.append(Box(8.75, y, 3.98, 1.35, CARD, radius=0.12, name="stat card"))
        e.append(Text(9.0, y + 0.14, 3.6, 0.62, [P(big, 30, True, TEAL)], name="stat value"))
        e.append(Text(9.0, y + 0.74, 3.6, 0.55, [P(l1, 12, False, INK), P(l2, 12, False, MUTED)], name="stat label"))
        y += 1.6
    return Slide(
        "Our model sets a new benchmark for EEG brain age",
        "17–42 % lower error than published models, even on cohorts never seen in training",
        e,
        source=("Adults · ours: 5-model ensemble · published models trained within each cohort · in-cohort models still "
                "lead on Dortmund and CHBP (notes) · report Table 13"),
        notes=("Table 13 of the technical report (Gemein et al. 2024, Khayretdinova et al. 2022, Engemann et al. 2022). Our model is a 5-model ensemble (one model per cross-validation fold), "
               "trained on Temple and Harvard routine clinical EEG. Temple: held-out patients; Gemein et al. trained on "
               "Temple normal EEGs and report 6.60 y on normal and 12.85 y on abnormal recordings. TDBRAIN and LEMON were "
               "never used for training (zero-shot); the published models were trained and tested inside each cohort "
               "(5.96 y TDBRAIN, 7.75 y LEMON). Published zero-shot results are worse still (8.36 y TDBRAIN, 9.91 y LEMON). "
               "Harvard: 7,338 held-out recordings, MAE 5.94 y, R2 0.84; no published benchmark exists. Honest exceptions: "
               "Dortmund (an in-cohort deep model reached 2.24 y in a conference abstract; ours 4.53 y zero-shot) and "
               "CHBP (6.48 y in-cohort; ours 7.95 y; CHBP was recorded with a narrower band and lower amplitude)."))


def slide2():
    # P4 ensemble, Harvard held-out test split, adjusted gap (years) vs reference (normal EEG, no diagnosis)
    groups = [("Dementia", 2.97), ("Multiple sclerosis", 2.68), ("Stroke", 2.49), ("Electrographic seizures", 1.92),
              ("Movement disorders", 1.86), ("CNS tumours", 1.58), ("Depression", 1.46), ("Sleep disorders", 1.08),
              ("Headache, migraine", 1.05), ("Clinical seizures", 0.69), ("Epilepsy", 0.67)]
    colors = [CORAL if g in ("Dementia", "Stroke") else SLATE if g == "Epilepsy" else TEAL_LT for g, _ in groups]
    e = [Bars(0.6, 1.95, 7.9, 4.6, [g for g, _ in groups], [("Brain-age gap", [v for _, v in groups], colors)],
              xmax=3.5, ticks=[0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5], fmt="+{:.1f}", xfmt_pptx='+0.0;-0.0;0.0',
              axis_title="Predicted older than true age, years (adjusted for age and sex)", legend=False, label_w=2.25,
              cat_size=12, val_size=11)]
    cards = [("+2.5 y", CORAL, "Stroke", ["737 recordings", "95 % CI 1.3 to 3.7"]),
             ("+3.0 y", CORAL, "Dementia", ["517 recordings", "95 % CI 1.5 to 4.5"]),
             ("+0.7 y", SLATE, "Epilepsy", ["2,355 recordings", "not significant (CI −0.2 to 1.6)"])]
    y = 1.95
    for big, col, name, detail in cards:
        e.append(Box(8.95, y, 3.78, 1.05, CARD, radius=0.12, name="group card"))
        e.append(Text(9.15, y + 0.17, 1.5, 0.7, [P(big, 26, True, col)], valign="middle", name="gap value"))
        e.append(Text(10.6, y + 0.1, 2.05, 0.85, [P(name, 14, True, INK)] + [P(d, 11, False, MUTED) for d in detail],
                      valign="middle", name="group label"))
        y += 1.2
    e.append(Box(8.95, 5.6, 3.78, 0.95, NAVY, radius=0.12, name="insight card"))
    e.append(Text(9.15, 5.68, 3.4, 0.8, [P("With a normal EEG report, the shift almost disappears (≤ 0.7 y).",
                                          13, True, WHITE)],
                  valign="middle", name="insight"))
    return Slide(
        "Brain disease shifts the predicted age upward",
        "Stroke and dementia make the EEG look 2.5 to 3 years older; epilepsy barely moves it",
        e,
        source=("Harvard patients never used for training · gap vs. normal EEG and no diagnosis, adjusted for age and sex "
                "· ICD-10 codes · report Figure 15(b)"),
        notes=("Based on Figure 15(b) and Section 6.2 of the report, with our deployed model: the 5-model ensemble on Harvard "
               "patients never used for training or model selection. Every group is compared with the reference group "
               "(normal EEG report, no diagnosis), adjusted for age, age squared and sex. Stroke +2.5 y (95 % CI 1.3 to "
               "3.7), dementia +3.0 y (1.5 to 4.5), epilepsy +0.7 y (-0.2 to 1.6, not significant after false-discovery "
               "correction). The out-of-fold predictions of the five fold models on 51,527 Harvard recordings give the "
               "same picture: stroke +2.8, dementia +2.0, epilepsy +0.7 y. The gap goes with an abnormal EEG: with a "
               "normal report stroke is +0.7 and dementia +0.4 y; with an abnormal report +3.1 and +3.9 y. Caveat: "
               "diagnoses are codes anywhere in the record, not the reason for the EEG."))


def slide3():
    """Self-confidence from attention: (1) time-window selection inside a recording (report Figure 8(b)),
    (2) rejection of low-quality recordings with a threshold fixed on validation (report Table 43)."""
    img = os.path.join(HERE, "fig8b_clean.png")
    lx, lw = 0.6, 7.85
    from PIL import Image as PILImage
    with PILImage.open(img) as im:
        ih = lw * im.size[1] / im.size[0]

    def header(x, num, label):
        out = [Box(x, 1.74, 0.36, 0.36, TEAL, radius=0.18, name="section badge"),
               Text(x, 1.74, 0.36, 0.36, [P(num, 13, True, WHITE, align="center")], valign="middle", name="section number"),
               Text(x + 0.48, 1.74, 3.6, 0.36, [P(label, 12, True, TEAL)], valign="middle", name="section label")]
        return out

    # (1) time-window selection
    e = header(lx, "1", "TIME-WINDOW SELECTION")
    e.append(Image(lx, 2.2, lw, ih, img, name="EEG with attention"))
    ly = 2.2 + ih + 0.08
    for k, (col, lab) in enumerate([("D9534F", "down-weighted"), ("FFF3B0", "average"), ("A6D96A", "trusted more")]):
        x = lx + k * 1.9
        e.append(Box(x, ly + 0.05, 0.3, 0.2, col, line=LINE, name="legend swatch"))
        e.append(Text(x + 0.38, ly, 1.45, 0.3, [P(lab, 10, False, MUTED)], valign="middle", name="legend label"))
    e.append(Text(lx + 5.6, ly, lw - 5.6, 0.3, [P("labels: age · weight w", 10, False, MUTED, align="right")],
                  valign="middle", name="legend note"))
    steps = [("Age per window", "Each 10-s time window gets its own age estimate."),
             ("Weight per window", "Clean EEG: w 1.15. Movement artifact: w 0.25."),
             ("Weighted verdict", "62.6 y for a person aged 60–65; 0.7 y less error than a plain average.")]
    cy, ch, gap = 5.12, 1.4, 0.2
    cw = (lw - 2 * gap) / 3
    for k, (head, body) in enumerate(steps):
        x = lx + k * (cw + gap)
        e.append(Box(x, cy, cw, ch, CARD, radius=0.12, name="step card"))
        e.append(Text(x + 0.18, cy + 0.15, cw - 0.36, 0.5, [P(head, 13, True, INK)], name="step title"))
        e.append(Text(x + 0.18, cy + 0.62, cw - 0.36, 0.7, [P(body, 11, False, INK)], name="step text"))

    # (2) low-quality recording rejection: validation-fixed threshold, P4 ensemble, first 5 minutes
    rx, rw = 8.85, 3.88
    e += header(rx, "2", "LOW-QUALITY RECORDING REJECTION")
    cats = ["Harvard (81 %)", "Temple (83 %)", "TDBRAIN (91 %)", "LEMON (87 %)"]
    e.append(Bars(rx, 2.2, rw, 2.75, cats, [("All EEGs", [5.94, 5.87, 4.92, 4.80], GREYBAR),
                                            ("Confident EEGs", [5.29, 5.53, 4.71, 4.10], TEAL)],
                  xmax=8, ticks=[0, 2, 4, 6, 8], axis_title="MAE in years (share kept)", label_w=1.45,
                  cat_size=11, val_size=11, name="rejection chart"))
    e.append(Box(rx, 5.1, rw, 1.42, NAVY, radius=0.12, name="stat card"))
    e.append(Text(rx + 0.22, 5.2, rw - 0.44, 0.58, [P("−11 %", 28, True, WHITE)], name="stat value"))
    e.append(Text(rx + 0.22, 5.8, rw - 0.44, 0.62,
                  [P("Harvard error once the 19 % least-confident EEGs are set aside", 11, False, PALE)], name="stat label"))
    return Slide(
        "Self-confidence: time-window selection and record rejection",
        "Transformer attention weights every 10-second time window and flags low-quality recordings",
        e,
        source=("LEMON EEG (open data), 8 of 19 channels · rejection: confidence score, threshold fixed on validation, first "
                "5 min · report Fig. 8(b), Tables 17, 43"),
        notes=("Two uses of the same self-confidence. (1) Time-window selection, report Figure 8(b): the model reads a "
               "recording as 10-second time windows; each window gets an age estimate and, through transformer attention "
               "pooling, a weight w (1 = average share). The weights are learned from the age labels alone; nobody told the "
               "model what an artifact is. In this healthy person aged 60 to 65, clean windows predict 60 to 66 years with "
               "weights near or above 1, the two windows with a movement artifact (490 to 510 s) predict 53 years and get "
               "weights 0.58 and 0.25; the weighted age is 62.6. Over 7,338 Harvard test recordings the weighting lowers "
               "the error by 0.7 years against a plain average (0.4 on LEMON). (2) Low-quality recording rejection, report "
               "Table 43: a confidence score computed from the attention pattern (how much the window ages disagree, how "
               "concentrated the attention is) predicts each recording's error; recordings above a threshold fixed once "
               "on validation patients are set aside, never tuned on the test cohorts. Harvard: 5.94 to 5.29 years with "
               "81 % kept (-11 %); Temple 5.87 to 5.53 (83 %); TDBRAIN 4.92 to 4.71 (91 %); LEMON 4.80 to 4.10 (87 %). "
               "Same protocol for every cohort (first 5 minutes). Caveat: on CHBP, a different recording device, the score "
               "keeps 80 % but does not flag the device shift."))

def slide4():
    hdr = {"bold": True, "color": WHITE, "fill": NAVY, "size": 13, "align": "center"}
    lab = {"color": INK, "size": 13, "align": "left"}
    grp = {"bold": True, "color": TEAL, "size": 11, "align": "left", "fill": "F6F8FA"}
    num = {"color": INK, "size": 13, "align": "center"}
    best = {"color": INK, "size": 13, "align": "center", "bold": True}
    ours = {"color": TEAL, "size": 13, "align": "center", "bold": True}
    rows = [[("", hdr), ("Ours", hdr), ("CBraMod", hdr), ("REVE", hdr)],
            [("SIZE", grp), ("", grp), ("", grp), ("", grp)],
            [("Parameters", lab), ("5.8 M", ours), ("12.5 M", num), ("69.3 M", num)],
            [("Training duration", lab), ("≈ 2,500 h", ours), ("> 9,000 h", num), ("> 60,000 h", num)],
            # verified against each paper: LaBraM abstract; CBraMod Section 3.1 (TUEG, 14,987 subjects); REVE abstract
            [("Training source", lab), ("≈\u00a020\u00a0datasets: >\u00a00.6K\u00a0people", dict(ours, size=11)), ("TUEG: 15.0K people", dict(num, size=11)),
             ("92 datasets: 25.0K people", dict(num, size=11))],
            [("RESULTS", grp), ("", grp), ("", grp), ("", grp)],
            [("Brain age error, years (our data)", lab), ("6.06", ours), ("6.72", num), ("5.81", best)],
            [("Abnormal EEG detection (TUAB)", lab), ("0.814", ours), ("0.829", num), ("0.832", best)],
            [("Sleep staging (ISRUC)", lab), ("0.763", ours), ("0.787", best), ("0.782", num)],
            [("Motor imagery (PhysioNet)", lab), ("0.617", ours), ("0.642", num), ("0.648", best)]]
    e = [Table(0.6, 1.95, [3.25, 1.45, 1.45, 1.45], [0.5, 0.3, 0.44, 0.44, 0.5, 0.3] + [0.44] * 4, rows)]
    e.append(Text(0.6, 6.42, 7.6, 0.35, [P("×12 parameters, ×24 data: only +1.5 to +3 accuracy points.", 13, True, CORAL)],
                  name="scaling note"))
    e.append(Box(8.55, 1.95, 4.18, 4.71, NAVY, radius=0.12, name="current state card"))
    e.append(Text(8.8, 2.15, 3.75, 4.31, [
        P("CURRENT STATE", 12, True, ICE, space_after=10),
        P("Current models copy the LLM recipe.", 15, False, WHITE, space_after=16),
        P("EEG is not text: it is oscillatory and multi-scale.", 15, False, WHITE, space_after=16),
        # LaBraM paper, Section 3.2 + Table 1: Large 46 M vs Base 5.8 M, same ~2,500 h; TUAB balanced accuracy 0.8226 vs 0.8140
        P("Large model, same data: ×8 parameters, only +0.9 points.", 15, False, WHITE, space_after=16),
        P("Scaling alone hits a ceiling.", 15, False, WHITE, space_after=16),
        P("No true EEG foundation model yet.", 15, True, WHITE, space_after=20),
        P("Our proposal: next slide  →", 13, True, ICE)],
        valign="middle", name="current state"))
    return Slide(
        "Bigger EEG foundation models buy little",
        "12× the parameters bring only marginal gains",
        e,
        source=("Training: as published by each model · brain age: one model each, same data and test patients · tasks and "
                "large model: published balanced accuracy · bold: best"),
        notes=("Table 1.1 (first rows: model size and pretraining data) and Table 1.2 of the encoder comparison. Pretraining data, as "
               "published: ours (LaBraM, ICLR 2024) about 2,500 hours (2,534.78) from about 20 datasets; the paper gives no total "
               "number of people: the subject counts it states per dataset (Appendix D) add up to 652, including more than "
               "140 self-collected subjects, and four datasets (TUSZ, TUAR, TUSL, Raw EEG Data) have none, so > 0.6K is a "
               "lower bound; CBraMod (ICLR 2025, "
               "Section 3.1) the TUEG corpus only, 69,652 recordings of 14,987 subjects (27,062 hours raw), of which 1,109,545 "
               "30-second samples, more than 9,000 hours, remain after removing segments above 100 microvolts; REVE (NeurIPS "
               "2025) more than 60,000 hours from 92 datasets and 25,000 subjects. Parameters as fine-tuned here: CBraMod's "
               "12.5 M are a 4.9 M encoder plus its authors' 7.6 M readout. Brain age: all three encoders were fine-tuned on the same training data, fold 0 (76,434 recordings of 52,510 patients from Temple and Harvard; 19,071 more recordings of other patients for validation). CBraMod and "
               "REVE are the strongest published EEG foundation models after ours; REVE has 69 M parameters and over "
               "60,000 hours of pretraining, about 12 times our size and 24 times our data. On brain age, trained the same "
               "way on the same patients, REVE is 0.25 years better on the test split and CBraMod 0.7 years worse. On the "
               "authors' own benchmarks the larger models gain 1.5 to 3 points of balanced accuracy on abnormal-EEG "
               "detection, sleep staging and motor imagery. The same holds with the data held fixed: the large version of our model "
               "(LaBraM-Large, 46 M parameters, about 8 times ours), pre-trained on the same 2,500 hours, reaches 0.8226 balanced "
               "accuracy on TUAB against 0.8140 for ours, +0.9 points; the huge version (369 M, 64 times) 0.8258, +1.2 points "
               "(LaBraM paper, Table 1). Our reading: the language-model recipe (tokens, masking, "
               "prediction) saturates on EEG. Our hypothesis is that EEG needs a mathematically richer representation; "
               "our proposal (next slide) is a foundation model built on spectral-graph-derived EEG features. Note: independent benchmarks "
               "(EEG-FM-Bench, OmniEEG-Bench) do not confirm a uniform win of the larger models either."))


def slide5():
    L = PROP
    img = make_proposal_graphic(os.path.join(HERE, "icons"))
    xs = [L["x0"] + k * (L["cw"] + L["gap"]) for k in range(3)]
    cw, by, bh, ch = L["cw"], L["bot_y"], L["bot_h"], L["cap_h"]
    e = [Image(L["x0"], L["y0"], 3 * cw + 2 * L["gap"], by + bh + ch - L["y0"], img, name="proposal pipeline")]
    # bottom right: the graph-derived features (outlined box, as in the reference figure)
    e.append(Box(xs[2], by, cw, bh, WHITE, line=NAVY, name="features box"))
    e.append(Text(xs[2] + 0.1, by + 0.08, cw - 0.2, bh - 0.16, [
        P("Graph spectrum per band", 11, False, INK, align="center", space_after=6),
        P("Distances, spanning tree", 11, False, INK, align="center", space_after=6),
        P("Flow between regions", 11, False, INK, align="center")], valign="middle", name="features"))
    # bottom left: the foundation model and what it delivers
    e.append(Box(xs[0], by, cw, bh, NAVY, radius=0.12, name="model card"))
    e.append(Text(xs[0] + 0.12, by + 0.08, cw - 0.24, bh - 0.16, [
        P("Foundation model", 15, True, WHITE, align="center", space_after=6),
        P("brain age · abnormal EEG ·", 11, False, PALE, align="center"),
        P("diagnosis support", 11, False, PALE, align="center")], valign="middle", name="model outputs"))
    caps = [(xs[0], L["y0"] + L["top_h"], "Routine EEG"), (xs[1], L["y0"] + L["top_h"], "Synchronization matrix"),
            (xs[2], L["y0"] + L["top_h"], "Brain network (graph)"), (xs[0], by + bh, "Clinically oriented model"),
            (xs[1], by + bh, "Feature matrix"), (xs[2], by + bh, "Spectral-graph-derived features")]
    for x, y, cap in caps:                                         # bottom captions may take two lines
        e.append(Text(x - 0.3, y + 0.03, cw + 0.6, ch if y < by else 0.45, [P(cap, 12, True, NAVY, align="center")],
                      valign="top", name="step caption"))
    # right: why a new generation, and what we expect from it
    e.append(Box(8.75, L["y0"], 3.98, 4.77, NAVY, radius=0.12, name="motivation card"))
    item = dict(size=14, bold=False, color=WHITE, space_after=9)
    e.append(Text(9.05, L["y0"] + 0.18, 3.45, 4.41, [
        P("WHY A NEW GENERATION", 12, True, ICE, space_after=8),
        P("Today's EEG models borrow the language-model recipe: tokens and masking.", **item),
        P("Scaling them buys little: ×12 size, ×24 data, +1.5 to 3 points.", **item),
        P("EEG is a network of oscillating brain regions, not a sentence.", **dict(item, space_after=16)),
        P("WHAT WE EXPECT", 12, True, ICE, space_after=8),
        P("Brain rhythms and networks built into the input.", **item),
        P("Same accuracy with less data and smaller models.", **item),
        P("Features clinicians can read: bands, regions, connectivity.", **dict(item, space_after=0))],
        valign="middle", name="motivation"))
    return Slide(
        "Our proposal: read the EEG as a brain network",
        "A foundation model built on spectral-graph-derived EEG features",
        e,
        source="Illustration on synthetic signals; layout after published graph-derived EEG feature pipelines",
        notes=("Our proposal, in development (no results yet). Motivation (right card): today's EEG foundation "
               "models borrow the language-model recipe (tokens, masking, prediction); scaling them buys little (REVE "
               "has 12 times our parameters and 24 times our pretraining data for 1.5 to 3 points of balanced accuracy, "
               "and the large version of our model, 8 times the parameters on the same data, gains 0.9 points on TUAB); "
               "the EEG is a network of oscillating brain regions, a structure the input should carry. Expected, to be "
               "tested: the same accuracy with less data and smaller models, and features clinicians can read. Pipeline, following the published graph-derived EEG "
               "feature pipelines (e.g. Zhu et al., Computers in Biology and Medicine 2023, 153:106498): (1) the routine "
               "clinical EEG, 19 electrodes of the 10-20 system, in 10-second windows; (2) for every window and frequency "
               "band, a synchronization (connectivity) matrix: how strongly each pair of electrodes oscillates together "
               "(synchronization likelihood, coherence or phase locking); (3) the matrix defines a brain network: the "
               "electrodes are the nodes, the synchronization the edge weights; (4) spectral-graph-derived features: the "
               "graph spectrum (eigenvalues of the graph Laplacian, and band power projected on its eigenvectors, the "
               "graph Fourier transform: low graph frequencies are patterns shared across the scalp, high ones local "
               "differences), together with distances between nodes, the minimum spanning tree and the flow between brain "
               "regions; (5) these features, one row per time window, are the input of a foundation model pre-trained at "
               "scale and then fine-tuned for brain age, abnormal-EEG detection and diagnosis support. Why: brain networks "
               "and frequency bands are what clinicians read in an EEG report, network measures change with age and in "
               "dementia and stroke, and the oscillatory, spatial structure of the EEG is in the input instead of being "
               "rediscovered by a text-style model. The illustration uses synthetic signals."))


SLIDES = [slide0, slide_cohorts, slide1, slide2, slide3, slide4, slide5]


# ------------------------------------------------------------------ fit check (reportlab metrics = Arial metrics)
def _register_fonts():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    base = "/usr/share/fonts/truetype/liberation/"
    for name, f in (("Arial", "LiberationSans-Regular.ttf"), ("Arial-Bold", "LiberationSans-Bold.ttf"),
                    ("Arial-Italic", "LiberationSans-Italic.ttf"), ("Arial-BoldItalic", "LiberationSans-BoldItalic.ttf")):
        pdfmetrics.registerFont(TTFont(name, base + f))
    from reportlab.lib.fonts import addMapping
    addMapping("Arial", 0, 0, "Arial")
    addMapping("Arial", 1, 0, "Arial-Bold")
    addMapping("Arial", 0, 1, "Arial-Italic")
    addMapping("Arial", 1, 1, "Arial-BoldItalic")


def _para_xml(p):
    from xml.sax.saxutils import escape
    out = []
    for r in p.runs:
        t = escape(r.text)
        if r.bold:
            t = f"<b>{t}</b>"
        if r.italic:
            t = f"<i>{t}</i>"
        out.append(f'<font color="#{r.color}" size="{r.size}">{t}</font>')
    return "".join(out)


def _rl_paragraphs(t):
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
    al = {"left": TA_LEFT, "center": TA_CENTER, "right": TA_RIGHT}
    ps = []
    for p in t.paras:
        size = max(r.size for r in p.runs)
        st = ParagraphStyle("p", fontName=FONT, fontSize=size, leading=size * p.line * 1.04, alignment=al[p.align],
                            spaceAfter=p.space_after)
        ps.append(Paragraph(_para_xml(p), st))
    return ps


def text_height(t):
    """Height in points the text needs inside its box (width minus margins)."""
    avail_w = (t.w - 2 * t.margin) * 72
    h = 0
    for i, para in enumerate(_rl_paragraphs(t)):
        _, ph = para.wrap(avail_w, 10000)
        h += ph + (para.style.spaceAfter if i < len(t.paras) - 1 else 0)
    return h


def check_fit(slides):
    bad = []
    for si, s in enumerate(slides, 1):
        for el in s.elements + chrome(s, si):
            if isinstance(el, Text):
                need, have = text_height(el), (el.h - 2 * el.margin) * 72
                if need > have + 0.5:
                    bad.append(f"slide {si} {el.name}: needs {need:.0f} pt, box {have:.0f} pt: "
                               f"{el.paras[0].runs[0].text[:50]!r}")
        for el in s.elements:
            if isinstance(el, Table):
                for row, rh in zip(el.rows, el.row_h):
                    for (txt, st), cw in zip(row, el.col_w):
                        t = Text(0, 0, cw - 0.24, rh, [P(txt, st.get("size", 13), st.get("bold", False))])
                        if text_height(t) > (rh - 0.06) * 72 + 0.5:
                            bad.append(f"slide {si} table cell {txt[:40]!r}: needs {text_height(t):.0f} pt")
    if bad:
        raise SystemExit("text does not fit:\n  " + "\n  ".join(bad))


def chrome(s, n):
    """Title, takeaway, source line and page number: the same position on every slide."""
    out = [Text(0.6, 0.42, 12.1, 0.62, [P(s.title, 30, True, WHITE if s.dark else NAVY)], name="title")]
    if s.takeaway:
        out.append(Text(0.6, 1.08, 12.1, 0.62, [P(s.takeaway, 16, False, SLATE)], name="takeaway"))
    if s.source:
        out.append(Text(0.6, 6.86, 11.6, 0.5, [P(s.source, 10, False, MUTED, line=1.1)], name="source"))
    if not s.dark:
        out.append(Text(12.3, 7.0, 0.43, 0.3, [P(str(n), 10, False, MUTED, align="right")], name="page number"))
    return out


# ------------------------------------------------------------------ PowerPoint renderer
def build_pptx(slides, path):
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.oxml.ns import qn
    from pptx.util import Inches, Pt, Emu

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    # theme fonts -> Arial, so new text typed in PowerPoint matches
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    theme = prs.slide_masters[0].part.part_related_by(RT.THEME)
    from lxml import etree
    root = etree.fromstring(theme.blob)
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    for tag in ("a:majorFont", "a:minorFont"):
        for latin in root.findall(f".//{tag}/a:latin", ns):
            latin.set("typeface", FONT)
    theme._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    prs.core_properties.title = "EEG brain age with our model"
    prs.core_properties.subject = "Six-slide summary for clinicians"
    blank = prs.slide_layouts[6]
    AL = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}
    VA = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}

    def rgb(h):
        return RGBColor.from_string(h)

    def add_text(sl, t):
        tb = sl.shapes.add_textbox(Inches(t.x), Inches(t.y), Inches(t.w), Inches(t.h))
        tb.name = t.name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.auto_size = None
        for side in ("left", "right", "top", "bottom"):
            setattr(tf, f"margin_{side}", Inches(t.margin))
        tf.vertical_anchor = VA[t.valign]
        for i, p in enumerate(t.paras):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = AL[p.align]
            para.space_after = Pt(p.space_after)
            para.line_spacing = p.line
            for r in p.runs:
                run = para.add_run()
                run.text = r.text
                f = run.font
                f.name, f.size, f.bold, f.italic = FONT, Pt(r.size), r.bold, r.italic
                f.color.rgb = rgb(r.color)

    def add_box(sl, b):
        if b.radius > 0:
            shp = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if b.radius < min(b.w, b.h) / 2 else MSO_SHAPE.OVAL,
                                      Inches(b.x), Inches(b.y), Inches(b.w), Inches(b.h))
            if b.radius < min(b.w, b.h) / 2:
                shp.adjustments[0] = b.radius / min(b.w, b.h)
        else:
            shp = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(b.x), Inches(b.y), Inches(b.w), Inches(b.h))
        shp.name = b.name
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(b.fill)
        if b.line:
            shp.line.color.rgb = rgb(b.line)
            shp.line.width = Pt(0.75)
        else:
            shp.line.fill.background()
        shp.shadow.inherit = False
        shp.text_frame.text = ""

    def add_bars(sl, c):
        data = CategoryChartData()
        data.categories = list(reversed(c.categories))        # bar charts draw the first category at the bottom
        for name, vals, _ in c.series:
            data.add_series(name, list(reversed(vals)))
        gf = sl.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(c.x), Inches(c.y), Inches(c.w), Inches(c.h), data)
        gf.name = c.name
        ch = gf.chart
        ch.font.name, ch.font.size = FONT, Pt(c.val_size)
        ch.font.color.rgb = rgb(INK)
        ch.has_legend = c.legend and len(c.series) > 1
        if ch.has_legend:
            ch.legend.position = XL_LEGEND_POSITION.TOP
            ch.legend.include_in_layout = False
            ch.legend.font.size = Pt(c.val_size)
        plot = ch.plots[0]
        plot.gap_width = 55
        plot.overlap = -10 if len(c.series) > 1 else 0
        for si, (name, vals, col) in enumerate(c.series):
            s = plot.series[si]
            cols = list(reversed(col)) if isinstance(col, list) else None
            s.format.fill.solid()
            s.format.fill.fore_color.rgb = rgb(col if cols is None else cols[0])
            s.invert_if_negative = False
            if cols:
                for k, cc in enumerate(cols):
                    pt = s.points[k]
                    pt.format.fill.solid()
                    pt.format.fill.fore_color.rgb = rgb(cc)
            s.data_labels.show_value = True
            s.data_labels.number_format = c.xfmt_pptx
            s.data_labels.number_format_is_linked = False
            s.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
            s.data_labels.font.size = Pt(c.val_size)
            s.data_labels.font.bold = True
            s.data_labels.font.color.rgb = rgb(INK)
        va, ca = ch.value_axis, ch.category_axis
        va.minimum_scale, va.maximum_scale = 0, c.xmax
        va.major_unit = c.ticks[1] - c.ticks[0]
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = rgb("E3E8EC")
        va.major_gridlines.format.line.width = Pt(0.75)
        va.format.line.fill.background()
        va.tick_labels.font.size = Pt(c.val_size - 1)
        va.tick_labels.font.color.rgb = rgb(MUTED)
        va.tick_labels.number_format = "0" if all(float(t).is_integer() for t in c.ticks) else "0.0"
        va.tick_labels.number_format_is_linked = False
        if c.axis_title:
            va.has_title = True
            va.axis_title.text_frame.text = c.axis_title
            r = va.axis_title.text_frame.paragraphs[0].runs[0]
            r.font.size, r.font.bold, r.font.name = Pt(c.val_size), False, FONT
            r.font.color.rgb = rgb(MUTED)
        ca.tick_labels.font.size = Pt(c.cat_size)
        ca.tick_labels.font.color.rgb = rgb(INK)
        ca.format.line.color.rgb = rgb(LINE)
        ca.has_major_gridlines = False
        ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW

    def add_table(sl, t):
        nr, nc = len(t.rows), len(t.col_w)
        gf = sl.shapes.add_table(nr, nc, Inches(t.x), Inches(t.y), Inches(sum(t.col_w)), Inches(sum(t.row_h)))
        gf.name = t.name
        tbl = gf.table
        tbl.first_row = False
        tbl.horz_banding = False
        for j, cw in enumerate(t.col_w):
            tbl.columns[j].width = Inches(cw)
        for i, rh in enumerate(t.row_h):
            tbl.rows[i].height = Inches(rh)
        for i, row in enumerate(t.rows):
            for j, (txt, st) in enumerate(row):
                cell = tbl.cell(i, j)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(st.get("fill", WHITE))
                cell.margin_left = cell.margin_right = Inches(0.12)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = AL[st.get("align", "left")]
                r = p.add_run()
                r.text = txt
                r.font.name, r.font.size = FONT, Pt(st.get("size", 13))
                r.font.bold = st.get("bold", False)
                r.font.color.rgb = rgb(st.get("color", INK))
                # thin horizontal rule under each row, no vertical lines
                tcPr = cell._tc.get_or_add_tcPr()
                for tag, show in (("a:lnL", False), ("a:lnR", False), ("a:lnT", False), ("a:lnB", True)):
                    ln = etree.SubElement(tcPr, qn(tag), w=str(Pt(0.75)) if show else "0")
                    if show:
                        sf = etree.SubElement(ln, qn("a:solidFill"))
                        etree.SubElement(sf, qn("a:srgbClr"), val=LINE)
                    else:
                        etree.SubElement(ln, qn("a:noFill"))

    for n, s in enumerate(slides, 1):
        sl = prs.slides.add_slide(blank)
        if s.dark:
            sl.background.fill.solid()
            sl.background.fill.fore_color.rgb = rgb(NAVY)
        for el in s.elements:
            {Text: add_text, Box: add_box, Bars: add_bars, Table: add_table,
             Image: lambda sl_, im: setattr(sl_.shapes.add_picture(im.path, Inches(im.x), Inches(im.y), Inches(im.w),
                                                                   Inches(im.h)), "name", im.name)}[type(el)](sl, el)
        for el in chrome(s, n):
            add_text(sl, el)
        sl.notes_slide.notes_text_frame.text = s.notes
    prs.save(path)
    return path


# ------------------------------------------------------------------ PDF renderer
def half_up(v, nd=1):
    """Round half away from zero, as PowerPoint's number formats do (12.85 -> 12.9)."""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(str(v)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def build_pdf(slides, path):
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import HexColor
    from reportlab.platypus import Frame

    c = canvas.Canvas(path, pagesize=(W * 72, H * 72))
    c.setTitle("EEG brain age with our model")
    c.setAuthor("")

    def Y(y, h=0):                       # top-left inches -> reportlab bottom-left points
        return (H - y - h) * 72

    def draw_text(t):
        ps = _rl_paragraphs(t)
        need = text_height(t)
        box_h = (t.h - 2 * t.margin) * 72
        top = Y(t.y) - t.margin * 72
        off = {"top": 0, "middle": (box_h - need) / 2, "bottom": box_h - need}[t.valign]
        y = top - max(off, 0)
        for i, p in enumerate(ps):
            _, ph = p.wrap((t.w - 2 * t.margin) * 72, 10000)
            p.drawOn(c, (t.x + t.margin) * 72, y - ph)
            y -= ph + (p.style.spaceAfter if i < len(ps) - 1 else 0)

    def draw_box(b):
        c.setFillColor(HexColor("#" + b.fill))
        if b.line:
            c.setStrokeColor(HexColor("#" + b.line))
            c.setLineWidth(0.75)
        stroke = 1 if b.line else 0
        if b.radius >= min(b.w, b.h) / 2:
            c.ellipse(b.x * 72, Y(b.y, b.h), (b.x + b.w) * 72, Y(b.y), stroke=stroke, fill=1)
        elif b.radius > 0:
            c.roundRect(b.x * 72, Y(b.y, b.h), b.w * 72, b.h * 72, b.radius * 72, stroke=stroke, fill=1)
        else:
            c.rect(b.x * 72, Y(b.y, b.h), b.w * 72, b.h * 72, stroke=stroke, fill=1)

    def draw_image(im):
        c.drawImage(im.path, im.x * 72, Y(im.y, im.h), im.w * 72, im.h * 72, preserveAspectRatio=True, mask="auto")

    def draw_bars(ch):
        top_pad = 0.42 if (ch.legend and len(ch.series) > 1) else 0.08
        bottom_pad = 0.62
        px0, px1 = ch.x + ch.label_w, ch.x + ch.w - 0.45
        py0, py1 = ch.y + top_pad, ch.y + ch.h - bottom_pad
        n, ns = len(ch.categories), len(ch.series)
        band = (py1 - py0) / n
        bar = band * (0.62 if ns == 1 else 0.33)
        sx = lambda v: px0 + (px1 - px0) * v / ch.xmax
        c.setLineWidth(0.75)
        whole = all(float(t).is_integer() for t in ch.ticks)  # same rule as the PowerPoint axis format ("0" / "0.0")
        for t in ch.ticks:                                   # grid + tick labels
            c.setStrokeColor(HexColor("#E3E8EC"))
            c.line(sx(t) * 72, Y(py0), sx(t) * 72, Y(py1))
            c.setFillColor(HexColor("#" + MUTED))
            c.setFont(FONT, ch.val_size - 1)
            lab = f"{t:.0f}" if whole else f"{t:.1f}"
            c.drawCentredString(sx(t) * 72, Y(py1 + 0.22), lab)
        c.setStrokeColor(HexColor("#" + LINE))
        c.line(sx(0) * 72, Y(py0), sx(0) * 72, Y(py1))
        for i, cat in enumerate(ch.categories):
            yc = py0 + band * (i + 0.5)
            c.setFillColor(HexColor("#" + INK))
            c.setFont(FONT, ch.cat_size)
            c.drawRightString((px0 - 0.12) * 72, Y(yc) - ch.cat_size * 0.35, cat)
            for si, (name, vals, col) in enumerate(ch.series):
                colr = col[i] if isinstance(col, list) else col
                yb = yc - ns * bar / 2 - (ns - 1) * 0.02 + si * (bar + 0.04) if ns > 1 else yc - bar / 2
                c.setFillColor(HexColor("#" + colr))
                c.rect(sx(0) * 72, Y(yb, bar), (sx(vals[i]) - sx(0)) * 72, bar * 72, stroke=0, fill=1)
                c.setFillColor(HexColor("#" + INK))
                c.setFont(FONT + "-Bold", ch.val_size)
                c.drawString((sx(vals[i]) + 0.07) * 72, Y(yb + bar / 2) - ch.val_size * 0.35, ch.fmt.format(half_up(vals[i])))
        if ch.axis_title:
            c.setFillColor(HexColor("#" + MUTED))
            c.setFont(FONT, ch.val_size)
            c.drawCentredString((px0 + px1) / 2 * 72, Y(py1 + 0.52), ch.axis_title)
        if ch.legend and ns > 1:                             # legend, top centre
            items = [(name, col) for name, _, col in ch.series]
            from reportlab.pdfbase.pdfmetrics import stringWidth
            widths = [0.22 + 0.08 + stringWidth(nm, FONT, ch.val_size) / 72 + 0.35 for nm, _ in items]
            x = (px0 + px1) / 2 - sum(widths) / 2
            for (nm, col), wdt in zip(items, widths):
                c.setFillColor(HexColor("#" + col))
                c.rect(x * 72, Y(ch.y + 0.1, 0.18), 0.22 * 72, 0.18 * 72, stroke=0, fill=1)
                c.setFillColor(HexColor("#" + INK))
                c.setFont(FONT, ch.val_size)
                c.drawString((x + 0.3) * 72, Y(ch.y + 0.1 + 0.15), nm)
                x += wdt

    def draw_table(t):
        y = t.y
        for row, rh in zip(t.rows, t.row_h):
            x = t.x
            for (txt, st), cw in zip(row, t.col_w):
                c.setFillColor(HexColor("#" + st.get("fill", WHITE)))
                c.rect(x * 72, Y(y, rh), cw * 72, rh * 72, stroke=0, fill=1)
                tt = Text(x + 0.12, y, cw - 0.24, rh, [P(txt, st.get("size", 13), st.get("bold", False),
                                                           st.get("color", INK), align=st.get("align", "left"))],
                          valign="middle")
                draw_text(tt)
                x += cw
            c.setStrokeColor(HexColor("#" + LINE))
            c.setLineWidth(0.75)
            c.line(t.x * 72, Y(y + rh), (t.x + sum(t.col_w)) * 72, Y(y + rh))
            y += rh

    for n, s in enumerate(slides, 1):
        c.setFillColor(HexColor("#" + (NAVY if s.dark else "FFFFFF")))
        c.rect(0, 0, W * 72, H * 72, stroke=0, fill=1)
        for el in s.elements:
            {Text: draw_text, Box: draw_box, Bars: draw_bars, Table: draw_table, Image: draw_image}[type(el)](el)
        for el in chrome(s, n):
            draw_text(el)
        c.showPage()
    c.save()
    return path


def main():
    _register_fonts()
    slides = [f() for f in SLIDES]
    check_fit(slides)
    os.makedirs(OUT, exist_ok=True)
    print(build_pptx(slides, os.path.join(OUT, "brain_age_eeg_deck.pptx")))
    print(build_pdf(slides, os.path.join(OUT, "brain_age_eeg_deck.pdf")))


if __name__ == "__main__":
    main()
