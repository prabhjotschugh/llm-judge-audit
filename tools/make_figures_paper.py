"""The three figures of the paper, drawn at their printed size (5.5 in wide) into figures/*.pdf.

    python tools/make_figures_paper.py

Each figure is laid out on one canvas whose units are inches, so that LaTeX includes it at scale 1.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.textpath import TextPath

from make_paper_assets import IDS, indep_values, load, signals_csv
from paper_numbers import LATE, R, ROOT

W = 5.5
# cool pastels; BLUE/LILAC and BLUE/TEAL pass the dataviz validator for colour-blind separation
BLUE, LILAC, TEAL = "#3F74D8", "#B9A0F0", "#2CBBB0"
MINT, MIST = "#A9E0DB", "#E8EAF1"
INK, MUTED, FAINT, GRID, BAND, PANEL = "#1F2430", "#6B7280", "#C9CDD6", "#E9EBF2", "#F6F7FB", "#EEF1F8"
PLUM, DEEPTEAL, NAVY = "#3D2670", "#0F6E68", "#24469C"
TAGS = {"D1": ("#E3EBFB", NAVY), "D2": ("#EDE6FC", PLUM)}
HEAT = LinearSegmentedColormap.from_list("pastel", ["#F4F6FC", "#CFDBF9", "#9DB7F2", "#678CE4", "#4560BE"])
NAME = {j: (f"{a} {b}" if b.startswith("(") else a + b) for j, (a, b) in IDS.items()}
LONG = {j: n + (" †" if j in LATE else "") for j, n in NAME.items()}  # † one sample on Dataset 2
LABEL_PT = 7.4

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.dpi": 300})


def measure(s, size, **kw):
    """Width of a string in inches."""
    return TextPath((0, 0), s, size=size, prop=FontProperties(family="serif", **kw)).get_extents().width / 72


LEFT = max(measure(n, LABEL_PT) for n in LONG.values()) + 0.06  # right edge of the judge labels


def canvas(height):
    fig = plt.figure(figsize=(W, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def box(ax, x, y, w, h, color, r=0.04, z=1, ec="none", **kw):
    patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={min(r, w / 2, h / 2)}", fc=color,
                           ec=ec, zorder=z, **kw)
    ax.add_patch(patch)
    return patch


def text(ax, x, y, s, size=LABEL_PT, color=INK, ha="left", z=6, **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va="center_baseline", zorder=z, **kw)


def header(ax, x, width, title, note, y=0.02, h=0.23):
    box(ax, x, y, width, h, PANEL, r=0.07)
    text(ax, x + 0.09, y + h / 2, title, size=9, fontweight="bold")
    text(ax, x + width - 0.09, y + h / 2, note, size=7.4, color=MUTED, ha="right")


def legend(ax, y, items, gap=0.17):
    """Centred legend; each item is (label, draw(x, y)) with a 0.12 in wide key."""
    widths = [0.17 + measure(s, 7.6) for s, _ in items]
    x = (W - sum(widths) - gap * (len(items) - 1)) / 2
    for (label, draw), width in zip(items, widths):
        draw(x + 0.06, y)
        text(ax, x + 0.17, y, label, size=7.6)
        x += width + gap


def wrong_share(S, v):
    """Share of a judge's RESOLVED samples whose tests fail, at the natural mix."""
    ok = v.p.notna()
    w, p, fail = S.weight[ok], v.p[ok], 1 - S.target[ok].astype(float)
    return float((w * p * fail).sum() / (w * p).sum())


def judge_order(D):
    """By the Dataset 1 wrong share, highest first."""
    S, V = D["D1"]
    share = {j: wrong_share(S, v) for j, v in V.items()}
    return sorted(share, key=share.get, reverse=True)


def rows(order, top, pitch):
    return {j: top + pitch * i for i, j in enumerate(order)}


def row_furniture(ax, ys, pitch):
    for i, (j, y) in enumerate(ys.items()):
        if i % 2 == 0:
            box(ax, 0.01, y - pitch / 2, W - 0.02, pitch, BAND, r=0.04, z=0)
        text(ax, LEFT, y, LONG[j], ha="right")


# ------------------------------------------------------------------ 1. what a judge's verdicts contain
def fig_outcomes(D):
    order = judge_order(D)
    pitch, top = 0.172, 0.66
    ys = rows(order, top, pitch)
    end = ys[order[-1]] + pitch / 2
    height = end + 0.40
    fig, ax = canvas(height)
    row_furniture(ax, ys, pitch)

    x0, between, chip = LEFT + 0.09, 0.14, 0.42
    bar = (W - x0 - between - 2 * (chip + 0.02) - 0.02) / 2
    colors = [BLUE, LILAC, MINT, MIST]
    for k, tag in enumerate(("D1", "D2")):
        S, V = D[tag]
        left = x0 + k * (bar + chip + 0.02 + between)
        rate = float(np.average(S.target, weights=S.weight))
        header(ax, left, bar + chip, f"Dataset {k + 1}", f"{rate:.0%} of attempts pass")
        middle = left + bar + 0.05 + (chip - 0.05) / 2
        text(ax, left, 0.45, "all verdict samples", size=7.2, color=MUTED)
        text(ax, middle, 0.35, "“resolved”", size=7.2, color=PLUM, ha="center", fontweight="bold")
        text(ax, middle, 0.46, "but wrong", size=7.2, color=PLUM, ha="center", fontweight="bold")
        for j, v in V.items():
            y, h = ys[j], 0.126
            ok = v.p.notna()
            p, t, w = v.p[ok], S.target[ok].astype(float), S.weight[ok] / S.weight[ok].sum()
            shares = [(w * p * t).sum(), (w * p * (1 - t)).sum(), (w * (1 - p) * t).sum(),
                      (w * (1 - p) * (1 - t)).sum()]
            clip = box(ax, left, y - h / 2, bar, h, "none", r=0.035, z=2)
            start = left
            for share, color in zip(shares, colors):
                seg = Rectangle((start, y - h / 2), share * bar, h, fc=color, ec="none", zorder=3)
                ax.add_patch(seg)
                seg.set_clip_path(clip)
                start += share * bar
            for cut in np.cumsum(shares)[:-1]:
                if 0.004 < cut < 0.996:
                    ax.plot([left + cut * bar] * 2, [y - h / 2, y + h / 2], color="white", lw=0.8, zorder=4)
            value = wrong_share(S, v)
            tint = tuple(1 - (0.12 + 0.75 * value) * (1 - np.array(to_rgb(LILAC))))
            box(ax, left + bar + 0.05, y - 0.066, chip - 0.05, 0.132, tint, r=0.05, z=3)
            text(ax, middle, y, f"{value:.0%}", size=7.6, color=PLUM, ha="center", fontweight="bold")
        ax.plot([left, left + bar], [end + 0.015] * 2, color=FAINT, lw=0.7)
        for frac, label, ha in ((0, "0", "left"), (0.5, "50%", "center"), (1, "100%", "right")):
            ax.plot([left + frac * bar] * 2, [end + 0.015, end + 0.045], color=FAINT, lw=0.7)
            text(ax, left + frac * bar, end + 0.11, label, size=7, color=MUTED, ha=ha)

    def key(color):
        return lambda x, y: box(ax, x - 0.055, y - 0.05, 0.11, 0.10, color, r=0.025, z=3)

    legend(ax, height - 0.09, [("accepted, tests pass", key(BLUE)), ("accepted, tests fail", key(LILAC)),
                               ("rejected, tests pass", key(MINT)), ("rejected, tests fail", key(MIST))])
    save(fig, "fig_outcomes")


# ------------------------------------------------------------------ 2. can a second opinion catch the error
def fig_second_opinion(D):
    order = judge_order(D)
    pitch, top = 0.172, 0.42
    ys = rows(order, top, pitch)
    end = ys[order[-1]] + pitch / 2
    height = end + 0.50
    fig, ax = canvas(height)
    row_furniture(ax, ys, pitch)
    ref = indep_values(D)

    x0, between = LEFT + 0.09, 0.16
    pw = (W - x0 - between - 0.03) / 2
    lo, hi = 0.46, 1.03
    for k, (tag, name) in enumerate((("D1", "swe_agent"), ("D2", "openhands"))):
        S = D[tag][0]
        auc = signals_csv(name).loc[("accept", "natural")].auroc
        left = x0 + k * (pw + between)

        def px(value):
            return left + (value - lo) / (hi - lo) * pw

        rate = float(np.average(S.target, weights=S.weight))
        header(ax, left, pw, f"Dataset {k + 1}", f"{rate:.0%} of attempts pass")
        for tick in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            chance = tick == 0.5
            ax.plot([px(tick)] * 2, [0.31, end + 0.02], color="#AEB4C2" if chance else GRID,
                    lw=0.9 if chance else 0.6, ls=(0, (3, 2)) if chance else "-", zorder=0.5)
            text(ax, px(tick), end + 0.10, f"{tick:.1f}", size=7, color=MUTED, ha="center")
        for j, y in ys.items():
            obs, indep = ref[tag, j][0], ref[tag, j][4]
            xs = np.linspace(px(obs), px(indep), 48)
            segments = [[(a, y), (b, y)] for a, b in zip(xs[:-1], xs[1:])]
            shades = [tuple(1 - a * (1 - np.array(to_rgb(BLUE)))) for a in np.linspace(0.55, 0.10, len(segments))]
            ax.add_collection(LineCollection(segments, colors=shades, linewidths=3.0, capstyle="projecting",
                                             zorder=2))
            ax.scatter(px(indep), y, s=30, marker="o", facecolor="white", edgecolor=BLUE, linewidth=1.1, zorder=3)
            ax.scatter(px(obs), y, s=36, marker="o", color=BLUE, edgecolor="white", linewidth=0.8, zorder=4)
            if (j, "sampling_entropy") in auc.index:  # absent for a judge with one sample
                ax.scatter(px(auc[j, "sampling_entropy"]), y, s=21, marker="D", color=TEAL, edgecolor="white",
                           linewidth=0.7, zorder=5)
    text(ax, x0 + pw + between / 2, end + 0.23, "AUROC for catching a wrong acceptance  (0.5 = chance)", size=7.8,
         ha="center")

    def key(marker, face, edge, size):
        return lambda x, y: ax.scatter(x, y, s=size, marker=marker, facecolor=face, edgecolor=edge, linewidth=1.1,
                                       zorder=4)

    legend(ax, height - 0.08, [("ask the same judge again", key("D", TEAL, TEAL, 20)),
                               ("ask the other judges", key("o", BLUE, BLUE, 30)),
                               ("other judges, if their errors were unrelated to its own", key("o", "white", BLUE, 30))])
    save(fig, "fig_second_opinion")


# ------------------------------------------------------------------ 3. what an audit of each size finds
def fig_audit_heatmap():
    d = pd.concat([pd.read_csv(R / name / "analysis" / "label_budget.csv").assign(tag=tag)
                   for tag, name in (("D1", "swe_agent"), ("D2", "openhands"))])
    sizes = [25, 50, 100, 400]
    judges = d[d.n_labels == 25].sort_values("true_J")[["judge", "tag", "true_J"]].to_records(index=False)
    below = [r for r in judges if r[2] < 0.5]
    above = [r for r in judges if r[2] >= 0.5]
    pitch, top, divider = 0.138, 0.57, 0.19
    height = top + pitch * len(judges) + divider + 0.05
    fig, ax = canvas(height)

    x_tag, x_tiles = LEFT + 0.05, LEFT + 0.35
    tile, step = 0.475, 0.50
    span = step * len(sizes) - (step - tile)
    x_bar = x_tiles + span + 0.10
    bar_w = W - x_bar - 0.32
    jmax = 0.7

    text(ax, x_tiles + span / 2, 0.08, "Share of audits that fail the judge, by number of test results", size=8,
         ha="center", fontweight="bold")
    for i, n in enumerate(sizes):
        box(ax, x_tiles + i * step, 0.18, tile, 0.165, PANEL, r=0.05)
        text(ax, x_tiles + i * step + tile / 2, 0.263, f"{n}", size=7.6, ha="center", fontweight="bold")
    box(ax, x_bar, 0.18, W - x_bar - 0.01, 0.165, PANEL, r=0.05)
    text(ax, x_bar + (W - x_bar) / 2, 0.263, "judge’s $J$", size=7.6, ha="center")

    def group_rule(y, label):
        width = measure(label, 7.2, style="italic")
        mid = x_tiles + span / 2
        for a, b in ((x_tag, mid - width / 2 - 0.12), (mid + width / 2 + 0.12, x_tiles + span)):
            ax.plot([a, b], [y, y], color=TEAL, lw=0.9, zorder=2, solid_capstyle="round")
        text(ax, mid, y, label, size=7.2, color=DEEPTEAL, ha="center", fontstyle="italic")

    def draw(group, start):
        for i, (j, tag, value) in enumerate(group):
            y = start + pitch * i + pitch / 2
            text(ax, LEFT, y, NAME[j], ha="right")
            fill, ink = TAGS[tag]
            box(ax, x_tag, y - 0.057, 0.235, 0.114, fill, r=0.04)
            text(ax, x_tag + 0.1175, y, tag, size=6.8, color=ink, ha="center", fontweight="bold")
            for k, n in enumerate(sizes):
                share = d[(d.judge == j) & (d.tag == tag) & (d.n_labels == n)]["rejected_at_0.5"].iloc[0]
                box(ax, x_tiles + k * step, y - 0.060, tile, 0.120, HEAT(share), r=0.035)
                color = "white" if share >= 0.66 else (MUTED if share < 0.05 else INK)
                text(ax, x_tiles + k * step + tile / 2, y, f"{share:.0%}", size=7.2, color=color, ha="center")
            box(ax, x_bar, y - 0.033, bar_w, 0.066, GRID, r=0.033)
            box(ax, x_bar, y - 0.033, max(value / jmax * bar_w, 0.035), 0.066, "#8C9BD0", r=0.033, z=2)
            text(ax, W - 0.02, y, f"{value:.2f}", size=7.2, ha="right")
        return start + pitch * len(group)

    group_rule(0.46, "J below 0.5: an audit should fail these")
    end_below = draw(below, top)
    group_rule(end_below + divider / 2, "J above 0.5: an audit should not fail these")
    end = draw(above, end_below + divider)
    for a, b in ((top, end_below), (end_below + divider, end)):
        ax.plot([x_bar + 0.5 / jmax * bar_w] * 2, [a, b], color=TEAL, lw=0.9, ls=(0, (3, 2)), zorder=4)
    save(fig, "fig_audit_heatmap")


if __name__ == "__main__":
    D = {tag: load(tag) for tag in ("D1", "D2")}
    fig_outcomes(D)
    fig_second_opinion(D)
    fig_audit_heatmap()
