import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from analyze import imbalance, load

# Reference palette (light mode): blue sequential ramp 100->700, blue<->red diverging.
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID,
                     "figure.facecolor": SURF, "axes.facecolor": SURF})


def stamp(fig, label):
    if label:
        fig.text(0.99, 0.01, label, ha="right", va="bottom", fontsize=9, color="#b00020", weight="bold")


def heatmap(a):
    ts, bp, bq, ap, aq = load(a.path)
    t_end = ts[-1] if a.end is None else ts[0] + a.end * 60
    t0 = t_end - a.minutes * 60
    m = (ts >= t0) & (ts <= t_end)
    ts, bp, bq, ap, aq = ts[m], bp[m], bq[m], ap[m], aq[m]
    step = max(1, len(ts) // 900)                     # <= ~900 columns
    ts, bp, bq, ap, aq = ts[::step], bp[::step], bq[::step], ap[::step], aq[::step]
    mid = (bp[:, 0] + ap[:, 0]) / 2
    obi = imbalance(bq, aq, 5)

    lo = min(bp[:, -1].min(), mid.min()) if a.range is None else mid.min() - a.range
    hi = max(ap[:, -1].max(), mid.max()) if a.range is None else mid.max() + a.range
    if a.range is None:  # show the span every column actually has, plus the mid excursion
        lo, hi = mid.min() - 0.5 * (mid - bp[:, -1]).mean(), mid.max() + 0.5 * (ap[:, -1] - mid).mean()
    # bins must be whole multiples of the tick, centred on tick multiples, or some bins end up empty
    d = np.concatenate([np.diff(bp[:, :5], axis=1).ravel() * -1, np.diff(ap[:, :5], axis=1).ravel()])
    tick = float(np.round(d[d > 1e-9].min(), 8))
    bucket = tick * max(1, int(np.ceil((hi - lo) / tick / 110)))
    start = np.floor(lo / tick) * tick - tick / 2
    nb = int(np.ceil((hi - start) / bucket))
    edges = start + bucket * np.arange(nb + 1)
    T = np.repeat(np.arange(len(ts))[:, None], bp.shape[1], 1)
    px = np.concatenate([bp, ap], 1).ravel()
    sz = np.concatenate([bq, aq], 1).ravel()
    Tt = np.concatenate([T, T], 1).ravel()
    H, _, _ = np.histogram2d(Tt, px, bins=[np.arange(len(ts) + 1), edges], weights=sz)
    # not every column spans the whole price window: mask cells outside the recorded book
    cover_lo = np.minimum(bp[:, -1], mid)
    cover_hi = np.maximum(ap[:, -1], mid)
    centers = (edges[:-1] + edges[1:]) / 2
    H[(centers[None, :] < cover_lo[:, None]) | (centers[None, :] > cover_hi[:, None])] = np.nan
    Z = np.log1p(H)
    vmax = np.nanpercentile(Z, 99)

    x = (ts - ts[0]) / 60
    fig = plt.figure(figsize=(12, 7), dpi=170)
    gs = fig.add_gridspec(2, 2, height_ratios=[10, 1], width_ratios=[40, 1], hspace=0.06, wspace=0.03)
    ax = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[1, 0], sharex=ax); cax = fig.add_subplot(gs[0, 1])
    pcm = ax.pcolormesh(np.append(x, x[-1] + (x[1] - x[0])), edges, Z.T, cmap=SEQ, vmin=0, vmax=vmax,
                        shading="flat", rasterized=True)
    ax.plot(x, mid, color=INK, lw=1.4, label="mid price")
    ax.plot(x, bp[:, 0], color=INK, lw=0.5, alpha=0.5)
    ax.plot(x, ap[:, 0], color=INK, lw=0.5, alpha=0.5)
    ax.set_ylabel("price"); ax.tick_params(labelbottom=False)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.1f}"))
    ax.legend(loc="upper left", frameon=True, facecolor=SURF, edgecolor=GRID, fontsize=9)
    ax.set_title(f"Liquidity heatmap, resting size by price level over time  ·  {a.title}", loc="left",
                 fontsize=12, color=INK)
    cb = fig.colorbar(pcm, cax=cax); cb.set_label("resting size (log scale)")
    cb.set_ticks([]); cb.outline.set_edgecolor(GRID)
    ax2.pcolormesh(np.append(x, x[-1] + (x[1] - x[0])), [0, 1], obi[None, :], cmap=DIV, vmin=-1, vmax=1,
                   shading="flat", rasterized=True)
    ax2.set_yticks([0.5]); ax2.set_yticklabels(["imb."]); ax2.set_xlabel("minutes")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.125, 0.02, "Imbalance strip: blue = bid-heavy, red = ask-heavy (top 5 levels).  "
             "Cells outside the recorded depth are left blank.", fontsize=8.5, color=INK2)
    stamp(fig, a.label)
    fig.savefig(a.out, bbox_inches="tight"); print("wrote", a.out)


def signal(a):
    d = pd.read_csv(f"out/{a.tag}_deciles.csv")
    R = pd.read_csv(f"out/{a.tag}_results.csv")
    meta = json.load(open(f"out/{a.tag}_meta.json"))
    fig, (l, r) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=170, gridspec_kw={"wspace": 0.28})
    xs = np.arange(len(d))
    l.axhline(0, color=INK2, lw=0.8)
    l.bar(xs, d["y"], width=0.62, color=BLUE, zorder=2)
    l.errorbar(xs, d["y"], yerr=1.96 * d["se"], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    l.set_xticks(xs); l.set_xticklabels([f"{i+1}" for i in xs])
    l.set_xlabel("decile of imbalance (1 = most ask-heavy, 10 = most bid-heavy)")
    l.set_ylabel(f"next {meta['primary'][1]:g}s mid change (ticks)")
    l.set_title(f"Forward move by imbalance decile ({meta['primary'][0]}, 95% CI)", loc="left", fontsize=11, color=INK)
    l.grid(axis="y", color=GRID, zorder=0)
    for s in ("top", "right"):
        l.spines[s].set_visible(False)
    hs = sorted(R["horizon_s"].unique()); w = 0.36
    for k, (feat, col, lab) in enumerate([("obi_5", BLUE, "book imbalance (top 5)"),
                                          ("ofi_trailing", ORANGE, "trailing order flow")]):
        v = R[R.feature == feat].sort_values("horizon_s")["ic"].values
        b = r.bar(np.arange(len(hs)) + (k - 0.5) * w, v, width=w * 0.92, color=col, label=lab, zorder=2)
        for rect, val in zip(b, v):
            r.text(rect.get_x() + rect.get_width() / 2, val + (0.006 if val >= 0 else -0.006), f"{val:+.2f}",
                   ha="center", va="bottom" if val >= 0 else "top", fontsize=8, color=INK)
    r.axhline(0, color=INK2, lw=0.8)
    r.set_xticks(np.arange(len(hs))); r.set_xticklabels([f"{h:g}s" for h in hs])
    r.set_xlabel("prediction horizon"); r.set_ylabel("Spearman IC (non-overlapping samples)")
    r.set_title("Rank correlation with next move", loc="left", fontsize=11, color=INK)
    r.grid(axis="y", color=GRID, zorder=0); r.legend(frameon=False, fontsize=9)
    for s in ("top", "right"):
        r.spines[s].set_visible(False)
    stamp(fig, a.label)
    fig.savefig(a.out, bbox_inches="tight"); print("wrote", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("heatmap"); h.add_argument("path"); h.add_argument("--minutes", type=float, default=10)
    h.add_argument("--end", type=float, default=None, help="window end, minutes from start of data")
    h.add_argument("--range", type=float, default=None, help="price half-range around mid excursion")
    h.add_argument("--out", default="out/heatmap.png"); h.add_argument("--label", default="")
    h.add_argument("--title", default="")
    s = sp.add_parser("signal"); s.add_argument("--tag", default="run"); s.add_argument("--out", default="out/signal.png")
    s.add_argument("--label", default="")
    a = ap.parse_args()
    heatmap(a) if a.cmd == "heatmap" else signal(a)
