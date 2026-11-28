import argparse
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

OUT_PRIMARY = ("obi_5", 1.0)


def load(path):
    df = pd.read_csv(path)
    n = sum(c.startswith("bp") for c in df.columns)
    g = lambda p: df[[f"{p}{i}" for i in range(n)]].to_numpy(float)
    return df["ts"].to_numpy(float), g("bp"), g("bq"), g("ap"), g("aq")


def infer_tick(bp, ap):
    d = np.concatenate([np.diff(bp[:, :5], axis=1).ravel() * -1, np.diff(ap[:, :5], axis=1).ravel()])
    d = d[d > 1e-9]
    return float(np.round(np.min(d), 8))


def imbalance(bq, aq, k, w=None):
    if w is None:
        b, a = bq[:, :k].sum(1), aq[:, :k].sum(1)
    else:
        b, a = (bq[:, :k] * w).sum(1), (aq[:, :k] * w).sum(1)
    return (b - a) / (b + a)


def ofi(bp, bq, ap, aq):
    """Top-of-book order flow imbalance (Cont, Kukanov & Stoikov 2014), per row."""
    e_b = np.where(bp[1:, 0] > bp[:-1, 0], bq[1:, 0],
                   np.where(bp[1:, 0] == bp[:-1, 0], bq[1:, 0] - bq[:-1, 0], -bq[:-1, 0]))
    e_a = np.where(ap[1:, 0] < ap[:-1, 0], aq[1:, 0],
                   np.where(ap[1:, 0] == ap[:-1, 0], aq[1:, 0] - aq[:-1, 0], -aq[:-1, 0]))
    return np.concatenate([[0.0], e_b - e_a])


def build(ts, bp, bq, ap, aq, h_rows, dt):
    tick = infer_tick(bp, ap)
    mid = (bp[:, 0] + ap[:, 0]) / 2
    spread = (ap[:, 0] - bp[:, 0]) / tick
    F = {
        "obi_1": imbalance(bq, aq, 1),
        "obi_5": imbalance(bq, aq, 5),
        "obi_10": imbalance(bq, aq, 10),
        "wobi_10": imbalance(bq, aq, 10, 1.0 / (np.arange(10) + 1)),
    }
    # trailing OFI over the same window length as the horizon, scaled by typical top size
    o = pd.Series(ofi(bp, bq, ap, aq))
    scale = pd.Series(bq[:, 0] + aq[:, 0]).rolling(2000, min_periods=50).mean()
    F["ofi_trailing"] = (o.rolling(h_rows, min_periods=h_rows).sum() / scale).to_numpy()
    fwd = np.full(len(mid), np.nan)
    fwd[:-h_rows] = (mid[h_rows:] - mid[:-h_rows]) / tick
    gap_ok = np.full(len(mid), False)
    gap_ok[:-h_rows] = (ts[h_rows:] - ts[:-h_rows]) <= 1.5 * h_rows * dt  # drop windows spanning gaps
    fwd[~gap_ok] = np.nan
    return F, fwd, spread, tick


def zs(x, ref):
    m, s = np.nanmean(ref), np.nanstd(ref)
    return (x - m) / s


def evaluate(name, x, fwd, spread, h_rows):
    ok = ~np.isnan(x) & ~np.isnan(fwd)
    n_all = len(x)
    split = int(n_all * 0.7)
    tr = ok & (np.arange(n_all) < split)
    te = ok & (np.arange(n_all) >= split)
    res = {"feature": name, "horizon_rows": h_rows}

    # Spearman IC, non-overlapping
    idx = np.arange(0, n_all, h_rows)
    m = ok[idx]
    xi, yi = x[idx][m], fwd[idx][m]
    rho, p = stats.spearmanr(xi, yi)
    res.update(n_indep=int(m.sum()), ic=float(rho), ic_p=float(p))

    # HAC OLS on all rows
    z = zs(x, x[ok])
    X = sm.add_constant(z[ok])
    fit = sm.OLS(fwd[ok], X).fit(cov_type="HAC", cov_kwds={"maxlags": h_rows})
    res.update(beta_ticks_per_sd=float(fit.params[1]), t_hac=float(fit.tvalues[1]),
               r2_insample=float(fit.rsquared))

    # Out-of-sample: slope from train only
    ztr = zs(x, x[tr])
    ftr = sm.OLS(fwd[tr], sm.add_constant(ztr[tr])).fit()
    pred = ftr.params[0] + ftr.params[1] * ztr[te]
    sse = np.sum((fwd[te] - pred) ** 2)
    sst = np.sum((fwd[te] - fwd[tr].mean()) ** 2)
    res["r2_oos"] = float(1 - sse / sst)

    # Hit rate on non-zero moves, non-overlapping test sample
    te_idx = [i for i in idx if te[i] and fwd[i] != 0]
    if len(te_idx) > 20:
        hits = int(np.sum(np.sign(x[te_idx]) == np.sign(fwd[te_idx])))
        res.update(hit_rate=hits / len(te_idx), hit_n=len(te_idx),
                   hit_p=float(stats.binomtest(hits, len(te_idx), 0.5).pvalue))

    # Tradability, test set, train cut-offs, non-overlapping entries
    lo, hi = np.nanquantile(x[tr], [0.1, 0.9])
    te_i = np.array([i for i in idx if te[i]])
    if len(te_i):
        pos = np.where(x[te_i] >= hi, 1, np.where(x[te_i] <= lo, -1, 0))
        sel = pos != 0
        gross = pos[sel] * fwd[te_i][sel]
        net = gross - spread[te_i][sel]
        if len(gross) > 5:
            res.update(trade_n=int(sel.sum()), gross_ticks=float(gross.mean()),
                       net_ticks=float(net.mean()),
                       net_se=float(net.std(ddof=1) / np.sqrt(len(net))),
                       mean_spread_ticks=float(spread[te_i][sel].mean()))
    return res


def deciles(x, fwd):
    ok = ~np.isnan(x) & ~np.isnan(fwd)
    d = pd.DataFrame({"x": x[ok], "y": fwd[ok]})
    d["bin"] = pd.qcut(d["x"], 10, labels=False, duplicates="drop")
    g = d.groupby("bin")["y"].agg(["mean", "std", "count"])
    # SE inflated for overlap: effective n ~ count / h  (caller passes h via attr)
    return d.groupby("bin").agg(x=("x", "mean"), y=("y", "mean"), n=("y", "size"), sd=("y", "std"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--horizons", type=float, nargs="+", default=[0.5, 1, 5])
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    ts, bp, bq, ap_, aq = load(a.path)
    dt = float(np.median(np.diff(ts)))
    print(f"{len(ts):,} rows, dt={dt:.3f}s, span={(ts[-1]-ts[0])/60:.1f} min")

    results, dec = [], {}
    for h in a.horizons:
        h_rows = max(1, int(round(h / dt)))
        F, fwd, spread, tick = build(ts, bp, bq, ap_, aq, h_rows, dt)
        for name, x in F.items():
            r = evaluate(name, x, fwd, spread, h_rows)
            r["horizon_s"] = h
            results.append(r)
            if (name, h) == OUT_PRIMARY:
                d = deciles(x, fwd)
                d["se"] = d["sd"] / np.sqrt(d["n"] / h_rows)   # overlap-adjusted
                dec = d
    print(f"tick={tick}  mean spread={np.mean(spread):.2f} ticks")
    R = pd.DataFrame(results)
    bonf = 0.05 / len(R)
    cols = ["feature", "horizon_s", "n_indep", "ic", "ic_p", "beta_ticks_per_sd", "t_hac",
            "r2_oos", "hit_rate", "gross_ticks", "net_ticks", "net_se"]
    pd.set_option("display.width", 200)
    print(f"\nBonferroni threshold over {len(R)} tests: p < {bonf:.4f}")
    print(R[cols].round(4).to_string(index=False))
    R.to_csv(os.path.join(a.outdir, f"{a.tag}_results.csv"), index=False)
    if len(dec):
        dec.to_csv(os.path.join(a.outdir, f"{a.tag}_deciles.csv"))
    json.dump({"tick": tick, "mean_spread_ticks": float(np.mean(spread)), "bonferroni": bonf,
               "primary": list(OUT_PRIMARY)},
              open(os.path.join(a.outdir, f"{a.tag}_meta.json"), "w"))


if __name__ == "__main__":
    main()
