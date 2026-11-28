# Order book imbalance predictor

Stream a live L2 book, measure buy/sell imbalance, test whether it predicts the next mid-price move, plot liquidity.

```
pip install websockets pandas numpy scipy statsmodels matplotlib

# 1. Record an hour of real data (Kraken public v2 feed, no API key)
python collect.py --symbol BTC/USD --seconds 3600 --out data/btcusd.csv.gz

# 2. Test the signal
python analyze.py data/btcusd.csv.gz --horizons 0.5 1 5 --tag btcusd

# 3. Plots
python plots.py heatmap data/btcusd.csv.gz --minutes 10 --title "BTC/USD" --out out/heatmap.png
python plots.py signal --tag btcusd --out out/signal.png
```

## Offline self-test (synthetic, no network)
```
python sim_feed.py --beta 1.0 --port 8765 &      # planted signal
python sim_feed.py --beta 0.0 --port 8766 &      # null
python collect.py --url ws://127.0.0.1:8765 --seconds 3590 --no-reconnect --out data/sim_signal.csv.gz
python analyze.py data/sim_signal.csv.gz --tag signal
```
Pass `--label "SYNTHETIC DATA"` to plots so the output can't be mistaken for a market.

## Method (decided before looking at results)
- Imbalance = (bid size - ask size) / (bid size + ask size) over top 1/5/10 levels, plus a depth-weighted version.
- Target = mid-price change over the next 0.5 / 1 / 5 s, in ticks.
- **Primary test:** `obi_5` at 1 s. Everything else is exploratory; Bonferroni threshold is printed.
- Spearman IC on non-overlapping samples; HAC (Newey-West) OLS on all rows; 70/30 chronological split for out-of-sample R^2; hit rate on non-zero moves.
- Tradability: long top decile / short bottom decile, net of paying the full spread. Exchange fees excluded.
- Trailing order-flow imbalance (Cont-Kukanov-Stoikov) included as a comparison signal.

## Known limits
- Live collector is untested against the real Kraken feed (sandbox blocked it); it is tested against a mock of the documented v2 message format. Kraken's book CRC32 checksum is not verified.
- Top-N snapshots only (default 100 levels, 50 recorded), so the heatmap shows a narrow band near the touch.
- Gaps after reconnects are handled by dropping horizons that span them, not by repairing the book.
- One venue, one pair, one session: a result is a result for that hour, not for the market.
