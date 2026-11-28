import argparse
import asyncio
import csv
import gzip
import json
import os
from datetime import datetime

import websockets

DEFAULT_URL = "wss://ws.kraken.com/v2"


def parse_ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


class Book:
    def __init__(self, depth: int):
        self.depth = depth
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}

    def apply(self, side: dict, levels: list):
        for lv in levels:
            p, q = float(lv["price"]), float(lv["qty"])
            if q == 0:
                side.pop(p, None)
            else:
                side[p] = q

    def truncate(self):
        # Kraken only updates inside the subscribed depth; drop anything pushed out.
        if len(self.bids) > self.depth:
            for p in sorted(self.bids, reverse=True)[self.depth:]:
                del self.bids[p]
        if len(self.asks) > self.depth:
            for p in sorted(self.asks)[self.depth:]:
                del self.asks[p]

    def top(self, n: int):
        b = sorted(self.bids.items(), reverse=True)[:n]
        a = sorted(self.asks.items())[:n]
        return b, a

    def valid(self, n: int) -> bool:
        b, a = self.top(n)
        return len(b) >= n and len(a) >= n and b[0][0] < a[0][0]


def header(n):
    return (["ts"] + [f"bp{i}" for i in range(n)] + [f"bq{i}" for i in range(n)]
            + [f"ap{i}" for i in range(n)] + [f"aq{i}" for i in range(n)])


async def run(args):
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n = args.levels
    rows = 0
    t_first = None
    next_grid = None
    done = False
    with gzip.open(args.out, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header(n))
        while not done:
            book = Book(args.depth)
            have_snapshot = False
            try:
                async with websockets.connect(args.url, max_size=2**24, ping_interval=20) as ws:
                    await ws.send(json.dumps({"method": "subscribe", "params": {
                        "channel": "book", "symbol": [args.symbol], "depth": args.depth}}))
                    print(f"connected {args.url} {args.symbol} depth={args.depth}", flush=True)
                    async for raw in ws:
                        msg = json.loads(raw)
                        if msg.get("channel") != "book":
                            continue  # heartbeat / status / subscribe ack
                        for d in msg["data"]:
                            t = parse_ts(d["timestamp"]) if "timestamp" in d else None
                            if t is None:
                                continue
                            # emit grid rows describing the state BEFORE this update
                            if have_snapshot and next_grid is not None:
                                while next_grid <= t:
                                    if book.valid(n):
                                        b, a = book.top(n)
                                        w.writerow([f"{next_grid:.3f}"]
                                                    + [p for p, _ in b] + [q for _, q in b]
                                                    + [p for p, _ in a] + [q for _, q in a])
                                        rows += 1
                                    next_grid += args.dt
                            if msg["type"] == "snapshot":
                                book.bids.clear(); book.asks.clear()
                            book.apply(book.bids, d.get("bids", []))
                            book.apply(book.asks, d.get("asks", []))
                            book.truncate()
                            if msg["type"] == "snapshot":
                                have_snapshot = True
                            if t_first is None:
                                t_first = t
                                next_grid = (int(t / args.dt) + 1) * args.dt
                            if t - t_first >= args.seconds:
                                done = True
                                break
                        if done:
                            break
                        if rows and rows % 600 == 0:
                            fh.flush()
            except (websockets.ConnectionClosed, OSError) as e:
                print(f"disconnect: {e!r}", flush=True)
                if args.no_reconnect:
                    break
                await asyncio.sleep(2)
                # after a gap the grid restarts from the next update; analysis drops gap-spanning horizons
                next_grid = None
                t_first = t_first  # keep overall duration clock
    print(f"wrote {rows} rows to {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--symbol", default="BTC/USD")
    ap.add_argument("--depth", type=int, default=100, choices=[10, 25, 100, 500, 1000])
    ap.add_argument("--levels", type=int, default=50, help="levels per side to record")
    ap.add_argument("--dt", type=float, default=0.25, help="grid step, seconds")
    ap.add_argument("--seconds", type=float, default=3600, help="duration in exchange time")
    ap.add_argument("--out", default="data/book.csv.gz")
    ap.add_argument("--no-reconnect", action="store_true")
    asyncio.run(run(ap.parse_args()))
