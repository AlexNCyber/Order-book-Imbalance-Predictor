import argparse
import asyncio
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import websockets

TICK = 0.1


def book_at(p, x, noise, depth):
    bid0 = np.floor(p / TICK) * TICK
    ask0 = bid0 + TICK
    i = np.arange(depth)
    decay = 1.0 + 0.5 * np.exp(-i / 15.0)           # a bit more size near the touch
    bq = 0.8 * decay * np.exp(+0.6 * x) * noise[0]
    aq = 0.8 * decay * np.exp(-0.6 * x) * noise[1]
    bids = {round(bid0 - k * TICK, 1): round(float(bq[k]), 4) for k in range(depth)}
    asks = {round(ask0 + k * TICK, 1): round(float(aq[k]), 4) for k in range(depth)}
    return bids, asks


def diff(old, new):
    out = [{"price": p, "qty": q} for p, q in new.items() if old.get(p) != q]
    out += [{"price": p, "qty": 0} for p in old if p not in new]
    return out


def make_handler(args):
    async def handler(ws):
        sub = json.loads(await ws.recv())
        symbol = sub["params"]["symbol"][0]
        depth = sub["params"]["depth"]
        rng = np.random.default_rng(args.seed)
        noise = rng.lognormal(0, 0.35, (2, depth))        # persistent per-level shape
        t0 = datetime(2026, 11, 28, 0, 0, tzinfo=timezone.utc)
        p, x = 60000.0, 0.0
        prev_b = prev_a = None
        steps = int(args.hours * 3600 / args.dt)
        await ws.send(json.dumps({"channel": "status", "type": "update", "data": [{"system": "online"}]}))
        for k in range(steps + 1):
            # Price in step k responds to the imbalance visible at step k-1 (strictly causal).
            p += args.beta * x * TICK * 0.015 + 0.25 * TICK * rng.standard_normal()
            x = 0.97 * x + 0.25 * rng.standard_normal()
            b, a = book_at(p, x, noise, depth)
            ts = (t0 + timedelta(seconds=k * args.dt)).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"
            if prev_b is None:
                msg = {"channel": "book", "type": "snapshot", "data": [{
                    "symbol": symbol, "timestamp": ts,
                    "bids": [{"price": q, "qty": s} for q, s in b.items()],
                    "asks": [{"price": q, "qty": s} for q, s in a.items()]}]}
            else:
                msg = {"channel": "book", "type": "update", "data": [{
                    "symbol": symbol, "timestamp": ts,
                    "bids": diff(prev_b, b), "asks": diff(prev_a, a)}]}
            prev_b, prev_a = b, a
            await ws.send(json.dumps(msg))
            if args.realtime:
                await asyncio.sleep(args.dt)
            elif k % 200 == 0:
                await asyncio.sleep(0)
        await ws.close()
    return handler


async def main(args):
    async with websockets.serve(make_handler(args), "127.0.0.1", args.port, max_size=2**24):
        print(f"mock feed on ws://127.0.0.1:{args.port} beta={args.beta}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--beta", type=float, default=1.0, help="0 = no predictive signal")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.1, help="seconds between simulated updates")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--realtime", action="store_true")
    asyncio.run(main(ap.parse_args()))
