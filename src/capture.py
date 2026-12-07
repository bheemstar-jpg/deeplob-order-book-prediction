"""Record public Kraken v2 BTC/USD top-of-book depth without trading credentials."""
import argparse
import json
import time
import zlib
from decimal import Decimal
from pathlib import Path


def levels(side, reverse=False):
    return sorted(side.items(), reverse=reverse)[:10]


def checksum(asks, bids):
    fields = (format(value, "f").replace(".", "").lstrip("0")
              for pair in asks + bids for value in pair)
    return zlib.crc32("".join(fields).encode())


def update(side, changes, reverse=False):
    for row in changes:
        price, quantity = row["price"], row["qty"]
        if quantity:
            side[price] = quantity
        else:
            side.pop(price, None)
    return dict(levels(side, reverse))


def capture(output, hours):
    from websockets.sync.client import connect
    from websockets.exceptions import ConnectionClosed

    duration = hours * 3600
    stop = time.monotonic() + duration
    started = False
    subscription = {"method": "subscribe", "params": {
        "channel": "book", "symbol": ["BTC/USD"], "depth": 10, "snapshot": True}}
    with output.open("x", buffering=1) as stream:
        while time.monotonic() < stop:
            session = time.time_ns()
            asks, bids = {}, {}
            ready = False
            last_book = time.monotonic()
            try:
                with connect("wss://ws.kraken.com/v2", open_timeout=10) as socket:
                    socket.send(json.dumps(subscription))
                    while time.monotonic() < stop:
                        if time.monotonic() - last_book > 30:
                            raise ValueError("No valid book for 30 seconds")
                        message = json.loads(socket.recv(timeout=20), parse_float=Decimal)
                        arrival = time.time_ns() // 1_000
                        if message.get("success") is False:
                            raise ValueError(message.get("error"))
                        if message.get("channel") != "book":
                            continue
                        if message["type"] == "snapshot":
                            asks, bids = {}, {}
                            ready = True
                        if not ready:
                            continue
                        for row in message["data"]:
                            asks = update(asks, row["asks"])
                            bids = update(bids, row["bids"], reverse=True)
                            a, b = list(asks.items()), list(bids.items())
                            if not a or not b or a[0][0] <= b[0][0]:
                                raise ValueError("Invalid best bid/ask")
                            if checksum(a, b) != row["checksum"]:
                                raise ValueError("Order book checksum mismatch")
                            if len(a) == len(b) == 10:
                                if not started:
                                    # Preparation needs an update after the final grid boundary.
                                    stop = time.monotonic() + duration + 15
                                    started = True
                                values = [float(v) for ask, bid in zip(a, b) for v in ask + bid]
                                stream.write(json.dumps([arrival, session, values]) + "\n")
                                last_book = time.monotonic()
            except (OSError, ValueError, ConnectionClosed) as exc:
                print(f"Restarting capture: {exc}", flush=True)
                time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--hours", type=float, default=72)
    args = parser.parse_args()
    if args.hours <= 0:
        parser.error("--hours must be positive")
    capture(args.output, args.hours)
