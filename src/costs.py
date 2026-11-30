"""Rough cost-aware check. For every non-flat prediction, compare the realised
mid-price move over the label horizon with the cost of crossing the spread.

Uses RAW (un-normalised) prices: rows are [ask_p, ask_v, bid_p, bid_v] x 10 levels.
Simplifications (state these in the paper): signals overlap in time, entry/exit
both cross the spread, fixed extra fee in bps, no latency or market impact.
"""
import numpy as np


def cost_report(raw_feats, label_idx, preds, horizon, fee_bps=0.0):
    ask, bid = raw_feats[:, 0], raw_feats[:, 2]
    mid, spread = (ask + bid) / 2, ask - bid
    t = label_idx
    valid = t + horizon < len(mid)
    t, p = t[valid], preds[valid]
    fwd = mid[t + horizon] - mid[t]
    direction = np.where(p == 0, 1, np.where(p == 2, -1, 0))   # 0=up,1=flat,2=down
    traded = direction != 0
    gross = direction[traded] * fwd[traded]
    cost = spread[t][traded] + 2 * fee_bps * 1e-4 * mid[t][traded]  # round-trip spread + fees
    net = gross - cost
    return {"n_signals": int(traded.sum()), "frac_traded": float(traded.mean()),
            "gross_edge_per_signal": float(gross.mean()) if traded.any() else 0.0,
            "avg_cost_per_signal": float(cost.mean()) if traded.any() else 0.0,
            "net_edge_per_signal": float(net.mean()) if traded.any() else 0.0,
            "pct_profitable_net": float((net > 0).mean()) if traded.any() else 0.0}
