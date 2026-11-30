import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.data import load_fi2010, chrono_split, fit_zscore, WindowDataset, WINDOW
from src.models import build
from src.costs import cost_report


def device():
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"


@torch.no_grad()
def predict(model, loader, dev):
    model.eval(); ps, ys = [], []
    for x, y in loader:
        ps.append(model(x.to(dev)).argmax(1).cpu()); ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deeplob", choices=["deeplob", "cnn_only", "mlp", "logreg"])
    ap.add_argument("--train", required=True); ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fee_bps", type=float, default=0.0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = device(); flat = a.model in ("mlp", "logreg")

    feats, labels = load_fi2010(a.train, a.horizon)
    cut = chrono_split(len(labels))
    mean, std = fit_zscore(feats[:cut])               # statistics from TRAIN only
    tr = WindowDataset(feats[:cut], labels[:cut], mean, std, flat=flat)
    va = WindowDataset(feats[cut:], labels[cut:], mean, std, flat=flat)
    # class weights from the training labels only (classes are imbalanced)
    cnt = np.bincount(labels[:cut], minlength=3); w = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float32)

    model = build(a.model, WINDOW).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    lossf = nn.CrossEntropyLoss(weight=w.to(dev))
    tl = DataLoader(tr, a.bs, shuffle=True)           # shuffling WITHIN train windows is fine
    vl = DataLoader(va, 256)

    best, bad, best_state = -1, 0, None
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev); opt.zero_grad()
            loss = lossf(model(x), y); loss.backward(); opt.step(); tot += loss.item()
        p, y = predict(model, vl, dev); f1 = f1_score(y, p, average="macro")
        print(f"ep {ep:02d} loss {tot/len(tl):.4f} val_macroF1 {f1:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if f1 > best: best, bad, best_state = f1, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience: break
    model.load_state_dict(best_state)

    res = {"args": vars(a), "best_val_macro_f1": best, "test": {}}
    for tp in a.test:                                  # test set touched once, after model selection
        tf, tlab = load_fi2010(tp, a.horizon)
        te = WindowDataset(tf, tlab, mean, std, flat=flat)
        p, y = predict(model, DataLoader(te, 256), dev)
        idx = np.arange(len(p)) + WINDOW - 1
        res["test"][Path(tp).name] = {
            "accuracy": float((p == y).mean()), "macro_f1": float(f1_score(y, p, average="macro")),
            "report": classification_report(y, p, target_names=["up", "flat", "down"], output_dict=True, zero_division=0),
            "confusion": confusion_matrix(y, p, labels=[0, 1, 2]).tolist(),
            "costs": cost_report(tf, idx, p, a.horizon, a.fee_bps)}
        print(tp, "acc %.4f macroF1 %.4f" % (res["test"][Path(tp).name]["accuracy"], res["test"][Path(tp).name]["macro_f1"]))
    Path(a.out).mkdir(exist_ok=True)
    out = Path(a.out) / f"{a.model}_h{a.horizon}_s{a.seed}.json"
    out.write_text(json.dumps(res, indent=2)); print("saved", out)


if __name__ == "__main__":
    main()
