"""Train one model, select on validation, and save held-out predictions."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn

from src.data import CLASSES, HORIZONS, WindowDataset, fi2010_splits, fit_zscore
from src.models import build

MODELS = ("majority", "logreg", "mlp", "lstm_only", "cnn_only", "deeplob")


def choose_device(requested):
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.inference_mode()
def predict(model, dataset, device, batch_size, majority=None):
    if majority is not None:
        return np.tile(np.eye(3, dtype=np.float32)[majority], (len(dataset), 1))
    model.eval()
    probabilities = []
    for start in range(0, len(dataset), batch_size):
        x, _ = dataset.batch(slice(start, start + batch_size))
        probabilities.append(model(x.to(device)).softmax(dim=1).cpu().numpy())
    return np.concatenate(probabilities)


def report(y, predictions):
    metrics = classification_report(y, predictions, labels=[0, 1, 2],
                                    target_names=CLASSES, output_dict=True, zero_division=0)
    return {
        "accuracy": float((y == predictions).mean()),
        "macro_f1": metrics["macro avg"]["f1-score"],
        "weighted_f1": metrics["weighted avg"]["f1-score"],
        "classes": {label: metrics[label] for label in CLASSES},
        "confusion": confusion_matrix(y, predictions, labels=[0, 1, 2]).tolist(),
        "samples": len(y),
    }


def atomic_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def evaluate(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    if args.dataset == "crypto":
        from src.crypto import crypto_splits
        splits, metadata = crypto_splits(args.data)
    else:
        splits = fi2010_splits(args.data, args.horizon, args.variant, args.dataset == "smoke")
        metadata = {"variant": args.variant, "horizon_updates": args.horizon}
    stats = fit_zscore(splits[0])
    train, validation, test = [
        WindowDataset(segments, stats, args.train_stride if index == 0 else args.eval_stride)
        for index, segments in enumerate(splits)
    ]
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Each split must contain at least one complete window")
    output = args.out / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model}_h{args.horizon}_s{args.seed}"
    history = []
    majority = None
    best_epoch = 0
    if args.model == "majority":
        model = None
        majority = int(np.bincount(train.targets, minlength=3).argmax())
        params = 0
    else:
        model = build(args.model).to(device)
        params = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        counts = np.bincount(train.targets, minlength=3)
        weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)),
                               device=device, dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=weights if args.balanced else None)
        best = -1.0
        for epoch in range(1, args.epochs + 1):
            started = time.monotonic()
            model.train()
            losses = []
            for rows in torch.randperm(len(train)).split(args.batch):
                x, y = train.batch(rows)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x.to(device)), y.to(device))
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            val = predict(model, validation, device, args.batch)
            score = float(f1_score(validation.targets, val.argmax(1), labels=[0, 1, 2],
                                   average="macro", zero_division=0))
            result = {"epoch": epoch, "loss": torch.stack(losses).mean().item(),
                      "val_macro_f1": score, "seconds": time.monotonic() - started}
            history.append(result)
            print(args.dataset, args.model, args.seed, result, flush=True)
            if score > best:
                best, best_epoch = score, epoch
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                temporary = output / f"{stem}.tmp.pt"
                torch.save({"state": state, "epoch": epoch, "mean": stats[0].tolist(),
                            "std": stats[1].tolist()}, temporary)
                temporary.replace(output / f"{stem}.pt")
            elif epoch - best_epoch >= args.patience:
                break
        model.load_state_dict(state)

    val_p = predict(model, validation, device, args.batch, majority)
    probabilities = predict(model, test, device, args.batch, majority)
    predicted = probabilities.argmax(1)
    groups = np.array([segment.group for segment in test.segments])[test.group]
    results = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "metadata": metadata, "device": device, "parameters": params,
        "best_epoch": best_epoch, "history": history,
        "train_samples": len(train), "validation": report(validation.targets, val_p.argmax(1)),
        "test": report(test.targets, predicted),
        "by_group": {g: report(test.targets[groups == g], predicted[groups == g])
                     for g in np.unique(groups)},
    }
    atomic_json(output / f"{stem}.json", results)
    temporary = output / f"{stem}.tmp.npz"
    np.savez_compressed(temporary, probabilities=probabilities, y=test.targets,
                        group=test.group, local=test.local, validation_probabilities=val_p,
                        validation_group=validation.group, validation_local=validation.local)
    temporary.replace(output / f"{stem}.npz")
    print(f"{args.dataset} {args.model}: test macro-F1 {results['test']['macro_f1']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="fi2010", choices=("fi2010", "crypto", "smoke"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--variant", choices=("DecPre", "ZScore"), default="DecPre")
    parser.add_argument("--horizon", type=int, choices=HORIZONS, default=10)
    parser.add_argument("--model", choices=MODELS, default="deeplob")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-stride", type=int, default=5)
    parser.add_argument("--eval-stride", type=int, default=5)
    parser.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch, args.train_stride, args.eval_stride) < 1:
        parser.error("epochs, patience, batch, and strides must be positive")
    if args.dataset == "crypto" and args.horizon != 10:
        parser.error("--horizon applies to FI-2010. Crypto uses the five-second target.")
    evaluate(args)


if __name__ == "__main__":
    main()
