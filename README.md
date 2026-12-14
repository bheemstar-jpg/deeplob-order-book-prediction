# Order Book Price Prediction

CMPE 401 self-defined project. We predict short-term mid-price direction from limit order books with DeepLOB and evaluate whether buy signals survive spread, visible depth, and fees. The benchmark is FI-2010. The extension uses Bybit BTC/USDT spot.

## Reproduce the experiments

Use Python 3.12. On Apple Silicon with access to Metal, set `DEVICE=mps`. The defaults select CUDA, MPS or CPU in that order. Use the same device for matched seed reruns.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make test
make smoke
```

The synthetic smoke run checks model and data plumbing with three distinct files. Its metrics are separate from the real-data results.

### FI-2010

```sh
curl -fL https://raw.githubusercontent.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/master/data/data.zip -o data/fi2010.zip
shasum -a 256 data/fi2010.zip
unzip -n data/fi2010.zip -d data
make fi2010 DEVICE=auto
for seed in 17 73; do
  make deeplob ablation DEVICE=auto SEED="$seed"
done
```

Compare the archive hash with [the manifest](docs/fi2010.json). Training uses days 1–6, validation uses day 7, and the test comprises days 8–10. The training file groups observations by stock and then by day. The [boundary audit](https://github.com/andrewxhc/deeplob-reproduction/blob/main/notes/fi2010_data_contract.md) provides the per-stock/day counts used to recover segments. The default horizon is ten underlying order-book events, one released representation ahead. Every model uses matching strided windows and a scaler fitted on training features.

### Bybit spot L2

```sh
mkdir -p data/bybit
for date in 2026-11-27 2026-11-28 2026-11-29 2026-11-30 2026-12-01 2026-12-02 2026-12-03; do
  curl -fL "https://quote-saver.bycsi.com/orderbook/spot/BTCUSDT/${date}_BTCUSDT_ob200.data.zip" \
    -o "data/bybit/cmpe401-bybit-${date}.zip"
done
make prepare-crypto
make crypto DEVICE=auto
make replay
```

Check the ZIP hashes and per-day coverage against [the crypto manifest](docs/bybit.json). The preparer hashes the archives, replays published snapshots and incrementals, validates uncrossed books, and samples the top ten levels on a 250 ms grid. Each UTC session and any discontinuity is a separate segment. The chronological split is Nov 27–30 for training, Dec 1 for validation, and Dec 2–3 for testing. The target is the five-second forward return binned using a flat band fitted to the median training half-spread. Market data and binary prediction arrays are kept outside Git.

The replay studies a 0.01 BTC long position on a qualifying up signal, enters after the signal and exits after five seconds. Actual bid/ask quotes, depth-weighted prices, and a 10 bps per-side base fee separate midpoint returns from net returns. Sensitivities cover one-second entry delay, 10× size, lower fees, and zero fees. Stops at segment boundaries, insufficient visible depth, and unresolved exits are counted. No live orders or credentials are involved.

## Results and deliverables

**DeepLOB reached 69.55% macro F1 on FI-2010 and 49.20% on Bybit BTC/USDT.**
The CNN-only comparison was 2.52 percentage points lower on FI-2010 and 0.32 points lower on Bybit.
The FI-2010 protocol follows the published holdout days with a separate day-7 validation set, purged stock-day windows, decimal-precision data, and a shorter training budget.

| Model | FI-2010 macro F1 | Bybit macro F1 |
| --- | ---: | ---: |
| Majority class | 27.60% | 19.45% |
| Logistic regression | 39.40% | 43.51% |
| MLP | 27.60% | 44.89% |
| LSTM-only | 58.07% | 45.54% |
| CNN-only | 67.03% | 48.88% |
| DeepLOB | 69.55% | 49.20% |

All models use matching held-out windows for seed 42. Across three FI-2010 seeds, DeepLOB averaged 69.46% macro F1 against 67.52% for CNN-only. The matched gains ranged from 0.61 to 2.69 percentage points. [FI-2010 run records](results/fi2010) include the repeated ablation seeds. [Bybit run records](results/crypto) include per-class and daily results.

The long-only DeepLOB replay closed 2,689 positions. It averaged **+0.43 bps at midpoint**, **+0.39 bps after bid/ask and depth**, and **−19.62 bps after the VIP 0 spot taker fee**. At the same fills, the pre-fee edge implies a break-even rate of about **0.19 bps per fill**. The [replay output](results/crypto/replay.json) also records the fixed-interval, logistic, and no-trade comparators and the sensitivity runs.

![Mean gross and net returns at each stage of the execution replay](docs/cost-stages.png)

- [Six-page report](deliverables/order-book-price-prediction.pdf)
- [Three-minute presentation](deliverables/order-book-price-prediction.mp4) · [Captions](deliverables/order-book-price-prediction.srt) · [Transcript](deliverables/transcript.md)

`results/fi2010/` and `results/crypto/` contain metrics and run settings. Re-executing the training commands regenerates checkpoints and probability arrays used by the replay. The source code for the paper, charts, and video is in `src/report.py`, `src/figures.py`, and `src/video.py`.

```sh
python -m pip install -r docs/requirements.txt
make report
make video
```

Video generation uses the macOS `say` command and Samantha voice. The generated MP4 includes English captions. A standalone SRT and transcript are written alongside it.

## Sources and contributions

This project was completed jointly by Bheema Marabai and Jahan Shah. We split the work throughout, including design, implementation, experiments, analysis and writing. Most commits are under Jahan's name because we worked together on his machine.

- Bheema initialized the repository with the original loader, training scaffold, baseline models, DeepLOB model and first cost check (commit `db85d35`).
- The CMPE 401 extension adds stock/day-safe splitting, ablations, crypto ingestion and cost replay, tests, experiment records, and submission artifacts. We developed it together.

**AI assistance.** We used Claude (Anthropic) as a helper. It wrote the initial scaffold in commit `db85d35` (loader, baseline models, DeepLOB model and first cost check). We reviewed and ran the code and checked the results ourselves.

**Third-party material.** The FI-2010 boundary audit is by `andrewxhc` and is cited as a source for the per-stock/day counts. The dataset, papers and exchange documentation we used are linked below.

- [FI-2010 dataset](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649) · [Ntakaris et al.](https://doi.org/10.1002/for.2543) · [Zhang et al.](https://arxiv.org/abs/1808.03668) · [Authors' DeepLOB code](https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books)
- [Bybit depth protocol](https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook) · [Historical archives](https://www.bybit.com/derivatives/en/history-data) · [Bybit fees](https://www.bybit.com/en/help-center/article/Trading-Fee-Structure)

## Limits

The FI-2010 reproduction uses the authors' demo variant, a strict stock-day split, and a compact training budget. These differ from the original paper's setup. A week of one crypto market cannot establish profitability across regimes. The replay estimates fills from visible depth and does not model queue position, permanent market impact, or exchange acknowledgements.
