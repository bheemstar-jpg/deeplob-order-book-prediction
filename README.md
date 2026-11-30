# Limit Order Book Price-Direction Prediction (DeepLOB on FI-2010)

CMPE 401 self-defined project. Predict whether the mid-price will move **up / flat / down**
over the next k order book events, by reproducing DeepLOB (Zhang, Zohren & Roberts, 2019)
on the public FI-2010 benchmark, then testing whether the signal survives trading costs.

## Objective
1. Reproduce DeepLOB (CNN + Inception + LSTM) on FI-2010 and compare with published numbers.
2. Compare against baselines (logistic regression, MLP).
3. Ablation: CNN-only vs. CNN+LSTM.
4. Cost-aware check: does the predicted edge exceed the bid-ask spread (+ fees)?

## Rigor choices
- Strictly chronological splits: first 80% of training days = train, last 20% = validation. Official later days = test. No shuffling across split boundaries.
- Normalisation statistics computed on the training portion only.
- Test files are evaluated once, after early stopping on validation macro-F1.
- Class-weighted loss (classes are imbalanced); metrics are macro-F1 and per-class, not just accuracy.
- Fixed seeds; pinned requirements.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
Download FI-2010 (NoAuction, DecPre variant) and place the files in `data/`:
`Train_Dst_NoAuction_DecPre_CF_7.txt`, `Test_Dst_NoAuction_DecPre_CF_{7,8,9}.txt`.
Device is chosen automatically (CUDA, Apple MPS, or CPU).

## Usage
```bash
make smoke        # offline sanity check on synthetic data (not real results)
make baselines H=10
make deeplob H=10
make ablation H=10
```
Results are written as JSON to `results/`.

## Results
_TODO: fill from results/*.json (macro-F1 per test day, confusion matrix, cost table)._

## Limitations
_TODO: overlapping signals in the cost check, no latency or market impact, FI-2010 is 2010 Nordic data, 10 days / 5 stocks._

## Reference
Zhang, Z., Zohren, S., Roberts, S. (2019). DeepLOB: Deep Convolutional Neural Networks for Limit Order Books. IEEE TSP.
Ntakaris et al. (2018). Benchmark dataset for mid-price forecasting of limit order book data with machine learning methods. J. Forecasting.
