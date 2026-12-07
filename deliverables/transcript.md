# Order Book Price Prediction

## Can order books predict price direction?

The order book is the current list of prices and amounts available to buy and sell. In this example, the highest bid is ninety-nine ninety-nine and the lowest ask is one hundred dollars and one cent. Their midpoint is one hundred dollars. We predict whether that midpoint will move up, stay flat, or move down.

## Train on the past, test on later days

We first reproduce Deep L O B on F I twenty ten, a public equity benchmark. Each example has a hundred order book snapshots and forty inputs per snapshot. Windows and labels stay within their stock and session, and the test set comes later in time. Then we retrain the same model family on one week of Bybit spot Bitcoin order books.

## Did DeepLOB beat the baselines?

On F I twenty ten, Deep L O B achieved 69.5 percent macro F one. Macro F one gives equal weight to up, flat, and down. We compared a majority-class model, logistic regression, and a multilayer perceptron, then removed each of the two major components. On Bybit, Deep L O B scored 49.2 percent, close to the C N N only model's 48.9 percent.

## How the replay models a trade

Prediction quality and trading returns answer different questions. We open one small long position at a time when the model emits an up signal. We buy at the next book and try to sell five seconds later. We use the available book depth and charge the exchange's base taker fee on both fills.

## What survived execution costs?

The Deep L O B replay closed 2,689 positions. The average midpoint move was 0.43 basis points per trade. Crossing the spread and walking the book changed the fill prices. The net result was minus 19.62 basis points per trade. The paper also checks a one-second delay, ten times the order size, and lower fees. These scenarios use the same held-out market period.

## Read the classification and cost results together

The confusion matrices show which classes the model learned to separate and where it made mistakes. The replay shows how much of the signal remained after paying to trade. Our crypto test covers one pair, one venue and two held-out days. The repository includes the split rules, results, and commands that reproduce the analysis.
