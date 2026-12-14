"""Render the double-column technical report from committed experiment summaries."""
from argparse import ArgumentParser
from pathlib import Path
import re
from statistics import mean, stdev
from urllib.parse import urlsplit
from xml.sax.saxutils import escape, quoteattr

from reportlab.lib.colors import HexColor, white
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Image, Paragraph, Table, TableStyle

from src.figures import GREEN, INK, MODELS, MUTED, OUTPUT, ROOT, generate, read

WIDTH, HEIGHT = 612, 792
MARGIN, GUTTER = 45, 20
COLUMN = (WIDTH - 2 * MARGIN - GUTTER) / 2
LIGHT = "#e6f3ef"
LINE = "#c3d2ce"
TITLE = "Order Book Price Prediction"
AUTHORS = "Jahan Shah and Bheema Marabai"
REPOSITORY = ("https://github.com/bheemstar-jpg/deeplob-order-book-prediction"
              "/tree/cmpe401-code")
BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=10.5,
                      leading=14, textColor=HexColor(INK))
CAPTION = ParagraphStyle("caption", fontName="Helvetica", fontSize=8.3, leading=11,
                         textColor=HexColor(MUTED))
SUB = ParagraphStyle("sub", fontName="Helvetica-Bold", fontSize=11.5, leading=14,
                     textColor=HexColor(GREEN))
SECTION = ParagraphStyle("section", parent=SUB, fontSize=12.5, leading=16,
                         textColor=HexColor(INK))
ABSTRACT = ParagraphStyle("abstract", parent=BODY, fontSize=10.5, leading=14.3)
RESOURCE = ParagraphStyle("resource", fontName="Helvetica", fontSize=8.7,
                          leading=13, textColor=HexColor(INK))


def resource_link(label, url):
    destination = escape(url.removeprefix("https://"))
    return f'<b>{label}</b> &nbsp; <a href={quoteattr(url)} color="{GREEN}">{destination}</a>'


def pct(value):
    return f"{100 * value:.1f}%"


def bps(value):
    return "-" if value is None else f"{value:+.2f}"


class Paper:
    def __init__(self, path):
        self.pdf = canvas.Canvas(str(path), pagesize=(WIDTH, HEIGHT))
        self.pdf.setTitle(TITLE)
        self.pdf.setAuthor(AUTHORS)
        self.page = 0
        self.x, self.y = MARGIN, 0

    def start(self, topic):
        self.page += 1
        c = self.pdf
        c.setFillColor(HexColor(GREEN))
        c.setFont("Helvetica-Bold", 9)
        c.drawString(MARGIN, 756, "CMPE 401  /  SELF-DEFINED PROJECT")
        c.setFillColor(HexColor(MUTED))
        c.drawRightString(WIDTH - MARGIN, 756, topic.upper())
        c.setStrokeColor(HexColor(LINE))
        c.line(MARGIN, 743, WIDTH - MARGIN, 743)
        c.line(MARGIN, 44, WIDTH - MARGIN, 44)
        c.setFont("Helvetica", 8)
        c.drawString(MARGIN, 29, "Order Book Price Prediction  |  December 2026")
        c.drawRightString(WIDTH - MARGIN, 29, str(self.page))
        self.column(0)

    def column(self, side, top=724):
        self.x = MARGIN + side * (COLUMN + GUTTER)
        self.y = top

    def flow(self, flowable, width=COLUMN, gap=8, x=None):
        _, height = flowable.wrap(width, HEIGHT)
        if self.y - height < 53:
            raise ValueError(f"Content exceeds page {self.page}")
        self.y -= height
        flowable.drawOn(self.pdf, self.x if x is None else x, self.y)
        self.y -= gap

    def p(self, text, style=BODY, width=COLUMN):
        self.flow(Paragraph(text, style), width)

    def h(self, text):
        style = SECTION if re.match(r"^[IVX]+[.-]", text) else SUB
        self.p(text, style)

    def abstract(self, text):
        width = WIDTH - 2 * MARGIN
        paragraph = Paragraph(text, ABSTRACT)
        _, height = paragraph.wrap(width - 26, HEIGHT)
        self.pdf.setFillColor(HexColor(LIGHT))
        self.pdf.roundRect(self.x, self.y - height - 24, width, height + 24, 5, fill=1, stroke=0)
        self.y -= 12
        self.flow(paragraph, width - 26, gap=12, x=self.x + 13)

    def caption(self, text):
        self.p(text, CAPTION)

    def image(self, filename, width):
        figure = Image(str(OUTPUT / filename))
        figure.drawHeight *= width / figure.drawWidth
        figure.drawWidth = width
        self.flow(figure, width)

    def table(self, rows, widths):
        table = Table(rows, colWidths=widths, hAlign="LEFT")
        rules = [
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BACKGROUND", (0, 0), (-1, 0), HexColor(GREEN)),
            ("TEXTCOLOR", (0, 0), (-1, 0), white),
            ("TEXTCOLOR", (0, 1), (-1, -1), HexColor(INK)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor(LIGHT)]),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
        for row_index, row in enumerate(rows[1:], 1):
            if row[0] == "DeepLOB":
                rules.extend([
                    ("FONTNAME", (0, row_index), (-1, row_index), "Helvetica-Bold"),
                    ("BACKGROUND", (0, row_index), (-1, row_index), HexColor("#d9eee7")),
                ])
        table.setStyle(TableStyle(rules))
        self.flow(table)

    def finish(self):
        self.pdf.showPage()


def score_rows(models):
    return [["Model", "Macro F1", "Wt. F1", "Acc."]] + [
        [MODELS[key], pct(entry["test"]["macro_f1"]), pct(entry["test"]["weighted_f1"]),
         pct(entry["test"]["accuracy"])] for key, entry in models.items()
    ]


def class_rows(metrics):
    return [["Class", "Prec.", "Recall", "F1", "Support"]] + [
        [label.title(), pct(row["precision"]), pct(row["recall"]), pct(row["f1-score"]),
         f"{int(row['support']):,}"] for label, row in metrics["classes"].items()
    ]


def compare(models, first, second):
    left = models[first]["test"]["macro_f1"]
    right = models[second]["test"]["macro_f1"]
    return f"{100 * (left - right):+.1f} pp"


def seeds(dataset):
    all_scores = {}
    for model in ("lstm_only", "cnn_only", "deeplob"):
        runs = (read(path) for path in (ROOT / dataset).glob(f"{model}_h10_s*.json"))
        all_scores[model] = {run["config"]["seed"]: run["test"]["macro_f1"] for run in runs}
    return all_scores


def seed_rows(all_scores):
    rows = [["Model", "Runs", "Mean F1", "SD (pp)"]]
    for model, by_seed in all_scores.items():
        scores = list(by_seed.values())
        rows.append([MODELS[model], len(scores), pct(mean(scores)),
                     f"{100 * stdev(scores):.2f}" if len(scores) > 1 else "-"])
    return rows


def render(destination=None, video_url=None):
    experiments, replay = generate()
    fi, crypto = experiments["fi2010"], experiments["crypto"]
    f, k = fi["deeplob"], crypto["deeplob"]
    ft, kt = f["test"], k["test"]
    data = k["metadata"]
    base = replay["strategies"]["deeplob"]["scenarios"]["base"]
    fixed = replay["strategies"]["fixed_interval"]["scenarios"]["base"]
    break_even = None
    if base["trades"] and base["depth_only_bps"] > 0 and replay["base_fee_bps"] > 0:
        mean_fee_cost = base["depth_only_bps"] - base["net_bps"]
        break_even = base["depth_only_bps"] * replay["base_fee_bps"] / mean_fee_cost
    up = kt["classes"]["up"]
    best = max(crypto, key=lambda key: crypto[key]["test"]["macro_f1"])
    destination = destination or OUTPUT / "order-book-price-prediction.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    paper = Paper(destination)

    paper.start("Study overview")
    c = paper.pdf
    c.setFillColor(HexColor(INK))
    c.setFont("Helvetica-Bold", 30)
    c.drawString(MARGIN, 699, TITLE)
    c.setFont("Helvetica", 13)
    c.setFillColor(HexColor(MUTED))
    c.drawString(MARGIN, 674, "DeepLOB on FI-2010 and a cost-aware BTC/USDT replay")
    c.setFont("Helvetica-Bold", 10)
    c.drawString(MARGIN, 650, AUTHORS)
    paper.column(0, 631)
    materials = resource_link("GitHub", REPOSITORY)
    if video_url:
        materials += "<br/>" + resource_link("Presentation", video_url)
    else:
        materials += "<br/><b>Presentation</b> &nbsp; MP4 submitted alongside this report in Canvas."
    paper.flow(Paragraph(materials, RESOURCE), WIDTH - 2 * MARGIN, gap=11)
    paper.abstract(
        f"<b>Abstract.</b> We evaluate whether a convolutional-recurrent model improves "
        f"short-horizon mid-price direction classification and whether its signals survive "
        f"execution costs. We reproduce the DeepLOB architecture on FI-2010 using chronological "
        f"stock-day segments, then train the same model family on seven days of Bybit BTC/USDT "
        f"spot depth. DeepLOB reaches {pct(ft['macro_f1'])} macro F1 on FI-2010 and "
        f"{pct(kt['macro_f1'])} on BTC/USDT for seed 42. Its long-only replay closes "
        f"{base['trades']:,} trades, with {bps(base['gross_bps'])} midpoint bps and "
        f"{bps(base['net_bps'])} net bps per closed trade. We report confusion patterns and "
        f"ablation results alongside fees, spreads, visible depth, and entry delay.")
    start = paper.y - 15
    paper.column(0, start)
    paper.h("I. Introduction")
    paper.p("A limit order book lists outstanding buy and sell interest at discrete prices. "
            "The highest bid and lowest ask define a midpoint and a spread. The sequence of "
            "price and size changes can reveal short-run supply and demand asymmetry. Our "
            "prediction is the direction of the future midpoint, with a separate class for "
            "moves small enough to be treated as flat.")
    paper.p("A classifier can score well while a strategy loses money. Midpoint changes are "
            "measured between reference prices. A marketable buy crosses the ask and a "
            "marketable sell crosses the bid. The available volume at those prices can be "
            "too small, which pushes execution to additional levels. Each fill also incurs "
            "a fee. We use one evaluation for prediction and a separate replay for execution.")
    paper.h("Research questions")
    paper.p("Does a convolutional-recurrent model improve macro F1 over simpler models? "
            "What changes when we remove the convolutional extractor or the recurrent "
            "aggregator? How much of the crypto signal survives spread, depth and fees?")
    paper.column(1, start)
    paper.h("II. Related Work")
    paper.p("Ntakaris et al. [1] released a five-stock benchmark with ten trading days and "
            "five labeled horizons. Keeping their fixed test days makes comparison easier. "
            "Day-level analysis matters because regime and class distributions can change "
            "in this short sample.")
    paper.p("Zhang, Zohren, and Roberts [2] introduced DeepLOB. Spatial convolutions mix price "
            "and size, then sides and levels. Inception branches capture different temporal "
            "scales before an LSTM aggregates the sequence. We compare this structure with "
            "simpler alternatives under common inputs, targets, and validation rules.")
    paper.p("The authors also studied returns on a separate equities dataset. Our extension "
            "uses raw crypto spot quotes for executable-price estimates and contrasts gross "
            "and net results on the exact sequence of replayed positions.")
    paper.h("Contribution")
    paper.p("The project pairs a documented benchmark reproduction with a chronological, "
            "same-venue crypto experiment. We publish replay settings, split boundaries, "
            "data hashes, per-class metrics, and code to regenerate all figures.")
    paper.finish()

    paper.start("Data and methods")
    paper.h("III. Methods")
    paper.p("<b>FI-2010.</b> Use the no-auction decimal-precision files distributed by "
            "the DeepLOB authors [3]. Keep the first 40 rows and use physical label row 145 "
            "(up, flat, down). That shortest released label corresponds to ten underlying "
            "events under the documented boundary audit [4]. Label lookahead is one released "
            "snapshot. The public matrices lack raw event streams and timestamps.")
    paper.p("The training matrix is stock-major, then day-major within each stock. Reassemble "
            "ordinal stock-day blocks from the documented counts. Fit on days 1-6, select "
            "on day 7, and score days 8-10. Each input uses the 100 observations ending "
            "at its label index. Exclude any window whose input or label lookahead crosses "
            "the end of a stock-day segment.")
    paper.table([["Dataset", "Train", "Validation", "Test"],
                 ["FI-2010", "Days 1-6", "Day 7", "Days 8-10"],
                 ["BTC/USDT", "Nov 27-30", "Dec 1", "Dec 2-3"]],
                [73, 57, 58, 54])
    paper.caption("Table I. Chronological partitions. Crypto dates are UTC in 2026.")
    paper.p("<b>BTC/USDT.</b> Replay seven public Bybit spot files [5]. A snapshot resets the "
            "book. Subsequent deltas update, insert, or delete price levels. Discontinuities "
            "in the update ID require a new snapshot. Resample the latest valid state as of "
            "each 250 ms grid time, and break windows at resets and gaps longer than two seconds.")
    paper.p(f"Bybit supplies top-200 events and we keep the ten best levels on each side. "
            f"The flat band equals the median training half-spread ({data['flat_band_bps']:.4f} "
            f"bps) as a fraction of midpoint. Compare it with the five-second forward "
            f"midpoint return. The 100-book lookback covers 24.75 seconds.")
    paper.column(1)
    paper.h("Features and model comparisons")
    paper.p("For FI-2010, apply training-only feature standardization to the supplied decimal "
            "values. For crypto, express prices in basis points relative to each book's midpoint "
            "and apply log(1 + size) to volume before training-only standardization. Keep a "
            "separate copy of the raw quotes and volume for replay.")
    paper.p("The majority baseline uses the most common training class. Logistic regression "
            "and the MLP see the same flattened 100 × 40 input as the temporal models. "
            "The LSTM-only model consumes the full 40-feature sequence without convolutions. "
            "The CNN-only ablation replaces the LSTM with global temporal mean pooling. "
            "DeepLOB keeps the convolutional, Inception and recurrent stages.")
    paper.p(f"Train with Adam (learning rate {f['config']['lr']:.3f}), unweighted cross-entropy, "
            f"batches of {f['config']['batch']}, and a cap of {f['config']['epochs']} epochs. "
            f"Restore the checkpoint with highest validation macro F1, with patience "
            f"{f['config']['patience']}. Train on every fifth eligible FI-2010 window and every "
            f"thirtieth crypto window. Score every fifth FI-2010 window and every twentieth "
            f"crypto window, using matched decision rows across models.")
    paper.h("Execution replay")
    paper.p("Trade long-only with one position at a time, buying 0.01 BTC at the next sampled "
            "book after a qualifying up signal. Attempt to sell five seconds after entry. If "
            "visible exit depth is insufficient, wait for the next book within that segment. "
            "Count entries without adequate depth, signals too near a gap or session end, and "
            "positions without a resolved exit separately.")
    paper.p("A midpoint fill estimates gross movement. Using entry ask and exit bid applies "
            "the observed spread. Walking the book adds size-dependent slippage. The net "
            "scenario also charges the documented spot taker rate of 10 bps per side [6]. "
            "Select each confidence threshold by validation depth-only return, subject to "
            "five completed validation trades. Freeze it before the test replay.")
    paper.finish()

    paper.start("Prediction results")
    paper.h("IV-A. Prediction results")
    paper.image("model-comparison.png", WIDTH - 2 * MARGIN)
    paper.p("Figure 1. Test macro F1 across common samples, seed 42. Orange marks the ablations. "
            "Macro F1 averages the three class F1 scores equally.", CAPTION, WIDTH - 2 * MARGIN)
    start = paper.y - 5
    paper.column(0, start)
    paper.h("FI-2010 benchmark")
    paper.table(score_rows(fi), [84, 57, 50, 50])
    paper.caption(f"Table II. {ft['samples']:,} test windows. Wt. F1 weights each class by support.")
    paper.p(f"DeepLOB changes macro F1 by {compare(fi, 'deeplob', 'cnn_only')} versus the CNN-only "
            f"ablation and {compare(fi, 'deeplob', 'lstm_only')} versus the LSTM-only ablation. "
            f"Flat accounts for {pct(ft['classes']['flat']['support'] / ft['samples'])} of test "
            f"windows. Accuracy alone can therefore obscure errors on both directional classes.")
    paper.p(f"The published Setup 2 row reports 84.47% accuracy and 83.40% F1 at k=10. "
            f"Our accuracy is {pct(ft['accuracy'])}. We report both F1 averages because the "
            f"paper's table does not explicitly identify its averaging rule. See Section V "
            f"for the differences in experimental protocol.")
    paper.column(1, start)
    paper.h("Bybit spot classification")
    paper.table(score_rows(crypto), [84, 57, 50, 50])
    paper.caption(f"Table III. {kt['samples']:,} test windows. Training and tuning use Bybit data only.")
    paper.p(f"{MODELS[best]} has the highest test macro F1 among the six models in seed 42. "
            f"DeepLOB changes macro F1 by {compare(crypto, 'deeplob', 'cnn_only')} versus the "
            f"CNN-only ablation and {compare(crypto, 'deeplob', 'lstm_only')} versus LSTM-only. "
            f"Its up predictions have {pct(up['precision'])} precision and {pct(up['recall'])} "
            f"recall before the trading threshold.")
    paper.p("Classification compares every eligible scored window with a five-second target. "
            "The execution replay opens only on selected up signals, applies a position limit, "
            "and measures movement from the actual modeled entry. These restrictions change "
            "the evaluated sample.")
    paper.finish()

    paper.start("Per-class and daily results")
    paper.h("IV-B. DeepLOB error analysis")
    paper.image("confusions.png", WIDTH - 2 * MARGIN)
    paper.p("Figure 2. DeepLOB confusion matrices with row-normalized percentages and counts. "
            "Rows are actual outcomes. Columns are model classifications.", CAPTION, WIDTH - 2 * MARGIN)
    start = paper.y - 5
    for side, title, result, metrics in ((0, "FI-2010", f, ft), (1, "Bybit BTC/USDT", k, kt)):
        paper.column(side, start)
        paper.h(title)
        paper.table(class_rows(metrics), [45, 47, 47, 47, 55])
        paper.table([["Session", "Windows", "Macro F1"]] +
                    [[day, f"{row['samples']:,}", pct(row["macro_f1"])]
                     for day, row in result["by_group"].items()], [99, 65, 77])
        number = "IV" if side == 0 else "V"
        paper.caption(f"Table {number}. {title} per-class scores and session-level macro F1.")
        weakest = min(metrics["classes"], key=lambda label: metrics["classes"][label]["f1-score"])
        row = metrics["classes"][weakest]
        paper.p(f"The weakest class is <b>{weakest}</b> with {pct(row['f1-score'])} F1 "
                f"from {int(row['support']):,} "
                f"true windows. The session table tests whether the pooled result hides "
                f"a drop on one of the held-out days.")
    paper.finish()

    paper.start("Execution and sensitivity")
    paper.h("IV-C. Crypto execution")
    paper.image("cost-stages.png", WIDTH - 2 * MARGIN)
    paper.p("Figure 3. The same closed trades evaluated at midpoint, bid/ask, depth-weighted "
            "and net prices. Negative values indicate losses. Fee rates apply to the "
            "actual quote value of each modeled fill.", CAPTION, WIDTH - 2 * MARGIN)
    start = paper.y
    paper.column(0, start)
    names = {"fixed_interval": "Fixed time", "logreg": "Logistic", "deeplob": "DeepLOB"}
    rows = [["Strategy", "Trades", "Mid bps", "Net bps"]]
    for name, label in names.items():
        row = replay["strategies"][name]["scenarios"]["base"]
        rows.append([label, f"{row['trades']:,}", bps(row["gross_bps"]), bps(row["net_bps"])])
    rows.append(["No trade", "0", "-", "-"])
    paper.table(rows, [84, 48, 54, 55])
    paper.caption("Table VI. Base cost scenario. No-trade holds cash and incurs no fills.")
    paper.p(f"DeepLOB's selected trades average {bps(base['gross_bps'])} bps at midpoint, "
            f"{bps(base['spread_only_bps'])} at the best quotes, "
            f"{bps(base['depth_only_bps'])} after depth, and "
            f"{bps(base['net_bps'])} after fees. Its exposure is "
            f"{pct(base['exposure_fraction'])} of the usable test time. "
            f"The fixed-time baseline averages {bps(fixed['net_bps'])} net bps.")
    if break_even is not None:
        paper.p(f"At the same trade times and size, the depth-adjusted edge implies a "
                f"break-even taker fee of about {break_even:.2f} bps per fill. This is "
                f"well below the 10 bps base fee in this replay.")
    rejects = base["rejected"]
    paper.p(f"In the DeepLOB base scenario, {rejects['gap_or_end']:,} eligible signals "
            f"were too close to a gap or boundary, {rejects['entry_depth']:,} could not "
            f"open at visible depth, and {rejects['unresolved_exit']:,} positions did not "
            f"have a modeled exit inside the segment. We report means on closed trades.")
    paper.column(1, start)
    paper.h("Sensitivity and spread regimes")
    scenarios = replay["strategies"]["deeplob"]["scenarios"]
    cases = {"base": "Base", "delay_1s": "1 s delay", "size_10x": "0.10 BTC",
             "lower_fee": "2.5 bps / side", "no_fee": "Zero fee"}
    paper.table([["Case", "Trades", "Net bps"]] +
                [[label, f"{scenarios[key]['trades']:,}", bps(scenarios[key]["net_bps"])]
                 for key, label in cases.items()], [112, 57, 72])
    paper.caption("Table VII. One-at-a-time sensitivity for DeepLOB. The lower-fee rate is hypothetical.")
    cut = replay["spread_cut_bps"]
    for regime, row in base["spread_regimes"].items():
        comparison = "at or below" if regime == "tight" else "above"
        paper.p(f"<b>{regime.title()} spread.</b> Entry spread {comparison} the "
                f"training median of {cut:.4f} bps. {row['trades']:,} closed trades, "
                f"{bps(row['net_bps'])} mean net bps.")
    paper.p("Depth walking estimates immediate, visible execution. The replay has no passive "
            "queue position, no hidden liquidity, and no feedback from our simulated orders "
            "into the market. The delay test is a sensitivity check on this simplified replay.")
    paper.finish()

    paper.start("Discussion and references")
    start = paper.y
    paper.column(0, start)
    paper.h("V. Discussion and limitations")
    paper.p("Our FI-2010 setup matches the late holdout days and targets a published horizon. "
            "Differences include decimal precision with a training-only scaler, purged "
            "stock-day windows, strided evaluation, and a shorter optimization budget. The "
            "authors describe z-score inputs in the paper and use decimal precision in their "
            "released demo. Our measured gap reflects the combined protocol differences.")
    paper.p(f"The full model's difference from CNN-only was "
            f"{compare(fi, 'deeplob', 'cnn_only')} on FI-2010 and "
            f"{compare(crypto, 'deeplob', 'cnn_only')} on BTC/USDT. In this crypto sample the "
            f"extra recurrence contributed little to pooled macro F1.")
    paper.p("The ablations change model capacity and the sequence readout. A performance "
            "difference therefore measures the effect of replacing that component in this "
            "setup. The decoder and parameter budget are not matched independently.")
    scores = seeds("fi2010")
    paper.table(seed_rows(scores), [81, 40, 60, 60])
    paper.caption("Table VIII. FI-2010 ablation robustness across completed seeds. "
                  "SD is sample standard deviation in percentage points.")
    matched = sorted(scores["deeplob"].keys() & scores["cnn_only"].keys())
    deltas = [100 * (scores["deeplob"][seed] - scores["cnn_only"][seed]) for seed in matched]
    if len(deltas) > 1:
        paper.p(f"Across {len(deltas)} matched seeds, the full model's macro F1 difference "
                f"from CNN-only ranged from {min(deltas):+.2f} to {max(deltas):+.2f} percentage "
                f"points. This range shows how much the comparison varied across starts.")
    paper.p("FI-2010 represents five instruments over ten trading days. Crypto adds one pair "
            "on one venue over one week. Overlapping labels and nearby market events are "
            "dependent. We provide day-level metrics and seed variation where measured, "
            "without treating per-window scores as independent estimates.")
    paper.column(1, start)
    paper.h("VI. Conclusion")
    paper.p(f"DeepLOB reached {pct(ft['macro_f1'])} FI-2010 macro F1 and "
            f"{pct(kt['macro_f1'])} BTC/USDT macro F1. Its five-second, long-only replay "
            f"averaged {bps(base['net_bps'])} net bps per closed trade at the base fee. "
            f"Any deployment claim would require more regimes, measured venue latency, "
            f"and a broader execution study.")
    paper.h("References")
    references = [
        'A. Ntakaris et al., “Benchmark dataset for mid-price forecasting of limit order '
        'book data with machine learning methods,” <i>Journal of Forecasting</i>, 2018.',
        'Z. Zhang, S. Zohren and S. Roberts, “DeepLOB: Deep Convolutional Neural Networks '
        'for Limit Order Books,” <i>IEEE Transactions on Signal Processing</i>, 2019.',
        'Zhang et al., DeepLOB public implementation and FI-2010 demo data, GitHub.',
        'andrewxhc, “FI-2010 data contract,” <i>deeplob-reproduction</i>, GitHub.',
        'Bybit, “Historical Market Data” and “Orderbook” WebSocket documentation, 2026.',
        'Bybit, “Trading Fee Structure,” VIP 0 spot taker schedule, 2026.',
    ]
    links = [
        "https://doi.org/10.1002/for.2543",
        "https://arxiv.org/abs/1808.03668",
        "https://github.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books",
        "https://github.com/andrewxhc/deeplob-reproduction/blob/main/notes/fi2010_data_contract.md",
        "https://bybit-exchange.github.io/docs/v5/websocket/public/orderbook",
        "https://www.bybit.com/en/help-center/article/Trading-Fee-Structure",
    ]
    for i, (ref, link) in enumerate(zip(references, links), start=1):
        paper.caption(f'[{i}] <link href="{link}">{ref}</link>')
    paper.caption(f'<link href="{REPOSITORY}" color="{GREEN}">Tagged GitHub submission</link>')
    paper.h("Verification and reproducibility")
    paper.p("The data manifests pin archive identities and include counts by day. Synthetic "
            "tests cover split boundaries, final-input alignment, missing classes, and the "
            "book update rules. A deterministic execution fixture verifies depth-weighted "
            "prices, fee deductions, delay, and non-overlapping positions.")
    paper.p("We save validation-selected training history, test confusion matrices, and metrics "
            "for each stock-market day or crypto UTC day. Prediction arrays and checkpoints "
            "can be regenerated with pinned dependencies and the same seed and device.")
    paper.finish()
    paper.pdf.save()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--video-url", help="Publicly accessible YouTube presentation link")
    args = parser.parse_args()
    if args.video_url:
        parts = urlsplit(args.video_url)
        if parts.scheme != "https" or parts.hostname not in {"youtu.be", "youtube.com", "www.youtube.com"}:
            parser.error("--video-url must be an HTTPS YouTube URL")
    render(args.output, args.video_url)
