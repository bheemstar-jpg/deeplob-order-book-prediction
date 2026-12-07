"""Make the narrated three-minute presentation with an embedded caption track."""
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
import matplotlib
from PIL import Image, ImageDraw, ImageFont

from src.figures import MODELS, OUTPUT, generate

WIDTH, HEIGHT = 1280, 720
FG, BG, TEAL, LIGHT, MUTED = "#162a2d", "#f4f8f6", "#0d7665", "#e0eee9", "#4c6262"
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font(size, bold=False):
    return ImageFont.truetype(str(FONTS / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def box(draw, position, label, value, notes):
    draw.rounded_rectangle(position, radius=20, fill=LIGHT)
    x, y = position[:2]
    draw.text((x + 24, y + 21), label, font=font(23, True), fill=TEAL)
    draw.text((x + 24, y + 67), value, font=font(37, True), fill=FG)
    draw.text((x + 24, y + 126), notes, font=font(19), fill=MUTED)


def chart(frame, filename):
    source = Image.open(OUTPUT / filename).convert("RGB")
    source.thumbnail((1130, 465), Image.Resampling.LANCZOS)
    frame.paste(source, ((WIDTH - source.width) // 2, 140 + (465 - source.height) // 2))


def slide(title, step, visual, path):
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(frame)
    draw.text((70, 40), "CMPE 401   /   ORDER BOOK PRICE PREDICTION", font=font(17, True), fill=TEAL)
    title_size = 42
    while draw.textlength(title, font=font(title_size, True)) > 1140:
        title_size -= 1
    draw.text((70, 74), title, font=font(title_size, True), fill=FG)
    draw.line((70, 136, 1210, 136), fill="#bacdc6", width=2)
    draw.line((70, 632, 1210, 632), fill="#bacdc6", width=2)
    draw.text((70, 649), step, font=font(17), fill=MUTED)
    if isinstance(visual, str):
        chart(frame, visual)
    else:
        for index, (label, value, notes) in enumerate(visual):
            x = 70 + 386 * index
            box(draw, (x, 265, x + 368, 431), label, value, notes)
    frame.save(path)


def spoken_bps(value):
    return ("minus " if value < 0 else "") + f"{abs(value):.2f}"


def scenes(experiments, replay):
    fi, crypto = (experiments[name]["deeplob"]["test"] for name in ("fi2010", "crypto"))
    best = max(experiments["crypto"], key=lambda k: experiments["crypto"][k]["test"]["macro_f1"])
    trades = replay["strategies"]["deeplob"]["scenarios"]["base"]
    gross, net = trades["gross_bps"], trades["net_bps"]
    if trades["trades"]:
        cost_summary = (
            f"The Deep L O B replay closed {trades['trades']:,} positions. The average midpoint move "
            f"was {spoken_bps(gross)} basis points per trade. Crossing the spread and walking the book "
            f"changed the fill prices. The net result was {spoken_bps(net)} basis points per trade."
        )
    else:
        cost_summary = (
            "The Deep L O B replay did not close any positions under the base settings. "
            "The fixed-interval comparison shows the effect of costs in the same period."
        )
    return [
        (26, "Can order books predict price direction?", "Problem",
         [("Best bid", "$99.99", "Highest visible buy price"),
          ("Midpoint", "$100.00", "Reference for the prediction"),
          ("Best ask", "$100.01", "Lowest visible sell price")],
         "The order book is the current list of prices and amounts available to buy and sell. "
         "In this example, the highest bid is ninety-nine ninety-nine and the lowest ask is one hundred dollars and one cent. "
         "Their midpoint is one hundred dollars. We predict whether that midpoint will move up, stay flat, or move down."),
        (30, "Train on the past, test on later days", "Methods",
         [("FI-2010", "Days 1–6", "Train, then validate on day 7"),
          ("FI-2010 holdout", "Days 8–10", "Score after model selection"),
          ("Bybit spot", "4 / 1 / 2 days", "Train, validate, then test")],
         "We first reproduce Deep L O B on F I twenty ten, a public equity benchmark. Each example has "
         "a hundred order book snapshots and forty inputs per snapshot. Windows and labels stay within "
         "their stock and session, and the test set comes later in time. "
         "Then we retrain the same model family on one week of Bybit spot Bitcoin order books."),
        (32, "Did DeepLOB beat the baselines?", "Prediction results", "model-comparison.png",
         f"On F I twenty ten, Deep L O B achieved {fi['macro_f1'] * 100:.1f} percent macro F one. "
         "Macro F one gives equal weight to up, flat, and down. We compared a majority-class model, "
         "logistic regression, and a multilayer perceptron, then removed each of the two major components. "
         f"On Bybit, Deep L O B scored {crypto['macro_f1'] * 100:.1f} percent, and "
         f"{MODELS[best]} had the highest score in this run."),
        (27, "How the replay models a trade", "Execution rules",
         [("Entry", "Next book", "Buy 0.01 BTC on an up signal"),
          ("Exit", "5 seconds", "Sell using visible bid depth"),
          ("Trading costs", "10 bps / side", "Base taker fee, plus spread")],
         "Prediction quality and trading returns answer different questions. We open one small long "
         "position at a time when the model emits an up signal. We buy at the next book and try to sell "
         "five seconds later. We use the available book depth and charge the exchange's base taker fee on both fills."),
        (36, "What survived execution costs?", "Cost sensitivity", "cost-stages.png",
         cost_summary + " The paper also checks a one-second delay, ten times the order size, and lower fees. "
         "These scenarios use the same held-out market period."),
        (29, "Read the classification and cost results together", "Conclusion", "confusions.png",
         "The confusion matrices show which classes the model learned to separate and where it made mistakes. "
         "The replay shows how much of the signal remained after paying to trade. "
         "Our crypto test covers one pair, one venue and two held-out days. "
         "The repository includes the split rules, results, and commands that reproduce the analysis."),
    ]


def stamp(seconds):
    milliseconds = round(seconds * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def caption_chunks(text):
    words = text.split()
    current = []
    for word in words:
        current.append(word)
        if len(" ".join(current)) >= 63 or (len(current) >= 6 and re.search(r"[.?!]$", word)):
            yield " ".join(current)
            current.clear()
    if current:
        yield " ".join(current)


def ffmpeg(*arguments):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                    "-y", *map(str, arguments)], check=True)


def render():
    experiments, replay = generate()
    chapters = scenes(experiments, replay)
    subtitles, transcript = [], []
    elapsed = 0
    with tempfile.TemporaryDirectory(prefix="lob-video-") as directory:
        work = Path(directory)
        clips = []
        for index, (duration, title, step, visual, speech) in enumerate(chapters):
            png, wav, clip = (work / f"scene-{index}.{ext}" for ext in ("png", "wav", "mp4"))
            slide(title, step, visual, png)
            chunks = list(caption_chunks(speech))
            pcm_frames = []
            voice_duration = 0
            for sub, chunk in enumerate(chunks):
                audio = work / f"voice-{index}-{sub}.aiff"
                spoken_wav = audio.with_suffix(".wav")
                subprocess.run(["say", "-v", "Samantha", "-r", "154", "-o", str(audio), chunk],
                               check=True)
                ffmpeg("-i", audio, "-ar", 48_000, "-ac", 1, "-c:a", "pcm_s16le", spoken_wav)
                with wave.open(str(spoken_wav)) as source:
                    frames = source.readframes(source.getnframes())
                if not frames:
                    raise RuntimeError("Text-to-speech returned empty audio")
                spoken_seconds = len(frames) / 96_000
                start = elapsed + 0.7 + voice_duration
                stop = start + spoken_seconds
                subtitles.append(f"{len(subtitles) + 1}\n{stamp(start)} --> {stamp(stop)}\n{chunk}")
                pcm_frames.append(frames)
                voice_duration += spoken_seconds
            if voice_duration + 0.7 > duration - 0.3:
                raise ValueError(f"Scene {index} narration takes {voice_duration:.1f}s for {duration}s")
            with wave.open(str(wav), "wb") as target:
                target.setparams((1, 2, 48_000, 0, "NONE", "not compressed"))
                target.writeframes(bytes(67_200) + b"".join(pcm_frames))
            ffmpeg("-loop", 1, "-framerate", 24, "-i", png, "-i", wav, "-t", duration,
                   "-af", "apad", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                   "-c:a", "aac", "-b:a", "128k", clip)
            clips.append(f"file {clip.name}")
            transcript.append(f"## {title}\n\n{speech}")
            elapsed += duration
        listing = work / "clips.txt"
        listing.write_text("\n".join(clips) + "\n")
        srt = OUTPUT / "order-book-price-prediction.srt"
        srt.write_text("\n\n".join(subtitles) + "\n")
        ffmpeg("-f", "concat", "-safe", 0, "-i", listing, "-i", srt,
               "-map", "0:v", "-map", "0:a", "-map", "1:s", "-t", elapsed,
               "-c", "copy", "-c:s", "mov_text",
               "-disposition:s:0", "default", "-metadata:s:s:0", "language=eng",
               "-movflags", "+faststart", OUTPUT / "order-book-price-prediction.mp4")
        (OUTPUT / "transcript.md").write_text("# Order Book Price Prediction\n\n" +
                                             "\n\n".join(transcript) + "\n")


if __name__ == "__main__":
    render()
