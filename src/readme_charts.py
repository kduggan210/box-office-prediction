"""Two simple charts for the top of the README.

    python src/readme_charts.py

Writes docs/images/budget_bands.png and docs/images/model_scores.png.
"""
import pathlib

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

DATA = pathlib.Path("data/processed/movies_adjusted.csv")
OUT = pathlib.Path("docs/images")
OUT.mkdir(parents=True, exist_ok=True)

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES = "#257de0"      # the one data color
NEUTRAL = "#b3b3b3"     # the "guess the average" reference bar

plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans",
    "text.color": TEXT, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT,
    "axes.edgecolor": GRID, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def rounded_hbars(ax, labels, values, colors, height=0.56, radius_px=4):
    """Horizontal bars, square at the baseline and rounded at the data end."""
    ax.set_ylim(len(values) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0)
    ax.figure.tight_layout(rect=(0, 0, 1, 0.9))
    ax.figure.canvas.draw()
    x_per_px = (ax.get_xlim()[1] - ax.get_xlim()[0]) / ax.bbox.width
    y_per_px = abs(ax.get_ylim()[1] - ax.get_ylim()[0]) / ax.bbox.height
    rx = radius_px * x_per_px
    for i, (v, c) in enumerate(zip(values, colors)):
        y0 = i - height / 2
        ax.add_patch(FancyBboxPatch((0, y0), v, height,
                                    boxstyle=f"round,pad=0,rounding_size={rx}",
                                    mutation_aspect=y_per_px / x_per_px,
                                    linewidth=0, facecolor=c))
        ax.add_patch(Rectangle((0, y0), min(v, rx * 2), height, linewidth=0, facecolor=c))


def subtitle(fig, text):
    fig.text(0.02, 0.86, text, ha="left", fontsize=10.5, color=TEXT_2)


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def budget_bands():
    m = pd.read_csv(DATA)
    d = m.dropna(subset=["budget_adj"])
    bands = [0, 20e6, 50e6, 100e6, 200e6, float("inf")]
    labels = ["Under $20M", "$20–50M", "$50–100M", "$100–200M", "$200M+"]
    d = d.assign(band=pd.cut(d["budget_adj"], bands, labels=labels))
    g = d.groupby("band", observed=True)["domestic_gross_adj"].agg(["median", "size"])
    med = (g["median"] / 1e6).tolist()
    ylabels = [f"{b}  (n={n:,})" for b, n in zip(labels, g["size"])]

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.set_xlim(0, max(med) * 1.18)
    style(ax)
    ax.xaxis.set_major_formatter(lambda x, _: f"${x:,.0f}M")
    ax.set_xlabel("Median domestic gross (2025 dollars)")
    fig.suptitle(y=0.97, t="Bigger budgets, bigger grosses", x=0.02, ha="left",
                 fontsize=14, fontweight="bold")
    subtitle(fig, f"{len(d):,} wide releases with a known budget, 2000–2025. "
                  "Budgets and grosses in 2025 dollars.")
    rounded_hbars(ax, ylabels, med, [SERIES] * len(med))
    for i, v in enumerate(med):
        ax.text(v + max(med) * 0.015, i, f"${v:,.0f}M", va="center", color=TEXT)
    fig.savefig(OUT / "budget_bands.png", dpi=150)
    plt.close(fig)


def model_scores():
    # From the Results table in the README (time split, 2022-2025 test films, n = 505).
    rows = [
        ("Always guess the average", 27.1),
        ("Linear regression, budget only", 41.8),
        ("Linear regression, all features", 45.9),
        ("Random forest", 45.1),
        ("XGBoost", 47.1),
    ]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [NEUTRAL] + [SERIES] * (len(rows) - 1)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.set_xlim(0, 60)
    style(ax)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.set_xlabel("Share of films predicted within 2x of their actual domestic gross")
    fig.suptitle(y=0.97, t="The best model lands within 2x for about half of recent films", x=0.02,
                 ha="left", fontsize=14, fontweight="bold")
    subtitle(fig, "Trained on 2000–2019 releases, tested on 505 releases from 2022–2025")
    rounded_hbars(ax, labels, vals, colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.8, i, f"{v:.0f}%", va="center", color=TEXT)
    fig.savefig(OUT / "model_scores.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    budget_bands()
    model_scores()
    print(f"saved {OUT / 'budget_bands.png'} and {OUT / 'model_scores.png'}")
