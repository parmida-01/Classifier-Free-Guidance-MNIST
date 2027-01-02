"""Draws the two figures of the report from the stored results in final_outputs/.

Run from the main folder of the repository: python report/make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FASHION = ROOT / "final_outputs", ROOT / "final_outputs" / "fashion_mnist"
OUT = Path(__file__).resolve().parent / "figures"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.5,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "pdf.fonttype": 42,
})
MODELS = {"p01": ("0.1", "#257de0", "o"), "p02": ("0.2", "#f47230", "s"), "p05": ("0.5", "#00a383", "^")}
FREE, GUIDED = ("#f47230", "s"), ("#8e44ad", "D")


def figure_samples():
    """Crop the sample grids (10 classes per row) to their first three rows."""
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 1.55))
    for row, (folder, name) in enumerate(((RESULTS, "MNIST"), (FASHION, "Fashion"))):
        grid = plt.imread(folder / "figures" / "sample_grid_w.png")
        for ax, left, w in zip(axes[row], (20, 786, 1552), (0, 1, 3)):
            ax.imshow(grid[170:170 + 191, left:left + 638])
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title(f"$w = {w}$" + (" (no guidance)" if w == 0 else ""), pad=3)
        axes[row, 0].set_ylabel(name)
    fig.subplots_adjust(0.03, 0.01, 0.999, 0.90, wspace=0.03, hspace=0.05)
    fig.savefig(OUT / "samples.pdf", dpi=300)


def figure_results():
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.95))
    for ax, folder, title, real_is in ((axes[0], RESULTS, "(a) MNIST", 9.794), (axes[1], FASHION, "(b) Fashion-MNIST", 8.281)):
        sweep = pd.read_csv(folder / "main_sweep.csv")
        for run, (p, color, marker) in MODELS.items():
            curve = sweep[(sweep["run"] == run) & (sweep["w"] <= 1)].sort_values("w")
            ax.plot(curve["IS"], curve["FID"], color=color, marker=marker, mec="white", mew=0.4, label=p)
        ax.axvline(real_is, color="#666666", ls=":", lw=1)
        ax.set(title=title, xlabel="IS", ylim=(0, None))
    axes[0].set_ylabel("FID")
    axes[0].legend(title=r"$p_\mathrm{uncond}$", title_fontsize=7, loc="upper left")

    free = pd.read_csv(FASHION / "main_sweep.csv").query("run == 'p02'").sort_values("w")
    guided = pd.concat([free[free["w"] == 0], pd.read_csv(FASHION / "classifier_guidance_sweep.csv")]).sort_values("w")
    for curve, (color, marker), label in ((free[free["w"] <= 2], FREE, "classifier-free"), (guided, GUIDED, "classifier")):
        axes[2].plot(curve["IS"], curve["FID"], color=color, marker=marker, mec="white", mew=0.4, label=label)
    axes[2].set(title="(c) Two guidance methods", xlabel="IS", ylim=(0, None))
    axes[2].legend(loc="upper left")

    table = pd.read_csv(FASHION / "second_judge" / "accuracy.csv")
    free = table[table["method"] == "p02"]
    guided = pd.concat([free[free["w"] == 0], table[table["method"] == "classifier_guidance"]])
    attack = table[table["method"] == "attack"]
    for curve, (color, marker) in ((free, FREE), (guided, GUIDED)):
        axes[3].plot(100 * curve["Random forest"], 100 * curve["Guide"], color=color, marker=marker, mec="white", mew=0.4)
    axes[3].plot(100 * attack["Random forest"], 100 * attack["Guide"], "X", color="#191919", ms=6)
    axes[3].annotate("attack", (100 * attack["Random forest"].item(), 100 * attack["Guide"].item()),
                     xytext=(5, -9), textcoords="offset points", fontsize=7)
    axes[3].set(title="(d) Adversarial test", xlabel="random forest, acc. (%)", ylabel="guide, acc. (%)", xlim=(69, 101))
    fig.tight_layout(pad=0.2, w_pad=0.7)
    fig.savefig(OUT / "results.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figure_samples()
    figure_results()
