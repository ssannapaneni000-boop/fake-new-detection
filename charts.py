"""Matplotlib charts (transparent background, readable in light & dark mode)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREEN, RED, GREY, BLUE = "#2ea043", "#e53935", "#8a8f98", "#3b82f6"
plt.rcParams["savefig.transparent"] = True
plt.rcParams["font.size"] = 10


def _clean(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=GREY, length=0)
    ax.xaxis.label.set_color(GREY)
    ax.yaxis.label.set_color(GREY)
    ax.patch.set_alpha(0)


def prob_bar(p_real):
    """Single stacked bar: Real vs Fake probability."""
    fig, ax = plt.subplots(figsize=(7, 1.1))
    ax.barh([0], [p_real], color=GREEN, height=0.6)
    ax.barh([0], [1 - p_real], left=[p_real], color=RED, height=0.6)
    ax.set_xlim(0, 1); ax.set_yticks([])
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    if p_real > 0.1:
        ax.text(p_real / 2, 0, f"Real {p_real:.0%}", ha="center", va="center",
                color="white", fontweight="bold")
    if 1 - p_real > 0.1:
        ax.text(p_real + (1 - p_real) / 2, 0, f"Fake {1 - p_real:.0%}", ha="center",
                va="center", color="white", fontweight="bold")
    _clean(ax); fig.patch.set_alpha(0); fig.tight_layout()
    return fig


def word_bars(real_w, fake_w, k=6):
    """Words pushing towards REAL (green) or FAKE (red)."""
    items = list(real_w[:k]) + list(fake_w[:k])
    if not items:
        return None
    items.sort(key=lambda x: x[1])
    words = [i[0] for i in items]; vals = [i[1] for i in items]
    fig, ax = plt.subplots(figsize=(7, max(2.0, 0.34 * len(items))))
    ax.barh(words, vals, color=[RED if v < 0 else GREEN for v in vals], height=0.65)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("← pushes to FAKE        pushes to REAL →")
    _clean(ax); fig.patch.set_alpha(0); fig.tight_layout()
    return fig


def model_bars(per_model):
    """P(real) predicted by each model."""
    names = list(per_model); vals = [float(v[0]) for v in per_model.values()]
    fig, ax = plt.subplots(figsize=(7, max(1.6, 0.6 * len(names))))
    ax.barh(names, vals, color=[GREEN if v >= .5 else RED for v in vals], height=0.55)
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_xlim(0, 1); ax.set_xlabel("P(real)")
    for i, v in enumerate(vals):
        ax.text(min(v + 0.02, 0.9), i, f"{v:.0%}", va="center", color=GREY)
    _clean(ax); fig.patch.set_alpha(0); fig.tight_layout()
    return fig


def sentiment_bars(s):
    labels = ["Negative", "Neutral", "Positive"]
    vals = [s["neg"], s["neu"], s["pos"]]
    fig, ax = plt.subplots(figsize=(5, 2.2))
    ax.bar(labels, vals, color=[RED, GREY, GREEN], width=0.55)
    ax.set_ylim(0, 1)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.0%}", ha="center", color=GREY)
    _clean(ax); fig.patch.set_alpha(0); fig.tight_layout()
    return fig


def robustness_bars(names, probs):
    fig, ax = plt.subplots(figsize=(7, max(2.2, 0.45 * len(names))))
    ax.barh(names[::-1], probs[::-1], color=[GREEN if p >= .5 else RED for p in probs[::-1]], height=0.6)
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    ax.set_xlim(0, 1); ax.set_xlabel("P(real)")
    _clean(ax); fig.patch.set_alpha(0); fig.tight_layout()
    return fig


def f1_bars(names, f1s):
    fig, ax = plt.subplots(figsize=(7, max(1.6, 0.55 * len(names))))
    ax.barh(names[::-1], f1s[::-1], color=BLUE, height=0.55)
    lo = max(0.0, min(f1s) - 0.05)
    ax.set_xlim(lo, 1.0); ax.set_xlabel("F1 score")
    for i, v in enumerate(f1s[::-1]):
        ax.text(v - 0.003, i, f"{v:.3f}", va="center", ha="right", color="white", fontweight="bold")
    _clean(ax); fig.patch.set_alpha(0); fig.tight_layout()
    return fig


def confusion(cm):
    fig, ax = plt.subplots(figsize=(3.4, 3))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Fake", "Real"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Fake", "Real"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    mx = max(max(r) for r in cm)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center",
                    color="white" if cm[i][j] > mx / 2 else "black")
    _clean(ax); fig.patch.set_alpha(0); fig.tight_layout()
    return fig
