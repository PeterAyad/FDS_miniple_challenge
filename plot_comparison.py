from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_PNG = Path("bfd_vs_baseline_comparison.png")

# --- 1. Fixed Validation L2 CE (lower is better) ---
BASELINE_VAL_CE = 3.0082
BFD_VAL_CE = 3.0166

# --- 2. Zero-Shot Benchmarks (acc_norm %, higher is better) ---
# Update BASELINE_ZS with the exact 3B numbers from docs/BASELINE.md
TASKS = ["HellaSwag", "PIQA", "ARC-Easy", "ARC-Challenge"]
BASELINE_ZS = [33.00, 62.50, 49.00, 26.50]  # <-- replace with docs/BASELINE.md values
BFD_ZS      = [32.99, 63.17, 48.44, 27.22]  # exact from runs/bfd_3b/eval_zeroshot.json

# --- 3. Plot 2-Panel Presentation Figure ---
plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12.5, 5.2), dpi=300,
    gridspec_kw={"width_ratios": [1, 2.2]}
)

c_base = "#4b5563"  # slate gray
c_bfd  = "#2563eb"  # blue

# Panel A: Fixed Validation L2 CE
bars1 = ax1.bar(["3B Baseline", "BFD (Ours)"], [BASELINE_VAL_CE, BFD_VAL_CE],
                color=[c_base, c_bfd], width=0.52)
ax1.set_ylim(2.90, 3.06)
ax1.set_ylabel("Validation L2 Cross-Entropy (nats) ↓", fontweight="bold")
ax1.set_title("Fixed Validation Loss\n(Lower is Better)", fontweight="bold", pad=10)
ax1.grid(axis="y", linestyle="--", alpha=0.3)

for bar, val in zip(bars1, [BASELINE_VAL_CE, BFD_VAL_CE]):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.003, f"{val:.4f}",
             ha="center", va="bottom", fontweight="bold", fontsize=10.5)

diff_ce = BFD_VAL_CE - BASELINE_VAL_CE
ax1.annotate(f"Δ = {diff_ce:+.4f} nats", xy=(0.5, 0.06), xycoords="axes fraction",
             ha="center", fontsize=10, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", fc="#f3f4f6", ec="#d1d5db"))

# Panel B: Zero-Shot Benchmarks
x = np.arange(len(TASKS))
w = 0.36
b1 = ax2.bar(x - w/2, BASELINE_ZS, width=w, label="3B Baseline", color=c_base)
b2 = ax2.bar(x + w/2, BFD_ZS,      width=w, label="BFD Repacking (Ours)", color=c_bfd)

ax2.set_xticks(x)
ax2.set_xticklabels(TASKS, fontweight="bold")
ax2.set_ylim(0, 75)
ax2.set_ylabel("Zero-Shot Accuracy (acc_norm, %) ↑", fontweight="bold")
ax2.set_title("Zero-Shot Downstream Benchmarks\n(Higher is Better)", fontweight="bold", pad=10)
ax2.grid(axis="y", linestyle="--", alpha=0.3)
ax2.legend(loc="upper right", frameon=True, facecolor="white")

for i, (base_v, bfd_v) in enumerate(zip(BASELINE_ZS, BFD_ZS)):
    ax2.text(x[i] - w/2, base_v + 1.0, f"{base_v:.1f}%", ha="center", va="bottom", fontsize=9, color="#374151")
    ax2.text(x[i] + w/2, bfd_v + 1.0,  f"{bfd_v:.1f}%",  ha="center", va="bottom", fontsize=9, fontweight="bold", color=c_bfd)
    delta = bfd_v - base_v
    delta_color = "#15803d" if delta >= 0 else "#b91c1c"
    ax2.text(x[i], max(base_v, bfd_v) + 5.2, f"{delta:+.2f}%",
             ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=delta_color)

fig.suptitle("MiniPLE 146M (3B Tokens) — Baseline vs. Best-Fit Decreasing (BFD) Repacking",
             fontsize=13.5, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUT_PNG, dpi=300)
print(f"Saved comparison chart to {OUT_PNG.resolve()}")
