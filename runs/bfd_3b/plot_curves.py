import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# --- Configuration ---
METRICS_PATH = Path("metrics.jsonl")  # Update if inside runs/bfd_3b/metrics.jsonl
OUT_PNG = Path("bfd_loss_curves.png")
BASELINE_VAL_CE = 3.0082
BFD_FINAL_VAL_CE = 3.0166

# --- 1. Load metrics.jsonl & trim accidental Step 1 restart ---
train_tokens, train_loss = [], []
val_tokens, val_loss = [], []

last_step = -1
with METRICS_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        step = row.get("step", row.get("iter"))
        if step is None:
            continue

        # Stop if step resets backwards (filters out the accidental Step 1 restart)
        if step < last_step:
            break
        last_step = step

        # Tokens in Billions (fallback to step * 163,840 if tokens key is absent)
        tok = row.get("tokens", row.get("tokens_seen", step * 163_840))
        tok_b = tok / 1e9

        # Training loss
        t_loss = row.get("loss", row.get("train_loss"))
        if t_loss is not None and np.isfinite(t_loss):
            train_tokens.append(tok_b)
            train_loss.append(float(t_loss))

        # Validation L2 loss
        v_loss = (
            row.get("val_loss")
            or row.get("validation_loss")
            or row.get("val_l2_loss")
            or row.get("eval_loss")
        )
        if v_loss is not None and np.isfinite(v_loss):
            val_tokens.append(tok_b)
            val_loss.append(float(v_loss))

if not train_tokens and not val_tokens:
    raise RuntimeError(
        "No loss entries found. Print the first 3 lines of metrics.jsonl to check key names."
    )

# Smooth training loss with a rolling window for cleaner slides
def moving_average(values, window=25):
    if len(values) < window:
        return np.array(values)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")

# --- 2. Plot ---
plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(10, 5.4), dpi=300)

# Raw + smoothed training loss
if train_tokens:
    ax.plot(train_tokens, train_loss, color="#93c5fd", alpha=0.35, lw=0.8, label="Train Loss (raw)")
    w = min(25, max(1, len(train_loss) // 20))
    smooth_y = moving_average(train_loss, window=w)
    smooth_x = train_tokens[w - 1:]
    ax.plot(smooth_x, smooth_y, color="#2563eb", lw=2.0, label=f"Train Loss ({w}-pt avg)")

# Validation L2 loss
if val_tokens:
    ax.plot(
        val_tokens, val_loss,
        color="#dc2626", lw=2.3, marker="o", markersize=3.0,
        label=f"Val L2 CE — BFD (final: {BFD_FINAL_VAL_CE:.4f})"
    )

# 3B Baseline reference line
ax.axhline(
    BASELINE_VAL_CE, color="#111827", linestyle="--", lw=1.4,
    label=f"3B Baseline Val L2 CE ({BASELINE_VAL_CE:.4f})"
)

# WSD stage milestones
ax.axvline(1.50, color="#6b7280", linestyle=":", lw=1.2)
ax.text(1.52, ax.get_ylim()[1] - 0.05, "L3 QA Mix Starts\n(1.5B tok)", fontsize=9, color="#374151", va="top")

ax.axvline(2.10, color="#6b7280", linestyle=":", lw=1.2)
ax.text(2.12, ax.get_ylim()[1] - 0.05, "WSD Cooldown +\nFull Softmax (2.1B)", fontsize=9, color="#374151", va="top")

# Focus y-axis on the informative range (skip initial Step 1 spike)
ax.set_xlim(0, 3.05)
ax.set_ylim(2.55, 4.20)
ax.set_xlabel("Training Tokens (Billions)", fontweight="bold")
ax.set_ylabel("Cross-Entropy Loss (nats)", fontweight="bold")
ax.set_title("MiniPLE 146M (3B Tokens) — BFD Repacking Training & Validation L2 Loss", fontweight="bold", pad=12)
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300)
print(f"Saved presentation plot to {OUT_PNG.resolve()}")