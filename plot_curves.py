import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

METRICS_PATH = Path("runs/bfd_3b/metrics.jsonl")
OUT_PNG = Path("bfd_loss_curves.png")
BASELINE_VAL_CE = 3.0082
BFD_FINAL_VAL_CE = 3.0166

# Group entries into runs (a new run starts on event=="start" with resume==None)
runs = []
current_run = []
with METRICS_PATH.open("r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("event") == "start" and not row.get("resume"):
            if current_run:
                runs.append(current_run)
            current_run = []
        current_run.append(row)
if current_run:
    runs.append(current_run)

# Pick the longest run (the full 18,310-step training run)
best_run = max(runs, key=len)

train_tokens, train_loss = [], []
val_tokens, val_loss = [], []

for row in best_run:
    event = row.get("event", "")
    step = row.get("step")
    if step is None:
        continue
    tok_b = row.get("tokens", step * 163_840) / 1e9

    if event == "train":
        t_loss = row.get("loss")
        if t_loss is not None and np.isfinite(t_loss):
            train_tokens.append(tok_b)
            train_loss.append(float(t_loss))
    elif event in ("eval", "val", "validation"):
        v_loss = row.get("val_loss", row.get("eval_loss", row.get("loss")))
        if v_loss is not None and np.isfinite(v_loss):
            val_tokens.append(tok_b)
            val_loss.append(float(v_loss))

print(f"Loaded {len(train_tokens)} train points and {len(val_tokens)} val points from longest run.")

def moving_average(values, window=25):
    if len(values) < window:
        return np.array(values)
    return np.convolve(values, np.ones(window) / window, mode="valid")

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(10, 5.4), dpi=300)

if train_tokens:
    ax.plot(train_tokens, train_loss, color="#93c5fd", alpha=0.35, lw=0.8, label="Train Loss (raw)")
    w = min(25, max(1, len(train_loss) // 20))
    ax.plot(train_tokens[w - 1:], moving_average(train_loss, window=w), color="#2563eb", lw=2.0, label=f"Train Loss ({w}-pt avg)")

if val_tokens:
    ax.plot(
        val_tokens, val_loss,
        color="#dc2626", lw=2.3, marker="o", markersize=3.0,
        label=f"Val L2 CE — BFD (final: {BFD_FINAL_VAL_CE:.4f})"
    )

ax.axhline(
    BASELINE_VAL_CE, color="#111827", linestyle="--", lw=1.4,
    label=f"3B Baseline Val L2 CE ({BASELINE_VAL_CE:.4f})"
)

ax.axvline(1.50, color="#6b7280", linestyle=":", lw=1.2)
ax.text(1.52, 4.15, "L3 QA Mix Starts\n(1.5B tok)", fontsize=9, color="#374151", va="top")

ax.axvline(2.10, color="#6b7280", linestyle=":", lw=1.2)
ax.text(2.12, 4.15, "WSD Cooldown +\nFull Softmax (2.1B)", fontsize=9, color="#374151", va="top")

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
