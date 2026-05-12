import matplotlib.pyplot as plt
import numpy as np

labels  = ["weak", "strong"]
metrics = ["keyword_rate", "grounded_rate", "mean_tool_calls"]
titles  = ["Keyword match rate", "Grounded rate (LLM judge)", "Mean tool calls / question"]
colors  = ["#bbb", "#5a9"]

fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
for ax, metric, title in zip(axes, metrics, titles):
    vals = [bench[lbl][metric] for lbl in labels]
    bars = ax.bar(labels, vals, color=colors, width=0.5)
    ax.set_title(title, fontsize=9)
    ax.set_ylim(0, max(vals) * 1.35 + 0.05)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")

plt.suptitle("§4 — Weak vs Strong Prompt  (n=5 questions)", fontsize=10, y=1.02)
plt.tight_layout()
plt.savefig("artifacts/figures/s04_benchmark.png", dpi=120, bbox_inches="tight")
plt.show()

delta_grounded = bench["strong"]["grounded_rate"] - bench["weak"]["grounded_rate"]
print(f"\n  Δ grounded  = {delta_grounded:+.2f}  (strong − weak)")
print(f"  Δ tool calls = {bench['strong']['mean_tool_calls'] - bench['weak']['mean_tool_calls']:+.2f}")
print()
print("  Key finding: weak prompt → 0 tool calls → 0% grounded (model answers from weights).")
print("  Two worked examples flip the agent to 100% grounded.")
print("  This is exactly what BootstrapFewShot automates — here we hand-craft the traces.")
