import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

n = len(results)
keyword_rate  = sum(r["keyword"] for r in results) / n
grounded_rate = sum(r["verdict"] == "GROUNDED" for r in results) / n
mean_calls    = sum(r["tool_calls"] for r in results) / n

print(f"  keyword_rate  = {keyword_rate:.2f}  ({int(keyword_rate*n)}/{n})")
print(f"  grounded_rate = {grounded_rate:.2f}  ({int(grounded_rate*n)}/{n})")
print(f"  mean_tool_calls = {mean_calls:.1f}")

# Trajectory bar chart — tool calls per question
fig, ax = plt.subplots(figsize=(7, 3))
qs   = [f"Q{r['q']}" for r in results]
cols = ["#5a9" if r["verdict"] == "GROUNDED" else "#c66" for r in results]
bars = ax.bar(qs, [r["tool_calls"] for r in results], color=cols, width=0.5)
ax.set_ylabel("Tool calls")
ax.set_title("§3 — Tool calls per question  (green = GROUNDED)")
ax.set_ylim(0, max(r["tool_calls"] for r in results) + 1)
for bar, r in zip(bars, results):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            "✓" if r["keyword"] else "✗", ha="center", fontsize=10)
patches = [mpatches.Patch(color="#5a9", label="GROUNDED"),
           mpatches.Patch(color="#c66", label="CONFABULATE/ABSTAIN")]
ax.legend(handles=patches, fontsize=8)
plt.tight_layout()
Path("artifacts/figures").mkdir(parents=True, exist_ok=True)
plt.savefig("artifacts/figures/s03_tool_calls.png", dpi=120)
plt.show()
print("Figure saved → artifacts/figures/s03_tool_calls.png")
