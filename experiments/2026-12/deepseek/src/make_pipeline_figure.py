# -*- coding: utf-8 -*-
"""Draw the system pipeline for the final report."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
available = {f.name for f in fm.fontManager.ttflist}
family = next((x for x in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","Noto Serif CJK SC","SimSun") if x in available), "sans-serif")
plt.rcParams["font.family"] = family
plt.rcParams["axes.unicode_minus"] = False

items = [
    ("CBETA 八部原典", "172 卷 · SHA256"),
    ("清洗与分块", "3,909 块"),
    ("SFT 数据", "5,000 / 63 / 64"),
    ("QLoRA 训练", "4-bit NF4 + LoRA"),
    ("Adapter 推理", "Base / QLoRA 切换"),
    ("配对评测", "NLL + 52 / 30 题"),
]

fig, ax = plt.subplots(figsize=(12.2, 2.5), constrained_layout=True)
ax.set_xlim(0, 12.2)
ax.set_ylim(0, 2.5)
ax.axis("off")
fig.patch.set_facecolor("#FCFCFA")
ax.set_facecolor("#FCFCFA")
width, height, gap, x0, y0 = 1.66, 0.78, 0.32, 0.16, 0.83
for i, (label, caption) in enumerate(items):
    x = x0 + i * (width + gap)
    box = FancyBboxPatch((x, y0), width, height, boxstyle="round,pad=0.015,rounding_size=0.10",
                         linewidth=1.0, edgecolor="#C8D2DC", facecolor="#F3F6FA")
    ax.add_patch(box)
    ax.text(x + width / 2, y0 + 0.47, label, ha="center", va="center",
            fontsize=11, color="#18263A", weight="bold")
    ax.text(x + width / 2, y0 + 0.16, caption, ha="center", va="center",
            fontsize=8.2, color="#96A0AA")
    if i < len(items) - 1:
        arrow = FancyArrowPatch((x + width + 0.02, y0 + height / 2),
                                (x + width + gap - 0.02, y0 + height / 2),
                                arrowstyle="->", mutation_scale=12,
                                linewidth=1.4, color="#5385BD")
        ax.add_patch(arrow)

ax.text(0.16, 2.15, "同一个 4-bit 基座 + 可切换 Adapter：Base 与 QLoRA 只差一个开关",
        fontsize=10.5, color="#69788C")
out = ROOT / "outputs/figures/pipeline.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=180)
plt.close(fig)
print("saved", out)
