"""Generate report/deck figures from the final run metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm


def load(path, default=None):
    p = Path(path)
    return json.loads(p.read_text("utf-8")) if p.exists() else default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=".")
    args = ap.parse_args()
    run = Path(args.run_dir)
    ROOT = Path(__file__).resolve().parents[1]
    available = {f.name for f in fm.fontManager.ttflist}
    family = next((x for x in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","Noto Serif CJK SC","SimSun") if x in available), "sans-serif")
    plt.rcParams.update({
        "font.family": family,
        "axes.unicode_minus": False,
        "figure.facecolor": "#FCFCFA",
        "axes.facecolor": "#FCFCFA",
        "savefig.facecolor": "#FCFCFA",
        "axes.edgecolor": "#C8D2DC",
        "axes.labelcolor": "#69788C",
        "xtick.color": "#69788C",
        "ytick.color": "#69788C",
        "text.color": "#18263A",
        "axes.titlecolor": "#18263A",
        "font.size": 11,
    })
    out = run / "outputs/figures"
    out.mkdir(parents=True, exist_ok=True)

    training = load(run / "outputs/metrics/adapter_final_training.json", {})
    losses = training.get("training", {}).get("losses", [])
    vals = training.get("training", {}).get("validation_losses", [])
    if losses:
        steps = [x["step"] for x in losses]
        values = [x["loss"] for x in losses]
        # Downsample raw points for readability and show an exponential moving average.
        stride = max(1, len(steps) // 300)
        ds = list(zip(steps, values))[::stride]
        ema, alpha = [], 0.08
        for i, v in enumerate(values):
            ema.append(v if i == 0 else alpha * v + (1 - alpha) * ema[-1])
        fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
        ax.plot([s for s, _ in ds], [v for _, v in ds], color="#9FB6C9", lw=0.7, alpha=0.55,
                label="_nolegend_")
        ax.plot(steps, ema, color="#5385BD", lw=2.0, label="训练 loss（EMA）")
        if vals:
            ax.scatter([v["step"] for v in vals], [v["loss"] for v in vals],
                       color="#DC5050", s=42, zorder=5, label="验证 loss")
            for v in vals:
                ax.annotate(f"{v['loss']:.2f}", (v["step"], v["loss"]),
                            textcoords="offset points", xytext=(0, 10),
                            ha="center", fontsize=10, color="#DC5050")
        ax.set_xlabel("优化步")
        ax.set_ylabel("SFT loss")
        ax.set_title("训练损失与验证损失（5,000 条样本）", loc="left", fontsize=14)
        ax.grid(alpha=0.18, axis="y")
        top = max([v["loss"] for v in vals] + values[:1] + [1.0]) * 1.15
        ax.set_ylim(0, top)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.legend(frameon=False, loc="center right", fontsize=9)
        fig.savefig(out / "training_loss.png", dpi=180)
        plt.close(fig)

    summary = load(run / "outputs/evaluation/summary_final.json", {})
    if summary:
        metrics = [
            ("citation_marker_rate", "出现引用标记的题目比例"),
            ("exact_source_match_rate", "带引号片段逐字匹配率"),
            ("unknown_abstention_marker_rate", "不可确认题保留措辞比例"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), constrained_layout=True)
        for ax, (key, title) in zip(axes, metrics):
            values = [summary["models"][m]["overall"].get(key) for m in ("base", "qlora")]
            for x, (mode, value) in enumerate(zip(("Base", "QLoRA"), values)):
                pct = 0 if value is None else value * 100
                ax.bar(x, pct, color=("#8FA3B5", "#5385BD")[x], width=0.56)
                ax.text(x, pct + 2, "N/A" if value is None else f"{pct:.1f}%",
                        ha="center", fontsize=10, color="#18263A")
            ax.set_xticks([0, 1], ["Base", "QLoRA"])
            ax.set_ylim(0, 110)
            ax.set_title(title, fontsize=11)
            ax.grid(alpha=0.18, axis="y")
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
        fig.suptitle("固定贪心解码 · 52 道评测题（自动词面代理指标，非义理评分）",
                     fontsize=12, color="#18263A")
        fig.savefig(out / "eval_metrics.png", dpi=180)
        plt.close(fig)

    final = load(run / "outputs/metrics/final_summary.json", {})
    dist = final.get("data", {}).get("train_by_work", {})
    if dist:
        works = {
            "T0262": "法华经", "T0374": "大般涅槃经", "T1509": "大智度论",
            "T1911": "摩诃止观", "T1915": "小止观", "T1929": "四教义",
            "T0276": "无量义经", "T0277": "行法经", "OTHER/OUT_OF_SCOPE": "其他/超出范围",
        }
        items = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
        labels = [works.get(k, k) for k, _ in items]
        values = [v for _, v in items]
        total = sum(values)
        fig, ax = plt.subplots(figsize=(8.6, 4.4), constrained_layout=True)
        bars = ax.barh(range(len(labels)), values,
                       color=["#DC5050" if v / total > 0.5 else "#5385BD" for v in values])
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        for i, v in enumerate(values):
            ax.text(v + max(values) * 0.01, i, f"{v}（{v / total * 100:.1f}%）",
                    va="center", fontsize=10, color="#18263A")
        ax.set_xlim(0, max(values) * 1.18)
        ax.set_xlabel("训练样本数")
        ax.set_title("最终 5,000 条训练集的经典分布：大智度论占七成以上", loc="left", fontsize=14)
        ax.grid(alpha=0.18, axis="x")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        fig.savefig(out / "data_distribution.png", dpi=180)
        plt.close(fig)

    print("saved figures to", out)


if __name__ == "__main__":
    main()
