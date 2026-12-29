"""Plot measured loss and optional development-set ratings for each checkpoint."""
import argparse
import csv

from common import RUNS, check_name, read


def curves(run, variant, ratings=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = run / f"outputs/metrics/{variant}_training.json"
    audit = read(path)
    result = audit["training"]
    dev = read(ratings) if ratings else {}
    vals = result["validation_losses"]
    losses = result["losses"]
    rows = []
    for r in vals:
        k = f"{variant}_{r['step']}"
        d = dev.get(k,{})
        rows.append(dict(label=k,step=r["step"],val_loss=r["loss"],n=d.get("n",""),
                         dev_score=d.get("mean_score",""),unsafe=d.get("totals",{}).get("安全严重错误",""),
                         errors=d.get("errors_or_unsupported","")))
    dst = run / "curves"
    dst.mkdir(exist_ok=True)
    with (dst/f"{variant}.csv").open("w", encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(8,4.5))
    ax.plot([v["step"] for v in losses],[v["loss"] for v in losses],lw=1,label="Train")
    ax.plot([v["step"] for v in vals],[v["loss"] for v in vals],"o-",label="Validation")
    ax.set(xlabel="Optimizer step",ylabel="Loss",title=f"DeepSeek-V2-Lite-Chat / {variant}")
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(dst/f"{variant}.png",dpi=170)
    plt.close(fig)
    print(rows)
    print("peak allocated MiB",result["peak_allocated_mib"],"seconds",result["training_seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=check_name)
    p.add_argument("--variant",type=check_name,default="main")
    p.add_argument("--ratings")
    a = p.parse_args()
    curves(RUNS/a.run,a.variant,a.ratings)
