"""按卷核对显式原文，缺少逐字证据时隐藏整段模型输出。"""
from functools import lru_cache
import json
from pathlib import Path
import re
from summarize_final import TITLES, normalize

ROOT = Path(__file__).resolve().parents[1]
EXPLICIT = re.compile(r"《([^》\n]{1,30})》\s*(?:原文|經文|经文)\s*[：:]\s*([^\n]*)")
NAMES = {title: work for work, aliases in TITLES.items() for title in aliases}
FALLBACK = "未能在所标经典中逐字核实引文，已隐藏本次回答。请查阅原卷，或换个问法。"


@lru_cache(maxsize=8)
def volumes(work):
    """保留卷的边界，不允许跨文件拼接成一句。"""
    files = sorted((ROOT / "data/raw/cbeta").glob(f"{work}_*.txt"))
    if not files:
        raise FileNotFoundError(f"缺少原卷 {work}")
    return [(p.name, normalize("\n".join(
        line for line in p.read_text("utf-8-sig").splitlines() if not line.startswith("#")
    ))) for p in files]


def inspect_answer(answer):
    """只认完整书名或别名。忽略空白与成对外引号，保留繁简和标点差别。"""
    records = []
    for m in EXPLICIT.finditer(answer):
        title = m[1].strip()
        work = NAMES.get(title)
        quote = normalize(m[2])
        if len(quote) >= 2 and (quote[0], quote[-1]) in [('「','」'),('“','”'),('『','』'),('"','"')]:
            quote = quote[1:-1]
        hits = []
        if work and len(re.findall(r'[\u3400-\u9fff]', quote)) >= 4:
            hits = [name for name, text in volumes(work) if quote in text]
        records.append({"title": title, "quote": quote, "files": hits})
    return records


def display_answer(answer):
    checks = inspect_answer(answer)
    if any(not item["files"] for item in checks):
        return FALLBACK
    if not checks:
        return answer + "\n〔未检测到可核验的显式原文，回答内容未经核实。〕"
    names = sorted({name for item in checks for name in item["files"]})
    return answer + "\n〔逐字定位到 " + "、".join(names) + "，含义和相关性仍需复核。〕"


def replay():
    """离线重放已保存的答案，只写新文件，不改变主评测结果。"""
    folder = ROOT / "outputs/evaluation"
    output = {}
    for file in ("base_vs_final", "official30_base_vs_final", "official30_system_base_vs_final"):
        rows = json.loads((folder / (file + ".json")).read_text("utf-8"))["results"]
        for mode in ("base", "qlora"):
            details = {}
            for row in rows:
                ans = row["models"][mode]["answer"]
                checks = inspect_answer(ans)
                if checks:
                    details[row["id"]] = {"checks": checks, "hidden": display_answer(ans) == FALLBACK}
            result = {"questions": len(rows), "detected_answers": len(details),
                      "citations": sum(len(x["checks"]) for x in details.values()),
                      "hidden_answers": sum(x["hidden"] for x in details.values())}
            print(file, mode, result)
            output[file + "/" + mode] = {**result, "details": details}
    (folder / "guard_replay.json").write_text(json.dumps(output, indent=2, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    replay()

