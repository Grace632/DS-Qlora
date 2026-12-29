"""从项目原卷读出候选句。所有偏移均按 utf-8-sig 解码后的字符计数。"""
from hashlib import sha256
import json
import re


def verified_text(raw, sources, hit):
    name = hit["source_file"]
    work = hit["work"]
    meta = sources[work]
    if (not re.fullmatch(r"T\d+_\d+\.txt", name) or not name.startswith(work + "_")
            or meta["title"] != hit["title"] or meta["files"].get(name) != hit["source_sha256"]):
        raise ValueError(f"原卷元数据不匹配 {name}")
    data = (raw / name).read_bytes()
    if sha256(data).hexdigest() != hit["source_sha256"]:
        raise ValueError(f"原卷摘要不匹配 {name}")
    text = data.decode("utf-8-sig")
    a, b = hit["start"], hit["end"]
    if not (0 <= a < b <= len(text) and text[a:b] == hit["text"]
            and hit["id"] == f"{name[:-4]}@{a}"):
        raise ValueError(f"原卷片段不匹配 {hit['id']}")
    return text


def sentences(text, start, end):
    # 首个位置可能在句中。用原卷的边界判定，避免将截断的半句作为引文。
    pos = start
    for match in re.finditer(r"[。！？]", text[start:end]):
        stop = start + match.end()
        a = pos
        pos = stop
        while a < stop and text[a] in " \t\n\r　「」『』“”":
            a += 1
        before = text[:a].rstrip(" \t\r　「」『』“”")
        if before and before[-1] not in "。！？：\n":
            continue
        quote = text[a:stop]
        if (6 <= len(quote) <= 96 and not re.search(r"[「」『』“”#]|No\. |\n\s*\n", quote)
                and len(re.findall(r"[\u3400-\u9fff]", quote)) >= 5):
            yield a, stop


def evidence_spans(text, hit):
    if "anchor" not in hit:
        yield from sentences(text, hit["start"], hit["end"])
        return
    anchor = hit["anchor"]
    a, b = anchor["start"], anchor["end"]
    if not (hit["start"] <= a < b <= hit["end"] and text[a:b] == anchor["quote"]):
        raise ValueError(f"语义引文与原卷不符 {hit['id']}")
    # 允许经审核的连续短语从长句中间开始，仍然限制长度及不完整引号。
    quote = text[a:b]
    if (6 <= len(quote) <= 96 and len(re.findall(r"[一-鿿㐀-䶿]", quote)) >= 5
            and not re.search(r"[「」『』“”#]|No\. |\n\s*\n", quote)):
        yield a, b


def candidates(raw, hits):
    sources = json.loads((raw / "sources.json").read_text("utf-8-sig"))
    options = []
    seen = set()
    for hit in hits:
        text = verified_text(raw, sources, hit)
        for a, b in evidence_spans(text, hit):
            quote = text[a:b]
            # 生活建议不选用含明显恐吓、羞辱或自伤描述的句子。原卷和索引保持完整。
            if quote in seen or re.search(r"地獄|畜生|罪報|割.{0,4}肉|出血|斷命|自殺", quote):
                continue
            seen.add(quote)
            name = hit["source_file"]
            first = text.count("\n", 0, a) + 1
            last = first + quote.count("\n")
            options.append(dict(title=hit["title"], work=hit["work"], chunk_id=hit["id"],
                                source_file=name, volume=int(name[:-4].split("_")[1]),
                                source_sha256=hit["source_sha256"], start=a, end=b, quote=quote,
                                location=f"{name}:L{first}-L{last}"))
    return options
