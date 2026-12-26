"""从全部 CBETA 原卷生成可回读的 RAG 片段。只使用 Python 标准库。

在仓库根目录运行 python3.12 src/prepare_rag.py。正文以原卷为准，旧的
processed/chunks.jsonl 仅用于关联父块和统计缺口，不决定哪些文字可以入库。
start/end 是原卷按 utf-8-sig 解码后的字符区间 [start, end)，行号从 1 起。
"""

import argparse
from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


DATA = Path(__file__).resolve().parents[1] / 'data'
RAW = DATA / 'raw' / 'cbeta'
MAX_CHARS = 260
OVERLAP = 40
# 尽量将闭引号和句末标点留在同一段。长句没有合适边界时才按字符截断。
BREAK = re.compile(r'[。！？；][」』”）]*|\n+')


def windows(text, start):
    """在同一卷内滑动，优先在句末切分，并让下一段从附近的句首开始。"""
    while len(text) - start > MAX_CHARS:
        limit = start + MAX_CHARS
        # 卷尾尽量保留至少 80 个新字符，减少只包含卷名的短尾段。
        target = min(limit, len(text) - 80)
        boundaries = [m.end() for m in BREAK.finditer(text, start, target)]
        end = next((p for p in reversed(boundaries) if p >= start + 160), target)
        yield start, end
        candidates = [p for p in boundaries if 24 <= end - p <= 60]
        start = min(candidates, key=lambda p: abs(end - p - OVERLAP), default=end - OVERLAP)
    yield start, len(text)


def load_parents():
    parents = defaultdict(list)
    with (DATA / 'processed' / 'chunks.jsonl').open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            parents[row['source_file']].append((row['id'], ''.join(row['text'].split())))
    return parents


def locate_parents(text, start, parents):
    """旧块合并过空行。仅在定位时忽略空白，输出始终切自未改写的原卷。"""
    positions = [i for i in range(start, len(text)) if not text[i].isspace()]
    compact = ''.join(text[i] for i in positions)
    spans, gaps = [], []
    cursor = covered = 0
    for parent_id, snippet in parents:
        pos = compact.find(snippet, cursor)
        if pos < 0 or not snippet:
            raise ValueError(f'旧块与原卷不一致：{parent_id}')
        if pos > covered:
            gaps.append((covered, pos))
        stop = pos + len(snippet)
        spans.append((positions[pos], positions[stop - 1] + 1, parent_id))
        cursor = pos + 1  # 相邻父块可能重叠
        covered = max(covered, stop)
    if covered < len(compact):
        gaps.append((covered, len(compact)))
    missing = [{'start': positions[a], 'end': positions[b - 1] + 1,
                'nonspace_chars': b - a} for a, b in gaps]
    return spans, missing, len(compact)


def prepare_volume(path, digest, work, meta, parents, output):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'原卷校验失败：{path.name}，请核对 sources.json')
    text = data.decode('utf-8-sig')
    # 只跳过文件开头的 CBETA 声明，保留后面所有标题、序跋、注释、偈颂及异文。
    first = 0
    for line in text.splitlines(keepends=True):
        if not line.startswith('#'):
            break
        first += len(line)
    if not text[first:].strip():
        raise ValueError(f'原卷正文为空：{path.name}')

    spans, missing, nonspace = locate_parents(text, first, parents)
    newlines = [i for i, c in enumerate(text) if c == '\n']
    pieces = []
    cursor = first
    for a, b in windows(text, first):
        piece = text[a:b]
        if not (a <= cursor < b and piece.strip() and len(piece) <= MAX_CHARS):
            raise ValueError(f'切分异常：{path.name} [{a}, {b})')
        pieces.append(piece[cursor - a:])  # 去掉与前一段重叠的部分，验证整卷还原
        cursor = b
        # 跨旧块时保留所有来源，重叠最多的作为检索去重用的 parent_id。
        matches = [(min(b, end) - max(a, start), pid) for start, end, pid in spans
                   if start < b and end > a]
        parent_ids = [pid for _, pid in matches]
        parent_id = max(matches)[1] if matches else f'{path.stem}-raw-{a}'
        line_start = bisect_left(newlines, a) + 1
        line_end = bisect_left(newlines, b - 1) + 1
        row = dict(id=f'{path.stem}@{a}', parent_id=parent_id, parent_ids=parent_ids,
                   work=work, title=meta['title'], source_file=path.name,
                   source_sha256=digest, url=meta['url'], start=a, end=b,
                   line_start=line_start, line_end=line_end,
                   location=f'{path.name}:L{line_start}-L{line_end}', text=piece)
        output.write(json.dumps(row, ensure_ascii=False) + '\n')

    if ''.join(pieces) != text[first:]:
        raise ValueError(f'片段未能完整还原原卷：{path.name}')
    return dict(source_file=path.name, body_start=first, body_chars=len(text) - first,
                nonspace_chars=nonspace, chunks=len(pieces), parent_blocks=len(parents),
                gaps_in_old_blocks=missing)


def build(out):
    sources = json.loads((RAW / 'sources.json').read_text(encoding='utf-8'))
    expected = {name for meta in sources.values() for name in meta['files']}
    actual = {path.name for path in RAW.glob('*.txt')}
    if not expected or actual != expected:
        raise ValueError(f'原卷与清单不一致，缺少 {sorted(expected-actual)}，'
                         f'未登记 {sorted(actual-expected)}')
    parents = load_parents()
    if set(parents) - expected:
        raise ValueError('旧块引用了清单外的原卷，请核对版本')

    out.mkdir(parents=True, exist_ok=True)
    if (out / 'chunks.jsonl').resolve() == (DATA / 'processed/chunks.jsonl').resolve():
        raise ValueError('输出目录不能覆盖原有 processed/chunks.jsonl')
    # 所有原卷通过校验才替换结果。避免跑到一半留下一个看似可用的残缺库。
    with TemporaryDirectory(dir=out) as tmp:
        chunks = Path(tmp) / 'chunks.jsonl'
        works = {}
        volumes = []
        with chunks.open('w', encoding='utf-8', newline='\n') as output:
            for work, meta in sorted(sources.items()):
                stats = [prepare_volume(RAW / name, digest, work, meta, parents[name], output)
                         for name, digest in sorted(meta['files'].items())]
                volumes.extend(stats)
                n = sum(v['chunks'] for v in stats)
                works[work] = dict(title=meta['title'], volumes=len(stats), chunks=n)
                print(f"{work} {meta['title']}：{len(stats)} 卷，{n} 个片段")
        gaps = [g for v in volumes for g in v['gaps_in_old_blocks']]
        totals = {k: sum(v[k] for v in volumes)
                  for k in ('body_chars', 'nonspace_chars', 'parent_blocks', 'chunks')}
        totals.update(works=len(works), volumes=len(volumes), restored_volumes=len(volumes),
                      old_gaps=len(gaps), recovered_nonspace_chars=sum(g['nonspace_chars'] for g in gaps))
        summary = Path(tmp) / 'coverage.json'
        report = dict(max_chars=MAX_CHARS, target_overlap=OVERLAP, totals=totals,
                      chunks_sha256=sha256(chunks.read_bytes()).hexdigest(),
                      works=works, volumes=volumes)
        summary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        chunks.replace(out / chunks.name)
        summary.replace(out / summary.name)
    print(f"逐字还原通过：{len(works)} 部，{len(volumes)} 卷，{totals['chunks']} 个片段")
    print(f'输出目录：{out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DATA / 'rag', help='默认写入仓库 data/rag')
    build(parser.parse_args().output_dir)
