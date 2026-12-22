"""Clean and down-sample QA candidates into a diverse SFT v2 dataset.

用法:
    python src/clean_qa.py                         # 读 data/qa_candidates/*.json[l]
    python src/clean_qa.py --extra DIR [DIR ...]   # 额外读入其它目录（如未合并分支的数据）

步骤:
 1. 读入并统一字段；按是否有 source_file 区分 scripture / crisis / out_of_scope。
 2. 硬过滤：空值、长度异常、问题重复、引文在 CBETA 原文中找不到、经名与出处不符。
 3. 去模板：删掉 “你描述的是“…”。” 复述前缀，替换 “联系“…”，可参考的是：” 等固定连接语。
 4. 多样性采样：每个种子按“最远点”贪心保留 K 条（同一问法后缀降权），
    同一句经文跨种子再设上限，避免一句经文统治整个主题。
 5. 按种子分组划分 train/validation/test，保证同一种子不会跨集合泄漏。
输出 data/sft/sft_v2_*.json，并在 dataset_info.json 中登记 buddha_qa_v2_*（不覆盖原有条目）。
"""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CBETA = ROOT / 'data/raw/cbeta'
AUTHORSHIP = 'AI-generated candidate; quotes verified against CBETA by script; cleaned & down-sampled by clean_qa.py; not expert-reviewed.'

PUNCT = r'[\s　，。、；：！？「」『』“”"\'（）()《》〈〉,.;:!?…—\-]'
def norm(s):
    return re.sub(PUNCT, '', s or '')

T2S = str.maketrans('論習觀禪華經說賢薩無義蓮訶譯', '论习观禅华经说贤萨无义莲诃译')
def same_title(cited, title):
    a, b = norm(cited).translate(T2S), norm(title).translate(T2S)
    return a in b or b in a

def h(s):
    return int(hashlib.md5(s.encode('utf-8')).hexdigest(), 16)

def bigrams(s):
    s = norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))

# ---------- 1. load ----------
def load_file(p):
    text = p.read_text('utf-8-sig')
    if p.suffix == '.jsonl':
        return [json.loads(l) for l in text.splitlines() if l.strip()]
    return json.loads(text)

def kind_of(r):
    if r.get('source_file'):
        return 'scripture'
    return 'crisis' if '危机' in (r.get('topic') or '') else 'out_of_scope'

# ---------- 3. de-template ----------
LINKERS = ['放到你的情况里看，', '对照你说的情形，', '回到你的处境，', '借来看你的情况，', '']
def detemplate(ans, key):
    a = re.sub(r'^你描述的是“[^”]*”。\s*', '', ans)
    a = re.sub(r'联系“[^”]*”，可参考的是：', LINKERS[h(key) % len(LINKERS)], a)
    a = a.replace('”。。', '”。').replace('。”。', '。”')
    return a.strip()

def question_suffix(q):
    parts = [x for x in re.split(r'[。！？?]', q) if x.strip()]
    return parts[-1].strip() if len(parts) > 1 else ''

# ---------- 4. diversity selection ----------
def farthest_point(items, k):
    """Greedy max-min diversity on question+answer bigrams; repeated question suffix counts as closer."""
    if len(items) <= k:
        return list(items)
    items = sorted(items, key=lambda r: h(r['sample_id']))
    feats = [bigrams(r['question']) | bigrams(r['answer']) for r in items]
    sufs = [question_suffix(r['question']) for r in items]
    chosen = [0]
    while len(chosen) < k:
        best, best_d = None, -1
        for i in range(len(items)):
            if i in chosen:
                continue
            d = min((1 - jaccard(feats[i], feats[j])) * (0.5 if sufs[i] and sufs[i] == sufs[j] else 1.0)
                    for j in chosen)
            if d > best_d:
                best, best_d = i, d
        chosen.append(best)
    return [items[i] for i in chosen]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extra', nargs='*', default=[], help='额外候选数据目录')
    ap.add_argument('--per-seed', type=int, default=6, help='经文类每个种子保留条数')
    ap.add_argument('--per-seed-safety', type=int, default=10, help='危机/超范围类每个种子保留条数')
    ap.add_argument('--per-quote', type=int, default=15, help='同一句经文跨种子最多保留条数')
    args = ap.parse_args()

    sources = json.loads((CBETA / 'sources.json').read_text('utf-8'))
    title_of = {f: (w, m['title']) for w, m in sources.items() for f in m['files']}
    seed_quote = {}
    seed_csv = ROOT / 'data/seeds/seed_candidates_75_audit_v4.csv'
    if seed_csv.exists():
        import csv
        seed_quote = {r['seed_id']: r['quote'] for r in csv.DictReader(seed_csv.open(encoding='utf-8-sig'))}

    files = sorted((ROOT / 'data/qa_candidates').glob('*.json*'))
    for d in args.extra:
        files += sorted(Path(d).glob('*.json*'))
    raw = []
    for p in files:
        for r in load_file(p):
            r['_file'] = p.name
            raw.append(r)
    log = Counter(loaded=len(raw))
    drops = defaultdict(list)

    text_cache = {}
    def src_text(f):
        if f not in text_cache:
            p = CBETA / f
            text_cache[f] = norm(p.read_text('utf-8-sig')) if p.exists() else None
        return text_cache[f]

    # ---------- 2. hard filters ----------
    kept, seen_q = [], set()
    for r in raw:
        q, a = (r.get('question') or '').strip(), (r.get('answer') or '').strip()
        k = kind_of(r)
        reason = None
        if not q or not a or not r.get('seed_id'):
            reason = 'empty_field'
        elif not (8 <= len(q) <= 200) or not (40 <= len(a) <= 450):
            reason = 'length'
        elif norm(q) in seen_q:
            reason = 'dup_question'
        elif k == 'scripture':
            f = r['source_file']
            t = src_text(f)
            if t is None:
                reason = 'source_missing'
            else:
                spans = [s for s in re.findall(r'[“「]([^”」]{6,})[”」]', a)
                         if norm(s) and norm(s) not in norm(q)]
                titles = set(re.findall(r'《([^》]+)》', a))
                if spans and titles and not any(norm(s) in t for s in spans):
                    reason = 'quote_not_in_source'
                elif titles and f in title_of and not any(same_title(x, title_of[f][1]) for x in titles):
                    reason = 'title_mismatch'
        elif k == 'crisis' and not re.search(r'急救|急诊|热线|专业|可信|可靠的人|救援|紧急|报警|调度|求助', a):
            reason = 'crisis_no_referral'
        if reason:
            drops[reason].append(r.get('sample_id'))
            continue
        seen_q.add(norm(q))
        r['question'], r['answer'], r['kind'] = q, detemplate(a, r['sample_id']), k
        m = re.search(r'原文参考：.*?[“「]([^”」]+)[”」]', a)
        r['quote'] = seed_quote.get(r['seed_id']) or (m.group(1) if m else None)
        kept.append(r)
    log['after_filter'] = len(kept)

    # ---------- 4. per-seed then per-quote ----------
    by_seed = defaultdict(list)
    for r in kept:
        by_seed[r['seed_id']].append(r)
    sel = []
    for sid, rows in by_seed.items():
        k = args.per_seed if rows[0]['kind'] == 'scripture' else args.per_seed_safety
        sel += farthest_point(rows, k)
    log['after_per_seed'] = len(sel)

    by_quote = defaultdict(list)
    for r in sel:
        key = (r.get('source_file'), norm(r['quote'])[:20]) if r['kind'] == 'scripture' and r.get('quote') else ('_', r['sample_id'])
        by_quote[key].append(r)
    final = []
    for key, rows in by_quote.items():
        if len(rows) <= args.per_quote:
            final += rows
            continue
        # round-robin across seeds so every seed sharing this quote keeps something
        seeds = defaultdict(list)
        for r in rows:
            seeds[r['seed_id']].append(r)
        queues = [seeds[s] for s in sorted(seeds)]
        picked = []
        while len(picked) < args.per_quote:
            for qd in queues:
                if qd and len(picked) < args.per_quote:
                    picked.append(qd.pop(0))
        final += picked
        drops['quote_cap'] += [r['sample_id'] for r in rows if r not in picked]
    log['final'] = len(final)

    # ---------- 5. group split by seed ----------
    seed_list = sorted({(r['kind'], r['topic'], r['seed_id']) for r in final}, key=lambda x: (x[0], x[1], h(x[2])))
    split_of = {}
    for i, (_, _, sid) in enumerate(seed_list):
        split_of[sid] = 'validation' if i % 10 == 3 else 'test' if i % 10 == 7 else 'train'

    out = ROOT / 'data/sft'
    splits = defaultdict(list)
    for r in sorted(final, key=lambda r: r['sample_id']):
        f = r.get('source_file')
        work, title = title_of.get(f, (None, None)) if f else (None, None)
        splits[split_of[r['seed_id']]].append({
            'id': r['sample_id'], 'seed_id': r['seed_id'], 'topic': r['topic'], 'kind': r['kind'],
            'work': work, 'title': title, 'source_file': f, 'paragraph': r.get('paragraph'),
            'quote': r.get('quote'), 'origin_file': r['_file'], 'authorship': AUTHORSHIP,
            'messages': [{'role': 'user', 'content': r['question']},
                         {'role': 'assistant', 'content': r['answer']}]})
    info_p = out / 'dataset_info.json'
    info = json.loads(info_p.read_text('utf-8')) if info_p.exists() else {}
    tags = {'role_tag': 'role', 'content_tag': 'content', 'user_tag': 'user', 'assistant_tag': 'assistant', 'system_tag': 'system'}
    for name in ('train', 'validation', 'test'):
        (out / f'sft_v2_{name}.json').write_text(json.dumps(splits[name], ensure_ascii=False, indent=2) + '\n', 'utf-8')
        info[f'buddha_qa_v2_{name}'] = {'file_name': f'sft_v2_{name}.json', 'formatting': 'sharegpt',
                                        'columns': {'messages': 'messages'}, 'tags': tags}
    info_p.write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', 'utf-8')

    # ---------- report ----------
    rep = {'pipeline': dict(log), 'dropped': {k: len(v) for k, v in drops.items()},
           'drop_examples': {k: v[:5] for k, v in drops.items()},
           'splits': {k: len(v) for k, v in splits.items()},
           'by_kind': dict(Counter(r['kind'] for r in final)),
           'by_topic': dict(Counter(r['topic'] for r in final)),
           'seeds': len({r['seed_id'] for r in final}),
           'distinct_quotes': len({k for k in by_quote if k[0] != '_'}),
           'answer_prefix_top5': Counter(r['answer'][:6] for r in final).most_common(5),
           'question_suffix_top5': Counter(question_suffix(r['question']) for r in final).most_common(5)}
    (out / 'sft_v2_report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    print(json.dumps(rep, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
