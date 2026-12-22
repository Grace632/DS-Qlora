"""Read the frozen experiment data and flag quoted terms needing review, without changing training inputs."""
import csv
import ctypes
import json
from collections import Counter
from pathlib import Path
import re
import sys
import unicodedata

folder = Path(__file__).resolve().parent
root = folder.parent
data = root / 'comparison' / 'data'
sys.dont_write_bytecode = True
sys.path.insert(0, str(root/'deepseek'/'src'))
from citation_guard import inspect_answer

def read(relative):
    return json.loads((data/relative).read_text('utf-8-sig'))

def norm(s):
    s = unicodedata.normalize('NFKC', s)
    b = ctypes.create_unicode_buffer(2*len(s)+4)
    if not ctypes.windll.kernel32.LCMapStringEx('zh-CN', 0x02000000, s, -1, b, len(b), None, None, 0):
        raise ctypes.WinError()
    return ''.join(c for c in b.value if c.isalnum())

train = read('sft/sft_5k_train.json')
expanded = [x for x in train if x['id'].startswith('AI5K-')]
official = read('evaluation/official_30_questions.json')
review = []
checked = 0
for x in expanded:
    question, answer = (m['content'] for m in x['messages'])
    match = re.match('^原文中的“([^”]+)”', question)
    if not match:
        continue
    checked += 1
    term = norm(match[1])
    if term in norm(x['quote']):
        continue
    context = x.get('context','')
    fn = x['source_file']
    source = (data/'raw'/'cbeta'/fn).read_text('utf-8-sig').splitlines()
    hits = [str(i) for i,line in enumerate(source,1) if term in norm(line)]
    in_context = term in norm(context)
    review.append({'核查建议':'核对上下文并补全引句' if in_context else '复核问法与原卷依据',
        '样本编号':x['id'],'原卷':fn,'原标注行':x['line'],'题中词句':match[1],'训练问题':question,
        '训练引句':x['quote'],'上下文含词句':'是' if in_context else '否','原卷命中行号':', '.join(hits),
        '上下文':context,'完整训练回答':answer,'人工判定':'','修订意见':''})
review.sort(key=lambda x:x['上下文含词句']=='是')
with (folder/'引文待核清单.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=list(review[0]))
    writer.writeheader()
    writer.writerows(review)
with (root/'comparison/outputs/answers.csv').open(encoding='utf-8-sig',newline='') as f:
    records = list(csv.DictReader(f))
guard = Counter()
for row in records:
    if '基座' in row['group']:
        continue
    if any(not x['files'] for x in inspect_answer(row['answer'])):
        guard[row['group'] + ' / ' + row['id'][0]] += 1
stats = {
    '训练集总数':len(train),'扩充数':len(expanded),
    '训练集经书分布':dict(Counter(x.get('work') or '无指定经典' for x in train)),
    '扩充中带书名原文格式':sum(bool(re.search('《[^》]+》原文[：:]',x['messages'][1]['content'])) for x in expanded),
    '三种固定开头': sum(x['messages'][0]['content'].startswith(('如何理解“','原文中的“','为什么说“')) for x in train),
    '训练问题含左双引号':sum('“' in x['messages'][0]['content'] for x in train),
    '课程问题含左双引号':sum('“' in x['question'] for x in official),
    '课程题数':len(official),'指定句型检查数':checked,'题中词句未在训练引句中找到':len(review),
    '其中在上下文找到':sum(x['上下文含词句']=='是' for x in review),
    '若套用原交互程序核引规则会隐藏的回答数（E 为自建 52 题，O 为课程 30 题）':dict(guard)}
(folder/'统计.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n','utf8')
print(json.dumps(stats,ensure_ascii=False))
