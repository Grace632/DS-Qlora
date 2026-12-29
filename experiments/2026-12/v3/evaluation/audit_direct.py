from pathlib import Path
import sys,zipfile,re,json,collections,statistics,csv
from opencc import OpenCC
out=Path(__file__).resolve().parent
v3=out.parent
sys.path.insert(0,str(v3))
from common import DS,read,signature
from citation_guard import NAMES
from evaluate import describe
cc=OpenCC('t2s')
def n(s):return re.sub(r'[\W_]+','',cc.convert(s))
books=collections.defaultdict(list)
for p in (DS/'data/raw/cbeta').glob('T*.txt'):
 books[p.name[:5]].append((p.name,n(''.join(l for l in p.read_text('utf-8-sig').splitlines() if not l.startswith('#')))))
assert sum(map(len,books.values()))==172
z=zipfile.ZipFile(out/'direct_eval_20.zip')
assert not z.testzip()
D={(p.split('/')[1],Path(p).stem[7:]):json.loads(z.read(p)) for p in z.namelist() if p.startswith('results/')}
paths={'base':None,'old5k':DS/'checkpoints/adapter_final','rank16_1710':out.parent/'runs/release7430/adapters/rank16/checkpoint-1710','main_1710':out.parent/'runs/release7430/adapters/main/checkpoint-1710'}
assert len({(d['meta']['system'],d['meta']['base']) for d in D.values()})==1
old=read(DS/'outputs/evaluation/official30_system_base_vs_final.json')['results']
rows=[]
for (s,k),d in D.items():
 m=d['meta'];xx=d['results']
 assert m['adapter']==describe(paths[k]) and m['greedy'] and m['repetition_penalty']==1.08 and not m['k']
 assert m['budget']==(192 if s=='legacy30' else 512)
 assert {i:x['question'] for i,x in xx.items()}=={i:x['question'] for i,x in D[s,'base']['results'].items()}
 if s=='legacy30' and k in ('base','old5k'):
  print(k,'identical',sum(xx[x['id']]['answer']==x['models']['base' if k=='base' else 'qlora']['answer'] for x in old))
 for i,x in xx.items():
  a=x['answer'];quotes=[];hits=[]
  for title,q in re.findall(r'《([^》\n]{1,32})》(?:中|里|中曾|曾|原文|经文)?(?:说到|指出|写道|说道|讲到|所说|讲|说|提到|云|言|道|有)?[：:\s]*“([^”\n]+)”',a):
   w=NAMES.get(title.split('·')[0])
   if w and len(n(q))>=8:
    quotes.append(title+'：'+q)
    hits.append(','.join(f for f,t in books[w] if n(q) in t))
  rows.append([s,k,i,x['category'],x['question'],a,int(x['capped']),int(a.startswith('《')),int('《' in a),int('《大智度论》' in cc.convert(a)),len(quotes),sum(map(bool,hits)),' | '.join(quotes),' | '.join(hits)])
for k in paths:
 g=[r for r in rows if r[1]==k]
 print(k,[sum(r[j] for r in g) for j in range(6,12)],sum(r[10]>0 for r in g),[r[2] for r in g if r[11]])
with (out/'200条同题对照.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('题集 模型 题号 类别 问题 回答 触顶 书名开头 含书名 提及大智度论 直接引文数 对应卷命中数 引文 命中文件'.split());w.writerows(sorted(rows,key=lambda r:r[2]))
