import json,re,zipfile,csv,hashlib,collections
from pathlib import Path
from opencc import OpenCC
z=zipfile.ZipFile('q6_results.zip')
assert not z.testzip()
d=json.loads(z.read('all.json'));cards=json.loads(z.read('q6_cards.json'))
for f in ['q6.py','q6_previous.json','q6_cards.json']:assert z.read(f)==Path(f).read_bytes()
for g,b in json.loads(z.read('q6_previous.json')).items():assert b['results']==d[g]
src=Path('../../deepseek/data/raw/cbeta')
for card in cards.values():
 p=src/(card['source']+'.txt')
 assert hashlib.sha256(p.read_bytes()).hexdigest()==card['sha256'] and ''.join(p.read_text('utf8').split()).startswith(card['quote'],card['offset'])
cc=OpenCC('t2s')
def norm(s):return re.sub(r'[\W_]+','',cc.convert(s))
books={p.stem:norm(''.join(l for l in p.read_text('utf-8-sig').splitlines() if not l.startswith('#'))) for p in src.glob('T*.txt')}
assert len(books)==172
quotes=dict(p0=[1,6,8,9,11,12,15,18,19,20,22,23],p2=[4,13,20],v3=[6,9,16,18,19,20],v4=[1,5,8,9,11,13,16,17,19,20,21,22,23,24],v5=[18,20],v6=[8],v7=[17,20])
log=Path('q6_run.log').read_text('utf8',errors='replace')
rows=[]
for g,xx in d.items():
 assert len(xx)==30
 if g.startswith('v'):assert len(re.findall(r'^'+g+r' \d+ dev\d+',log,re.M))==30
 for i,x in sorted(xx.items()):
  a=x['answer'];num=int(i[-2:]);assert a.strip() and not x['capped'] and x['question']==d['p2'][i]['question']
  s=max(re.findall('“(.*?)”',a),key=len) if num in quotes[g] else ''
  hits=[b for b,t in books.items() if s and norm(s) in t]
  if hits:print(g,i,s,len(hits),hits[:8])
  follow=int(bool(re.search(r'(?:^|\n)\s*(?:问|答|User|Assistant)[:：]',a)))
  if follow:print('follow',g,i)
  rows.append([i,g,x['question'],a,s,len(hits),' '.join(hits),x.get('choice',''),x.get('status','历史'),follow,x['input_tokens'],x.get('total_seconds',x['seconds']),x.get('raw',a)])
print(sum(r[-2] for r in rows[60:]))
with open('Q6逐题引文复核.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('题号 组别 问题 最终回答 引号内经典候选 命中卷数 命中文件 选择编号 处理状态 续写 输入token 秒 原始回答'.split());w.writerows(sorted(rows,key=lambda x:x[0]))
