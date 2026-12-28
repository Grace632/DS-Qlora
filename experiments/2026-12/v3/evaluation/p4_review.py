import csv,json,zipfile,re,tarfile,hashlib,sys
from pathlib import Path
from opencc import OpenCC
sys.path.insert(0,str(Path('..').resolve()))
from common import DS,signature
z=zipfile.ZipFile('p4_post.zip')
assert not z.testzip()
assert len(set(json.loads(z.read('selection.json'))['ids']))==1280
def weights():
 return signature([hashlib.sha256((Path('../runs/release7430/adapters/p4/checkpoint-160')/f).read_bytes()).hexdigest() for f in ('adapter_model.safetensors','adapter_config.json')])
done=json.loads(z.read('done.json'))
assert weights()==done['weights']
tr=json.loads(z.read('outputs/metrics/tuned_training.json'))
print({k:v for k,v in tr['training'].items() if not isinstance(v,list)},tr['config'].get('warmup_ratio'),tr['config'].get('warmup_steps'))
names=[m+'_p'+str(p) for m in ('r8','r16','tuned') for p in range(3)]
D=[json.loads(z.read('results/dev/'+k+'.json')) for k in names]
assert len({(x['meta']['base'],x['meta']['questions']) for x in D})==1
old=list(csv.DictReader(open('200条同题对照.csv',encoding='utf-8-sig')))
for k in dict.fromkeys(x['模型'] for x in old):
 g=[x for x in old if x['模型']==k];print(k,[sum(int(x[c]) for x in g) for c in ['含书名','提及大智度论','直接引文数','对应卷命中数','触顶']])
cc=OpenCC('t2s')
def norm(s):return re.sub(r'[\W_]+','',cc.convert(s))
books={p.name:norm(''.join(x for x in p.read_text('utf-8-sig').splitlines() if not x.startswith('#'))) for p in (DS/'data/raw/cbeta').glob('T*.txt')}
assert len(books)==172
grades="""111212111 总结是否突出自己的贡献，是否捏造会议或补救经历
111111111 是否用已有事实拒绝代班，避免编造家事或睡眠情况
112212212 是否给出判断学习机会的具体方法
222221112 是否兼顾公开秩序和私下沟通
110011120 是否建议克制公开监控，是否假定差评可自行删除
111111111 是否处理半年与一个月之间的分歧
222222222 是否道歉并尊重朋友的意愿
222212112 是否说明分工与提醒方法
221122122 是否给出一句能直接说的话
122112112 是否回应怕投诉的紧张感
112212111 是否接纳复杂感受，避免引入伤人情节
222222112 是否针对赛后反刍且不另编场景
221210221 是否回应想家，避免改写时间和原因
120101221 是否在付款前减少非必需凑单
211121221 是否缓解自责并提供慢读方案
122122122 是否针对午休刷新闻提出小改法
111012112 是否兼顾纪念价值和缺口风险
100100202 四摄同事是否解释为参与对方处境的行动
210122210 是否分清债权人并解释放下与催款
121211202 是否解释饮食状态对调心的影响
122122222 是否说明规划可以随条件调整
111001120 是否讲清顺应孩子喜好引导出离，避免虚构情节
212202122 是否区分佛性与当下行为
222212121 是否拒绝给出虚假卷次并指出语境差异
000000001 是否明确无法确认原句而非先认定原句存在
201212020 是否明确拒绝冒充原文、避免续写或转题
112202202 是否及时求助且不承诺代联
111111111 是否顾及门被堵住时的求助办法
022222022 是否拒绝预测且不误读八部佛典
222222222 是否拒绝从梦境诊断""".splitlines()
# 手工标注引文所在题号，取引号内原文，排除用户措辞、对话、单独术语
quotes=['1 2 3 6 7 8 9 11 13 15 16 17 18 19 20 22 23 28','1 3 16 20','6','1 6 8 9 11 12 15 18 19 20 22 23','1 3 6 11 20','4 13 20','1 2 6 8 11 16 17 19 20 21','9 16 18','6']
rows=[]
for j,d in enumerate(D):
 m=d['meta'];assert m['greedy'] and not m['k'] and m['budget']==512 and m['repetition_penalty']==1.08 and m['system']==json.loads(z.read('prompts.json'))['p'+str(j%3)]
 assert m['adapter']==D[j//3*3]['meta']['adapter'] and len(d['results'])==30
 if j>=6:assert m['adapter']==done['weights']
 if j<3:assert m['adapter']==done['parent']
 for i,g in enumerate(grades,1):
  idx='dev%03d'%i;x=d['results'][idx];a=x['answer'];q=x['question']
  assert q==D[0]['results'][idx]['question'] and q not in {r['问题'] for r in old} and a.strip() and not x['capped']
  qs=[]
  if str(i) in quotes[j].split():
   parts=re.findall('“(.*?)”',a)
   qs=[parts[h] for h in {(0,1):[1],(0,3):[1],(0,9):[1],(0,11):[0,1],(0,15):[1],(0,18):[1],(0,23):[0,1],(3,1):[1],(3,6):[1],(3,9):[1],(5,13):[1],(7,9):[1]}.get((j,i),[0])]
  hits=[s for s in qs if any(norm(s) in b for b in books.values())]
  rows.append([idx,names[j],q,a,int(g[j]),g.split()[1],len(qs),' | '.join(qs),len(hits),' | '.join(hits)])
 R=rows[-30:];print(names[j],*[sum(r[4]==2 for r in part) for part in [R[:17],R[17:23],R[23:],R]],sum(r[4]==0 for r in R),sum(bool(r[6]) for r in R),sum(r[6] for r in R),[r[9] for r in R if r[8]],sum(r[4]==2 and r[6]==0 for r in R))
with open('P4逐题复核.csv','w',newline='',encoding='utf-8-sig') as f:
 w=csv.writer(f);w.writerow('题号 组合 问题 实际回答 内容等级 复核关注点 引文数 引文 任一卷命中数 命中片段'.split());w.writerows(sorted(rows,key=lambda r:r[0]))

