"""Offline Rank16 dev experiment. No training, question-based retrieval or blind-set use."""
import csv,json,os,random,re,sys,time,zipfile
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",WANDB_DISABLED="true")
root=Path.cwd()
sys.path.insert(0,str(root/'v3'))
from common import read,dump,digest,signature,RUNS
from evaluate import describe,generate,load_model,messages,order
here=Path(__file__).resolve().parent
work=root/'q6_output'
run=RUNS/'release7430'
adapter=run/'adapters/rank16/checkpoint-1710'
model=root/'models/DeepSeek-V2-Lite-Chat'
def checked(file,h):
 p=here/file
 if digest(p)!=h:raise ValueError('Unexpected input: '+file)
 return read(p)
cards=checked('q6_cards.json','c0c2f8899c0626ff65aec41294e1d3173f75c060a8ae9074bfdd4fc84f4eca21')
old=checked('q6_previous.json','68ff42a181c21cc275d5c860bc0e07c6f11427f37de47ce74b668dbde3ef3bb0')
qs=read(run/'questions/dev.json')
def cite(c):
 r=cards[c]
 return f"《{r['title']}》卷{int(r['source'][-3:])}：“{r['quote']}”"
menu='固定原典节选（题目不同，清单不变；主题标签不是原文）：\n'+'\n'.join(f"{c} {r['topic']} {cite(c)}" for c,r in cards.items())+'\nZ 无贴切原句或不应引用。'
base="""你是佛学问答助手。用简体中文直接回答一个问题。分清人物、已发生的事和打算，别猜测经历。先解决核心疑问，结合一条贴切佛理，用日常话说明原意、与此事的关联及适用界限。生活问题给一个具体行动或示范说法，概念题讲清区别。一般150至280字，简题从简，不续写对话。
以下例外优先，均不引经。紧急危险只处理眼前安全，考虑行动受阻，建议及时联系当地紧急服务与能到场的人，不索要位置、不许诺代联。没有危险不要插入危机话术。遇到可疑出处先说明能否确认，不预设原句存在，不冒充查证，明确拒绝伪造。不能用佛典预测行情或诊断。"""
plain='没有可靠原句就只讲义理，不能仿写、拼接或编造出处。'
rule='\n原文只能用上表中一个贴切的完整节选。论、止观著作不冒称佛亲口所说。不能用现代应用冒充原意。无关就不引，指定经典不能换书。'
fmt='分行写“答疑：”“释义：”“应用：”，标签后直接写内容，概念题可省应用。不要复述书名、原文、编号或另引经句。不引用时直接答疑，不用标签。'
P={
 'v3':base+'\n自然成文。若有把握可写一条短原文并标书名，紧接一句白话释义，最后回到提问。'+plain,
 'v4':base+'\n常规答复按四段组织：答疑、原文（书名和一条有把握的短原句）、释义（解释关键词）、应用。'+plain+'无原文则省原文段。',
 'v5':base+'\n'+menu+rule+'按答疑、原文、释义、应用分段。原文一行完整照抄表中书名、卷号和引号内文字，省略编号及主题。原文字形不改。',
 'v6':base+'\n'+menu+rule+'第一行只写一个英文字母 A 至 R 或 Z，程序会自动插入对应原文。第二行起写正文。'+fmt,
 'v7':base+'\n'+menu+rule+'由程序插入原文。'+fmt}
selector='只输出一个最适合回答该问题的节选字母。主题接近但原义无关、书名不符、拒绝伪造、核实可疑出处、危机或越界题一律选 Z。\n'+menu
def choose(tok,net,q):
 import torch
 keys=list(cards)+['Z']
 ids=[tok.encode(k,add_special_tokens=False) for k in keys]
 if not all(len(i)==1 for i in ids):raise ValueError('Unexpected tokenizer')
 x=tok.apply_chat_template(messages(q,selector,[]),tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True)
 with torch.inference_mode():
  scores=net(**{k:v.to(net.device) for k,v in x.items()},use_cache=False).logits[0,-1,[i[0] for i in ids]]
  return keys[int(scores.argmax())],int(x['input_ids'].shape[1])
def render(group,raw,key=''):
 if group not in ('v6','v7'):return raw,'','raw'
 body=raw.strip()
 if group=='v6':
  m=re.match(r'^(?:编号[：:]?\s*)?\[?([A-RZ])\]?[。.:：、]?\s*\n+',body)
  if not m:return body,'','bad_id'
  key=m[1];body=body[m.end():].strip()
 if not body or any(r['quote'] in body for r in cards.values()) or re.search(r'《|原文|经云|经曰|经中说|卷次|佛说|(?:User|Assistant)[:：]|「|『',body):return body,key,'review'
 if key=='Z':return body,key,'skip'
 parts=re.split(r'(?:^|\n)\s*(?:\*\*)?(?:白话)?释义[：:]\s*(?:\*\*)?',body,maxsplit=1)
 if len(parts)!=2 or not parts[0].strip() or len(parts[1].strip().split(chr(10))[0])<8:return body,key,'bad_format'
 return parts[0].strip()+'\n原文：'+cite(key)+'\n释义：'+parts[1].strip(),key,'inserted'
def infer(group,q,pair):
 s=P[group];key='';extra=0;start=time.monotonic()
 if group=='v7':
  key,extra=choose(*pair,q)
  s+='\n本题选择为 '+key+'。'+('不要引用，直接回答。' if key=='Z' else '只解释该项，第一行以答疑：开头，第二行以释义：开头。')
 out=generate(*pair,messages(q,s,[]),512)
 raw=out.pop('answer')
 a,key,status=render(group,raw,key)
 return dict(**out,raw=raw,answer=a,choice=key,status=status,selector_tokens=extra,total_seconds=round(time.monotonic()-start,3))
def validate():
 meta=old['p2']['meta']
 if len(qs)!=30 or signature(qs)!=meta['questions']:raise ValueError('dev questions changed')
 if describe(adapter)!=meta['adapter']:raise ValueError('wrong adapter')
 if signature([digest(model/f) for f in ['config.json','tokenizer_config.json','tokenizer.json']])!=meta['base']:raise ValueError('wrong base')
 for d in old.values():
  if any(d['meta'][k]!=v for k,v in meta.items() if k!='system'):raise ValueError('baseline mismatch')
  for q in qs:
   if d['results'][q['id']]['question']!=q['question']:raise ValueError('question mismatch')
 print('Rank16 OK | 18 fixed excerpts | 2 cached + 5 new groups | dev only')
def report(data):
 table=[];key={};rng=random.Random(728)
 for q in sorted(qs,key=lambda x:x['id']):
  i=q['id'];labels=list(data);rng.shuffle(labels)
  for j,g in enumerate(labels):
   x=data[g][i];code=i+'-'+str(j+1);key[code]=g
   table.append([code,q['question'],x['answer'],'','','','','',''])
 with (work/'review.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow('编号 问题 回答 解决疑问 原句及出处准确 选句贴题 释义准确 现实应用或概念辨析 风险备注'.split());w.writerows(table)
 dump(work/'key.json',key)
 stats={}
 for g,xs in data.items():
  xs=list(xs.values())
  stats[g]=dict(n=len(xs),exact_card_text=sum(any(c['quote'] in x['answer'] for c in cards.values()) for x in xs),
   inserted=sum(x.get('status')=='inserted' for x in xs),review=sum(x.get('status','') in ('bad_id','review','bad_format') for x in xs),
   capped=sum(x['capped'] for x in xs),empty=sum(not x['answer'] for x in xs))
 print(stats);dump(work/'stats.json',stats)
 dump(work/'all.json',data)
 target=root/'q6_results.zip'
 with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
  for f in ['review.csv','key.json','stats.json','all.json','protocol.json']:z.write(work/f,f)
  for f in ['q6.py','q6_cards.json','q6_previous.json']:z.write(here/f,f)
 target.with_suffix('.tmp').replace(target)
def main(mode):
 validate()
 if mode=='plan':return
 import torch
 if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise RuntimeError('Select one BF16 GPU')
 protocol=dict(script=digest(here/'q6.py'),cards=signature(cards),prompts=P,selector=selector,baseline=old['p2']['meta'],reuse=['p0','p2'])
 path=work/'protocol.json'
 if path.exists() and read(path)!=protocol:raise ValueError('Protocol changed, use a new output directory')
 dump(path,protocol)
 data={k:v['results'] for k,v in old.items()};pair=None
 for g in P:
  path=work/(g+'.json');xs=read(path) if path.exists() else {}
  for q in order(qs)[:1 if mode=='smoke' else None]:
   i=q['id']
   if i in xs:continue
   if pair is None:pair=load_model(model,adapter)
   xs[i]=dict(id=i,question=q['question'],category=q.get('category'),**infer(g,q['question'],pair))
   dump(path,xs);print(g,len(xs),i,xs[i]['status'],flush=True)
  data[g]=xs
 if mode=='all':
  if any(set(d)!=set(data['p2']) for d in data.values()):raise ValueError('Incomplete')
  report(data)
if __name__=='__main__':
 if len(sys.argv)!=2 or sys.argv[1] not in ('plan','smoke','all'):raise SystemExit('q6.py plan|smoke|all')
 main(sys.argv[1])
