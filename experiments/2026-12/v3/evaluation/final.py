"""Final offline paired evaluation. No training or search."""
import csv, json, os, random, re, sys, time, zipfile
from pathlib import Path
import life17 as prev
from life17 import root, here, refs, lock, read, dump, digest, messages, validate, load_model
baseline = here/'life17_results.zip'
if digest(baseline) != 'f6b52f1aeb060b1a3a4ef64ad32e3ec2e8210665333dfa1f6aeecd90df378ccb':
    raise ValueError('Life17 archive mismatch')
with zipfile.ZipFile(baseline) as z:
    for f in ['life17.py','life_refs.json','rank16_final.json']:
        if z.read(f)!=(here/f).read_bytes(): raise ValueError(f)
    old=json.loads(z.read('life17_output.json'))['results']
if len(refs)!=17 or set(refs)!=set(old) or any(old[i]['question']!=r['question'] or r['prefix'] not in old[i]['guided'] for i,r in refs.items()):
    raise ValueError('Unpaired data')
style="""你在和一个遇到生活难处的人聊天。只根据对方已经说出的事实，用简体中文直接回应。分清谁在做什么，事情发生了没有，对方希望改变什么。不要猜测动机、编造细节、替人编理由或评判品格。用自然短段落，不列标题、清单或角色名，不重复问题。只回应一次。只使用指定的一句古文，不补写上下文或其他经句。"""
lead="""只写开头一句，先回答眼前的选择或承认感受，不反问。问怎么开口就给一句能直接说出口的话。最多50字。古文随后由程序加入，这句不要引经、写书名或解释规则。"""
tail="""开头和原句已写好。接着用一句日常话解释古文中最相关的意思，说明为什么此刻用得上。再给一个符合用户时间、条件、意愿的小行动。要话术就给具体说法，不替用户许诺，不把现代建议当经典要求。对方有困难时，别用道理催人放下。不要重复开头、古文或书名。写完就停，约80至140字。"""
edit="""这是第二遍写作。下方的初稿可能有错，不是事实来源。对照用户原话，删去虚构情节和无关分支，检查称呼与时间是否正确、行动会不会使问题更糟、是否违背所引义理。保留有用的话，直接写修订后的内容，不展示检查过程。"""
groups=['Free','Guided','A','B','C']
def prompts(g,r,draft=''):
    info='\n本题稍后使用的原句是《'+r['title']+'》“'+r['quote']+'”。'
    if g=='A':return prev.short+info,prev.cont
    extra=('\n'+edit+'\n初稿供修改：\n'+draft+'\n初稿结束。\n') if g=='C' else ''
    return style+info+extra+lead,style+extra+tail

def gen(pair,q,system,prefix,limit):
    import torch
    tok,net=pair
    text=tok.apply_chat_template(messages(q,system,[]),tokenize=False,add_generation_prompt=True)+prefix
    t=tok(text,add_special_tokens=False,return_tensors='pt').to(net.device)
    n=t.input_ids.shape[1]
    if n+limit>min(tok.model_max_length,net.config.max_position_embeddings):raise ValueError('context length')
    opts=dict(lock['generation'],max_new_tokens=limit)
    start=time.monotonic()
    with torch.inference_mode():
        y=net.generate(**t,**opts,pad_token_id=tok.eos_token_id,use_cache=True)[0,n:].tolist()
    return dict(raw=tok.decode(y,skip_special_tokens=True).strip(),capped=len(y)==limit and y[-1]!=tok.eos_token_id,
                seconds=round(time.monotonic()-start,3),input_tokens=n,output_tokens=len(y))

def opening(s,g):
    s=prev.clean(s)
    if g=='A':
        m=re.match(r'^.{3,70}?[。！？]',s)
        return m[0] if m and not prev.flagged(m[0]) and '“' not in m[0] else ''
    depth=0
    for j,ch in enumerate(s[:90]):
        if ch=='“':depth+=1
        if ch=='”':depth-=1
        if depth==0 and (ch in '。！？' or (ch=='”' and j and s[j-1] in '。！？')):
            a=s[:j+1].strip()
            return a if not prev.flagged(a) and '\n' not in a else ''
    return ''

def flags(a,r):
    bad=[]
    if a.count(r['quote'])!=1 or a.count('《')!=1 or '《'+r['title']+'》' not in a:bad.append('引文异常')
    if re.search(r'(?:^|\n)\s*(?:原文|释义|应用|答疑|建议|User|Assistant|用户|助手|问|答)[:：]|初稿|修订后',a):bad.append('栏目或角色')
    if a.count('“')!=a.count('”'):bad.append('引号')
    return bad

def infer(g,r,pair,draft=''):
    q=r['question']
    first,last=prompts(g,r,draft)
    o=gen(pair,q,first,'',96)
    intro=opening(o['raw'],g)
    bridge=r['prefix']
    if g!='A':
        # Avoid leading the model toward an unstated action or repeating a fixed heading.
        bridge=bridge.replace('说这句话时，可以借用','').replace('要把这件事谈清楚，可以借用','').replace('里这句话：','里有句话：').replace('想让自己在闹钟响时停下来，可以试试','可以试试')
        bridge=bridge.replace('每逢周日就想家，让我想到','说到周日那份想念，我想到').replace('里的这句话：','里这句话：')
    prefix=(intro+'\n\n' if intro else '')+bridge
    if g!='A' and r['quote'][-1] not in '。！？':prefix+='。'
    t=gen(pair,q,last,prefix,512)
    end=prev.clean(t['raw'])
    a=prefix+end
    issues=flags(a,r)
    if not intro:issues.append('无可用首句')
    if t['capped'] or len(end)<25 or prev.flagged(end) or end!=t['raw']:issues.append('续写待查')
    if g=='C' and a==draft:issues.append('未改变')
    return dict(answer=a,issues=issues,opening=o,prefix=prefix,tail=t,seconds=round(o['seconds']+t['seconds'],3))

def export(data,folder):
    rows=[];key={};rng=random.Random(171017);summary={}
    for i,r in refs.items():
        x=data['results'][i]
        answers={'Free':old[i]['free']['answer'],'Guided':old[i]['guided'],**{g:x[g]['answer'] for g in groups[2:]}}
        order=groups.copy();rng.shuffle(order)
        for j,g in enumerate(order):
            k=i+'-'+str(j+1);key[k]=g
            rows.append([k,r['question'],answers[g]]+['']*7)
    for g in groups[2:]:
        xs=[data['results'][i][g] for i in refs]
        summary[g]=dict(n=len(xs),issues=sum(bool(x['issues']) for x in xs),
            seconds=round(sum(x['seconds'] for x in xs),2),chars=round(sum(len(x['answer']) for x in xs)/len(xs),1),
            correct_fixed_text=sum(x['answer'].count(refs[i]['quote'])==1 for i,x in zip(refs,xs)))
    summary['C']['seconds_including_B']=round(summary['B']['seconds']+summary['C']['seconds'],2)
    with (folder/'blind.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow('编号 问题 回答 解决问题 事实与时间 自然共情 释义与关联 建议可行 关键错误 备注'.split());w.writerows(rows)
    dump(folder/'key.json',key);dump(folder/'stats.json',summary)
    target=root/'life_final_results.zip'
    with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in [folder/'run.json',folder/'blind.csv',folder/'key.json',folder/'stats.json',baseline,here/'final.py',here/'说明.md']:
            z.write(f,f.name)
    target.with_suffix('.tmp').replace(target)
    print(summary,flush=True)

def main(mode):
    model=root/lock['base'];adapter=root/lock['adapter']
    validate(model,adapter)
    print('Free + Guided cached, A/B/C new, 51 answers, no retrieval')
    if mode=='plan':return
    import torch
    if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise RuntimeError('Choose one BF16 GPU')
    folder=root/'life_final_output';path=folder/'run.json'
    config=dict(script=digest(__file__),baseline=digest(baseline),model=lock,questions=list(refs))
    data=read(path) if path.exists() else dict(config=config,results={})
    if data['config']!=config:raise ValueError('Changed protocol')
    pair=None
    for i,r in refs.items():
        x=data['results'].setdefault(i,{})
        for g in groups[2:]:
            if g in x:continue
            if pair is None:
                pair=load_model(model,adapter)
                pair[1].requires_grad_(False)
            x[g]=infer(g,r,pair,x['B']['answer'] if g=='C' else '')
            dump(path,data);print(i,g,x[g]['issues'],flush=True)
        if mode=='smoke':return
    export(data,folder)

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('plan','smoke','all'):raise SystemExit('final.py plan|smoke|all')
    main(sys.argv[1])
