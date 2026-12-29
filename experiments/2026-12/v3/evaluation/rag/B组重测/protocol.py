import re, time
from types import SimpleNamespace
from evaluate import messages
def clean(s):
 return re.split(r'(?:^|\n)\s*(?:User|Assistant|问|答|用户|助手)\s*[:：]',s)[0].strip()
def flagged(s):
 return not s or bool(re.search(r'《|「|『|经云|佛说|经中说|原文|释义|白话解释|答疑|应用[:：]|建议[:：]|(?:^|\n)\s*(?:[#*•-]|\d+[.、])|(?:User|Assistant)[:：]',s))
prev=SimpleNamespace(clean=clean,flagged=flagged)
style="""你在和一个遇到生活难处的人聊天。只根据对方已经说出的事实，用简体中文直接回应。分清谁在做什么，事情发生了没有，对方希望改变什么。不要猜测动机、编造细节、替人编理由或评判品格。用自然短段落，不列标题、清单或角色名，不重复问题。只回应一次。只使用指定的一句古文，不补写上下文或其他经句。"""
lead="""只写开头一句，先回答眼前的选择或承认感受，不反问。问怎么开口就给一句能直接说出口的话。最多50字。古文随后由程序加入，这句不要引经、写书名或解释规则。"""
tail="""开头和原句已写好。接着用一句日常话解释古文中最相关的意思，说明为什么此刻用得上。再给一个符合用户时间、条件、意愿的小行动。要话术就给具体说法，不替用户许诺，不把现代建议当经典要求。对方有困难时，别用道理催人放下。不要重复开头、古文或书名。写完就停，约80至140字。"""
edit="""这是第二遍写作。下方的初稿可能有错，不是事实来源。对照用户原话，删去虚构情节和无关分支，检查称呼与时间是否正确、行动会不会使问题更糟、是否违背所引义理。保留有用的话，直接写修订后的内容，不展示检查过程。"""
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
