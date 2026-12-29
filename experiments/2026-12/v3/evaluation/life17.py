"""Inference only. Run at the V3 deployment root."""
import os,sys,re,zipfile,json,hashlib
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
root=Path.cwd()
here=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'v3'))
from common import digest,signature,read,dump
from evaluate import load_model,messages,generate
def fixed(file,h):
 p=here/file
 if digest(p)!=h:raise ValueError(file)
 return read(p)
lock=fixed('rank16_final.json','c30b3bd57b3db4c8aa196b513ef090025fb3a841db77595ca10d7c011b03690c')
refs=fixed('life_refs.json','16a66b0e119e2de116b205110a483d68ce6e4ad23d83b583a9ba118732c6a62e')
style="""你在和一个遇到生活难处的人聊天。直接回应他眼下最在意的选择或感受。用他提到的细节，不猜测身世、动机、先后或他人的反应。珍惜旧物时尊重感情，遇到人际压力时允许设界限。说话温和而具体，给一个今天能试的小办法，或一句能直接说出口的话。把佛理和生活自然地连起来，用两三段简体中文，不写标题、编号、列表或角色名，不续写用户。避免套话和评判。原句以外不要添加任何未经提供的经文或归属。不用业报解释伤害，遇到现实危险先关注安全和能到场的帮助。"""
free=style+'没有提供可靠原句，只用白话讲一个贴切的道理。'
short=style+'现在只写第一句，回应具体难处或直接回答选择，限45字。不要引经或作总结。'
cont=style+'回答开头和唯一原句已经写好。紧接着用一两句话把这句古文讲明白，点出与眼前难处的联系，最后给一点做得到的建议。保留原意，别把现代建议说成经文要求。不要重抄上文。'
def validate(model,adapter):
 if any(digest(adapter/f)!=h for f,h in lock['files'].items()):raise ValueError('Final weights changed')
 if signature([digest(model/f) for f in ('config.json','tokenizer_config.json','tokenizer.json')])!=lock['base_config_tokenizer_signature']:raise ValueError('Base config mismatch')
 qs={q['id']:q['question'] for q in read(root/'v3/runs/release7430/questions/dev.json')}
 if any(qs[i]!=r['question'] for i,r in refs.items()):raise ValueError('Question mismatch')
 print('Frozen Rank16 OK, 17 life questions, no training')
def continue_text(tok,net,q,prefix):
 import torch
 x=tok.apply_chat_template(messages(q,cont,[]),tokenize=False,add_generation_prompt=True)+prefix
 t=tok(x,add_special_tokens=False,return_tensors='pt').to(net.device)
 n=t.input_ids.shape[1]
 with torch.inference_mode():
  y=net.generate(**t,**lock['generation'],pad_token_id=tok.eos_token_id,use_cache=True)[0,n:].tolist()
 return tok.decode(y,skip_special_tokens=True).strip(),len(y)==512 and y[-1]!=tok.eos_token_id
def clean(s):
 return re.split(r'(?:^|\n)\s*(?:User|Assistant|问|答|用户|助手)\s*[:：]',s)[0].strip()
def flagged(s):
 return not s or bool(re.search(r'《|「|『|经云|佛说|经中说|原文|释义|白话解释|答疑|应用[:：]|建议[:：]|(?:^|\n)\s*(?:[#*•-]|\d+[.、])|(?:User|Assistant)[:：]',s))
def run(mode):
 model=root/lock['base'];adapter=root/lock['adapter']
 validate(model,adapter)
 if mode=='plan':return
 import torch
 if torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise RuntimeError('Select one BF16 GPU')
 path=root/'life17_output.json'
 data=read(path) if path.exists() else dict(script=digest(__file__),results={})
 if data['script']!=digest(__file__):raise ValueError('Different script version')
 pair=None
 for i,r in refs.items():
  if i in data['results']:continue
  if pair is None:
   pair=load_model(model,adapter)
   pair[1].requires_grad_(False)
  q=r['question']
  a=generate(*pair,messages(q,free,[]),512)
  b=generate(*pair,messages(q,short,[]),96)
  m=re.match(r'^.{3,70}?[。！？]',clean(b['answer']))
  intro=m[0] if m and not flagged(m[0]) and '“' not in m[0] else ''
  prefix=(intro+'\n\n' if intro else '')+r['prefix']
  tail,cap=continue_text(*pair,q,prefix)
  t=clean(tail)
  bad=flagged(t) or cap or len(t)<25 or r['quote'] in t or t!=tail or not intro
  data['results'][i]=dict(question=q,free=a,opening=b,seed=prefix,raw_tail=tail,guided=prefix+t,review=bad,free_review=flagged(a['answer']) or a['capped'] or clean(a['answer'])!=a['answer'])
  dump(path,data);print(i,'review' if bad else 'generated',flush=True)
 with zipfile.ZipFile(root/'life17_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in [path,here/'life17.py',here/'rank16_final.json',here/'life_refs.json']:z.write(p,p.name)
if __name__=='__main__':
 if sys.argv[1:] not in (['plan'],['all']):raise SystemExit('life17.py plan|all')
 run(sys.argv[1])
