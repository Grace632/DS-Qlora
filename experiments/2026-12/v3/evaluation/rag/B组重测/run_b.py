"""From DS-Qlora-RAG, launch via bash eval_b17/start.sh."""
import os,sys,json,time,hashlib,fcntl
from pathlib import Path
from datetime import datetime,timezone
root=Path.cwd()
out=Path(__file__).resolve().parent
v=root/'experiments/2026-12/v3'
raw=v.parent/'deepseek/data/raw/cbeta'
sys.path[:0]=[str(v),str(root/'src')]
import rag_chat as chat
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(x):return json.dumps(x,ensure_ascii=False,allow_nan=False)
def now():return datetime.now(timezone.utc).isoformat()
src=out/'life17_input.json'
assert sha(src)=='0185d13c0c961af9f6cbcb769f620b99d6db157aec82894464a26db43feac1c9'
assert sha(out/'protocol.py')=='6ed59f3044f16c845e89852f9a66a870ba613b507ccc000e4dce0dbf30fdcffd'
qs=json.loads(src.read_text())
def retrieve():
    from rag_store import Retriever,MODEL,WEIGHTS_SHA
    assert sha(MODEL/'pytorch_model.bin')==WEIGHTS_SHA
    engine=Retriever('cpu')
    evidence=[]
    for item in qs:
        t=time.perf_counter()
        q=item['question']
        assert not chat.DANGER.search(q)
        hits=engine.search(q,k=3,mode='life')
        options=chat.shortlist(chat.candidates(raw,hits),hits,root)
        if not options:raise ValueError('No verified candidate for '+item['id'])
        enc=engine.encoder
        qv=enc.encode([q])[0]
        for j in range(0,len(options),12):
            batch=options[j:j+12]
            vals=enc.encode([o['quote'] for o in batch])@qv
            for o,s in zip(batch,vals):o['score']=float(s)
        ranked=sorted(options,key=lambda o:-o['score'])
        evidence.append(dict(item,retrieved=[h['id'] for h in hits],ranked=ranked,seconds=round(time.perf_counter()-t,4)))
        print(now(),item['id'],len(options),ranked[0]['chunk_id'],flush=True)
    (out/'evidence.json').write_text(dump(evidence))
def generate():
    from evaluate import load_model
    import protocol,torch
    base=root.parent/'models/DeepSeek-V2-Lite-Chat'
    lock,adapter=chat.validate(base)
    protocol.lock=lock
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    data=json.loads((out/'evidence.json').read_text())
    assert len(data)==17 and all(a['id']==b['id'] and a['question']==b['question'] for a,b in zip(data,qs))
    files=[src,out/'protocol.py',out/'run_b.py',out/'evidence.json',v/'rag_chat.py',v/'rag_evidence.py',v/'evaluate.py',root/'data/rag/manifest.json',root/'src/rag_store.py',root/'src/rag_hybrid.py']
    cfg=dict(lock=lock,gpu=torch.cuda.get_device_name(0),sha256={p.name:sha(p) for p in files})
    meta=out/'b_config.json'
    if meta.exists():assert json.loads(meta.read_text())==cfg
    else:meta.write_text(dump(cfg))
    path=out/'b_results.jsonl'
    done=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    assert all(a['id']==b['id'] and a['citation']==b['ranked'][0] for a,b in zip(done,data))
    if len(done)==17:return
    print(now(),'loading',cfg['gpu'],flush=True)
    pair=load_model(base,adapter)
    pair[1].requires_grad_(False)
    with path.open('a') as f:
        for item in data[len(done):]:
            ref=item['ranked'][0]
            title,z=ref['title'],ref['quote']
            r=dict(question=item['question'],title=title,quote=z,prefix=f'《{title}》里有句话：“{z}”')
            ans=protocol.infer('B',r,pair)
            row=dict(id=item['id'],question=item['question'],arm='B+RAG',citation=ref,retrieved=item['retrieved'],utc=now(),**ans)
            f.write(dump(row)+'\n');f.flush();os.fsync(f.fileno())
            print(row['utc'],item['id'],ans['issues'],ans['seconds'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='retrieve':retrieve()
    elif sys.argv[1]=='generate':generate()
    else:raise ValueError('retrieve or generate')
    print(now(),'DONE',sys.argv[1],flush=True)
