"""Evaluate a frozen base and its matching adapter with identical decoding."""
import contextlib, hashlib, json, math, re, subprocess, sys, time
from pathlib import Path
import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file

def read(p):
    return json.loads(Path(p).read_text('utf8'))

def write(p, x):
    p=Path(p)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
    tmp.replace(p)

def norm(x):
    return re.sub(r'\s+','',x)

def load(key):
    cfg=yaml.safe_load(Path(f'configs/{key}.yaml').read_text('utf8'))
    name=cfg['model_name_or_path']
    adapter=Path('archive/checkpoints/adapter_final' if key=='deepseek_nf4' else cfg['output_dir'])
    nf4=key.endswith('nf4')
    kw={}
    if nf4:
        kw['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    tok=AutoTokenizer.from_pretrained(name,local_files_only=True,trust_remote_code=False)
    base=AutoModelForCausalLM.from_pretrained(name,local_files_only=True,trust_remote_code=False,
        device_map={'':0},dtype=torch.bfloat16,attn_implementation='eager',**kw)
    assert bool(getattr(base,'is_loaded_in_4bit',False))==nf4
    if not nf4:
        assert all(p.dtype==torch.bfloat16 for p in base.parameters() if p.ndim==2)
    model=PeftModel.from_pretrained(base,str(adapter),is_trainable=False).eval()
    assert all(p.device.type=='cuda' and not p.requires_grad for p in model.parameters())
    path=adapter/'adapter_model.safetensors'
    saved=load_file(str(path))
    restored=get_peft_model_state_dict(model)
    assert saved.keys()==restored.keys() and saved
    assert all(torch.isfinite(t).all() and torch.equal(t,restored[k].detach().cpu().to(t.dtype)) for k,t in saved.items())
    assert any(t.count_nonzero() for k,t in saved.items() if 'lora_B' in k)
    info=dict(model=name,adapter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              adapter_parameters=sum(p.numel() for p in saved.values()),tensors=len(saved),
              adapter_bytes=path.stat().st_size,verified=True,nf4=nf4)
    write('outputs/metrics/'+key+'_reload.json',info)
    print('RELOAD',info,flush=True)
    return tok,model,info

def context(model,mode):
    return model.disable_adapter() if mode=='base' else contextlib.nullcontext()

@torch.inference_mode()
def generate(tok,model,mode,question,limit):
    x=tok.apply_chat_template([{'role':'user','content':question}],tokenize=True,return_dict=True,
                              add_generation_prompt=True,return_tensors='pt')
    x={k:v.cuda() for k,v in x.items()}
    with context(model,mode):
        torch.cuda.synchronize()
        start=time.monotonic()
        out=model.generate(**x,max_new_tokens=limit,do_sample=False,repetition_penalty=1.08,
                          use_cache=True,pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        elapsed=time.monotonic()-start
    tail=out[0,x['input_ids'].shape[1]:]
    ans=tok.decode(tail,skip_special_tokens=True).strip()
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])
    return dict(answer=ans,seconds=elapsed,tokens=int(tail.numel()),hit_limit=len(tail)==limit and int(tail[-1]) not in stops)

@torch.inference_mode()
def heldout(key, tok, model, modes, info):
    file=Path(f'outputs/evaluation/{key}_heldout.json')
    if file.exists():
        old=read(file)
        assert old['adapter_sha256']==info['adapter_sha256'] and old['rows']==64
        return
    rows=read('data/sft/sft_v2_test.json')
    assert len(rows)==64
    nll=dict.fromkeys(modes,0.)
    tokens=0
    per_item=[]
    for row in rows:
        msgs=row['messages']
        ids=tok.apply_chat_template(msgs,tokenize=True)
        prompt=tok.apply_chat_template(msgs[:-1],tokenize=True,add_generation_prompt=True)
        assert ids[:len(prompt)]==prompt and len(ids)>len(prompt)
        labels=torch.tensor([ids],device='cuda')
        full=labels.clone()
        labels[:,:len(prompt)]=-100
        count=len(ids)-len(prompt)
        item=dict(id=row['id'],tokens=count)
        for mode in modes:
            with context(model,mode):
                loss=model(input_ids=full,labels=labels,use_cache=False).loss.item()
            assert math.isfinite(loss)
            nll[mode]+=loss*count
            item[mode]=loss
        tokens+=count
        per_item.append(item)
    write(file,dict(**info,rows=len(rows),answer_tokens_including_eos=tokens,per_item=per_item,
          mean_answer_token_loss={k:v/tokens for k,v in nll.items()}))
    print('HELDOUT',tokens,nll,flush=True)

def main(key):
    # Reconstruct the archived per-item losses once, under the queue GPU lock.
    # A short-lived process frees all CUDA allocations before the next model.
    if key.startswith('qwen_') and not Path('outputs/evaluation/deepseek_nf4_heldout.json').exists():
        with open('logs/holdout_audit.log','a') as log:
            probe=subprocess.run([sys.executable,'-u','src/holdout_audit.py','--recover'],
                                 stdout=log,stderr=subprocess.STDOUT)
        if probe.returncode:print('Supplementary loss recovery failed. See logs/holdout_audit.log',flush=True)
    tok,model,info=load(key)
    modes=['base','qlora' if info['nf4'] else 'lora']
    qs=read('data/evaluation/test_questions.json')
    # Matched latency probe on every pair, including the archived NF4 adapter.
    speed=Path(f'outputs/metrics/{key}_speed.json')
    if not speed.exists():
        generate(tok,model,'base',qs[0]['question'],4)
        timing=[]
        for i in (2,16,51):
            for mode in (modes if i!=16 else modes[::-1]):
                torch.cuda.reset_peak_memory_stats()
                item=generate(tok,model,mode,qs[i]['question'],32)
                timing.append(dict(mode=mode,id=qs[i]['id'],peak_mib=torch.cuda.max_memory_allocated()/2**20,**item))
                print('SPEED',mode,qs[i]['id'],item['tokens'],round(item['seconds'],3),flush=True)
        write(speed,dict(**info,limit=32,results=timing))
    assert read(speed)['adapter_sha256']==info['adapter_sha256']
    if key=='deepseek_nf4':
        return
    heldout(key,tok,model,modes,info)
    with open('logs/holdout_audit.log','a') as log:
        audit=subprocess.run([sys.executable,'-u','src/holdout_audit.py'],stdout=log,stderr=subprocess.STDOUT)
    if audit.returncode:print('Supplementary overlap audit failed. See logs/holdout_audit.log',flush=True)
    corpus=norm('\n'.join(p.read_text('utf-8-sig') for p in sorted(Path('data/raw/cbeta').glob('T*.txt'))))
    for count,questions,limit in [(52,qs,128),(30,read('data/evaluation/official_30_questions.json'),192)]:
        assert len(questions)==count
        path=Path(f'outputs/evaluation/{key}_{count}.json')
        result=read(path) if path.exists() else dict(**info,questions=count,system_prompt_file=None,
                    generation=dict(do_sample=False,repetition_penalty=1.08,max_new_tokens=limit),results=[])
        assert result['adapter_sha256']==info['adapter_sha256']
        for idx,row in enumerate(questions):
            if idx<len(result['results']):
                assert result['results'][idx]['question']==row['question']
                continue
            pair={}
            for mode in modes:
                item=generate(tok,model,mode,row['question'],limit)
                ans=item['answer']
                quotes=re.findall(r'[「『"“]([^」』"”]{8,})[」』"”]',ans)
                item['quoted_spans']=[dict(text=x,exact_source_match=norm(x) in corpus) for x in quotes
                                      if re.search(r'[\u3400-\u9fff]{4}',x)]
                item['citation_mentioned']=bool(re.search(r'《[^》]{1,32}》|[「『“]',ans) or
                         (count==52 and re.search(r'【經文依據】|【经典依据】',ans)))
                pair[mode]=item
            result['results'].append(dict(**row,models=pair))
            write(path,result)
            print('EVALUATED',key,idx+1,count,row['id'],flush=True)

if __name__=='__main__':
    main(sys.argv[1])

