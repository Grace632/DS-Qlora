"""Short, sequential, single-GPU speed check. Does not touch original timings or training."""
import datetime as dt
import fcntl,os,sys,subprocess as sp,json,hashlib
from pathlib import Path
from compare import KEYS,OUT,read,check_inputs,dump
def sample():
    pids=sp.check_output(['nvidia-smi','--id=0','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    others=[int(i) for i in pids.split() if i.isdecimal() and int(i)!=os.getpid()]
    return {'utc':dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),'other_gpu_processes':len(others)}

def probe(key):
    import pair_eval as ev
    import torch
    data=read('data/evaluation/test_questions.json')
    # The reload check is repeated in memory. Keep the original audit file byte-for-byte.
    def audit(path,info):
        assert read(path)==info
    ev.write=audit
    start=sample()
    assert start['other_gpu_processes']==0
    tokenizer,model,info=ev.load(key)
    modes=['base','qlora' if key.endswith('nf4') else 'lora']
    for m in modes:ev.generate(tokenizer,model,m,data[0]['question'],8)
    tests=[]
    checkpoints=[start]
    for i in (2,16,51):
        for mode in (modes[::-1] if i==16 else modes):
            checkpoints.append(sample())
            if checkpoints[-1]['other_gpu_processes']:raise RuntimeError('GPU shared, speed check deferred')
            x=ev.generate(tokenizer,model,mode,data[i]['question'],32)
            checkpoints.append(sample())
            if checkpoints[-1]['other_gpu_processes']:raise RuntimeError('GPU shared, speed check deferred')
            tests.append(dict(id=data[i]['id'],mode=mode,**x))
    prev=read(OUT/'metrics'/f'{key}_speed.json')['results']
    match=sum(a['id']==b['id'] and a['mode']==b['mode'] and a['answer']==b['answer'] for a,b in zip(tests,prev))
    report=dict(**info,results=tests,checkpoints=checkpoints,matched_prior=match)
    dump('metrics/'+key+'_isolated.json',report)
    print(key,match,'matches',[(x['mode'],x['id'],round(x['seconds'],3)) for x in tests],flush=True)

def run():
    lock=open('.gpu.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(OUT/'status.json')['state']=='complete'
    check_inputs()
    for key in KEYS:
        if sample()['other_gpu_processes']:raise RuntimeError('GPU shared, speed check deferred')
        sp.run([sys.executable,'-u',__file__,key],check=True,env={**os.environ,'OMP_NUM_THREADS':'6','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
    print('COMPLETED',flush=True)

if __name__=='__main__':
    if len(sys.argv)>1:probe(sys.argv[1])
    else:run()
