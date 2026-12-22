"""Serial GPU queue. Run from the experiment directory in the project Python environment."""
import datetime as dt
import fcntl,json,os,subprocess as sp,sys,time,traceback
from pathlib import Path
from compare import summarize,read,check_inputs,artifacts,KEYS,dump

os.environ.update(OMP_NUM_THREADS='6',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
if not __debug__:raise RuntimeError('Assertions must be enabled')
PY=sys.executable
# Training includes optimizer and activation allocations. Allow extra room for the desktop GPU.
NEED={'deepseek_bf16':45056,'qwen_bf16':41984,'qwen_nf4':18944,'deepseek_nf4':17920}
ORDER=['deepseek_bf16','qwen_bf16','qwen_nf4','deepseek_nf4']

def now():return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
def status(state,**fields):
    obj=dict(time_utc=now(),pid=os.getpid(),state=state,**fields)
    dump('status.json',obj)
    print(json.dumps(obj,ensure_ascii=False),flush=True)

def getgpu():
    line=sp.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free,utilization.gpu,temperature.gpu',
                          '--format=csv,noheader,nounits'],text=True).strip()
    return dict(zip(['free_mib','use_percent','temperature_c'],map(int,line.split(','))))

def start(cmd,log):
    with Path(log).open('a') as f:
        print(now(),*cmd,file=f,flush=True)
        sp.run(cmd,stdout=f,stderr=sp.STDOUT,check=True)

def preflight():
    check_inputs()
    for key in ORDER[:-1]:
        p=Path(f'logs/check_{key}.log')
        def ok():
            if not p.exists():return False
            checks=[json.loads(line[11:]) for line in p.read_text(errors='replace').splitlines() if line.startswith('DATA_CHECK ')]
            return [v['rows'] for v in checks[-2:]]==[5000,63] and all(
                v['native_template_match'] and v['no_truncation'] and v['assistant_only_labels'] for v in checks[-2:])
        if not ok():
            start([PY,'-u','src/train.py','--config',f'configs/{key}.yaml','--check-data'],p)
        assert ok()
    assert (Path('archive/checkpoints/adapter_final/adapter_config.json')).is_file()

def done(k):
    return (Path('outputs/metrics')/(k+'_speed.json')).is_file() and all(p.exists() for p in artifacts(k)) and all(
        len(read(p)['results'])==n for p,n in zip(artifacts(k)[2:],(52,30)))

def run_pair(k):
    check_inputs()
    if k!='deepseek_nf4':
        p=artifacts(k)[0]
        out=Path('checkpoints')/k
        if not (p.exists() and read(p)['adapter_saved'] and (out/'adapter_model.safetensors').exists()):
            if out.exists() and any(out.iterdir()):
                raise FileExistsError(f'Partial previous run preserved in {out}')
            status('training',key=k,gpu=getgpu())
            start([PY,'-u','src/train.py','--config',f'configs/{k}.yaml'],f'logs/train_{k}.log')
        a=read(p)
        assert a['adapter_saved'] and a['training']['optimizer_steps']==1250
    status('evaluating',key=k,gpu=getgpu())
    start([PY,'-u','src/pair_eval.py',k],f'logs/eval_{k}.log')
    assert done(k)

def available(lock):
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:return False
    return True

def main():
    singleton=open('.queue.lock','a')
    if not available(singleton):return
    status('preflight')
    preflight()
    failures={}
    download_count=0
    finished=summarize()
    previous=None
    gpu_lock=open('.gpu.lock','a')
    while True:
        ready=Path('outputs/metrics/qwen_ready').exists()
        if not ready:
            with open('.fetch.lock','a') as dl:
                if available(dl) and not Path('outputs/metrics/qwen_ready').exists():
                    if download_count<3:
                        with open('logs/fetch.log','a') as log:
                            sp.Popen([PY,'-u','src/fetch_moe.py'],stdout=log,stderr=sp.STDOUT,
                                     stdin=sp.DEVNULL,pass_fds=(dl.fileno(),))
                        download_count+=1
                    else:
                        failures['qwen_nf4']=failures['qwen_bf16']='Qwen download failed. Inspect logs/fetch.log'
        complete=[k for k in KEYS if done(k)]
        if previous!=complete:
            finished=summarize()
            previous=complete
        pending=[k for k in ORDER if k not in complete and k not in failures]
        if not pending:
            assert failures or set(finished)==set(KEYS)
            status('failed' if failures else 'complete',complete=complete,failures=failures)
            return
        gpu=getgpu()
        selected=next((k for k in pending if (ready or k.startswith('deepseek')) and gpu['free_mib']>=NEED[k]),None)
        if selected and available(gpu_lock):
            try:
                if getgpu()['free_mib']>=NEED[selected] and not done(selected):
                    run_pair(selected)
            except Exception as err:
                traceback.print_exc()
                failures[selected]=str(err)
                dump('failures.json',failures)
            finally:
                fcntl.flock(gpu_lock,fcntl.LOCK_UN)
            time.sleep(4)
        else:
            folder=Path('models/Qwen1.5-MoE-A2.7B-Chat')
            status('waiting',complete=complete,paired_results=finished,pending=pending,failures=failures,
                   gpu=gpu,needed_mib=NEED,qwen_verified=ready,
                   downloaded_bytes=sum(p.stat().st_size for p in folder.glob('*') if p.is_file()),
                   expected_bytes=sum(x['Size'] for x in read('outputs/metrics/qwen_files.json')))
            time.sleep(60)

if __name__=='__main__':
    try:main()
    except Exception as err:
        status('error',error=str(err))
        raise

