"""Download public Qwen-MoE safetensors from ModelScope, resuming partial files."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests,json,hashlib,time
model='Qwen/Qwen1.5-MoE-A2.7B-Chat'
folder=Path('models')/model.split('/')[-1]
folder.mkdir(parents=True,exist_ok=True)
manifest=Path('outputs/metrics/qwen_files.json')
if not manifest.exists():
    response=requests.get('https://modelscope.cn/api/v1/models/'+model+'/repo/files?Revision=master&Recursive=true',timeout=30)
    response.raise_for_status()
    files=[{k:item[k] for k in ('Path','Sha256','Size','Revision')} for item in response.json()['Data']['Files'] if item['Path'].endswith(('.json','.txt','.safetensors','.md')) or item['Path']=='LICENSE']
    assert sum(x['Path'].endswith('.safetensors') for x in files)==8
    manifest.write_text(json.dumps(files,indent=2))
files=json.loads(manifest.read_text())
def valid(p,entry):
    if not p.exists() or p.stat().st_size!=entry['Size']:return False
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==entry['Sha256']
def fetch(entry):
    name=entry['Path']
    assert name==Path(name).name
    p=folder/name
    if valid(p,entry):return
    part=folder/(name+'.part')
    for i in range(12):
        try:
            n=part.stat().st_size if part.exists() else 0
            if n>=entry['Size']:
                if valid(part,entry):part.replace(p);return
                part.unlink();n=0
            url='https://modelscope.cn/models/'+model+'/resolve/master/'+name
            with requests.get(url,stream=True,timeout=(15,75),headers={'Range':f'bytes={n}-'} if n else {}) as r:
                r.raise_for_status()
                if r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {n}-')
                with part.open('ab' if n and r.status_code==206 else 'wb') as f:
                    for b in r.iter_content(1024*1024): f.write(b)
            if not valid(part,entry):raise ValueError('incomplete or wrong checksum')
            part.replace(p)
            print('verified',name,entry['Size'],flush=True)
            return
        except Exception as exc:
            print('retry',name,i,type(exc).__name__,str(exc)[:42],flush=True)
            time.sleep(min(30,2+i*3))
    raise RuntimeError(name)
with ThreadPoolExecutor(4) as ex:list(ex.map(fetch,sorted(files,key=lambda x:x['Size'])))
assert all((folder/i['Path']).stat().st_size==i['Size'] for i in files)
Path('outputs/metrics/qwen_ready').write_text('files verified\n')
print('VERIFIED ALL',sum(x['Size'] for x in files))

