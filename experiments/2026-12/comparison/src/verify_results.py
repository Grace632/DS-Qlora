"""Recalculate the published aggregates, verify the paired outputs, and check the blinded key. CPU only."""
import csv,hashlib,math,json,struct,sys
from pathlib import Path
from collections import Counter
from compare import check_inputs,artifacts,read,OUT,KEYS
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def table(p):
    with (OUT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def run(partial=False):
    assert __debug__
    check_inputs()
    summary=read(OUT/'comparison.json')
    finished=summary['finished']
    if not partial:assert set(finished)==set(KEYS) and read(OUT/'status.json')['state']=='complete'
    scored={(r['pair'],r['mode']):r for r in summary['results']}
    answers=table('answers.csv')
    index={(r['group'],r['id']):r['answer'] for r in answers}
    assert len(answers)==len(index)==len(finished)*164
    refs=read('data/sft/sft_v2_test.json')
    ids=[r['id'] for r in refs]
    seeds={r['id']:r['seed_id'] for r in refs}
    omit=set(read(OUT/'overlap.json')['留出集']['excluded_seeds'])
    checks=table('sensitivity.csv')
    common=None
    review={}
    for key in finished:
        train,held,q52,q30=map(read,artifacts(key))
        t=train['training']; c=train['config']
        assert train['train_rows']==5000 and train['validation_rows']==63 and train['adapter_saved']
        config={k:c[k] for k in ('seed','num_train_epochs','cutoff_len','lora_rank','bf16','optim',
            'warmup_ratio','lr_scheduler_type','per_device_train_batch_size','gradient_accumulation_steps',
            'lora_alpha','lora_dropout','learning_rate')}
        if common is None:common=config
        assert config==common
        assert (c.get('quantization_bit')==4)==key.endswith('nf4')
        assert train['checked_microbatches']==2500
        assert t['parameter_update_steps']==t['optimizer_steps']==t['nonzero_gradient_steps']==1250
        assert t['base_frozen_and_sampled_values_unchanged']
        assert [x['step'] for x in t['validation_losses']]==[625,1250]
        assert all(math.isfinite(x['loss']) for x in t['losses']+t['validation_losses'])
        p=Path('archive/checkpoints/adapter_final' if key=='deepseek_nf4' else 'checkpoints/'+key)
        a=p/'adapter_model.safetensors'
        assert read(p/'adapter_config.json')['r']==c['lora_rank']
        reload=read(OUT/'metrics'/f'{key}_reload.json')
        speed=read(OUT/'metrics'/f'{key}_speed.json')
        assert reload['verified'] and reload['adapter_sha256']==sha(a)==speed['adapter_sha256']
        with a.open('rb') as stream:
            size=struct.unpack('<Q',stream.read(8))[0]
            header=json.loads(stream.read(size))
            header.pop('__metadata__',None)
            assert max(x['data_offsets'][1] for x in header.values())+8+size==a.stat().st_size
            assert len(header)==reload['tensors'] and all('lora_' in k for k in header)
            assert sum(math.prod(x['shape']) for x in header.values())==reload['adapter_parameters']
        raw=read(OUT/'evaluation'/f'{key}_heldout.json')
        assert raw['adapter_sha256']==sha(a) and [x['id'] for x in raw['per_item']]==ids
        alt='qlora' if key.endswith('nf4') else 'lora'
        for mode in ('base',alt):
            data=scored[key,mode]
            assert len([x for x in speed['results'] if x['mode']==mode])==3
            for excluded in [set(),omit]:
                items=[x for x in raw['per_item'] if seeds[x['id']] not in excluded]
                nll=math.fsum(x['tokens']*x[mode] for x in items)/sum(x['tokens'] for x in items)
                audit=next(x for x in checks if x['pair']==key and int(x['rows'])==len(items))
                assert abs(nll-float(audit['base' if mode=='base' else 'adapted']))<1e-8
                if not excluded:
                    assert abs(nll-data['nll'])<0.0001
                    assert abs(math.exp(data['nll'])-data['ppl'])<1e-7
            for obj,filename,limit in ((q52,'test_questions',128),(q30,'official_30_questions',192)):
                qs=read('data/evaluation/'+filename+'.json')
                assert obj['generation']['max_new_tokens']==limit and not obj['generation']['do_sample']
                assert obj['generation']['repetition_penalty']==1.08 and not obj['system_prompt_file']
                if key!='deepseek_nf4':assert obj['adapter_sha256']==sha(a)
                assert len(qs)==len(obj['results'])
                for row,q in zip(obj['results'],qs):
                    assert q['id']==row['id'] and q['question']==row['question']
                    assert row['models'][mode]['answer']==index[data['name'],q['id']]
        review[key]={'sha256':sha(a),'tensors':len(header),'samples':len(ids),'answers':164,
            'best_epoch':min(t['validation_losses'],key=lambda x:x['loss'])['step']//625}
    if len(finished)==4:
        blind=table('review_blind.csv')
        key=table('review_key.csv')
        assert len(blind)==len(key)==len(index)
        assert set(index)=={(x['group'],x['id']) for x in key}
        for q,r in zip(blind,key):
            assert q['sample']==r['sample'] and q['answer']==index[r['group'],r['id']]
    result=dict(checked=review,config=common,answers=len(index),complete=len(finished)==4)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n','utf8')
    print(f'Verified {len(finished)} model pairs and {len(index)} answers')
if __name__=='__main__':run('--partial' in sys.argv)
