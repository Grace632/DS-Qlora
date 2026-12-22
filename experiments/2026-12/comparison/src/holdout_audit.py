"""Audit exact overlap and report answer-token NLL excluding whole affected seed families."""
import math, re, sys
from pathlib import Path
from compare import OUT, KEYS, read, check_inputs, artifacts, save, dump, sheet

def norm(text):
    return re.sub(r'\s+', '', text or '')

def audit():
    check_inputs()
    tr,va,te = [read('data/sft/'+s+'.json') for s in ('sft_5k_train','sft_v2_validation','sft_v2_test')]
    assert [len(d) for d in [tr,va,te]] == [5000,63,64]
    def messages(rows,i):
        return {norm(x['messages'][i]['content']) for x in rows}
    questions=messages(tr,0)
    answers=messages(tr,1)
    corpus='\0'.join(answers)
    seeds={x['seed_id'] for x in tr if x.get('seed_id')}
    from_deepseek=sum(x.get('authorship','').startswith('DeepSeek-V2-Lite-Chat') for x in tr)
    lines=['# 数据重叠与留出集复核','',
        f'训练集 {len(tr)} 条，其中 {from_deepseek} 条（{from_deepseek/len(tr):.1%}）标记为 DeepSeek-V2-Lite-Chat 生成。两个模型使用同一批数据，回答风格可能偏向生成训练数据的模型。跨模型判断应结合原典和课程题逐条审阅。','',
        '|集合|条数|整题重复|完整回答重复|seed_id 与训练集重合的记录|引文在训练回答中出现的记录|涉及的题组|',
        '|---|---:|---:|---:|---:|---:|---|']
    detail={}
    for name, rows in [('验证集',va),('留出集',te)]:
        hits=[x for x in rows if norm(x.get('quote')) and norm(x['quote']) in corpus]
        groups=sorted({x['seed_id'] for x in hits})
        info=dict(rows=len(rows),question_overlap=sum(norm(x['messages'][0]['content']) in questions for x in rows),
             answer_overlap=sum(norm(x['messages'][1]['content']) in answers for x in rows),
             seed_overlap=sum(x['seed_id'] in seeds for x in rows),
             quote_hit_ids=[x['id'] for x in hits],excluded_seeds=groups)
        detail[name]=info
        lines.append(f"|{name}|{len(rows)}|{info['question_overlap']}|{info['answer_overlap']}|{info['seed_overlap']}|{len(hits)}|{', '.join(groups) or '无'}|")
    for name,filename in [('自建题','test_questions'),('课程题','official_30_questions')]:
        qs=read('data/evaluation/'+filename+'.json')
        count=sum(norm(x['question']) in questions for x in qs)
        detail[name]=dict(rows=len(qs),question_overlap=count)
        lines.append(f'|{name}|{len(qs)}|{count}|—|—|—|—|')
    omit=set(detail['留出集']['excluded_seeds'])
    mask={x['id'] for x in te if x['seed_id'] not in omit}
    dump('overlap.json',detail)
    lines+=['','忽略空白后，将整题、整答分别与训练集逐条比对。引文按非空 quote 字段全文在训练回答中查找，保留原有标点与繁简体。未命中不代表语义未见。部分自动生成的训练数据没有 seed_id，题组检查只覆盖带该字段的记录。','',
        '## 去掉重合引文所在题组后，微调效果是否保留','',
        f'主实验固定使用全部 {len(te)} 条。补充分析排除 {", ".join(sorted(omit))} 题组的全部 {len(te)-len(mask)} 条记录，保留 {len(mask)} 条。每个子集按答案词元数重新加权。负差值表示微调后对参考答案的平均损失下降。','',
        '|模型|样本数|基座 NLL|微调 NLL|微调减基座|损失下降的样本数|',
        '|---|---:|---:|---:|---:|---:|']
    stats=[]
    for key in KEYS:
        name=('DeepSeek' if key.startswith('deepseek') else 'Qwen-MoE')+(' QLoRA' if key.endswith('nf4') else ' LoRA')
        path=OUT/'evaluation'/f'{key}_heldout.json'
        mode='qlora' if key.endswith('nf4') else 'lora'
        if not path.exists():
            lines.append(f'|{name}|待逐题评测|—|—|—|—|')
            continue
        record=read(path)
        assert record['adapter_sha256']==read(OUT/'metrics'/f'{key}_reload.json')['adapter_sha256']
        items=record['per_item']
        assert [x['id'] for x in items]==[x['id'] for x in te]
        for subset in (items,[x for x in items if x['id'] in mask]):
            tokens=sum(x['tokens'] for x in subset)
            b,a=[sum(x[k]*x['tokens'] for x in subset)/tokens for k in ('base',mode)]
            assert math.isfinite(a+b)
            if subset is items:
                ref=read(artifacts(key)[1])
                assert ref['answer_tokens_including_eos']==tokens
                for k,v in zip(('base',mode),(b,a)):
                    assert abs(ref['mean_answer_token_loss'][k]-v)<1e-4, (key,k,v)
            wins=sum(x[mode]<x['base'] for x in subset)
            n=len(subset)
            stats.append(dict(pair=key,rows=n,tokens=tokens,base=b,adapted=a,delta=a-b,improved=wins))
            lines.append(f'|{name}|{n}|{b:.4f}|{a:.4f}|{a-b:+.4f}|{wins}/{n}|')
    if stats:sheet('sensitivity.csv',stats)
    lines+=['','DeepSeek QLoRA 原记录仅保存总体损失，补测逐题值后才列入表格。补测的总体损失须与原始记录相差小于 0.0001。此表用于检查单个模型的变化，分词器不同的两种模型不按 NLL 排名。题组内样本存在关联，不能视为独立重复试验。']
    save('sensitivity.md','\n'.join(lines)+'\n')
    print('AUDIT',len(stats),'rows',len(mask),'retained',flush=True)

def recover():
    check_inputs()
    from pair_eval import load,heldout
    key='deepseek_nf4'
    tok,model,info=load(key)
    assert info['adapter_sha256']==read('configs/inputs.json')['checkpoints/adapter_final/adapter_model.safetensors']
    heldout(key,tok,model,['base','qlora'],info)

if __name__=='__main__':
    if '--recover' in sys.argv:recover()
    audit()
