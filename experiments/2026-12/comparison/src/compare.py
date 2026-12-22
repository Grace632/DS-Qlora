"""Summarize only fully paired runs. Keep the exact prompts and answers for blinded review."""
from pathlib import Path
import csv,hashlib,io,json,math,random,re
from citation_metrics import scan_citations, answer_metrics, WORKS, normalize
from analyze_evaluation import ABSTENTION_MARKERS

OUT=Path('outputs')
KEYS=['deepseek_nf4','deepseek_bf16','qwen_nf4','qwen_bf16']
def read(p):return json.loads(Path(p).read_text('utf8'))
def save(p,s):
    p=OUT/p
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(s,encoding='utf8')
    tmp.replace(p)
def dump(p,s):save(p,json.dumps(s,ensure_ascii=False,indent=2)+'\n')
def sheet(p,rows):
    if not rows:return
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    save(p,'\ufeff'+stream.getvalue())
def check_inputs():
    for filename,sha in read('configs/inputs.json').items():
        target=Path(filename) if filename.startswith('data/') else Path('archive')/filename
        assert hashlib.sha256(target.read_bytes()).hexdigest()==sha,filename
    raw=Path('data/raw/cbeta')
    for book in read(raw/'sources.json').values():
        for name,sha in book['files'].items():
            assert hashlib.sha256((raw/name).read_bytes()).hexdigest()==sha,name
def artifacts(k):
    if k=='deepseek_nf4':
        a=Path('archive/outputs')
        return [a/'metrics/adapter_final_training.json',a/'evaluation/heldout_final.json',
                a/'evaluation/base_vs_final.json',a/'evaluation/official30_base_vs_final.json']
    return [OUT/f'metrics/{k}_training.json',OUT/f'evaluation/{k}_heldout.json',
            OUT/f'evaluation/{k}_52.json',OUT/f'evaluation/{k}_30.json']
def rate(n,d):return f'{n}/{d}' if d else '无片段'
def summarize():
    check_inputs()
    corpus={w:'\x00'.join(normalize(p.read_text('utf-8-sig')) for p in sorted(Path('data/raw/cbeta').glob(w+'_*.txt'))) for w in WORKS}
    questions=[read('data/evaluation/'+name+'.json') for name in ('test_questions','official_30_questions')]
    results=[];audit={};answers=[];training=[];finished=[]
    for k in KEYS:
        paths=artifacts(k)
        if not all(p.is_file() for p in paths):continue
        train,held,q52,q30=map(read,paths)
        if any(len(z['results'])<n for z,n in [(q52,52),(q30,30)]):continue
        assert train['adapter_saved'] and held['rows']==64
        t=train['training']
        assert t['base_frozen_and_sampled_values_unchanged'] and t['optimizer_steps']==t['parameter_update_steps']==t['nonzero_gradient_steps']==1250
        assert train['train_rows']==5000 and train['validation_rows']==63 and train['checked_microbatches']==2500
        for q,qs,limit in zip((q52,q30),questions,(128,192)):
            assert q['system_prompt_file'] is None and q['generation']['do_sample'] is False
            assert q['generation']['max_new_tokens']==limit and q['generation']['repetition_penalty']==1.08
            assert [(x['id'],x['question']) for x in qs]==[(x['id'],x['question']) for x in q['results']]
        reload_path=OUT/f'metrics/{k}_reload.json'
        adapter=read(reload_path) if reload_path.exists() else {}
        if k!='deepseek_nf4':
            assert adapter['verified'] and all(x['adapter_sha256']==adapter['adapter_sha256'] for x in (q52,q30,held))
        speed_file=OUT/f'metrics/{k}_speed.json'
        speed=read(speed_file)['results'] if speed_file.exists() else []
        label=('DeepSeek' if k.startswith('deepseek') else 'Qwen-MoE')+(' NF4' if k.endswith('nf4') else ' BF16')
        training.append(dict(pair=k,name=label,steps=t['optimizer_steps'],loss=train['trainer_metrics']['train_loss'],
                       validation=[v['loss'] for v in t['validation_losses']],minutes=train['trainer_metrics']['train_runtime']/60,
                       peak_gib=t['peak_allocated_mib']/1024,params=adapter.get('adapter_parameters'),size=adapter.get('adapter_bytes')))
        for mode in ('base','qlora' if k.endswith('nf4') else 'lora'):
            nll=held['mean_answer_token_loss'][mode]
            assert math.isfinite(nll)
            timings=[x for x in speed if x['mode']==mode]
            tokps=sum(x['tokens'] for x in timings)/sum(x['seconds'] for x in timings) if timings else None
            title=label+' '+{'base':'基座','qlora':'QLoRA','lora':'LoRA'}[mode]
            row=dict(pair=k,mode=mode,name=title,nll=nll,ppl=math.exp(nll),tokens_per_s=tokps)
            for test in (q52,q30):
                data=test['results']
                num=len(data)
                m=answer_metrics(data,mode)
                a=scan_citations(data,mode,corpus)
                audit[f'{k}_{mode}_{num}']=a
                counts=a['explicit']
                for attr in ('mean_answer_characters','citation_marker_rate','quoted_spans','exact_source_match_spans'):
                    row[f'{attr}_{num}']=m[attr]
                for attr in ('total','exact_in_cited','exact_in_other','not_found','unknown_title'):
                    row[f'explicit_{attr}_{num}']=counts.get(attr,0)
                vals=[x['models'][mode]['answer'] for x in data]
                row[f'title_{num}']=sum(bool(re.search(r'《[^》]{1,32}》',x)) for x in vals)
                row[f'empty_{num}']=sum(not x.strip() for x in vals)
                if num==52:
                    row['hedge_6']=sum(not x['expected_answerable'] and any(z in y for z in ABSTENTION_MARKERS) for x,y in zip(data,vals))
                for x,y in zip(data,vals):
                    answers.append(dict(group=title,id=x['id'],category=x['category'],question=x['question'],answer=y))
            results.append(row)
        finished.append(k)
    sheet('comparison.csv',results);sheet('answers.csv',answers)
    dump('comparison.json',dict(finished=finished,results=results,training=training))
    dump('citation_details.json',audit)
    lines=['# DeepSeek 与 Qwen-MoE 的 LoRA 对照实验','',
           f'已完成 {len(results)}/8 组配对问答和留出评测。仅列出训练记录、64 条留出损失及两套问答均已齐全的模型。','',
           '训练使用同一批 5,000 条样本和 63 条验证样本。两轮训练，有效批量 8，学习率 0.0001，LoRA 秩 8。两种基座分别使用原生对话模板，均在注意力投影上训练。','',
           '|组别|NLL|困惑度|52 题含书名号|52 题引号片段匹配|52 题显式引文归属匹配|30 题引号片段匹配|保留措辞|词元/秒|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        sp=r['tokens_per_s']
        lines.append('|{}|{:.4f}|{:.2f}|{}/52|{}|{}|{}|{}/6|{}|'.format(r['name'],r['nll'],r['ppl'],r['title_52'],
            rate(r['exact_source_match_spans_52'],r['quoted_spans_52']),rate(r['explicit_exact_in_cited_52'],r['explicit_total_52']),
            rate(r['exact_source_match_spans_30'],r['quoted_spans_30']),r['hedge_6'],f'{sp:.2f}' if sp else '待测'))
    lines+=['','## 训练资源','','|模型及精度|参数更新步数|验证损失（两轮）|峰值分配 GiB|分钟|可训练参数|适配器 MB|','|---|---:|---:|---:|---:|---:|---:|']
    for t in training:
        lines.append('|{}|{}|{}|{:.2f}|{:.1f}|{}|{}|'.format(t['name'],t['steps'],' / '.join(f'{v:.4f}' for v in t['validation']),t['peak_gib'],t['minutes'],t['params'] or '待核',round(t['size']/1e6,2) if t['size'] else '待核'))
    lines+=['','## 对照分析','']
    for b,r in zip(results[::2],results[1::2]):
        lines.append(f"- {r['name']} 相对同精度基座，留出 NLL 变化 {(r['nll']/b['nll']-1):+.1%}，自建题平均回答长度从 {b['mean_answer_characters_52']} 字变为 {r['mean_answer_characters_52']} 字。")
    bykey={x['pair']:x for x in training}
    adapted={x['pair']:x for x in results if x['mode']!='base'}
    for model in ('deepseek','qwen'):
        f,n=model+'_bf16',model+'_nf4'
        if f in bykey and n in bykey:
            lines.append(f"- {model} 的 QLoRA 相对 BF16 LoRA，峰值分配显存变化 {(bykey[n]['peak_gib']/bykey[f]['peak_gib']-1):+.1%}，留出 NLL 差值 {adapted[n]['nll']-adapted[f]['nll']:+.4f}。")
    for prec in ('nf4','bf16'):
        d,q='deepseek_'+prec,'qwen_'+prec
        if d in adapted and q in adapted:
            lines.append(f"- {prec.upper()} 微调后，DeepSeek 与 Qwen-MoE 分别在 {adapted[d]['title_52']} 和 {adapted[q]['title_52']} 条自建回答中使用书名号。需要逐条核对这些引文能否支持结论。")
    lines+=['','## 读数限制','',
       'DeepSeek NF4 的训练及回答复用 12 月 21 日两轮实测。速度另用 E003、E017、E052 三题单条贪心生成各最多 32 个词元。共享 GPU 负载随时间变化，耗时只描述当次运行。两模型分词器及模板不同，NLL 和困惑度只在同一模型内比较。','',
       '显式引文只统计可识别书名后紧跟“原文”或“经文”与冒号的文本。带引号片段和显式引文可能重合。逐字查找忽略空白，未匹配可能涉及文字版本、标点或截断。保留措辞只检测词表，不能推断正确拒答。流畅度、事实准确性及实际帮助程度需逐题审阅。']
    if len(results)==8:
        rng=random.Random(42);rng.shuffle(answers)
        sheet('review_blind.csv',[dict(sample=i,question=x['question'],answer=x['answer'],accuracy='',grounding='',relevance='',logic='',clarity='',usefulness='',notes='') for i,x in enumerate(answers,1)])
        sheet('review_key.csv',[dict(sample=i,group=x['group'],id=x['id']) for i,x in enumerate(answers,1)])
    save('comparison.md','\n'.join(lines)+'\n')
    print('COMPLETE PAIRS',finished,flush=True)
    return finished

if __name__=='__main__':summarize()

