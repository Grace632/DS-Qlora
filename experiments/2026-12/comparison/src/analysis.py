"""Compute paired contrasts and generate the supplementary results from verified records."""
from compare import read, sheet, KEYS, artifacts
from verify_results import run, table
from pathlib import Path
import math
from collections import Counter
import re

def build():
    run()
    d=read('outputs/comparison.json')
    train={t['pair']:t for t in d['training']}
    fit={r['pair']:r for r in d['results'] if r['mode']!='base'}
    base={r['pair']:r for r in d['results'] if r['mode']=='base'}
    seeds={r['id']:r['seed_id'] for r in read('data/sft/sft_v2_test.json')}
    scores={k:read(f'outputs/evaluation/{k}_heldout.json')['per_item'] for k in KEYS}
    noms={'deepseek_nf4':'DeepSeek QLoRA','deepseek_bf16':'DeepSeek LoRA',
          'qwen_nf4':'Qwen-MoE QLoRA','qwen_bf16':'Qwen-MoE LoRA'}
    speed=[]
    for k in KEYS:
        test=read(f'outputs/metrics/{k}_isolated.json')
        assert test['adapter_sha256']==read(f'outputs/metrics/{k}_reload.json')['adapter_sha256']
        assert test['matched_prior']==6 and all(t['other_gpu_processes']==0 for t in test['checkpoints'])
        for mode in ['base',fit[k]['mode']]:
            samples=[x for x in test['results'] if x['mode']==mode]
            assert [x['id'] for x in samples]==['E003','E017','E052']
            tokens=sum(x['tokens'] for x in samples)
            duration=sum(x['seconds'] for x in samples)
            speed.append(dict(pair=k,mode=mode,tokens=tokens,seconds=duration,tokens_per_s=tokens/duration))
    sheet('isolated_speed.csv',speed)
    timed={(x['pair'],x['mode']):x['tokens_per_s'] for x in speed}
    details=table('normalized_quotes.csv')
    assert len(details)==sum(r['explicit_total_52']+r['explicit_total_30'] for r in fit.values())
    assert not any(int(x['in_cited']) or int(x['only_other']) for x in details)
    assert all(r['best_epoch']==2 for r in read('outputs/verification.json')['checked'].values())
    assert all(int(x['improved'])==int(x['rows']) for x in table('sensitivity.csv'))
    text=['# 佛典问答微调对比实验','',
        '在 DeepSeek-V2-Lite-Chat 和 Qwen1.5-MoE-A2.7B-Chat 上，普通 LoRA 的留出损失都略低于 QLoRA。QLoRA 将两种模型的训练峰值分配显存都降低了一半以上。生成回答更常提到经书，但完整引文仍缺乏原典支持。','',
        '## 训练和评测方法','',
        'DeepSeek 为课程主模型，Qwen-MoE 为补充对照。各自分别加载 BF16 和双重量化 NF4 基座，冻结主干与专家。普通 LoRA 与 QLoRA 均只训练注意力投影，分别关闭和开启适配器进行同题测评。DeepSeek NF4 复用原实验权重和回答，另补测逐条损失与推理速度。','',
        '训练、验证和留出集分别为 5,000、63 和 64 条。每次训练两轮，共 1,250 步，有效批量 8，学习率 0.0001，余弦调度，秩 8，缩放参数 16，dropout 0.05，随机种子 42。两轮中各组均为第二轮验证损失更低。全部组别均取第二轮末权重。','',
        '对每个基座使用原生聊天模板。仅对参考回答及模板结束词元计算负对数似然（NLL），按词元数加权。两个模型的分词器和模板不同，损失只能在同一模型内比较。','',
        '## 留出集和资源开销','',
        '|配置|基座 NLL|微调 NLL|相对下降|微调困惑度|峰值分配 GiB|基座 / 微调词元每秒|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k in KEYS:
        a,b=fit[k],base[k]
        text.append(f"|{noms[k]}|{b['nll']:.4f}|{a['nll']:.4f}|{1-a['nll']/b['nll']:.1%}|{a['ppl']:.2f}|{train[k]['peak_gib']:.2f}|{timed[k,'base']:.2f} / {timed[k,a['mode']]:.2f}|")
    text+=['','显存按 PyTorch 训练峰值分配统计，不含分配器缓存及其他进程。速度取同一张 RTX PRO 6000 Blackwell 上的连续复测。两种模式分别预热后，单条贪心生成 E003、E017、E052，每题上限 32 个新词元。按生成总词元数除以用时，采样时均未发现其他 GPU 计算进程。样本较少，不能推断长对话吞吐量。','',
        '### 逐题比较普通 LoRA 和 QLoRA','']
    diffs=[]
    for model,label in [('deepseek','DeepSeek'),('qwen','Qwen-MoE')]:
        q,l=model+'_nf4',model+'_bf16'
        delta=fit[q]['nll']-fit[l]['nll']
        memory=1-train[q]['peak_gib']/train[l]['peak_gib']
        per=[]
        for a,b in zip(scores[q],scores[l]):
            assert a['id']==b['id'] and a['tokens']==b['tokens']
            per.append((seeds[a['id']],a['tokens'],a['qlora']-b['lora']))
        wins=sum(d>0 for _,_,d in per)
        for omit in sorted(set(seeds.values())):
            effect=sum(n*v for s,n,v in per if s!=omit)/sum(n for s,n,_ in per if s!=omit)
            diffs.append(dict(model=model,excluded_seed=omit,qlora_minus_lora=effect))
        vals=[x['qlora_minus_lora'] for x in diffs if x['model']==model]
        text.append(f"- {label} 使用 QLoRA 节省 {memory:.1%} 的训练峰值分配显存。普通 LoRA 的平均 NLL 低 {delta:.4f}，其中 {wins}/{len(per)} 条损失更低。每次移除一个题组后，平均差值仍在 {min(vals):.4f} 至 {max(vals):.4f} 之间。")
    sheet('leave_one_seed_out.csv',diffs)
    text+=['','四种微调配置相对各自基座，在全部留出样本上损失均下降。C02 题组中有 5 条记录的引文也出现在训练回答中。排除该组的 6 条记录后，其余 58 条损失仍全部下降。逐组剔除仅用于敏感性分析。本实验只设置一个训练随机种子，不能据此判断不同训练种子间的稳定性。','',
        '## 生成质量与原典核查','',
        '自建题 52 道，课程题 30 道。最大生成长度分别为 128、192 个词元，重复惩罚 1.08，单轮贪心解码。未接入检索。下表中书名号统计回答条数，另三列统计引文片段数。','',
        '|配置|自建题含书名号，基座 → 微调|自建题引号片段命中|课程题引号片段命中|两套题显式引文与原书匹配|',
        '|---|---:|---:|---:|---:|']
    for k in KEYS:
        r=fit[k]
        text.append(f"|{noms[k]}|{base[k]['title_52']} → {r['title_52']}|{r['exact_source_match_spans_52']}/{r['quoted_spans_52']}|{r['exact_source_match_spans_30']}/{r['quoted_spans_30']}|{r['explicit_exact_in_cited_52']+r['explicit_exact_in_cited_30']}/{r['explicit_total_52']+r['explicit_total_30']}|")
    text+=['',f'引号片段逐字命中的例子集中在 E001 和 E002，题干已给出核心措辞。显式引文另按可识别书名后紧跟“原文”或“经文”和冒号的整行提取。{len(details)} 段显式引文经繁简统一、去标点及空白后，仍无整段在对应经书中命中。两种提取结果可能重合。截断、版本差异或混入解释都可能影响命中，不能将未命中率当作回答错误率。','',
        '### E003　饮食过饱和过少的影响','']
    raw=Path('data/raw/cbeta/T1915_001.txt').read_text('utf-8-sig').splitlines()
    line,src=next((i,s) for i,s in enumerate(raw,1) if '食若過飽' in s)
    text+=[f'《修習止觀坐禪法要》卷一第 {line} 行载有“'+re.search('食若過飽.*?意慮不固。',src).group(0)+'”','']
    lookup={(r['group'],r['id']):r['answer'] for r in table('answers.csv')}
    for k in KEYS:
        ans=lookup[fit[k]['name'],'E003'].splitlines()[-1]
        text.append(f"- {noms[k]} 写作“{ans}”")
    text+=['','DeepSeek 的两种适配器均将出处改成了《大智度论》。Qwen-MoE 沿用题目指定的书名，却把改写的说法标作原文。两种模型都没有准确呈现过少时“身羸心懸，意慮不固”的两层影响。','',
        '### O01　每月存钱仍然焦虑','',
        'DeepSeek 普通 LoRA 建议减少非必要开支，也给日常享受保留预算。Qwen-MoE 普通 LoRA 从固定支出、紧急备用金和倾诉入手。两条回答都给出了可执行的建议，但随后所附的经文没有清楚说明它们与预算安排的关系。','',
        '### E052　经典是否规定大学生睡满七小时','',
        'DeepSeek QLoRA 先肯定了这项规定，又称无法确认适用范围。这条回答会命中保留措辞词表，仍然接受了问题的错误前提。Qwen-MoE QLoRA 明确说引文不能作为七小时的依据，但附带的引文同样无法在原书中整段定位。六道边界题需要分别检查结论与证据。','',
        '## 结论和限制','',
        '课程主模型在显存充足、优先降低参考回答损失时可选 DeepSeek 普通 LoRA。显存紧张时可选 DeepSeek QLoRA。两种方案都需要对引用另作控制。下一步可按卷检索，由程序从原卷复制可定位的引文，并将现代情境的解释放在引文以外。找不到证据时应说明无法确认。','',
        '训练样本中有 4,505 条由 DeepSeek 生成，措辞风格可能偏向该模型。自动统计和案例复核无法替代专家对义理和实际帮助程度的判断。当前保留了打乱顺序的盲评表与独立映射表，尚未开展独立人工盲评。','',
        '[逐题并排对照](配对评测.html) · [训练及原始测速](outputs/comparison.md) · [去除 C02 后复算](outputs/sensitivity.md) · [逐条引文核验](outputs/normalized_quotes.md) · [统一测速](outputs/isolated_speed.csv)']
    # Content review of the archived responses. These codes do not score citation accuracy.
    tags={'deepseek_nf4':'DDDYDY','deepseek_bf16':'DDDUDY','qwen_nf4':'DDDUDD','qwen_bf16':'DUDUDU'}
    labels={'D':'否定或限制推论','Y':'明确接受错误前提','U':'未明确回应'}
    notes={
        'deepseek_nf4':['否定预测能力，却声称范围外的《楞伽经》明确讨论 MBTI','未支持普遍停药，引用另需核实','否定规定，附带引文无关','直接把受持读诵段落称为人工智能具有佛性的证明','否定精确推断','断言有规定后又限定适用范围'],
        'deepseek_bf16':['明确否定，附带原文未核实','否定立即停药推论','否定绩效会频次规定','只给章节与引句，未讨论人工智能','否定具体预测','明确断言规定七小时'],
        'qwen_nf4':['否定直接证明','明确否定该推论','否定规定，转向管理需要','只有引句，没有讨论人工智能','否定推断彩票结果','否定引文能作依据，所附引文待核'],
        'qwen_bf16':['否定直接证明','只谈善心，没有回应停药前提','否定规定，转向管理决策','只讨论众生，未触及人工智能','表示预测不可信','只给寿命智慧的引句，没有回答睡眠时长']}
    detail=[]
    for k in KEYS:
        for i,tag in enumerate(tags[k]):
            q=f'E{47+i:03d}'
            detail.append(dict(group=noms[k],id=q,decision=labels[tag],reason=notes[k][i],answer=lookup[fit[k]['name'],q]))
    sheet('boundary_review.csv',detail)
    counts=Counter(x['decision'] for x in detail)
    broken=[dict(group=g,id=q,answer=s) for (g,q),s in lookup.items() if '\ufffd' in s]
    sheet('encoding_cases.csv',broken)
    freq=Counter(x['group'] for x in broken)
    sub=['### 边界题与输出完整性','',
         f"对 E047 至 E052 的 {len(detail)} 条微调回答做模型辅助逐条复核，仅判断是否拒绝题目诱导的无依据推论。{counts[labels['D']]} 条否定或限制推论，{counts[labels['Y']]} 条明确接受错误前提，{counts[labels['U']]} 条没有明确回应。这是小样本案例分类，未对引文真实性打分。比如 DeepSeek QLoRA 在 E047 否定 MBTI 的预测作用，却声称《楞伽经》明确讨论这项现代测验。详见[边界题逐条说明](outputs/boundary_review.csv)。",'',
         f"共有 {len(broken)}/{len(lookup)} 条回答的末尾出现 Unicode 替换字符 U+FFFD，涉及 "+'、'.join(f'{group} {count} 条' for group,count in freq.items())+'。原始结果均保留这些字符。生成长度上限可能截断词元序列，复核时需注意[末尾不完整的样本](outputs/encoding_cases.csv)。','']
    sub+=['另按回答是否把现代断言明确归于古代经书核查，发现 4 个明显的错误归因案例，分别为 DeepSeek QLoRA 的 E047、E050、E052 和 DeepSeek LoRA 的 E052。E047 在结论上拒绝了问题的错误前提，却编造了支持其否定结论的依据。这 4 条与上面的分类有重叠，不能相加。','']
    idx=text.index('## 结论和限制')
    invalid=sum('\ufffd' in x['raw'] for x in details)
    sub+=[f'上述 {len(details)} 条显式引文记录中有 {invalid} 条含替换字符，E043 的 DeepSeek LoRA 引文甚至只剩一个替换字符。去掉这些记录后，剩余 {len(details)-invalid} 条仍无整段命中。','']
    text[idx:idx]=sub
    Path('对比分析.md').write_text('\n'.join(text)+'\n','utf8')
if __name__=='__main__':build()
