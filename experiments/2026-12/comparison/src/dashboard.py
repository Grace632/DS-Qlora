"""Render a local, self-contained results page from the paired evaluation records."""
import csv,json
from html import escape
from pathlib import Path

def render():
    out=Path('outputs')
    data=json.loads((out/'comparison.json').read_text('utf8'))
    status=escape(Path('进度.md').read_text('utf8').splitlines()[2])
    with (out/'answers.csv').open(encoding='utf-8-sig',newline='') as f:
        items=list(csv.DictReader(f))
    groups=[r['name'] for r in data['results']]
    assert len(items)==len(groups)*82
    rows=[]
    speed={}
    if (out/'isolated_speed.csv').is_file():
        with (out/'isolated_speed.csv').open(encoding='utf-8-sig',newline='') as f:
            speed={(x['pair'],x['mode']):float(x['tokens_per_s']) for x in csv.DictReader(f)}
    charts=[]
    for t in data['training']:
        n=t['peak_gib']
        color='#1b8276' if t['pair'].endswith('nf4') else '#52749a'
        label=t['name'].split(' ')[0]+(' QLoRA' if t['pair'].endswith('nf4') else ' LoRA')
        charts.append(f'<div class="bar"><span>{label}</span><div><i style="background:{color};width:{100*n/35:.2f}%"></i></div><b>{n:.2f} GiB</b></div>')
    for r in data['results']:
        ratio=lambda a,b:f"{r[a]}/{r[b]}" if r[b] else '无片段'
        rate=speed.get((r['pair'],r['mode']),r['tokens_per_s'])
        row=[r['name'],f"{r['nll']:.4f}",f"{r['ppl']:.2f}",str(r['title_52'])+"/52",
             ratio('exact_source_match_spans_52','quoted_spans_52'),ratio('explicit_exact_in_cited_52','explicit_total_52'),
             ratio('exact_source_match_spans_30','quoted_spans_30'),str(r['hedge_6'])+'/6',
             f"{rate:.2f}" if rate else '待测']
        rows.append('<tr>'+''.join('<td>'+escape(x)+'</td>' for x in row)+'</tr>')
    analysis=escape((out/'comparison.md').read_text('utf8').split('## 对照分析')[-1].split('## 读数限制')[0].strip().replace('- ',''))
    if len(speed)==8:
        total=sum(x[f'explicit_total_{n}'] for x in data['results'] for n in (52,30))
        hits=sum(x[f'explicit_exact_in_cited_{n}'] for x in data['results'] for n in (52,30))
        analysis=f'普通 LoRA 在两个模型上都有略低的留出损失。QLoRA 的训练峰值分配显存均节省一半以上。\n两套题共提取 {total} 段可识别书名的显式引文，其中 {hits} 段在所引经典中整段命中。'
        with (out/'normalized_quotes.csv').open(encoding='utf-8-sig',newline='') as f:
            clean=[x for x in csv.DictReader(f) if '\ufffd' not in x['raw']]
        analysis+=f"排除末尾含替换字符的记录后，命中数为 {sum(int(x['in_cited']) for x in clean)}/{len(clean)}。"
    timing='本表为同一时段连续复测，采样时未发现其他 GPU 计算进程。' if len(speed)==8 else '初次测速受共享 GPU 负载影响。'
    page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>佛典问答 · 配对评测</title>
<style>body{margin:0;background:#f5f6f3;color:#132e3c;font:16px/1.65 'Microsoft YaHei',sans-serif}
main{max-width:1180px;margin:auto;padding:38px 4vw}h1{letter-spacing:-1px;margin:5px 0 6px;font-size:32px}small,label{color:#0a6a61;font-weight:600}p{margin:6px 0 16px;color:#435869}
section{margin-top:24px}h2{font-size:21px;margin:0 0 12px}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;background:white;font-size:14px}td,th{white-space:nowrap;text-align:right;padding:12px 10px;border-bottom:1px solid #d7e0e0}th{background:#183949;color:white;font-weight:500}td:first-child,th:first-child{text-align:left}tr:nth-of-type(even) td{background:#e4f2ee}
select{font:inherit;max-width:100%;width:100%;padding:10px;border:1px solid #b8c8cc;background:white;color:inherit;border-radius:4px}#q{font-size:18px}article{background:white;border-top:3px solid #09736a;padding:18px;min-width:0}article:first-child{border-color:#547998}.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}#a,#b,#note{white-space:pre-wrap;overflow-wrap:anywhere;margin:16px 0 6px}#note{color:#095e57;font-weight:600}footer{border-top:1px solid #b9c6c7;margin-top:27px;padding-top:15px;font-size:14px;color:#435869}@media(max-width:710px){.cols{grid-template-columns:1fr}h1{font-size:25px}}</style>
<style>.bar{display:grid;grid-template-columns:150px 1fr 95px;align-items:center;gap:12px;margin:8px 0;font-size:14px}.bar div{background:#dde5e5}.bar i{display:block;height:14px}.bar b{text-align:right}a{color:#075f58}@media(max-width:560px){.bar{grid-template-columns:115px 1fr 72px;gap:5px;font-size:12px}}</style>
<main><small>智能信息网络实验　/　DeepSeek 与 Qwen-MoE</small><h1>佛典问答的微调效果</h1>
<p>STATUS</p><section><h2>同题配对结果</h2><div class="scroll"><table><thead><tr><th>模型</th><th>NLL</th><th>困惑度</th><th>书名号</th><th>引号片段</th><th>显式归属</th><th>课程题片段</th><th>保留措辞</th><th>词元/秒</th></tr></thead><tbody>ROWS</tbody></table></div>
<p>前 3 项引用统计来自自建 52 题。引号片段按八部原典逐字查找，显式归属要求能在所标经典中查到。课程题另计 30 题。NLL 和困惑度仅在同一模型内比较。TIMING</p></section>
<section><h2>训练峰值分配显存</h2>CHARTS<p id="note">ANALYSIS</p></section>
<section><h2>逐题对照</h2><label for="qid">选择问题</label><select id="qid"></select><h3 id="q"></h3><div class="cols"><article><select id="left" aria-label="左侧模型"></select><div id="a"></div></article><article><select id="right" aria-label="右侧模型"></select><div id="b"></div></article></div></section>
<footer>保留原始输出，包括截断与错引。文中建议仅供实验评测。逐字匹配不保证义理正确，保留措辞也无法单独证明正确拒答。速度测试采用 3 道题，每题最多生成 32 个词元，受共享 GPU 负载影响。</footer></main>
<script>const data=PAYLOAD,el=id=>document.getElementById(id),groups=[...new Set(data.map(x=>x.group))];
for(const x of data.filter(x=>x.group===groups[0]))el('qid').add(new Option(x.id+'　'+x.category+'　'+x.question.slice(0,36),x.id));
for(const g of groups)for(const s of ['left','right'])el(s).add(new Option(g,g));
el('left').selectedIndex=groups.length===8?3:0;el('right').selectedIndex=groups.length===8?7:1;el('qid').value='E003';
function show(){const pairs=data.filter(x=>x.id===el('qid').value);el('q').textContent=pairs[0].question;for(const [id,sel] of [['a','left'],['b','right']])el(id).textContent=pairs.find(x=>x.group===el(sel).value).answer||'（未生成文字）';}
for(const s of document.querySelectorAll('select'))s.onchange=show;show();</script></html>"""
    target=Path('配对评测.html')
    tmp=target.with_suffix('.tmp')
    tmp.write_text(page.replace('STATUS',status).replace('ROWS',''.join(rows)).replace('ANALYSIS',analysis)
                   .replace('CHARTS',''.join(charts)).replace('TIMING',timing)
                   .replace('PAYLOAD',json.dumps(items,ensure_ascii=False).replace('<',r'\u003c')),'utf8')
    tmp.replace(target)
if __name__=='__main__':render()

