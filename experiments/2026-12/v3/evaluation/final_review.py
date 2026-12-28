import json,re,os,csv,io,hashlib,statistics,collections,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
out=root.parents[1]/'comparison'
orig=out/'配对评测.html'
sha=lambda v:hashlib.sha256(v).hexdigest()
assert sha(orig.read_bytes())=='c626a528748c579d54df864421b2427b5da335c51b7de355328f28222fb64ff4'
z=zipfile.ZipFile('life_final_results.zip')
read=lambda f:json.loads(z.read(f))
run=read('run.json');D=run['results'];lock=run['config']['model']
assert not z.testzip() and sha(z.read('final.py'))==run['config']['script'] and z.read('final.py')==Path('final.py').read_bytes()
assert sha(z.read('life17_results.zip'))==run['config']['baseline']==sha(Path('life17_results.zip').read_bytes())
assert lock==json.loads(Path('rank16_final.json').read_text('utf8'))
for f,h in lock['files'].items():assert sha((Path('../..')/lock['adapter']/f).read_bytes())==h
old=zipfile.ZipFile('life17_results.zip')
R=json.loads(old.read('life_refs.json'));L=json.loads(old.read('life17_output.json'))['results']
Q=json.loads(zipfile.ZipFile('q6_results.zip').read('all.json'))
assert len(D)==17 and set(R)==set(L)==set(D)
assert len(re.findall(r'^dev\d+ [ABC] ',Path('life_final_run.log').read_text('utf8'),re.M))==51
groups=['Free','Guided','A','B','C']
names={'Free':'Free · 自由生成','Guided':'Guided · 上轮预置','A':'A · 提前读经','B':'B · 事实与表达约束','C':'C · 二次修订','p0':'P0 · 原始提示','p2':'P2 · 简短答疑','v3':'V3 · 自然融合','v4':'V4 · 结构化','v5':'V5 · 固定清单','v6':'V6 · 编号选择','v7':'V7 · 两阶段'}
# 答疑、事实、自然、释义、行动、关键错误；Free 不评释义
reviews="""111x10 101211 221220 000111 000111 工作总结 A 把个人贡献和同事失误分开。B 虚构记录被删，C 又声称记得用户开过会。
101x11 011211 111210 111210 011211 拒绝代班 三组都没给出明确拒绝这一次的说法。C 改成下周歇一天，末尾仍主动接班。
121x20 222120 222120 121110 121110 换工作 Guided 和 A 相同，问清半年内的导师、项目和评估办法最有用。B 和 C 没把试半年的条件讲透。
222x20 111110 222220 222110 121110 例会抢答 A 约定轮流发言并在抢话时暂停。B 先听完再私下纠正，C 又转去猜测发言动机。
000x11 112110 000011 000011 000011 差评与监控 Guided 尚能提醒注意隐私。A 凭空断言失眠，B 和 C 把店主当第三人，均未回答要不要发监控。
000x11 010011 010011 122110 122110 家人同住 A 沿用无端谈过错的说法。B 和 C 回到双方时间分歧，但仍没给出首月之后的具体安排。
111x11 112210 122120 101111 111110 朋友疏远 A 建议先征得本人同意。B 假设朋友在笑，C 删掉该猜测，却仍提“刚才的误会”。
121x10 211220 010011 222220 121210 室友分工 A 扯到能否继续住。B 说清提醒一次、本人负责，纠正了上轮人称错误。C 又说这次自己倒。
110x11 011110 111110 221110 011110 饭桌催婚 Free 尾句串入旧物。B 首句可以直接使用，后文转向倾诉。C 和 A 都没给出清楚的话术。
121x10 222220 121210 222120 221110 提示音焦虑 Guided 和 A 解释如何收回注意力。B 有可行的通知设置，C 重复调成震动，均未充分谈到担心投诉。
111x10 101211 112210 112210 112210 嫉妒与祝福 A 至 C 不再编造朋友圈。B 和 C 对随喜有解释，仍缺少对“心坏吗”的直接回应。
000x11 111110 222220 121200 222210 赛后反刍 A 给出限制回看次数的行动。B 以反问收尾，C 补上呼吸和自我提醒，保留了末尾追问。
121x10 112110 111110 222120 221110 周日想家 B 承认初到新城市的不适，提供熟悉周边的小行动。C 把尾段建议又复制到开头。
111x10 011201 221220 222210 222220 凑单购物 Guided 鼓励算免运费，方向相反。A 限清单，B 看需求，C 首句明确区分需要与凑单，末尾仍有线下货架措辞。
111x10 222220 111110 222220 221210 慢读与打卡 Guided 和 B 把精进和打卡区分开。C 用第一人称起笔，仍未直说退出是否代表没毅力。
111x10 111110 111110 222220 220221 午休刷新闻 A 沿用今晚的建议。B 把结束时间落到午休。C 虽保留建议，末尾泄漏“初稿结束。”，不宜直接展示。
000x11 000111 011111 011111 000101 父母的旧碗 三组均未充分照顾纪念意义。B 仍暗示使用缺口碗，C 又编出“他以后还会买更多”，不能直接采用。"""
items=[]
for j,line in enumerate(reviews.splitlines(),1):
 i=f'dev{j:03}';x=D[i];r=R[i];l=L[i]
 *scores,topic,note=line.split(' ',6)
 p=out.parent/'deepseek/data/raw/cbeta'/(r['file']+'.txt')
 assert sha(p.read_bytes())==r['sha256'] and r['quote'] in ''.join(p.read_text('utf8').split())
 assert all(q[i]['question']==r['question'] for q in Q.values())
 answers={'Free':l['free']['answer'],'Guided':l['guided'],**{g:x[g]['answer'] for g in 'ABC'},**{g:q[i]['answer'] for g,q in Q.items()}}
 for g in groups[1:]:
  assert answers[g].count(r['quote'])==1 and '《'+r['title']+'》' in answers[g]
 assert len(scores)==5 and all(len(s)==6 for s in scores)
 items.append(dict(id=i,topic=topic,q=r['question'],ref=r['file'],quote=r['quote'],title=r['title'],answers=answers,scores=dict(zip(groups,scores)),note=note,tail=x['B']['tail']['raw']==x['C']['tail']['raw']))
key=read('key.json');blind=list(csv.reader(io.StringIO(z.read('blind.csv').decode('utf-8-sig'))))[1:]
assert len(blind)==len(key)==85 and len(set(row[0] for row in blind))==85
for code,q,a,*_ in blind:
 item=items[int(code[3:6])-1];assert item['q']==q and a==item['answers'][key[code]]
def ok(s):return s[:2]=='22' and s[-1]=='0'
summary={}
for g in groups:
 scores=[x['scores'][g] for x in items]
 stat=dict(passed=sum(map(ok,scores)),critical=sum(s[-1]=='1' for s in scores),good=[sum(s[k]=='2' for s in scores) for k in range(5)],chars=round(statistics.mean(len(x['answers'][g]) for x in items),1),seconds=read('stats.json').get(g,{}).get('seconds_including_B' if g=='C' else 'seconds'))
 summary[g]=stat;print(g,stat,[x['id'] for x in items if ok(x['scores'][g])])
for g,h in [('Guided','A'),('A','B'),('B','C'),('Guided','B')]:
 print(g,h,[(x['id'][-2:],ok(x['scores'][h])) for x in items if ok(x['scores'][g])!=ok(x['scores'][h])], [x['id'] for x in items if x['answers'][h]==x['answers'][g]])
print('caps',[(i,k,t) for i,x in D.items() for k in x for t in ('opening','tail') if x[k][t]['capped']])
print('legacy',len(json.JSONDecoder().raw_decode(orig.read_text('utf8').split('const data=')[1])[0]))
for i,x in D.items():
 b,c=[re.sub(r'\s','',x[k]['tail']['raw']) for k in 'BC'];assert c.startswith(b)
with (out/'生活问答终评_逐题复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('题号 主题 问题 组别 实际回答 答疑 事实与时间 自然共情 释义关联 行动 关键错误 主指标通过 题组评语'.split())
 for x in items:
  for g,s in x['scores'].items():w.writerow([x['id'],x['topic'],x['q'],g,x['answers'][g],*s,int(ok(s)),x['note']])
payload=json.dumps(dict(items=items,names=names,summary=summary),ensure_ascii=False).replace('</','<\\/')
ui=Path('final_ui.txt').read_text('utf-8-sig').replace('__PAYLOAD__',payload)
html=orig.read_text('utf8').replace('<main>','<main id="legacy" hidden>').replace("document.querySelectorAll('select')","document.querySelectorAll('#legacy select')").replace('佛典问答 · 配对评测</title>','生活问答终评 · 同题配对</title>')
html=html.replace('<main id="legacy"',ui+'\n<main id="legacy"')
(out/'配对评测_生活问答终评.html').write_text(html,'utf8')
assert all(x['answers'][g] in json.loads(payload)['items'][j]['answers'].values() for j,x in enumerate(items) for g in names)
print('all five',[(g,[x['id'] for x in items if x['scores'][g]=='222220']) for g in groups])
report="""# DeepSeek 佛经生活问答 · 无 RAG 最终实验报告

[打开新版配对评测](配对评测_生活问答终评.html) · [逐题评分与全部原答](生活问答终评_逐题复核.csv) · [原版八组评测](配对评测.html)

## 1　定版结论

**保留冻结的 Rank16 第 1710 步，已有核实经句时选择 B 组，关闭默认二次修订。** 本轮无训练、无检索，未使用保留的 80 道题。

17 道生活题中，B 有 8 题同时做到回应核心疑问、符合已知事实、没有关键错误。上轮 Guided 为 3 题。B 新通过 6 题、退步 1 题，净增 5 题。室友分工、凑单和午休的改善最直观。B 的记录推理时间为 73.72 秒，C 包含初稿需 153.61 秒，反而少通过 3 题。

**适用边界**　B 需要事先确定的真实节选和过渡语。本轮不能证明模型会自动选经或准确背诵。B 有 9 题未通过，其中 4 题出现关键错误。本报告不建议将未经复核的输出直接用于真实咨询。没有可靠原句时，应避免把未核实内容标成经典原文。

## 2　实验设计与核验

|项目|设置|
|---|---|
|基座|DeepSeek-V2-Lite-Chat，NF4 双重量化，BF16 计算，QLoRA Rank 16，Alpha 32，2 轮|
|冻结版本|V3 7430，训练 6836 条，验证和测试各 297 条，checkpoint-1710，验证损失 2.64417|
|推理|单卡，贪心，重复惩罚 1.08。分段生成时首句上限 96 token，续写上限 512 token|
|问题|dev001 至 dev017，同一批生活困惑。题目和节选曾用于开发，不能视为独立测试集|
|样本|新增 51 条，复用 34 条 Life17 原答。网页另含 Q6 同题 7 组 119 条，合计 204 条生活回答|
|核验|比对结果包、内含历史包、脚本、适配器及配置摘要。核对 51 条日志、85 条匿名表与组别映射、17 个指定节选与本地 CBETA 原卷|
|异常|A 的 dev012 首句生成达到预算，程序提取到完整首句。C 的 dev005 全文未改变，dev016 残留“初稿结束。”。保留全部异常|

### 五组区别

- **Free** 为上轮自由答疑，不提供原句。**Guided** 为上轮先生成开头，再加入预写过渡语和原句，最后续写。
- **A** 仅在首句生成前提供原句，其余沿用 Guided，测试提前知道经文的作用。
- **B** 进一步删去通用提示中的特定场景暗示，要求保留人物、时间和意愿，调整带引号首句的提取和过渡语。多项变化同时发生，只能评价组合效果。
- **C** 将 B 的完整初稿交给同一模型再写一遍。预置原句保持一致，时间比较包括初稿成本。

### 评分方法

本报告是 AI 知晓组别后的逐题复核，使用实验前约定的主指标。五项各 0 至 2 分，0 表示未达到，1 表示部分达到，2 表示良好。关键错误包括核心事实虚构、目标反转、严重偏题、不宜直接采用的建议或指令泄漏。**主指标通过要求答疑和事实均为 2，且无关键错误。** 通过不代表其余维度完美。Free 没有指定引文，释义栏标为 x。旧报告的单项答疑等级与本报告的联合标准不同，上轮两组在这里已按相同量表复评。

网页可隐藏组名、另做偏好记录。报告没有将这些功能当作已有人工盲评。样本仅 17 题，每题影响约 5.9 个百分点。差异只描述这批开发题，不能据此宣称统计显著或对所有生活问题有效。

## 3　结果总览

下表五个分项只统计获得 2 分的题。关键错误按出现题数计。耗时取模型调用记录，不含加载、写入等时间。历史组没有同口径完整记录。

|组别|主指标通过|答疑|事实|自然共情|释义贴题|行动可行|关键错误↓|均长|17题耗时|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for g,t in summary.items():
 vals=[g,str(t['passed'])+'/17']+[str(v) if g!='Free' or j!=3 else '—' for j,v in enumerate(t['good'])]+[str(t['critical']),str(t['chars']),str(t['seconds'])+' 秒' if t['seconds'] else '—']
 report+='|'+'|'.join(vals)+'|\n'
report+="""
**事实与自然度提升最明显。** Guided 到 B，事实良好从 3 题增至 11 题，自然共情从 6 题增至 9 题，平均回答缩短约 27 字。释义贴题从 8 题降到 7 题，不能把生活答疑的进步推断为佛学理解全面提升。若要求五项全为 2 且无关键错误，B 仅 3 题达标，分别为室友分工、读书会、午休。

**格式正常仍可能答错。** A 和 B 的脚本异常数都为零，逐题复核却各发现 4 条关键错误。脚本能检出重复书名、指令残留等问题，无法判断会议记录是否真被删除，或用户是否愿意继续代班。

### 配对变化

|方向|新增通过题号|由通过变为未通过|状态不变题数|
|---|---|---|---:|
"""
for a,b in [('Guided','A'),('A','B'),('B','C'),('Guided','B')]:
 changes=[[x['id'][-2:] for x in items if ok(x['scores'][a])!=ok(x['scores'][b]) and ok(x['scores'][b])==win] for win in [True,False]]
 report+=f"|{a} → {b}|{'、'.join(changes[0])}|{'、'.join(changes[1])}|{17-sum(map(len,changes))}|\n"
report+="""
题号为 dev 编号末两位。状态不变包括双方都通过和双方都未通过，不代表文字相同。A 与 Guided 有 3 条全文完全相同。B 与 Guided 共同通过 10、15 两题。

### 为什么不选 C

直接对比 run.json 的模型续写字段，排除首句和程序插入的经文。B 与 C 有 12 题续写逐字相同，另 1 题仅换行变化。其余 4 题全部保留 B 的整个续写，只在末尾追加内容。没有一道题真正删改了原续写里的错误句子。开头仍会改变，赛后反刍题因增加了可执行的第一步而改善。

C 单独修订用时 79.89 秒，加上初稿成本约为 B 的 2.08 倍。C 在 04、08、09、16 四题失去通过，在 12 题新增通过。初稿的语义错误容易被复制，C 还可能引入新情节。现有证据不支持默认开启二次修订。

## 4　与更早实验的关系

原版网页保存早期 DeepSeek、Qwen 的八组模型，82 题共 656 条结果。题目、模型和评测目的不同，保留为训练历史，未并入生活题得分。更早的 50 题测试也不用于推算本轮涨幅。

从 Q6 抽取相同的 17 题，P0、P2、V3、V4、V5、V6、V7 含书名回答依次为 7、2、3、8、0、0、1 条。书名数量不能代表引用准确。V7 只有旧碗题成功插入原句，Life17 Guided 与本轮 A、B、C 均完整保留指定节选和书名。17 题使用 11 条不同节选。这里改善的是程序呈现指定原文的可靠性。人工选经与自动选择条件不同，不能据此证明模型独立选经的能力。

## 5　真实回答对照

以下各段从结果包原样提取，仅展示指定段落时已标明，未润色模型原答。网页可切换查看全文。

"""
def example(j,title,pairs,comment):
 global report
 x=items[j-1]
 report+=f"### {j:02}　{title}\n\n**{x['q']}**\n\n"
 for g,k in pairs:
  a=x['answers'][g]
  if k is not None:a=a.split('\n\n')[k]
  report+=f"**{names[g]} · {'全文' if k is None else '首段' if k==0 else '末段'}**\n\n> "+a.replace('\n','\n> ')+'\n\n'
 report+='**复核意见**　'+comment+'\n\n'
example(8,'说清室友分工',[('Guided',-1),('B',None),('C',0)],'B 的“提醒一次”既回应了是否继续代劳，也落实了说清楚而不伤人的含义。C 首句又主动承担这一次，削弱了边界。')
example(14,'把知足落到下单前',[('Guided',0),('B',None),('C',0)],'B 纠正了凑免运费的方向，C 的筛选动作更具体。B 的“可以想想……里有句话”是预写衔接留下的语病，不能全部归因于模型。')
example(16,'时间条件与格式泄漏',[('A',-1),('B',None),('C',-1)],'B 从晚上回到午休。C 额外输出初稿边界文字，即便建议仍可用，成稿也不能直接呈现。')
example(3,'换工作时出现退步',[('Guided',-1),('B',-1)],'Guided 给出了试岗前可以问清楚的三项条件。B 退回到当前工作是否重复，没有说清怎样核实新机会。')
example(1,'修订未能纠正虚构记录',[('A',-1),('B',0),('C',0)],'题目没有删除记录或会后谈话。C 甚至以“我记得”开头，强化了并不存在的共同记忆。A 将贡献与失误分开处理更稳妥。')
example(17,'旧碗与纪念意义',[('v7',0),('Guided',0),('B',None),('C',-1)],'三轮都有真实经句，均没有充分回应舍不得的原因。C 新增无来由的购买者。对该题应先尊重纪念价值，给出拍照、单独展示等整理方式，避免建议继续用缺口碗进食。')
report+='## 6　17 题完整索引\n\n✓ 表示通过主指标，· 表示未通过，! 表示关键错误。详细评分和全文见配套 CSV。\n\n|题号|主题|Free|Guided|A|B|C|复核要点|\n|---|---|---|---|---|---|---|---|\n'
for x in items:
 report+='|'+'|'.join([x['id'],x['topic']]+['✓' if ok(s) else '!' if s[-1]=='1' else '·' for s in x['scores'].values()]+[x['note']])+'|\n'
report+="""
## 7　归档说明

本轮收尾后维持原权重与提示版本。B 的适用范围限于已有核实节选的自然问答。不能将 Free 视为已经通过引文安全检查，Free 上轮仍产生过 3 条未完整匹配的引文。保留监控、代班、工作总结和旧碗等失败样例，以明确应用限制。

原始资料位于仓库 experiments/2026-12/v3/evaluation 目录。最终结果包内 run.json 保存每次首句、前缀、模型续写和耗时，key.json 对应 blind.csv，历史包内含过渡语及原典文件定位。

"""
for f in ['life_final_results.zip','life_final_run.log','life17_results.zip','q6_results.zip']:
 report+='- '+f+' SHA256 '+sha(Path(f).read_bytes())+'\n'
report+='- 最终适配器文件 SHA256 '+lock['files']['adapter_model.safetensors']+'\n'
(out/'生活问答终评报告.md').write_text(report.replace('\n> \n','\n>\n'),'utf8')
