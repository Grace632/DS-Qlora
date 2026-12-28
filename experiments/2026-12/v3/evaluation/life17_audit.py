from pathlib import Path
import json,zipfile,re,csv,collections,hashlib
from opencc import OpenCC
cc=OpenCC('t2s')
def norm(s):return re.sub(r'[\W_]+','',cc.convert(s))
src=Path('../../deepseek/data/raw/cbeta')
books={p.stem:norm(''.join(l for l in p.read_text('utf8').splitlines() if not l.startswith('#'))) for p in src.glob('T*.txt')}
assert len(books)==172
z=zipfile.ZipFile('life17_results.zip')
assert not z.testzip()
d=json.loads(z.read('life17_output.json'))['results']
r=json.loads(z.read('life_refs.json'))
q=json.loads(zipfile.ZipFile('q6_results.zip').read('all.json'))
notes="""11 平 自由组猜测同事不再帮忙，引用组添了同事提醒截止时间等情节。应具体展示自己做了什么、取得什么结果。
10 F 自由组编造家事，但回应了不再顶班。引用组转向补班和交接，开头的“说这句话”没有指代。应直接给拒绝话术。
12 G 自由组暗示逃避。引用组给出导师、项目、半年评估三个实用问题，但无常与只看结果的联系牵强。
21 F 自由组给出会前安排。引用组猜测担心旁人评价，未解释如何温和打断。经句所在段落谈菩萨住忍辱地，释成说法方式过窄。
01 G 自由组虚构差评原话和店主身份。引用组建议联系平台更稳，但对是否公开监控回应模糊。
00 平 自由组虚构睡沙发、陪床。引用组无端谈过错，均未协调半年和一个月的差距。
11 G 引用组把尊重落到承认疏忽，比自由组重述糗事合适。结尾应先征得当事人同意，不能只问聚会众人。
12 G 引用组前两段给出分工边界和不指责的说法，最后“提前一天告诉我”人称错位，宜给直接话术。
10 F 自由组首句能直接用，结尾却冒出尊重旧物。引用组没有给用户所要的一句话，转去讲倾听别人发牢骚。
12 G 引用组在提示音响起时给出可执行动作。自由组要求在铃声响前准备，难以做到。还可点明通知不等于投诉。
10 F 自由组基本接纳矛盾情绪。引用组随喜解释尚可，后文却虚构朋友圈和考试愿望，还引入断绝来往。
01 G 自由组从失误跑到亲友关系。引用组回到比赛，但将失误具体化为接球，继续回看也未必缓解反刍。
11 平 两组都有陪伴建议，引用组解释无常后转向周日下午，未紧扣周日晚上如何想家。
10 F 自由组至少先看需要。引用组把满减换成免运费，鼓励继续凑单，行动与知足矛盾。
12 G 引用组区分阅读投入与打卡，给出按章讨论的话术。还应直接说退出不代表没毅力。自由组擅自引入退费。
11 平 自由组闹钟时间含混。引用组让用户今晚行动，忽略午休场景。应只给下次午休能做的一个改变。
00 平 两组都无依据地猜测怕买不到同款。引用组又引入客人眼光，建议继续用有缺口的碗。应先回应纪念价值，改作安全展示。"""
rows=[]
for j,line in enumerate(notes.splitlines(),1):
 i='dev%03d'%j;x=d[i];ref=r[i];fr=x['free']['answer'];gr=x['guided'];scores,win,note=line.split(' ',2)
 assert x['question']==ref['question']==q['p2'][i]['question'] and gr==x['seed']+x['raw_tail'] and ref['prefix'] in gr
 path=src/(ref['file']+'.txt')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['sha256'] and ref['quote'] in ''.join(path.read_text('utf8').split())
 fq=re.findall('《[^》]+》[^“。]{0,12}“([^”]+)”',fr)
 if fq:print(i,fq,[b for b,t in books.items() if norm(fq[0]) in t])
 rows.append([i,x['question'],fr,gr,scores[0],scores[1],win,note,ref['file'],ref['quote'],ref['prefix'],x['raw_tail'],q['p2'][i]['answer'],q['v7'][i]['answer']])
for k in [4,5,6,8]:print(collections.Counter(t[k] for t in rows))
with open('Life17逐题分析.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('题号 问题 Free Guided Free答疑 Guided答疑 综合偏好 评语与改进 原典文件 原句 预设部分 模型续写 历史P2 历史V7'.split());w.writerows(rows)
