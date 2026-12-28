import json,zipfile,hashlib
from pathlib import Path
src=Path('../../deepseek/data/raw/cbeta')
items="""T0374_014 无常 諸行無常，是生滅法。
T0374_006 佛性 一切眾生悉有佛性
T0374_015 善行 諸惡莫作，諸善奉行。自淨其意，是諸佛教。
T1915_001 调食 食若過飽，則氣急身滿，百脈不通，令心閉塞，坐念不安；若食過少，則身羸心懸，意慮不固。
T1915_001 摄心 制心止，所謂隨心所起即便制之，不令馳散。
T0262_002 火宅方便 我今當設方便，令諸子等得免斯害。
T0262_001 因人施教 諸佛隨宜說法，意趣難解。
T0262_007 知足 是人少欲知足，能修普賢之行。
T1509_089 同事摄 入五道中，與眾生同事。
T1509_035 不扬人过 不毀他善，不顯己德；隨順眾人，不說他過
T1509_061 随喜 見他修福，隨而歡喜
T1509_020 慈悲 慈觀眾生皆樂，悲觀眾生皆苦，喜觀眾生皆喜
T1509_002 平等 大慈視一切，怨親等無異
T1509_066 四摄 所謂布施、愛語、利益、同事
T1509_001 不执著 一切法空無所有，是中心不著
T1509_049 节用 飲食、衣服、臥具知足者，是善法因緣
T1509_091 忍辱 行忍辱，亦教他人令行忍辱
T1509_053 不自贬 不自讚、不自毀，於他亦不讚、不毀。"""
books={'T1509':'大智度论','T0262':'妙法莲华经','T0374':'大般涅槃经','T1915':'修习止观坐禅法要'}
data={}
for j,r in enumerate(items.splitlines()):
 f,tag,q=r.split();p=src/(f+'.txt');s=''.join(p.read_text('utf8').split());assert q in s,r
 data[chr(65+j)]=dict(topic=tag,quote=q,source=f,title=books[f[:5]],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),offset=s.index(q))
z=zipfile.ZipFile('p4_post.zip')
for name,obj in [('q6_cards',data),('q6_previous',{k:json.loads(z.read('results/dev/r16_'+k+'.json')) for k in ['p0','p2']})]:
 Path(name+'.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2),'utf8')
