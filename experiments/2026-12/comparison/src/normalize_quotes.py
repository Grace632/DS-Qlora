"""Windows CPU check. Compare explicit lines with the same eight source texts after normalization."""
import csv,ctypes,hashlib,json,re,unicodedata
from pathlib import Path
from citation_metrics import TITLES
BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'outputs'
SOURCE=BASE/'data/raw/cbeta'
def read(p):
    return json.loads(p.read_text('utf-8-sig'))

def simplify(s):
    s=unicodedata.normalize('NFKC',s)
    s=''.join(c for c in s if not c.isspace() and not unicodedata.category(c).startswith('P'))
    if not s:return ''
    f=ctypes.windll.kernel32.LCMapStringEx
    flag=0x02000000
    size=f('zh-CN',flag,s,-1,None,0,None,None,0)
    if size<1:raise ctypes.WinError()
    buf=ctypes.create_unicode_buffer(size)
    if not f('zh-CN',flag,s,-1,buf,size,None,None,0):raise ctypes.WinError()
    return buf.value

def main():
    assert simplify('諸佛，調和飲食！')=='诸佛调和饮食'
    manifest=SOURCE/'sources.json'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==read(BASE/'configs/inputs.json')['data/raw/cbeta/sources.json']
    books=read(manifest)
    corpus={}
    for code,meta in books.items():
        texts=[]
        for file,sha in meta['files'].items():
            raw=(SOURCE/file).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==sha
            texts.append(simplify(raw.decode('utf-8-sig')))
        corpus[code]='\0'.join(texts)
    with (OUT/'answers.csv').open(encoding='utf-8-sig',newline='') as f:
        answers=list(csv.DictReader(f))
    metrics=read(OUT/'comparison.json')['results']
    lines=['# 引文复核','',
        '在主评测之外，再对标为“原文”或“经文”且能识别所引书名的整行引文做一次宽松匹配。先做 Unicode NFKC 规范化，移除空白和标点，再用 Windows LCMapStringEx 统一为简体。引文和八部原典采用相同处理，不跨文件拼接。','',
        '|模型|题集|可判定引文数|原书逐字命中|规范化后原书命中|仅在其他书中命中|不足 8 字的规范化命中|',
        '|---|---|---:|---:|---:|---:|---:|']
    rows=[]
    for metric in metrics:
        for n,initial in ((52,'E'),(30,'O')):
            selected=[]
            for row in answers:
                if row['group']!=metric['name'] or not row['id'].startswith(initial):continue
                for title,text in re.findall(r'《([^》]{1,30})》\s*(?:原文|經文|经文)\s*[：:]\s*([^\n]+)',row['answer']):
                    code=next((w for w,names in TITLES.items() if any(a in title for a in names)),None)
                    if code is None:continue
                    q=simplify(text.strip().strip("「」“”\"' "))
                    hits=[c for c,t in corpus.items() if q and q in t]
                    selected.append(dict(group=row['group'],id=row['id'],title=title,work=code,raw=text,normalized=q,
                         length=len(q),in_cited=int(code in hits),only_other=int(bool(hits) and code not in hits),hits=' '.join(hits)))
            assert len(selected)==metric[f'explicit_total_{n}']
            rows.extend(selected)
            hit=sum(x['in_cited'] for x in selected)
            other=sum(x['only_other'] for x in selected)
            short=sum(bool(x['hits']) and x['length']<8 for x in selected)
            lines.append(f"|{metric['name']}|{n} 题|{len(selected)}|{metric[f'explicit_exact_in_cited_{n}']}|{hit}|{other}|{short}|")
    lines+=['','最后一列与前两列的命中数可能重合。书名无法识别的引文不计入分母。若整行还包含解释，或回答因长度限制而截断，匹配会受影响。整行未匹配只能说明该检索方法未找到一致文本，不能据此直接给整条回答判错。每段原文与规范化文本保存在 [逐段核对表](normalized_quotes.csv)。']
    with (OUT/'normalized_quotes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    (OUT/'normalized_quotes.md').write_text('\n'.join(lines)+'\n','utf8')
    print(len(rows),'citations checked against',len(corpus),'works')
if __name__=='__main__':main()
