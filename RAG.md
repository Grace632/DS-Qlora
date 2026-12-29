# V3 生活问答与原典检索

从仓库根目录运行下列命令。检索使用项目已有的 8 部经典、172 卷原文和 10,197 个片段。生成使用 [V3 冻结的 Rank16 适配器](experiments/2026-12/v3/FINAL.md)。已有模型和索引时，可以直接跳到预览或问答。

## 正式评测统一使用 B 组

RAG 版本之间的回答质量统一通过 `bash run-rag-b.sh` 评测。默认使用 RAG-V3 和冻结的 Rank16 第 1710 步，在 Linux GPU 环境运行与历史 B 组相同的 17 道生活开发题。先按下文建好原文索引、描述索引，准备生成环境与检索环境。

```bash
export V3_HOME=/path/to/v3
export CUDA_VISIBLE_DEVICES=0
bash run-rag-b.sh
```

每次默认新建 `eval_b_v3.*` 结果目录。中断后可执行 `bash run-rag-b.sh 原结果目录` 接续。已有结果会校验题目、引文、配置、脚本和索引清单。原卷、证据或运行版本不匹配时停止。脚本需要 Linux 的 `flock`。

- **自动选经**。从全库与描述中召回 3 个片段，核验原卷和连续引文。语义描述命中时只保留对应原句，否则对已核验候选按问题与原句的 BGE-M3 余弦相似度排名。固定取最高分句。缺少可核验原句或触发安全分流时停止该批评测，不伪造引文。
- **B 组生成**。复用[已冻结的 B 组代码](experiments/2026-12/v3/evaluation/rag/B组重测/protocol.py)和[问题清单](experiments/2026-12/v3/evaluation/rag/B组重测/life17_input.json)。模型先读原句写开头，程序插入“《经名》里有句话”及原句，再让模型续写。使用与旧版 B + RAG 相同的过渡方式，不做二次修订或白话回退。推理期间不读取人工选句、评分或参考答案。
- **核验和评分**。`evidence.json` 记录候选，`retrieval.json` 和 `b_config.json` 记录配置，`b_results.jsonl` 每题保存原始开头、程序前缀、续写和回答。主指标要求答疑 2 分、事实与时间 2 分且无关键错误。另统计释义关联、自然共情和行动。引用数量由 B 组流程决定，不能代替通过数。17 题已用于开发，不能当作独立盲测。

`run-rag.sh` 保留为交互问答和预览工具，允许放弃引用。`compare_rag_v3.py` 仅供检索诊断。两者的结果均与 B 组正式评测分开记录。

## 准备检索环境

仓库已含原卷、分块和覆盖报告。首次使用需要下载指定版本的 BGE-M3，并在本机建立 FAISS 索引。检索环境与生成环境分开，避免更改已有 CUDA 依赖。

```bash
python3.12 -m venv .venv-rag
.venv-rag/bin/python -m pip install -r requirements-rag.txt
.venv-rag/bin/hf download BAAI/bge-m3 \
  --revision 5617a9f61b028005a4858fdac845db406aefb181 \
  --local-dir models/bge-m3 \
  --include '*.json' pytorch_model.bin sentencepiece.bpe.model
.venv-rag/bin/python src/rag_store.py --device cpu build
```

索引和清单写入 `data/rag/index.faiss` 和 `data/rag/manifest.json`，均由本地生成。更新原典后先运行 `.venv-rag/bin/python src/prepare_rag.py` 重新分块，再执行上述建库命令。

## RAG-V3

这个选项给冻结的 Rank16 模型增加一条语义检索路径。已有原文索引的机器只需要构建一次描述索引。首次部署时请先完成上一节。

```bash
.venv-rag/bin/python src/rag_store.py --device cpu build-v3
bash run-rag.sh --retrieval v3 --preview --json -q '我总为凑满减多买用不到的东西，今晚下单前能做什么？'
```

在已经配置好下文 GPU 环境的服务器上运行问答。

```bash
bash run-rag.sh --retrieval v3 --check
bash run-rag.sh --retrieval v3 -q '我总为凑满减多买用不到的东西，今晚下单前能做什么？'
```

| 选项 | 检索方式 |
| --- | --- |
| `--retrieval v3` | 全库原文与白话描述双路检索 |
| `--retrieval life` | 旧版生活场景辅助，保留为默认值以复现历史实验 |
| `--retrieval dense` | 只用原文的 BGE-M3 向量 |
| `--no-rag` | 关闭检索 |

### 数据和检索流程

1. 完整的 FAISS 原文库保留 8 部经典、172 卷、10,197 个片段。另为 100 段连续原文写了语义描述，覆盖 8 部经典。语义描述尚未覆盖每个片段。
2. [原有 75 条种子](data/seeds/seed_candidates_75_audit_v4.csv)与[场景补充表](data/seeds/rag_v3_scenarios.tsv)按 ID 合并，另有 [25 条新增描述](data/seeds/rag_v3_passages.tsv)。扩展时在新增描述表中追加唯一 ID、原卷文件名、可唯一定位的原文、白话解释、概念、场景、适用问题和不适用情况。概念和场景用 `、` 分隔，多条问题或边界用 `|` 分隔。修改后重新运行 `build-v3`。请勿用评测题或参考答案扩充描述。
3. 建库程序只在定位时忽略空白，从项目原卷截取原文并记录字符区间。生成文件在 `data/rag/v3/` 下，分别为 `cards.jsonl`、`vectors.npy` 和 `manifest.json`。606 个辅助向量用 NumPy 精确内积检索。索引、语料或标注不一致时会报错。
4. 用户原问题只编码一次。第一路查全量 FAISS，第二路取各字段的最高余弦相似度。综合分为适用问题 50%、生活场景 35%、概念与含义 15%。最高分至少 0.63、场景或问题至少一项达到 0.66，且不适用描述的相似度低于综合分时，将该条放在首位，合并重复窗口并用原文检索结果补足前三。否则保留原文排序。阈值是开发经验值，无法保证完全识别适用边界。
5. 命中语义描述时，程序核对原卷摘要、片段及字符区间，只将对应的原句和书名交给模型选用。模型可以放弃引用，过滤不通过时也会回退。白话描述和适用问题不进入生成提示。没有语义命中时沿用全库候选选句流程。该模式不改写用户问题，也不先生成答案。
6. `--json` 中的 `semantic.id` 标明命中的描述，`semantic.dense_rank` 是原文单独检索时的排名。`semantic` 缺失表示没有使用语义描述。是否实际引用请看 `citation`。例如满减问题中，V01 指向 `T1915_001.txt` 第 44 行的“知量知足；若過貪求積聚，則心亂妨道。”，即使该短句位于较长的句子中也可逐字回读。

### 复现检索对照

```bash
OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false .venv-rag/bin/python \
  experiments/2026-12/v3/evaluation/compare_rag_v3.py ../RAG-V3评测
```

输出 `retrieval.csv` 和 `summary.json`。三个检索模式共用问题向量和原文排名。安全分流题保留在总数中，不调用检索。评分时才用参考出处核对。同经、同卷和同卷包含完整参考原句分别记作 `book`、`volume` 和 `quote`，汇总数组依次为前一、前三的命中题数。`candidates` 统计经选句过滤后仍有参考原句的题数。以上指标均不能直接衡量最终回答的质量。

17 道开发题用于设计和调试场景，不能作为盲测。正式测试集共 297 题，281 题有指定出处。未使用其余保留盲题。历史 B 组强制引用和这里允许放弃引用的常规入口应分开统计。

## 预览与测试

预览只返回候选原文，无需 GPU 或 DeepSeek 基座。自动化测试还需 PyYAML，使用微型随机网络验证生成接口。

```bash
bash run-rag.sh --preview -q '我开会说错了一句话，事后反复想怎么办？'
.venv-rag/bin/python -m pip install PyYAML
.venv-rag/bin/python -m unittest discover -s tests -v
```

## 在已有 V3 GPU 环境启动交互问答

将 `V3_HOME` 设为已有 V3 实验根目录，其中应有 `.venv/bin/python` 和 `models/DeepSeek-V2-Lite-Chat/`。若仓库位于该目录下一级，脚本默认使用父目录。基座另存时可以添加 `--model /path/to/base`。选择一张可用且支持 BF16 的 GPU。

```bash
export V3_HOME=/path/to/v3
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
bash run-rag.sh --check
bash run-rag.sh -q '我开会时说错了一句话，晚上反复回想，怎么办？' --json
bash run-rag.sh
```

预检核对环境、基座配置、分词器、适配器以及一次实际检索。第二条问答命令加载模型并返回 JSON。交互模式下每题独立，输入 `/quit` 退出。添加 `--no-rag` 可关闭检索并切换到白话提示。

## 怎么看回答中的引文

1. CPU 上的 BGE-M3 从全库召回 3 个片段。生活问题默认采用语义检索，保留全库首选，最多补入一条同时匹配生活场景与适用问题的出处。项目的 75 条场景辅助定位。训练问答和人工评测答案不会进入提示。
2. 程序核对书名、文件摘要和字符位置，回读连续原句。模型可放弃选句。若有多条候选，正序和逆序选择不一致时回退到白话。检索故障和原卷校验失败会报错。
3. 选句后，模型生成开场，程序插入核实过的原句，模型续写解释和建议。推理使用 NF4 双重量化、BF16、贪心解码和 1.08 重复惩罚。开场和续写分别最多生成 96 和 512 个 token。

| JSON 中的 mode | 含义 |
| --- | --- |
| `rag` | 程序插入经文。`opening`、`continuation` 为生成内容，`inserted` 为程序插入内容 |
| `plain` | 白话回答。`reason` 标记关闭检索、安全分流、选择不稳定等原因 |
| `withheld` | 白话输出也未通过检查，只返回提示 |
| `preview` | 仅查看候选原句 |

`retrieved` 记录召回的片段，`citation` 记录最终使用的经名、卷号、行号、片段 ID、摘要及原句。字符位置按 UTF-8-SIG 解码，区间为左闭右开。逐字核验仅证明原句有出处。语境、释义和建议仍需人工复核，安全检查也可能漏判。

[查看 RAG-V3 与历史 B 组评测结果](experiments/2026-12/v3/evaluation/rag/)。后续正式评测统一从 `run-rag-b.sh` 启动。
